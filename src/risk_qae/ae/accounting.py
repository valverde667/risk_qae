"""Single-objective primitive-call validation and resource ledgers."""
from numbers import Integral
from typing import Any


def validated_counts(counts: dict, requested: int) -> tuple[int,int]:
    """Enforce one measured bit and exact requested shot count.

    Reject malformed or partial result instead of silently counting shots the
    backend did not return.
    """
    if not counts or any(k not in ("0","1") for k in counts):
        raise ValueError(f"Expected one-bit counts, got keys {list(counts)}")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 0 for v in counts.values()):
        raise ValueError("Counts must be nonnegative integers")
    zeros, ones = int(counts.get("0",0)), int(counts.get("1",0))
    if zeros+ones != requested:
        raise ValueError(f"Requested {requested} shots but backend returned {zeros+ones}")
    return zeros,ones


def ledger_entry(sampler: Any, k: int, requested: int, counts: dict) -> dict:
    zeros, ones = validated_counts(counts, requested)
    seeds = getattr(sampler,"last_call_seeds",None) or {}
    return dict(k=int(k), requested_shots=int(requested), returned_shots=zeros+ones,
                ones=ones, zeros=zeros, weighted_a_calls=(2*int(k)+1)*(zeros+ones),
                seed_simulator=seeds.get("seed_simulator"),
                seed_transpiler=seeds.get("seed_transpiler"))


def resource_diagnostics(ledger: list[dict], total: int, per_call: int,
                         max_calls: int, stop_reason: str) -> dict:
    used=sum(r["returned_shots"] for r in ledger)
    if used>total or len(ledger)>max_calls or any(r["requested_shots"]>per_call for r in ledger):
        raise RuntimeError("AE resource ledger exceeded budget")
    return {"call_ledger":ledger,"weighted_a_calls":sum(r["weighted_a_calls"] for r in ledger),
            "shots_requested":total,"shots_used":used,"shots_unused":total-used,
            "calls":len(ledger),"stop_reason":stop_reason,
            "budget":{"total_shots":total,"shots_per_call":per_call,"max_circuit_calls":max_calls}}


# Persistent ledger is opt-in. Use ContextVars so independent executions do not
# share run identity or sequence state; the handle stays process-local.
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
import uuid
from numbers import Real


@dataclass
class _ResourceRun:
    path: Path
    identity: dict
    sequence: int = 0


_run_context: ContextVar[_ResourceRun | None] = ContextVar("resource_run", default=None)
_stage_context: ContextVar[dict | None] = ContextVar("resource_stage", default=None)


def _json_value(value):
    """Only include serializable, finite data; no arbitrary object repr/path."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, Real):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [_json_value(v) for v in value]
    # Backend profiles must be plain structures; unknown fields are explicit.
    return None


def _append_event(path: Path, event: dict) -> None:
    payload = (json.dumps(_json_value(event), sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    # A complete event occupies one line. O_APPEND prevents a shared offset
    # race; one writer per run/output is the supported usage.
    with path.open("ab") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())


@contextmanager
def resource_run(path: str | Path, identity: dict):
    """Associate primitive calls with a durable per-attempt JSONL ledger.

    Start events are fsynced before submission, with completion written
    only after counts validate. If the process disappears after START,
    the requested workload is known but actual resource consumption is not.
    Caller should supply a unique attempt_id and avoid reusing the identity.
    """
    if not identity.get("attempt_id"):
        raise ValueError("resource_run requires an attempt_id")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    token = _run_context.set(_ResourceRun(destination, dict(identity)))
    stage_token = _stage_context.set(None)
    try:
        yield
    finally:
        _stage_context.reset(stage_token)
        _run_context.reset(token)


@contextmanager
def resource_stage(stage: str, **metadata):
    """Label calls within a risk-metric stage (for example VaR at alpha, bin)."""
    fields = dict(_stage_context.get() or {})
    fields.update(metadata)
    fields["stage"] = str(stage)
    token = _stage_context.set(fields)
    try:
        yield
    finally:
        _stage_context.reset(token)


class _ResourceCall:
    def __init__(self, k: int, requested: int, runner: str, **budget_fields):
        self.run = _run_context.get()
        self.finished = False
        self.begin = time.perf_counter()
        self.base = {}
        self.event_id = None
        if self.run is not None:
            self.run.sequence += 1
            self.event_id = str(uuid.uuid4())
            self.base = {**self.run.identity,
                         **(_stage_context.get() or {"stage": "unspecified"}),
                         "sequence": self.run.sequence, "call_id": self.event_id,
                         "runner": runner, "k": int(k), "requested_shots": int(requested), **budget_fields}
            self.emit("started", actual_consumption="unknown")

    def emit(self, status, **fields):
        if self.run is not None:
            _append_event(self.run.path, {
                **self.base, **fields,
                "event_type": "primitive_call", "status": status,
                "ts": datetime.now(timezone.utc).isoformat(),
                "elapsed_s": max(0.0, time.perf_counter()-self.begin),
            })

    def complete(self, entry: dict, *, construction_s: float | None = None,
                 backend_wall_s: float | None = None, backend_profile=None):
        if self.finished:
            raise RuntimeError("resource call already finalized")
        fields = {"construction_s": construction_s, "backend_wall_s": backend_wall_s,
                  "backend_profile": backend_profile}
        self.emit("completed", **{**entry, **fields}, actual_consumption="validated_returned")
        self.finished = True

    def fail(self, error_type: str):
        if not self.finished:
            self.emit("failed", error_type=error_type, actual_consumption="unknown")
            self.finished = True


@contextmanager
def resource_call(k: int, requested: int, runner: str, **budget_fields):
    """Log one call before construction/transpilation/submission."""
    call = _ResourceCall(k, requested, runner, **budget_fields)
    try:
        yield call
    except BaseException as exc:
        call.fail(type(exc).__name__)
        raise
    else:
        if not call.finished:
            call.fail("UnfinalizedResourceCall")
            raise RuntimeError("resource call left without validated completion")


def resource_timing(phase: str, seconds: float, **metadata):
    """A distinct timing event, not an executed-call or shot count."""
    run = _run_context.get()
    if run is not None:
        _append_event(run.path, {**run.identity, **(_stage_context.get() or {}),
                                 **metadata, "event_type": "phase_timing",
                                 "phase": str(phase), "elapsed_s": float(seconds),
                                 "ts": datetime.now(timezone.utc).isoformat()})

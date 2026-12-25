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

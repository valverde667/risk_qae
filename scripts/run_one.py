from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import tempfile
import time
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from risk_qae import RiskQAEConfig, estimate_risk_measures
from risk_qae.ae.accounting import resource_run
from risk_qae.config import (
    AEConfig,
    BackendConfig,
    BudgetConfig,
    DiscretizationConfig,
    ValueEncodingConfig,
    VaRSearchConfig,
)
from risk_qae.discretization.histogram import discretize_samples
from risk_qae.metrics.classical import classical_mean, classical_var, classical_tvar


def rel_err(est: float, ref: float) -> float:
    denom = max(abs(ref), 1e-12)
    return abs(est - ref) / denom


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def parse_csv_floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def parse_csv_ints(s: str) -> tuple[int, ...]:
    return tuple(int(x) for x in s.split(",") if x.strip())


ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_provenance() -> dict:
    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(ROOT), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()
    try:
        if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
            raise ValueError("not actual checkout root")
        return {"git_commit": git("rev-parse", "HEAD"),
                "git_dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError, ValueError):
        return {"git_commit": None, "git_dirty": None}


def package_versions() -> dict:
    out = {}
    for name in ("risk-qae", "numpy", "scipy", "qiskit", "qiskit-aer", "qiskit-algorithms"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def safe_json(value):
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, np.generic):
        return safe_json(value.item())
    if isinstance(value, np.ndarray):
        return safe_json(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_event(path: Path, event: dict) -> None:
    # A started event remains visible if a process is killed before completion.
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(safe_json(event), allow_nan=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def append_csv_atomic(path: Path, rows: list[dict]) -> None:
    cols = list(rows[0])
    old = []
    if path.exists():
        with path.open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != cols:
                raise ValueError("Existing output has a different CSV schema; use a new output path")
            old = list(reader)
    # Preserve already completed repetitions on interruption; one atomic replacement per rep.
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            writer.writerows(old + rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def empirical_refs(samples, alphas):
    values = np.sort(samples)
    n = len(values)
    out = {}
    for a in alphas:
        i = math.ceil(a*n)
        if a <= (i-1)/n:
            i -= 1
        elif a > i/n:
            i += 1
        i = min(n, max(1, i))
        tail = float(np.sum(values[i:])) + (i-a*n)*float(values[i-1])
        out[a] = (float(values[i-1]), tail/(n*(1-a)))
    return float(np.mean(values)), out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data", type=str, required=True, help="Path to .npy file of samples"
    )
    ap.add_argument(
        "--out",
        type=str,
        required=True,
        help="CSV path to append results OR a directory",
    )

    ap.add_argument("--total_shots", type=int, required=True)
    ap.add_argument("--shots_per_call", type=int, default=2000)
    ap.add_argument("--max_calls", type=int, default=100)

    ap.add_argument("--n_index_qubits", type=int, default=8)
    ap.add_argument("--alphas", type=str, default="0.95,0.99")

    ap.add_argument("--ae_method", type=str, default="grover_mle")
    ap.add_argument("--grover_powers", type=str, default="0,1,2,4,8")
    ap.add_argument("--grid_size", type=int, default=2000)
    ap.add_argument("--alpha_conf", type=float, default=0.05)
    ap.add_argument("--epsilon_target", type=float, default=None)

    ap.add_argument("--value_encoding", type=str, default="piecewise_prefix")
    ap.add_argument("--n_segments", type=int, default=16)

    ap.add_argument("--seed", type=int, default=7)

    ap.add_argument(
        "--reps", type=int, default=1, help="Number of repeated runs at same settings"
    )
    ap.add_argument(
        "--run_id",
        type=str,
        default=None,
        help="Optional label to group runs (defaults to UTC timestamp)",
    )

    ap.add_argument("--manifest", type=Path, default=None, help="JSONL attempt ledger (default: output CSV + .manifest.jsonl)")
    ap.add_argument("--var_shots_fraction", type=float, default=0.7)
    ap.add_argument("--var_max_iters", type=int, default=32)
    ap.add_argument("--var_target_bin_resolution", type=int, default=1)
    ap.add_argument("--study", default="single")
    ap.add_argument("--design_id", default=None)
    ap.add_argument("--bbd_run", type=int, default=None)
    ap.add_argument("--x1", type=int, default=None)
    ap.add_argument("--x2", type=int, default=None)
    ap.add_argument("--x3", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="Skip completed attempts only; never retry failed/interrupted attempts silently")
    ap.add_argument("--circuit_implementation", choices=("optimized", "legacy"), default="optimized")
    ap.add_argument("--compile_cache_size", type=int, default=32, help="Bound on compiled circuits; zero disables cache")
    ap.add_argument("--resource_ledger", type=Path, default=None, help="Persistent primitive call JSONL (default: CSV + .resources.jsonl)")
    args = ap.parse_args()
    if args.compile_cache_size < 0:
        ap.error("--compile_cache_size must be nonnegative")
    if args.resume and not args.run_id:
        ap.error("--resume requires an explicit --run_id")
    if args.reps < 1 or args.total_shots < 1 or args.shots_per_call < 1 or args.max_calls < 1:
        ap.error("repetitions and shot/call budgets must be positive")
    if not 0 < args.var_shots_fraction < 1:
        ap.error("VaR budget fraction must lie in (0,1)")
    if args.n_index_qubits < 1 or args.n_segments < 1 or args.n_segments > 2**args.n_index_qubits or args.n_segments & (args.n_segments-1):
        ap.error("segments must be a power of two within the index register")

    # ---- load data ----
    samples = np.load(args.data, allow_pickle=False).astype(float)
    if samples.ndim != 1 or not np.all(np.isfinite(samples)):
        raise SystemExit("Dataset must be a one-dimensional finite numeric array.")
    if samples.size == 0:
        raise SystemExit("No finite samples found in data file.")

    alphas = parse_csv_floats(args.alphas)
    powers = parse_csv_ints(args.grover_powers)
    if not alphas or len(set(alphas)) != len(alphas) or any(not 0 < a < 1 for a in alphas):
        ap.error("alphas must be distinct and in (0,1)")
    if not powers or any(k < 0 for k in powers):
        ap.error("Grover powers must be nonnegative")

    # ---- prepare output path ----
    out_path = Path(args.out)
    ensure_parent(out_path)

    if out_path.suffix.lower() != ".csv":
        out_path.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = out_path / f"risk_qae_run_{ts}.csv"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    # ---- run id ----
    run_id = args.run_id
    if run_id is None or str(run_id).strip() == "":
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    # ---- config template ----
    cfg_template = RiskQAEConfig(
        backend=BackendConfig(provider="aer", compile_cache_size=args.compile_cache_size),
        discretization=DiscretizationConfig(n_index_qubits=args.n_index_qubits),
        budget=BudgetConfig(
            total_shots=args.total_shots,
            shots_per_call=args.shots_per_call,
            max_circuit_calls=args.max_calls,
            seed=args.seed,
        ),
        value_encoding=ValueEncodingConfig(
            method=args.value_encoding, n_segments=args.n_segments, circuit_implementation=args.circuit_implementation
        ),
        var_search=VaRSearchConfig(max_iters=args.var_max_iters, shots_fraction_of_total=args.var_shots_fraction, target_bin_resolution=args.var_target_bin_resolution),
        ae=AEConfig(
            method=args.ae_method,
            grover_mle_grid_size=args.grid_size,
            grover_powers=powers,
            alpha_confidence=args.alpha_conf,
            epsilon_target=args.epsilon_target,
        ),
    )

    # ---- classical reference (fixed for all reps) ----
    dist = discretize_samples(samples, cfg_template.discretization, cfg_template.bounds)
    cmean = classical_mean(dist).mean
    cvar = {a: classical_var(dist, a).var for a in alphas}
    ctvar = {a: classical_tvar(dist, a).tvar for a in alphas}
    raw_mean, raw_risk = empirical_refs(samples, alphas)
    clip_mean, clip_risk = empirical_refs(np.clip(samples, *dist.bounds), alphas)
    from risk_qae.metrics import classical as cm
    legacy_var = getattr(cm, "classical_var_upper_edge", None)
    legacy_tvar = getattr(cm, "classical_tvar_upper_edge_tail", None)

    # ---- attempt ledger ----
    manifest = args.manifest or Path(str(out_path) + ".manifest.jsonl")
    if manifest.resolve() == out_path.resolve():
        ap.error("manifest and CSV must be distinct files")
    ensure_parent(manifest)
    resource_path = args.resource_ledger or Path(str(out_path) + ".resources.jsonl")
    if resource_path.resolve() in (manifest.resolve(), out_path.resolve()):
        ap.error("resource ledger must be distinct from CSV and manifest")
    ensure_parent(resource_path)
    if out_path.exists() and not manifest.exists():
        raise SystemExit("Existing CSV has no manifest; use a new output path.")
    events = {}
    csv_attempts = {}
    if out_path.exists():
        with out_path.open(newline="") as f:
            for row in csv.DictReader(f):
                csv_attempts.setdefault(row.get("attempt_id"), []).append(float(row["alpha"]))
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            event = json.loads(line)
            events[event["attempt_id"]] = event
    provenance = {
        **git_provenance(), "data_name": Path(args.data).name,
        "data_sha256": sha256_file(Path(args.data)), "n_samples": int(samples.size),
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": package_versions(),
    }
    design_id = args.design_id or f"{args.n_index_qubits}q-{args.n_segments}s-{args.total_shots}shots"
    n_written = 0
    n_failed = 0

    for rep in range(int(args.reps)):
        rep_seed = int(args.seed) + rep

        cfg = RiskQAEConfig(
            backend=cfg_template.backend,
            discretization=cfg_template.discretization,
            bounds=cfg_template.bounds,
            value_encoding=cfg_template.value_encoding,
            ae=cfg_template.ae,
            var_search=cfg_template.var_search,
            diagnostics=cfg_template.diagnostics,
            budget=type(cfg_template.budget)(
                total_shots=cfg_template.budget.total_shots,
                shots_per_call=cfg_template.budget.shots_per_call,
                max_circuit_calls=cfg_template.budget.max_circuit_calls,
                allocation=cfg_template.budget.allocation,
                seed=rep_seed,
            ),
        )

        identity = {"run_id": run_id, "study": args.study, "design_id": design_id,
                    "rep": rep, "seed": rep_seed}
        attempt_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        base_event = {"attempt_id": attempt_id, **identity, **provenance,
                      "resource_ledger_name": resource_path.name,
                      "config": asdict(cfg), "alphas": alphas,
                      "bbd": {"run": args.bbd_run, "x1": args.x1, "x2": args.x2, "x3": args.x3}}
        prior = events.get(attempt_id)
        if prior is not None:
            if args.resume and prior["status"] == "completed" and all(
                prior.get(k) == safe_json(base_event.get(k))
                for k in ("config", "data_sha256", "git_commit", "git_dirty", "alphas", "bbd", "packages")
            ) and sorted(csv_attempts.get(attempt_id, [])) == sorted(alphas):
                continue
            raise SystemExit("Attempt already recorded. Use --resume for exact completed matches, or a new run_id.")
        write_event(manifest, {**base_event, "status": "started", "ts": datetime.now(timezone.utc).isoformat()})
        all_rows = []
        # ---- timed quantum run ----
        t0 = time.perf_counter()
        try:
            with resource_run(resource_path, {**identity, "attempt_id": attempt_id}):
                res = estimate_risk_measures(
                    {"samples": samples}, alphas=alphas, config=cfg
                )
        except Exception as exc:
            print(f"  [WARN] rep={rep} seed={rep_seed} failed: {type(exc).__name__}")
            write_event(manifest, {**base_event, "status": "failed",
                                   "error_type": type(exc).__name__,
                                   "runtime_s": time.perf_counter()-t0})
            n_failed += 1
            continue
        runtime_s = time.perf_counter() - t0

        row_base = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "run_id": str(run_id),
            "attempt_id": attempt_id,
            "study": args.study,
            "design_id": design_id,
            "run": args.bbd_run,
            "x1": args.x1, "x2": args.x2, "x3": args.x3,
            "N": int(args.total_shots),
            "n_q": int(args.n_index_qubits),
            "n_seg": int(math.log2(args.n_segments)),
            "rep": int(rep),
            "seed": int(rep_seed),
            "data": str(Path(args.data).name),
            "n_samples": int(samples.size),
            "n_index_qubits": int(args.n_index_qubits),
            "total_shots_budget": int(args.total_shots),
            "shots_per_call": int(args.shots_per_call),
            "max_calls": int(args.max_calls),
            "ae_method": args.ae_method,
            "grover_powers": ",".join(map(str, powers)),
            "grid_size": int(args.grid_size),
            "alpha_conf": float(args.alpha_conf),
            "epsilon_target": (
                args.epsilon_target
                if args.epsilon_target is None
                else float(args.epsilon_target)
            ),
            "value_encoding": args.value_encoding,
            "n_segments": int(args.n_segments),
            "bounds_min": float(dist.bounds[0]),
            "bounds_max": float(dist.bounds[1]),
            # ---- timing (new) ----
            "runtime_s": float(runtime_s),
            # ---- mean ----
            "mean_raw": raw_mean,
            "mean_clipped": clip_mean,
            "mean_classical": float(cmean),
            "weighted_a_calls": getattr(res, "resource_accounting", {}).get("weighted_a_calls"),
            "unused_shots": getattr(res, "resource_accounting", {}).get("unused_shots"),
            "mean_quantum": float(res.mean.mean),
            "mean_rel_err": float(rel_err(res.mean.mean, cmean)),
            "mean_shots_used": int(res.mean.shots_used),
            "mean_circuits_run": int(res.mean.circuits_run),
            "total_shots_used": int(res.total_shots_used),
            "total_circuits_run": int(res.total_circuits_run),
        }

        for a in alphas:
            vr = res.var[a]
            tr = res.tvar[a]

            all_rows.append(
                {
                    **row_base,
                    "alpha": float(a),
                    # VaR
                    "var_raw": raw_risk[a][0], "var_clipped": clip_risk[a][0],
                    "var_legacy": float(legacy_var(dist, a).var) if legacy_var else None,
                    "var_classical": float(cvar[a]),
                    "var_quantum": float(vr.var),
                    "var_rel_err": float(rel_err(vr.var, cvar[a])),
                    "var_bin_index": int(vr.var_bin_index),
                    "var_bracket_lo": float(vr.bracket[0]),
                    "var_bracket_hi": float(vr.bracket[1]),
                    "var_shots_used": int(vr.shots_used),
                    "var_circuits_run": int(vr.circuits_run),
                    "var_bisection_iters": int(
                        vr.diagnostics.get("iters", -1) if vr.diagnostics else -1
                    ),
                    # TVaR
                    "tvar_raw": raw_risk[a][1], "tvar_clipped": clip_risk[a][1],
                    "tvar_legacy": float(legacy_tvar(dist, a).tvar) if legacy_tvar else None,
                    "tvar_classical": float(ctvar[a]),
                    "tvar_quantum": float(tr.tvar),
                    "tvar_rel_err": float(rel_err(tr.tvar, ctvar[a])),
                    "tvar_tail_prob": float(tr.tail_prob),
                    "tvar_tail_mean_numer": float(tr.tail_mean_numerator),
                    "tvar_tail_prob_shots_used": int(
                        getattr(tr, "tail_prob_shots_used", -1)
                    ),
                    "tvar_tail_prob_circuits_run": int(
                        getattr(tr, "tail_prob_circuits_run", -1)
                    ),
                    "tvar_tail_component_shots_used": int(
                        getattr(tr, "tail_component_shots_used", -1)
                    ),
                    "tvar_tail_component_circuits_run": int(
                        getattr(tr, "tail_component_circuits_run", -1)
                    ),
                    "tvar_shots_used": int(tr.shots_used),
                    "tvar_circuits_run": int(tr.circuits_run),
                }
            )

        if not all(math.isfinite(float(row[k])) for row in all_rows
                   for k in ("mean_quantum", "var_quantum", "tvar_quantum")):
            write_event(manifest, {**base_event, "status": "failed", "error_type": "NonfiniteRiskMetric",
                                   "runtime_s": runtime_s, "rows": all_rows})
            n_failed += 1
            continue
        append_csv_atomic(out_path, all_rows)
        write_event(manifest, {**base_event, "status": "completed",
                               "runtime_s": runtime_s, "rows": all_rows,
                               "resource_accounting": getattr(res, "resource_accounting", {}),
                               "diagnostics": {"mean": res.mean.diagnostics,
                                               "var": {str(a): res.var[a].diagnostics for a in alphas},
                                               "tvar": {str(a): res.tvar[a].diagnostics for a in alphas}}})
        n_written += len(all_rows)
    print(f"Wrote {n_written} rows -> {out_path}; failures={n_failed}")
    if n_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

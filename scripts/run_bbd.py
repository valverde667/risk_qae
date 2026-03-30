"""
run_bbd.py
==========
Box-Behnken experiment runner for risk_qae.

Edit the SETTINGS block below to configure the run, then execute:
    python run_bbd.py

Results are appended to the CSV file specified in OUT_CSV.
One row is written per repetition per alpha level.
"""

from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from risk_qae import RiskQAEConfig, estimate_risk_measures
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


# =============================================================================
# SETTINGS — edit this block only
# =============================================================================

# Path to your .npy loss samples file
DATA = "/Users/navalverde/work/SF/qae/risk_qae/examples/policy_data.npy"

# Output CSV — results are appended so you can resume interrupted runs
OUT_CSV = "runs/bbd_results.csv"

# Which Box-Behnken design point to run (1–15), or None to run all
# Set to a single integer to run just that row, e.g. RUN_FILTER = 1
RUN_FILTER = None  # None = run all 15 design points

# Number of repetitions per design point
REPS = 20

# Starting seed — incremented by 1 for each repetition
SEED = 7

# Alpha levels to evaluate
ALPHAS = [0.95, 0.99]

# VaR bisection controls
VAR_MAX_ITERS = 32
VAR_SHOTS_FRACTION = 0.8  # fraction of total budget allocated to VaR bisection
VAR_TARGET_BIN_RES = 1  # stop when hi - lo <= this

# Fixed pipeline settings (same across all design points)
SHOTS_PER_CALL = 2000
MAX_CALLS = 100
AE_METHOD = "grover_mle"
GROVER_POWERS = (0, 1, 2, 4, 8)
GRID_SIZE = 2000
ALPHA_CONF = 0.05
EPSILON_TARGET = None
VALUE_ENCODING = "piecewise_prefix"

# =============================================================================
# BOX-BEHNKEN DESIGN TABLE — do not edit
# (run, x1, x2, x3, N, n_q, n_seg)
# =============================================================================

BBD = [
    (1, -1, -1, 0, 20_000, 6, 3),
    (2, 1, -1, 0, 80_000, 6, 3),
    (3, -1, 1, 0, 20_000, 10, 5),
    (4, 1, 1, 0, 80_000, 10, 5),
    (5, -1, 0, -1, 20_000, 8, 2),
    (6, 1, 0, -1, 80_000, 8, 2),
    (7, -1, 0, 1, 20_000, 8, 8),
    (8, 1, 0, 1, 80_000, 8, 8),
    (9, 0, -1, -1, 50_000, 6, 2),
    (10, 0, 1, -1, 50_000, 10, 3),
    (11, 0, -1, 1, 50_000, 6, 6),
    (12, 0, 1, 1, 50_000, 10, 10),
    (13, 0, 0, 0, 50_000, 8, 4),
    (14, 0, 0, 0, 50_000, 8, 4),
    (15, 0, 0, 0, 50_000, 8, 4),
]

# =============================================================================
# HELPERS
# =============================================================================


def rel_err(est: float, ref: float) -> float:
    return abs(est - ref) / max(abs(ref), 1e-12)


def make_cfg(n_q: int, n_seg: int, total_shots: int, seed: int) -> RiskQAEConfig:
    return RiskQAEConfig(
        backend=BackendConfig(provider="aer"),
        discretization=DiscretizationConfig(n_index_qubits=n_q),
        budget=BudgetConfig(
            total_shots=total_shots,
            shots_per_call=SHOTS_PER_CALL,
            max_circuit_calls=MAX_CALLS,
            seed=seed,
        ),
        value_encoding=ValueEncodingConfig(
            method=VALUE_ENCODING,
            n_segments=pow(2, n_seg),
        ),
        ae=AEConfig(
            method=AE_METHOD,
            grover_mle_grid_size=GRID_SIZE,
            grover_powers=GROVER_POWERS,
            alpha_confidence=ALPHA_CONF,
            epsilon_target=EPSILON_TARGET,
        ),
        var_search=VaRSearchConfig(
            max_iters=VAR_MAX_ITERS,
            shots_fraction_of_total=VAR_SHOTS_FRACTION,
            target_bin_resolution=VAR_TARGET_BIN_RES,
        ),
    )


# =============================================================================
# MAIN EXECUTION
# =============================================================================

# --- load data ---
samples = np.load(DATA).astype(float)
samples = samples[np.isfinite(samples)]
if samples.size == 0:
    raise SystemExit("No finite samples found.")

print(f"Loaded {samples.size:,} samples from {Path(DATA).name}")

# --- prepare output ---
out_path = Path(OUT_CSV)
out_path.parent.mkdir(parents=True, exist_ok=True)
write_header = not out_path.exists()

# --- filter design points ---
design = BBD if RUN_FILTER is None else [r for r in BBD if r[0] == RUN_FILTER]
if not design:
    raise SystemExit(f"RUN_FILTER={RUN_FILTER} matched no design points.")

print(
    f"Running {len(design)} design point(s) x {REPS} reps = "
    f"{len(design) * REPS} pipeline calls\n"
)

all_rows: list[dict] = []

for run, x1, x2, x3, N, n_q, n_seg in design:

    # classical reference is fixed per design point (same discretization)
    ref_cfg = make_cfg(n_q, n_seg, N, seed=SEED)
    dist = discretize_samples(samples, ref_cfg.discretization)
    cmean = classical_mean(dist).mean
    cvar = {a: classical_var(dist, a).var for a in ALPHAS}
    ctvar = {a: classical_tvar(dist, a).tvar for a in ALPHAS}

    print(f"  Design point {run:>2}  |  N={N:>6,}  n_q={n_q}  n_seg={n_seg}")

    for rep in range(REPS):
        rep_seed = SEED + rep
        cfg = make_cfg(n_q, n_seg, N, seed=rep_seed)

        t0 = time.perf_counter()
        try:
            res = estimate_risk_measures(
                {"samples": samples}, alphas=ALPHAS, config=cfg
            )
        except Exception as exc:
            print(f"    [WARN] run={run} rep={rep} seed={rep_seed} failed: {exc}")
            continue
        runtime_s = time.perf_counter() - t0

        print(
            f"    rep {rep+1:>2}/{REPS}  |  "
            f"runtime={runtime_s:.1f}s  |  "
            f"TVaR(0.99) rel_err="
            f"{rel_err(res.tvar[0.99].tvar, ctvar[0.99]):.4f}"
        )

        row_base = {
            # design
            "run": int(run),
            "x1": int(x1),
            "x2": int(x2),
            "x3": int(x3),
            "N": int(N),
            "n_q": int(n_q),
            "n_seg": int(n_seg),
            # run metadata
            "rep": int(rep),
            "seed": int(rep_seed),
            "ts": datetime.utcnow().isoformat(),
            "runtime_s": float(runtime_s),
            # mean
            "mean_classical": float(cmean),
            "mean_quantum": float(res.mean.mean),
            "mean_rel_err": float(rel_err(res.mean.mean, cmean)),
            "mean_shots_used": int(res.mean.shots_used),
            # totals
            "total_shots_used": int(res.total_shots_used),
            "total_circuits": int(res.total_circuits_run),
        }

        for a in ALPHAS:
            vr = res.var[a]
            tr = res.tvar[a]
            all_rows.append(
                {
                    **row_base,
                    "alpha": float(a),
                    # VaR
                    "var_classical": float(cvar[a]),
                    "var_quantum": float(vr.var),
                    "var_rel_err": float(rel_err(vr.var, cvar[a])),
                    "var_bin_index": int(vr.var_bin_index),
                    "var_bracket_lo": float(vr.bracket[0]),
                    "var_bracket_hi": float(vr.bracket[1]),
                    "var_shots_used": int(vr.shots_used),
                    "var_bisection_iters": int(vr.diagnostics.get("iters", -1)),
                    # TVaR
                    "tvar_classical": float(ctvar[a]),
                    "tvar_quantum": float(tr.tvar),
                    "tvar_rel_err": float(rel_err(tr.tvar, ctvar[a])),
                    "tvar_tail_prob": float(tr.tail_prob),
                    "tvar_tail_mean_numer": float(tr.tail_mean_numerator),
                    "tvar_shots_used": int(tr.shots_used),
                    "tvar_tail_prob_shots_used": int(
                        getattr(tr, "tail_prob_shots_used", -1)
                    ),
                    "tvar_tail_comp_shots_used": int(
                        getattr(tr, "tail_component_shots_used", -1)
                    ),
                }
            )

# --- write CSV ---
if not all_rows:
    raise SystemExit("No rows collected — all runs failed.")

with out_path.open("a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
    if write_header:
        w.writeheader()
    for r in all_rows:
        w.writerow(r)

print(f"\nWrote {len(all_rows)} rows -> {out_path.resolve()}")

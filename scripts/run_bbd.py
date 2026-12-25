"""Box–Behnken runner. All executions use the audited single-run CLI."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys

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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True, help="Output CSV path")
    p.add_argument("--manifest", default=None)
    p.add_argument("--run_filter", type=int, choices=range(1,16))
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--run_id", default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="Print the commands without executing them")
    args = p.parse_args()
    if args.reps < 1:
        p.error("reps must be positive")
    run_id = args.run_id or datetime.now(timezone.utc).strftime("bbd_%Y%m%dT%H%M%SZ")
    if args.resume and not args.run_id:
        p.error("--resume requires an explicit --run_id")
    for run,x1,x2,x3,N,n_q,n_seg in BBD:
        if args.run_filter is not None and run != args.run_filter:
            continue
        # Keep common random numbers across the noncenter design arms.
        # Center rows 13/14/15 use disjoint seed blocks so they are independent
        # center replicates (conditional on correct seeded execution).
        seed = args.seed + max(0, run - 13)*args.reps
        cmd = [sys.executable, str(Path(__file__).with_name("run_one.py")),
               "--data", args.data, "--out", args.out,
               "--study", "bbd", "--design_id", str(run), "--bbd_run", str(run),
               "--x1", str(x1), "--x2", str(x2), "--x3", str(x3),
               "--total_shots", str(N), "--n_index_qubits", str(n_q),
               "--n_segments", str(2**n_seg), "--reps", str(args.reps),
               "--seed", str(seed), "--run_id", run_id, "--alphas", "0.95,0.99",
               "--grover_powers", "0,1,2,4,8", "--shots_per_call", "2000",
               "--max_calls", "100", "--var_shots_fraction", "0.8",
               "--var_max_iters", "32", "--var_target_bin_resolution", "1"]
        if args.manifest:
            cmd += ["--manifest", args.manifest]
        if args.resume:
            cmd += ["--resume"]
        if args.dry_run:
            import shlex
            print(shlex.join(cmd))
        else:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()

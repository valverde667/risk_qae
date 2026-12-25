# FEMA Phase 2 reproduction plan (approval-gated)

Inspected public source at `6272efa20b36d26e9ec66aa355d4bc11db9002ba`. The full manuscript was not independently matched against code in this pass; these are executable repository settings. Freeze the approved Phase 1 sample hash. No quantum execution until approval.

## Study designs (executable settings, not comments)

| Study | Grid | Reps per cell | Calls | Nominal shots |
|---|---|---:|---:|---:|
| 1: shots | index qubits 6/8/10, **64 segments at each width**, budgets 20/30/40/50/60/70/80k | 40 | 840 | 42.0M |
| 2: segments | 8 qubits, **60k** shots, segments 2/4/8/16/32/64/128/256 | 40 | 320 | 19.2M |
| 3: BBD | 15 design rows below | 20 | 300 | 15.0M |

Total: 1,460 pipeline runs, 2,920 alpha-level rows, 76.2 million nominal shots, before smoke tests/failures. Study 1/2 seed labels 7–46; BBD 7–26. The comments claiming max viable segments in study 1 and 50k shots in study 2 disagree with the executable code. Confirm historical paper settings and whether to use fixed 60k or a prespecified FEMA Study 1 selection rule. BBD coded segment-complexity factor depends on width, not fixed segment count.

BBD actual rows (run, total shots, index qubits, log2 segments):

```
1   20000  6   3
2   80000  6   3
3   20000 10   5
4   80000 10   5
5   20000  8   2
6   80000  8   2
7   20000  8   8
8   80000  8   8
9   50000  6   2
10  50000 10   3
11  50000  6   6
12  50000 10  10
13–15  50000 8 4
```

The repeated center rows reuse the same seed labels; do not count them as independent if deterministic seeding is enabled. Predeclare the seed/replicate design. Shared setup: local Aer, alphas .95/.99, Grover MLE powers 0,1,2,4,8, 2k shots/call, 100 call cap, grid 2000, confidence failure probability .05, no epsilon target, piecewise-prefix encoding. Study 1/2 inherit 70% VaR share of each alpha budget; BBD uses 80%. Mean/alpha nominal allocation about 20%/40%/40%. Confirm these differences against manuscript.

## Correctness checks before sweep

Static code observations, not measured runtime failures:

1. Overall shot/circuit aggregation adds VaR separately although TVaR reports VaR work as part of its own count. Count unique primitive calls only. Explicit finite Grover powers are each called at most once per AE invocation, so consumption may be far below nominal budget. Record requested versus returned counts, k, shots, calls, and Grover-weighted work sum((2k+1)*shots) under stated oracle convention; verify caps globally and per stage.
2. API backend construction does not forward the budget seed; establish actual seeded replay. Frozen configuration omits value_encoding; manifest full resolved configuration.
3. Legacy classical TVaR excludes the crossing bin (midpoint >= upper-edge VaR); quantum tail includes the crossing index. Standard integrated-quantile ES uses fractional atom mass. Compare all explicitly; never call their differences quantum sampling error.
4. PMF-only reconstruction in internal VaR/TVaR helpers changes original histogram edges/bounds to representative min/max, shifting thresholds/scaling. Verify exact arrays through stages. Piecewise encoder averages values within each prefix, causing possible deterministic encoding bias (including crossing-prefix leakage in tail component). Separate these from shot noise. Establish noiseless CDF bracket/index behavior; zero tail denominators and nonfinite results must be flagged.
5. Keep changes to the quantum algorithm review-gated. Fix CLI wiring before launch (data arguments and root-relative entry points; BBD configurable output and factor subsets). Preserve failure rows; unique run/rep keys and atomic resumable output. Avoid silently skipped failures and duplicate center runs.

## Smoke test / compute gate

After approval, pin Python/NumPy/Qiskit/Aer, run existing offline tests and a tiny analytic PMF against exact state probabilities, with no production claims. Then a single approved FEMA run (6 index qubits, 64 segments, 20k nominal, both alphas, seed 7) and seeded repeat. Run a bounded timing pilot across the expensive widths/segments before the grid.

```bash
python scripts/run_one.py --data <fema.npy> --out <unique.csv> --total_shots 20000 --n_index_qubits 6 --n_segments 64 --reps 1 --run_id smoke --alphas 0.95,0.99 --grover_powers 0,1,2,4,8 --shots_per_call 2000 --max_calls 100 --seed 7
```

Require finite outputs or explicit failure, positive measured tail probability, exact comparator and bracket checks, verified actual shot accounting, deterministic replay, no budget overspend, runtime and circuit metrics. Time preprocessing, construction/transpile, execution and postprocessing separately. No timing measured here: e.g. 30s, 2min, 10min per run imply ~12.2h, 48.7h, 243.3h sequential. These are scenarios, not forecasts. Estimate per-cell runtime and memory from the approved bounded pilot; hardware-specific timing is not quantum speedup evidence.

## Analysis / manifest

Record full SHA, dirty status, input/raw/public snapshot and processed hash, exact full config/bounds/factors, seeds and environment, per-stage actual resource use, failed attempts and unique identifiers. Use a separate ledger for mean duplicated across alpha rows. Archive raw empirical, clipped, midpoint-PMF conventional ES, legacy comparator, circuit-aligned target, deterministic encoding bias, and quantum-vs-circuit error. Report signed/absolute/relative errors separately; no calibration using proprietary data. Use predeclared paired analysis where meaningful, report attempted/completed/failed counts, response-surface residuals and uncertainties. Do not tune to desired advantages.

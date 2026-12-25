# Phase 2A review — numerical correctness and bounded experimental readiness

**Review status: corrected deterministic baseline and bounded pilots complete; full campaign not yet ready. No merge.** User independently approved Phase 1 and verified the FEMA input hash. Source revision tested from clean checkout: `e03643b865038b3a3b9e6573f38a8f9ea4131b02`. SHA256 of positive FEMA sample: `28bcac3433249ebe8fe4ee7b8f57f88f0a68393f4e648faa5f55b32ad3acf649`. No proprietary data or old proprietary numerical results used. All pilots use the historic 0.1–99.9 percentile clipping and seed 7; repeated runs are **replays**, not independent statistical repetitions.

## Mathematical and software decisions

See [methods](../phase2a_methods.md) for equations, bug fixes versus method changes, and [manuscript reconciliation](../phase2a_experiment_cli.md) for original-study details. Canonical VaR is the crossing representative, and expected shortfall is q + E[(X−q)+]/(1−alpha); a single measured positive-excess expectation instead of two noisy conditional-tail expectations. If q is the true quantile this integrates exactly one upper tail mass, including fractions of atoms. Otherwise it is an objective at estimated q, not a guarantee that the estimated quantile or ES is correct. Preserve original histogram bounds/edges through every stage, separate binning, encoding and shot-estimator errors, and explicit legacy comparators. No changes to original Phase 1 numeric archives.

## Tests and deterministic verification

- **56 deterministic tests passed before the initial bounded pilot; final deterministic suite 57 passed** (analytical population and weighted PMF metrics, exact atom at VaR, empirical rank boundaries and neighboring floating values, exact CDF and positive excess statevector checks, per-index active-prefix behavior including tied representatives, deterministic Grover identity k=0/1/2/4/8, mock orchestration and resource validation, tiny cap rejection, CLI/manifests).
- Full clean-checkout suite **58 passed**, including the existing finite-shot toy Grover test; Qiskit 2.6.3/Aer 0.18.4, Qiskit Algorithms 0.4.0, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. 13 Qiskit deprecation warnings (comparator/mcx); no test failure. Phase 1 JSON and CSV recomputed byte for byte with explicit historical references. User-provided processed NPY hash matched.
- Three n=6 executions, same seed, including one exact clean-checkout replay: risk estimates, every shot/call ledger entry, and stage diagnostics identical. Runtime/manifest timestamps naturally differ. The other width pilots were made from a working tree based on Phase 1 head; their raw manifests retain that HEAD and dirty flag. All 67 tracked files from the resulting source commit were compared byte-for-byte with the execution tree. Only tests/docs were added while the runtime pilots were underway. The clean replay verifies the actual runtime code at the committed SHA; do not blindly replace raw Git metadata.
- Every returned count matched requested shots; all successful global ledgers reconciled, no duplicated VaR work or cap violation. Every successful TVaR >= its corresponding VaR; no estimates above max support. Nonnegative excess is enforced (roundoff tolerance 10^-12 × support range), not an accuracy guarantee or coverage test.

## Numerical comparisons

Raw mean $36,442.9964 and clipped mean $35,729.4902; raw VaR95/99 $145,000/$250,000; raw TVaR95/99 $244,305.62/$445,080.25 and clipped $230,035.19/$373,728.12. Clipping alone removes about 16.03% of raw TVaR99. All columns below use canonical representatives and integrated TVaR. Units USD.

| n / S / shots | Mean PMF | Mean estimate | VaR95 PMF → estimate | TVaR95 PMF → estimate | VaR99 PMF → estimate | TVaR99 PMF → estimate |
|---|---:|---:|---:|---:|---:|---:|
| 6 / 64 / 20k | 36,423.82 | 36,273.48 | 147,324.89 → 147,324.89 | 230,883.30 → 217,212.16 | 254,443.66 → 254,443.66 | 375,409.23 → 428,193.17 |
| 8 / 64 / 60k | 35,776.57 | 36,420.37 | 143,977.43 → 141,745.79 | 230,276.30 → 229,837.43 | 251,096.20 → 251,096.20 | 374,141.63 → 372,762.29 |
| 10 / 64 / 20k | 35,732.10 | 36,273.48 | 144,814.30 → 144,256.39 | 230,084.86 → 224,237.58 | 250,259.34 → 254,722.62 | 373,815.21 → 315,991.91 |

TVaR99 decomposition (signed USD, separate threshold, encoding and shot-estimator contributions; add to canonical PMF ES):

| n / S | Threshold objective error | Deterministic encoding error | Finite-shot/MLE error | Total vs PMF (%) |
|---|---:|---:|---:|---:|
| 6 / 64 | 0.00 | 0.00 | +52,783.93 | +14.06% |
| 8 / 64 | 0.00 | +283.06 | −1,662.40 | −0.369% |
| 10 / 64 | +1,343.77 | +363.56 | −59,530.63 | −15.468% |

The 8-qubit result is close to *clipped PMF*, not raw loss truth. One seed per setting cannot establish relative performance or rank configurations. The conditional excess intervals (not full ES confidence intervals) contain the encoded objective for the listed 99% cases. Verify full uncertainty in a later study against repeated seeds and explicit coverage criteria; no fixed empirical accuracy guarantee emerged from this pilot. Dense-grid 32,001-point unrestricted likelihood re-evaluation of completed stages found no material difference from the retained local MLE: maximum improvement in log-likelihood less than 0.0001. This is only an offline check on observed counts; the historic narrowed window and local interval remain caveats.

## Resource ledger / runtime

Bounded local Aer timing, single OMP/BLAS thread environment, using exact same public sample. Measured pipeline runtime from run_one (includes state prep, construction, transpilation, simulation and risk aggregation; not initial CLI data/plot work). A/A† weighted work = sum((2k+1)*shots), not equivalent to elapsed time or physical gate cost. Timing caps are whole-process wall time.

| Configuration | Nominal shots | Actual shots | Calls | Weighted A/A† work | Pipeline runtime / result |
|---|---:|---:|---:|---:|---|
| 6/64, seed 7 | 20,000 | 20,000 | 18 | 25,600 | 5.89s |
| 6/64, repeats | 20,000 | 20,000 | 18 | 25,600 | 6.17s; clean 6.26s |
| 8/64 | 60,000 | 58,000 | 45 | 164,400 | 25.48s |
| 10/64 | 20,000 | 20,000 | 26 | 25,600 | 26.93s |
| 8/256 | 60,000 | unknown | unknown | unknown | 100s timeout |
| 10/1024, BBD high-density | 50,000 | unknown | unknown | unknown | 90s timeout |

Five completed pipeline calls, including three identical replays; two time-capped incomplete attempts, not silently discarded. Started manifests are saved. The current per-attempt ledger is only finalized on completion: **actual partial work for timeouts is unknown**, not zero. A streaming per-call checkpoint and transpilation profiling are recommended before campaigning; the two caps are not measured full run times. Some CDF sub-budgets allow only k=0; explicit Grover schedules are truncated by call/shot caps, and a 60k budget may leave 2k unused. No global shot overspend; mean duplicated across alpha CSV rows must be counted once. Runtime depends heavily on segment count and Grover power.

## Proposed final experimental configuration (subject to review)

- Keep original FEMA sample, default clipping and 6/8/10 widths; primary estimator accuracy relative to canonical clipped midpoint PMF; report raw reference, clipping and binning errors plus selected-threshold/encoding vs stochastic errors. Do not claim that this removes clipping bias.
- Study 1: N=20/30/40/50/60/70/80k, 6/8/10 index qubits, exactly 64 segments, 40 reps. Study 2: N=60k, n=8, 2/4/8/16/32/64/128/256 segments, 40 reps. BBD: original manuscript Table 1 rows, 20 reps each; disjoint center seeds; coded density interpretation documented. Both alphas 0.95 and 0.99, Grover MLE explicit powers 0,1,2,4,8, grid 2000, gamma .05, nominal 2k shots/call, global 100-call cap, 70% VaR share for Studies 1/2, 80% in BBD. All actual powers and budgets separately recorded. Distinguish nominal seed pairing from strict identical simulated outcomes across settings.
- Total 1,460 nominal runs, 76.2M upper-budget shots. At 6/26/100 seconds per pipeline, simple sequential scenarios are 2.43h/10.54h/40.56h, **not** a forecast or upper bound. The two high-density attempted runs did not finish within 100s and 90s; high-segment cells prevent defensible full-grid completion-time estimate. If these costs persist, even one 40-repeat 8/256 cell at 100s per run is ~67 minutes and a 20-repeat 10/1024 cell at 90s is ~30 minutes, excluding overhead. Actual run times could be much longer. Profile high-segment circuit construction/transpilation (with unique-call ledger persisted during attempts), test equivalent multiplexed/prefix decompositions or approve a longer bounded pilot, then estimate per-cell runtime. No quantum speedup inference from simulator timing.
- **Review gate:** approve the canonical ES and revised allocation/threshold conventions, the manuscript discrepancies noted in methods/CLI docs, and a follow-up performance plan for the timed-out cells before approving full reproduction. Historical two-oracle TVaR values and old paper results are not comparable to corrected integrated ES without rerun. Nothing merged or launched beyond the bounded pilot.

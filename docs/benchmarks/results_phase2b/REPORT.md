# Phase 2B — FEMA benchmark: final numerical review
25 Dec 2026 UTC | Review branch `benchmark/fema-nfip` | PR #1, unmerged

## Scope and verification

All 1,460 planned simulator pipelines completed: 840 shot-budget, 320 encoding-segment, 300 Box–Behnken. There are 2,920 alpha records and 7,300 unique metric records (one mean, two quantiles and two ES estimates per pipeline). There were no rejected, failed or interrupted campaign attempts, no extra repetitions or silent retries, no unmatched primitive calls, and no per-run budget violations. Every estimate of TVaR was at least its paired VaR (tolerance $1e-6). The full 97-test source regression passed at preflight and after seven between-batch workspace resets. Each recovery used a checksum-verified checkpoint, pinned source/dependencies and identical prefix audit; no work was lost. Four analysis tests pass. Independent recomputation verified all 7,300 signed component decompositions, 220 grouped summaries, input/output consistency and the BBD coefficients.

The actual scientific execution revision is `27db7e1d66b84f99a0d81296c475a712ad663223`. Python 3.12.16; exact dependency freeze, seeds, controller commands, configuration, per-attempt manifests and primitive histories are preserved in the complete evidence archive. The FEMA NfipClaims v3 positive building payment sample contains 2,010,436 observations, SHA256 `28bcac3433249ebe8fe4ee7b8f57f88f0a68393f4e648faa5f55b32ad3acf649`. No proprietary losses were used. The unit is an observed positive building claim payment, not a ground-up loss or annual portfolio aggregate.

The final analysis is strictly postprocessing. Two analysis-only fixes were necessary: use the controller's actual nested planned.json attempt object, require exact equality with the frozen plan, and name the midpoint reference separately from the signed midpoint delta to avoid a CSV key collision. The synthetic fixture now uses the nested schema and checks both midpoint fields. No experimental source, configurations, manifests, samples or estimates were modified.

## Resource totals

| Study | Runs | Nominal shots | Returned shots | Primitive calls | Weighted A/A† applications | Pipeline h |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 840 | 42,000,000 | 40,560,000 | 27,320 | 112,592,000 | 2.587 |
| 2 | 320 | 19,200,000 | 18,560,000 | 14,400 | 52,608,000 | 0.930 |
| 3 | 300 | 15,000,000 | 14,520,000 | 9,420 | 35,432,000 | 0.827 |
| Total | 1,460 | 76,200,000 | 73,640,000 | 51,140 | 200,632,000 | 4.344 |

96.64% of nominal shots were actually returned. Grover-weighted work is sum of (2k+1) times returned shots, not a physical gate count or wall-clock speedup. Total subprocess serial time was 17,390.54 s (4.831 h), excluding scheduling gaps, checkpointing/recovery and analysis. This was substantially faster than the 13 serial-hour planning allowance; timings vary with host and are not a hardware or scaling claim.

## Classical references (USD)

| Reference | Mean | VaR95 | VaR99 | TVaR95 | TVaR99 |
|---|---:|---:|---:|---:|---:|
| Raw | 36,442.996 | 145,000 | 250,000 | 244,305.619 | 445,080.249 |
| Winsorized 0.1–99.9% | 35,729.490 | 145,000 | 250,000 | 230,035.193 | 373,728.117 |
| 6 index qubits | 36,423.822 | 147,324.892 | 254,443.664 | 230,883.302 | 375,409.233 |
| 8 index qubits | 35,776.573 | 143,977.430 | 251,096.203 | 230,276.301 | 374,141.632 |
| 10 index qubits | 35,732.105 | 144,814.296 | 250,259.337 | 230,084.858 | 373,815.213 |

Canonical reference = clipped midpoint distribution at each width. Clipping alone removes $71,352.13 (16.03%) from raw ES99. The 6/8/10-qubit midpoint discretization then adds $1,681.12/$413.51/$87.10 relative to clipped ES99. Increasing qubits does not remove clipping loss. Raw-reference relative errors are secondary, not evidence of simulator accuracy.

## Study 1: shot-budget sensitivity

40 paired seeds per cell; 6, 8 and 10 index qubits; 64 segments; nominal 20,000 to 80,000 shots by 10,000. Medians [Q1, Q3], absolute relative midpoint errors (%) for endpoints:

| Index q | Shots | Mean | VaR95 | VaR99 | TVaR95 | TVaR99 |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 20k | 1.737 [0.502,2.787] | 3.030 [0,6.059] | 0 [0,0] | 3.351 [1.587,6.198] | 7.487 [3.304,10.738] |
| 6 | 80k | 0.318 [0.227,0.432] | 0 [0,1.515] | 0 [0,0] | 0.338 [0.198,0.571] | 0.604 [0.350,1.020] |
| 8 | 20k | 1.724 [1.099,2.555] | 3.100 [1.550,4.650] | 0 [0,1.778] | 4.410 [2.578,6.821] | 5.441 [2.906,10.792] |
| 8 | 80k | 1.769 [1.471,2.116] | 1.550 [0,1.550] | 0 [0,0] | 0.526 [0.337,0.693] | 0.464 [0.184,0.837] |
| 10 | 20k | 1.755 [0.976,2.683] | 4.238 [1.830,8.187] | 2.341 [0.223,10.255] | 3.488 [1.684,5.456] | 6.340 [3.033,12.247] |
| 10 | 80k | 1.896 [1.597,2.243] | 1.541 [1.156,2.408] | 0 [0,0] | 0.534 [0.298,0.794] | 0.700 [0.475,0.972] |

TVaR errors clearly decline between endpoints. The fixed 64-segment mean is exact-encoding at 6q but approximate at 8/10q, so mean error plateaus at ~1.8% there. Do not claim monotonic improvement in every cell or a formal scaling exponent. VaR99 often selects the discrete bin exactly at a probability atom; median zero is not a perfect continuous quantile guarantee.

## Study 2: encoding segments

40 paired seeds, eight index qubits, 60k nominal (58k returned per run). Key medians (%) against midpoint:

| Segments | Mean | TVaR99 | TVaR99 vs raw |
|---:|---:|---:|---:|
| 2 | 304.238 | 3.585 | 18.952 |
| 4 | 124.137 | 1.630 | 16.834 |
| 8 | 50.025 | 0.916 | 15.362 |
| 16 | 18.815 | 0.831 | 15.764 |
| 32 | 6.188 | 1.107 | 16.012 |
| 64 | 1.769 | 1.041 | 16.129 |
| 128 | 0.424 | 1.107 | 16.197 |
| 256 | 0.256 | 1.107 | 16.209 |

Mean improves dramatically with segment count; the 2-segment deterministic encoding produces +$108,824.6 mean bias; 256 segments remove encoding bias and leave sub-percent finite-shot error. VaR is independent of these value encodings: median VaR95 2.325% [1.550,3.100], VaR99 median and IQR zero (272/320 exact midpoint selections; not all zero). TVaR99 plateaus nonmonotonically around 1% after 8–16 segments; positive and negative encoding effects can cancel stochastic error. At 256 segments, ES99 median midpoint error 1.107% [0.458,1.792]; raw error 16.209%. This comparison illustrates the preprocessing/estimation distinction particularly clearly.

## Study 3: Box–Behnken

Preserve the manuscript's 15 coded rows (20 repeats each, 60 center repeats divided into 3 disjoint blocks). x1 = nominal shot budget, x2 = index width, x3 = width-dependent coded segment factor; rows 9–10 follow the historical table, not a simple continuous density formula. The response is natural log of each cell's median absolute relative canonical TVaR99 error (fraction, not percent). For log only, floor at 1e-12; zero/floored medians = 0; no rows excluded. The full quadratic has rank 10 (13 unique coded settings, 15 row medians), residual df 5, pure error df 2, lack-of-fit df 3. Descriptive log R² 0.9738; residual SS 0.319536, pure-error SS 0.029659, lack-of-fit SS 0.289877, F ratio 6.5158. Raw-scale response sensitivity R² 0.9976, descriptive F 2.1095. No inferential p-values: the design reuses seed blocks across rows 1–13, and row medians are not independent homoscedastic observations. Bootstrap resamples shared seed indices jointly, separate center blocks at rows 14–15; percentiles are sensitivity, not validated coverage.

Dominant log coefficient is nominal shots x1 = -1.1733 (paired bootstrap percentile interval [-1.3885,-0.9429]); x2 = -0.1019, x3 = +0.0846, with intervals crossing zero. Do not interpret these as statistically significant effects or extrapolate a continuous optimum. Best observed median is row 6 (80k/8q/4 segments), 0.706%; worst row 1 (20k/6q/8 segments), 14.453%. This is an observed comparison, not a recommendation to optimize all risk metrics: the low mean fidelity at 4 segments makes row 6 unsuitable as a general-purpose estimator. Center medians 2.966%, 3.073%, 2.450%.

## Error decomposition and manuscript changes

Per-run signed dollar closure uses:
raw → clipped → midpoint → exact objective at estimated threshold → encoded objective → estimated risk.
The terms isolate preprocessing, discretization, threshold-selection effect, deterministic encoding and finite-shot error. For mean the threshold term is zero. VaR uses exact CDF encoding; its last term includes total noisy search error, not a fictitious independent dollar error for each bisection measurement. TVaR uses the exact positive excess at the chosen (possibly noisy) threshold, then compares encoded and estimated excess. Componentwise medians need not sum to median total error; the individual signed terms close exactly within floating-point tolerance.

1. Replace all proprietary dataset descriptions/references and figures with FEMA payment provenance plus raw/clipped/midpoint table; clarify claim- and coverage-limited interpretation. Keep the historical clipping configuration and prominently quantify the resulting 16.03% raw ES99 reduction.
2. Replace the strict conditional-tail TVaR definition with integrated quantile expected shortfall, q + E[(X-q)+]/(1-alpha) at a true quantile, correct for atoms. Explain that evaluating exact excess at estimated q incurs threshold error. Distinguish this estimand correction from implementation fixes.
3. Document corrected histogram edges/representatives, boundary CDF threshold handling, exact indicator encoding, support restriction for positive excess, and actual budget accounting. Describe equivalent multiplexor/dyadic comparator and reuse/cache optimization without claiming a different estimator or hardware advantage. Document the actual local MLE window .225*pi/(2*kmax+1) and its local rather than globally guaranteed intervals.
4. Use the approved Study 1 64-segment/Study 2 60k nominal settings; report actual shots and weighted applications separately, seeds, medians and interquartile ranges. Replace overly broad monotonic accuracy or qubit claims with conditional findings above. Zero median VaR errors reflect discrete atoms and must not be sold as continuous-market precision.
5. Revise response-surface analysis: use the exact historical coded table, log median-error response, rank/df and descriptive diagnostics, paired-seed sensitivity, raw-scale response sensitivity; omit unsupported inferential p-values and continuous optimum claims.
6. Keep simulator-based evidence distinct from hardware performance or classical Monte Carlo speed/accuracy comparisons; the paper establishes reproducible estimator behavior, not quantum advantage.

## Artifact guide

- `metric_rows.csv`, `metric_summary.csv`: complete estimates, classical references, components and median/Q1/Q3/IQR by design and metric (errors are fractions; figures use percentages).
- `cost_rows.csv`, `cost_summary.csv`: actual resource and runtime records.
- `bbd_fit.json`, `bbd_coefficients.csv`: response surface, bootstrap and sensitivity.
- Seven vector PDFs plus corresponding 300-dpi PNGs: both canonical and raw comparisons, BBD diagnostics, coded slices, signed component figure.
- `analysis_manifest.json`: exact input/output hashes and analysis source/data revision. Full evidence includes raw attempt ledgers, per-attempt timeouts, all controller checkpoints, version lock and test logs.
- Review gate: no merge or Overleaf edits. Recommend independent review of the archive and final numerical/methodological results before manuscript changes.

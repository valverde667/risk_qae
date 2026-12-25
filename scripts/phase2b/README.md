# Phase 2B final analysis (read-only campaign input)

Use the frozen campaign environment or a compatible environment with NumPy and
Matplotlib. Run only once all 1,460 attempts are validated:

```bash
PYTHONPATH=/path/to/phase2b_environment MPLCONFIGDIR=/path/to/writable/cache \
  python analyze_phase2b.py /path/to/campaign_archive /path/to/new_analysis_directory
```

The script refuses missing/duplicate/extra design cells or attempt directories,
nonvalidated attempts, incomplete/duplicate alpha rows, inconsistent CSV/manifest,
wrong frozen SHA, wrong dataset hash, altered study settings, and mismatched
validated primitive counts. It does not invoke quantum code. The full 1,460
synthetic-attempt fixture is tested without real simulator work.

## Tables and figures

- `metric_rows.csv`: five metrics per pipeline (mean once, VaR/TVaR at both
  alpha levels), dollar and relative errors, raw/clipped/midpoint_reference values (midpoint is the signed discretization delta),
  selected-threshold exact objective, encoded target and estimate.
- `metric_summary.csv`: median, first/third quartiles, IQR at each setting
  for absolute relative midpoint and raw errors and signed dollar components.
  Componentwise medians need not close; individual-run signed components do.
- `cost_rows.csv` and `cost_summary.csv`: actual validated shots, unique
  circuit calls, Grover-weighted A work, wall runtime. The duplicated mean
  and whole-pipeline resources in two alpha CSV rows are counted only once.
- PNG and vector PDF panels for Studies 1 and 2, separate midpoint-primary
  and raw-secondary error comparisons, median+IQR; signed components for
  99% TVaR at eight index qubits; Study 3 diagnostic and coded response slices.
- `bbd_coefficients.csv` and `bbd_fit.json`: descriptive full quadratic on
  log of per-design-row median absolute relative 99% TVaR error against
  canonical midpoint; rank, conditioning, residuals and pure-error/lack-of-fit
  partition; raw-scale sensitivity; paired seed-block bootstrap coefficients.
  Floor errors below 1e-12 only for log response, count affected design rows,
  report raw-scale fit separately. Median-level expected df 5 residual,
  2 pure error (three separate center-row medians), 3 lack of fit
  (13 distinct coded settings minus rank 10). Run-level fit is supplemental,
  not a replacement for the historical median-level response.
- `analysis_manifest.json`: source/data/script hashes, analyzed artifact hashes,
  output hashes, counts and aggregate resource checks.

The signed dollar decomposition is raw→winsorized→midpoint→exact objective
at selected threshold→encoded objective→estimate. For mean the threshold
component is zero. For VaR, the CDF is exact and final estimate minus
canonical midpoint VaR is a noisy-search term; no per-step shot error is
pretended to be an independently additive dollar quantity. For TVaR,
exact positive excess at the noisy threshold is separated from exact
quantile ES, deterministic encoding effects, and finite-shot difference.
Empirical sample risk conditional on positive building claims is not
calendar aggregate loss or uncensored ground-up loss.

Box–Behnken rows 1–13 share nominal seed labels and rows 14/15 have disjoint
center seed blocks. The bootstrap draws shared seed indices across rows
1–13, separately draws indices for rows 14/15. These coefficient percentiles
are sensitivity summaries, not confidence coverage established under
independent homoscedastic residuals. The F ratio and sums of squares are
descriptive; no inferential p-values or extrapolated optimum are reported.
x3 is a width-dependent coded segment factor, not a single physical segment
count. The surface slices are in coded units inside the plotted slice and
do not represent directly executable continuous configurations.

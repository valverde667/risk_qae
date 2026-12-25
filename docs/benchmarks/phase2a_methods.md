# Phase 2A: Numerical correctness and experimental readiness

## Canonical estimand

The empirical loss is positive building payments. Historical winsorization (0.1%,99.9%) and uniform midpoint PMF remain the experimental baseline. Define q as inverse CDF inf{x:F(x)>=alpha}. For a discrete distribution,
```
ES_alpha = (1/(1-alpha)) integral_alpha^1 Q(u) du
         = q + E[max(X-q,0)]/(1-alpha).
```
The formula treats atoms at VaR fractionally; e.g. P(X=1,3,9)=(.1,.8,.1), alpha=.8, q=3 and ES=6, not E[X|X>=q] or E[X|X>q]. For any q, the displayed positive-excess objective upper-bounds true ES and is minimized at a quantile. A noisy estimated q yields an objective evaluated at that estimated q, not an exact quantile or guarantee of true ES. With finite shots, sampling noise may also dominate, especially divided by 1-alpha.

## Classification of changes

- **Bug fixes:** carry the same DiscretizedDistribution (original bins, values, bounds, PMF) through all stages rather than reconstructing from representative min/max. Match reported VaR representative to oracle threshold, preserve bracket separately, correct deterministic bisection adjacency and first-bin behavior, handle integer count CDF grid boundaries. Explicit named upper-edge and crossing-bin-exclusion historical comparators preserve Phase 1 diagnostics.
- **Methodological change:** one positive-excess oracle replaces tail probability / tail numerator ratio. Tail mass is known 1-alpha; the legacy result fields now represent integrated tail numerator/mass, probability shots=0, component shots measure positive excess. For piecewise-prefix, average objective probabilities over the active parts of nominal prefixes (unweighted, as for prior mean encoder) and split crossing prefix into exact disjoint dyadic suffix controls. Nonpositive values never receive excess probability. Segment count remains a nominal density factor; physical gate complexity of a crossing prefix can differ. Exact table encodes every value. Deterministic exact-vs-encoded probabilities/expectations are recorded, including bias at the selected q; an approximate oracle is not the exact target merely because it runs many shots.
- **Bug fixes:** global allocation caps and unique ledger; TVaR results expose VaR work for backward compatibility but pipeline counts it only once. Every primitive call checks returned count totals and records power, requested/returned shots, counts and seeds. Weighted preparation/inverse-preparation work counts (2k+1)*shots per Grover experiment (stated convention, not total gate count). Report actual vs nominal cost and unused shots. Explicit powers preserved; unspecified auto schedule capped at [0,1,2,4,8] (algorithmic safety choice). Regenerate budgets per stage but not across alpha cells. A single seeded backend per pipeline spawns deterministic distinct simulator and transpiler children and explicitly transpiles to Aer; external backends are not assumed seedable.
- **Methodological change:** use true register-width worst-case binary-search depth (6/8/10) rather than dividing each VaR share by 32 regardless of width. Reserve budget for excess and enforce global call caps. Search point-estimate directions match historical implementation fallback, not manuscript conservative fallback. Early stop when enabled remains conditional on local approximate CI; the supplied study configs have no epsilon target. Explicit finite powers may be truncated by allocated shots/calls; low CDF sub-budgets can execute only k=0. This changes actual cost even with unchanged nominal grid. Do not describe it as a direct replication of old shot curves.
- **Methodological change:** center BBD seeds now disjoint blocks, while noncenter seed labels are paired across settings. See manuscript reconciliation; no retuning after observing pilot results.
- **Reporting:** no clipping change, no proprietary data. Keep raw, winsorized, canonical midpoint, legacy upper-edge/exclusion, index-tail and selected-threshold exact/encoded objective separate. Quantile error shifts the ES objective; deterministic encoding error and finite-shot error are different. Pointwise excess CIs conditional on the selected q (local MLE interval) omit quantile uncertainty and do not establish full ES coverage. TVaR>=VaR follows algebraically from nonnegative excess; absolute 1e-12*range is allowed solely for negative numerical roundoff; estimates beyond support are flagged, not silently clipped. Validate coverage and robustness separately if required.

## Verification gate

Run deterministic regressions with Qiskit/Aer installed (import and statevector calculations only; no finite-shot execution):
```bash
python -m pytest -q tests/test_phase2_classical.py tests/test_phase2_oracles.py tests/test_phase2_runner.py tests/test_phase2_pipeline.py tests/test_experiment_cli.py tests/test_stage1.py tests/test_stage2_imports.py tests/test_fema_diagnostics.py tests/test_prepare_fema.py
```
Then bounded shot-based tests/pilot only; no full study until approval. Preserve Phase 1 archived artifacts; the validation script explicitly invokes historical comparators for the old archive.

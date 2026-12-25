# Phase 1: FEMA NFIP public paid-building benchmark

Scientific question: quantify risk metrics on positive **building claim payments** and estimate the classical distortion introduced by the existing histogram representation. No quantum experiments are performed in this phase.

## Source and estimand

- Official catalog: https://catalog.data.gov/dataset/fima-nfip-redacted-claims-openfema (older v2 entry).
- Current official registry: https://www.fema.gov/api/open/v1/OpenFemaDataSets ; dictionary https://www.fema.gov/api/open/v1/OpenFemaDataSetFields ; data https://www.fema.gov/api/open/v3/NfipClaims .
- The selected fields are record ID, amountPaidOnBuildingClaim, amountPaidOnContentsClaim, totalBuildingInsuranceCoverage, and totalContentsInsuranceCoverage. This is a complete enumeration of the registry's records subject to the documented snapshot checks, not a claim-event or policy-period join. Only the selected fields are retrieved; do not call this an acquisition of every raw column.
- The v3 data dictionary describes the payment fields as amounts paid in dollars and notes negative entries can occur on reissued checks. No net-field conversion or adjustment matching is performed. Records with zero, negative, missing or nonfinite building payments are excluded from the primary *conditional positive paid severity* sample, counted separately, and not imputed. Distinct IDs are retained even when payments coincide; nonunique IDs or incomplete pages stop processing. A unique record ID does not establish one economically independent catastrophe, policy or occurrence. Contents and reported coverage values are preserved, including missing values, as separate aligned arrays; no combined loss used yet.
- Nominal historical paid dollars, not inflation-adjusted, ground-up or incurred losses. Reported limits and positive payments equal to/above them are diagnostic flags, not rules for deleting or truncating actual payments. Heterogeneous coverage limits, underwriting, policy terms and claim settlements affect the tail. No proprietary data, no calibration to a proprietary distribution, no inference about all catastrophe losses, portfolio annual aggregates, or severity of unpaid claims.

## Commands

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[quantum,dev,benchmark]'
python scripts/prepare_fema.py --raw-dir data/fema/raw --out-dir data/fema/processed
python scripts/validate_fema.py --data data/fema/processed/fema_building_positive.npy --source-manifest data/fema/processed/fema_manifest.json --output runs/fema_classical
python -m pytest -q tests/test_prepare_fema.py tests/test_fema_diagnostics.py tests/test_stage1.py
```

Qiskit is installed only because the legacy package import graph requires it; no circuit construction or backend execution is used in this validation. Keep output dirs new and keep raw/processed data outside Git. To recompute on the preserved API snapshot, invoke the prepare script with `--reuse` and a new output dir. A fresh retrieval may see a newer release; the retrieval manifest records registry refresh/hash, record count, query parameters, per-page SHA-256 and output checksums. With mutable upstream API, matching registry before/after plus ordered unique IDs and counts is a consistency check, not a transactional snapshot guarantee. The archived selected-field pages enable exact offline replay.

## Error decomposition

Let X denote the empirical paid-severity sample; VaR is the inverse empirical CDF and TVaR is the integrated upper quantile mean at each alpha, including fractional mass at the crossing atom. Count strict exceedances, ties and inclusive exceedances separately. All empirical statistics use population moments with skewness and excess/Pearson kurtosis explicitly labeled. These are descriptive, not iid sampling confidence intervals.

Default repository bounds winsorize to the 0.1 and 99.9 percentiles, then the unmodified HistogramDiscretizer uses 2^n equally wide bins with midpoint support. The sensitivity run uses full-range bounds, no winsorization. Use identical raw observations for n=6,8,10. For each risk metric, subtract in stages:

1. winsorized raw sample minus original raw sample = clipping effect;
2. exact count-weighted bin midpoint metric minus winsorized sample = binning effect;
3. legacy paper/code reference minus midpoint metric = reference convention effect;
4. future quantum minus appropriate deterministic circuit/algorithm target = estimation effect (not measured here).

For VaR, current classical code returns the crossing bin's upper edge rather than representative midpoint. Legacy TVaR conditions on midpoint >= upper edge (crossing bin excluded); the circuit-aligned index-tail helper includes crossing bin. Neither generally equals integrated-quantile TVaR under atoms. If the legacy tail is empty, the code substitutes max midpoint; flag it. Report each convention and its mass, not merely a percentage. No change to existing estimators is made; see Phase 2 plan for further deterministic encoding and accounting checks.

Outputs include the acquisition and validation manifests, exact numeric summary, signed error CSV and reproducible linear/log histograms, empirical CDF/CCDF and discretization comparison figures. Plot decimation affects display only; all metrics use every retained value.

The initial retrieval used the exact acquisition-script snapshot in
`docs/benchmarks/provenance/prepare_fema_acquisition_snapshot.py`; subsequent
preparation uses the hardened script (additional overwrite and Git checks).
The manifest records both hashes. Use the hardened script for new retrievals.

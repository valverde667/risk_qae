# Risk QAE Phase 1 — FEMA NFIP validation report

**Status: complete for review; no quantum runs.** Acquired 24 Dec 2026 MST (25 Dec UTC). Executed from clean Git checkout `6434399ea1f1470f6a0309c48c93787a7369dd38` on Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8.

## Provenance and selection

The supplied Data.gov catalog entry referred to retired v2. Current OpenFEMA registry lists **NfipClaims v3**, refreshed 16 Nov 2026 19:24:11.425 UTC (registry hash ce2836f2ae208d9537f61d53b1fae7f404df0598). Official bulk CSV/Parquet requests returned HTTP 403 in this environment; the official v3 API worked. Retrieved **every registry-listed row**, projected to five fields (unique record ID, building and contents payments, building and contents coverage), in 28 ordered pages. Registry snapshot key verified before and after, counts and strictly increasing IDs checked, and page bytes hashed. No geographical or personal fields downloaded. Retrieval 25 Dec 2026 02:31:10–02:33:24 UTC. See [methods](../fema_phase1.md) and manifests.

| Field classification | Building | Contents |
|---|---:|---:|
| Positive | 2,010,436 | 993,031 |
| Zero | 151,973 | 1,169,411 |
| Negative | 80 | 47 |
| Missing/nonfinite | 568,575 | 568,575 |
| Total | 2,731,064 | 2,731,064 |

No duplicate record IDs; do not collapse identical amounts or infer unique claim/policy/event identity. Positive building payments are the primary conditional severity sample; payments are nominal historical USD. Negative amounts may reflect reissued checks, per the dictionary; no transaction-netting or reinvention of missing values. Contents and reported coverage retained aligned for later work. Zero building payments excluded, no proprietary inputs.

Among positive building payments, 2,010,230 have positive finite coverage; 206 lack it; 189,745 equal reported coverage and 2,442 exceed it. Contents corresponding counts: 985,501, 7,530, 228,758, 2,441. Keep values, flag discrepancies; do not clamp to limits or assume every high payment is erroneous. For instance, the largest building payment ($10,741,476.93) is paired with reported building coverage $49,262,000. A post hoc diagnostic excluding above-reported-limit building payments gives mean $36,396.65 and 99% TVaR $444,477.70 (not the primary sample and not a prescription to exclude them). Exact reproduction snippet: load aligned component NPZ, let b=building, l=building_limit and mask=positive_building_mask; compare max paired value and apply mask & ~(isfinite(l)&(l>0)&(b>l)) to `stats` in the validation script. Count strict thresholds with `(b[mask]>threshold).sum()`.

## Raw sample: descriptive classical reference

| Quantity | Value |
|---|---:|
| n | 2,010,436 |
| Minimum | $0.01 |
| Median | $12,066.57 |
| Q1 / Q3 (linear quantiles) | $3,424.40 / $44,187.21 |
| Maximum | $10,741,476.93 |
| Mean | $36,443.00 |
| Population variance (USD²) | 5,769,665,335.94 |
| Population SD | $75,958.31 |
| Skewness (population moment) | 24.35188 |
| Excess / Pearson kurtosis | 1,825.6334 / 1,828.6334 |

| Confidence | VaR | Integrated-quantile TVaR | Strict > VaR | Equal VaR | Inclusive ≥ VaR | Fractional upper-tail mass |
|---|---:|---:|---:|---:|---:|---:|
| 95% | $145,000 | $244,305.62 | 100,509 | 195 | 100,704 | 100,521.8 |
| 99% | $250,000 | $445,080.25 | 14,178 | 19,276 | 33,454 | 20,104.36 |

There are 2,420 payments strictly above $500,000, 881 above $1M, 280 above $2M, 26 above $5M and 2 above $10M. At VaR99 the large $250k atom means that strict and inclusive conditional means are NOT standard TVaR. Fractional mass at that threshold matters.

## Discretization and clipping (no quantum execution)

Default clipping percentiles (0.1, 99.9) give bounds $36.58 to $571,336.70; 2,009 and 2,011 observations are below/above those bounds. Winsorized mean = $35,729.49; TVaR95 = $230,035.19; TVaR99 = $373,728.12. VaR remains unchanged at both levels. Thus clipping alone lowers TVaR99 by **16.03%**. Midpoint mean/quantile/integrated TVaR and legacy references differ.

### Existing bounds (midpoint PMF, standard estimands; USD)

| Qubits | Width | Mean | VaR95 | TVaR95 | VaR99 | TVaR99 |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 8,926.56 | 36,423.82 | 147,324.89 | 230,883.30 | 254,443.66 | 375,409.23 |
| 8 | 2,231.64 | 35,776.57 | 143,977.43 | 230,276.30 | 251,096.20 | 374,141.63 |
| 10 | 557.91 | 35,732.10 | 144,814.30 | 230,084.86 | 250,259.34 | 373,815.21 |

### Full-range sensitivity (no clipping; USD)

| Qubits | Width | Mean | VaR95 | TVaR95 | VaR99 | TVaR99 |
|---:|---:|---:|---:|---:|---:|---:|
| 6 | 167,835.58 | 91,873.57 | 83,917.80 | 243,033.16 | 251,753.38 | 425,705.19 |
| 8 | 41,958.89 | 44,550.23 | 146,856.14 | 238,676.94 | 230,773.93 | 436,361.31 |
| 10 | 10,489.72 | 37,240.59 | 141,611.28 | 243,653.32 | 246,508.51 | 443,701.77 |

The full range avoids clipping bias but a very high maximum widens uniform bins dramatically; at six qubits its mean is over twice the raw mean. Default 10-qubit midpoint TVaR99 is about $87 above the *clipped* sample TVaR, yet $71,265 below the *raw* reference. Increasing index width cannot recover removed tail mass.

### Repository reference-definition discrepancy at 99% (default bounds)

| Qubits | Legacy VaR upper edge | Legacy TVaR crossing bin excluded | Index tail including crossing bin | Legacy tail mass / index tail mass |
|---:|---:|---:|---:|---:|
| 6 | $258,906.95 | $431,983.11 | $327,030.08 | 0.6813% / 1.6665% |
| 8 | $252,212.02 | $426,938.51 | $324,930.66 | 0.6997% / 1.6665% |
| 10 | $250,538.29 | $425,783.07 | $324,400.09 | 0.7039% / 1.6665% |

The legacy reference and index-tail helper do not estimate the same event; neither generally measures the upper exactly 1% mass. The legacy number can mask clipping bias via offsetting convention bias. Do not attribute differences to quantum estimation. Phase 2 must resolve or explicitly document these target definitions and the other static implementation checks in the plan; no silent quantum algorithm modifications.

## Reproduction / approval

- [Acquisition manifest](fema_manifest.json) records exact page digests and processed artifact hashes; [validation manifest](manifest.json) identifies tested clean code and input checksum. Samples match independent preprocessing byte-for-byte. Eight targeted tests passed from clean branch checkout. The numerical JSON, CSV and validation manifest were identical on repeat execution. Numeric outputs: [JSON](classical_metrics.json), [CSV error decomposition](discretization_errors.csv). Data, figures and raw selected-field API archive delivered separately; the public repository contains code and aggregate summaries only.
- Input `fema_building_positive.npy`: float64 1D, SHA256 `28bcac3433249ebe8fe4ee7b8f57f88f0a68393f4e648faa5f55b32ad3acf649`. Compatible with run_one.py's loader; no quantum execution. Component NPZ SHA256 `74b49833593790c0780f067ec54e792a34e63afabbe9269519701886bbe81a97`.
- Decisions needed: retain winsorization as historical pipeline with explicit clipped target vs approve modified bounds experiment; choose correct actuarial TVaR comparison and account separately for existing reference/circuit conventions; approve a bounded smoke-test budget and manuscript-settings reconciliation before 1,460-run campaign. Full-range sensitivity is not a selected replacement. No real-world catastrophe-model validation or quantum advantage claim.

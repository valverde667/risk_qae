# Phase 2B — preflight and production gate

25 December 2026 UTC. Phase 2A.1 was independently approved. The full campaign is authorized, not a merge.

## Frozen implementation and inputs

- Clean source revision `27db7e1d66b84f99a0d81296c475a712ad663223`, tree `a86ffa08b477faef38d048c2de0c3b47ef0fb064`. Later archive commits do not change execution source.
- FEMA positive building claim payment sample: 2,010,436 observations; SHA-256 `28bcac3433249ebe8fe4ee7b8f57f88f0a68393f4e648faa5f55b32ad3acf649`. No proprietary calibration; no raw or processed data committed.
- Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Qiskit 2.6.3, Aer 0.18.4, Qiskit Algorithms 0.4.0; isolated target environment, pip check clean; full freeze retained in checkpoint. 97 tests passed (91 SDK deprecation warnings) on exact clean revision; controller and final analysis each passed four fixture tests.
- Optimized equivalent circuits/cache 32, canonical integrated-quantile expected shortfall, historical 0.1/99.9 percentile clipping, clipped midpoint risk primary, raw empirical separately.
- Study design 840/320/300 with 76.2M nominal shots, approved deterministic shared seed blocks. Each attempt uses an immutable uniquely keyed directory, pipeline-level timeout 180 s, real per-call ledger. Controller validates exact identity, configuration, hashes, counts, caps, fixed compiler seed, distinct simulator seeds, ES>=VaR; stops on incomplete/failed attempts. Independent rank-expanded reference and ledger audit after batches. All runs counted once including six production gate runs.

## Verified production gate

| Study/cell | Nominal shots | Actual shots | Calls | Weighted A work | Pipeline seconds |
|---|---:|---:|---:|---:|---:|
| S1 6q/64 | 20,000 | 20,000 | 18 | 25,600 | 1.81 |
| S1 8q/64 | 50,000 | 50,000 | 27 | 134,000 | 5.67 |
| S1 10q/64 | 80,000 | 74,000 | 55 | 250,800 | 26.19 |
| S2 8q/2 | 60,000 | 58,000 | 45 | 164,400 | 7.46 |
| S2 8q/256 | 60,000 | 58,000 | 45 | 164,400 | 7.73 |
| BBD row 12 10q/1024 | 50,000 | 50,000 | 29 | 118,000 | 11.27 |
| **Total** | **320,000** | **310,000** | **219** | **857,200** | **60.12** |

All six completed at seed 7 with exact resource validation, independent classical references and ES>=VaR. The two high-density final Phase 2A.1 pilot cells reproduced prior published numerical risk/reference fields and aggregate resources exactly. Wall time of the six-run controller ~66.3 s; current execution faster than prior conservative timing scenario, conditional serial projection near 3.46 hours from six representative attempts, not a guaranteed estimate. Continue bounded batches, stop on material slowdown (illustrative projected serial process time >15.6h), numerical/accounting failure, or per-attempt timeout. Initial checkpoint SHA256 `83f743fff3739274340476f1b6a5b65c810beaadd3e1a108e53a58516edfd85c`.

## Reproduction artifacts

The controller and its tests and final analysis are archived under `scripts/phase2b/`. The frozen campaign's actual input/environment design metadata, exact execution commands, attempt manifests, resources, result CSVs, complete hashes and independently audited checkpoints are retained separately; final analysis refuses an incomplete or duplicate design. Production source stays frozen even as review documents are published. No merge or manuscript changes before review.

The controller is configured for the locked production workspace/preflight and refuses changes to that identity. To reconstruct on another system, restore the frozen checkout/environment and data, regenerate and independently verify the preflight, then explicitly document new execution environment/controller revision rather than silently treating it as the original campaign. 

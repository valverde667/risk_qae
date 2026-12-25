# Risk QAE Phase 2A.1 — performance and equivalence review

**Recommendation:** approve the optimized implementation for a controlled Phase 2B execution only after review. Both high-segment configurations that previously timed out now finish under the prior caps (final clean fixed-compiler policy: 17.97s and 28.85s pipeline runtime, 20s and 31s whole-process). No full campaign or merge performed.

Final tested source: `1df3244a7242a53513ec1b306a78bd29903d8225` (clean checkout). Shared-preparation intermediate: `97dfa3ebb1e0c2bcc77e5dd5711137f29854fc9a`. Initial circuit/cache revision: `8698b7134fe71e645e3e1ba5b2a01e6071777cd3`. Legacy Phase 2A: `279d881a32a1a4ca8c962680162b2ca9f0338486`. FEMA sample SHA256 unchanged: `28bcac3433249ebe8fe4ee7b8f57f88f0a68393f4e648faa5f55b32ad3acf649`. All test/pilot inputs synthetic or this public sample. Python 3.12.16, Qiskit 2.6.3/Aer 0.18.4, Algorithms 0.4.0, NumPy 2.3.5, local Linux Aer with OMP/BLAS each set to one thread. Timings are local simulator work, not hardware performance.

## 1. Equivalent circuits — no estimator change

- Uniformly controlled RY multiplexors replace individually multi-controlled rotations, preserving every encoded prefix mean and the strict-positive excess suffix. Dyadic indicator circuits preserve exact CDF truth values. Same normalized PMF, clipping, representative VaR, positive-excess ES, Grover powers, MLE and shot allocations. Explicit legacy paths retained.
- Reuse one validated immutable state-preparation artifact throughout a pipeline, and CDF problem specifications only when identical threshold indices recur. No stored measurement or stochastic estimate reused.
- 91 deterministic regressions passed for initial optimized code; 95 passed after shared-preparation equivalence checks; the existing stochastic toy passed, and 24 targeted runner/cache/durability tests passed after the final seed fix (including one new regression). Exact complex-operator comparison across all small-register thresholds/prefix boundaries; randomized 6/8/10-qubit PMFs (including zero-mass bins and atoms), per-index joint probabilities and Grover amplification compared with analytic sin²((2k+1)theta), high 10/full segments checked against exact per-index positive-excess probabilities. Fresh/reused artifact statevectors and Grover states match, mismatch PMF rejected. Tolerances up to 2e-9 absolute. Legacy 10/full CDF is checked through truth-table/math and smaller full-unitary tests, not direct dense high-unitary materialization.
- In synthetic basis(u,cx), opt-level 0 oracle-only probes, n=10, 64-segment mean uses 3,584→64 CX gates (depth 4,874→97); n=10 CDF at index 515 uses 186,792→43 CX (depth 141,376→70). These are oracle-only counts, not complete Grover circuit counts. Full optimized 10/1024 mean uses 1,024 CX. All five paired FEMA single-k probes that completed under both modes returned identical 2,000-shot counts with the same seed; three legacy probes timed out, all eight optimized probes completed. See the paired profiles and [methods](../phase2a1_optimization.md).

## 2. Independently timed high-segment oracle probes

2,000 shots, same dataset, powers and local target. Construction = oracle + Grover construction + amplified assembly. Compile is transpilation; simulation includes primitive job submit/result. Postprocessing is the likelihood calculation for the single-k probe, not a standalone valid risk estimate. Times seconds, rounded; legacy timeout lacks a completion time for interrupted stage. These are representative one-call probes, not full pipeline runs.

| n/segments, probe | Legacy construction / compile / sim / post | Optimized construction / compile / sim / post | Whole-process elapsed legacy → optimized |
|---|---|---|---|
| 8/256 mean k0 | 0.58 / 0.70 / 4.84 / <0.01 | 0.29 / 0.23 / 0.08 / <0.01 | 10s → 2s |
| 8/256 mean k8 | 0.96 / timeout / — / — | 0.26 / 0.26 / 0.74 / <0.01 | 30s cap → 3s |
| 8/256 CDF k4 | 0.25 / 0.19 / 0.40 / <0.01 | 0.29 / 0.25 / 0.22 / <0.01 | 3s → 2s |
| 8/256 excess k4 | 0.45 / 13.04 / 9.72 / <0.01 | 0.24 / 0.21 / 0.47 / <0.01 | 28s → 3s |
| 10/1024 mean k0 | 2.68 / 3.31 / 18.62 / <0.01 | 0.80 / 0.23 / 0.16 / <0.01 | 32s → 2s |
| 10/1024 mean k8 | assembly timeout / — / — / — | 0.73 / 0.47 / 3.22 / <0.01 | 35s cap → 7s |
| 10/1024 CDF k4 | 0.95 / 0.44 / 1.81 / <0.01 | 0.76 / 0.22 / 0.85 / <0.01 | 6s → 4s |
| 10/1024 excess k4 | 2.97 / timeout / — / — | 0.91 / 0.44 / 1.89 / <0.01 | 36s cap → 5s |

Main bottlenecks were initially amplified circuit assembly/transpilation and simulation, not likelihood evaluation. After equivalent encoding/comparator construction, repeated state preparation became conspicuous, leading to the second reuse patch.

## 3. Caching and the final complete pipelines

Bounded per-pipeline LRU: 32 entries, 250k retained instructions; same backend/options and exact structural QPY key; no cross-run/backend reuse. Initially compiler seed was structure-keyed per pipeline. The repeat run found four differing compiler seeds caused by noncanonical QPY serialization of equivalent synthesized gate identities despite equal counts and simulator seeds; final cache mode derives one fixed compiler seed independently from the pipeline root, while simulator seed stream remains independently advancing. QPY remains a safe conservative cache key, not a reproducibility-critical seed input. The 8/256/60k intermediate paired A/B returned identical estimates, all 45 counts and simulator seeds. Cache off: 24.08s, 11.02s compilation. Cache on: 19.45s, 7.81s compilation, 0.36s key computation, four hits and nine evictions. These are one paired timing example, not universal speedups; structural reuse avoids compiler work, never repeats observations.

Shared-preparation clean pipeline timings (construction includes exact shared state preparation, oracle/Grover construction and measured assembly). Final compiler-seed-policy replay below. The two previous timeout configurations now finish, with identical per-call counts and simulator seeds relative to the intermediate optimized implementation. Times seconds; full per-call profiling is in the archive.

| n/S/nominal shots | Previous Phase 2A | Intermediate | Final | Actual shots | Calls | Weighted A/A† work |
|---|---|---:|---:|---:|---:|---:|
| 8/256/60k | 100s wall timeout | 19.45 | 18.55 | 58,000 | 45 | 164,400 |
| 10/1024/50k | 90s wall timeout | 38.77 | 24.27 | 50,000 | 29 | 118,000 |

Shared-preparation 8/256 construction 1.05s (one prep 0.57s), compile 9.85s, simulation/job 4.84s, MLE/postprocess 0.021s, cache key 0.40s, unattributed wall 2.38s. Shared-preparation 10/1024 construction 2.34s (one prep 0.93s), compile 6.71s, simulation/job 10.78s, postprocess 0.013s, cache key 0.71s, other wall 3.71s. Intermediate 10/1024 construction 18.13s, final 2.34s; full runtime fell 37%. Remaining major costs are transpilation and simulation, not arithmetic. Separate whole-process wall 20s/26s final from status CSV; do not compare capped wall directly to inner pipeline times as a precise speedup.

TVaR99 at shared-preparation seed 7, clipped midpoint reference $374,141.63 / $373,815.21; optimized estimates $372,762.29 / $356,103.27 for 8/256 and 10/1024, respectively. VaR99 matches canonical representative in both cases; both estimates and counts match intermediate optimization. No statistical performance claim from this one seed; raw reference remains $445,080.25.

### Final compiler-seed correction and clean replay

QPY structure names varied in four calls between independent intermediate clean replay processes; sampled counts and simulator seeds were identical, but the earlier structure-hash-derived compiler seeds differed. The final policy fixes one compiler seed using a separate deterministic pipeline root stream, with QPY still used conservatively for cache identity. A 24-test targeted gate including a new mock regression forcing different serialization keys passed; all 97 tracked files matched the final clean checkout. Two final 8/256 runs at seed 7 reproduced numerical risk estimates, all 45 requested/returned/one/zero counts and both compiler/simulator seeds exactly; profiling timestamps, call IDs and timings are naturally different.

| Final configuration | Pipeline s | Construction s | Compile s | Sim/job s | Post s | Verified shots | Calls | Weighted work |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8/256/60k | 17.97 | 0.79 | 9.53 | 4.87 | 0.029 | 58,000 | 45 | 164,400 |
| 8/256/60k replay | 17.67 | 0.66 | 9.06 | 5.49 | 0.033 | 58,000 | 45 | 164,400 |
| 10/1024/50k | 28.85 | 2.31 | 7.25 | 13.96 | 0.016 | 50,000 | 29 | 118,000 |

Other wall time includes cache keys, file I/O and preprocessing. All three final manifests record clean final SHA. Earlier intermediate raw manifests are not rewritten; source trees were read back and compared with public commits. The actual old high-density timeouts were whole-process 100/90s with unknown work; final whole-process 20/31s. These comparisons establish feasibility, not a precise speedup ratio or expected risk accuracy.

## 4. Persistent resource logging

Each attempt has its own run ID/seed/design and durable JSONL sidecar. START is fsynced before primitive construction/transpilation; COMPLETE after counts validate and before postprocessing. START without terminal event or FAILED with no validated return has unknown consumption. Completed counts and weighted (2k+1) work remain auditable even if a process stops; separate phase timings do not count as calls. Unit tests include abrupt subprocess exit, invalid partial counts, and postprocessing failure after a validated call. See [ledger contract](../phase2a1_resource_ledger.md).

Deliberate real interruption after two completed calls retained 4,000 validated shots and one started 933-shot call with consumption unknown. All 18 completed pipeline ledgers independently checked against in-memory accounting; budgets and returned shot counts valid, no duplicate call counting; intermediate compiler seeds consistent with structure keys on hits, final compiler seed fixed per pipeline, simulator seeds distinct. Replay comparisons omit timestamps/timings/run IDs. Persistent logs are kept with review bundle; no raw dataset committed.

## 5. Proposed Phase 2B execution

Preserve the previously reviewed study grids and canonical ES conventions. Use current final source SHA, optimized circuits, compile cache 32, shared prep, same FEMA checksum, 64 segments for Study 1, 60,000 shots in Study 2, BBD table with distinct center blocks. All 15 study factors and seeds per previous manuscript reconciliation. Keep explicit power schedule, 2,000 shot/call maximum, global 100-call budget. Capture per-call accounting, runtime and failures. No estimator modifications for speed.

The intermediate optimized grid included budget endpoints at fixed 64 segments for 6/8/10 and 8q/60k segment endpoints 2/64/256; all 11 sampled intermediate pipelines completed (including cache-off). Initial grid times include some concurrent deterministic verification, so use them as conservative planning **scenarios**, not upper bounds or multi-repeat benchmark medians:

| Study | Runs | Serial planning scenario |
|---|---:|---:|
| Study 1 shot budget | 840 | 6.35 h (linear interpolation of measured 20k/80k endpoints by width) |
| Study 2 encoding segments | 320 | 1.96 h (log2-segment interpolation of measured 2,64,256) |
| Study 3 Box–Behnken | 300 | 2.13 h center; observed width-specific scenario 1.37–2.89 h |
| Total | 1,460 | 10.44 h central scenario, ~12.53 h with illustrative 20% margin |

These scenarios use the slower initial optimized revision, not a fitted runtime law; a clean shared-preparation 10q/64-segment/80k run took 57.33s versus 75.34s in the initial grid; final shared preparation is likely to save additional time but not uniformly, and possible failures/parallelism are unmeasured. Reserve roughly 13 serial compute hours as an initial planning allowance, not a guaranteed cap. Run in resumable unique-cell batches (sequential first; measure parallel throughput/memory before any multiworker use). Set a per-attempt timeout and retain all completed/in-flight logs; on the first unexplained correctness/ledger failure, or material timing deviation, stop and review. Report raw/clipped/PMF/encoded comparators and signed errors separately; median and IQR, paired seed logic, and predeclared BBD response from Phase 2A. No quantum hardware advantage claim.

**Approval required before the full Phase 2B campaign or merge.**


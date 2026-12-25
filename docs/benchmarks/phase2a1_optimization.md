# Phase 2A.1 — Equivalent circuits and persistent resource instrumentation

Approved mathematical formulation stays unchanged: same positive-excess ES, CDF threshold, state preparation, clipped midpoint PMF, nominal segment counts, Grover operator, powers, MLE and shot allocation. No full experiment or merge authorized.

## Circuit construction

For each index i, the value encoding applies RY(2 asin sqrt(g_i)) on the objective qubit. The old implementation applied one multi-controlled Ry per active index/prefix; the new implementation uses an exact UCRY multiplexor on the nominal prefix controls, with the same unweighted per-prefix probability means. A partial active suffix (positive-excess crossing prefix) retains exact disjoint dyadic controls on active indices only. Prefix angles are not reoptimized; target probabilities and phase/unitary are preserved. The exact table case is the full-index multiplexor. The CDF/tail indicator uses disjoint aligned dyadic index intervals controlling X, implementing the identical Boolean comparison with far fewer gates. No change to data-dependent preparation or amplitude estimation. Set --circuit_implementation legacy for explicit old construction; default optimized is proposed for Phase 2B.

Independent deterministic checks include complete complex operator comparisons at widths 1–4, all comparator thresholds and prefix/active-suffix boundaries, randomized PMFs (including zero-probability bins and duplicate-valued atoms) at widths 6, 8, 10, per-index joint objective probability and Grover powers against sin²((2k+1)theta). Legacy statevector comparisons at widths 6/8, plus 10 mean/excess with 64 segments. At 10/full 1024 the optimized excess is tested against the independently specified exact per-index probabilities including duplicate atoms and zero excess at the maximum. Full legacy 10-qubit CDF unitary is not materialized; arithmetic indicator truth table, low-width full unitary tests and 10-qubit analytical statevector/Grover checks establish the verification route. Tolerances 2e-10 to 2e-9 absolute, not an estimate of shot error.

## Reuse and compilation

Each pipeline reuses identical CDF problem specifications by threshold index across alphas only for the optimized implementation. Samples/measurements are never cached. Grover operator within an AE call is already constructed once and reused across its powers. The compiled measured-circuit cache is an independent bounded LRU (32 entries by default, 250,000 retained instructions maximum). Full QPY structure, including instruction definitions/parameters, register ordering and global phase, hashed with SHA256 (top-level circuit name normalized). --compile_cache_size 0 disables it. Unsupported serialization yields a safe miss. No sharing across providers, backend configurations, separate pipeline runs or seeds.

Caching necessarily changes transpiler seeding. The intermediate implementation derived compiler seeds from structure hashes; equivalent synthesized gate identities can produce different QPY hashes across processes, even while cache hits and returned counts reproduce. Final cache mode derives one fixed compiler seed from an independent pipeline root stream, not the cache key. QPY remains a conservative cache identifier (noncanonical structures can safely miss). Every simulator submission still receives a deterministic distinct child RNG seed from the advancing pipeline stream. Repeated compiler seed is intentional; counts never reused. Cache-off mode retains per-call compiler seeds. Compiler cache policy is recorded, and should not be treated as an estimator change or guaranteed byte-identical to different synthesis settings. In final execution all studies must use the same pinned policy. Compare numerical probability equivalence, not equality of one seeded draw across unrelated compiler implementations.

## Durability and profiling

Read [resource ledger contract](phase2a1_resource_ledger.md): per-call START (requested, unknown consumption) durably fsynced before assembly/submission; COMPLETE after validated counts and before postprocessing; failure/timeout cannot erase completed work. Root labels alpha/bin and metric stage. Oracle construction, Grover construction, measured-circuit assembly, key serialization, transpilation, simulator submission/result, and likelihood/postprocess timers tracked separately. Unattributed wall includes Python, disk/fsync, profile bookkeeping, and risk preprocessing. scripts/profile_oracle.py performs single-k paired representative probes (not a risk estimator), checkpointing each stage; use external timeouts. scripts/audit_phase2a1_performance.py validates primitive/pipeline resource ledger consistency and summarizes time, gate counts and unknown partial calls.

## Reproduction environment

FEMA input hash: 28bcac3433249ebe8fe4ee7b8f57f88f0a68393f4e648faa5f55b32ad3acf649. Python 3.12.16, NumPy 2.3.5, Qiskit 2.6.3, Aer 0.18.4, Algorithms 0.4.0; single-thread OMP/BLAS env for bounded timing. Run deterministic tests before any finite-shot pilot:

    python -m pytest -q --ignore=tests/test_stage5_grover_mle_toy.py

See the companion performance report for measured paired probes and pilot limits. Timing is simulator-specific, not quantum hardware advantage.

### Shared state preparation

The first optimized pilot exposed repeated identical PMF preparation as a major residual cost (10-qubit/1024-segment pipeline: 17.25 s of oracle construction). The second equivalent change constructs one state-preparation artifact for the same distribution per optimized pipeline, reuses it across mean, CDF and positive-excess circuits, and verifies the normalized float64 PMF fingerprint and width; no circuit measurement reuse. Composition uses the reusable artifact without mutating it. Legacy mode retains fresh construction. The state-preparation timer is logged separately. Tests compare fresh and reused complex statevectors and Grover states, and reject mixed-distribution reuse. The intermediate pilot configuration (without preparation reuse) remains recorded as a conservative performance comparison rather than being substituted for final measurements.

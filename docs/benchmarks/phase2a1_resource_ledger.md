# Persistent primitive resource ledger

The single-run CLI creates an append-only per-call sidecar by default at
`<output.csv>.resources.jsonl`; use `--resource_ledger` for a different path.
The attempt manifest names the sidecar. Keep both files with archived outputs.
Do not point them at each other or reuse a run identity silently.

For each primitive call, a START event is appended and fsynced before
construction/transpilation/submission. It records attempt/run/rep/seed identity,
sequence, stage, alpha/bin labels where applicable, requested shot budget,
Grover power and per-AE caps. A COMPLETED event is fsynced after exact
one-bit counts validate, before MLE or risk postprocessing. Completed calls
record actual returned shots, counts, weighted A-calls, effective seeds,
circuit assembly and backend wall time, plus backend profile when supplied.
A FAILED event records an exception type (not an institutional path);
consumption remains unknown because a backend may have executed without
returning valid counts. A START without a terminal event after interruption
is explicitly in-flight/unknown. Count only completed validated shots as a
lower bound on observed work; never present unreturned/unknown shots as zero
or as requested/actual. A postprocessing failure does not erase completed
resource consumption. Do not mistake separate phase_timing events for extra
primitive calls. CPU timers are wall time, not device-level resource counts.

Use one writer per output/attempt ledger. The attempt sidecar independently
records start/completion/failure for a whole pipeline run. Preserve partial
sidecars after interruption, inspect and reconcile before resuming with a
separate run ID. No simulator or hardware claims follow from mocked ledger
durability tests.

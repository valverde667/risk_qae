# risk-qae

A research-oriented codebase for computing **mean**, **VaR**, and **TVaR** for a **1D loss distribution** using a
**shots-budgeted quantum execution pipeline** designed to stay compatible with **Qiskit primitives** and to run on
**Quantum Rings** (tensor-network simulation) as well as other Qiskit backends.

The project supports:
- **Data-driven discretization** of sample losses into a low-qubit PMF (uniform bins on `2**n`)
- **Classical reference metrics** (mean / VaR / TVaR) on the discretized distribution
- **Quantum circuit construction** (PMF state prep + indicators + value encoding)
- **Budgeted end-to-end execution** via Qiskit primitives (Sampler-style)
- **Configurable value encoding**, including a faster **piecewise prefix** encoder (recommended)
- **Grover-schedule / iterative AE (MLE)** execution mode with optional **early stopping** and confidence intervals

> Note on "QAE": this repository currently implements a **QFT-free amplitude estimation** method
> (**Grover powers + maximum-likelihood fit**) in addition to a simple shots-first sampling baseline.
> The canonical **QFT/phase-estimation** QAE circuit is not implemented yet.

---

## Project stages

### Stage 1 (implemented)
- Discretize samples into a PMF on `2**n` uniform bins (low-qubit defaults).
- Data-driven bounds with percentile clipping for stable scaling.
- Classical reference implementations for mean / VaR / TVaR from the discretized distribution.

### Stage 2 (implemented)
- Circuit factories (Qiskit optional):
  - state preparation `A` from a PMF
  - index-threshold indicator circuits (<=k, >=k)
  - value-encoding circuits for mean/tail components
- Estimation-problem builders (provider-agnostic specs; optional conversion to Qiskit `EstimationProblem`).

### Stage 3 (implemented)
- Shots-budgeted execution runner using primitives (Sampler-style).
- VaR outer-loop via bisection on CDF queries.
- TVaR via tail probability + scaled tail component.

### Stage 4 (implemented)
- Configurable value encoding via `cfg.value_encoding`:
  - `method="piecewise_prefix"` with `n_segments` (recommended)
  - `method="naive_table"` (baseline; slower and larger circuits)
- Piecewise prefix value encoding to reduce circuit size and compile time.

### Stage 5 (implemented)
- **Grover-schedule / iterative AE (MLE)** runner:
  - builds Grover operator from `A` and the objective qubit
  - executes multiple Grover powers under a strict shot budget
  - fits amplitude via maximum likelihood and returns a CI (Wilks-style)
  - supports `epsilon_target` / `alpha_confidence` early stopping
- Runner selection via `cfg.ae.method`:
  - `budgeted_fixed_schedule` (shots-first sampling baseline)
  - `grover_mle` (Grover powers + MLE)
- Correct **whole-request accounting** for `total_shots_used` and `total_circuits_run`
  (including TVaR), plus diagnostics surfacing for VaR bisection and TVaR tail subcalls.

### Next (planned)
- Implement canonical **QFT/phase-estimation** QAE (optional), while keeping the same public API.
- Harden the **Quantum Rings backend adapter** and add an integration smoke test.

---

## Installation

Base install (interfaces; **no Qiskit dependency**):
```bash
pip install -e .
```

Full install with Qiskit and Aer simulator:
```bash
pip install -e ".[quantum,aer]"
```

---

## Examples

The `examples/` directory contains reference scripts demonstrating the full pipeline. All scripts
assume the package has been installed with `pip install -e ".[quantum,aer]"` from the repo root.

### 01 — Synthetic Gamma + Grover-MLE

`examples/01_synthetic_gamma_grover_mle.py`

Demonstrates the end-to-end workflow on a synthetic Gamma loss distribution using the
`grover_mle` AE method. Shows classical-on-discretized baselines, quantum estimates, and
basic diagnostics including Grover powers used and early-stopping behaviour.

```bash
python examples/01_synthetic_gamma_grover_mle.py
```

### 02 — Tail-stress mixture: comparing AE methods

`examples/02_synthetic_mixture_tailstress_compare_ae_methods.py`

Builds a mixture distribution with a small-probability extreme-loss component and runs the
full pipeline twice — once with `budgeted_fixed_schedule` and once with `grover_mle` — to
directly compare the two AE modes on a distribution with a heavy tail. Useful for seeing the
diagnostic traces produced by VaR bisection and TVaR tail sub-problems.

```bash
python examples/02_synthetic_mixture_tailstress_compare_ae_methods.py
```

### 03 — Real dataset template

`examples/03_real_dataset_template.py`

A drop-in template for running the pipeline on a real dataset loaded from a CSV or `.npy`
file. Contains a minimal CLI skeleton, data loading placeholder, pre-flight checks,
classical-on-discretized baselines, and a JSON export block. Intended to be copied and
adapted for production use.

```bash
python examples/03_real_dataset_template.py --path /path/to/your/data.csv --column loss
```

### 04 — Iterative runs and IQR sensitivity

`examples/04_iterative_sensitivity.py`

Repeats the estimation across multiple random seeds under a fixed configuration and
collects the distribution of estimates for mean, VaR, and TVaR. Produces IQR band plots
showing estimation variability as a function of seed, making the stochastic nature of the
shot-based method visible. Useful for calibrating shot budgets and understanding how stable
estimates are under a given configuration.

```bash
python examples/04_iterative_sensitivity.py
```

### 05 — Budget and discretization (BBD) experiment

`examples/05_bbd_experiment.py`

A structured parameter sweep across total shot budgets, qubit counts, and encoding segment
counts. For each configuration, the script runs multiple repetitions and records mean, VaR,
and TVaR relative errors. Intended for reproducing the parameter study results from the
tech share and for guiding configuration choices on new datasets.

```bash
python examples/05_bbd_experiment.py
```

---

## Interactive GUI

`examples/risk_qae_gui.py` is a [Marimo](https://marimo.io) notebook that exposes the full
pipeline as an interactive browser-based interface. Users can configure all parameters via
sliders and dropdowns, run single or iterative estimations, inspect results in a comparison
table and PMF plot, and download a JSON export — no code required.

### Launching the GUI

Marimo's `--sandbox` mode runs in a fully isolated `uv` environment and will not be able to
find the `risk_qae` package. Do not use `--sandbox` with this notebook.

Instead, create a virtual environment, install the package into it, and launch Marimo
through that environment's Python interpreter:

```bash
# create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# install the package and dependencies
pip install -e ".[quantum,aer]"
pip install marimo

# launch the GUI — must use python -m marimo, not the marimo shim
python -m marimo edit examples/risk_qae_gui.py
```

If Marimo is launched via the `marimo` command directly (e.g. from a pyenv shim or a
globally installed binary), it may resolve to a different Python environment than the one
where `risk_qae` is installed, and the notebook will fail with an import error. Using
`python -m marimo` guarantees that Marimo runs under the same interpreter as the active
virtual environment.

---

## Quick smoke test

```python
import numpy as np

from risk_qae import RiskQAEConfig, estimate_risk_measures
from risk_qae.config import (
    AEConfig,
    BackendConfig,
    DiscretizationConfig,
    BudgetConfig,
    ValueEncodingConfig,
)

# --- generate a synthetic loss distribution (positive, right-tailed) ---
rng = np.random.default_rng(0)
samples = rng.gamma(shape=2.0, scale=100.0, size=50_000)

# --- configure a "fast" run (64 bins) ---
cfg = RiskQAEConfig(
    backend=BackendConfig(provider="aer"),
    discretization=DiscretizationConfig(n_index_qubits=6),  # 2^6 = 64 bins
    budget=BudgetConfig(
        total_shots=10_000,
        shots_per_call=1_000,
        max_circuit_calls=50,
    ),
    ae=AEConfig(
        method="grover_mle",
        epsilon_target=25.0,
        alpha_confidence=0.05,
        grover_mle_grid_size=1200,
        grover_powers=(0, 1, 2, 4, 8),
    ),
    value_encoding=ValueEncodingConfig(method="piecewise_prefix", n_segments=16),
)

# --- run full workflow: mean + VaR + TVaR ---
res = estimate_risk_measures(
    {"samples": samples},
    alphas=[0.99],
    config=cfg,
)

print("Mean:", res.mean.mean)
print("VaR(0.99):", res.var[0.99].var)
print("TVaR(0.99):", res.tvar[0.99].tvar)
print("Total shots used:", res.total_shots_used)
print("Total circuits run:", res.total_circuits_run)

# sanity checks
assert res.total_shots_used <= cfg.budget.total_shots
assert res.mean.mean >= 0.0
assert res.var[0.99].var >= 0.0
# TVaR >= VaR is not guaranteed with discretized bin-edge VaR; use bracket instead
assert res.tvar[0.99].tvar >= res.var[0.99].bracket[0]
```

---

## Notes

- VaR is reported as the **upper edge** of the selected discretized bin for conservatism.
  Because of this convention, `TVaR >= VaR` is not guaranteed. The discretization-consistent
  check is `tvar >= var_bracket_low`.
- In Grover-MLE mode, `epsilon_target` is expressed in loss units and is scaled internally
  to amplitude units before being applied per sub-problem.
- Runtime on Aer scales primarily with qubit count and encoding segment count. At 8 qubits
  and 256 segments, a full mean + VaR + TVaR run takes approximately 42 seconds on a
  typical laptop. Diminishing returns in accuracy appear beyond ~8 qubits and ~16 segments
  for most loss distributions.

## Public NFIP benchmark (Phase 1)

The public-data reproduction workflow and approval gate are documented in
[the FEMA benchmark notes](docs/benchmarks/fema_phase1.md) and
[the Phase 2 execution plan](docs/benchmarks/fema_phase2_plan.md).
It validates empirical positive building-payment severities, clipping and
uniform-bin discretization before any quantum simulation. No source claim
records are committed.

## Phase 2A expected-shortfall correction (review branch)

The canonical discrete VaR is the representative at the inverse CDF; TVaR is
integrated expected shortfall, evaluated by one positive-excess expectation
above the selected VaR. Historical reference functions are explicitly named.
See [methodological changes and verification](docs/benchmarks/phase2a_methods.md)
and [manuscript/configuration reconciliation](docs/benchmarks/phase2a_experiment_cli.md).
Original Phase 1 numeric artifacts are preserved. Bounded simulator checks are
not authorization for a full sweep.

Phase 2A.1 adds mathematically equivalent multiplexed/dyadic circuit
construction, bounded per-pipeline compilation caching, and a fsynced per-call
resource ledger. See [optimization methods](docs/benchmarks/phase2a1_optimization.md).
Use --circuit_implementation legacy --compile_cache_size 0 for the original
circuit and compiler policies; no full sweep is authorized by this branch.

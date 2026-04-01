# risk_qae examples

These scripts are intended as **template reference entrypoints**. They demonstrate:
- low-qubit discretization of a 1D loss distribution
- end-to-end estimation of **mean / VaR / TVaR**
- switching AE modes:
  - `budgeted_fixed_schedule` (shots-first sampling baseline)
  - `grover_mle` (Grover powers + maximum-likelihood fit; QFT-free)

## Install

From the repo root:
```bash
pip install -e ".[quantum,aer]"
```

## Scripts

### 01 — Synthetic Gamma + Grover-MLE

End-to-end pipeline on a synthetic Gamma loss distribution using `grover_mle`. Prints
classical-on-discretized baselines alongside quantum estimates, Grover powers used per
sub-problem, and early-stopping diagnostics.
```bash
python examples/01_synthetic_gamma_grover_mle.py
```

### 02 — Tail-stress mixture: comparing AE methods

Builds a mixture distribution with a small-probability extreme-loss component and runs
the full pipeline twice — once with `budgeted_fixed_schedule` and once with `grover_mle`
— for a direct side-by-side comparison on a heavy-tailed distribution.
```bash
python examples/02_synthetic_mixture_tailstress_compare_ae_methods.py
```

### 03 — Real dataset template

A drop-in template for running the pipeline on a real dataset from a CSV or `.npy` file.
Contains a CLI skeleton, data loading placeholder, pre-flight checks, classical-on-discretized
baselines, and a JSON export block. Copy and adapt for production use.
```bash
python examples/03_real_dataset_template.py --path /path/to/your/data.csv --column loss
```

### Interactive GUI — risk_qae_gui.py

A [Marimo](https://marimo.io) notebook that exposes the full pipeline as an interactive
browser-based interface. Configure all parameters via sliders and dropdowns, run single
or iterative estimations, inspect results in a comparison table and PMF plot, and download
a JSON export — no code required.

Marimo's `--sandbox` mode runs in a fully isolated environment and will not find the
`risk_qae` package. Do not use `--sandbox`. Instead, install into a virtual environment
and launch Marimo through that environment's Python interpreter:
```bash
# create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# install the package and dependencies
pip install -e ".[quantum,aer]"
pip install marimo matplotlib

# launch — must use python -m marimo, not the marimo shim
python -m marimo edit examples/risk_qae_gui.py
```

If Marimo is launched via the `marimo` command directly (for example from a pyenv shim
or a globally installed binary), it may resolve to a different Python environment than
the one where `risk_qae` is installed and the notebook will fail with an import error.
Using `python -m marimo` guarantees Marimo runs under the active virtual environment.

## Scripts directory

The `scripts/` directory contains experiment runners and analysis tools used for the
parameter studies in the tech share. These are not examples of typical API usage but
are included for reproducibility.

- `scripts/run_one.py` — single configurable pipeline run, writes results to CSV. Used
  as the inner loop for the sweep scripts.
- `scripts/run_bbd.py` — Box-Behnken design experiment runner. Sweeps across shot
  budget, qubit count, and encoding segment density, collecting repeated runs per design
  point for response surface analysis.
- `scripts/sweep_study1_shots.sh` — shell script driving Study 1: shot budget sweep
  across qubit counts 6, 8, 10 at 40 reps per configuration.
- `scripts/sweep_study2_segments.sh` — shell script driving Study 2: encoding segment
  sensitivity at fixed shots and qubit count.
- `scripts/analyze_runs.py` — produces the Study 1 and Study 2 plots (median relative
  error vs shots, runtime bar chart, segment sensitivity curve) from a results CSV.
- `scripts/bbd_results_analysis.py` — fits a second-order response surface model (RSM)
  to the BBD results, runs a lack-of-fit test, finds the stationary point, and produces
  contour plots of the fitted surface.

## Notes

- VaR is reported as the **upper edge** of the selected discretized bin for conservatism.
  Because of this discretization convention, the relationship `TVaR >= VaR` is not guaranteed.
  A discretization-consistent sanity check is:
```python
assert tvar >= var_bracket_low
```

- In Grover-MLE mode you can optionally enable early stopping:
  - `epsilon_target`: stop when the half-width of the CI drops below this threshold
  - `alpha_confidence`: confidence level for the CI (e.g., 0.05 = 95% CI)
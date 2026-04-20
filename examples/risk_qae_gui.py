# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "marimo",
#     "matplotlib==3.10.8",
#     "numpy==2.4.4",
# ]
# ///

import marimo

__generated_with = "0.20.4"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    import io
    import base64
    import json
    import csv
    import dataclasses
    from risk_qae import RiskQAEConfig, estimate_risk_measures
    from risk_qae.config import (
        AEConfig,
        BackendConfig,
        BudgetConfig,
        DiscretizationConfig,
        ValueEncodingConfig,
    )
    from risk_qae.discretization.histogram import discretize_samples
    from risk_qae.metrics.classical import (
        classical_mean,
        classical_scaled_mean_amplitude,
        classical_tvar,
        classical_tvar_index_tail,
        classical_var,
        summarize_samples,
    )

    return (
        AEConfig,
        BackendConfig,
        BudgetConfig,
        DiscretizationConfig,
        RiskQAEConfig,
        ValueEncodingConfig,
        base64,
        classical_mean,
        classical_scaled_mean_amplitude,
        classical_tvar,
        classical_tvar_index_tail,
        classical_var,
        csv,
        dataclasses,
        discretize_samples,
        estimate_risk_measures,
        io,
        json,
        mo,
        np,
        plt,
        summarize_samples,
    )


@app.cell
def _header(mo):
    mo.md(
        r"""
    # risk-qae: Quantum Risk Estimation

    This notebook estimates financial risk measures — **Mean**, **Value at Risk (VaR)**,
    and **Tail Value at Risk (TVaR)** — from a 1D loss distribution using a
    quantum-classical hybrid pipeline.

    ## Method

    The core algorithm is **Quantum Amplitude Estimation (QAE)** combined with
    **Maximum Likelihood Estimation (MLE)**. The loss distribution is first discretized
    into a PMF over $2^n$ uniform bins, which is then loaded into a quantum state
    preparation circuit $A$. Grover-style amplitude amplification is applied at
    increasing powers $k = 0, 1, 2, 4, 8, \ldots$, and the resulting measurement
    counts are fit via MLE to recover the target amplitude — and from it, the risk
    measure — with far fewer shots than naive Monte Carlo would require.

    ## Input

    The notebook expects a **1D array of loss samples** (positive, right-tailed).
    From these, it builds a discretized probability distribution over which all
    quantum circuits are constructed. You can provide your own data via file upload,
    or select one of the built-in prototype distributions:

    - **Synthetic Gamma** — a standard right-tailed loss model.
    - **Synthetic Mixture** — a stress-test distribution with a rare extreme-loss component.

    ## Execution Modes

    - **Single run** — estimates Mean, VaR, and TVaR once under the configured shot
      budget and reports results alongside classical benchmarks on the discretized
      distribution.
    - **Iterative run** — repeats the estimation across multiple seeds, exposing the
      shot-noise variability inherent to this stochastic method. Results are summarized
      with **median and IQR bands** for each risk measure, giving a calibrated picture
      of estimation stability under the chosen budget.

    ---
    """
    )
    return


@app.cell
def _section_data(mo):
    mo.md(
        """
    ## Data Source
    """
    )
    return


@app.cell
def _data_source_controls(mo):
    data_mode = mo.ui.dropdown(
        label="Input mode",
        options=["Synthetic (Gamma)", "Synthetic (Mixture)", "Upload .npy / .csv"],
        value="Synthetic (Gamma)",
    )
    file_upload = mo.ui.file(
        label="Upload loss file (.npy or .csv)",
        filetypes=[".npy", ".csv"],
    )
    csv_column = mo.ui.text(
        label="CSV column name",
        value="loss",
        placeholder="loss",
    )
    n_samples_synth = mo.ui.slider(
        label="Synthetic sample count",
        start=5_000,
        stop=200_000,
        step=5_000,
        value=50_000,
        show_value=True,
    )
    return csv_column, data_mode, file_upload, n_samples_synth


@app.cell
def _data_source_ui(csv_column, data_mode, file_upload, mo, n_samples_synth):
    if data_mode.value == "Upload .npy / .csv":
        _controls = mo.vstack([data_mode, file_upload, csv_column])
    else:
        _controls = mo.vstack([data_mode, n_samples_synth])
    mo.hstack([_controls], justify="start")
    return


@app.cell
def _data_preview_samples(
    csv, csv_column, data_mode, file_upload, io, mo, n_samples_synth, np
):
    _PREVIEW_N = 10_000
    _rng_prev = np.random.default_rng(0)

    if data_mode.value == "Synthetic (Gamma)":
        _n = min(int(n_samples_synth.value), _PREVIEW_N)
        preview_samples = _rng_prev.gamma(shape=2.0, scale=100.0, size=_n)
        preview_label = f"Synthetic Gamma  (n = {_n:,} preview)"
    elif data_mode.value == "Synthetic (Mixture)":
        _n = min(int(n_samples_synth.value), _PREVIEW_N)
        _u = _rng_prev.random(_n)
        _base = _rng_prev.gamma(shape=2.2, scale=80.0, size=_n)
        _extreme = _rng_prev.lognormal(mean=7.3, sigma=0.55, size=_n)
        preview_samples = np.where(_u < 0.02, _extreme, _base)
        preview_label = f"Synthetic Mixture  (n = {_n:,} preview)"
    elif data_mode.value == "Upload .npy / .csv":
        if not file_upload.value:
            preview_samples = None
            preview_label = None
        else:
            _f = file_upload.value[0]
            _bytes = _f.contents
            if _f.name.endswith(".npy"):
                _loaded = np.load(io.BytesIO(_bytes))
            else:
                _reader = csv.DictReader(io.StringIO(_bytes.decode("utf-8")))
                _col = csv_column.value
                _loaded = np.array(
                    [float(r[_col]) for r in _reader if r.get(_col, "").strip()],
                    dtype=float,
                )
            _loaded = _loaded[np.isfinite(_loaded)].astype(float)
            preview_samples = _loaded[:_PREVIEW_N]
            preview_label = f"{_f.name}  (n = {_loaded.size:,}, showing first {min(_loaded.size, _PREVIEW_N):,})"
    else:
        preview_samples = None
        preview_label = None

    return preview_samples, preview_label


@app.cell
def _data_preview_plot(preview_label, preview_samples, mo, np, plt):
    if preview_samples is None or preview_samples.size == 0:
        _out = mo.md("_Upload a file above to see a preview._")
    else:
        _p95 = float(np.percentile(preview_samples, 95))
        _p99 = float(np.percentile(preview_samples, 99))
        _mean = float(preview_samples.mean())

        _fig, _ax = plt.subplots(figsize=(7, 3))
        _ax.hist(
            preview_samples,
            bins=80,
            density=True,
            color="#c41230",
            alpha=0.75,
            edgecolor="none",
        )
        _ax.axvline(
            _mean,
            color="#222222",
            linewidth=1.4,
            linestyle="--",
            label=f"Mean = {_mean:,.1f}",
        )
        _ax.axvline(
            _p95,
            color="#555555",
            linewidth=1.2,
            linestyle=":",
            label=f"p95 = {_p95:,.1f}",
        )
        _ax.axvline(
            _p99,
            color="#888888",
            linewidth=1.0,
            linestyle=":",
            label=f"p99 = {_p99:,.1f}",
        )
        _ax.set_xlabel("Loss")
        _ax.set_ylabel("Density")
        _ax.set_title(preview_label, fontsize=10)
        _ax.legend(fontsize=8, framealpha=0.7)
        _fig.tight_layout()
        _out = mo.as_html(_fig)
        plt.close(_fig)

    _out


@app.cell
def _section_disc(mo):
    mo.md(
        r"""
    ## Discretization

    Before any quantum circuit can be constructed, the raw loss samples must be converted
    into a discrete probability mass function (PMF). This is a hard requirement of the
    quantum approach: the state preparation circuit $A$ encodes the PMF as a quantum
    superposition $A|0\rangle = \sum_i \sqrt{p_i}\,|i\rangle$, which requires a fixed,
    finite set of probability weights.

    ### What is being discretized

    The input is a 1D array of loss samples drawn from the target distribution. These are
    binned into $N = 2^{n_q}$ uniform bins spanning a clipped range $[x_\mathrm{min}, x_\mathrm{max}]$,
    where the bounds are set by percentile clipping to avoid letting extreme outliers
    dominate the bin width. Any mass above $x_\mathrm{max}$ is folded into the last bin; the
    clipping percentiles below control how aggressively this is applied.

    The result is a normalized histogram (the PMF) over $N$ equally spaced loss values.
    All quantum risk computations (mean, VaR, TVaR) operate on this discretized
    distribution, not the original samples. A classical reference computed on the same
    discretized PMF is used as the benchmark for relative error.

    ### Index qubits and bin count

    The index register uses $n_q$ qubits to address $N = 2^{n_q}$ bins. This is the primary
    resolution control:

    - More qubits → finer loss resolution → more faithful representation of the distribution
    - Fewer qubits → coarser bins → faster circuit compilation and execution

    Empirically, diminishing returns set in around $n_q = 8$ (256 bins) for typical loss
    distributions. Going beyond $n_q = 10$ (1024 bins) significantly increases circuit
    depth.

    ### Piecewise segments and value encoding

    To compute the mean and TVaR, the circuit must also encode the value of each
    bin, not just which bin is occupied. This is done via a value-encoding sub-circuit
    that applies a controlled rotation $R_Y(\theta_i)$ on an objective qubit, setting
    $P(\text{objective}=1\,|\,i) = g(x_i)$ where $g(x) = (x - x_\mathrm{min})/(x_\mathrm{max} - x_\mathrm{min})$.

    The piecewise prefix method approximates this with $2^{n_\text{seg}}$ segments
    rather than one rotation per bin. It groups bins by their $m = n_\text{seg}$ most
    significant index bits and applies a single multi-controlled rotation per group using
    the segment's average $g$ value.

    The constraint $2^{n_\text{seg}} \leq 2^{n_q}$ must hold; you cannot have more segments than bins.
    """
    )
    return


@app.cell
def _disc_controls(mo):
    n_index_qubits = mo.ui.slider(
        start=4,
        stop=10,
        step=1,
        value=8,
        show_value=True,
        full_width=True,
    )
    clip_low = mo.ui.number(
        start=0.0,
        stop=10.0,
        step=0.1,
        value=0.1,
    )
    clip_high = mo.ui.number(
        start=90.0,
        stop=100.0,
        step=0.1,
        value=99.9,
    )
    return clip_high, clip_low, n_index_qubits


@app.cell
def _disc_ui(clip_high, clip_low, mo, n_index_qubits):
    _n_bins = 2**n_index_qubits.value
    mo.hstack(
        [
            mo.vstack(
                [
                    mo.md(f"**Index qubits** -> {_n_bins} bins"),
                    n_index_qubits,
                ]
            ),
            mo.vstack(
                [
                    mo.md("**Clip percentile -- low**"),
                    clip_low,
                ]
            ),
            mo.vstack(
                [
                    mo.md("**Clip percentile -- high**"),
                    clip_high,
                ]
            ),
        ],
        gap=2,
    )
    return


@app.cell
def _section_budget(mo):
    mo.md(
        """
    ## Backend & Shot Budget

    ### Backend

    Two backends are supported. `aer` runs circuits locally using Qiskit's
    statevector/shot-based simulator — the right choice for development, testing,
    and small experiments.

    ### Shot budget

    The total shot budget is divided across three estimation tasks: the mean, VaR,
    and TVaR. Internally, roughly 20% is allocated to the mean and the remainder is
    split evenly across the requested alpha levels. These allocations are fixed in
    the current implementation.

    `total_shots` sets the global cap on circuit executions across the entire run.
    Increasing this improves estimation accuracy but scales linearly with wall-clock
    time.

    `shots_per_call` controls how many shots are submitted in a single primitive
    call to the backend. Smaller values allow the early-stopping criterion to
    trigger sooner (if enabled), at the cost of more round-trip overhead. For local
    Aer simulation this overhead is negligible, but it matters on real hardware or
    remote simulators.

    `max_circuit_calls` is a hard safety limit on the number of times the circuit is
    submitted, regardless of whether the shot budget is exhausted. For most
    configurations this will not be the binding constraint — the shot budget will
    run out first — but it prevents runaway execution if `shots_per_call` is set
    very small relative to `total_shots`.
    """
    )
    return


@app.cell
def _budget_controls(mo):
    backend_provider = mo.ui.dropdown(
        options=["aer", "quantum_rings"],
        value="aer",
    )
    total_shots = mo.ui.slider(
        start=1_000,
        stop=100_000,
        step=1_000,
        value=20_000,
        show_value=True,
        full_width=True,
    )
    shots_per_call = mo.ui.slider(
        start=100,
        stop=10_000,
        step=100,
        value=2_000,
        show_value=True,
        full_width=True,
    )
    max_circuit_calls = mo.ui.slider(
        start=5,
        stop=500,
        step=5,
        value=100,
        show_value=True,
        full_width=True,
    )
    return backend_provider, max_circuit_calls, shots_per_call, total_shots


@app.cell
def _budget_ui(
    backend_provider,
    max_circuit_calls,
    mo,
    shots_per_call,
    total_shots,
):
    mo.hstack(
        [
            mo.vstack(
                [
                    mo.md("**Backend**"),
                    backend_provider,
                ]
            ),
            mo.vstack(
                [
                    mo.md("**Total shots**"),
                    total_shots,
                ]
            ),
            mo.vstack(
                [
                    mo.md("**Shots per circuit call**"),
                    shots_per_call,
                ]
            ),
            mo.vstack(
                [
                    mo.md("**Max circuit calls**"),
                    max_circuit_calls,
                ]
            ),
        ],
        gap=2,
    )
    return


@app.cell
def _section_ae(mo):
    mo.md(
        """
    ## Amplitude Estimation Method

    ### AE method

    Two methods are available. `budgeted_fixed_schedule` is a simple baseline that
    directly samples the objective qubit at $k=0$ (no Grover amplification) and
    accumulates shot counts until the budget is exhausted. It is equivalent to
    classical Monte Carlo on the discretized distribution and is useful as a
    reference point.

    `grover_mle` is the primary method and the one that provides a quantum
    advantage. For a circuit with $k$ Grover iterations, the probability of
    measuring $A|1>$ on the objective qubit follows:

    $$p_k(\phi) = \sin^2((2k+1)\,\phi)  \quad a = \sin^2(\phi)$$

    where $a$ is the amplitude encoding the risk measure of interest. The runner
    executes circuits at each power level in the schedule, collects noisy
    $|1>$ counts, and then finds the value of $\phi$ that maximizes the
    joint log-likelihood across all power levels simultaneously. Each additional
    Grover power level contributes more information per shot than flat sampling
    would, which is the source of the quadratic speedup over classical Monte Carlo.

    ### Grover powers

    The powers schedule determines which circuit depths are executed — typically
    $k = 0, 1, 2, 4, 8, \ldots$ The $k=0$ shot is used to anchor the MLE search
    window before h
    """
    )
    return


@app.cell
def _ae_controls(mo):
    ae_method = mo.ui.dropdown(
        label="AE method",
        options=["grover_mle", "budgeted_fixed_schedule"],
        value="grover_mle",
    )
    grover_grid_size = mo.ui.slider(
        label="Grover MLE grid size",
        start=200,
        stop=5_000,
        step=200,
        value=2_000,
        show_value=True,
    )
    grover_powers_text = mo.ui.text(
        label="Grover powers (comma-separated integers)",
        value="0,1,2,4,8",
        placeholder="0,1,2,4,8",
    )
    value_encoding_method = mo.ui.dropdown(
        label="Value encoding",
        options=["piecewise_prefix", "naive_table"],
        value="piecewise_prefix",
    )
    n_segments = mo.ui.slider(
        label="n_seg  (segments = 2^n_seg)",
        start=1,
        stop=10,
        step=1,
        value=4,
        show_value=True,
    )
    epsilon_target_enable = mo.ui.checkbox(
        label="Enable early stopping (epsilon_target)",
        value=False,
    )
    epsilon_target_val = mo.ui.number(
        label="epsilon_target (loss units)",
        start=0.1,
        stop=1_000.0,
        step=0.1,
        value=25.0,
    )
    alpha_confidence = mo.ui.number(
        label="Confidence alpha (e.g. 0.05 -> 95% CI)",
        start=0.01,
        stop=0.5,
        step=0.01,
        value=0.05,
    )
    return (
        ae_method,
        alpha_confidence,
        epsilon_target_enable,
        epsilon_target_val,
        grover_grid_size,
        grover_powers_text,
        n_segments,
        value_encoding_method,
    )


@app.cell
def _ae_ui(
    ae_method,
    alpha_confidence,
    epsilon_target_enable,
    epsilon_target_val,
    grover_grid_size,
    grover_powers_text,
    mo,
    n_index_qubits,
    n_segments,
    value_encoding_method,
):
    _grover_opts = (
        mo.vstack([grover_grid_size, grover_powers_text])
        if ae_method.value == "grover_mle"
        else mo.md("_No extra options for this method._")
    )
    _early_stop = (
        mo.hstack([epsilon_target_enable, epsilon_target_val], gap=2)
        if epsilon_target_enable.value
        else epsilon_target_enable
    )
    _actual_segments = 2**n_segments.value
    _max_segments = 2**n_index_qubits.value
    _segments_note = (
        mo.callout(
            mo.md(
                f"**{_actual_segments} segments exceeds 2^n = {_max_segments}.** "
                f"Reduce n_seg to {n_index_qubits.value} or lower, or increase index qubits."
            ),
            kind="warn",
        )
        if _actual_segments > _max_segments
        else mo.md(
            f"_Using {_actual_segments} segments · max allowed: {_max_segments} (= 2^{n_index_qubits.value})_"
        )
    )
    mo.vstack(
        [
            mo.hstack([ae_method, alpha_confidence], gap=2),
            _grover_opts,
            mo.vstack(
                [
                    mo.hstack([value_encoding_method, n_segments], gap=2),
                    _segments_note,
                ]
            ),
            _early_stop,
        ]
    )
    return


@app.cell
def _section_risk(mo):
    mo.md(
        """
    ## Risk Measure Targets
    """
    )
    return


@app.cell
def _risk_controls(mo):
    alphas_text = mo.ui.text(
        label="Alpha levels (comma-separated, e.g. 0.95,0.99)",
        value="0.95,0.99",
        placeholder="0.95,0.99",
    )
    return (alphas_text,)


@app.cell
def _risk_ui(alphas_text, mo):
    mo.hstack([alphas_text], justify="start")
    return


@app.cell
def _section_iter(mo):
    mo.md(
        """
    ## Iteration & Sensitivity Analysis
    """
    )
    return


@app.cell
def _iter_controls(mo):
    seed_input = mo.ui.number(
        label="Random seed",
        start=0,
        stop=99_999,
        step=1,
        value=42,
    )
    n_experiments = mo.ui.slider(
        label="Number of experiments",
        start=1,
        stop=50,
        step=1,
        value=1,
        show_value=True,
    )
    return n_experiments, seed_input


@app.cell
def _iter_ui(mo, n_experiments, seed_input):
    mo.vstack(
        [
            mo.hstack([seed_input, n_experiments], gap=2),
            mo.md(
                "_Set n > 1 to repeat the estimation across different seeds. "
                "Median and IQR bands will be plotted for each risk measure._"
            ),
        ]
    )
    return


@app.cell
def _section_execute(mo):
    mo.md(
        """
    ## Execute
    """
    )
    return


@app.cell
def _execute_button(mo):
    run_button = mo.ui.run_button(label="Run Estimation")
    mo.hstack([run_button], justify="start")
    return (run_button,)


@app.cell
def _assemble_config(
    AEConfig,
    BackendConfig,
    BudgetConfig,
    DiscretizationConfig,
    RiskQAEConfig,
    ValueEncodingConfig,
    ae_method,
    alpha_confidence,
    alphas_text,
    backend_provider,
    epsilon_target_enable,
    epsilon_target_val,
    grover_grid_size,
    grover_powers_text,
    max_circuit_calls,
    mo,
    n_index_qubits,
    n_segments,
    run_button,
    seed_input,
    shots_per_call,
    total_shots,
    value_encoding_method,
):
    mo.stop(not run_button.value)

    alphas = [float(x.strip()) for x in alphas_text.value.split(",") if x.strip()]
    assert all(0 < a < 1 for a in alphas), "alphas must be in (0, 1)"

    try:
        _gp = [int(x.strip()) for x in grover_powers_text.value.split(",") if x.strip()]
        _grover_powers = tuple(_gp) if _gp else None
    except Exception:
        _grover_powers = None

    _eps = float(epsilon_target_val.value) if epsilon_target_enable.value else None

    cfg = RiskQAEConfig(
        backend=BackendConfig(provider=backend_provider.value),
        discretization=DiscretizationConfig(n_index_qubits=int(n_index_qubits.value)),
        budget=BudgetConfig(
            total_shots=int(total_shots.value),
            shots_per_call=int(shots_per_call.value),
            max_circuit_calls=int(max_circuit_calls.value),
            seed=int(seed_input.value),
        ),
        value_encoding=ValueEncodingConfig(
            method=value_encoding_method.value,
            n_segments=2 ** int(n_segments.value),
        ),
        ae=AEConfig(
            method=ae_method.value,
            grover_mle_grid_size=int(grover_grid_size.value),
            grover_powers=_grover_powers,
            epsilon_target=_eps,
            alpha_confidence=float(alpha_confidence.value),
        ),
    )
    return alphas, cfg


@app.cell
def _load_data(
    csv,
    csv_column,
    data_mode,
    file_upload,
    io,
    mo,
    n_samples_synth,
    np,
    run_button,
    seed_input,
):
    mo.stop(not run_button.value)

    _rng = np.random.default_rng(int(seed_input.value))

    if data_mode.value == "Synthetic (Gamma)":
        samples = _rng.gamma(shape=2.0, scale=100.0, size=int(n_samples_synth.value))
    elif data_mode.value == "Synthetic (Mixture)":
        _n = int(n_samples_synth.value)
        _u = _rng.random(_n)
        _base = _rng.gamma(shape=2.2, scale=80.0, size=_n)
        _extreme = _rng.lognormal(mean=7.3, sigma=0.55, size=_n)
        samples = np.where(_u < 0.02, _extreme, _base)
    elif data_mode.value == "Upload .npy / .csv":
        if not file_upload.value:
            raise ValueError("Please upload a .npy or .csv file before running.")
        _f = file_upload.value[0]
        _fname = _f.name
        _bytes = _f.contents
        if _fname.endswith(".npy"):
            samples = np.load(io.BytesIO(_bytes))
        elif _fname.endswith(".csv"):
            _reader = csv.DictReader(io.StringIO(_bytes.decode("utf-8")))
            _col = csv_column.value
            samples = np.array(
                [float(r[_col]) for r in _reader if r.get(_col, "").strip()],
                dtype=float,
            )
        else:
            raise ValueError(f"Unsupported file type: {_fname}")
    else:
        raise ValueError(f"Unknown data mode: {data_mode.value}")

    samples = samples[np.isfinite(samples)].astype(float)
    if samples.size == 0:
        raise ValueError("No valid samples after filtering.")
    return (samples,)


@app.cell
def _classical_diagnostics(
    alphas,
    cfg,
    classical_mean,
    classical_scaled_mean_amplitude,
    classical_tvar,
    classical_tvar_index_tail,
    classical_var,
    discretize_samples,
    mo,
    run_button,
    samples,
    summarize_samples,
):
    mo.stop(not run_button.value)

    dist = discretize_samples(samples, cfg.discretization)
    ssum = summarize_samples(samples, upper_q=0.999, xmax=float(dist.bounds[1]))
    cmean = classical_mean(dist).mean
    csm = classical_scaled_mean_amplitude(dist)

    classical_per_alpha = {}
    for _a in alphas:
        classical_per_alpha[_a] = {
            "var": classical_var(dist, _a),
            "tvar_val": classical_tvar(dist, _a),
            "tvar_idx": classical_tvar_index_tail(dist, _a),
        }
    return classical_per_alpha, cmean, csm, dist, ssum


@app.cell
def _quantum_estimation(
    alphas,
    cfg,
    estimate_risk_measures,
    mo,
    run_button,
    samples,
):
    mo.stop(not run_button.value)

    with mo.status.spinner(title="Running quantum estimation..."):
        res = estimate_risk_measures({"samples": samples}, alphas=alphas, config=cfg)
    return (res,)


@app.cell
def _section_results(mo, run_button):
    mo.stop(not run_button.value)
    mo.md("---\n## Results")
    return


@app.cell
def _display_results(alphas, classical_per_alpha, cmean, mo, res, run_button):
    mo.stop(not run_button.value)

    def _rel_err(est, ref):
        return f"{abs(est - ref) / max(abs(ref), 1e-12):.2%}"

    _rows = []
    for _a in alphas:
        _cp = classical_per_alpha[_a]
        _vr = res.var[_a]
        _tr = res.tvar[_a]
        _warn = " ⚠" if _tr.tvar < _vr.bracket[0] else ""
        _rows.append(
            {
                "α": _a,
                "Classical Mean": f"{cmean:.4f}",
                "Quantum Mean": f"{res.mean.mean:.4f}",
                "Mean rel. err.": _rel_err(res.mean.mean, cmean),
                "Classical VaR": f"{_cp['var'].var:.4f}",
                "Quantum VaR": f"{_vr.var:.4f}",
                "VaR rel. err.": _rel_err(_vr.var, _cp["var"].var),
                "Classical TVaR": f"{_cp['tvar_val'].tvar:.4f}",
                "Quantum TVaR": f"{_tr.tvar:.4f}{_warn}",
                "TVaR rel. err.": _rel_err(_tr.tvar, _cp["tvar_val"].tvar),
            }
        )

    mo.vstack(
        [
            mo.md("### Risk Measures — Quantum vs Classical"),
            mo.ui.table(_rows),
            mo.md(
                f"_Shots used: {res.total_shots_used:,} · "
                f"Circuits run: {res.total_circuits_run:,} · "
                f"⚠ = TVaR fell below VaR bracket lower edge_"
            ),
        ]
    )
    return


@app.cell
def _plot_pmf(
    alphas,
    base64,
    classical_per_alpha,
    dist,
    io,
    mo,
    plt,
    run_button,
):
    mo.stop(not run_button.value)

    _fig, _ax = plt.subplots(figsize=(10, 3))
    _bw = (dist.bin_edges[1] - dist.bin_edges[0]) * 0.9
    _ax.bar(
        dist.bin_values, dist.pmf, width=_bw, color="#3b82f6", alpha=0.7, label="PMF"
    )

    _colors = ["#ef4444", "#f97316", "#eab308", "#22c55e"]
    for _i, _a in enumerate(alphas):
        _ax.axvline(
            classical_per_alpha[_a]["var"].var,
            color=_colors[_i % len(_colors)],
            linestyle="--",
            lw=1.5,
            label=f"VaR({_a})",
        )

    _ax.set_xlabel("Loss")
    _ax.set_ylabel("Probability")
    _ax.set_title("Discretized PMF with Classical VaR Markers")
    _ax.legend(fontsize=8)
    _fig.tight_layout()

    _buf = io.BytesIO()
    _fig.savefig(_buf, format="png", dpi=120)
    plt.close(_fig)
    _b64 = base64.b64encode(_buf.getvalue()).decode()
    mo.Html(f'<img src="data:image/png;base64,{_b64}" style="max-width:100%"/>')
    return


@app.cell
def _run_iterations(
    alphas,
    cfg,
    dataclasses,
    estimate_risk_measures,
    mo,
    n_experiments,
    np,
    run_button,
    samples,
    seed_input,
):
    mo.stop(not run_button.value)
    mo.stop(n_experiments.value <= 1)

    _base_seed = int(seed_input.value)
    _n = n_experiments.value

    # Storage: for each alpha, lists of scalar estimates across runs
    _means = []
    _vars = {a: [] for a in alphas}
    _tvars = {a: [] for a in alphas}

    with mo.status.spinner(title=f"Running {_n} experiments..."):
        for _i in range(_n):
            # Derive a deterministic seed per run from the base seed
            _seed_i = (_base_seed + _i) % (2**31)
            _cfg_i = dataclasses.replace(
                cfg,
                budget=dataclasses.replace(cfg.budget, seed=_seed_i),
            )
            _res_i = estimate_risk_measures(
                {"samples": samples}, alphas=alphas, config=_cfg_i
            )
            _means.append(_res_i.mean.mean)
            for _a in alphas:
                _vars[_a].append(_res_i.var[_a].var)
                _tvars[_a].append(_res_i.tvar[_a].tvar)

    iter_results = {
        "means": np.array(_means),
        "vars": {a: np.array(_vars[a]) for a in alphas},
        "tvars": {a: np.array(_tvars[a]) for a in alphas},
    }
    return (iter_results,)


@app.cell
def _plot_iqr(
    alphas,
    base64,
    classical_per_alpha,
    cmean,
    io,
    iter_results,
    mo,
    n_experiments,
    np,
    plt,
    run_button,
    seed_input,
):
    mo.stop(not run_button.value)
    mo.stop(n_experiments.value <= 1)

    _n = n_experiments.value
    _xs = list(range(1, _n + 1))
    _n_alphas = len(alphas)

    # Layout: row 0 = Mean (full width), row 1 = VaR per alpha, row 2 = TVaR per alpha
    # Use GridSpec so Mean can span all columns
    _fig = plt.figure(figsize=(5 * max(_n_alphas, 1), 12))
    import matplotlib.gridspec as gridspec

    _gs = gridspec.GridSpec(3, _n_alphas, figure=_fig, hspace=0.45, wspace=0.35)

    # Mean spans the full top row
    _ax_mean = _fig.add_subplot(_gs[0, :])
    _var_axes = [_fig.add_subplot(_gs[1, _i]) for _i in range(_n_alphas)]
    _tvar_axes = [_fig.add_subplot(_gs[2, _i]) for _i in range(_n_alphas)]

    def _draw_panel(ax, values, ref, title):
        # Convert to relative error: (estimate - classical) / |classical|
        _rel = (np.asarray(values) - ref) / max(abs(ref), 1e-12)
        _med = float(np.median(_rel))
        _q25 = float(np.percentile(_rel, 25))
        _q75 = float(np.percentile(_rel, 75))
        _xticks = _xs if _n <= 20 else range(0, _n + 1, max(1, _n // 10))

        ax.scatter(_xs, _rel, color="#94a3b8", s=18, zorder=3, label="Each run")
        ax.axhline(
            _med, color="#1d4ed8", lw=1.8, linestyle="-", label=f"Median: {_med:+.2%}"
        )
        ax.axhspan(
            _q25,
            _q75,
            color="#bfdbfe",
            alpha=0.55,
            label=f"IQR [{_q25:+.2%}, {_q75:+.2%}]",
        )
        ax.axhline(0, color="#dc2626", lw=1.5, linestyle="--", label="Classical (0%)")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:+.1%}"))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Run #")
        ax.set_ylabel("Relative error")
        ax.legend(fontsize=7, loc="best")
        ax.set_xticks(_xticks)

    # Row 0 — Mean
    _draw_panel(_ax_mean, iter_results["means"], cmean, "Mean")

    # Row 1 — VaR, one column per alpha
    for _i, _a in enumerate(alphas):
        _draw_panel(
            _var_axes[_i],
            iter_results["vars"][_a],
            classical_per_alpha[_a]["var"].var,
            f"VaR (α={_a})",
        )

    # Row 2 — TVaR, one column per alpha
    for _i, _a in enumerate(alphas):
        _draw_panel(
            _tvar_axes[_i],
            iter_results["tvars"][_a],
            classical_per_alpha[_a]["tvar_val"].tvar,
            f"TVaR (α={_a})",
        )

    _fig.suptitle(
        f"Estimation variability across {_n} runs (base seed {int(seed_input.value)})",
        fontsize=12,
        y=1.01,
    )

    _buf = io.BytesIO()
    _fig.savefig(_buf, format="png", dpi=130)
    plt.close(_fig)
    _b64 = base64.b64encode(_buf.getvalue()).decode()

    mo.vstack(
        [
            mo.md("---\n### Iterative Run — Median & IQR"),
            mo.Html(
                f'<img src="data:image/png;base64,{_b64}" style="max-width:100%"/>'
            ),
        ]
    )
    return


@app.cell
def _export(
    alphas,
    classical_per_alpha,
    cmean,
    csm,
    dist,
    json,
    mo,
    res,
    run_button,
    ssum,
):
    mo.stop(not run_button.value)

    _out = {
        "diagnostics": {
            "discretization": {
                "n_bins": int(dist.pmf.size),
                "bounds": tuple(map(float, dist.bounds)),
            },
            "samples_summary": {
                "mean_raw": ssum.mean_raw,
                "mean_winsor": ssum.mean_winsor,
            },
            "classical_on_discretized": {
                "mean": cmean,
                "a_mean": float(csm.a_mean),
                "per_alpha": {
                    str(_a): {
                        "var": classical_per_alpha[_a]["var"].__dict__,
                        "tvar_value_tail": classical_per_alpha[_a]["tvar_val"].__dict__,
                        "tvar_index_tail": classical_per_alpha[_a]["tvar_idx"].__dict__,
                    }
                    for _a in alphas
                },
            },
        },
        "result": {
            "mean": {
                "mean": res.mean.mean,
                "ci": res.mean.mean_ci,
                "shots": res.mean.shots_used,
                "circuits": res.mean.circuits_run,
            },
            "var": {str(_a): res.var[_a].__dict__ for _a in res.var},
            "tvar": {str(_a): res.tvar[_a].__dict__ for _a in res.tvar},
            "total_shots_used": res.total_shots_used,
            "total_circuits_run": res.total_circuits_run,
        },
    }

    _json_str = json.dumps(_out, indent=2, default=str)

    mo.vstack(
        [
            mo.md("---\n### Export Results"),
            mo.download(
                data=_json_str.encode("utf-8"),
                filename="risk_qae_result.json",
                mimetype="application/json",
                label="Download JSON",
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()

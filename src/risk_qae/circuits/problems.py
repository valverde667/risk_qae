from __future__ import annotations

from typing import Callable

import numpy as np

from ..discretization.histogram import DiscretizedDistribution
from ..types import CircuitArtifact, EstimationProblemSpec
from .indicator import build_indicator_geq_index, build_indicator_leq_index
from .stateprep import build_state_preparation, state_preparation_fingerprint
from .value_encoding import (
    build_scaled_value_rotation,
    build_scaled_value_rotation_piecewise_prefix,
    piecewise_prefix_probabilities,
)
from ..config import ValueEncodingConfig


def _require_qiskit() -> None:
    try:
        import qiskit  # noqa: F401
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "Qiskit is required for circuit construction. Install with: "
            "pip install 'risk_qae[quantum]'"
        ) from exc


def _state_preparation_for(dist, state_preparation):
    """Reuse a preparation for this exact normalized PMF without mutating it."""
    if state_preparation is None:
        return build_state_preparation(dist.pmf)
    if (state_preparation.circuit.num_qubits != dist.n_index_qubits
            or state_preparation.metadata.get("pmf_sha256") != state_preparation_fingerprint(dist.pmf)):
        raise ValueError("prebuilt state preparation does not match the distribution")
    return state_preparation


def build_mean_problem(
    dist: DiscretizedDistribution,
    *,
    value_encoding: ValueEncodingConfig | None = None,
    state_preparation: CircuitArtifact | None = None,
) -> EstimationProblemSpec:
    """Build an estimation problem for E[X] using value encoding.

    The objective probability is:
        a = E[g(X)] where g maps losses into [0,1] using dist.bounds.

    Post-processing returns:
        E[X] = x_min + (x_max - x_min) * a
    """
    _require_qiskit()
    from qiskit.circuit import QuantumCircuit

    A = _state_preparation_for(dist,state_preparation)
    ve = value_encoding or ValueEncodingConfig()

    if ve.method == "piecewise_prefix":
        V = build_scaled_value_rotation_piecewise_prefix(
            dist.n_index_qubits,
            dist.bin_values,
            dist.bounds,
            n_segments=ve.n_segments,
            implementation=getattr(ve, "circuit_implementation", "optimized"),
        )
    else:
        V = build_scaled_value_rotation(
            dist.n_index_qubits,
            dist.bin_values,
            dist.bounds,
            method=ve.method,
            implementation=getattr(ve, "circuit_implementation", "optimized"),
        )

    n = dist.n_index_qubits
    qc = QuantumCircuit(n + 1, name="mean_problem")
    qc.compose(A.circuit, qubits=qc.qubits[:n], inplace=True)
    qc.compose(V.circuit, qubits=qc.qubits, inplace=True)

    x_min, x_max = dist.bounds
    denom = float(x_max - x_min)

    def post(a: float) -> float:
        return float(x_min) + denom * float(a)

    return EstimationProblemSpec(
        state_preparation=qc,
        objective_qubits=(n,),
        grover_operator=None,
        post_processing=post,
        metadata={"type": "mean", "bounds": dist.bounds,
                  **_encoding_diagnostics(dist, np.clip((dist.bin_values-x_min)/denom,0,1), ve)},
    )


def build_cdf_problem(dist: DiscretizedDistribution, k: int, *, implementation: str = "optimized", state_preparation: CircuitArtifact | None = None) -> EstimationProblemSpec:
    """Build an estimation problem for CDF(k) = P(I <= k)."""
    _require_qiskit()
    from qiskit.circuit import QuantumCircuit

    n = dist.n_index_qubits
    A = _state_preparation_for(dist,state_preparation)
    if implementation not in ("legacy", "optimized"):
        raise ValueError("unknown implementation")
    Ind = build_indicator_leq_index(n, k, method="legacy" if implementation=="legacy" else "dyadic")

    qc = QuantumCircuit(n + 1, name=f"cdf_leq_{k}")
    qc.compose(A.circuit, qubits=qc.qubits[:n], inplace=True)
    qc.compose(Ind.circuit, qubits=qc.qubits, inplace=True)

    return EstimationProblemSpec(
        state_preparation=qc,
        objective_qubits=(n,),
        metadata={"type": "cdf", "k": k, "circuit_implementation": implementation,
                  "exact_amplitude": float(np.sum(dist.pmf[:k+1])/np.sum(dist.pmf)),
                  "encoded_amplitude": float(np.sum(dist.pmf[:k+1])/np.sum(dist.pmf))},
    )


def build_tail_prob_problem(
    dist: DiscretizedDistribution, k: int, *, implementation: str = "optimized"
) -> EstimationProblemSpec:
    """Build an estimation problem for tail probability P(I >= k)."""
    _require_qiskit()
    from qiskit.circuit import QuantumCircuit

    n = dist.n_index_qubits
    A = build_state_preparation(dist.pmf)
    if implementation not in ("legacy", "optimized"):
        raise ValueError("unknown implementation")
    Ind = build_indicator_geq_index(n, k, method="legacy" if implementation=="legacy" else "dyadic")

    qc = QuantumCircuit(n + 1, name=f"tail_geq_{k}")
    qc.compose(A.circuit, qubits=qc.qubits[:n], inplace=True)
    qc.compose(Ind.circuit, qubits=qc.qubits, inplace=True)

    return EstimationProblemSpec(
        state_preparation=qc,
        objective_qubits=(n,),
        metadata={"type": "tail_prob", "k": k},
    )


def build_tail_scaled_component_problem(
    dist: DiscretizedDistribution,
    k: int,
    *,
    value_encoding: ValueEncodingConfig | None = None,
) -> EstimationProblemSpec:
    """Build an estimation problem for E[g(X) * 1_{I >= k}].

    This provides the 'scaled tail component' used to compute TVaR:

        E[X * 1_tail] = x_min * P(tail) + (x_max - x_min) * E[g(X)*1_tail]

    where (x_min, x_max) are the clipped bounds used for scaling.
    """
    _require_qiskit()
    from qiskit.circuit import QuantumCircuit

    n = dist.n_index_qubits
    A = build_state_preparation(dist.pmf)

    # Zero out bins below k by setting value to x_min (=> g=0).
    x_min, _ = dist.bounds
    vals = np.array(dist.bin_values, dtype=float)
    vals[:k] = float(x_min)

    ve = value_encoding or ValueEncodingConfig()

    if ve.method == "piecewise_prefix":
        V = build_scaled_value_rotation_piecewise_prefix(
            n,
            vals,
            dist.bounds,
            n_segments=ve.n_segments,
            implementation=getattr(ve, "circuit_implementation", "optimized"),
            active_start=k,
        )
    else:
        V = build_scaled_value_rotation(
            n,
            vals,
            dist.bounds,
            method=ve.method,
            implementation=getattr(ve, "circuit_implementation", "optimized"),
        )

    qc = QuantumCircuit(n + 1, name=f"tail_scaled_component_{k}")
    qc.compose(A.circuit, qubits=qc.qubits[:n], inplace=True)
    qc.compose(V.circuit, qubits=qc.qubits, inplace=True)

    return EstimationProblemSpec(
        state_preparation=qc,
        objective_qubits=(n,),
        metadata={"type": "tail_scaled_component", "k": k, "bounds": dist.bounds},
    )


def _encoding_diagnostics(dist, g, ve, *, active_start=0):
    p = np.asarray(dist.pmf, dtype=float)
    p = p / np.sum(p)
    encoded = (piecewise_prefix_probabilities(g, ve.n_segments, active_start=active_start)
               if ve.method == "piecewise_prefix" else g)
    exact_a, encoded_a = float(np.dot(p, g)), float(np.dot(p, encoded))
    return {"exact_amplitude": exact_a, "encoded_amplitude": encoded_a,
            "encoding_bias_amplitude": encoded_a-exact_a,
            "circuit_implementation": getattr(ve,"circuit_implementation","optimized")}


def build_positive_excess_problem(dist: DiscretizedDistribution, k: int, *,
                                  value_encoding: ValueEncodingConfig | None = None,
                                  state_preparation: CircuitArtifact | None = None
                                  ) -> EstimationProblemSpec:
    """Estimate E[(X-q)+], q=bin_values[k]; scale by original range.

    TVaR=q+E[(X-q)+]/(1-alpha). No ratio of two noisy tail estimates.
    On the crossing prefix, approximate positive indices only, keeping the
    objective exactly zero for every nonpositive index. The exact and encoded
    probabilities are recorded independently of any sampling estimator.
    """
    _require_qiskit()
    from qiskit.circuit import QuantumCircuit
    vals = np.asarray(dist.bin_values,dtype=float)
    if not isinstance(k,(int,np.integer)) or not 0 <= k < len(vals):
        raise ValueError("threshold index out of range")
    if np.any(np.diff(vals)<0):
        raise ValueError("bin representatives must be sorted")
    q = float(vals[k]); x_min,x_max = map(float,dist.bounds)
    scale = x_max-x_min
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("finite positive scaling range required")
    g = np.maximum(vals-q,0)/scale
    if np.any(g>1+1e-12) or not np.all(np.isfinite(g)):
        raise ValueError("positive-excess probability outside [0,1]")
    g = np.clip(g,0,1)
    # Strict comparison handles atoms / duplicate representative values.
    active_start = int(np.searchsorted(vals,q,side="right"))
    ve = value_encoding or ValueEncodingConfig()
    n = dist.n_index_qubits
    A = _state_preparation_for(dist,state_preparation)
    if ve.method == "piecewise_prefix":
        V = build_scaled_value_rotation_piecewise_prefix(n,g,(0.,1.),
                n_segments=ve.n_segments,
            implementation=getattr(ve, "circuit_implementation", "optimized"),active_start=active_start)
    else:
        V = build_scaled_value_rotation(n,g,(0.,1.),method=ve.method,implementation=getattr(ve, "circuit_implementation", "optimized"))
    qc=QuantumCircuit(n+1,name=f"positive_excess_{k}")
    qc.compose(A.circuit,qubits=qc.qubits[:n],inplace=True)
    qc.compose(V.circuit,qubits=qc.qubits,inplace=True)
    return EstimationProblemSpec(state_preparation=qc,objective_qubits=(n,),
            post_processing=lambda a: scale*float(a),
            metadata={"type":"positive_excess","k":int(k),"threshold":q,"scale":scale,
                       "active_start":active_start,"bounds":dist.bounds,
                       **_encoding_diagnostics(dist,g,ve,active_start=active_start)})


def to_qiskit_estimation_problem(spec: EstimationProblemSpec):
    """Convert an EstimationProblemSpec to qiskit_algorithms' EstimationProblem.

    This is an optional helper; it requires qiskit-algorithms to be installed.
    """
    try:
        from qiskit_algorithms import EstimationProblem  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "qiskit-algorithms is required for amplitude estimation. Install with: "
            "pip install 'risk_qae[quantum]'"
        ) from exc

    return EstimationProblem(
        state_preparation=spec.state_preparation,
        objective_qubits=list(spec.objective_qubits),
        grover_operator=spec.grover_operator,
        post_processing=spec.post_processing,
    )

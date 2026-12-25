from __future__ import annotations

import math
from typing import Sequence, Tuple

import numpy as np

from ..types import CircuitArtifact


def _require_qiskit() -> None:
    try:
        import qiskit  # noqa: F401
    except Exception as exc:  # pragma: no cover
        raise ImportError(
            "Qiskit is required for circuit construction. Install with: "
            "pip install 'risk_qae[quantum]'"
        ) from exc


def _theta_from_prob(p: float) -> float:
    # Want P(|1>) = p after RY(theta) on |0>
    # sin(theta/2)^2 = p -> theta = 2*arcsin(sqrt(p))
    p = min(max(float(p), 0.0), 1.0)
    return 2.0 * float(np.arcsin(np.sqrt(p)))


def _append_multiplexed_ry(qc, controls, target, probabilities):
    """Uniformly controlled RY; Qiskit ordering is target, then low-to-high controls."""
    from qiskit.circuit.library import UCRYGate
    angles = [_theta_from_prob(p) for p in probabilities]
    if not any(angles):
        return
    if not controls:
        qc.ry(angles[0], target)
        return
    qc.append(UCRYGate(angles), [target, *controls])


def _validate_implementation(implementation):
    if implementation not in ("legacy", "optimized"):
        raise ValueError("implementation must be 'legacy' or 'optimized'")


def build_scaled_value_rotation(
    n_index_qubits: int,
    bin_values: Sequence[float],
    bounds: tuple[float, float],
    *,
    method: str = "naive_table",
    implementation: str = "optimized",
) -> CircuitArtifact:
    """Build a value-encoding circuit that maps X into an objective qubit probability.

    For each basis state |i> (index register), apply a controlled RY on the objective qubit
    such that:

        P(objective=1 | i) = g(x_i),

    where g(x) = (x - x_min)/(x_max - x_min) clipped to [0,1].

    Layout:
        index register: n_index_qubits
        objective qubit: 1 qubit, appended last

    Notes
    -----
    The explicit legacy implementation uses a naive table-lookup: one multi-controlled rotation per bin. The optimized implementation uses an equivalent uniformly controlled RY multiplexor.
    This is acceptable for low qubit counts (e.g., 2**8=256 bins) and is friendly to tensor-network
    simulators where depth may be less problematic than state-vector size.

    Future versions can swap this out for a structured qROM-based loader.
    """
    _require_qiskit()
    _validate_implementation(implementation)
    from qiskit.circuit import QuantumCircuit
    from qiskit.circuit.library import RYGate
    from qiskit.circuit.library import MCMT

    if n_index_qubits <= 0:
        raise ValueError("n_index_qubits must be >= 1.")
    n_states = 2**n_index_qubits
    if len(bin_values) != n_states:
        raise ValueError(
            f"bin_values must have length {n_states} (got {len(bin_values)})."
        )

    x_min, x_max = bounds
    denom = float(x_max - x_min)
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("bounds must satisfy x_max > x_min and be finite.")

    xs = np.asarray(bin_values, dtype=float)
    g = (xs - float(x_min)) / denom
    g = np.clip(g, 0.0, 1.0)

    qc = QuantumCircuit(n_index_qubits + 1, name="val_encode")
    index_qubits = list(qc.qubits[:n_index_qubits])
    obj = qc.qubits[n_index_qubits]

    def apply_mc_ry(theta: float, i: int) -> None:
        bits = [(i >> b) & 1 for b in range(n_index_qubits)]
        zeros = [q for q, bit in zip(index_qubits, bits) if bit == 0]
        for q in zeros:
            qc.x(q)

        # Try native multi-controlled RY if available
        if hasattr(qc, "mcry"):
            qc.mcry(theta, index_qubits, obj, None, mode="noancilla")
        else:
            # Generic: MCMT(RYGate(theta), num_ctrl_qubits, 1)
            gate = MCMT(
                RYGate(theta), num_ctrl_qubits=n_index_qubits, num_target_qubits=1
            )
            qc.append(gate, index_qubits + [obj])

        for q in zeros:
            qc.x(q)

    if method not in ("naive_table", "table"):
        raise ValueError("Only method='naive_table' is supported in v0.1.")

    if implementation == "optimized":
        _append_multiplexed_ry(qc, index_qubits, obj, g)
    else:
        for i in range(n_states):
            theta = _theta_from_prob(float(g[i]))
            if theta == 0.0:
                continue
            apply_mc_ry(theta, i)

    return CircuitArtifact(
        circuit=qc,
        objective_qubits=(n_index_qubits,),
        ancilla_qubits=(),
        metadata={
            "method": method,
            "implementation": implementation,
            "bounds": bounds,
            "n_index_qubits": n_index_qubits,
        },
    )


def piecewise_prefix_probabilities(probabilities, n_segments, *, active_start=0):
    """Unweighted within-prefix mean on active suffix; inactive indices stay zero."""
    g = np.asarray(probabilities, dtype=float)
    N = len(g)
    if g.ndim != 1 or N < 1 or N & (N-1) or not np.all(np.isfinite(g)) or np.any((g < 0) | (g > 1)):
        raise ValueError("finite probability vector with power-of-two length required")
    if n_segments < 1 or n_segments > N or n_segments & (n_segments-1):
        raise ValueError("n_segments must be a power of two and <= number of states")
    if not isinstance(active_start, (int, np.integer)) or not 0 <= active_start <= N:
        raise ValueError("active_start out of range")
    out = np.zeros_like(g)
    width = N // n_segments
    for start in range(0, N, width):
        a = max(start, active_start)
        b = start + width
        if a < b:
            out[a:b] = np.mean(g[a:b])
    return out


def build_scaled_value_rotation_piecewise_prefix(
    n_index_qubits: int,
    bin_values: Sequence[float],
    bounds: tuple[float, float],
    *,
    n_segments: int = 16,
    active_start: int = 0,
    implementation: str = "optimized",
) -> CircuitArtifact:
    """
    Piecewise value encoding using prefix controls on the MSBs.

    This replaces the O(2^n) naive table lookup with O(n_segments * log2(n_segments))
    multi-controlled rotations, where n_segments is a power of two.

    Each nominal prefix uses the unweighted mean g(x) on its active indices.
    active_start=0 preserves historical mean encoding; a strict tail/excess
    suffix splits only the crossing prefix into disjoint dyadic controls,
    so indices below active_start never receive positive probability.

    Optimized implementation uses an MSB multiplexor for complete prefixes; the single crossing suffix retains disjoint dyadic rotations. Legacy implementation retains per-prefix controlled rotations.

    Returns a CircuitArtifact consistent with build_scaled_value_rotation().
    """
    _require_qiskit()
    _validate_implementation(implementation)
    from qiskit.circuit import QuantumCircuit
    from qiskit.circuit.library import RYGate, MCMT

    if n_index_qubits <= 0:
        raise ValueError("n_index_qubits must be >= 1.")
    n_states = 2**n_index_qubits
    if len(bin_values) != n_states:
        raise ValueError(
            f"bin_values must have length {n_states} (got {len(bin_values)})."
        )

    if n_segments < 1 or n_segments > n_states or (n_segments & (n_segments - 1)) != 0:
        raise ValueError("n_segments must be a power of two and <= 2**n_index_qubits.")

    x_min, x_max = bounds
    denom = float(x_max - x_min)
    if not np.isfinite(denom) or denom <= 0:
        raise ValueError("bounds must satisfy x_max > x_min and be finite.")

    m = int(math.log2(n_segments))  # number of MSB control bits
    seg_size = 2 ** (n_index_qubits - m)

    xs = np.asarray(bin_values, dtype=float)
    g = (xs - float(x_min)) / denom
    g = np.clip(g, 0.0, 1.0)

    qc = QuantumCircuit(n_index_qubits + 1, name="val_encode_piecewise")
    index_qubits = list(qc.qubits[:n_index_qubits])
    obj = qc.qubits[n_index_qubits]

    encoded = piecewise_prefix_probabilities(g, n_segments, active_start=active_start)

    def apply_prefix_controlled_ry(theta, start, size):
        # Dyadic, aligned index interval [start,start+size) corresponds to MSBs.
        bits_free = size.bit_length()-1
        controls = index_qubits[bits_free:]
        zeros = [q for bit, q in enumerate(controls, start=bits_free)
                 if ((start >> bit) & 1) == 0]
        for q in zeros:
            qc.x(q)
        if not controls:
            qc.ry(theta, obj)
        elif len(controls) == 1:
            qc.cry(theta, controls[0], obj)
        elif hasattr(qc, "mcry"):
            qc.mcry(theta, controls, obj, None, mode="noancilla")
        else:
            qc.append(MCMT(RYGate(theta), len(controls), 1), controls+[obj])
        for q in zeros:
            qc.x(q)

    # All complete prefixes share a single uniformly controlled rotation.
    # The only possible partial prefix stays out of that multiplexor and is
    # implemented exactly with its existing dyadic suffix rotations.
    if implementation == "optimized":
        prefix_prob = encoded[::seg_size]
        _append_multiplexed_ry(qc, index_qubits[n_index_qubits-m:], obj, prefix_prob)
        segments_to_handle = ([active_start // seg_size]
                              if active_start % seg_size else [])
    else:
        segments_to_handle = range(n_segments)
    for s in segments_to_handle:
        start = max(s*seg_size, active_start)
        end = (s+1)*seg_size
        if start >= end:
            continue
        theta = _theta_from_prob(encoded[start])
        if theta == 0.0:
            continue
        while start < end:
            remaining = end-start
            max_size = 1 << (remaining.bit_length()-1)
            alignment = (start & -start) if start else max_size
            size = min(max_size, alignment)
            apply_prefix_controlled_ry(theta, start, size)
            start += size

    return CircuitArtifact(
        circuit=qc,
        objective_qubits=(n_index_qubits,),
        ancilla_qubits=(),
        metadata={
            "method": "piecewise_prefix",
            "implementation": implementation,
            "n_segments": int(n_segments),
            "active_start": int(active_start),
            "bounds": bounds,
            "n_index_qubits": n_index_qubits,
        },
    )

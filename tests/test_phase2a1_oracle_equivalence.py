from types import SimpleNamespace
import numpy as np
import pytest
from qiskit.quantum_info import Operator, Statevector

from risk_qae.circuits.value_encoding import (
    build_scaled_value_rotation, build_scaled_value_rotation_piecewise_prefix,
    piecewise_prefix_probabilities,
)
from risk_qae.circuits.indicator import build_indicator_leq_index, build_indicator_geq_index
from risk_qae.circuits.problems import build_mean_problem, build_positive_excess_problem, build_cdf_problem
from risk_qae.circuits.grover import build_grover_operator
from risk_qae.discretization.histogram import DiscretizedDistribution


def _ve(implementation, n_segments):
    return SimpleNamespace(method="piecewise_prefix", n_segments=n_segments,
                           circuit_implementation=implementation)


def _random_dist(n):
    rng=np.random.default_rng(934+n)
    p=rng.random(2**n); p[::7]=0; p=p/p.sum()
    vals=np.linspace(0.,100.,2**n)
    vals[2:4]=vals[1] # duplicate atom
    return DiscretizedDistribution(n,p,np.linspace(0.,100.,2**n+1),
                                   vals,(0.,100.),0.,.01)


@pytest.mark.parametrize("n",[1,2,3,4])
def test_table_full_unitary(n):
    values=np.random.default_rng(n).random(2**n)
    legacy=build_scaled_value_rotation(n,values,(0.,1.),implementation="legacy")
    optimized=build_scaled_value_rotation(n,values,(0.,1.),implementation="optimized")
    assert Operator(legacy.circuit).equiv(Operator(optimized.circuit),atol=2e-10)
    np.testing.assert_allclose(Operator(legacy.circuit).data,Operator(optimized.circuit).data,atol=2e-10)


@pytest.mark.parametrize("n",[1,2,3,4])
def test_every_prefix_crossing_and_full_unitary(n):
    n_states=2**n
    g=np.random.default_rng(n+10).random(n_states)
    for active_start in range(n_states+1):
        for m in range(n+1):
            segments=2**m
            l=build_scaled_value_rotation_piecewise_prefix(n,g,(0.,1.),n_segments=segments,active_start=active_start,implementation="legacy")
            o=build_scaled_value_rotation_piecewise_prefix(n,g,(0.,1.),n_segments=segments,active_start=active_start,implementation="optimized")
            np.testing.assert_allclose(Operator(l.circuit).data,Operator(o.circuit).data,atol=2e-10)


@pytest.mark.parametrize("n",[1,2,3,4])
def test_every_cdf_and_tail_comparator(n):
    for k in range(2**n):
        for build in (build_indicator_leq_index,build_indicator_geq_index):
            legacy=build(n,k,method="legacy"); optimized=build(n,k,method="dyadic")
            np.testing.assert_allclose(Operator(legacy.circuit).data,Operator(optimized.circuit).data,atol=2e-10)


@pytest.mark.parametrize("n",[6,8,10])
@pytest.mark.parametrize("kind",["mean","excess","cdf"])
def test_large_randomized_oracles_and_grover(n,kind):
    d=_random_dist(n); k=2**n//5+1
    if kind=="mean":
        fn=lambda impl:build_mean_problem(d,value_encoding=_ve(impl,64))
        expected_g=piecewise_prefix_probabilities(d.bin_values/100,64)
    elif kind=="excess":
        fn=lambda impl:build_positive_excess_problem(d,k,value_encoding=_ve(impl,64))
        expected_g=piecewise_prefix_probabilities(np.maximum(d.bin_values-d.bin_values[k],0.)/100,64,active_start=k+1)
    else:
        fn=lambda impl:build_cdf_problem(d,k,implementation=impl)
        expected_g=(np.arange(2**n)<=k).astype(float)
    spec=fn("optimized"); state=Statevector.from_instruction(spec.state_preparation)
    assert np.isfinite(state.data).all()
    np.testing.assert_allclose(abs(state.data[2**n:])**2,d.pmf*expected_g,atol=2e-10,rtol=0)
    # Full 10-qubit legacy CDF enumerates O(2^n) high-control gates; optimized
    # truth is checked at 10 and explicit legacy truth/phase at <=8.
    if n<10 or kind!="cdf":
        reference=fn("legacy")
        state_l=Statevector.from_instruction(reference.state_preparation)
        np.testing.assert_allclose(state.data,state_l.data,atol=2e-9)
    theta=np.arcsin(np.sqrt(np.dot(d.pmf,expected_g)))
    grover=build_grover_operator(spec.state_preparation,spec.objective_qubits)
    for power in (1,2):
        state=state.evolve(grover)
        assert state.probabilities([n])[1]==pytest.approx(np.sin((2*power+1)*theta)**2,abs=2e-9)


def test_ten_qubit_max_segments_duplicate_atom_and_empty_excess():
    n=10; d=_random_dist(n)
    for k in (1,2**n-1):
        spec=build_positive_excess_problem(d,k,value_encoding=_ve("optimized",2**n))
        state=Statevector.from_instruction(spec.state_preparation)
        g=np.maximum(d.bin_values-d.bin_values[k],0)/100
        np.testing.assert_allclose(abs(state.data[2**n:])**2,d.pmf*g,atol=2e-10,rtol=0)


@pytest.mark.parametrize("n",[3,6,8])
def test_reused_state_preparation_matches_fresh_and_is_unchanged(n):
    from risk_qae.circuits.stateprep import build_state_preparation
    d=_random_dist(n)
    artifact=build_state_preparation(d.pmf)
    original_circuit=artifact.circuit.copy(); metadata=artifact.metadata.copy()
    ve=_ve("optimized",min(64,2**n)); k=2**n//3
    builders=[
        lambda prep: build_mean_problem(d,value_encoding=ve,state_preparation=prep),
        lambda prep: build_cdf_problem(d,k,state_preparation=prep),
        lambda prep: build_positive_excess_problem(d,k,value_encoding=ve,state_preparation=prep),
    ]
    for build in builders:
        fresh,reused=build(None),build(artifact)
        assert fresh.state_preparation.count_ops()==reused.state_preparation.count_ops()
        vectors=[Statevector.from_instruction(spec.state_preparation) for spec in (fresh,reused)]
        np.testing.assert_allclose(vectors[0].data,vectors[1].data,atol=2e-12)
        for i,spec in enumerate((fresh,reused)):
            vectors[i]=vectors[i].evolve(build_grover_operator(spec.state_preparation,spec.objective_qubits))
        np.testing.assert_allclose(vectors[0].data,vectors[1].data,atol=2e-12)
    assert artifact.circuit==original_circuit and artifact.metadata==metadata


def test_reuse_rejects_mismatched_distribution():
    from risk_qae.circuits.stateprep import build_state_preparation
    d=_random_dist(3)
    prep=build_state_preparation(np.roll(d.pmf,1))
    with pytest.raises(ValueError,match="does not match"):
        build_cdf_problem(d,1,state_preparation=prep)

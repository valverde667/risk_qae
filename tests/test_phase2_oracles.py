import numpy as np
import pytest

from risk_qae.config import ValueEncodingConfig
from risk_qae.discretization.histogram import DiscretizedDistribution
from risk_qae.circuits.problems import build_cdf_problem, build_mean_problem, build_positive_excess_problem
from risk_qae.circuits.value_encoding import piecewise_prefix_probabilities

qiskit = pytest.importorskip('qiskit')
from qiskit.quantum_info import Statevector


def dist():
    # CDF atom at 3: F(1)=.1, F(3)=.9. Exact ES(.8)=6.
    return DiscretizedDistribution(2, np.array([.1,.8,.1,0.]),
        np.array([0.,2.,4.,10.,12.]), np.array([1.,3.,9.,11.]), (0.,12.), 0., 1/12)


def objective(spec):
    sv=Statevector.from_instruction(spec.state_preparation)
    return sv.probabilities(list(spec.objective_qubits))[1]


@pytest.mark.parametrize('k',[0,1,2,3])
def test_exact_cdf(k):
    d=dist(); s=build_cdf_problem(d,k)
    expected=d.pmf[:k+1].sum()
    assert objective(s)==pytest.approx(expected,abs=2e-12)
    assert s.metadata['exact_amplitude']==pytest.approx(expected,abs=2e-12)


@pytest.mark.parametrize('method,segments',[('naive_table',4),('table',4),('piecewise_prefix',4)])
def test_exact_excess_atom(method,segments):
    d=dist(); s=build_positive_excess_problem(d,1,value_encoding=ValueEncodingConfig(method=method,n_segments=segments))
    a=objective(s)
    assert a==pytest.approx(.05,abs=2e-12)
    assert s.post_processing(a)==pytest.approx(.6,abs=2e-12)
    assert 3+s.post_processing(a)/(.2)==pytest.approx(6.,abs=2e-12)
    assert s.metadata['encoding_bias_amplitude']==pytest.approx(0.,abs=2e-12)


@pytest.mark.parametrize('segments',[1,2,4])
def test_prefix_mean_and_excess_comparator(segments):
    d=dist(); ve=ValueEncodingConfig(method='piecewise_prefix',n_segments=segments)
    m=build_mean_problem(d,value_encoding=ve)
    assert objective(m)==pytest.approx(m.metadata['encoded_amplitude'],abs=2e-12)
    assert m.metadata['exact_amplitude']==pytest.approx(np.dot(d.pmf,d.bin_values)/12)
    s=build_positive_excess_problem(d,0,value_encoding=ve)
    a=objective(s)
    assert a==pytest.approx(s.metadata['encoded_amplitude'],abs=2e-12)
    sv=Statevector.from_instruction(s.state_preparation)
    assert abs(sv.data[4])**2 < 1e-20
    expected=np.dot(d.pmf,np.maximum(d.bin_values-d.bin_values[0],0))/12
    assert s.metadata['exact_amplitude']==pytest.approx(expected,abs=2e-12)


def test_prefix_no_tail_and_fractional_prefix():
    d=dist()
    for n in [1,2,4]:
        v=build_positive_excess_problem(d,3,value_encoding=ValueEncodingConfig(method='piecewise_prefix',n_segments=n))
        assert objective(v)==pytest.approx(0.,abs=2e-12)
        assert v.metadata['encoded_amplitude']==0
    np.testing.assert_allclose(piecewise_prefix_probabilities([0.,.2,.4,.6],1,active_start=1),[0.,.4,.4,.4])


@pytest.mark.parametrize('segments',[1,2,4,8])
def test_three_qubit_prefix_suffix_exact_support(segments):
    vals=np.array([0.,1.,1.,3.,6.,8.,10.,12.])
    p=np.array([.02,.05,.5,.04,.09,.03,.12,.15])
    d=DiscretizedDistribution(3,p,np.linspace(0,12,9),vals,(0.,12.),0.,1/12)
    # Equal representatives at k=1/2 require strict positive support after both.
    spec=build_positive_excess_problem(d,1,value_encoding=ValueEncodingConfig(method='piecewise_prefix',n_segments=segments))
    g=np.maximum(vals-1.,0.)/12.
    expected=piecewise_prefix_probabilities(g,segments,active_start=3)
    state=Statevector.from_instruction(spec.state_preparation)
    np.testing.assert_allclose(np.abs(state.data[8:])**2,p*expected,atol=2e-12,rtol=0)
    assert spec.metadata['encoded_amplitude']==pytest.approx(np.dot(p,expected),abs=2e-12)

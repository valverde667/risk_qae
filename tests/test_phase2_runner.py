"""Deterministic resource/seed tests; no shot-based simulator execution."""
import pytest

from qiskit.circuit import QuantumCircuit
from risk_qae.ae.accounting import validated_counts
from risk_qae.ae.budgeted_ae import BudgetedAERunner
from risk_qae.ae.grover_mle import GroverMLEAERunner
from risk_qae.config import BudgetConfig, BackendConfig
from risk_qae.types import BackendHandle, EstimationProblemSpec


class CountsResult:
    def __init__(self,counts):
        self.counts=counts
    def get_counts(self):
        return self.counts


class FakeJob:
    def __init__(self,counts):
        self.counts=counts
    def result(self):
        return [CountsResult(self.counts)]


class MockSampler:
    def __init__(self,missing=False):
        self.requests=[]
        self.missing=missing
    def run(self,pubs,*,shots):
        self.requests.append(shots)
        return FakeJob({"0":shots-int(self.missing)})


@pytest.mark.parametrize("bad", [{"0":1},{"0":2,"10":1},{"0":-1,"1":4},{"0":3.0},{"0":True}])
def test_bad_counts_rejected(bad):
    with pytest.raises(ValueError):
        validated_counts(bad,3)


def test_shot_validation():
    assert validated_counts({"1":3},3)==(0,3)


def spec():
    a=QuantumCircuit(1)
    a.x(0)
    return EstimationProblemSpec(state_preparation=a,objective_qubits=(0,),metadata={})


@pytest.mark.parametrize("runner",[BudgetedAERunner(),GroverMLEAERunner(powers=(0,1,2,4,8))])
def test_caps_and_ledger(runner):
    sampler=MockSampler()
    res=runner.run(spec(),budget=BudgetConfig(total_shots=17,shots_per_call=5,max_circuit_calls=3,seed=7),
                   backend=BackendHandle(sampler=sampler))
    d=res.diagnostics
    assert res.shots_used==15
    assert res.circuits_run==3
    assert sampler.requests==[5,5,5]
    assert d["shots_unused"]==2 and d["stop_reason"]=="call_budget"
    assert sum(x["returned_shots"] for x in d["call_ledger"])==15
    assert d["weighted_a_calls"]==(45 if isinstance(runner,GroverMLEAERunner) else 15)


def test_finite_schedule_leaves_budget():
    res=GroverMLEAERunner(powers=(0,1)).run(spec(),budget=BudgetConfig(total_shots=100,shots_per_call=10,max_circuit_calls=20),
                                           backend=BackendHandle(sampler=MockSampler()))
    assert res.shots_used==20
    assert res.diagnostics["shots_unused"]==80
    assert res.diagnostics["stop_reason"]=="schedule_exhausted"
    assert res.diagnostics["weighted_a_calls"]==40


@pytest.mark.parametrize("runner",[BudgetedAERunner(),GroverMLEAERunner(powers=(0,))])
def test_backend_partial_shots_fail(runner):
    with pytest.raises(ValueError,match="backend returned"):
        runner.run(spec(),budget=BudgetConfig(total_shots=10,shots_per_call=10,max_circuit_calls=1),
                   backend=BackendHandle(sampler=MockSampler(missing=True)))


def test_seed_stream_replays_and_never_reuses_calls(monkeypatch):
    from risk_qae.backends import aer
    observed=[]
    def fake_transpile(pubs,**kw):
        observed.append(("transpile",kw["seed_transpiler"]))
        return pubs
    class FakeAer:
        def __init__(self,**kw): observed.append(("sim",kw["seed"]))
        def run(self,pubs,*,shots): return FakeJob({"0":shots})
    monkeypatch.setattr(aer,"transpile",fake_transpile)
    monkeypatch.setattr(aer,"AerSamplerV2",FakeAer)
    def replay():
        sampler=aer.SeededAerSampler(BackendConfig(provider="aer"),seed=11)
        records=[]
        for _ in range(12):
            sampler.run([object()],shots=1)
            records.append(sampler.last_call_seeds.copy())
        return records
    first=replay(); second=replay()
    assert first==second
    assert len({r["seed_simulator"] for r in first})==12
    assert len({r["seed_transpiler"] for r in first})==12
    assert observed[:24]==observed[24:]

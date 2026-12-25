"""Deterministic end-to-end orchestration checks; no stochastic simulator."""
import numpy as np
import pytest
from dataclasses import replace

from risk_qae.ae.results import AEResult
from risk_qae.config import RiskQAEConfig, BudgetConfig, ValueEncodingConfig, DiscretizationConfig
from risk_qae.types import BackendHandle
from risk_qae.metrics import quantum as q
from risk_qae.metrics.classical import classical_var, classical_tvar


class ExactRunner:
    def __init__(self): self.budgets=[]
    def run(self,problem,*,budget,backend,**kwargs):
        self.budgets.append(budget)
        a=problem.metadata["encoded_amplitude"]
        val=problem.post_processing(a) if problem.post_processing else a
        return AEResult(float(val),(float(val),float(val)),1,1,
                        {"call_ledger":[{"k":0,"requested_shots":1,"returned_shots":1,
                          "ones":0,"zeros":1,"weighted_a_calls":1}]})


def config(**kwargs):
    cfg=RiskQAEConfig(budget=BudgetConfig(total_shots=200,max_circuit_calls=20,shots_per_call=10,seed=7),
                      value_encoding=ValueEncodingConfig(method="table",n_segments=4),
                      discretization=DiscretizationConfig(n_index_qubits=2))
    return replace(cfg,**kwargs)


def test_exact_pipeline_atoms_accounting_and_seed(monkeypatch):
    data={"pmf":[.1,.8,.1,0.],"bin_values":[1.,3.,9.,11.]}
    r=ExactRunner();seed_calls=[]
    monkeypatch.setattr(q,"_get_ae_runner",lambda cfg:r)
    def backend(cfg,**kwargs):
        seed_calls.append(kwargs["seed"])
        return BackendHandle(metadata={"test":"exact"})
    monkeypatch.setattr(q,"get_backend",backend)
    cfg=config()
    out=q.estimate_risk_measures(data,alphas=[.05,.8],config=cfg)
    assert seed_calls==[7]
    assert out.mean.mean==pytest.approx(3.4)
    assert out.var[.05].var==1.
    assert out.var[.8].var==3.
    assert out.tvar[.8].tvar==pytest.approx(6.)
    assert out.tvar[.05].tvar>=out.var[.05].var
    assert out.tvar[.8].tail_prob==pytest.approx(.2)
    assert out.tvar[.8].tail_prob_shots_used==0
    assert out.total_shots_used==out.total_circuits_run==len(r.budgets)==7
    assert out.resource_accounting["weighted_a_calls"]==7
    assert len(out.resource_accounting["call_ledger"])==7
    assert out.config_frozen["value_encoding"]["method"]=="table"


def test_histogram_object_unchanged_below_threshold(monkeypatch):
    data={"samples":np.arange(101.)}
    r=ExactRunner()
    monkeypatch.setattr(q,"_get_ae_runner",lambda cfg:r)
    cfg=config()
    dist=q._discretize(data,cfg)
    original=q._fingerprint(dist)
    monkeypatch.setattr(q,"_discretize",lambda data,cfg: dist)
    out=q.estimate_risk_measures(data,alphas=[.05,.99],config=cfg,
                                 backend=BackendHandle(metadata={}))
    assert out.discretization_summary["distribution_fingerprint"]==original
    for a in [.05,.99]:
        assert out.var[a].var==classical_var(dist,a).var
        assert out.tvar[a].tvar==pytest.approx(classical_tvar(dist,a).tvar)
        assert out.var[a].diagnostics["distribution_fingerprint"]==original
        assert out.tvar[a].diagnostics["distribution_fingerprint"]==original
        assert out.tvar[a].tvar>=out.var[a].var


def test_tight_global_caps_reject_before_backend(monkeypatch):
    def backend(*args,**kwargs):
        raise AssertionError("should not create backend")
    monkeypatch.setattr(q,"get_backend",backend)
    cfg=config(budget=BudgetConfig(total_shots=5,max_circuit_calls=3,shots_per_call=2))
    with pytest.raises(ValueError,match="global budget"):
        q.estimate_risk_measures({"pmf":[.25]*4,"bin_values":[1,2,3,4]},config=cfg)


def test_grover_probability_identity_on_positive_excess():
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    from risk_qae.circuits.problems import build_positive_excess_problem
    from risk_qae.circuits.grover import build_grover_operator
    dist=q._discretize({"pmf":[.1,.8,.1,0.],"bin_values":[1.,3.,9.,11.]},config())
    spec=build_positive_excess_problem(dist,1,value_encoding=ValueEncodingConfig(method="table"))
    A=spec.state_preparation
    G=build_grover_operator(A,spec.objective_qubits)
    theta=np.arcsin(np.sqrt(spec.metadata["exact_amplitude"]))
    for k in (0,1,2,4,8):
        qc=QuantumCircuit(A.num_qubits);qc.compose(A,inplace=True)
        for _ in range(k):qc.compose(G,inplace=True)
        got=Statevector.from_instruction(qc).probabilities(list(spec.objective_qubits))[1]
        assert got==pytest.approx(np.sin((2*k+1)*theta)**2,abs=1e-10)

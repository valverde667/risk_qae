"""Pure test of CDF problem lifetime; no sampler execution."""
from dataclasses import replace
import numpy as np
from risk_qae.config import RiskQAEConfig, ValueEncodingConfig, BudgetConfig
from risk_qae.metrics import quantum as q
from risk_qae.types import BackendHandle
from risk_qae.ae.results import AEResult

class Exact:
    def run(self,problem,*,budget,backend,**kw):
        a=problem.metadata["encoded_amplitude"]
        val=problem.post_processing(a) if problem.post_processing else a
        return AEResult(val,(val,val),1,1,{"call_ledger":[{"k":0,"requested_shots":1,
              "returned_shots":1,"zeros":1,"ones":0,"weighted_a_calls":1}]})

def test_shared_cdf_specification_never_reuses_samples(monkeypatch):
    monkeypatch.setattr(q,"_get_ae_runner",lambda c:Exact())
    data={"pmf":[.1,.8,.1,0],"bin_values":[1,3,9,11]}
    cfg=RiskQAEConfig(budget=BudgetConfig(total_shots=200,max_circuit_calls=25),
                      value_encoding=ValueEncodingConfig(method="table",n_segments=4))
    builds=[];original=q.build_state_preparation
    def spy(pmf):
        builds.append(1)
        return original(pmf)
    monkeypatch.setattr(q,"build_state_preparation",spy)
    out=q.estimate_risk_measures(data,alphas=[.05,.8],config=cfg,backend=BackendHandle())
    assert len(builds)==1
    assert out.var[.8].diagnostics["bisection_trace"][0]["oracle_cache_hit"]
    legacy=replace(cfg,value_encoding=replace(cfg.value_encoding,circuit_implementation="legacy"))
    other=q.estimate_risk_measures(data,alphas=[.05,.8],config=legacy,backend=BackendHandle())
    assert not any(t["oracle_cache_hit"] for v in other.var.values() for t in v.diagnostics["bisection_trace"])
    assert out.total_shots_used==other.total_shots_used==7
    assert np.allclose([v.var for v in out.var.values()],[v.var for v in other.var.values()])
    assert np.allclose([v.tvar for v in out.tvar.values()],[v.tvar for v in other.tvar.values()])

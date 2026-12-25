"""Histogram-preserving, shots-budgeted mean, quantile and expected shortfall.

All three metrics target the representative-valued PMF used by the oracles.
For a fixed estimated threshold q, q + E[(X-q)+]/(1-alpha) is the convex
expected-shortfall objective; it equals ES when q is a true alpha quantile.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
import math
from time import perf_counter
from typing import Any

import numpy as np

from ..ae.accounting import resource_stage, resource_timing
from ..ae.budgeted_ae import BudgetedAERunner
from ..ae.grover_mle import GroverMLEAERunner
from ..backends.factory import get_backend
from ..config import RiskQAEConfig
from ..discretization.histogram import HistogramDiscretizer
from ..types import BackendHandle, LossData
from ..circuits.stateprep import build_state_preparation
from ..circuits.problems import (
    build_cdf_problem,
    build_mean_problem,
    build_positive_excess_problem,
)
from .classical import classical_var, classical_tvar


@dataclass(frozen=True)
class MeanResult:
    mean: float
    mean_ci: tuple[float, float] | None
    shots_used: int
    circuits_run: int
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class VaRResult:
    alpha: float
    var: float
    var_bin_index: int
    bracket: tuple[float, float]
    shots_used: int
    circuits_run: int
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class TVaRResult:
    alpha: float
    tvar: float
    var_used: float
    tail_prob: float
    tail_mean_numerator: float
    tail_prob_shots_used: int
    tail_prob_circuits_run: int
    tail_component_shots_used: int
    tail_component_circuits_run: int
    # Includes VaR work; top-level pipeline must not count VaR twice.
    shots_used: int
    circuits_run: int
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class RiskMeasuresResult:
    mean: MeanResult
    var: dict[float, VaRResult]
    tvar: dict[float, TVaRResult]
    total_shots_used: int
    total_circuits_run: int
    discretization_summary: dict[str, Any]
    config_frozen: dict[str, Any]
    resource_accounting: dict[str, Any] = field(default_factory=dict)


def _alpha(alpha):
    a = float(alpha)
    if not 0 < a < 1:
        raise ValueError("alpha must be in (0,1)")
    return a


def _budget(cfg, shots, calls):
    if shots < 1 or calls < 1:
        raise ValueError("positive shot and circuit budget required")
    return replace(cfg, budget=replace(cfg.budget,total_shots=int(shots),
                          shots_per_call=min(int(cfg.budget.shots_per_call),int(shots)),
                          max_circuit_calls=int(calls)))


def _validate(cfg):
    b = cfg.budget
    if min(b.total_shots,b.shots_per_call,b.max_circuit_calls) < 1:
        raise ValueError("shot/call budgets must be positive")
    if not 0 < cfg.var_search.shots_fraction_of_total < 1:
        raise ValueError("VaR allocation must lie in (0,1)")
    if cfg.var_search.target_bin_resolution != 1:
        raise ValueError("canonical quantile requires index resolution 1")
    if cfg.value_encoding.circuit_implementation not in ("optimized", "legacy"):
        raise ValueError("unknown circuit implementation")
    if cfg.backend.compile_cache_size < 0:
        raise ValueError("compile cache size must be nonnegative")
    if cfg.var_search.max_iters < 1:
        raise ValueError("positive bisection iteration cap required")


def _discretize(data, cfg):
    return HistogramDiscretizer().fit(data,dcfg=cfg.discretization,bcfg=cfg.bounds)


def _fingerprint(dist):
    h = sha256()
    for x in (dist.pmf,dist.bin_edges,dist.bin_values,np.asarray(dist.bounds)):
        h.update(np.asarray(x,dtype="<f8").tobytes())
    return h.hexdigest()


def _runner_cap(cfg):
    if cfg.ae.method == "grover_mle":
        return len(cfg.ae.grover_powers) if cfg.ae.grover_powers is not None else 5
    return int(cfg.budget.max_circuit_calls)


def _get_ae_runner(cfg):
    if cfg.ae.method == "budgeted_fixed_schedule":
        return BudgetedAERunner()
    if cfg.ae.method == "grover_mle":
        return GroverMLEAERunner(grid_size=int(cfg.ae.grover_mle_grid_size),powers=cfg.ae.grover_powers)
    raise ValueError(f"Unknown AE method: {cfg.ae.method}")


def _run(problem,cfg,bh):
    r=_get_ae_runner(cfg).run(problem,budget=cfg.budget,backend=bh,
        epsilon_target=cfg.ae.epsilon_target,alpha_confidence=cfg.ae.alpha_confidence)
    if not (0 < r.shots_used <= cfg.budget.total_shots and
            0 < r.circuits_run <= cfg.budget.max_circuit_calls and math.isfinite(r.estimate)):
        raise RuntimeError("invalid or over-budget AE result")
    return r


def _diag(problem,res):
    d=dict(res.diagnostics or {})
    d["oracle"]=dict(problem.metadata or {})
    d["estimate_units"]=float(res.estimate)
    d["ci_units"]=res.ci
    return d


def _ledger(diag,stage):
    return [{**entry,"stage":stage} for entry in diag.get("call_ledger",[])]


def _shared_preparation(dist,cfg):
    # One immutable preparation artifact per exact distribution/pipeline.
    if cfg.value_encoding.circuit_implementation=="legacy":
        return None
    with resource_stage("pipeline_preparation"):
        t=perf_counter()
        artifact=build_state_preparation(dist.pmf)
        resource_timing("state_preparation",perf_counter()-t)
    return artifact


def _mean(dist,cfg,bh,*,state_preparation=None):
    with resource_stage("mean"):
        t=perf_counter()
        spec=build_mean_problem(dist,value_encoding=cfg.value_encoding,state_preparation=state_preparation)
        oracle_seconds=perf_counter()-t
        resource_timing("oracle_construction",oracle_seconds)
        r=_run(spec,cfg,bh)
    d=_diag(spec,r)
    d["oracle_construction_seconds"]=oracle_seconds
    d["distribution_fingerprint"]=_fingerprint(dist)
    return MeanResult(float(r.estimate),r.ci,int(r.shots_used),int(r.circuits_run),d)


def _worst_steps(dist,cfg):
    steps=int(dist.n_index_qubits)
    if cfg.var_search.max_iters < steps:
        raise ValueError("iteration cap cannot guarantee resolution of all index bins")
    return steps


def _estimate_var_from_dist(dist,alpha,cfg,bh,*,reserve_excess=True,problem_cache=None,state_preparation=None):
    """Bisection invariant CDF(lo)<alpha<=CDF(hi) for exact CDF estimates."""
    a=_alpha(alpha)
    steps=_worst_steps(dist,cfg)
    total,callcap=int(cfg.budget.total_shots),int(cfg.budget.max_circuit_calls)
    frac=cfg.var_search.shots_fraction_of_total
    var_shots=min(int(total*frac),total-int(reserve_excess))
    # Reserve up to a complete Grover schedule for the excess stage.
    reserve=min(_runner_cap(cfg),max(1,callcap-steps)) if reserve_excess else 0
    var_calls=callcap-reserve
    if var_shots < steps or var_calls < steps:
        raise ValueError("budget cannot cover exact-index bisection and reserved excess")
    lo,hi=-1,dist.pmf.size-1   # CDF(-1)=0, CDF(last)=1 known analytically
    shots=calls=0
    trace=[]
    while hi-lo>1:
        remaining=steps-len(trace)
        if remaining<=0:
            raise RuntimeError("bisection did not converge within planned maximum")
        mid=(lo+hi)//2
        # A worst-case step count from the actual register width, not max_iters=32.
        # Preserve historical no recycling between independently budgeted alpha cells.
        step_shots=(var_shots-shots)//remaining
        step_calls=min(_runner_cap(cfg),(var_calls-calls)//remaining)
        c=_budget(cfg,step_shots,step_calls)
        with resource_stage("var_cdf",alpha=a,bin_index=mid):
            t=perf_counter()
            oracle_cache_hit=problem_cache is not None and mid in problem_cache
            if oracle_cache_hit:
                spec=problem_cache[mid]
            else:
                spec=build_cdf_problem(dist,mid,implementation=cfg.value_encoding.circuit_implementation,state_preparation=state_preparation)
                if problem_cache is not None:
                    problem_cache[mid]=spec
            oracle_seconds=perf_counter()-t
            resource_timing("oracle_construction",oracle_seconds,cache_hit=oracle_cache_hit)
            r=_run(spec,c,bh)
        p=float(r.estimate)
        if not -1e-12 <= p <= 1+1e-12:
            raise RuntimeError("CDF estimate outside [0,1]")
        shots+=int(r.shots_used);calls+=int(r.circuits_run)
        trace.append({"k":mid,"cdf_est":p,"ci":r.ci,"shots":int(r.shots_used),
                      "oracle_construction_seconds":oracle_seconds,"oracle_cache_hit":oracle_cache_hit,
                      "circuits":int(r.circuits_run),"ae_diag":_diag(spec,r)})
        # Decision is based only on the estimated CDF; exact amplitude is diagnostic.
        if p>=a:
            hi=mid
        else:
            lo=mid
    k=int(hi)
    d={"bisection_trace":trace,"iters":len(trace),"search_complete":True,
       "distribution_fingerprint":_fingerprint(dist),
       "exact_var_index":classical_var(dist,a).var_bin_index,
       "call_ledger":[e for i,r in enumerate(trace) for e in _ledger(r["ae_diag"],f"cdf:{i}:{r['k']}")],
       "var_shots_budget":var_shots,"var_calls_budget":var_calls}
    return VaRResult(a,float(dist.bin_values[k]),k,
                     (float(dist.bin_edges[k]),float(dist.bin_edges[k+1])),shots,calls,d)


def _estimate_tvar_from_dist(dist,alpha,cfg,bh,vr,*,state_preparation=None):
    a=_alpha(alpha)
    k=int(vr.var_bin_index)
    fp=_fingerprint(dist)
    if (vr.alpha!=a or not 0<=k<dist.pmf.size or
            vr.var!=float(dist.bin_values[k]) or vr.diagnostics.get("distribution_fingerprint")!=fp):
        raise ValueError("VaR result must refer to the same distribution and alpha")
    remaining=int(cfg.budget.total_shots)-int(vr.shots_used)
    remaining_calls=int(cfg.budget.max_circuit_calls)-int(vr.circuits_run)
    c=_budget(cfg,remaining,remaining_calls)
    with resource_stage("tvar_excess",alpha=a,bin_index=k):
        t=perf_counter()
        spec=build_positive_excess_problem(dist,k,value_encoding=cfg.value_encoding,state_preparation=state_preparation)
        oracle_seconds=perf_counter()-t
        resource_timing("oracle_construction",oracle_seconds)
        r=_run(spec,c,bh)
    q=float(vr.var)
    excess=float(r.estimate)
    tol=1e-12*max(1,abs(dist.bounds[1]-dist.bounds[0]))
    if excess < -tol:
        raise RuntimeError("negative positive-excess estimate")
    if excess<0: # numerical roundoff only, not statistical clamping
        excess=0.
    es=q+excess/(1-a)
    if not math.isfinite(es) or es<q-tol:
        raise RuntimeError("invalid expected shortfall estimate")
    meta=dict(spec.metadata or {})
    scale=float(meta.get("scale",dist.bounds[1]-dist.bounds[0]))
    exact_excess=scale*float(meta["exact_amplitude"])
    encoded_excess=scale*float(meta["encoded_amplitude"])
    d=_diag(spec,r)
    d.update({"oracle_construction_seconds":oracle_seconds,"excess_estimate":excess,"exact_excess_at_estimated_q":exact_excess,
              "encoded_excess_at_estimated_q":encoded_excess,
              "exact_objective_at_estimated_q":q+exact_excess/(1-a),
              "encoded_objective_at_estimated_q":q+encoded_excess/(1-a),
              "canonical_reference":classical_tvar(dist,a).tvar,
              "conditional_on_estimated_q_ci":None if r.ci is None else [q+r.ci[0]/(1-a),q+r.ci[1]/(1-a)],
              "point_estimate_above_max":bool(es>dist.bin_values[-1]+tol),
              "tail_probability_definition":"target mass 1-alpha, not estimated strict/inclusive probability",
              "tail_component_raw":dict(r.diagnostics or {}),
              "tail_prob_raw":None,
              "tail_component_early_stop":(r.diagnostics or {}).get("early_stop"),
              "var":dict(vr.diagnostics),
              "distribution_fingerprint":fp,
              "call_ledger":_ledger(dict(r.diagnostics or {}),"positive_excess")})
    # Existing columns remain, but these now refer to the integrated tail,
    # with known target probability and one measured excess expectation.
    return TVaRResult(a,es,q,1-a,es*(1-a),0,0,int(r.shots_used),int(r.circuits_run),
                     int(vr.shots_used+r.shots_used),int(vr.circuits_run+r.circuits_run),d)


def _backend(cfg,backend):
    return backend if backend is not None else get_backend(cfg.backend,seed=cfg.budget.seed)


def estimate_mean(data:LossData,*,config:RiskQAEConfig|None=None,backend:BackendHandle|None=None):
    cfg=config or RiskQAEConfig();_validate(cfg)
    return _mean(_discretize(data,cfg),cfg,_backend(cfg,backend))


def estimate_var(data:LossData,alpha:float,*,config:RiskQAEConfig|None=None,backend:BackendHandle|None=None):
    cfg=config or RiskQAEConfig();_validate(cfg);dist=_discretize(data,cfg)
    return _estimate_var_from_dist(dist,alpha,cfg,_backend(cfg,backend),reserve_excess=False)


def estimate_tvar(data:LossData,alpha:float,*,config:RiskQAEConfig|None=None,
                  backend:BackendHandle|None=None,var_result:VaRResult|None=None):
    cfg=config or RiskQAEConfig();_validate(cfg);dist=_discretize(data,cfg)
    if var_result is not None and backend is None:
        raise ValueError("pass the same backend when reusing a previously computed VaR result")
    bh=_backend(cfg,backend)
    shared=_shared_preparation(dist,cfg)
    vr=var_result or _estimate_var_from_dist(dist,alpha,cfg,bh,state_preparation=shared)
    return _estimate_tvar_from_dist(dist,alpha,cfg,bh,vr,state_preparation=shared)


def _shares(total,n):
    return [total//n+int(i<total%n) for i in range(n)]


def estimate_risk_measures(data:LossData,*,alphas:list[float]|None=None,
                           config:RiskQAEConfig|None=None,backend:BackendHandle|None=None):
    cfg=config or RiskQAEConfig();_validate(cfg)
    alpha_list=[_alpha(a) for a in ([.95,.99] if alphas is None else alphas)]
    if not alpha_list or len(set(alpha_list))!=len(alpha_list):
        raise ValueError("nonempty unique alphas required")
    dist=_discretize(data,cfg)
    steps=_worst_steps(dist,cfg)
    n=len(alpha_list)
    total,calls=int(cfg.budget.total_shots),int(cfg.budget.max_circuit_calls)
    # Keep existing 20% nominal mean allocation (historical floor 1000),
    # ensure remaining stages can each be attempted without overspend.
    frac=cfg.var_search.shots_fraction_of_total
    min_alpha_shots=max(steps+1,math.ceil(steps/frac))
    if total<n*min_alpha_shots+1 or calls<n*(steps+1)+1:
        raise ValueError("global budget too small for mean, quantiles and excess stages")
    mean_shots=min(max(1000,int(.2*total)),total-n*min_alpha_shots)
    mean_calls=min(_runner_cap(cfg),max(1,int(.2*calls)),calls-n*(steps+1))
    alpha_shares=_shares(total-mean_shots,n)
    call_shares=_shares(calls-mean_calls,n)
    bh=_backend(cfg,backend)  # one advancing seed sequence per full pipeline
    shared=_shared_preparation(dist,cfg)
    mr=_mean(dist,_budget(cfg,mean_shots,mean_calls),bh,state_preparation=shared)
    var_res={};tvar_res={}
    # Same distribution and compiler representation; reuse exact CDF specifications
    # for repeated threshold indices across alpha cells (no measurement reuse).
    cdf_cache={} if cfg.value_encoding.circuit_implementation=="optimized" else None
    for a,s,c in zip(alpha_list,alpha_shares,call_shares,strict=True):
        local=_budget(cfg,s,c)
        vr=_estimate_var_from_dist(dist,a,local,bh,problem_cache=cdf_cache,state_preparation=shared)
        tr=_estimate_tvar_from_dist(dist,a,local,bh,vr,state_preparation=shared)
        var_res[a]=vr;tvar_res[a]=tr
    # TVaR totals INCLUDE VaR; do not add VaR again.
    used=mr.shots_used+sum(t.shots_used for t in tvar_res.values())
    used_calls=mr.circuits_run+sum(t.circuits_run for t in tvar_res.values())
    if used>total or used_calls>calls:
        raise RuntimeError("global resource cap violated")
    ledger=_ledger(mr.diagnostics,"mean")
    for a in alpha_list:
        ledger += [{**e,"stage":f"alpha={a}:{e['stage']}"} for e in var_res[a].diagnostics["call_ledger"]+tvar_res[a].diagnostics["call_ledger"]]
    if len(ledger)!=used_calls or sum(e["returned_shots"] for e in ledger)!=used:
        raise RuntimeError("primitive ledger does not reconcile with pipeline usage")
    resources={"nominal_shots":total,"actual_shots":used,"unused_shots":total-used,
               "nominal_calls":calls,"actual_calls":used_calls,"unused_calls":calls-used_calls,
               "weighted_a_calls":sum(e["weighted_a_calls"] for e in ledger),
               "call_ledger":ledger,"mean_shots_budget":mean_shots,"mean_calls_budget":mean_calls,
               "alpha_shots_budgets":dict(zip(alpha_list,alpha_shares)),
               "alpha_calls_budgets":dict(zip(alpha_list,call_shares)),
               "backend_metadata":dict(bh.metadata or {})}
    return RiskMeasuresResult(mr,var_res,tvar_res,int(used),int(used_calls),
             {"n_index_qubits":dist.n_index_qubits,"n_bins":dist.pmf.size,"bounds":tuple(map(float,dist.bounds)),
              "clip_percentiles":tuple(map(float,cfg.bounds.clip_percentiles)),
              "distribution_fingerprint":_fingerprint(dist)},asdict(cfg),resources)

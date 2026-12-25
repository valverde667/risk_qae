"""Read bounded pilot manifests; independently reconcile resource and target errors."""
import argparse
import json
from pathlib import Path

import numpy as np


def likelihood_diagnostic(d):
    """Dense-grid cross-check, not an alternative estimator or coverage study."""
    calls = d["call_ledger"]
    oracle = d["oracle"]
    estimate = d["estimate_units"]
    if oracle["type"] == "mean":
        lo, hi = oracle["bounds"]
        amplitude = (estimate-lo)/(hi-lo)
    elif oracle["type"] == "positive_excess":
        amplitude = estimate/oracle["scale"]
    else:
        amplitude = estimate
    theta = np.arcsin(np.sqrt(np.clip(amplitude,0,1)))
    grid = np.linspace(0,np.pi/2,32001)
    def ll(t):
        y=np.zeros_like(t,dtype=float)
        for r in calls:
            p=np.clip(np.sin((2*r["k"]+1)*t)**2,1e-12,1-1e-12)
            y+=r["ones"]*np.log(p)+r["zeros"]*np.log1p(-p)
        return y
    l=ll(grid); j=int(np.argmax(l))
    return {"estimated_amplitude":float(amplitude),
            "encoded_amplitude":float(oracle["encoded_amplitude"]),
            "dense_grid_amplitude":float(np.sin(grid[j])**2),
            "dense_grid_loglike_minus_estimate":max(0.,float(l[j]-ll(theta)))}


def audit(event):
    r=event["resource_accounting"]; ledger=r["call_ledger"]
    assert r["actual_calls"]==len(ledger)<=r["nominal_calls"]
    assert r["actual_shots"]==sum(x["returned_shots"] for x in ledger)<=r["nominal_shots"]
    assert r["unused_shots"]==r["nominal_shots"]-r["actual_shots"]
    for x in ledger:
        assert x["zeros"]+x["ones"]==x["requested_shots"]==x["returned_shots"]
        assert x["weighted_a_calls"]==(2*x["k"]+1)*x["returned_shots"]
    assert r["weighted_a_calls"]==sum(x["weighted_a_calls"] for x in ledger)
    seeds=[x["seed_simulator"] for x in ledger]
    assert None not in seeds and len(set(seeds))==len(seeds)
    compiler=[x["seed_transpiler"] for x in ledger]
    assert None not in compiler
    if r.get("backend_metadata",{}).get("transpile_seed_policy") not in ("per_structure","pipeline_fixed"):
        assert len(set(compiler))==len(compiler)
    # Cached compilation deliberately reuses structural compiler seeds; simulator seeds remain separate.
    diagnostics=event["diagnostics"]
    stages={"mean":likelihood_diagnostic(diagnostics["mean"])}
    mean=event["rows"][0]
    numerics=[]
    for row in event["rows"]:
        a=str(row["alpha"]); t=diagnostics["tvar"][a];v=diagnostics["var"][a]
        assert row["tvar_quantum"]>=row["var_quantum"]
        numerics.append({"alpha":float(a),"var_raw":row["var_raw"],"var_clipped":row["var_clipped"],
             "var_pmf":row["var_classical"],"var_estimate":row["var_quantum"],
             "var_reference_index":v["exact_var_index"],"var_estimated_index":row["var_bin_index"],
             "tvar_raw":row["tvar_raw"],"tvar_clipped":row["tvar_clipped"],"tvar_pmf":row["tvar_classical"],
             "tvar_at_estimated_q_exact":t["exact_objective_at_estimated_q"],
             "tvar_at_estimated_q_encoded":t["encoded_objective_at_estimated_q"],
             "tvar_estimate":row["tvar_quantum"],"es_quantile_error":t["exact_objective_at_estimated_q"]-row["tvar_classical"],
             "es_encoding_error":t["encoded_objective_at_estimated_q"]-t["exact_objective_at_estimated_q"],
             "es_shot_estimator_error":row["tvar_quantum"]-t["encoded_objective_at_estimated_q"],
             "conditional_ci":t["conditional_on_estimated_q_ci"],"above_max":t["point_estimate_above_max"]})
        stages["excess:"+a]=likelihood_diagnostic(t)
        for i,step in enumerate(v["bisection_trace"]):
            stages[f"cdf:{a}:{i}"]=likelihood_diagnostic(step["ae_diag"])
    mo=diagnostics["mean"]["oracle"]
    lower,upper=mo["bounds"]
    return {"run_id":event["run_id"],"seed":event["seed"],"runtime_seconds":event["runtime_s"],
            "input_sha256":event["data_sha256"],"source_git_commit":event["git_commit"],
            "source_git_dirty":event["git_dirty"],"index_qubits":mean["n_index_qubits"],
            "segments":mean["n_segments"],"nominal_shots":r["nominal_shots"],"actual_shots":r["actual_shots"],
            "unused_shots":r["unused_shots"],"calls":r["actual_calls"],"weighted_a_calls":r["weighted_a_calls"],
            "actual_powers":sorted({x["k"] for x in ledger}),"mean_raw":mean["mean_raw"],
            "mean_clipped":mean["mean_clipped"],"mean_pmf":mean["mean_classical"],
            "mean_encoded":lower+(upper-lower)*mo["encoded_amplitude"],"mean_estimate":mean["mean_quantum"],
            "tail":numerics,"mle_dense_grid_check":stages}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("pilot_dir",type=Path);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();rows=[]
    for f in sorted(a.pilot_dir.glob("*.manifest.jsonl")):
        events=[json.loads(line) for line in f.read_text().splitlines()]
        if events[-1]["status"]=="completed":
            rows.append({"manifest":f.name,"status":"completed",**audit(events[-1])})
        else:
            rows.append({"manifest":f.name,"status":events[-1]["status"],"started_or_failed":events[-1]})
    a.output.write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    print("audited",sum(x["status"]=="completed" for x in rows),"completed runs")


if __name__=="__main__":main()

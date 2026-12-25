"""Summarize durable probe and pipeline phases; verify completed resource ledgers."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from collections import Counter


def events(path):
    """A last incomplete JSON line can survive abrupt process termination."""
    if not path.exists():
        return [], False
    lines=path.read_text().splitlines()
    result=[]
    for i,line in enumerate(lines):
        try:result.append(json.loads(line))
        except json.JSONDecodeError:
            if i!=len(lines)-1:raise
            return result,True
    return result,False


def sumf(rows,key):
    return sum(float(r.get(key) or 0) for r in rows)


def probe_summary(path):
    rows,truncated=events(path)
    starts=[r["stage"] for r in rows if r["status"]=="started"]
    done={r["stage"]:r for r in rows if r["status"]=="completed"}
    return {"name":path.name,"status":"completed" if "probe" in done else "interrupted_or_failed",
        "parameters":{k:rows[0][k] for k in ("qubits","segments","kind","power","shots","implementation","git_commit","git_dirty","input_sha256")},
        "phase_seconds":{k:v["seconds"] for k,v in done.items() if "seconds" in v},
        "incomplete_stages":[s for s in starts if s not in done],
        "compiled_size":done.get("transpilation",{}).get("compiled_size"),
        "compiled_depth":done.get("transpilation",{}).get("compiled_depth"),
        "compiled_ops":done.get("transpilation",{}).get("compiled_ops"),
        "actual_shots":done.get("simulation",{}).get("returned_shots"),
        "truncated_last_event":truncated}


def summarize_run(manifest):
    rows,truncated=events(manifest)
    if not rows:raise ValueError("empty attempt manifest")
    event=rows[-1];ident=event["attempt_id"]
    resources=manifest.parent/event["resource_ledger_name"]
    ledger,lt=events(resources)
    ledger=[x for x in ledger if x["attempt_id"]==ident]
    calls=[x for x in ledger if x["event_type"]=="primitive_call"]
    starts={x["call_id"]:x for x in calls if x["status"]=="started"}
    terminal={x["call_id"]:x for x in calls if x["status"] in ("completed","failed")}
    assert len(starts)==sum(x["status"]=="started" for x in calls)
    assert len(terminal)==sum(x["status"] in ("completed","failed") for x in calls)
    assert set(terminal)<=set(starts)
    done=[x for x in terminal.values() if x["status"]=="completed"]
    unknown=[x for k,x in starts.items() if k not in terminal or terminal[k]["status"]!="completed"]
    for e in done:
        s=starts[e["call_id"]];assert s["requested_shots"]==e["requested_shots"]==e["returned_shots"]==e["ones"]+e["zeros"]
        assert e["weighted_a_calls"]==(2*e["k"]+1)*e["returned_shots"]
    actual=sum(x["returned_shots"] for x in done)
    weighted=sum(x["weighted_a_calls"] for x in done)
    if event["status"]=="completed":
        r=event["resource_accounting"];assert not unknown
        assert not truncated and not lt
        assert len(done)==r["actual_calls"]<=r["nominal_calls"]
        assert actual==r["actual_shots"]<=r["nominal_shots"]
        assert weighted==r["weighted_a_calls"]
        assert len(set(x["seed_simulator"] for x in done))==len(done)
        if r.get("backend_metadata",{}).get("transpile_seed_policy")=="pipeline_fixed":
            assert len(set(x["seed_transpiler"] for x in done))==1
        # Reused compiler seeds are expected under the structure-keyed cache.
        assert all(x["tvar_quantum"]>=x["var_quantum"] for x in event["rows"])
        for x,y in zip(sorted(done,key=lambda x:x["sequence"]),r["call_ledger"],strict=True):
            for k in ("k","requested_shots","returned_shots","ones","zeros","weighted_a_calls","seed_simulator","seed_transpiler"):
                assert x[k]==y[k]
    phases=[e for e in ledger if e["event_type"]=="phase_timing"]
    pp=sumf([e for e in phases if e["phase"]=="ae_postprocess"],"elapsed_s")
    oracle=sumf([e for e in phases if e["phase"]=="oracle_construction"],"elapsed_s")
    grover=sumf([e for e in phases if e["phase"]=="grover_operator_construction"],"elapsed_s")
    stateprep=sumf([e for e in phases if e["phase"]=="state_preparation"],"elapsed_s")
    construction=oracle+stateprep+grover+sumf(done,"construction_s")
    backend=[x.get("backend_profile") or {} for x in done]
    transpile=sumf(backend,"transpile_seconds");sim=sumf(backend,"simulation_job_seconds")
    key_s=sumf(backend,"key_seconds")
    timing={"construction":construction,"oracle_construction":oracle,"state_preparation":stateprep,"grover_construction":grover,
            "transpile":transpile,"simulation_and_job":sim,"postprocessing":pp,
            "cache_key":key_s,"cache_hits":int(sumf(backend,"cache_hits")),"cache_misses":int(sumf(backend,"cache_misses")),
            "cache_evictions":int(sumf(backend,"cache_evictions")),
            "cdf_spec_reuses":sum(bool(e.get("cache_hit")) for e in phases if e["phase"]=="oracle_construction")}
    runtime=event.get("runtime_s")
    if runtime is not None:timing["unattributed_wall_s"]=runtime-(construction+transpile+sim+pp+key_s)
    result={"manifest":manifest.name,"status":event["status"],"timing_record":timing,"runtime_s":runtime,
            "config":event["config"],"git_commit":event["git_commit"],"git_dirty":event["git_dirty"],"data_sha256":event["data_sha256"],
            "completed_calls":len(done),"validated_returned_shots":actual,"validated_weighted_a_calls":weighted,
            "unknown_calls":[{"call_id":x["call_id"],"stage":x.get("stage"),"requested_shots":x["requested_shots"],
                              "k":x["k"],"consumption":"unknown"} for x in unknown],
            "truncated_last_event":truncated or lt}
    if event["status"]=="completed":
        result["numerics"]=[{k:x[k] for k in ("alpha","mean_classical","mean_quantum","var_classical","var_quantum","tvar_classical","tvar_quantum")} for x in event["rows"]]
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profiles",required=True,type=Path);p.add_argument("--pilots",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    probes=[probe_summary(x) for x in sorted(a.profiles.glob("*.jsonl"))]
    runs=[summarize_run(x) for x in sorted(a.pilots.glob("*.manifest.jsonl"))]
    a.output.write_text(json.dumps({"probes":probes,"runs":runs},indent=2,allow_nan=False)+"\n")
    print("probes",len(probes),"runs",len(runs),"completed",sum(x["status"]=="completed" for x in runs))

if __name__=="__main__":main()

"""Synthetic archive tests; no quantum calls."""
import csv,json, pathlib, subprocess,sys
from copy import deepcopy
import numpy as np
import pytest
import analyze_phase2b as a


def plan_attempts():
    out=[]
    for study,shots,n,s,run,x1,x2,x3,rep,seed in sorted(a.expected_keys()):
        out.append(dict(study=study,total_shots=shots,n_index_qubits=n,n_segments=s,
                        bbd={"run":run,"x1":x1,"x2":x2,"x3":x3},campaign_rep=rep,seed=seed,
                        design_id=str(run) if study=="bbd" else f"{n}q-{s}s-{shots}shots",
                        var_shots_fraction=.8 if study=="bbd" else .7))
    return out


def test_design_strict():
    plan=plan_attempts()
    assert len(plan)==1460
    a.validate_plan(plan)
    with pytest.raises(ValueError,match="design mismatch"):a.validate_plan(plan[:-1])
    with pytest.raises(ValueError,match="duplicate"):a.validate_plan(plan+[plan[0]])
    wrong=deepcopy(plan);wrong[0]["seed"]+=10000
    with pytest.raises(ValueError,match="design mismatch"):a.validate_plan(wrong)


def test_decomp():
    row={"alpha":.99,"tvar_raw":200,"tvar_clipped":180,"tvar_classical":175,"tvar_quantum":184}
    d={"tvar":{"0.99":{"exact_objective_at_estimated_q":178,"encoded_objective_at_estimated_q":181,"canonical_reference":175}}}
    x=a.metric_decomp("tvar99",row,d)
    assert [x[k] for k in ("clipping","midpoint","threshold","encoding","sampling_or_search")]==[-20,-5,3,3,3]
    assert x["signed_error_raw"]==-16 and x["signed_error_midpoint"]==9
    assert x["midpoint_reference"]==175 and x["midpoint"]==-5


def test_bbd_df_and_zero_handling():
    rows=[]
    for p in plan_attempts():
        if p["study"]!="bbd":continue
        b=p["bbd"]
        rows.append(dict(study="bbd",metric="tvar99",bbd_run=b["run"],x1=b["x1"],x2=b["x2"],x3=b["x3"],seed=p["seed"],
                         absolute_relative_error_midpoint=0 if b["run"]==1 else .1+.001*b["run"]+.0001*p["campaign_rep"]))
    fit=a.bbd_fits(rows); log=fit["log_fit"]
    assert fit["n_zero_medians"]==1 and log["rank"]==10
    assert (log["residual_df"],log["pure_error_df"],log["lack_of_fit_df"])==(5,2,3)
    assert len(fit["seed_block_bootstrap"]["coefficient_percentiles"])==10


def fixture_archive(root):
    plans=plan_attempts(); ds="28bcac3433249ebe8fe4ee7b8f57f88f0a68393f4e648faa5f55b32ad3acf649"
    root.mkdir()
    (root/"design.json").write_text(json.dumps(dict(attempts=plans,git_commit=a.FROZEN_SHA,data_sha256=ds,n_samples=20,run_id="synthetic")))
    for i,p in enumerate(plans):
        out=root/"attempts"/p["study"]/p["design_id"]/f"rep-{p['campaign_rep']:03d}-seed-{p['seed']:04d}"
        out.mkdir(parents=True)
        (out/"planned.json").write_text(json.dumps({"attempt":p,"command":[],"timeout_s":180,"started_utc":"synthetic"}))
        (out/"status.json").write_text('{"status":"validated"}')
        common=dict(mean_raw=110.,mean_clipped=100.,mean_classical=100.,mean_quantum=101.,runtime_s=1.,
                    total_shots_used=10,total_circuits_run=1,weighted_a_calls=10)
        rows=[dict(common,alpha=x,var_raw=130.,var_clipped=125.,var_classical=124.,var_quantum=123.,
                   tvar_raw=240.,tvar_clipped=210.,tvar_classical=200.,
                   tvar_quantum=205.+(i%20)/100) for x in a.ALPHAS]
        cfg=dict(budget={"total_shots":p["total_shots"],"shots_per_call":2000,"max_circuit_calls":100,"seed":p["seed"]},
                 bounds={"clip_percentiles":[.1,99.9]},discretization={"n_index_qubits":p["n_index_qubits"],"value_repr":"midpoint"},
                 value_encoding={"method":"piecewise_prefix","circuit_implementation":"optimized","n_segments":p["n_segments"]},
                 backend={"provider":"aer","compile_cache_size":32},
                 ae={"method":"grover_mle","grover_powers":[0,1,2,4,8],"grover_mle_grid_size":2000,"alpha_confidence":.05,"epsilon_target":None},
                 var_search={"shots_fraction_of_total":p["var_shots_fraction"],"max_iters":32,"target_bin_resolution":1})
        manifest=dict(attempt_id=f"a{i}",study=p["study"],rep=0,seed=p["seed"],design_id=p["design_id"],bbd=p["bbd"],run_id="synthetic",
                      config=cfg,git_commit=a.FROZEN_SHA,git_dirty=False,data_sha256=ds,n_samples=20,alphas=list(a.ALPHAS),rows=rows,
                      diagnostics={"mean":{"oracle":{"bounds":[0,200],"exact_amplitude":.5,"encoded_amplitude":.505}},
                                   "tvar":{str(x):dict(exact_objective_at_estimated_q=201.,encoded_objective_at_estimated_q=202.,canonical_reference=200.) for x in a.ALPHAS}})
        (out/"manifest.jsonl").write_text(json.dumps(dict(manifest,status="started"))+"\n"+json.dumps(dict(manifest,status="completed"))+"\n")
        with (out/"results.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        ledger=[dict(event_type="primitive_call",status="started",call_id="c"),
                dict(event_type="primitive_call",status="completed",call_id="c",ones=3,zeros=7,returned_shots=10,requested_shots=10,weighted_a_calls=10)]
        (out/"resources.jsonl").write_text("\n".join(map(json.dumps,ledger))+"\n")


def test_entrypoint_full_synthetic_archive(tmp_path):
    archive=tmp_path/"archive";fixture_archive(archive)
    dest=tmp_path/"output"
    proc=subprocess.run([sys.executable,str(pathlib.Path(a.__file__)),str(archive),str(dest)],capture_output=True,text=True)
    assert proc.returncode==0,proc.stderr
    manifest=json.loads((dest/"analysis_manifest.json").read_text())
    assert manifest["attempts"]==1460 and manifest["alpha_rows"]==2920 and manifest["unique_metric_rows"]==7300
    assert manifest["actual_shots"]==14600
    assert (dest/"study1_canonical.pdf").exists() and (dest/"bbd_fit.png").exists()
    # Duplicated attempt directory must not be accepted.
    wrong=next((archive/"attempts").rglob("planned.json"))
    dup=archive/"attempts"/"duplicate";dup.mkdir();(dup/"planned.json").write_bytes(wrong.read_bytes())
    with pytest.raises(ValueError,match="duplicate attempt directory"):a.collect(archive)

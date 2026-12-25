"""Analyze only a complete validated Risk QAE Phase 2B archive; no simulation."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, platform
from pathlib import Path
from collections import defaultdict
import numpy as np

FROZEN_SHA = "27db7e1d66b84f99a0d81296c475a712ad663223"
ALPHAS = (.95,.99)
BBD = [(1,-1,-1,0,20000,6,3),(2,1,-1,0,80000,6,3),(3,-1,1,0,20000,10,5),(4,1,1,0,80000,10,5),
       (5,-1,0,-1,20000,8,2),(6,1,0,-1,80000,8,2),(7,-1,0,1,20000,8,8),(8,1,0,1,80000,8,8),
       (9,0,-1,-1,50000,6,2),(10,0,1,-1,50000,10,3),(11,0,-1,1,50000,6,6),(12,0,1,1,50000,10,10),
       (13,0,0,0,50000,8,4),(14,0,0,0,50000,8,4),(15,0,0,0,50000,8,4)]
TERMS = ["intercept","x1","x2","x3","x1^2","x2^2","x3^2","x1*x2","x1*x3","x2*x3"]
METRICS = ["mean","var95","var99","tvar95","tvar99"]
LOG_FLOOR = 1e-12

def assert_true(condition, msg):
    if not condition: raise ValueError(msg)

def read_json(path): return json.loads(path.read_text())
def read_jsonl(path): return [json.loads(line) for line in path.read_text().splitlines() if line]
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def study_name(s):
    return "bbd" if s in ("bbd","study3") else s

def bbd_tuple(a):
    if study_name(a["study"]) != "bbd": return 0,0,0,0
    b=a["bbd"]
    return int(b["run"]), int(b["x1"]),int(b["x2"]),int(b["x3"])

def design_key(a):
    run,x1,x2,x3=bbd_tuple(a)
    return (study_name(a["study"]), int(a["total_shots"]),int(a["n_index_qubits"]),int(a["n_segments"]),run,x1,x2,x3,int(a["campaign_rep"]),int(a["seed"]))

def expected_keys():
    out=set()
    for n in (6,8,10):
        for budget in range(20000,80001,10000):
            for rep in range(40):out.add(("study1",budget,n,64,0,0,0,0,rep,7+rep))
    for s in (2,4,8,16,32,64,128,256):
        for rep in range(40):out.add(("study2",60000,8,s,0,0,0,0,rep,7+rep))
    for run,x1,x2,x3,budget,n,lgs in BBD:
        for rep in range(20):out.add(("bbd",budget,n,2**lgs,run,x1,x2,x3,rep,7+rep+max(0,run-13)*20))
    return out

def near(x,y): return math.isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-8)

def validate_plan(attempts):
    keys=[design_key(a) for a in attempts]
    scope=expected_keys()
    assert_true(len(keys)==len(set(keys)),"duplicate design/rep/seed in plan")
    assert_true(set(keys)==scope,f"design mismatch: missing {len(scope-set(keys))}, unexpected {len(set(keys)-scope)}")
    for a in attempts:
        frac=.8 if study_name(a["study"])=="bbd" else .7
        assert_true(near(a["var_shots_fraction"],frac),"VaR allocation mismatch")

def rows_match_csv(row,csvrow):
    for key,value in row.items():
        assert_true(key in csvrow,f"CSV missing {key}")
        actual=csvrow[key]
        if value is None: assert_true(actual=="",f"CSV null mismatch {key}")
        elif isinstance(value,(float,int)): assert_true(near(actual,value),f"CSV mismatch {key}")
        else: assert_true(str(value)==actual,f"CSV mismatch {key}")

def metric_decomp(metric,row,diag):
    root = metric.rstrip("95").rstrip("99") if metric!="mean" else "mean"
    if metric.startswith("var"): root="var"
    if metric.startswith("tvar"): root="tvar"
    raw=float(row[root+"_raw"]); clip=float(row[root+"_clipped"])
    mid=float(row[root+"_classical"]); estimate=float(row[root+"_quantum"])
    if root=="mean":
        o=diag["mean"]["oracle"];lo,hi=o["bounds"]
        exact=lo+(hi-lo)*o["exact_amplitude"]
        enc=lo+(hi-lo)*o["encoded_amplitude"]
        assert_true(near(exact,mid),"mean oracle exact vs midpoint")
        threshold=mid
    elif root=="tvar":
        alpha=str(float(row["alpha"])); d=diag["tvar"][alpha]
        threshold=float(d["exact_objective_at_estimated_q"])
        enc=float(d["encoded_objective_at_estimated_q"])
        assert_true(near(d["canonical_reference"],mid),"ES canonical mismatch")
        assert_true(threshold >= mid - max(1e-8,abs(mid)*1e-11),"exact ES objective below optimum")
    else:
        # CDF indicator is exact, search error is not separately attributable to
        # the final shot draw; it accumulates through noisy bisection.
        threshold=mid;enc=mid
    parts={"clipping":clip-raw,"midpoint":mid-clip,
           "threshold":threshold-mid,"encoding":enc-threshold,
           "sampling_or_search":estimate-enc}
    assert_true(near(sum(parts.values()),estimate-raw),"signed decomposition failed closure")
    assert_true(raw!=0 and mid!=0,"zero denominator: undefined relative risk error")
    assert_true(all(math.isfinite(x) for x in [raw,clip,mid,estimate,threshold,enc,*parts.values()]),"nonfinite metric")
    return {"raw":raw,"clipped":clip,"midpoint_reference":mid,"threshold_objective":threshold,"encoded_objective":enc,
            "estimate":estimate,"absolute_relative_error_midpoint":abs(estimate-mid)/abs(mid),
            "absolute_relative_error_raw":abs(estimate-raw)/abs(raw),
            "signed_error_raw":estimate-raw,"signed_error_midpoint":estimate-mid,
            **parts,**{k+"_relative_raw":v/abs(raw) for k,v in parts.items()}}

def collect(archive):
    plan_path=archive/"design.json"; plan=read_json(plan_path); attempts=plan["attempts"];validate_plan(attempts)
    assert_true(plan["git_commit"]==FROZEN_SHA,"frozen design SHA mismatch")
    assert_true(plan["data_sha256"]=="28bcac3433249ebe8fe4ee7b8f57f88f0a68393f4e648faa5f55b32ad3acf649","frozen benchmark SHA mismatch")
    dirs={}
    planned_by_key={design_key(a):a for a in attempts}
    for path in (archive/"attempts").rglob("planned.json"):
        planned=read_json(path)["attempt"]
        key=design_key(planned);assert_true(key not in dirs,"duplicate attempt directory")
        assert_true(planned_by_key.get(key)==planned,"planned attempt differs from frozen design")
        dirs[key]=path.parent
    assert_true(set(dirs)==expected_keys(),f"incomplete or extra attempt directories: {len(dirs)}")
    metric_rows=[]; cost_rows=[]; input_files=[plan_path]; data_hash=None; run_attempt_ids=set()
    for a in attempts:
        key=design_key(a);d=dirs[key]
        status=read_json(d/"status.json")
        assert_true(status["status"]=="validated",f"not validated: {d.name}")
        manifest=read_jsonl(d/"manifest.jsonl")
        assert_true([e["status"] for e in manifest]==["started","completed"],"attempt manifest not unique/complete")
        m=manifest[-1]
        assert_true(m["attempt_id"]==manifest[0]["attempt_id"],"attempt event identity mismatch")
        assert_true(m["attempt_id"] not in run_attempt_ids,"duplicate attempt_id")
        run_attempt_ids.add(m["attempt_id"])
        assert_true(m["git_commit"]==FROZEN_SHA and m["git_dirty"] is False,"dirty/unexpected source revision")
        if data_hash is None:data_hash=m["data_sha256"]
        assert_true(data_hash==m["data_sha256"]==plan["data_sha256"],"dataset hash inconsistency")
        assert_true(int(m["n_samples"])==int(plan["n_samples"]),"sample count mismatch")
        assert_true(m["run_id"]==plan["run_id"],"campaign run ID mismatch")
        assert_true(sorted(m["alphas"])==list(ALPHAS),"configured alphas mismatch")
        assert_true(study_name(m["study"])==key[0] and int(m["seed"])==key[-1] and int(m["rep"])==0,"attempt manifest study/seed/rep mismatch")
        assert_true(str(m["design_id"])==str(a["design_id"]),"attempt design ID mismatch")
        cfg=m["config"]
        assert_true(int(cfg["budget"]["total_shots"])==key[1] and int(cfg["discretization"]["n_index_qubits"])==key[2] and int(cfg["value_encoding"]["n_segments"])==key[3],"config grid mismatch")
        assert_true(near(cfg["var_search"]["shots_fraction_of_total"],a["var_shots_fraction"]),"config VaR budget mismatch")
        assert_true(cfg["value_encoding"]["circuit_implementation"]=="optimized","nonoptimized campaign arm")
        assert_true(cfg["backend"]["compile_cache_size"]==32,"unexpected campaign cache size")
        assert_true(cfg["backend"]["provider"]=="aer" and cfg["value_encoding"]["method"]=="piecewise_prefix","wrong backend/encoding")
        assert_true(cfg["budget"]["shots_per_call"]==2000 and cfg["budget"]["max_circuit_calls"]==100 and cfg["budget"]["seed"]==key[-1],"budget/seed mismatch")
        assert_true(cfg["ae"]["method"]=="grover_mle" and cfg["ae"]["grover_powers"]==[0,1,2,4,8] and cfg["ae"]["grover_mle_grid_size"]==2000 and near(cfg["ae"]["alpha_confidence"],.05) and cfg["ae"]["epsilon_target"] is None,"AE configuration mismatch")
        assert_true(cfg["var_search"]["max_iters"]==32 and cfg["var_search"]["target_bin_resolution"]==1,"VaR search mismatch")
        assert_true(cfg["bounds"]["clip_percentiles"]==[.1,99.9] and cfg["discretization"]["value_repr"]=="midpoint","wrong reference convention")
        if key[0]=="bbd":
            assert_true(tuple(int(m["bbd"][k]) for k in ("run","x1","x2","x3"))==key[4:8],"manifest BBD factor mismatch")
        rows=m["rows"]; assert_true(len(rows)==2 and sorted(float(r["alpha"]) for r in rows)==list(ALPHAS),"manifest alpha row mismatch")
        with (d/"results.csv").open(newline="") as f: csvrows=list(csv.DictReader(f))
        assert_true(len(csvrows)==2,"CSV alpha row count mismatch")
        for r,cr in zip(sorted(rows,key=lambda x:x["alpha"]),sorted(csvrows,key=lambda x:float(x["alpha"]))):
            rows_match_csv(r,cr)
        # Mean and whole-run cost are duplicated in alpha-level CSV; never count twice.
        for k in ("mean_raw","mean_clipped","mean_classical","mean_quantum","runtime_s","total_shots_used","total_circuits_run","weighted_a_calls"):
            assert_true(near(rows[0][k],rows[1][k]),f"duplicated mean/cost mismatch {k}")
        ledger=[e for e in read_jsonl(d/"resources.jsonl") if e["event_type"]=="primitive_call"]
        starts=[e for e in ledger if e["status"]=="started"];comps=[e for e in ledger if e["status"]=="completed"]
        assert_true(len(ledger)==len(starts)+len(comps)==2*len(starts),"failed/inflight primitive in supposedly validated attempt")
        ids={e["call_id"] for e in starts};assert_true(len(ids)==len(starts) and ids=={e["call_id"] for e in comps} and len(comps)==len(ids),"primitive call identity mismatch")
        for e in comps:
            assert_true(e["ones"]+e["zeros"]==e["returned_shots"]==e["requested_shots"],"primitive counts mismatch")
        r0=rows[0]
        assert_true(sum(e["returned_shots"] for e in comps)==int(r0["total_shots_used"]) and len(comps)==int(r0["total_circuits_run"]),"resource reconciliation mismatch")
        assert_true(sum(e["weighted_a_calls"] for e in comps)==int(r0["weighted_a_calls"]),"weighted resource mismatch")
        base=dict(study=key[0],design_id=str(a["design_id"]),nominal_shots=key[1],n_index_qubits=key[2],n_segments=key[3],
                  bbd_run=key[4],x1=key[5],x2=key[6],x3=key[7],campaign_rep=key[8],seed=key[9],attempt_id=m["attempt_id"])
        cost_rows.append({**base,"runtime_s":float(r0["runtime_s"]),"total_shots_used":int(r0["total_shots_used"]),
                          "total_circuits_run":int(r0["total_circuits_run"]),"weighted_a_calls":int(r0["weighted_a_calls"])})
        metric_rows.append({**base,"metric":"mean",**metric_decomp("mean",r0,m["diagnostics"])})
        for row in rows:
            for name in ("var","tvar"):
                metric=name+str(round(float(row["alpha"])*100))
                metric_rows.append({**base,"metric":metric,**metric_decomp(metric,row,m["diagnostics"])})
        input_files.extend(d/name for name in ("planned.json","status.json","results.csv","manifest.jsonl","resources.jsonl"))
    return metric_rows,cost_rows,data_hash,input_files

def group(rows,fields):
    result=defaultdict(list)
    for r in rows:result[tuple(r[k] for k in fields)].append(r)
    return result

def qstats(x):
    lo,med,hi=np.quantile(np.asarray(x,float),[.25,.5,.75])
    return float(lo),float(med),float(hi),float(hi-lo)

DESIGN_FIELDS=["study","design_id","nominal_shots","n_index_qubits","n_segments","bbd_run","x1","x2","x3"]
def summarize(rows,fields,values):
    out=[]
    for key,rs in sorted(group(rows,fields).items()):
        d=dict(zip(fields,key));d["n"]=len(rs)
        for val in values:
            d.update({val+"_"+q:v for q,v in zip(("q25","median","q75","iqr"),qstats([r[val] for r in rs]))})
        out.append(d)
    return out

def matrix(coords):
    a=np.asarray(coords,float);x,y,z=a.T
    return np.column_stack([np.ones(len(a)),x,y,z,x*x,y*y,z*z,x*y,x*z,y*z])

def fit_quadratic(coords,y):
    x=matrix(coords);y=np.asarray(y,float)
    beta,_,rank,_=np.linalg.lstsq(x,y,rcond=None)
    assert_true(rank==10,"BBD model rank deficiency")
    pred=x@beta;res=y-pred
    ssres=float(np.sum(res**2));sst=float(np.sum((y-y.mean())**2))
    by=defaultdict(list)
    for c,value in zip(coords,y):by[tuple(c)].append(value)
    pure=sum(float(np.sum((np.asarray(v)-np.mean(v))**2)) for v in by.values())
    dfpure=len(y)-len(by);dflof=len(by)-rank
    lof=max(0.,ssres-pure)
    f=(lof/dflof)/(pure/dfpure) if dfpure>0 and dflof>0 and pure>0 else None
    return dict(coefficients=dict(zip(TERMS,map(float,beta))), rank=int(rank),condition_number=float(np.linalg.cond(x)),
                residual_df=int(len(y)-rank),residual_ss=ssres,r2=1-ssres/sst if sst>0 else None,
                lack_of_fit_ss=lof,lack_of_fit_df=int(dflof),pure_error_ss=pure,pure_error_df=int(dfpure),
                descriptive_f=f,predictions=pred.tolist(),residuals=res.tolist())

def seed_block_bootstrap(med,coords,repeats=500,seed=20261225):
    # Resample indices jointly for rows 1–13 (shared seed labels); rows 14
    # and 15 have disjoint seed blocks. A descriptive design-sensitivity
    # interval, not an independent coverage guarantee.
    arrays=np.array([[r["absolute_relative_error_midpoint"] for r in sorted(rs,key=lambda r:r["seed"])] for _,rs in med])
    rng=np.random.default_rng(seed);x=matrix(coords);beta=[]
    for _ in range(repeats):
        common=rng.integers(0,20,20)
        draw=np.vstack([arrays[:13,common],arrays[13,rng.integers(0,20,20)],arrays[14,rng.integers(0,20,20)]])
        response=np.log(np.maximum(np.median(draw,axis=1),LOG_FLOOR))
        beta.append(np.linalg.lstsq(x,response,rcond=None)[0])
    lo,medians,hi=np.quantile(beta,[.025,.5,.975],axis=0)
    return {"seed":seed,"repeats":repeats,"method":"joint seed-index bootstrap rows 1–13; independent resampling of disjoint center rows 14,15; descriptive sensitivity only",
            "coefficient_percentiles":{k:[float(l),float(m),float(h)] for k,l,m,h in zip(TERMS,lo,medians,hi)}}

def bbd_fits(rows):
    t=[r for r in rows if r["study"]=="bbd" and r["metric"]=="tvar99"]
    med=sorted(group(t,["bbd_run"]).items())
    assert_true(len(med)==15 and all(len(rs)==20 for _,rs in med),"incomplete BBD")
    coords=[(rs[0]["x1"],rs[0]["x2"],rs[0]["x3"]) for _,rs in med]
    raw=np.array([np.median([r["absolute_relative_error_midpoint"] for r in rs]) for _,rs in med])
    return {"response":"median abs relative TVaR99 error vs canonical midpoint, 15 design rows",
            "log_floor":LOG_FLOOR,"n_zero_medians":int(sum(raw==0)),
            "n_floored_medians":int(sum(raw<LOG_FLOOR)),"medians":raw.tolist(),"coords":coords,
            "log_fit":fit_quadratic(coords,np.log(np.maximum(raw,LOG_FLOOR))),
            "raw_sensitivity_fit":fit_quadratic(coords,raw),
            "seed_block_bootstrap":seed_block_bootstrap(med,coords),
            "run_level_log_descriptive":fit_quadratic([(r["x1"],r["x2"],r["x3"]) for r in t],np.log(np.maximum([r["absolute_relative_error_midpoint"] for r in t],LOG_FLOOR))),
            "caution":"Center rows use disjoint seeds, noncenter settings share nominal seeds. Lack-of-fit and pure-error SS/df and F ratios are descriptive only; no independent/homoscedastic-error p-values. Width-dependent segment exponent is coded x3. No extrapolated optimum."}

def write_csv(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def plots(out,summary,bbd):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":120})
    colors={6:"#006D77",8:"#C45A2C",10:"#56529A"}
    labels={"mean":"Mean","var95":"VaR 95%","var99":"VaR 99%","tvar95":"TVaR 95%","tvar99":"TVaR 99%"}
    for study,xfield,xtitle in (("study1","nominal_shots","Nominal shot budget"),("study2","n_segments","Encoding segments")):
        for target,suffix in (("midpoint","canonical"),("raw","raw")):
            fig,axs=plt.subplots(2,3,figsize=(11,6.3),layout="constrained")
            for ax,metric in zip(axs.flat,METRICS):
                sel=[r for r in summary if r["study"]==study and r["metric"]==metric]
                for n in sorted({r["n_index_qubits"] for r in sel}):
                    z=sorted([r for r in sel if r["n_index_qubits"]==n],key=lambda r:r[xfield])
                    x=[r[xfield] for r in z];prefix="absolute_relative_error_"+target
                    y=np.array([r[prefix+"_median"] for r in z])*100
                    l=np.array([r[prefix+"_q25"] for r in z])*100;h=np.array([r[prefix+"_q75"] for r in z])*100
                    ax.plot(x,y,"o-",ms=4,color=colors[n],label=f"{n} index qubits")
                    ax.fill_between(x,l,h,color=colors[n],alpha=.17)
                if study=="study2":ax.set_xscale("log",base=2);ax.set_xticks([2,8,32,128,256],[2,8,32,128,256])
                else:ax.ticklabel_format(style="plain",axis="x");ax.set_xticks([20000,40000,60000,80000],["20k","40k","60k","80k"])
                ax.set_title(labels[metric]);ax.set_xlabel(xtitle);ax.set_ylabel("Absolute relative error (%)")
                ax.grid(alpha=.2)
            handles,ls=axs.flat[0].get_legend_handles_labels();axs.flat[5].axis("off");axs.flat[5].legend(handles,ls,loc="center",frameon=False)
            fig.suptitle(f"{study.replace('study','Study ')}: median and IQR vs {target} reference")
            fig.savefig(out/f"{study}_{suffix}.png",dpi=300);fig.savefig(out/f"{study}_{suffix}.pdf");plt.close(fig)
    observed=np.array(bbd["medians"])*100
    pred=np.exp(bbd["log_fit"]["predictions"])*100
    fig,axs=plt.subplots(1,2,figsize=(9,3.7),layout="constrained")
    axs[0].scatter(observed,pred,c="#006D77");lo=min(min(observed),min(pred));hi=max(max(observed),max(pred))
    axs[0].plot([lo,hi],[lo,hi],"--",color=".4");axs[0].set(xlabel="Observed median error (%)",ylabel="Predicted median error (%)")
    axs[1].axhline(0,c=".4",ls="--");axs[1].scatter(range(1,16),bbd["log_fit"]["residuals"],c="#C45A2C")
    axs[1].set(xlabel="BBD design row",ylabel="Log-scale residual",xticks=[1,4,7,10,13,15])
    fig.suptitle("Study 3: descriptive quadratic fit, TVaR 99%");fig.savefig(out/"bbd_fit.png",dpi=300);fig.savefig(out/"bbd_fit.pdf");plt.close(fig)
    # Three coded factor slices at the third factor's center, inside the
    # two-dimensional projected design. Not continuous physical configurations.
    fig,axs=plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
    grid=np.linspace(-1,1,100); gx,gy=np.meshgrid(grid,grid)
    beta=np.array([bbd["log_fit"]["coefficients"][k] for k in TERMS])
    factor_labels=["x1: shots","x2: index qubits","x3: width-dependent segment factor"]
    for ax,(i,j,k) in zip(axs,[(0,1,2),(0,2,1),(1,2,0)]):
        points=np.zeros((gx.size,3));points[:,i]=gx.ravel();points[:,j]=gy.ravel()
        z=np.exp(matrix(points)@beta).reshape(gx.shape)*100
        cn=ax.contourf(gx,gy,z,levels=14,cmap="viridis");fig.colorbar(cn,ax=ax,label="Predicted median error (%)")
        ax.set(xlabel=factor_labels[i],ylabel=factor_labels[j],title=f"{factor_labels[k].split(':')[0]} = 0")
    fig.suptitle("Study 3: descriptive coded response slices; interpolation only")
    fig.savefig(out/"bbd_response_slices.png",dpi=300);fig.savefig(out/"bbd_response_slices.pdf");plt.close(fig)
    # Signed component medians are NOT expected to sum to the median total.
    # The underlying replicate-level table is exactly telescoping.
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    parts=["clipping","midpoint","threshold","encoding","sampling_or_search"]
    for ax,study in zip(axs,("study1","study2")):
        zz=[r for r in summary if r["study"]==study and r["metric"]=="tvar99" and r["n_index_qubits"]==8]
        xfield="nominal_shots" if study=="study1" else "n_segments"
        zz=sorted(zz,key=lambda r:r[xfield]);xx=[r[xfield] for r in zz]
        for part in parts:ax.plot(xx,[r[part+"_median"] for r in zz],marker="o",ms=3,label=part.replace("_"," "))
        ax.axhline(0,color=".5",lw=.8);ax.set(xlabel=xfield.replace("_"," "),ylabel="Median signed component ($)",title=f"{study}: 8 index qubits")
        if study=="study2":ax.set_xscale("log",base=2)
    axs[1].legend(frameon=False,fontsize=8)
    fig.suptitle("TVaR 99% error sources (componentwise medians)")
    fig.savefig(out/"tvar99_signed_components.png",dpi=300);fig.savefig(out/"tvar99_signed_components.pdf");plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("archive",type=Path);p.add_argument("out",type=Path);args=p.parse_args()
    rows,costs,datahash,files=collect(args.archive)
    assert_true(len(costs)==1460 and len(rows)==7300,"metric/cost count mismatch")
    summary=summarize(rows,DESIGN_FIELDS+["metric"],["absolute_relative_error_midpoint","absolute_relative_error_raw","signed_error_raw","signed_error_midpoint","clipping","midpoint","threshold","encoding","sampling_or_search"])
    cost_summary=summarize(costs,DESIGN_FIELDS,["runtime_s","total_shots_used","total_circuits_run","weighted_a_calls"])
    bbd=bbd_fits(rows)
    args.out.mkdir(parents=True,exist_ok=False)
    write_csv(args.out/"metric_rows.csv",rows);write_csv(args.out/"cost_rows.csv",costs)
    write_csv(args.out/"metric_summary.csv",summary);write_csv(args.out/"cost_summary.csv",cost_summary)
    coeff=[]
    for k in TERMS:
        lo,med,hi=bbd["seed_block_bootstrap"]["coefficient_percentiles"][k]
        coeff.append(dict(term=k,log_median_coefficient=bbd["log_fit"]["coefficients"][k],raw_median_sensitivity=bbd["raw_sensitivity_fit"]["coefficients"][k],
                          paired_bootstrap_q025=lo,paired_bootstrap_median=med,paired_bootstrap_q975=hi))
    write_csv(args.out/"bbd_coefficients.csv",coeff)
    (args.out/"bbd_fit.json").write_text(json.dumps(bbd,indent=2,allow_nan=False)+"\n")
    plots(args.out,summary,bbd)
    report={"status":"complete","attempts":len(costs),"alpha_rows":2*len(costs),"unique_metric_rows":len(rows),
            "source_commit":FROZEN_SHA,"dataset_sha256":datahash,"analysis_script_sha256":sha(Path(__file__)),
            "python":platform.python_version(),"numpy":np.__version__,
            "inputs":{str(path.relative_to(args.archive)):sha(path) for path in files},
            "actual_shots":sum(r["total_shots_used"] for r in costs),"weighted_a_calls":sum(r["weighted_a_calls"] for r in costs),
            "sum_pipeline_runtime_s":sum(r["runtime_s"] for r in costs),
            "method":"Absolute relative errors vs canonical midpoint and raw references reported separately. Median/IQR across repeats. Signed USD decomposition: raw→clipped→midpoint→exact objective at estimated threshold→encoded objective→estimate; VaR last term includes all noisy search error. Mean counted once per pipeline. BBD log median with floor and raw-scale sensitivity; descriptive SS/df only.",
            "outputs":{p.name:sha(p) for p in sorted(args.out.iterdir()) if p.is_file()}}
    (args.out/"analysis_manifest.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k not in ("inputs","outputs")},indent=2))


if __name__=="__main__":main()

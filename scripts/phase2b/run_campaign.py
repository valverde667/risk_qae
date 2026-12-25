#!/usr/bin/env python3
"""Frozen FEMA 1460-attempt serial controller. No implicit retry or overlap."""
from __future__ import annotations
import argparse, csv, fcntl, hashlib, json, math, os, pathlib, platform, signal, subprocess, sys, time
from datetime import datetime, timezone
from collections import defaultdict

HEAD="27db7e1d66b84f99a0d81296c475a712ad663223"
DATA_SHA="28bcac3433249ebe8fe4ee7b8f57f88f0a68393f4e648faa5f55b32ad3acf649"
N_SAMPLES=2010436
ALPHAS=[.95,.99]
GROVER=[0,1,2,4,8]
PACKAGES=("risk-qae","numpy","scipy","qiskit","qiskit-aer","qiskit-algorithms")
BBD=[(1,-1,-1,0,20000,6,3),(2,1,-1,0,80000,6,3),(3,-1,1,0,20000,10,5),(4,1,1,0,80000,10,5),(5,-1,0,-1,20000,8,2),(6,1,0,-1,80000,8,2),(7,-1,0,1,20000,8,8),(8,1,0,1,80000,8,8),(9,0,-1,-1,50000,6,2),(10,0,1,-1,50000,10,3),(11,0,-1,1,50000,6,6),(12,0,1,1,50000,10,10),(13,0,0,0,50000,8,4),(14,0,0,0,50000,8,4),(15,0,0,0,50000,8,4)]
THREAD_ENV={**{k:"1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},"PYTHONHASHSEED":"0"}
FREEZE_SHA="9afe4cac81315201cf52cf377801777e481edb03a18bbc8079b26f1bb725ca71"

def now(): return datetime.now(timezone.utc).isoformat()
def require(ok,msg):
    if not ok: raise ValueError(msg)
def digest(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()
def load(path): return json.loads(path.read_text())
def syncdir(path):
    fd=os.open(path,os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
def atomic_json(path,value):
    # Refuse any overwrite; hard-link fully fsynced temp into target atomically.
    import tempfile
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".tmp-")
    try:
        with os.fdopen(fd,"w") as f:
            json.dump(value,f,sort_keys=True,indent=2,allow_nan=False);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(tmp,path)
        syncdir(path.parent)
    finally:
        os.unlink(tmp)

def plan():
    attempts=[]
    def add(study,N,q,s,reps,frac,bbd=None):
        design_id=str(bbd["run"]) if bbd else f"{q}q-{s}s-{N}shots"
        for i in range(reps):
            offset=20*max(0,bbd["run"]-13) if bbd else 0
            attempts.append(dict(study=study,design_id=design_id,campaign_rep=i,seed=7+i+offset,
                                 total_shots=N,n_index_qubits=q,n_segments=s,var_shots_fraction=frac,
                                 bbd=bbd or dict(run=None,x1=None,x2=None,x3=None)))
    for q in (6,8,10):
        for N in range(20000,80001,10000): add("study1",N,q,64,40,.7)
    for s in (2,4,8,16,32,64,128,256): add("study2",60000,8,s,40,.7)
    for row,x1,x2,x3,N,q,p in BBD:
        add("bbd",N,q,2**p,20,.8,dict(run=row,x1=x1,x2=x2,x3=x3))
    selectors=[("study1","6q-64s-20000shots"),("study1","8q-64s-50000shots"),
               ("study1","10q-64s-80000shots"),("study2","8q-2s-60000shots"),
               ("study2","8q-256s-60000shots"),("bbd","12")]
    first=[next(a for a in attempts if (a["study"],a["design_id"])==key and a["campaign_rep"]==0) for key in selectors]
    return first + [a for a in attempts if a not in first]

def relpath(a): return pathlib.Path("attempts")/a["study"]/a["design_id"]/f"rep-{a['campaign_rep']:03d}-seed-{a['seed']:04d}"
def expected_config(a):
    return {
        "discretization":{"n_index_qubits":a["n_index_qubits"],"method":"uniform_bins","value_repr":"midpoint"},
        "bounds":{"strategy":"data_driven_clipped","clip_percentiles":[.1,99.9],"epsilon":1e-12},
        "ae":{"method":"grover_mle","epsilon_target":None,"alpha_confidence":.05,"grover_mle_grid_size":2000,"grover_powers":GROVER},
        "budget":{"total_shots":a["total_shots"],"shots_per_call":2000,"allocation":"flat","max_circuit_calls":100,"seed":a["seed"]},
        "var_search":{"method":"bisection_index","target_bin_resolution":1,"max_iters":32,"shots_fraction_of_total":a["var_shots_fraction"]},
        "backend":{"provider":"aer","qr_workspace":None,"qr_backend_name":None,"transpile_optimization_level":1,"compile_cache_size":32},
        "value_encoding":{"method":"piecewise_prefix","n_segments":a["n_segments"],"circuit_implementation":"optimized"},
        "diagnostics":{"return_circuits":False,"return_histograms":True,"return_runtime_breakdown":True}}
def identity(a,run_id):
    return {"run_id":run_id,"study":a["study"],"design_id":a["design_id"],"rep":0,"seed":a["seed"]}
def attempt_id(a,run_id):
    return hashlib.sha256(json.dumps(identity(a,run_id),sort_keys=True).encode()).hexdigest()
def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
def finite(v): return math.isfinite(float(v))
def validate(d,a,freeze):
    """Reject any missing/unexplained result, count discrepancy or provenance drift."""
    ident=identity(a,freeze["run_id"])
    aid=attempt_id(a,freeze["run_id"])
    def identified(e):
        return all(e.get(k)==v for k,v in ident.items()) and e.get("attempt_id")==aid
    events=lines(d/"manifest.jsonl")
    require(len(events)==2 and [e["status"] for e in events]==["started","completed"],"attempt manifest not exactly START/COMPLETE")
    for e in events:
        require(identified(e),"manifest identity mismatch")
        for k,v in {"git_commit":HEAD,"git_dirty":False,"data_sha256":DATA_SHA,"n_samples":N_SAMPLES,
                    "alphas":ALPHAS,"config":expected_config(a),"bbd":a["bbd"],
                    "resource_ledger_name":"resources.jsonl","python":freeze["python_version"],"packages":freeze["packages"]}.items():
            require(e.get(k)==v,f"manifest {k} mismatch")
    completed=events[-1]
    with (d/"results.csv").open(newline="") as f: rows=list(csv.DictReader(f))
    require(len(rows)==2 and sorted(float(r["alpha"]) for r in rows)==ALPHAS,"CSV must have exactly two alpha rows")
    manifest_rows={float(r["alpha"]):r for r in completed["rows"]}
    require(len(completed["rows"])==2 and sorted(manifest_rows)==ALPHAS,"manifest result row count")
    for row in rows:
        require(row["attempt_id"]==aid and row["run_id"]==ident["run_id"] and row["study"]==a["study"] and row["design_id"]==a["design_id"] and int(row["rep"])==0 and int(row["seed"])==a["seed"],"CSV identity")
        for k,v in {"n_samples":N_SAMPLES,"total_shots_budget":a["total_shots"],"n_index_qubits":a["n_index_qubits"],"n_segments":a["n_segments"],"shots_per_call":2000,"max_calls":100}.items():
            require(int(row[k])==v,"CSV design mismatch: "+k)
        mr=manifest_rows[float(row["alpha"])]
        require(set(mr)==set(row),"manifest/CSV schema mismatch")
        for k,v in mr.items():
            require(row[k]==("" if v is None else str(v)),f"manifest/CSV mismatch {k}")
        for suffix in ("raw","clipped","classical","quantum"):
            m,v,t=(float(row[f"{metric}_{suffix}"]) for metric in ("mean","var","tvar"))
            require(all(map(math.isfinite,(m,v,t))) and t>=v-1e-8, "nonfinite or ES < VaR: "+suffix)
    snapshots=lines(d/"resources.jsonl");starts={};ends={};seq=[]
    for e in snapshots:
        require(identified(e),"resource event identity mismatch")
        if e["event_type"]=="phase_timing":
            require(finite(e["elapsed_s"]) and e["elapsed_s"]>=0,"invalid phase timing"); continue
        require(e["event_type"]=="primitive_call","unknown event type")
        cid=e["call_id"];status=e["status"]
        if status=="started":
            require(cid not in starts and cid not in ends,"duplicate start")
            starts[cid]=e;seq.append(e["sequence"])
        elif status=="completed":
            require(cid in starts and cid not in ends,"duplicate or unstarted complete")
            starts_e=starts[cid]
            for k in ("sequence","stage","k","requested_shots","alpha","bin_index"):
                require(e.get(k)==starts_e.get(k),"primitive start/complete mismatch: "+k)
            require(e["actual_consumption"]=="validated_returned","unknown actual resource consumption")
            require(e["k"] in GROVER and e["runner"]=="grover_mle","primitive schedule mismatch")
            s=e["returned_shots"]
            require(type(s) is int and 0<s<=2000 and s==e["requested_shots"]==e["ones"]+e["zeros"] and e["ones"]>=0 and e["zeros"]>=0,"primitive shot accounting")
            require(e["weighted_a_calls"]==(2*e["k"]+1)*s,"primitive weighted accounting")
            ends[cid]=e
        else: raise ValueError("noncompleted primitive event")
    require(starts.keys()==ends.keys() and starts and seq==list(range(1,len(starts)+1)), "unmatched starts or nonsequential ledger")
    calls=sorted(ends.values(),key=lambda e:e["sequence"])
    seeds=[e["seed_simulator"] for e in calls]
    require(all(type(seed) is int for seed in seeds) and len(set(seeds))==len(seeds),"missing or repeated simulator seeds")
    compile_seeds=[e["seed_transpiler"] for e in calls]
    require(all(type(seed) is int for seed in compile_seeds) and len(set(compile_seeds))==1,"compiler seed policy mismatch")
    require(finite(completed["runtime_s"]) and completed["runtime_s"]>0,"invalid pipeline runtime")
    shots=sum(e["returned_shots"] for e in calls);n=len(calls);weighted=sum(e["weighted_a_calls"] for e in calls)
    require(shots<=a["total_shots"] and n<=100,"global resource cap")
    tiers=defaultdict(lambda:[0,0])
    for e in calls:
        require(e["stage"] in ("mean","var_cdf","tvar_excess"),"unknown metric stage")
        alpha=e.get("alpha")
        require((alpha is None) if e["stage"]=="mean" else (alpha in ALPHAS),"stage alpha mismatch")
        c=tiers[e["stage"],alpha];c[0]+=e["returned_shots"];c[1]+=1
    account=completed["resource_accounting"]
    for k,v in {"nominal_shots":a["total_shots"],"actual_shots":shots,"unused_shots":a["total_shots"]-shots,
                "nominal_calls":100,"actual_calls":n,"unused_calls":100-n,"weighted_a_calls":weighted}.items():
        require(account[k]==v,"resource accounting mismatch: "+k)
    entries=account["call_ledger"]
    require(len(entries)==n,"in-memory/persistent primitive ledger count mismatch")
    for e,m in zip(calls,entries,strict=True):
        for k in ("k","requested_shots","returned_shots","ones","zeros","weighted_a_calls","seed_simulator","seed_transpiler"):
            require(e[k]==m[k],"in-memory/persistent primitive mismatch: "+k)
    for row in rows:
        al=float(row["alpha"]);m=tiers["mean",None];v=tiers["var_cdf",al];t=tiers["tvar_excess",al]
        require(all(x[0]>0 for x in (m,v,t)),"missing required metric stage")
        require(m[0]<=account["mean_shots_budget"] and m[1]<=account["mean_calls_budget"],"mean stage cap")
        require(v[0]+t[0]<=account["alpha_shots_budgets"][str(al)] and v[1]+t[1]<=account["alpha_calls_budgets"][str(al)],"alpha stage cap")
        for k,val in {"total_shots_used":shots,"total_circuits_run":n,"weighted_a_calls":weighted,
                      "unused_shots":a["total_shots"]-shots,"mean_shots_used":m[0],"mean_circuits_run":m[1],
                      "var_shots_used":v[0],"var_circuits_run":v[1],"tvar_tail_prob_shots_used":0,
                      "tvar_tail_prob_circuits_run":0,"tvar_tail_component_shots_used":t[0],
                      "tvar_tail_component_circuits_run":t[1],"tvar_shots_used":v[0]+t[0],
                      "tvar_circuits_run":v[1]+t[1]}.items():
            require(int(row[k])==val,"CSV resource mismatch: "+k)
    return {"shots":shots,"calls":n,"weighted_a_calls":weighted,"runtime_s":completed["runtime_s"],
            "attempt_id":aid,"alpha_rows":2}
def checksum_files(d):
    return {p.name:digest(p) for p in sorted(d.iterdir()) if p.is_file() and p.name!="checksums.json"}
def validate_resume(d,a,freeze):
    require(load(d/"planned.json")["attempt"]==a,"planned config changed")
    require(load(d/"status.json")["status"]=="validated","previous failure or interrupted attempt; review required")
    require(load(d/"checksums.json")==checksum_files(d),"immutable artifact checksum mismatch")
    v=validate(d,a,freeze)
    require(load(d/"status.json")["validation"]==v,"previous validation mismatch")
    return v
def repo_check(repo,data,hash_data=True):
    def git(*args):return subprocess.check_output(["git","-C",str(repo),*args],text=True).strip()
    require(git("rev-parse","HEAD")==HEAD and git("status","--porcelain")=="","frozen checkout changed or dirty")
    if hash_data: require(digest(data)==DATA_SHA,"input checksum changed")
def environment(python):
    code="import json,platform,importlib.metadata as m; print(json.dumps({'python_version':platform.python_version(),'packages':{k:m.version(k) for k in "+repr(PACKAGES)+"}}))"
    env=dict(os.environ,**THREAD_ENV)
    return json.loads(subprocess.check_output([python,"-c",code],text=True,env=env))
def command(python,repo,data,d,a,freeze):
    cmd=[python,str(repo/"scripts/run_one.py"),"--data",str(data),"--out",str(d/"results.csv"),
         "--manifest",str(d/"manifest.jsonl"),"--resource_ledger",str(d/"resources.jsonl"),
         "--run_id",freeze["run_id"],"--study",a["study"],"--design_id",a["design_id"],
         "--seed",str(a["seed"]),"--reps","1","--total_shots",str(a["total_shots"]),
         "--n_index_qubits",str(a["n_index_qubits"]),"--n_segments",str(a["n_segments"]),
         "--var_shots_fraction",str(a["var_shots_fraction"]),"--var_max_iters","32",
         "--var_target_bin_resolution","1","--alphas","0.95,0.99","--grover_powers","0,1,2,4,8",
         "--shots_per_call","2000","--max_calls","100","--grid_size","2000","--alpha_conf","0.05",
         "--ae_method","grover_mle","--value_encoding","piecewise_prefix",
         "--circuit_implementation","optimized","--compile_cache_size","32"]
    if a["bbd"]["run"] is not None:
        for k in ("run","x1","x2","x3"):cmd.extend(["--"+("bbd_run" if k=="run" else k),str(a["bbd"][k])])
    return cmd
def kill_child(proc):
    if proc.poll() is not None:return
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        proc.wait()
def execute(d,a,freeze,args):
    d.mkdir(parents=True,exist_ok=False);syncdir(d.parent)
    cmd=command(args.python,args.repo,args.data,d,a,freeze)
    atomic_json(d/"planned.json",{"attempt":a,"started_utc":now(),"timeout_s":args.attempt_timeout,"command":cmd})
    start=time.monotonic();status={"status":"failed","started_utc":now()};proc=None
    try:
        with (d/"stdout.log").open("xb") as f:
            proc=subprocess.Popen(cmd,cwd=args.repo,env=dict(os.environ,**THREAD_ENV),stdout=f,
                                  stderr=subprocess.STDOUT,start_new_session=True)
            try:rc=proc.wait(timeout=args.attempt_timeout)
            except subprocess.TimeoutExpired:
                kill_child(proc);status["status"]="timeout";raise
            finally:
                f.flush();os.fsync(f.fileno())
        require(rc==0,f"run_one exit code {rc}")
        repo_check(args.repo,args.data)
        status["validation"]=validate(d,a,freeze)
        status["status"]="validated"
    except BaseException as e:
        if proc is not None:kill_child(proc)
        if isinstance(e,(KeyboardInterrupt,SystemExit)):status["status"]="interrupted"
        status["error_type"]=type(e).__name__
        status["error_detail"]=str(e)[:500]
    finally:
        status["finished_utc"]=now();status["elapsed_s"]=time.monotonic()-start
        atomic_json(d/"status.json",status)
        atomic_json(d/"checksums.json",checksum_files(d))
    require(status["status"]=="validated",f"HALT: {d}: {status}")
    return status
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",required=True,type=pathlib.Path);p.add_argument("--data",required=True,type=pathlib.Path)
    p.add_argument("--archive",required=True,type=pathlib.Path);p.add_argument("--python",default=sys.executable)
    p.add_argument("--batch-size",required=True,type=int);p.add_argument("--attempt-timeout",required=True,type=float)
    p.add_argument("--max-wall-seconds",required=True,type=float);p.add_argument("--dry-run",action="store_true")
    args=p.parse_args()
    for k in ("repo","data","archive"):setattr(args,k,getattr(args,k).resolve())
    require(args.batch_size>0 and args.attempt_timeout>0 and args.max_wall_seconds>0,"positive execution limits required")
    attempts=plan();require(len(attempts)==1460 and len(set(map(str,map(relpath,attempts))))==1460,"plan cardinality")
    if args.dry_run:
        print(json.dumps({"count":len(attempts),"first":attempts[:args.batch_size]},indent=2));return
    repo_check(args.repo,args.data)
    env=environment(args.python)
    target=args.repo.parent/"rq2b_env"
    frozen=subprocess.check_output([args.python,"-m","pip","freeze","--path",str(target)],env=dict(os.environ,**THREAD_ENV))
    require(hashlib.sha256(frozen).hexdigest()==FREEZE_SHA,"installed environment differs from preflight freeze")
    preflight=args.repo.parent/"rq2b_archive"/"preflight.json"
    pf=load(preflight)
    require(pf["source_revision"]==HEAD and pf["data_sha256"]==DATA_SHA and pf["freeze_sha256"]==FREEZE_SHA and pf["tests_passed"]==97 and not pf["dirty"],"preflight gate mismatch")
    require(env["python_version"]==pf["python"] and all(env["packages"][k]==pf["packages"][k] for k in PACKAGES),"runtime version mismatch")
    freeze={"git_commit":HEAD,"data_sha256":DATA_SHA,"n_samples":N_SAMPLES,"run_id":"fema-phase2b-27db7e1",
            "thread_env":THREAD_ENV,"freeze_sha256":FREEZE_SHA,"preflight_sha256":digest(preflight),"platform":platform.platform(),"python_executable":str(pathlib.Path(args.python).resolve()),
            "pythonpath":os.environ.get("PYTHONPATH",""),"controller_sha256":digest(pathlib.Path(__file__)),
            **env,"attempts":attempts}
    args.archive.mkdir(parents=True,exist_ok=True)
    # OS advisory lock releases even after crash; lingering attempt dirs are checked independently.
    lock=(args.archive/".campaign.lock").open("a")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit("another controller holds campaign lock")
    design=args.archive/"design.json"
    if design.exists():require(load(design)==freeze,"frozen campaign plan/environment/controller changed")
    else:atomic_json(design,freeze)
    def interrupt(signum,frame): raise KeyboardInterrupt(f"signal {signum}")
    signal.signal(signal.SIGTERM,interrupt)
    expected_dirs={str((args.archive/relpath(a)).relative_to(args.archive)):i for i,a in enumerate(attempts)}
    present=[]
    for d in (args.archive/"attempts").glob("*/*/*"):
        r=str(d.relative_to(args.archive));require(d.is_dir() and r in expected_dirs,"unexpected attempt directory: "+r);present.append(expected_dirs[r])
    require(sorted(present)==list(range(len(present))),"noncontiguous attempt archive; review required")
    start=time.monotonic();n=0;validated=0
    for a in attempts:
        d=args.archive/relpath(a)
        if d.exists():
            validate_resume(d,a,freeze);validated+=1;continue
        if n>=args.batch_size:break
        if time.monotonic()-start+args.attempt_timeout>args.max_wall_seconds:break
        repo_check(args.repo,args.data)
        print("START",relpath(a),flush=True)
        status=execute(d,a,freeze,args);n+=1;validated+=1
        print("VALIDATED",relpath(a),status["validation"],flush=True)
    print(json.dumps({"validated_prefix":validated,"new_validated":n,"remaining":1460-validated,"elapsed_s":time.monotonic()-start}))

if __name__=="__main__":main()

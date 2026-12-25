"""Independent reference, ledger and timing audit for completed Phase 2B prefixes."""
import argparse, csv, importlib.util, json, math, pathlib, sys
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=pathlib.Path,required=True)
    a=p.parse_args(); root=a.root.resolve()
    repo=root/'rq2b_repo'; campaign=root/'rq2b_campaign'
    spec=importlib.util.spec_from_file_location('prior_audit',repo/'scripts/audit_phase2a1_performance.py')
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    design=json.loads((campaign/'design.json').read_text())
    x=np.sort(np.load(root/'rq2_input/fema_building_positive.npy',allow_pickle=False))
    n=len(x); assert n==2010436 and (x>0).all()
    lo,hi=np.percentile(x,[.1,99.9]); clipped=np.clip(x,lo,hi)
    def empirical(v,alpha):
        rank=math.ceil(n*alpha)
        return float(v[rank-1]),float((math.fsum(v[rank:])+(rank-alpha*n)*v[rank-1])/(n*(1-alpha)))
    refs={}
    for q in (6,8,10):
        edges=np.linspace(lo,hi,2**q+1); mids=(edges[:-1]+edges[1:])/2
        ids=np.minimum(np.searchsorted(edges,clipped,side='right')-1,len(mids)-1)
        weights=np.bincount(ids,minlength=len(mids)); assert weights.sum()==n
        pmf=mids[ids]
        refs[q]={}
        for alpha in (.95,.99):
            ref={}
            for label,v in [('raw',x),('clipped',clipped),('classical',pmf)]:
                v0,es=empirical(v,alpha)
                ref.update({f'mean_{label}':float(np.mean(v)),f'var_{label}':v0,f'tvar_{label}':es})
            refs[q][alpha]=ref
    perf=json.loads((repo/'docs/benchmarks/results_phase2a1/performance_summary.json').read_text())
    times={a['manifest'].split('.csv')[0]:a['runtime_s'] for a in perf['initial_optimized_runs']}
    def baseline(a):
        n,s,N=a['n_index_qubits'],a['n_segments'],a['total_shots']
        if a['study']=='study1':
            return float(np.interp(N,[20000,80000],[times[f'n{n}_64_20k'],times[f'n{n}_64_80k']]))
        if a['study']=='study2':
            return float(np.interp(math.log2(s),[1,6,8],[times['n8_2_60k'],times['n8_64_60k'],times['n8_256_60k']]))
        # Same width-specific planning-center scenario as phase2a1, not fitted scaling.
        v=[t for k,t in times.items() if k.startswith(f'n{n}_') and 'cacheoff' not in k]
        return (min(v)+max(v))/2
    complete=[]; pending=[]; incomplete=[]; rejected=[]
    for a in design['attempts']:
        d=campaign/'attempts'/a['study']/a['design_id']/f"rep-{a['campaign_rep']:03d}-seed-{a['seed']:04d}"
        if not d.exists():pending.append(a);continue
        if not (d/'status.json').exists():incomplete.append(str(d.relative_to(campaign)));continue
        status=json.loads((d/'status.json').read_text())
        if status['status']!='validated':rejected.append({'path':str(d.relative_to(campaign)),'status':status});continue
        r=audit.summarize_run(d/'manifest.jsonl');assert r['status']=='completed' and not r['unknown_calls']
        assert r['git_commit']==design['git_commit'] and not r['git_dirty'] and r['data_sha256']==design['data_sha256']
        with (d/'results.csv').open() as f: rows=list(csv.DictReader(f))
        assert len(rows)==2
        for row in rows:
            for k,v in refs[a['n_index_qubits']][float(row['alpha'])].items():
                assert math.isclose(float(row[k]),v,abs_tol=2e-7,rel_tol=1e-12),(d,k,row[k],v)
            for metric in ('mean','var','tvar'):
                est=float(row[f'{metric}_quantum']); ref=float(row[f'{metric}_classical'])
                assert math.isclose(float(row[f'{metric}_rel_err']),abs(est-ref)/abs(ref),abs_tol=1e-12)
        complete.append({'study':a['study'],'id':a['design_id'],'rep':a['campaign_rep'],'seed':a['seed'],'nominal':a['total_shots'],
             'actual':r['validated_returned_shots'],'calls':r['completed_calls'],'weighted':r['validated_weighted_a_calls'],
             'pipeline_s':r['runtime_s'],'elapsed_s':status['elapsed_s'],'baseline_s':baseline(a)})
    observed=sum(c['pipeline_s'] for c in complete); elapsed=sum(c['elapsed_s'] for c in complete)
    prior=sum(c['baseline_s'] for c in complete)
    ratios={};by_width={}
    for c in complete:
        key=c['study']; ratios.setdefault(key,[]).append(c['pipeline_s']/c['baseline_s'])
    # Bad slowdown is based on actual serial process time, planning ratio normalized to pipeline prior.
    # Prior central scenario is already conservative; >20% beyond 13h at a representative six-run gate is material.
    forecast=(elapsed + sum(baseline(a) for a in pending)*(elapsed/prior if prior else 1))/3600
    result={'completed':len(complete),'remaining':len(pending),'incomplete':incomplete,'rejected':rejected,
       'by_study':{s:sum(c['study']==s for c in complete) for s in ('study1','study2','bbd')},'nominal_shots':sum(c['nominal'] for c in complete),
       'actual_shots':sum(c['actual'] for c in complete),'calls':sum(c['calls'] for c in complete),'weighted_a_calls':sum(c['weighted'] for c in complete),
       'pipeline_seconds':observed,'serial_process_seconds':elapsed,'prior_pipeline_seconds':prior,
       'conditional_projection_hours':forecast,'timing_warning':len(complete)>=6 and forecast>15.6,
       'references':refs,'complete_attempts':complete}
    print(json.dumps(result,indent=2))
    if incomplete or rejected or result['timing_warning']:sys.exit(2)
if __name__=='__main__':main()

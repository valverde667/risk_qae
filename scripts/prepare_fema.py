#!/usr/bin/env python3
"""Acquire all OpenFEMA v3 NFIP claims selected public columns, no identifiers exported."""
import argparse
import concurrent.futures
import datetime as dt
import gzip
import hashlib
import json
import pathlib
import platform
import time
import urllib.request as req
import urllib.parse as parse
import subprocess
import numpy as np

BASE='https://www.fema.gov/api/open/'
FIELDS=['id','amountPaidOnBuildingClaim','amountPaidOnContentsClaim','totalBuildingInsuranceCoverage','totalContentsInsuranceCoverage']
REGISTRY=BASE+'v1/OpenFemaDataSets'
DICT=BASE+'v1/OpenFemaDataSetFields'
ENDPOINT=BASE+'v3/NfipClaims'
PAGE_SIZE=100000

def utc(): return dt.datetime.now(dt.timezone.utc).isoformat()
def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def fetch(url, params):
    url=url+'?'+parse.urlencode(params)
    for i in range(4):
        try:
            with req.urlopen(url,timeout=180) as response:
                raw=response.read()
            return raw,json.loads(raw),url
        except Exception:
            if i==3: raise
            time.sleep(2**i)

def registry():
    raw,obj,url=fetch(REGISTRY,{'$filter':"name eq 'NfipClaims'"})
    entries=obj['OpenFemaDataSets']
    if len(entries)!=1 or entries[0]['version']!=3 or entries[0]['webService']!=ENDPOINT:raise ValueError('unexpected registry')
    return raw,entries[0],url

def snapshot_key(d): return (d['recordCount'],d['lastDataSetRefresh'],d['hash'],d['version'])

def retrieve(root, workers):
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("raw directory is not empty; use --reuse for a complete acquisition or choose a new directory")
    root.mkdir(parents=True,exist_ok=True)
    raw,meta,registry_url=registry()
    dictionary_raw,dictionary,dictionary_url=fetch(DICT,{'$filter':"openFemaDataSet eq 'NfipClaims'"})
    if not set(FIELDS)<= {x['name'] for x in dictionary['OpenFemaDataSetFields'] if x['datasetVersion']==3}:raise ValueError('dictionary mismatch')
    (root/'registry.json').write_bytes(raw);(root/'dictionary.json').write_bytes(dictionary_raw)
    count=meta['recordCount']
    def page(skip):
        top=min(PAGE_SIZE,count-skip)
        raw,d,url=fetch(ENDPOINT,{'$top':top,'$skip':skip,'$select':','.join(FIELDS),'$orderby':'id asc','$count':'true'})
        records=d['NfipClaims'];m=d['metadata']
        if m['count']!=count or len(records)!=top or m['version']!='v3' or m['skip']!=skip:raise ValueError(f'incomplete page {skip}: {len(records)}')
        if any(not set(FIELDS)<=r.keys() for r in records):raise ValueError(f'schema mismatch {skip}')
        p=root/f'page_{skip:09d}.json.gz'
        with gzip.GzipFile(str(p),'wb',mtime=0) as z:z.write(raw)
        print('downloaded',skip,len(records),flush=True)
        return {'skip':skip,'rows':len(records),'url':url,'sha256_raw_json':hashlib.sha256(raw).hexdigest(),'sha256_gzip_file':digest(p),'rundate':m.get('rundate')}
    start=utc()
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pages=list(pool.map(page,range(0,count,PAGE_SIZE)))
    final_raw,final,_=registry()
    (root/'registry_after.json').write_bytes(final_raw)
    if snapshot_key(meta)!=snapshot_key(final):raise ValueError('upstream refresh changed during acquisition; discard snapshot')
    result={'acquisition_script_sha256':digest(pathlib.Path(__file__)),'source':'OpenFEMA NfipClaims v3','registry_url':registry_url,'dictionary_url':dictionary_url,'registry_sha256':digest(root/'registry.json'),'registry_after_sha256':digest(root/'registry_after.json'),'dictionary_sha256':digest(root/'dictionary.json'),'registry_record':meta,'retrieval_start_utc':start,'retrieval_end_utc':utc(),'page_size':PAGE_SIZE,'selected_fields':FIELDS,'pages':pages}
    (root/'acquisition.json').write_text(json.dumps(result,indent=2)+'\n')

def prepare(root,out):
    info=json.loads((root/'acquisition.json').read_text())
    for filename,key in [('registry.json','registry_sha256'),('registry_after.json','registry_after_sha256'),('dictionary.json','dictionary_sha256')]:
        if key in info and digest(root/filename)!=info[key]:raise ValueError(f'{filename} hash mismatch')
    count=info['registry_record']['recordCount']
    ids=np.empty(count,dtype=np.int64)
    data=np.empty((count,4),dtype='<f8')
    offset=0
    for m in info['pages']:
        p=root/f"page_{m['skip']:09d}.json.gz"
        if digest(p)!=m['sha256_gzip_file']:raise ValueError('page hash mismatch')
        raw=gzip.decompress(p.read_bytes())
        if hashlib.sha256(raw).hexdigest()!=m['sha256_raw_json']:raise ValueError('page raw hash mismatch')
        rows=json.loads(raw)['NfipClaims']
        if len(rows)!=m['rows'] or m['skip']!=offset:raise ValueError('page count/order mismatch')
        for i,r in enumerate(rows,offset):
            ids[i]=r['id']
            for j,f in enumerate(FIELDS[1:]):
                data[i,j]=float(r[f]) if r[f] is not None else np.nan
        offset+=len(rows)
    if offset!=count:raise ValueError('row count mismatch')
    if not np.all(ids[1:]>ids[:-1]):raise ValueError('duplicate or unsorted record IDs; investigate rather than deduplicate silently')
    b,c,bl,cl=data.T
    valid=np.isfinite(b)&(b>0)
    def summary(x):
        finite=np.isfinite(x)
        return {'missing_or_nonfinite':int((~finite).sum()),'zero':int((finite&(x==0)).sum()),'negative':int((finite&(x<0)).sum()),'positive':int((finite&(x>0)).sum())}
    def coverage(p,l):
        ok=np.isfinite(p)&(p>0)&np.isfinite(l)&(l>0)
        return {'positive_payment_and_limit':int(ok.sum()),'positive_payment_missing_or_nonpositive_limit':int((np.isfinite(p)&(p>0)&(~np.isfinite(l)|(l<=0))).sum()),'equal_reported_coverage':int((ok&(p==l)).sum()),'above_reported_coverage':int((ok&(p>l)).sum())}
    out.mkdir(parents=True,exist_ok=True)
    if any((out/n).exists() for n in ('fema_building_positive.npy','fema_claim_components.npz','fema_manifest.json')):raise FileExistsError('processed output already exists; choose a new output directory')
    np.save(out/'fema_building_positive.npy',b[valid])
    # Aligned arrays for all source rows, without IDs; NaN represents missing.
    np.savez(out/'fema_claim_components.npz',building=b,contents=c,building_limit=bl,contents_limit=cl,positive_building_mask=valid)
    commit=None; dirty=None
    repo_root=pathlib.Path(__file__).resolve().parent.parent
    try:
        def git(*a):return subprocess.check_output(['git','-C',str(repo_root),*a],stderr=subprocess.DEVNULL,text=True).strip()
        if pathlib.Path(git('rev-parse','--show-toplevel')).resolve()==repo_root:
            commit=git('rev-parse','HEAD');dirty=bool(git('status','--porcelain'))
    except (OSError,subprocess.CalledProcessError):pass
    info.update({'preprocessing_utc':utc(),'git_commit':commit,'git_dirty':dirty,'git_status':'unavailable' if commit is None else ('dirty' if dirty else 'clean'),'script_sha256':digest(pathlib.Path(__file__)),'random_seed':None,'python':platform.python_version(),'numpy':np.__version__,'raw_count':count,'unique_ids':count,'duplicate_ids':0,'building_counts':summary(b),'contents_counts':summary(c),'building_coverage':coverage(b,bl),'contents_coverage':coverage(c,cl),'retained_positive_building':int(valid.sum()),'retained_positive_building_missing_contents':int((valid&~np.isfinite(c)).sum()),'outputs':{n:{'sha256':digest(out/n),'bytes':(out/n).stat().st_size} for n in ('fema_building_positive.npy','fema_claim_components.npz')}})
    (out/'fema_manifest.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps({k:info[k] for k in ['raw_count','unique_ids','building_counts','contents_counts','building_coverage','contents_coverage','retained_positive_building','outputs']},indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-dir',type=pathlib.Path,required=True)
    p.add_argument('--out-dir',type=pathlib.Path,required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--acquisition-script-sha256',help='Optional explicitly verified source script hash for a previous acquisition lacking this field')
    p.add_argument('--reuse',action='store_true',help='Verify and prepare previously acquired pages; does not fetch mutable upstream')
    a=p.parse_args()
    if not 1<=a.workers<=4:p.error('workers must be in 1..4')
    if not a.reuse:retrieve(a.raw_dir,a.workers)
    if a.acquisition_script_sha256:
        acquisition=json.loads((a.raw_dir/'acquisition.json').read_text())
        if acquisition.get('acquisition_script_sha256') not in (None,a.acquisition_script_sha256):raise ValueError('conflicting acquisition script hash')
    prepare(a.raw_dir,a.out_dir)
    if a.acquisition_script_sha256:
        target=a.out_dir/'fema_manifest.json'
        manifest=json.loads(target.read_text())
        if manifest.get('acquisition_script_sha256') not in (None,a.acquisition_script_sha256):raise ValueError('conflicting acquisition script hash')
        manifest['acquisition_script_sha256']=a.acquisition_script_sha256
        manifest['acquisition_script_hash_source']='explicit previously executed script hash'
        target.write_text(json.dumps(manifest,indent=2)+'\n')
if __name__=='__main__':main()

import json, pathlib
import numpy as np
import argparse
p=argparse.ArgumentParser();p.add_argument('pilot_directory',type=pathlib.Path);p=p.parse_args().pilot_directory
def get(name):
 d=json.loads((p/(name+'.csv.manifest.jsonl')).read_text().splitlines()[-1])
 if d['status']!='completed':raise RuntimeError(name)
 return d['runtime_s']
s1={n:40*sum(np.interp(range(20000,80001,10000),[20000,80000],[get(f'n{n}_64_20k'),get(f'n{n}_64_80k')])) for n in (6,8,10)}
s2=40*sum(np.interp(np.arange(1,9),[1,6,8],[get('n8_2_60k'),get('n8_64_60k'),get('n8_256_60k')]))
vals={6:[get('n6_64_20k'),get('n6_64_80k')],8:[get('n8_64_20k'),get('n8_64_60k'),get('n8_64_80k'),get('n8_2_60k'),get('n8_256_60k')],10:[get('n10_64_20k'),get('n10_64_80k'),get('n10_1024_50k')]}
count={6:80,8:140,10:80}
s3lo=sum(count[n]*min(vals[n]) for n in count);s3hi=sum(count[n]*max(vals[n]) for n in count);s3=(s3lo+s3hi)/2
r={'assumption':'serial intermediate optimized timing pilot scenarios; not upper bounds; state preparation reuse final should be profiled separately', 'study1_hours_by_width':{n:t/3600 for n,t in s1.items()},'study1_hours':sum(s1.values())/3600,'study2_hours':s2/3600,'study3_hours_observed_minmax_scenario':[s3lo/3600,s3hi/3600],'study3_center_scenario_hours':s3/3600,'total_center_hours':(sum(s1.values())+s2+s3)/3600,'total_with_20pct_contingency_hours':1.2*(sum(s1.values())+s2+s3)/3600,'study1_interpolation':'linear nominal shot budget at fixed n, 64 segments; endpoints measured','study2_interpolation':'linear log2(segment count), 8 qubits 60k; 2,64,256 measured','study3_interpolation':'observed width-specific min/max scenario weighted by BBD rows; not guaranteed bounds'}
print(json.dumps(r,indent=2))

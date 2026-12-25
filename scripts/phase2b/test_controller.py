import csv,json,tempfile,pathlib,unittest
from collections import Counter
import run_campaign as c

def write_lines(p,rows):p.write_text(''.join(json.dumps(x)+'\n' for x in rows))

class TestController(unittest.TestCase):
    def test_exact_plan(self):
        a=c.plan()
        self.assertEqual(Counter(x['study'] for x in a),{'study1':840,'study2':320,'bbd':300})
        self.assertEqual(sum(x['total_shots'] for x in a),76200000)
        self.assertEqual(len(set(map(c.relpath,a))),1460)
        self.assertEqual([x['study'] for x in a[:6]],['study1']*3+['study2']*2+['bbd'])
        for run in (13,14,15):self.assertEqual({x['seed'] for x in a if x['bbd']['run']==run},set(range(7+20*(run-13),27+20*(run-13))))

    def fixture(self,d):
        a=c.plan()[0]; freeze={'run_id':'fixture','python_version':'3.12','packages':{}}
        ident=c.identity(a,freeze['run_id']); ident['attempt_id']=c.attempt_id(a,freeze['run_id'])
        ev=[]; mem=[]
        for i,(stage,alpha) in enumerate([('mean',None),('var_cdf',.95),('tvar_excess',.95),('var_cdf',.99),('tvar_excess',.99)],1):
            e={**ident,'event_type':'primitive_call','call_id':str(i),'sequence':i,'stage':stage,'alpha':alpha,'runner':'grover_mle','k':0,'requested_shots':10}
            ev.append({**e,'status':'started'})
            m={'k':0,'requested_shots':10,'returned_shots':10,'ones':2,'zeros':8,'weighted_a_calls':10,'seed_simulator':i,'seed_transpiler':7}
            ev.append({**e,**m,'status':'completed','actual_consumption':'validated_returned'})
            mem.append(m)
        rows=[]
        for alpha in c.ALPHAS:
            row={**ident,'alpha':alpha,'n_samples':c.N_SAMPLES,'total_shots_budget':a['total_shots'],'n_index_qubits':a['n_index_qubits'],'n_segments':a['n_segments'],
                 'shots_per_call':2000,'max_calls':100,'total_shots_used':50,'total_circuits_run':5,'weighted_a_calls':50,'unused_shots':a['total_shots']-50,
                 'mean_shots_used':10,'mean_circuits_run':1,'var_shots_used':10,'var_circuits_run':1,'tvar_tail_prob_shots_used':0,'tvar_tail_prob_circuits_run':0,
                 'tvar_tail_component_shots_used':10,'tvar_tail_component_circuits_run':1,'tvar_shots_used':20,'tvar_circuits_run':2}
            for suffix in ('raw','clipped','classical','quantum'):
                row.update({f'mean_{suffix}':1.,f'var_{suffix}':2.,f'tvar_{suffix}':3.})
            rows.append(row)
        base={**ident,'git_commit':c.HEAD,'git_dirty':False,'data_sha256':c.DATA_SHA,'n_samples':c.N_SAMPLES,'alphas':c.ALPHAS,'config':c.expected_config(a),'bbd':a['bbd'],'resource_ledger_name':'resources.jsonl','python':freeze['python_version'],'packages':freeze['packages']}
        acct={'nominal_shots':a['total_shots'],'actual_shots':50,'unused_shots':a['total_shots']-50,'nominal_calls':100,'actual_calls':5,'unused_calls':95,'weighted_a_calls':50,'call_ledger':mem,'mean_shots_budget':4000,'mean_calls_budget':5,'alpha_shots_budgets':{'0.95':8000,'0.99':8000},'alpha_calls_budgets':{'0.95':48,'0.99':47}}
        write_lines(d/'resources.jsonl',ev)
        write_lines(d/'manifest.jsonl',[{**base,'status':'started'},{**base,'status':'completed','runtime_s':1.,'rows':rows,'resource_accounting':acct}])
        with (d/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        return a,freeze

    def test_validate_resume_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=pathlib.Path(tmp);a,f=self.fixture(d)
            v=c.validate(d,a,f);self.assertEqual(v['shots'],50)
            c.atomic_json(d/'planned.json',{'attempt':a})
            c.atomic_json(d/'status.json',{'status':'validated','validation':v})
            c.atomic_json(d/'checksums.json',c.checksum_files(d))
            self.assertEqual(c.validate_resume(d,a,f),v)
            with (d/'results.csv').open('a') as fh:fh.write('garbage\n')
            with self.assertRaisesRegex(ValueError,'checksum'):c.validate_resume(d,a,f)

    def test_unmatched_start_and_missing_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=pathlib.Path(tmp);a,f=self.fixture(d)
            ev=c.lines(d/'resources.jsonl');write_lines(d/'resources.jsonl',ev[:-1])
            with self.assertRaisesRegex(ValueError,'unmatched'):c.validate(d,a,f)
            ev[-1]['ones']=999;write_lines(d/'resources.jsonl',ev)
            with self.assertRaisesRegex(ValueError,'shot accounting'):c.validate(d,a,f)

    def test_no_retry_and_atomic_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=pathlib.Path(tmp);a,f=self.fixture(d)
            c.atomic_json(d/'planned.json',{'attempt':a})
            c.atomic_json(d/'status.json',{'status':'timeout'})
            with self.assertRaises(FileExistsError):c.atomic_json(d/'status.json',{'status':'validated'})
            with self.assertRaisesRegex(ValueError,'previous failure'):c.validate_resume(d,a,f)

if __name__=='__main__':unittest.main()

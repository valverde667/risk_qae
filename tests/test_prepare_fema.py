import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

spec=importlib.util.spec_from_file_location("prepare_fema",Path(__file__).resolve().parents[1]/"scripts"/"prepare_fema.py")
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class PrepareFemaTest(unittest.TestCase):
    def fixture(self,root,ids=(1,2,3,4,5)):
        rows=[dict(zip(mod.FIELDS,[i,*vals])) for i,vals in zip(ids,[(100,10,100,20),(0,20,100,100),(-50,0,100,0),(None,None,None,None),(200,None,100,100)])]
        raw=json.dumps({'NfipClaims':rows}).encode()
        p=root/'page_000000000.json.gz'
        with gzip.GzipFile(str(p),'wb',mtime=0) as f:f.write(raw)
        acq={'registry_record':{'recordCount':len(rows)},'pages':[{'skip':0,'rows':len(rows),'sha256_gzip_file':mod.digest(p),'sha256_raw_json':hashlib.sha256(raw).hexdigest()}]}
        (root/'acquisition.json').write_text(json.dumps(acq))
    def test_components_and_counts(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);self.fixture(r);mod.prepare(r,r/'out')
            out=r/'out';b=np.load(out/'fema_building_positive.npy')
            np.testing.assert_array_equal(b,[100,200])
            comp=np.load(out/'fema_claim_components.npz')
            self.assertEqual(len(comp['building']),5)
            np.testing.assert_equal(comp['contents'],[10,20,0,np.nan,np.nan])
            m=json.loads((out/'fema_manifest.json').read_text())
            self.assertEqual(m['building_counts'],{'positive':2,'zero':1,'negative':1,'missing_or_nonfinite':1})
            self.assertEqual(m['building_coverage']['equal_reported_coverage'],1)
            self.assertEqual(m['building_coverage']['above_reported_coverage'],1)
    def test_duplicate_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);self.fixture(r,ids=(1,2,2,4,5))
            with self.assertRaisesRegex(ValueError,'duplicate'):mod.prepare(r,r/'out')
    def test_checksum_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);self.fixture(r)
            with (r/'page_000000000.json.gz').open('ab') as f:f.write(b'x')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):mod.prepare(r,r/'out')
if __name__=='__main__':unittest.main()

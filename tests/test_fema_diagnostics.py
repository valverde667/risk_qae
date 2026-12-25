import importlib.util
from pathlib import Path

import numpy as np
import pytest

spec=importlib.util.spec_from_file_location("validate_fema",Path(__file__).resolve().parents[1]/"scripts"/"validate_fema.py")
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_empirical_fractional_and_ties():
    x=[1.,2.,2.,4.,10.]
    r=m.empirical_metrics(x,"0.7")
    assert r["var"] == 4
    assert r["tvar"] == pytest.approx((10+.5*4)/1.5)
    assert r["n_gt_var"]==1
    assert r["n_ge_var"]==2
    r=m.empirical_metrics(x,"0.6")
    assert r["var"]==2
    assert r["tvar"]==7
    assert r["n_eq_var"]==2


def test_weighted_matches_expanded_sample():
    values=[1,2,9,20]
    counts=[5,10,4,1]
    for a in ("0.95","0.99","0.5","0.7"):
        r=m.weighted_metrics(values,counts,a)
        x=m.empirical_metrics(np.repeat(values,counts),a)
        assert r["var"]==x["var"]
        assert r["tvar"]==pytest.approx(x["tvar"])


def test_error_decomposition_matches():
    x=np.r_[np.linspace(1,100,999),10000.]
    rows=m.compare_discretization(x,m.stats(x))
    assert len(rows)==6
    for r in m.flat_errors(rows):
        assert r["legacy_minus_raw"]==pytest.approx(r["clipping_error"]+r["binning_error"]+r["legacy_convention_error"],abs=1e-10)
    assert rows[0]["clipped_above"]>0
    assert rows[3]["clipped_above"]==0

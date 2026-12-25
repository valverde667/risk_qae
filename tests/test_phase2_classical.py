"""Analytical inverse-CDF and integrated ES fixtures, no quantum execution."""
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from risk_qae.config import BoundsConfig, DiscretizationConfig
from risk_qae.discretization.histogram import HistogramDiscretizer
from risk_qae.metrics.classical import (
    classical_mean, classical_var, classical_tvar,
    classical_var_upper_edge, classical_tvar_upper_edge_tail,
    classical_tvar_index_tail,
)


def _pmf(values, p):
    return HistogramDiscretizer().fit({"bin_values": values, "pmf": p})


def test_exact_atom_fraction_and_historical_comparators():
    # With alpha=.75, five eighths of upper tail is not conditional on X>=VaR:
    # tail uses all 1/8 at 100, plus 1/8 of the VaR=20 atom.
    dist = _pmf([0, 10, 20, 100], [1/8, 1/8, 5/8, 1/8])
    assert classical_mean(dist).mean == 26.25
    vr = classical_var(dist, .75)
    assert vr.var == 20 and vr.var_bin_index == 2
    tr = classical_tvar(dist, .75)
    assert tr.var_used == 20
    assert tr.tail_prob == .25
    assert tr.tvar == 60
    assert tr.tail_mean_numerator == 15
    assert classical_var_upper_edge(dist, .75).var == 75
    assert classical_tvar_upper_edge_tail(dist, .75).tvar == 100
    assert classical_tvar_index_tail(dist, .75).tvar == pytest.approx(100/3)


@pytest.mark.parametrize("alpha", [.01, .125, .2, .5, .75, .875, .95, .9999])
def test_discrete_quantile_against_fractional_rank_integral(alpha):
    # Independent integration of equal-weight order statistics, including ties.
    values = [5, 10, 30, 70]
    counts = [0, 3, 11, 2]
    dist = _pmf(values, counts)
    x = [v for v,c in zip(values,counts) for _ in range(c)]
    n = len(x)
    a = Fraction(str(alpha))
    q = x[math.ceil(a*n)-1]
    integral = sum(max(Fraction(0), Fraction(i+1,n) - max(a,Fraction(i,n))) * v
                   for i,v in enumerate(x))
    actual = classical_tvar(dist, alpha)
    assert classical_var(dist, alpha).var == q
    assert actual.tvar == pytest.approx(float(integral / (1-a)))
    assert actual.tail_prob == pytest.approx(float(1-a))
    assert actual.tail_mean_numerator == pytest.approx(float(integral))


def test_exact_histogram_cdf_grid_and_neighbors():
    samples = np.repeat([0., 1., 2., 3.], [7, 22, 41, 30])
    dist = HistogramDiscretizer().fit(
        {"samples": samples}, DiscretizationConfig(n_index_qubits=2),
        BoundsConfig(clip_percentiles=(0.,100.)))
    assert np.array_equal(dist.counts,[7,22,41,30])
    for i,a in enumerate([.07,.29,.70]):
        for p in [np.nextafter(a,0),a]:
            assert classical_var(dist,p).var_bin_index == i
        assert classical_var(dist,np.nextafter(a,1)).var_bin_index == i+1


def test_top_atom_and_empty_bins():
    dist = _pmf([0,5,10,20],[0,1,0,0])
    assert classical_var(dist,.99).var == 5
    assert classical_tvar(dist,.99).tvar == 5
    assert classical_tvar_index_tail(dist,.99).tvar == 5
    # True support is the 5-dollar atom; historical fallback uses an empty bin.
    assert classical_tvar_upper_edge_tail(dist,.99).tvar == 20


def test_duplicate_atoms_and_exact_boundary():
    dist = _pmf([0,10,10,20],[.25,.25,.25,.25])
    assert classical_var(dist,.5).var_bin_index == 1
    assert classical_var(dist,np.nextafter(.5,1)).var_bin_index == 2
    assert classical_tvar(dist,.5).tvar == 15


def test_reject_unsorted_discrete_support_and_inconsistent_counts():
    with pytest.raises(ValueError):
        _pmf([0,1,3,2],[.25]*4)
    dist = _pmf([0,1,2,3],[.25]*4)
    with pytest.raises(ValueError):
        classical_var(replace(dist,counts=np.array([1,1,1,2])),.75)

from fractions import Fraction
from itertools import product

import pytest

from smii.unwrap.triadic_field import fit_triadic, reopen_residual


def brute_depth_two(values, penalty):
    def coarse(xs):
        return sum(x*x for x in xs)-Fraction(sum(xs)**2,len(xs))+penalty
    root = coarse([x for row in values for x in row])
    children = []
    for r in (0,3,6):
        for c in (0,3,6):
            xs = [values[i][j] for i in range(r,r+3) for j in range(c,c+3)]
            children.append((coarse(xs),9*penalty))
    return min(root,min(sum(option) for option in product(*children)))


@pytest.mark.parametrize("penalty",[0,1,7,50,500])
def test_global_finite_tree_minimum(penalty):
    values = [[(i*j)%11-5 for j in range(9)] for i in range(9)]
    fit = fit_triadic(values,penalty)
    assert fit.objective == brute_depth_two(values,penalty)
    fine = reopen_residual(values,fit)
    coarse = fit.decode()
    assert all(coarse[i][j]+fine[i][j]==values[i][j] for i in range(9) for j in range(9))


def test_localized_region_refines_without_global_cardinality():
    values = [[0]*9 for _ in range(9)]
    values[0][0]=9
    fit = fit_triadic(values,1)
    assert len(fit.leaves)==17
    assert fit.objective==17


def test_residual_cap_cannot_be_bought_off():
    values = [[0]*3 for _ in range(3)]
    values[0][0]=9
    fit=fit_triadic(values,1000,max_residual=0)
    assert len(fit.leaves)==9
    assert all(cell.max_residual==0 for cell in fit.leaves)


def test_constant_stays_coarse():
    fit=fit_triadic([[7]*9 for _ in range(9)],1)
    assert len(fit.leaves)==1
    assert fit.leaves[0].mean==7
    assert fit.objective==1

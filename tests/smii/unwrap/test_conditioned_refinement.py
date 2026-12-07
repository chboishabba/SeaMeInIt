from fractions import Fraction
from itertools import product
import numpy as np
import pytest

from smii.unwrap.triadic_field import InterfaceOption, solve_interface_tree
from smii.rom.pointwise_reduction import projection_error_samples, samplewise_consumer_bounds


def test_separator_conditioning_and_refusal():
    family = {(i,):(InterfaceOption("A", i, ("A",i)),
                    InterfaceOption("B", 8-i, ("B",i))) for i in range(9)}
    family[()] = (
        InterfaceOption("global", 100, "coarse"),
        InterfaceOption("global", 0, "A", ("A",)*9),
        InterfaceOption("global", 2, "B", ("B",)*9),
        InterfaceOption("global", 0, "unavailable", ("missing",)*9),
    )
    plan = solve_interface_tree(family,root_state="global")
    assert plan.total == Fraction(36)
    assert plan.option.payload == "A"
    assert tuple(x.option.payload for x in plan.children) == tuple(("A",i) for i in range(9))
    assert solve_interface_tree(family,root_state="missing") is None
    assert sum(min(i,8-i) for i in range(9)) == 16
    assert plan.total > 16


def test_samplewise_bounds_enclose_all_corner_perturbations():
    v=np.array([2.,4.,9.])
    e=np.array([.2,1.,3.])
    w=np.array([1.,2.,0.])
    intervals=samplewise_consumer_bounds(v,e,w)
    assert intervals["peak"] == (6.,12.)
    for signs in product((-1,1),repeat=3):
        actual=v+e*np.array(signs)
        mean=np.average(actual,weights=w)
        var=np.average((actual-mean)**2,weights=w)
        for key,x in (("mean",mean),("peak",actual.max()),("variance",var)):
            lo,hi=intervals[key]
            assert lo-1e-12<=x<=hi+1e-12
    with pytest.raises(ValueError):
        samplewise_consumer_bounds(v,-e,w)


def test_projection_error_uses_actual_source_samples():
    b=np.array([[1.],[2.]])
    c=np.array([[3.],[4.]])
    f=np.array([[4.,5.],[4.,10.]])
    np.testing.assert_array_equal(projection_error_samples(b,c,f),[[1.,1.],[0.,2.]])

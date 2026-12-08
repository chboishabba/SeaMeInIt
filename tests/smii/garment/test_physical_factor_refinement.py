from fractions import Fraction
from itertools import product
import numpy as np
import pytest
from smii.garment.joint_metric import MembraneLaw,metric_response
from smii.garment.separator_design import (NodalFactor,compile_nodal_design,refine_nodal_design,
    physical_nodal_factors,thermal_face_matrix)
from smii.garment.shell_energy import HingeBending,StitchSprings,LaggedFriction
from smii.garment.surface_contact import compile_surface_cage


def specimen():
    uv=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    faces=np.array([[0,1,2],[0,2,3]])
    xyz=np.column_stack((uv,np.full(4,.2)))
    base=np.column_stack((xyz,300.+uv[:,0]*10))
    choices=[np.array([row+[0.,0.,dz,dt] for dz,dt in
        ((-.15,0.),(0.,0.),(.15,2.))]) for row in base]
    hinge=HingeBending.bind(xyz,faces,2.,preferred_angle_rad=.15)
    stitch=StitchSprings.bind([[1,3]],.4)
    friction=LaggedFriction.bind(xyz,np.tile([0.,0.,1.],(4,1)),
        np.full(4,2.),.3,smoothing_m=.01)
    body=np.array([[-1.,-1.,0.],[4.,-1.,0.],[-1.,4.,0.]])
    cage=compile_surface_cage(xyz,faces,body,np.array([[0,1,2]]),
        clearance_m=.1,require_outside_closed=False)
    loads=np.tile([0.,0.,.2],(4,1))
    heat=np.array([0.,1.,0.,-1.])
    law=MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)
    scale=.01
    factors,shift=physical_nodal_factors(4,hinge=hinge,stitch=stitch,
        seam_conductance_w_per_k=.2,thermal_scale_j_per_wk=scale,cage=cage,
        friction=friction,applied_n=loads,heat_w=heat,candidates=choices,process_cost_j=.3)
    return uv,faces,choices,law,scale,factors,shift,(hinge,stitch,friction,cage,loads,heat)


def test_full_physical_factor_cost_and_nonary_optimum():
    uv,f,choices,law,scale,factors,shift,owners=specimen()
    hinge,stitch,friction,cage,loads,heat=owners
    exact=[]
    for state in product(*choices):
        z=np.array(state)
        vals=[fac.evaluate(z[list(fac.nodes)]) for fac in factors]
        assert (all(v is not None for v in vals))==cage.feasible(z[:,:3])
        if any(v is None for v in vals):
            continue
        cost=shift+sum(map(Fraction,vals),Fraction(0))
        face=Fraction(0)
        for ids in f:
            x=z[ids,:3]
            t=z[ids,3]-z[ids[0],3]
            face+=Fraction.from_float(float(metric_response(uv[ids],np.array([[0,1,2]]),x,law)["energy_j"][0])
                                      +scale*max(0.,float(.5*t@thermal_face_matrix(x,1.)@t)))
        monolithic=(hinge.response(z[:,:3])[0]+stitch.response(z[:,:3])[0]
                    +friction.response(z[:,:3])[0]+.5*scale*.2*(z[1,3]-z[3,3])**2
                    -np.sum(loads*z[:,:3])-scale*(heat@z[:,3])+.3)
        assert float(cost)==pytest.approx(monolithic,abs=1e-12)
        exact.append(cost+face)
    target=min(exact)
    for depth in (0,1,2):
        result=compile_nodal_design(uv,f,choices,[law]*2,[1.]*2,depth=depth,
            thermal_scale_j_per_wk=scale,extra_factors=factors)
        assert result["objective"]+shift==target
        assert result["factor_owners"]["hinge:0"]==()
        assert result["factor_owners"]["stitch:0"]==()
        assert set(result["factor_owners"])=={fac.name for fac in factors}
    result=refine_nodal_design(uv,f,choices,[law]*2,[1.]*2,
        thermal_scale_j_per_wk=scale,extra_factors=factors,objective_offset=shift)
    assert result["status"]=="exact_finite_optimum"
    assert result["lower"]==result["upper"]==target
    assert len(result["history"])>1
    assert any(row["refused"] for row in result["history"])
    lower=[row["lower"] for row in result["history"]]
    upper=[row["upper"] for row in result["history"] if row["upper"] is not None]
    assert lower==sorted(lower) and upper==sorted(upper,reverse=True)
    assert all(v<=target for v in lower) and all(target<=v for v in upper)
    bounded=refine_nodal_design(uv,f,choices,[law]*2,[1.]*2,
        thermal_scale_j_per_wk=scale,extra_factors=factors,objective_offset=shift,max_rounds=1)
    assert bounded["lower"]<=target
    assert bounded["upper"] is None or bounded["upper"]>=target


def test_frozen_callbacks_negative_hidden_state_and_budget():
    uv,f,choices,law,scale,_,_,_=specimen()
    calls=[]
    def evaluate(z):
        calls.append(tuple(z.ravel()))
        return 0. if z[0,2]<.25 else 2.
    factor=NodalFactor("local",(0,),evaluate)
    result=refine_nodal_design(uv,f,choices,[law]*2,[1.]*2,
        thermal_scale_j_per_wk=scale,extra_factors=(factor,))
    assert result["status"]=="exact_finite_optimum"
    assert len(calls)==len(set(calls))==len(choices[0])
    hidden=NodalFactor("invalid",(0,),lambda z:-1 if z[0,2]>.25 else 0)
    with pytest.raises(ValueError,match="negative local factor"):
        refine_nodal_design(uv,f,choices,[law]*2,[1.]*2,
            thermal_scale_j_per_wk=scale,extra_factors=(hidden,))
    budget=refine_nodal_design(uv,f,choices,[law]*2,[1.]*2,
        thermal_scale_j_per_wk=scale,extra_factors=(factor,),max_trials=1)
    assert budget["status"]=="table_budget" and budget["lower"] is None
    impossible=NodalFactor("refuse",(0,),lambda z:None)
    out=refine_nodal_design(uv,f,choices,[law]*2,[1.]*2,
        thermal_scale_j_per_wk=scale,extra_factors=(impossible,))
    assert out["status"]=="infeasible" and out["incumbent"] is None

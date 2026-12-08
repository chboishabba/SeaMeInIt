import numpy as np
import pytest
from smii.garment.surface_contact import compile_surface_cage,swept_pair_clearance
from smii.garment.shell_energy import HingeBending,StitchSprings,LaggedFriction


def test_surface_cage_projection_reaction_and_tunnelling():
    body=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]])
    cloth=np.array([[.2,.2,.2],[.8,.2,.2],[.2,.8,.2]])
    faces=np.array([[0,1,2]])
    cage=compile_surface_cage(cloth,faces,body,faces,clearance_m=.1,
                             require_outside_closed=False)
    assert cage.feasible(cloth)
    free=np.ones_like(cloth,dtype=bool)
    lower=np.full_like(cloth,-np.inf)
    y=cage.project(cloth+[.1,0.,-.4],free,cloth,lower)
    np.testing.assert_allclose(y,cloth+[.1,0.,-.1],atol=1e-10)
    net=np.tile([0.,0.,-2.],(3,1))
    reaction,report=cage.balance(y,net,free,lower)
    np.testing.assert_allclose(reaction,-net,atol=1e-10)
    np.testing.assert_allclose(report["surface_body_reaction_n"].sum(axis=0),net.sum(axis=0))
    assert report["max_surface_complementarity_nm"]<1e-10
    assert swept_pair_clearance(cloth,cloth+[.1,0.,0.],body,body,clearance_m=.1)
    assert not swept_pair_clearance(cloth,cloth-[0.,0.,.4],body,body,clearance_m=.1)
    with pytest.raises(ValueError,match="clearance"):
        compile_surface_cage(cloth-[0.,0.,.2],faces,body,faces,
                             clearance_m=.1,require_outside_closed=False)


def test_whole_triangle_rejects_interior_crossing_even_with_separate_vertices():
    a=np.array([[-1.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    b=np.array([[0.,.25,-1.],[0.,.25,1.],[0.,-.5,0.]])
    f=np.array([[0,1,2]])
    assert np.min(np.linalg.norm(a[:,None]-b[None,:],axis=2))>.1
    with pytest.raises(ValueError,match="clearance"):
        compile_surface_cage(a,f,b,f,clearance_m=.01,require_outside_closed=False)


def test_closed_body_initial_inside_is_refused():
    body=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    bf=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
    cloth=np.array([[.1,.1,.1],[.2,.1,.1],[.1,.2,.1]])
    with pytest.raises(ValueError,match="outside"):
        compile_surface_cage(cloth,np.array([[0,1,2]]),body,bf,clearance_m=.01)


def test_hinge_energy_gradient_rigid_motion_and_signed_rest():
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,.3]])
    f=np.array([[0,1,2],[1,3,2]])
    h=HingeBending.bind(x,f,2.,preferred_angle_rad=.2)
    energy,force=h.response(x)
    assert energy>0
    for index in np.ndindex(x.shape):
        d=np.zeros_like(x)
        d[index]=1e-6
        fd=(h.response(x+d)[0]-h.response(x-d)[0])/2e-6
        assert force[index]==pytest.approx(-fd,abs=1e-8)
    np.testing.assert_allclose(force.sum(axis=0),0.,atol=1e-12)
    np.testing.assert_allclose(np.cross(x,force).sum(axis=0),0.,atol=1e-12)
    r=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    rotated=h.response(x@r.T+[2.,3.,4.])
    assert rotated[0]==pytest.approx(energy)
    np.testing.assert_allclose(rotated[1],force@r.T,atol=1e-12)
    rest=HingeBending.bind(x,f,2.)
    assert rest.response(x)[0]==pytest.approx(0.,abs=1e-12)


def test_stitch_and_lagged_friction_are_distinct_work_terms():
    x=np.array([[0.,0.,0.],[.2,0.,0.]])
    spring=StitchSprings.bind([[0,1]],10.)
    e,f=spring.response(x)
    assert e==pytest.approx(.2)
    np.testing.assert_allclose(f,[[2.,0.,0.],[-2.,0.,0.]])
    fr=LaggedFriction.bind(np.zeros_like(x),[[0.,0.,1.]]*2,[1.,2.],.5,smoothing_m=.01)
    y=np.array([[.1,.2,.3],[-.3,.1,.4]])
    e,f=fr.response(y)
    assert e>0 and np.sum(f*y)<0
    np.testing.assert_allclose(f[:,2],0.)
    assert np.all(np.linalg.norm(f,axis=1)<=fr.capacity_n)
    for index in np.ndindex(y.shape):
        d=np.zeros_like(y)
        d[index]=1e-6
        assert f[index]==pytest.approx(-(fr.response(y+d)[0]-fr.response(y-d)[0])/2e-6,abs=1e-9)


def test_whole_swept_mesh_broad_phase_and_budget():
    from smii.garment.surface_contact import swept_mesh_clearance
    body=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]])
    cloth=np.array([[.2,.2,.2],[.8,.2,.2],[.2,.8,.2]])
    f=np.array([[0,1,2]])
    distant=np.concatenate([body+[10.*i,0.,0.] for i in range(1,100)])
    v=np.vstack((body,distant))
    faces=np.arange(len(v)).reshape(-1,3)
    clear=swept_mesh_clearance(cloth,cloth+[.1,0.,0.],f,v,v,faces,clearance_m=.1)
    assert clear["clear"] and clear["checked_pairs"]==1
    collision=swept_mesh_clearance(cloth,cloth-[0.,0.,.4],f,v,v,faces,clearance_m=.1)
    assert not collision["clear"] and collision["refusal"][1:]==("body",0,0)
    duplicate=np.vstack((body,body+[0.,0.,-.05]))
    refused=swept_mesh_clearance(cloth,cloth,f,duplicate,duplicate,
        np.arange(6).reshape(-1,3),clearance_m=.1,max_pairs=1)
    assert not refused["clear"] and refused["refusal"][0]=="budget"

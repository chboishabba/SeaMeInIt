import numpy as np
import pytest
from smii.garment.trust_contact import MovingSurfaceContact
from smii.garment.surface_contact import compile_surface_cage,swept_mesh_clearance
from smii.garment.joint_metric import MembraneLaw
from smii.garment.membrane_equilibrium import solve_membrane_equilibrium
from smii.garment.cut_domain import materialize_cut_domain
from smii.garment.separator_design import solve_coupled_cut,welded_cut_incidence


def specimen():
    body=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    cloth=np.array([[.1,.1,.2],[.3,.1,.2],[.1,.3,.2]])
    f=np.array([[0,1,2]])
    return body,cloth,f


def test_trust_axis_switch_around_obstacle_and_swept_refusal():
    body,x,f=specimen()
    dense=compile_surface_cage(x,f,body,f,clearance_m=.1,require_outside_closed=False)
    moving=MovingSurfaceContact(x,f,body,f,clearance_m=.1,trust_radius_m=.4,
        require_outside_closed=False)
    free=np.ones_like(x,dtype=bool)
    lower=np.full_like(x,-np.inf)
    before=x.copy()
    with pytest.raises(ValueError,match="swept"):
        moving.validate_transition(x,x-[0.,0.,.4])
    for _ in range(3):
        x=moving.project(x+[.4,0.,0.],free,x,lower)
    n=moving.snapshot(x).matrix[0,:3].toarray().ravel()
    assert n[0]>.7 and 0<n[2]<.8
    x=moving.project(x-[0.,0.,.4],free,x,lower)
    np.testing.assert_allclose(x,before+[1.2,0.,-.4],atol=1e-10)
    assert moving.feasible(x) and not dense.feasible(x)


def test_sparse_contact_reactions_and_actual_equilibrium():
    body,x,f=specimen()
    moving=MovingSurfaceContact(x,f,body,f,clearance_m=.1,trust_radius_m=.2,
        require_outside_closed=False)
    free=np.ones_like(x,dtype=bool)
    lower=np.full_like(x,-np.inf)
    y=moving.project(x+[.1,0.,-.4],free,x,lower)
    np.testing.assert_allclose(y,x+[.1,0.,-.1],atol=1e-10)
    net=np.tile([0.,0.,-2.],(3,1))
    reaction,report=moving.balance(y,net,free,lower)
    np.testing.assert_allclose(reaction,-net,atol=1e-10)
    np.testing.assert_allclose(report["surface_body_reaction_n"].sum(axis=0),net.sum(axis=0))
    assert report["max_surface_complementarity_nm"]<1e-10
    free[:,:2]=False
    law=MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)
    out=solve_membrane_equilibrium(x[:,:2],f,x,law,net,free,
        surface_cage=moving,metric_damping_n_per_m=.05)
    assert out["converged"]
    np.testing.assert_allclose(out["xyz_m"][:,2],.1,atol=1e-10)
    assert out["balance"]["max_free_component_n"]<1e-8


def test_sparse_broad_phase_budget_and_actual_seam_adjacency():
    body,x,f=specimen()
    bodies=np.concatenate([body+[10.*i,0.,0.] for i in range(1000)])
    faces=np.arange(len(bodies)).reshape(-1,3)
    moving=MovingSurfaceContact(x,f,bodies,faces,clearance_m=.1,trust_radius_m=.2,
        require_outside_closed=False,max_pairs=1,max_matrix_nnz=9)
    cage=moving.snapshot(x)
    assert cage.near_pairs==1 and cage.matrix.nnz==3
    assert cage.matrix.shape==(3,9)
    assert moving.validate_transition(x,x+[.1,0.,0.])["checked_pairs"]==1
    with pytest.raises(ValueError,match="entry budget"):
        MovingSurfaceContact(x,f,body,f,clearance_m=.1,trust_radius_m=.2,
            require_outside_closed=False,max_matrix_nnz=1)
    # Actual split diagonal, not arbitrary equality of source labels.
    v=np.array([[0.,0.,.2],[1.,0.,.2],[1.,1.,.2],[0.,1.,.2]])
    faces=np.array([[0,1,2],[0,2,3]])
    d=materialize_cut_domain(v,faces,[(0,2)])
    uv=tuple(c.vertices[:,:2] for c in d.charts)
    a=welded_cut_incidence(d,uv,weld=False)
    split=np.concatenate([c.vertices for c in d.charts])
    with pytest.raises(ValueError,match="clearance"):
        MovingSurfaceContact(split,a["faces"],body,f,clearance_m=.1,
            trust_radius_m=.2,require_outside_closed=False)
    m=MovingSurfaceContact(split,a["faces"],body,f,clearance_m=.1,
        trust_radius_m=.2,require_outside_closed=False,seam_node_pairs=a["seam_node_pairs"])
    assert m.node_count==6 and m.feasible(split)
    assert m.validate_transition(split,split)["clear"]
    assert not swept_mesh_clearance(split,split,a["faces"],body,body,f,clearance_m=.1)["clear"]
    # Closed body still refuses interior initial connected component.
    tetra=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    tf=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
    inside=np.array([[.1,.1,.1],[.2,.1,.1],[.1,.2,.1]])
    with pytest.raises(ValueError,match="outside"):
        MovingSurfaceContact(inside,f,tetra,tf,clearance_m=.01,trust_radius_m=.05)


def test_coupled_trust_contact_and_finite_initializer_on_actual_cut():
    v=np.array([[0.,0.,.2],[1.,0.,.2],[1.,1.,.2],[0.,1.,.2]])
    f=np.array([[0,1,2],[0,2,3]])
    body=np.array([[-2.,-2.,0.],[4.,-2.,0.],[-2.,4.,0.]])
    d=materialize_cut_domain(v,f,[(0,2)])
    uv=tuple(c.vertices[:,:2] for c in d.charts)
    a=welded_cut_incidence(d,uv,weld=False)
    x=np.concatenate([c.vertices for c in d.charts])
    free=np.zeros_like(x,dtype=bool)
    free[:,2]=True
    load=np.zeros_like(x)
    load[:,2]=-.1
    law=MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)
    out=solve_coupled_cut(d,uv,x,[law]*2,[1.]*2,load,free,
        {0:300.,3:310.},np.zeros(6),[1,2,4,5],
        stitch_stiffness_n_per_m=5.,seam_conductance_w_per_k=2.,
        body_surface=(body,np.array([[0,1,2]])),
        surface_policy={"backend":"trust","clearance_m":.1,"trust_radius_m":.2,
                        "require_outside_closed":False},
        refinement_policy={"displacements_m":[[0.,0.,-.1]],
                           "temperature_offsets_k":[0.],"thermal_scale_j_per_wk":.01},
        metric_damping_n_per_m=.05)
    assert out["converged"]
    assert out["finite_refinement"]["initializer_used"]
    np.testing.assert_allclose(out["xyz_m"][:,2],.1,atol=1e-9)
    assert out["mechanical"]["balance"]["max_free_component_n"]<1e-7
    assert np.max(abs(out["thermal"]["free_residual_w"]))<1e-8

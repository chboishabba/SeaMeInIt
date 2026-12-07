import numpy as np
import pytest

from smii.garment.cut_domain import (
    materialize_cut_domain, incidence, exact_cut_family, select_cut_domain,
)
from smii.garment.joint_metric import MembraneLaw, metric_response, planar_embedding, evaluate_domain
from smii.garment.jacquard_material import WeavePatch


def annulus():
    outer = np.array([[-2,-2,0],[2,-2,0],[2,2,0],[-2,2,0]],dtype=float)
    inner = outer/2
    faces = []
    for i in range(4):
        j=(i+1)%4
        faces.extend([(i,j,j+4),(i,j+4,i+4)])
    return np.vstack([outer,inner]), np.asarray(faces)


def test_nonseparating_cut_materializes_two_sides_without_extra_panel():
    v,f=annulus()
    a=materialize_cut_domain(v,f,())
    assert len(a.charts)==1
    assert a.charts[0].euler==0
    assert len(a.charts[0].boundary_cycles)==2
    assert not a.charts[0].is_disk
    b=materialize_cut_domain(v,f,[(0,4)])
    assert len(b.charts)==1
    chart=b.charts[0]
    assert chart.is_disk and len(chart.vertices)==10
    np.testing.assert_array_equal(chart.source_vertex_ids[chart.faces],f)
    left,right=b.seam_pairs[(0,4)]
    assert left[0]==right[0]==0
    assert set(left[1:3]).isdisjoint(right[1:3])


def test_disconnected_vertex_link_refused():
    v=np.zeros((5,3))
    f=np.array([[0,1,2],[0,3,4]])
    with pytest.raises(ValueError, match="oriented triangle manifold"):
        materialize_cut_domain(v,f,())


def test_variable_cardinality_whole_domain_refuses_forbidden_best():
    v,f=annulus()
    candidates=list(exact_cut_family([(0,4),(1,5)]))
    assert len(candidates)==4
    assert () in candidates
    best, evaluated=select_cut_domain(v,f,candidates,[(0,4)],lambda d: float(len(d.seam_pairs)))
    assert best[0][1]==((1,5),)
    assert any(reason=="prohibited_footprint" for _,_,reason in evaluated)


def law(angle=0):
    return MembraneLaw(4.,1.,2.,0.,(.5,.5),(3.,3.),.99,angle)


def test_equal_area_does_not_imply_equal_anisotropic_energy():
    uv=np.array([[0.,0.],[1.,0.],[0.,1.]])
    faces=np.array([[0,1,2]])
    p=np.array([[0.,0.,0.],[2.,0.,0.],[0.,.5,0.]])
    a=metric_response(uv,faces,p,law())
    b=metric_response(uv,faces,p,law(np.pi/2))
    assert np.prod(a["stretch"][0])==pytest.approx(1.)
    assert a["energy_j"][0]>b["energy_j"][0]
    np.testing.assert_allclose(a["stretch"],[[2.,.5]])


def test_embedding_requires_global_nonoverlap():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    chart=materialize_cut_domain(v,f,()).charts[0]
    assert planar_embedding(chart,chart.vertices[:,:2])
    uv=chart.vertices[:,:2].copy()
    uv[3]=uv[1]
    assert not planar_embedding(chart,uv)


def test_planar_domain_movement_energy_and_zero_weight_hard_guard():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    domain=materialize_cut_domain(v,f,())
    policy=dict(seam_weight_j_per_m=1.,max_relative_seam_mismatch=.01)
    result=evaluate_domain(domain,[v],[1.],lambda *_: law(),**policy)
    assert result is not None
    assert result["score_j"]==pytest.approx(0.,abs=1e-10)
    assert evaluate_domain(domain,[v,4*v],[1.,0.],lambda *_: law(),**policy) is None


def weave(mask):
    c=np.asarray(mask,dtype=bool)
    m,n=c.shape
    weights=np.broadcast_to([1/3,1/3,1/3],(m,n,3))
    return WeavePatch(c,np.zeros((m,n),dtype=int),weights,
        np.full(n,1.),np.full(m,1.),
        np.full(n,.001),np.full(m,.001),1.,1.,1.)


def test_equal_crossing_count_density_different_order():
    a=weave([[1],[1],[0],[0]])
    b=weave([[1],[0],[1],[0]])
    x,y=a.topology_observables(),b.topology_observables()
    assert x["warp_over_fraction"]==y["warp_over_fraction"]==.5
    assert x["areal_density_kg_m2"]==y["areal_density_kg_m2"]==pytest.approx(.005)
    assert x["warp_transition_counts"].tolist()==[1]
    assert y["warp_transition_counts"].tolist()==[3]
    assert a.evaluate(lambda patch,*_: patch.schedule,None,None)!=b.schedule
    with pytest.raises(ValueError,match="outside selected chart"):
        a.check_chart([1])


def test_positive_triangle_orientation_alone_is_not_embedding():
    angle=np.arange(5)*2*np.pi/5
    outer=np.column_stack((np.cos(angle),np.sin(angle),np.zeros(5)))
    v=np.vstack((np.zeros((1,3)),outer))
    faces=np.array([(0,i+1,(i+1)%5+1) for i in range(5)])
    chart=materialize_cut_domain(v,faces,()).charts[0]
    # Reorder the outer positions into a twice-winding star, all local
    # triangle determinants still positive.
    source_uv=np.vstack((np.zeros((1,2)),outer[[0,2,4,1,3],:2]))
    uv=source_uv[chart.source_vertex_ids]
    coords=uv[chart.faces]
    a,b=coords[:,1]-coords[:,0],coords[:,2]-coords[:,0]
    assert np.all(a[:,0]*b[:,1]-a[:,1]*b[:,0]>0)
    assert not planar_embedding(chart,uv)


def test_weave_grid_binds_actual_cut_chart():
    from smii.garment.jacquard_material import bind_weave_rectangle, verify_bound_chart
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    chart=materialize_cut_domain(v,f,()).charts[0]
    uv=chart.vertices[:,:2]
    patch=bind_weave_rectangle(chart,uv,np.array([[True,False],[False,True]]),
        origin_m=(.25,.25),width_m=.5,length_m=.5,grain_angle_rad=0.,
        warp_lengths_m=np.ones(2)*.5,weft_lengths_m=np.ones(2)*.5,
        warp_linear_density_kg_m=np.ones(2)*.001,
        weft_linear_density_kg_m=np.ones(2)*.001)
    assert verify_bound_chart(patch,chart,uv)
    assert patch.density_kg_m2==pytest.approx(.008)
    with pytest.raises(ValueError,match="not bound"):
        verify_bound_chart(patch,chart,uv+1.)


def test_existing_pattern_model_accepts_derived_cut_candidate():
    from smii.garment.full_suit_partition import FullSuitPartitioner
    from smii.garment.pattern_model import FullSuitPattern
    v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    pattern, result=FullSuitPartitioner().partition_from_cut_candidates(
        v,f,[v],[1.],[()],[],lambda *_: law(),
        seam_weight_j_per_m=1.,max_relative_seam_mismatch=.01)
    assert pattern is not None and result["promotion"]==0
    assert len(pattern.charts)==1 and not pattern.seams
    restored=FullSuitPattern.from_dict(pattern.to_dict())
    np.testing.assert_array_equal(restored.charts[0].source_face_ids,[0])


def test_variable_weave_density_and_tension_bound_to_chart():
    from smii.garment.spatial_weave import SpatialWeaveControl
    from smii.garment.jacquard_material import bind_weave_rectangle, verify_bound_chart
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    chart=materialize_cut_domain(v,f,()).charts[0]
    uv=chart.vertices[:,:2]
    control=SpatialWeaveControl([.1,.4],[.2,.3],
        warp_feed_tension_n=[[1.,2.],[1.,2.]], weft_feed_tension_n=[3.,4.],
        warp_relaxed_tension_n=[[.1,.2],[.3,.4]])
    patch=bind_weave_rectangle(chart,uv,np.array([[True,False],[False,True]]),
        origin_m=(.25,.25),width_m=.5,length_m=.5,grain_angle_rad=0.,
        warp_lengths_m=np.ones(2)*.5,weft_lengths_m=np.ones(2)*.5,
        warp_linear_density_kg_m=np.ones(2)*.001,
        weft_linear_density_kg_m=np.ones(2)*.001,spatial_control=control)
    assert verify_bound_chart(patch,chart,uv)
    np.testing.assert_allclose(patch.crossing_uv_m,
        [[[.35,.30],[.35,.55]],[[.60,.30],[.60,.55]]])
    np.testing.assert_allclose(patch.topology_observables()["local_warp_density_per_m"],[10.,2.5])
    assert patch.spatial_control.warp_feed_tension_n[1,1]==2.
    assert patch.spatial_control.warp_relaxed_tension_n[1,1]==.4
    assert patch.spatial_control.weft_relaxed_tension_n is None
    assert patch.density_kg_m2==pytest.approx(.008)


def test_spatial_weave_rejects_nonphysical_or_incomplete_controls():
    from smii.garment.spatial_weave import SpatialWeaveControl
    with pytest.raises(ValueError,match="positive cell"):
        SpatialWeaveControl([0.,.4],[.2,.3])
    with pytest.raises(ValueError,match="force field"):
        SpatialWeaveControl([.1,.4],[.2,.3],warp_feed_tension_n=[[1.,-1.],[1.,1.]])
    with pytest.raises(ValueError,match="do not cover"):
        SpatialWeaveControl([.1,.4],[.2,.3]).check_patch(2,2,.6,.5)


def test_membrane_resultant_energy_derivative_and_objectivity():
    uv=np.array([[0.,0.],[1.,0.],[0.,1.]])
    faces=np.array([[0,1,2]])
    stretch=1.2
    def pose(s):
        return np.array([[0.,0.,0.],[s,0.,0.],[0.,1.,0.]])
    a=metric_response(uv,faces,pose(stretch),law())
    e=(stretch**2-1)/2
    assert a["second_piola_n_per_m"][0,0,0]==pytest.approx(4*e)
    assert a["current_line_force_n_per_m"][0,0,0]==pytest.approx(4*e*stretch)
    h=1e-6
    ep=metric_response(uv,faces,pose(stretch+h),law())["energy_j"][0]
    em=metric_response(uv,faces,pose(stretch-h),law())["energy_j"][0]
    assert (ep-em)/(2*h)==pytest.approx(.5*stretch*4*e,rel=1e-8)
    rot=np.array([[0.,0.,-1.],[0.,1.,0.],[1.,0.,0.]])
    b=metric_response(uv,faces,pose(stretch)@rot.T,law())
    np.testing.assert_allclose(b["energy_j"],a["energy_j"])
    np.testing.assert_allclose(b["current_line_force_n_per_m"],
        rot@a["current_line_force_n_per_m"]@rot.T)


def test_joint_design_rejects_cheaper_insufficient_response():
    from smii.garment.full_suit_partition import FullSuitPartitioner
    v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    moved=v.copy()
    moved[1,0]=1.2
    rest=lambda _,chart: chart.vertices[:,:2]
    soft=lambda *_: MembraneLaw(.1,.1,.1,0.,(.5,.5),(3.,3.),.99)
    stiff=lambda *_: law()
    family=[("soft",soft,rest),("stiff",stiff,rest)]
    def demand(cid,chart,pose_id,response):
        return pose_id==0 or np.all(response["current_line_force_n_per_m"][:,0,0]>.5)
    pattern,report=FullSuitPartitioner().partition_from_design_candidates(
        v,f,[v,moved],[1.,0.],[()],[],family,
        seam_weight_j_per_m=1.,max_relative_seam_mismatch=.01,
        response_admissible=demand)
    assert pattern is not None
    assert report["selected_material_design"]=="stiff"
    assert report["promotion"]==0 and report["demand_gate_supplied"]
    assert report["joint_comparisons"][0][1][0][2]=="evaluation_refused"
    assert report["evaluation"]["movement_face_energy_j"][0][1,0]==0.
    assert report["evaluation"]["movement_face_response"][0][1]["current_line_force_n_per_m"][0,0,0]>.5


def test_machine_envelope_refuses_float_and_unknown_tension():
    from smii.garment.spatial_weave import SpatialWeaveControl
    from smii.garment.jacquard_material import (
        bind_weave_rectangle, WeaveProcessEnvelope, check_weave_process)
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    chart=materialize_cut_domain(v,f,()).charts[0]
    uv=chart.vertices[:,:2]
    def make(mask, control):
        return bind_weave_rectangle(chart,uv,np.asarray(mask,dtype=bool),
            origin_m=(.25,.25),width_m=.5,length_m=.5,grain_angle_rad=0.,
            warp_lengths_m=np.ones(2)*.5,weft_lengths_m=np.ones(2)*.5,
            warp_linear_density_kg_m=np.ones(2)*.001,
            weft_linear_density_kg_m=np.ones(2)*.001,spatial_control=control)
    control=SpatialWeaveControl([.25,.25],[.25,.25],
        warp_feed_tension_n=np.ones((2,2)),weft_feed_tension_n=np.ones(2))
    limits=WeaveProcessEnvelope(.5,2,2,1,1,(.5,1.5),(.5,1.5))
    good=make([[1,0],[0,1]],control)
    assert check_weave_process(good,chart,uv,limits)["within_declared_envelope"]
    bad=make([[1,1],[1,1]],control)
    assert "crossing_run" in check_weave_process(bad,chart,uv,limits)["reasons"]
    unknown=make([[1,0],[0,1]],None)
    assert not check_weave_process(unknown,chart,uv,limits)["within_declared_envelope"]


def test_joint_search_consumes_actual_atlas_and_process_cost():
    from smii.garment.full_suit_partition import FullSuitPartitioner
    v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    rest=lambda _,chart: chart.vertices[:,:2]
    designs=[("a",lambda *_: law(),rest),("b",lambda *_: law(),rest),
             ("c",lambda *_: law(),rest)]
    def process(name,domain,result):
        if name=="a":
            return None
        return {"objective_cost_j":2. if name=="b" else 1.}
    pattern,report=FullSuitPartitioner().partition_from_design_candidates(
        v,f,[v],[1.],[()],[],designs,seam_weight_j_per_m=1.,
        max_relative_seam_mismatch=.01,response_admissible=lambda *_: True,
        process_evaluate=process)
    assert pattern is not None and report["selected_material_design"]=="c"
    assert report["evaluation"]["score_j"]==pytest.approx(1.)
    assert report["evaluation"]["mechanical_seam_score_j"]==pytest.approx(0.)
    assert set(report["material_atlas"])=={0}
    assert report["material_atlas"][0][1].source_corners==(0,1,2)

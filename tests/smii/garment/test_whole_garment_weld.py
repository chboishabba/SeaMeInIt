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

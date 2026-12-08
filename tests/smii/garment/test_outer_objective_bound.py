import numpy as np
import pytest
from smii.garment.cut_domain import materialize_cut_domain,select_cut_domain_result
from smii.garment.joint_metric import MembraneLaw,evaluate_domain,planar_embedding


def test_outer_seam_bound_preserves_actual_optimum_and_ties():
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    faces=np.array([[0,1,2],[0,2,3]])
    law=MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)
    calls=[]
    def evaluate(domain,ceiling=None):
        def physical(*args):
            calls.append(tuple(sorted(domain.seam_pairs)))
            return {"objective_j":0.}
        return evaluate_domain(domain,[xyz],[1.],lambda *_:law,
            seam_weight_j_per_m=1.,max_relative_seam_mismatch=.01,
            chart_geometry=lambda _,c:c.vertices[:,:2],
            assembled_evaluate=physical,score_ceiling_j=ceiling)
    candidates=[[],[(0,2)]]
    exhaustive,_=select_cut_domain_result(xyz,faces,candidates,[],evaluate)
    assert calls==[(),((0,2),)]
    calls.clear()
    bounded,compared=select_cut_domain_result(xyz,faces,candidates,[],evaluate,
        evaluate_bounded=evaluate)
    assert bounded[0]==exhaustive[0] and bounded[0][0]==0.
    assert calls==[()]
    assert compared[1][2].startswith("objective_floor:")
    # An equal floor must still be evaluated, including across materials.
    calls.clear()
    out,_=select_cut_domain_result(xyz,faces,[[(0,2)]],[],evaluate,
        evaluate_bounded=evaluate,score_ceiling_j=np.sqrt(2.))
    assert out is not None and calls==[((0,2),)]


def test_indexed_planar_referee_retains_nonincident_overlap_rejection():
    from types import SimpleNamespace
    # Two separate triangles deliberately overlap, despite a valid outer
    # declared boundary and positive local triangle orientation.
    u=np.array([[0.,0.],[2.,0.],[0.,2.],[.2,.2],[1.,.2],[.2,1.]])
    chart=SimpleNamespace(is_disk=True,vertices=np.column_stack((u,np.zeros(6))),
        faces=np.array([[0,1,2],[3,4,5]]),boundary_cycles=((0,1,2),))
    assert not planar_embedding(chart,u)
    # Ordinary actual disk materialization passes, including shared edges.
    v=np.array([(i,j,0.) for j in range(6) for i in range(6)])
    f=np.array([t for j in range(5) for i in range(5)
        for a in (6*j+i,) for t in ((a,a+1,a+7),(a,a+7,a+6))])
    d=materialize_cut_domain(v,f,[])
    c=d.charts[0]
    assert planar_embedding(c,c.vertices[:,:2])

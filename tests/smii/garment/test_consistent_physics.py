import numpy as np
import pytest
from smii.garment.consistent_physics import integrate_face_field,ConsistentSeam
from smii.garment.cut_domain import materialize_cut_domain
from smii.garment.separator_design import welded_cut_incidence,solve_thermal_separator
from test_scan_seam_calibration import seam_fit


def test_consistent_surface_load_work():
    x=np.array([[0.,0.,0.],[2.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    q=np.array([[[1.,0.,0.],[3.,0.,0.],[5.,0.,0.]]])
    force=integrate_face_field(x,f,q,3)
    np.testing.assert_allclose(force[:,0],[10/12,12/12,14/12])
    assert force.sum()==pytest.approx(3.)
    u=np.array([2.,-1.,4.])
    M=(np.eye(3)+np.ones((3,3)))/12
    assert force[:,0]@u==pytest.approx(q[0,:,0]@M@u)


def test_consistent_seam_nonuniform_subdivision():
    fit=seam_fit()
    for n in (2,3,5):
        v=np.array([(i,j/(n-1),0.) for j in range(n) for i in range(3)])
        f=np.array([t for j in range(n-1) for i in range(2) for a in (3*j+i,)
                    for t in ((a,a+1,a+4),(a,a+4,a+3))])
        d=materialize_cut_domain(v,f,[(3*j+1,3*j+4) for j in range(n-1)])
        uv=tuple(c.vertices[:,:2] for c in d.charts)
        a=welded_cut_incidence(d,uv,weld=False)
        seam=ConsistentSeam.bind(d,uv,a,fit)
        x=np.concatenate([c.vertices for c in d.charts])
        m=a["chart_to_assembly"][1]
        x[m,2]=.01*x[m,1]
        E,F=seam.response(x)
        assert E==pytest.approx(1/30)
        np.testing.assert_allclose(F.sum(axis=0),0.,atol=1e-12)
        np.testing.assert_allclose(-F.ravel(),seam.mechanical_metric()@x.ravel(),atol=1e-12)
        t=np.full(len(x),300.); t[m]+=10*x[m,1]
        assert np.sum(seam.length_m*(seam.jump@t)**2)==pytest.approx(100/3)
        np.testing.assert_allclose(seam.thermal_matrix()@np.ones(len(t)),0.,atol=1e-12)


def test_implicit_storage_dense_sparse_and_balance():
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    kw=dict(capacity_j_per_k=np.array([1.,2.,3.]),
            previous_temperature_k=np.array([300.,300.,300.]),dt_s=.5)
    dense=solve_thermal_separator(x,f,[1.],{0:300.,1:300.},[0.,0.,4.],[2],backend="dense",**kw)
    sparse=solve_thermal_separator(x,f,[1.],{0:300.,1:300.},[0.,0.,4.],[2],backend="sparse",**kw)
    np.testing.assert_allclose(dense["temperature_k"],sparse["temperature_k"],atol=1e-12)
    assert dense["temperature_k"][2]==pytest.approx(300+4/6.5)
    assert dense["storage_rate_w"].sum()==pytest.approx(4+dense["fixed_reaction_w"].sum())
    assert np.max(np.abs(dense["free_residual_w"]))<1e-10


def test_original_history_consistent_seam_distributed_and_transient():
    from smii.garment.history_physics import BoundHistory,history_evaluator,finite_demand_gate
    from smii.garment.joint_metric import MembraneLaw
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    d=materialize_cut_domain(v,f,[(0,2)])
    uv=tuple(c.vertices[:,:2] for c in d.charts)
    law=MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)
    free=np.zeros_like(v,dtype=bool); free[2,0]=True
    q=np.zeros((2,3,3)); q[:,:,0]=.1
    source={"applied_n":np.zeros_like(v),"free_mask":free,"heat_w":np.zeros(4),
            "fixed_k":{0:300.,1:300.,3:300.},"separator":(2,),
            "reference_traction_n_per_m2":q,"reference_heat_w_per_m2":np.ones((2,3))*2}
    field={"actual":np.full(4,330.),"reconstructed":np.full(4,330.),"absolute_error":np.zeros(4)}
    rows=tuple(BoundHistory(i,"same",float(i==0),v,source,{"cap":field}) for i in (0,3))
    policy={"seam_line_law":seam_fit(),"seam_quadrature":"consistent","metric_damping_n_per_m":.05,
        "thermal_history":{"capacity_j_per_k":np.ones(4)*2,"initial_temperature_k":np.full(4,300.),
                           "steps_s":[((0,"same"),.5),((3,"same"),.5)]}}
    evaluate=history_evaluator(rows,lambda r,o:finite_demand_gate(r,o,temperature_cap_field="cap"),
        lambda *_:[1.,1.],policy,split_load_policy="reference_area")
    report=evaluate("material",d,uv,[law]*2,[v,v],[1.,0.])
    assert report is not None
    first,last=[r["result"] for r in report["histories"]]
    for r in (first,last):
        assert r["converged"] and len(r["xyz_m"])==6
        np.testing.assert_allclose(r["assembled_applied_n"].sum(axis=0),[.1,0,0])
        assert r["assembled_heat_w"].sum()==pytest.approx(2.)
        assert r["thermal"]["storage_rate_w"].sum()==pytest.approx(2+r["thermal"]["fixed_reaction_w"].sum(),abs=1e-10)
    assert last["thermal"]["temperature_k"].max()>first["thermal"]["temperature_k"].max()
    with pytest.raises(ValueError,match="cover actual history"):
        history_evaluator(rows,lambda *_:True,lambda *_:[1.,1.],
            {**policy,"thermal_history":{**policy["thermal_history"],"steps_s":[((0,"same"),.5)]}},
            split_load_policy="reference_area")

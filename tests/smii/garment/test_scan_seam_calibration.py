import numpy as np
import pytest
from dataclasses import replace
from smii.pipelines.addressed_scan import ScanObservation,fit_addressed_scan
from smii.meshing.registered_body_transport import OrderedBodyTransport
from smii.garment.seam_calibration import SeamCoupon,calibrate_seam_line,seam_tributary_lengths
from smii.garment.cut_domain import materialize_cut_domain
from smii.garment.separator_design import welded_cut_incidence
from smii.garment.shell_energy import StitchSprings


def test_partial_addressed_scan_and_native_motion():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    x=v.copy(); x[:3,2]=.02
    a=ScanObservation("train",np.zeros(3,dtype=int),np.eye(3),x[:3],np.full(3,1e-5))
    b=replace(a,capture_id="holdout")
    policy=dict(provenance="synthetic addressed scan",max_displacement_m=.03,
                min_stretch=.9,max_stretch=1.1,ridge_weight=.1,smooth_weight=.1)
    r=fit_addressed_scan(v,f,[a],[b],**policy)
    np.testing.assert_allclose(r["vertices_m"],x,atol=1e-9)
    np.testing.assert_array_equal(r["unobserved_vertex_ids"],[3])
    assert np.max(r["holdout_error_m"])<1e-9
    with pytest.raises(ValueError,match="independent"):
        fit_addressed_scan(v,f,[a],[a],**policy)
    with pytest.raises(ValueError,match="residual"):
        fit_addressed_scan(v,f,[a],[replace(b,points_m=b.points_m+.1)],**policy)
    reg=OrderedBodyTransport.bind(v,f,r["vertices_m"],provenance="declared identity",
        max_offset_m=.03,max_pose_offset_m=.03,min_stretch=.8,max_stretch=1.2)
    np.testing.assert_allclose(reg.pose(v+[0.,0.,.4]),r["vertices_m"]+[0.,0.,.4],atol=1e-12)
    np.testing.assert_allclose(reg.proxy(np.arange(4.)),np.arange(4.))
    with pytest.raises(ValueError,match="source changed"):
        reg.validate_native(v,f[::-1])


def seam_fit():
    a=SeamCoupon("train","1",.1,.01,2.,.001,10.,.5,.001)
    b=SeamCoupon("holdout","2",.2,.005,2.,.001,5.,.5,.001)
    return calibrate_seam_line([a],[b],material_lot="synthetic",seam_process="overlock",scope="synthetic")


def test_seam_length_refinement_and_holdout():
    fit=seam_fit()
    assert fit.stiffness_n_per_m2==pytest.approx(2000.)
    assert fit.conductance_w_per_mk==pytest.approx(.5)
    a=SeamCoupon("train","1",.1,.01,2.,.001,10.,.5,.001)
    b=SeamCoupon("holdout","2",.2,.005,3.,.001,5.,.5,.001)
    with pytest.raises(ValueError,match="holdout"):
        calibrate_seam_line([a],[b],material_lot="synthetic",seam_process="overlock",scope="synthetic")
    for n in (2,3,5):
        v=np.array([(i,j/(n-1),0.) for j in range(n) for i in range(3)])
        f=np.array([t for j in range(n-1) for i in range(2) for a in (3*j+i,)
                    for t in ((a,a+1,a+4),(a,a+4,a+3))])
        cuts=[(3*j+1,3*j+4) for j in range(n-1)]
        d=materialize_cut_domain(v,f,cuts)
        uv=tuple(c.vertices[:,:2] for c in d.charts)
        a=welded_cut_incidence(d,uv,weld=False)
        lengths=seam_tributary_lengths(d,uv,a)
        assert len(lengths)==n and lengths.sum()==pytest.approx(1.)
        k,h=fit.coefficients(d,uv,a)
        x=np.concatenate([c.vertices for c in d.charts])
        x[a["chart_to_assembly"][1],2]+=.01
        E,F=StitchSprings.bind(a["seam_node_pairs"],k).response(x)
        assert E==pytest.approx(.1)
        np.testing.assert_allclose(F.sum(axis=0),0.,atol=1e-12)
        assert h.sum()==pytest.approx(.5)


def test_measured_seam_original_history():
    from smii.garment.history_physics import BoundHistory,history_evaluator,finite_demand_gate
    from smii.garment.joint_metric import MembraneLaw
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    d=materialize_cut_domain(v,f,[(0,2)])
    uv=tuple(c.vertices[:,:2] for c in d.charts)
    law=MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)
    free=np.zeros_like(v,dtype=bool); free[2,0]=True
    load=np.zeros_like(v); load[2,0]=.1
    source={"applied_n":load,"free_mask":free,"heat_w":np.zeros(4),
            "fixed_k":{0:300.,1:310.,3:300.},"separator":(2,)}
    field={"actual":np.full(4,330.),"reconstructed":np.full(4,330.),"absolute_error":np.zeros(4)}
    rows=tuple(BoundHistory(i,"same",float(1-i),v,source,{"cap":field}) for i in range(2))
    fit=seam_fit()
    evaluate=history_evaluator(rows,lambda r,o:finite_demand_gate(r,o,temperature_cap_field="cap"),
        lambda *_:[1.,1.],{"seam_line_law":fit,"metric_damping_n_per_m":.05},
        split_load_policy="reference_area")
    report=evaluate("material",d,uv,[law]*2,[v,v],[1.,0.])
    assert report is not None and report["seam_calibration"]==fit.evidence
    assert [r["ordinal"] for r in report["histories"]]==[0,1]
    for r in report["histories"]:
        result=r["result"]
        assert result["converged"] and len(result["xyz_m"])==6
        assert result["mechanical"]["balance"]["max_free_component_n"]<=1e-7
        assert np.max(np.abs(result["thermal"]["free_residual_w"]))<=1e-8

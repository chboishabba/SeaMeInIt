import numpy as np
import pytest
from dataclasses import replace
from itertools import product
from smii.garment.joint_metric import MembraneLaw,metric_response
from smii.garment.material_calibration import CouponObservation,calibrate_membrane

LAW=MembraneLaw(120.,80.,30.,20.,(.7,.7),(1.4,1.4),.6)
POLICY=dict(material_lot="synthetic",measurement_provenance="generated force control",
            scope="synthetic",min_stretch=LAW.min_stretch,max_stretch=LAW.max_stretch,
            max_abs_cosine=LAW.max_abs_cosine)


def coupon(e,i,specimen,noise=0.):
    uv=np.array([[0.,0.],[.1,0.],[.1,.1],[0.,.1]])
    f=np.array([[0,1,2],[0,2,3]])
    a=.27
    R=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    F=np.linalg.cholesky(np.array([[1+2*e[0],e[2]],[e[2],1+2*e[1]]])).T@R.T
    xyz=np.column_stack((uv@F.T,np.zeros(4)))
    m=metric_response(uv,f,xyz,replace(LAW,grain_angle_rad=a))
    force=np.zeros_like(xyz)
    np.add.at(force,f.ravel(),-m["internal_corner_force_n"].reshape(-1,3))
    W=np.eye(12).reshape(12,4,3)
    return CouponObservation(specimen,str(i),uv,f,xyz,W,force.ravel()+noise,
                             np.full(12,.001),a)


def family():
    train=[coupon(e,i,"train") for i,e in enumerate(product((-.08,.12),(-.08,.12),(-.12,.12)))]
    test=[coupon((.02,.03,.04),99,"holdout")]
    return train,test


def test_force_inverse_independent_holdout_and_conditional_box():
    a,b=family()
    fit=calibrate_membrane(a,b,**POLICY)
    np.testing.assert_allclose([fit.law.warp,fit.law.weft,fit.law.shear,fit.law.coupling],
                               [120,80,30,20],atol=1e-10)
    assert fit.evidence["max_holdout_residual_n"]<1e-12
    assert all(0<v<1 for v in fit.coefficient_error_n_per_m)
    assert len(fit.evidence["training_evidence"][0]["sha256"])==64
    assert fit.check_response({"stretch":np.ones((1,2)),"cosine":np.zeros(1)})
    assert not fit.check_response({"stretch":np.array([[1.3,1.]]),"cosine":np.zeros(1)})
    rng=np.random.default_rng(5)
    noisy=[replace(r,force_n=r.force_n+rng.uniform(-.0001,.0001,len(r.force_n))) for r in a]
    n=calibrate_membrane(noisy,b,**POLICY)
    assert np.all(np.abs(np.array(n.evidence["coefficients_n_per_m"])-[120,80,30,20])
                  <=n.coefficient_error_n_per_m)


def test_rank_independence_and_failed_holdout():
    a,b=family()
    with pytest.raises(ValueError,match="independent"):
        calibrate_membrane(a,[replace(b[0],specimen_id="train")],**POLICY)
    with pytest.raises(ValueError,match="unidentifiable"):
        calibrate_membrane([coupon((.1,0.,0.),1,"train")],b,**POLICY)
    with pytest.raises(ValueError,match="residual"):
        calibrate_membrane(a,[replace(b[0],force_n=b[0].force_n+.1)],**POLICY)
    with pytest.raises(ValueError,match="positive constitutive box"):
        calibrate_membrane([replace(r,absolute_error_n=np.ones(12)*10) for r in a],b,**POLICY)


def test_public_design_consumes_measured_law_and_guard(tmp_path):
    from test_public_native_acceptance import build_case
    from smii.garment.full_suit_partition import FullSuitPartitioner,export_selected_pattern
    import json
    a,b=family()
    fit=calibrate_membrane(a,b,**POLICY)
    case=build_case(tmp_path)
    case.pop("scope")
    case["designs"]=[(name,fit.law_for_chart,geometry) for name,_,geometry in case["designs"]]
    case["calibrated_materials"]={name:fit for name,_,_ in case["designs"]}
    pattern,report=FullSuitPartitioner().partition_from_native_history(**case)
    assert pattern is not None
    evidence=report["evaluation"]["process_evaluation"]["material_calibration"]
    assert evidence==fit.evidence
    output=export_selected_pattern(pattern,report,tmp_path/"calibrated")
    assert json.loads(output["manifest"].read_text())["material_calibration"]==evidence


def thermal_coupon(i,specimen,temperature,k=.3):
    from smii.garment.material_calibration import ThermalCouponObservation
    from smii.garment.separator_design import thermal_face_matrix
    xyz=np.array([[0.,0.,0.],[.1,0.,0.],[.1,.1,0.],[0.,.1,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    t=np.array(temperature,dtype=float)
    q=np.zeros(4)
    for face in f:
        np.add.at(q,face,thermal_face_matrix(xyz[face],k)@(t[face]-t[face[0]]))
    # Net measured heat at the opposite edge clamps, not nodal sensors.
    W=np.array([[1.,0.,0.,1.],[0.,1.,1.,0.]])
    return ThermalCouponObservation(specimen,str(i),xyz,f,t,W,W@q,np.full(2,.001))


def test_sheet_interval_and_holdout():
    from smii.garment.material_calibration import calibrate_sheet
    policy={k:POLICY[k] for k in ("material_lot","measurement_provenance","scope")}
    a=[thermal_coupon(1,"train",[290,320,320,290]),thermal_coupon(2,"train",[320,290,290,320])]
    b=[thermal_coupon(3,"holdout",[300,310,310,300])]
    fit=calibrate_sheet(a,b,**policy)
    assert fit.conductance_w_per_k==pytest.approx(.3)
    lo,hi=fit.interval_w_per_k
    assert lo<.3<hi and hi-lo<.0001
    assert fit.evidence["max_holdout_residual_w"]<1e-12
    with pytest.raises(ValueError,match="holdout"):
        calibrate_sheet(a,[thermal_coupon(3,"holdout",[300,310,310,300],k=.4)],**policy)
    with pytest.raises(ValueError,match="interval"):
        calibrate_sheet([thermal_coupon(4,"train",[300]*4)],b,**policy)


def test_joint_coupon_public_export(tmp_path):
    from test_public_native_acceptance import build_case
    from smii.garment.full_suit_partition import FullSuitPartitioner,export_selected_pattern
    from smii.garment.material_calibration import calibrate_sheet
    import json
    a,b=family()
    m=calibrate_membrane(a,b,**POLICY)
    s=calibrate_sheet([thermal_coupon(1,"train",[280,340,340,280])],
        [thermal_coupon(2,"holdout",[300,310,310,300])],
        **{k:POLICY[k] for k in ("material_lot","measurement_provenance","scope")})
    case=build_case(tmp_path)
    case.pop("scope")
    case["designs"]=[(name,m.law_for_chart,geometry) for name,_,geometry in case["designs"]]
    case["calibrated_materials"]={name:m for name,_,_ in case["designs"]}
    case["calibrated_sheets"]={name:s for name,_,_ in case["designs"]}
    case["conductance_for_design"]=s.conductance_for_design
    pattern,report=FullSuitPartitioner().partition_from_native_history(**case)
    assert pattern is not None
    p=report["evaluation"]["process_evaluation"]
    assert p["material_calibration"]==m.evidence and p["thermal_calibration"]==s.evidence
    output=export_selected_pattern(pattern,report,tmp_path/"joint_calibrated")
    manifest=json.loads(output["manifest"].read_text())
    assert manifest["material_calibration"]==m.evidence and manifest["thermal_calibration"]==s.evidence

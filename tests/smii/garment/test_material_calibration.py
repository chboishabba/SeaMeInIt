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

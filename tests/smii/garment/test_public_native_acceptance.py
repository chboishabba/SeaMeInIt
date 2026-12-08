"""Public native->selected export integration and bounded runner controls."""
import json
from pathlib import Path
import numpy as np
import pytest


def build_case(work_dir):
    """Explicit synthetic calibration fixture, never a personal asset."""
    from smii.rom.native_history import write_native_history
    from smii.rom.basis import KernelBasis,KernelProjector
    from smii.rom.gates import RomGate,CouplingRule
    from smii.meshing.body_cloth_map import BodyClothMap
    from smii.meshing.common_refinement import build_common_refinement
    from smii.garment.joint_metric import MembraneLaw
    from smii.garment.history_physics import finite_demand_gate
    b=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    c=np.array([[0.,0.,.1],[1.,0.,.1],[0.,1.,.1],[.3,.3,.1]])
    cf=np.array([[0,1,3],[1,2,3],[2,0,3]])
    correspondence=BodyClothMap.bind(b,f,c,np.zeros(4,dtype=int),
        np.array([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[.4,.3,.3]]),
        np.tile([0.,0.,.1],(4,1)),tolerance_m=1e-12)
    overlay=build_common_refinement(b[:,:2],f,c[:,:2],cf,chart_id="explicit_fixture",backend="sparse")
    rows=[{"pose_id":"same","weight":float(i==0),"vertices":b+[0.,0.,.1*i],
           "field":np.full(3,i,dtype=float),"metadata":{"source_ordinal":i}}
          for i in (0,2,3)]
    native=[{"ordinal":1,"pose_id":"native_rejected","reason":"sampler_legality_filter","score":1.}]
    archive=write_native_history(Path(work_dir)/"native.npz",b,f,rows,native,
        total_samples=4,provenance={"fixture":"synthetic_public_acceptance"})
    projector=KernelProjector(KernelBasis.from_arrays(np.eye(3),vertices=b))
    def bc(key,body,cloth,demand):
        free=np.zeros((4,3),dtype=bool)
        free[3,0]=True
        load=np.zeros((4,3))
        load[3,0]=.01
        return {"provenance":"synthetic prescribed load and thermal anchors","applied_n":load,
            "free_mask":free,"fixed_k":{0:300.,1:310.,2:300.},"heat_w":np.zeros(4),"separator":[3]}
    law=MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)
    def process(name,domain,result):
        # Explicit synthetic process cost, not a machine qualification.
        return {"objective_cost_j":0. if name=="a" else 1.}
    return dict(scope="synthetic",archive=archive,projector=projector,cloth_vertices=c,
        cloth_faces=cf,correspondence=correspondence,required_fields=("cap",),
        demand_provider=lambda key,pose,proxy:{"cap":np.full(3,330.)},
        observations_provider=lambda key,pose:{"block":key[0]==2},
        gate=RomGate([CouplingRule("block","synthetic PDA block",threshold=.5)]),
        boundary_conditions=bc,cuts=[[],[(0,3),(1,3),(2,3)]],forbidden_edges=[],
        designs=[(name,lambda *_:law,lambda _,chart:chart.vertices[:,:2]) for name in ("b","a")],
        reference_tolerance_m=1e-12,common_refinement=overlay,
        history_gate=lambda r,o:finite_demand_gate(r,o,temperature_cap_field="cap"),
        seam_weight_j_per_m=1.,max_relative_seam_mismatch=.01,
        process_evaluate=process,conductance_for_design=lambda *_:[1.]*3,
        solver_policy={"metric_damping_n_per_m":.05,"surface_policy":{
            "backend":"trust","clearance_m":.05,"trust_radius_m":.02,"require_outside_closed":False}},
        manufacturing_policy={"fabric_cost_j_per_m2":.01,"opening_allowance_mm":4.,
            "fabric_width_mm":1500.,"clearance_mm":5.,"notch_depth_mm":2.,
            "allowed_rotations_deg":(0,180),"sheet_warp_angle_rad":0.,"grain_tolerance_rad":1e-10})


def test_public_native_to_pattern_and_export(tmp_path):
    from smii.garment.full_suit_partition import FullSuitPartitioner,export_selected_pattern
    case=build_case(tmp_path)
    case.pop("scope")
    pattern,report=FullSuitPartitioner().partition_from_native_history(**case)
    assert pattern is not None
    assert report["selected_material_design"]=="a" and report["selected_cut"]==()
    assert report["original_total_samples"]==4
    assert [r[0] for r in report["original_rejected_movements"]]==[1,2]
    assert len(report["material_atlas"])==3
    paths=export_selected_pattern(pattern,report,tmp_path/"direct")
    with np.load(paths["assembly"],allow_pickle=False) as out:
        np.testing.assert_array_equal(out["ordinal"],[0,3])
        np.testing.assert_array_equal(out["weight"],[1.,0.])
        assert out["xyz_m"].shape==(2,4,3)
    assert json.loads(paths["manifest"].read_text())["assembly_history_count"]==2


def test_bounded_public_acceptance(tmp_path):
    from smii.pipelines.native_acceptance import run_bounded
    target=tmp_path/"bounded"
    assert run_bounded(Path(__file__),target,timeout_s=90)==0
    out=json.loads((target/"checkpoint.json").read_text())
    assert out["phase"]=="complete" and out["scope"]=="synthetic"
    assert out["zero_weight_count"]==1 and out["history_count"]==2
    assert out["max_force_residual_n"]<=1e-7 and out["max_heat_residual_w"]<=1e-8
    assert (target/"selected"/"pattern.dxf").is_file()


def test_bounded_runner_timeout_and_no_overwrite(tmp_path):
    from smii.pipelines.native_acceptance import run_bounded
    case=tmp_path/"slow.py"
    case.write_text("import time\ndef build_case(root):\n    time.sleep(30)\n")
    target=tmp_path/"timeout"
    assert run_bounded(case,target,timeout_s=1)==124
    data=json.loads((target/"checkpoint.json").read_text())
    assert data["phase"]=="timeout" and data["last_checkpoint"]["phase"] in ("start","load_case")
    assert not (target/"selected").exists()
    with pytest.raises(FileExistsError):
        run_bounded(case,target,timeout_s=1)


def test_personal_scope_cannot_skip_original_body_authorization(tmp_path):
    from smii.pipelines.native_acceptance import run_bounded
    case=tmp_path/"personal.py"
    case.write_text("def build_case(root):\n    return {'scope':'personal_asset'}\n")
    target=tmp_path/"personal"
    assert run_bounded(case,target,timeout_s=90)==1
    data=json.loads((target/"checkpoint.json").read_text())
    assert data["phase"]=="error" and "original authorized body" in data["message"]
    assert not (target/"selected").exists()


def test_original_body_gate_binds_actual_native_order_and_bytes(tmp_path):
    from smii.meshing.body_carrier_v2_builder import build_body_carrier_receipt_v2
    from smii.pipelines.native_acceptance import authorize_native_body
    from hashlib import sha256
    b=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    f=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
    mesh=tmp_path/"body.npz"
    np.savez(mesh,vertices=b,faces=f)
    digest=sha256(mesh.read_bytes()).hexdigest()
    topo={"vertex_count":4,"face_count":4}
    policy=dict(source_hash="a"*64,raw_reprojection_hash="b"*64,
        refined_pre_repair_hash="c"*64,repaired_export_hash=digest,
        refinement_receipt_hash="d"*64,refinement_decision="abstain",
        raw_topology=topo,refined_pre_repair_topology=topo,final_export_topology=topo,
        topology_label="synthetic_tetra",final_geometry_finite=True,final_topology_valid=True,
        final_landmark_residuals={},final_skull_rigidity_residual=.1,
        body_fit_confidence=.9,trust_level="high",severity="pass")
    receipt=build_body_carrier_receipt_v2(**policy).to_json(tmp_path/"receipt.json")
    native={"neutral_vertices":b,"native_faces":f}
    assert authorize_native_body(native,mesh,receipt)["authorized_body_sha256"]==digest
    with pytest.raises(ValueError,match="registered material transport"):
        authorize_native_body({**native,"native_faces":f[::-1]},mesh,receipt)
    refused=build_body_carrier_receipt_v2(**{**policy,"trust_level":"low"}).to_json(tmp_path/"low.json")
    with pytest.raises(ValueError,match="authorization refused"):
        authorize_native_body(native,mesh,refused)
    np.savez(mesh,vertices=b+.1,faces=f)
    with pytest.raises(ValueError,match="bytes changed"):
        authorize_native_body(native,mesh,receipt)

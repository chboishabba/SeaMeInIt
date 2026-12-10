"""Bounded acceptance runner for the original native-to-production path.

A trusted local case factory supplies the actual native archive, anatomy,
basis, demand, material and process producers. It must not synthesize
calibration for a personal asset. This runner does not download SMPL-X,
choose morphology, or convert proxies into physical loads.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback


def _checkpoint(root,phase,**details):
    data={"schema":"smii.native_acceptance.v1","phase":phase,"promotion":0,**details}
    tmp=root/".checkpoint.tmp"
    with tmp.open("w",encoding="utf-8") as stream:
        json.dump(data,stream,allow_nan=False,indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp,root/"checkpoint.json")


def _file_hash(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def authorize_native_body(native,body_path,receipt_path,registered_transport=None):
    """Use existing final-export authorization, then exact native readback.

    The sampler-native topology can differ from the repaired personal body.
    Nearest-neighbour proxy remap cannot authorize physical ROM on that
    body. A supplied registered transport must reopen the authorized
    final geometry; without one the native ordered geometry must match.
    """
    import numpy as np
    from smii.meshing.body_carrier_v2_io import load_body_carrier_receipt_v2
    from smii.meshing.body_carrier_v2_builder import can_consume_body_receipt_v2
    from smii.meshing.body_carrier_v2_policy import decide_body_authorization
    receipt_digest=_file_hash(receipt_path)
    receipt=load_body_carrier_receipt_v2(receipt_path)
    decision,blockers=decide_body_authorization(
        trust_level=receipt.trust_level,severity=receipt.severity,
        confidence=receipt.body_fit_confidence,skull_residual=receipt.final_skull_rigidity_residual,
        geometry_finite=receipt.final_geometry_finite,topology_valid=receipt.final_topology_valid,
        confidence_threshold=receipt.confidence_threshold,skull_threshold=receipt.skull_residual_threshold)
    if (decision!="promote" or blockers or not can_consume_body_receipt_v2(receipt,"manufacturing_export")):
        raise ValueError("original body authorization refused native production")
    digest=_file_hash(body_path)
    if digest!=receipt.repaired_export_hash:
        raise ValueError("authorized body bytes changed")
    with np.load(body_path,allow_pickle=False) as data:
        vertices=data["vertices"]
        faces=data["faces"]
    v,f=native["neutral_vertices"],native["native_faces"]
    registration=None
    if registered_transport is not None:
        from smii.meshing.registered_body_transport import RegisteredBodyTransport, RegisteredBodyAtlas, OrderedBodyTransport
        if not isinstance(registered_transport,(RegisteredBodyTransport,RegisteredBodyAtlas,OrderedBodyTransport)):
            raise ValueError("expected explicit registered body transport")
        registered_transport.validate_native(v,f)
        v,f=registered_transport.target_vertices,registered_transport.target_faces
        registration=registered_transport.evidence()
    if (len(vertices)!=receipt.vertex_count or len(faces)!=receipt.face_count
            or not np.array_equal(vertices,v)
            or not np.array_equal(faces,f)):
        raise ValueError("native neutral differs from authorized body; registered material transport required")
    if _file_hash(body_path)!=digest or _file_hash(receipt_path)!=receipt_digest:
        raise ValueError("authorized body or receipt changed during readback")
    return {"authorized_body_sha256":digest,"body_receipt_sha256":receipt_digest,
            "body_authorization":"original promoted final-export body, exact ordered target geometry",
            "registered_body_transport":registration}


def _check_expected_inputs(scope, body_path, receipt_path, archive, expected):
    """Bind a reviewed trial to the existing trusted personal case."""
    if expected is None:
        return
    if len(expected) != 3:
        raise ValueError("Expected body, receipt and archive SHA256 values")
    if scope != "personal_asset":
        raise ValueError("Reviewed trial requires personal_asset scope")
    actual = (body_path, receipt_path, archive)
    for path, digest, name in zip(actual, expected, ("body", "receipt", "archive")):
        if path is None or _file_hash(path) != digest:
            raise ValueError(f"Reviewed trial {name} bytes differ from selected case")


def _worker(case_path,root,expected=None):
    phase="load_case"
    try:
        from smii.garment.full_suit_partition import FullSuitPartitioner,export_selected_pattern
        from smii.rom.native_history import read_native_history
        _checkpoint(root,phase,case_sha256=_file_hash(case_path))
        spec=importlib.util.spec_from_file_location("smii_local_acceptance_case",case_path)
        if spec is None or spec.loader is None:
            raise ValueError("case must be a trusted local Python factory")
        module=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=module
        spec.loader.exec_module(module)
        case=dict(module.build_case(root))
        scope=case.pop("scope")
        if scope not in ("synthetic","personal_asset"):
            raise ValueError("explicit synthetic or personal_asset scope required")
        config=case.pop("config",None)
        body_path=case.pop("authorized_body_path",None)
        receipt_path=case.pop("body_receipt_path",None)
        if scope=="personal_asset" and (body_path is None or receipt_path is None):
            raise ValueError("personal asset requires original authorized body and v2 receipt")
        if (body_path is None)!=(receipt_path is None):
            raise ValueError("body artifact and receipt required together")
        from smii.garment.material_calibration import CalibratedMembrane,CalibratedSheet
        if scope=="personal_asset":
            for key,kind in (("calibrated_materials",CalibratedMembrane),("calibrated_sheets",CalibratedSheet)):
                materials=case.get(key)
                if materials is not None and (not materials or any(not isinstance(m,kind) or m.evidence["scope"]!="measured_coupon" for m in materials.values())):
                    raise ValueError("personal asset cannot consume synthetic coupon calibration")
        seam=(case.get("solver_policy") or {}).get("seam_line_law")
        if scope=="personal_asset" and seam is not None:
            from smii.garment.seam_calibration import CalibratedSeamLine
            if not isinstance(seam,CalibratedSeamLine) or seam.evidence["scope"]!="measured_coupon":
                raise ValueError("personal asset cannot consume synthetic seam coupon calibration")
        archive=Path(case["archive"]).resolve(strict=True)
        case["archive"]=archive
        archive_hash=_file_hash(archive)
        _check_expected_inputs(scope, body_path, receipt_path, archive, expected)
        if case.get("manufacturing_policy") is None:
            raise ValueError("selected export requires explicit manufacturing policy")
        phase="native_readback"
        _checkpoint(root,phase,scope=scope,archive_sha256=archive_hash)
        native=read_native_history(archive)
        # Archive validation, not a claim of anatomical/clinical validity.
        authority={} if body_path is None else authorize_native_body(native,body_path,receipt_path,case.get("registered_transport"))
        if expected is not None and (authority.get("authorized_body_sha256"), authority.get("body_receipt_sha256"), archive_hash)!=tuple(expected):
            raise ValueError("Reviewed trial inputs changed before original authorization")
        if scope=="personal_asset" and native["meta"]["provenance"].get("body_file_sha256")!=authority["authorized_body_sha256"]:
            raise ValueError("native acquisition is not bound to original authorized body bytes")
        del native
        phase="whole_design"
        _checkpoint(root,phase,scope=scope,archive_sha256=archive_hash,**authority)
        pattern,report=FullSuitPartitioner(config).partition_from_native_history(**case)
        if pattern is None:
            _checkpoint(root,"refused",scope=scope,archive_sha256=archive_hash,
                        blocker=str(report.get("blocker","no admitted design")),
                        comparisons=report.get("joint_comparisons",report.get("comparisons",())))
            return 2
        if _file_hash(archive)!=archive_hash:
            raise ValueError("native archive changed during acceptance")
        registration=report.get("registered_body_transport")
        if authority and authority["registered_body_transport"]!=registration:
            raise ValueError("selected registered body lineage changed")
        if not authority and registration is not None:
            authority={"registered_body_transport":registration}
        selected=report["evaluation"]
        physical=selected["assembled_physics"]
        rows=physical["histories"]
        expected_history=[(r["ordinal"],r["pose_id"],float(r["weight"])) for r in report["admitted_history_demand"]]
        actual=[(r["ordinal"],r["pose_id"],float(r["weight"])) for r in rows]
        if actual!=expected_history or not rows or any(not r["result"]["converged"] for r in rows):
            raise ValueError("selected history roster or original equilibrium not admitted")
        if "authorized_body_sha256" in authority and (_file_hash(body_path)!=authority["authorized_body_sha256"]
                          or _file_hash(receipt_path)!=authority["body_receipt_sha256"]):
            raise ValueError("original body authorization changed during acceptance")
        phase="selected_export"
        _checkpoint(root,phase,scope=scope,archive_sha256=archive_hash,
                    selected_material=report["selected_material_design"],
                    selected_cut=report["selected_cut"])
        paths=export_selected_pattern(pattern,report,root/"selected")
        if "assembly" not in paths:
            raise ValueError("selected physical assembly missing")
        manifest=json.loads(paths["manifest"].read_text())
        if manifest["assembly_history_count"]!=len(rows):
            raise ValueError("serialized history count mismatch")
        if "authorized_body_sha256" in authority and (_file_hash(body_path)!=authority["authorized_body_sha256"]
                          or _file_hash(receipt_path)!=authority["body_receipt_sha256"]):
            raise ValueError("original body authorization changed during acceptance")
        if _file_hash(archive)!=archive_hash:
            raise ValueError("native archive changed during export")
        _checkpoint(root,"complete",scope=scope,archive_sha256=archive_hash,**authority,
            selected_material=report["selected_material_design"],
            selected_cut=report["selected_cut"],score_j=float(selected["score_j"]),
            material_calibration=manifest.get("material_calibration"),
            thermal_calibration=manifest.get("thermal_calibration"),
            history_count=len(rows),zero_weight_count=sum(r[2]==0 for r in actual),
            native_total_samples=report["original_total_samples"],
            original_rejected_movements=report["original_rejected_movements"],
            max_force_residual_n=max(float(r["result"]["mechanical"]["balance"]["max_free_component_n"]) for r in rows),
            max_heat_residual_w=max(float(max(abs(r["result"]["thermal"]["free_residual_w"]))) for r in rows),
            files={key:str(path.relative_to(root)) for key,path in paths.items() if key!="promotion"},
            claim="finite numerical and serialization acceptance; not physical or clinical certification")
        return 0
    except Exception as exc:
        traceback.print_exc()
        _checkpoint(root,"error",failed_phase=phase,error_type=type(exc).__name__,message=str(exc))
        return 1


def run_bounded(case_path,output_dir,*,timeout_s=90,expected=None):
    case=Path(case_path).resolve(strict=True)
    root=Path(output_dir).resolve()
    if type(timeout_s) is not int or timeout_s<1 or not case.is_file():
        raise ValueError("invalid bounded acceptance policy")
    if expected is not None:
        import re
        if (not isinstance(expected, (tuple,list)) or len(expected)!=3
                or any(not isinstance(h,str) or re.fullmatch(r"[0-9a-f]{64}",h) is None for h in expected)):
            raise ValueError("Expected body, receipt and archive SHA256 values")
    root.mkdir(parents=True,exist_ok=False)
    _checkpoint(root,"start",case_sha256=_file_hash(case),timeout_s=timeout_s,
                expected_trial_sha256=expected)
    started=time.monotonic()
    with (root/"run.log").open("w",encoding="utf-8") as log:
        command=[sys.executable,"-m","smii.pipelines.native_acceptance",
                 str(case),str(root),"--worker"]
        if expected is not None:
            command.extend(["--expected-trial-sha256",*expected])
        proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
                start_new_session=(os.name=="posix"))
        try:
            code=proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            if os.name=="posix":
                try:
                    os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.wait()
            previous=json.loads((root/"checkpoint.json").read_text())
            _checkpoint(root,"timeout",last_checkpoint=previous,timeout_s=timeout_s,
                        elapsed_s=time.monotonic()-started)
            return 124
    previous=json.loads((root/"checkpoint.json").read_text())
    if code==0 and previous["phase"]!="complete":
        _checkpoint(root,"error",failed_phase=previous["phase"],message="worker exited without acceptance")
        return 1
    if code!=0 and previous["phase"] not in ("error","refused"):
        _checkpoint(root,"error",last_checkpoint=previous,worker_exit=code)
    return code


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--timeout-s",type=int,default=90)
    parser.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    parser.add_argument("--expected-trial-sha256",nargs=3,metavar=("BODY","RECEIPT","ARCHIVE"))
    args=parser.parse_args(argv)
    if args.worker:
        return _worker(args.case,args.output,expected=args.expected_trial_sha256)
    return run_bounded(args.case,args.output,timeout_s=args.timeout_s,expected=args.expected_trial_sha256)


if __name__=="__main__":
    raise SystemExit(main())

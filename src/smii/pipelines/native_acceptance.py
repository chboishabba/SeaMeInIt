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


def _worker(case_path,root):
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
        archive=Path(case["archive"]).resolve(strict=True)
        case["archive"]=archive
        archive_hash=_file_hash(archive)
        if case.get("manufacturing_policy") is None:
            raise ValueError("selected export requires explicit manufacturing policy")
        phase="native_readback"
        _checkpoint(root,phase,scope=scope,archive_sha256=archive_hash)
        native=read_native_history(archive)
        # Archive validation, not a claim of anatomical/clinical validity.
        del native
        phase="whole_design"
        _checkpoint(root,phase,scope=scope,archive_sha256=archive_hash)
        pattern,report=FullSuitPartitioner(config).partition_from_native_history(**case)
        if pattern is None:
            _checkpoint(root,"refused",scope=scope,archive_sha256=archive_hash,
                        blocker=str(report.get("blocker","no admitted design")),
                        comparisons=report.get("joint_comparisons",report.get("comparisons",())))
            return 2
        if _file_hash(archive)!=archive_hash:
            raise ValueError("native archive changed during acceptance")
        selected=report["evaluation"]
        physical=selected["assembled_physics"]
        rows=physical["histories"]
        expected=[(r["ordinal"],r["pose_id"],float(r["weight"])) for r in report["admitted_history_demand"]]
        actual=[(r["ordinal"],r["pose_id"],float(r["weight"])) for r in rows]
        if actual!=expected or not rows or any(not r["result"]["converged"] for r in rows):
            raise ValueError("selected history roster or original equilibrium not admitted")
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
        _checkpoint(root,"complete",scope=scope,archive_sha256=archive_hash,
            selected_material=report["selected_material_design"],
            selected_cut=report["selected_cut"],score_j=float(selected["score_j"]),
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


def run_bounded(case_path,output_dir,*,timeout_s=90):
    case=Path(case_path).resolve(strict=True)
    root=Path(output_dir).resolve()
    if type(timeout_s) is not int or timeout_s<1 or not case.is_file():
        raise ValueError("invalid bounded acceptance policy")
    root.mkdir(parents=True,exist_ok=False)
    _checkpoint(root,"start",case_sha256=_file_hash(case),timeout_s=timeout_s)
    started=time.monotonic()
    with (root/"run.log").open("w",encoding="utf-8") as log:
        proc=subprocess.Popen([sys.executable,"-m","smii.pipelines.native_acceptance",
                str(case),str(root),"--worker"],stdout=log,stderr=subprocess.STDOUT,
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
    args=parser.parse_args(argv)
    if args.worker:
        return _worker(args.case,args.output)
    return run_bounded(args.case,args.output,timeout_s=args.timeout_s)


if __name__=="__main__":
    raise SystemExit(main())

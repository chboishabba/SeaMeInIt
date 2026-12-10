"""Run the existing governed personal capture, then an explicitly reviewed native ROM trial.

No synthetic promotion, nearest remap, garment authorization or new receipt format.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


STEM = "personal_smplx_body"
POSE_KEYS = ("body_pose", "global_orient", "transl")
OPTIONAL_KEYS = ("expression", "jaw_pose", "left_hand_pose", "right_hand_pose")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_mesh(path):
    with np.load(path, allow_pickle=False) as mesh:
        v, f = mesh["vertices"], mesh["faces"]
    if (v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all()
            or f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or np.min(f) < 0 or np.max(f) >= len(v)):
        raise ValueError(f"Invalid indexed mesh: {path}")
    return v, f


def selected_parameters(regression, receipt, *, gender):
    """Decode the exact selected source, never treat the regression report as model kwargs."""
    if receipt.get("schema_version") != "smii.body_carrier_receipt.v2":
        raise ValueError("Governed v2 body receipt required")
    if regression.get("optimization_report", {}).get("carrier_pose") != "model_reference_zero_pose":
        raise ValueError("Expected corrected reprojection reference pose")
    refinement = regression.get("measurement_refinement")
    if not isinstance(refinement, dict) or refinement.get("refinement_receipt_hash") != receipt.get("refinement_receipt_hash"):
        raise ValueError("Regression refinement lineage mismatch")
    evidence = refinement.get("refinement_receipt", {})
    digest = hashlib.sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if digest != receipt.get("refinement_receipt_hash"):
        raise ValueError("Refinement receipt content hash mismatch")
    decision = receipt.get("refinement_decision")
    if decision not in ("promote", "abstain", "reject") or refinement.get("refinement_receipt", {}).get("decision") != decision:
        raise ValueError("Refinement decision mismatch")
    refined = decision == "promote"
    if receipt.get("canonical_source") != ("refined_candidate" if refined else "raw_image_fit"):
        raise ValueError("Selected canonical source mismatch")
    payload = {"model_type": "smplx", "gender": gender,
               "scale": float(refinement["scale"]) if refined else 1.0}
    if not np.isfinite(payload["scale"]) or payload["scale"] <= 0:
        raise ValueError("Invalid selected scale")
    params = {"betas": refinement["betas"] if refined else regression["betas"],
              **{key: regression[key] for key in POSE_KEYS}}
    if refined:
        params["transl"] = refinement["translation"]
    params.update({key: regression[key] for key in OPTIONAL_KEYS if regression.get(key) is not None})
    for key, values in params.items():
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        if not len(arr) or not np.isfinite(arr).all() or (key in POSE_KEYS and np.any(arr != 0)):
            raise ValueError(f"Invalid or non-reference parameter: {key}")
        payload[key] = arr.tolist()
    payload["parameters"] = list(params)
    return payload


def inspect_capture(root, gender):
    receipt = read_json(root / "body_carrier_receipt.json")
    regression = read_json(root / "personal_smplx_params.json")
    params = selected_parameters(regression, receipt, gender=gender)
    images = regression.get("images_used", [])
    if not isinstance(images, list) or len(set(images)) < 3:
        raise ValueError("Missing original image roster")
    digest = hashlib.sha256()
    for path in sorted(map(Path, images), key=str):
        digest.update(str(path).encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    if digest.hexdigest() != receipt.get("source_hash"):
        raise ValueError("Original image source hash mismatch")
    raw = root / f"{STEM}_raw_reprojection.npz"
    refined = root / f"{STEM}_refined_pre_repair.npz"
    body = root / f"{STEM}.npz"
    for path, key in ((raw, "raw_reprojection_hash"), (refined, "refined_pre_repair_hash"), (body, "repaired_export_hash")):
        if sha(path) != receipt.get(key):
            raise ValueError(f"Body lineage hash mismatch: {path}")
    selected = refined if receipt["canonical_source"] == "refined_candidate" else raw
    if sha(selected) != receipt.get("selected_pre_repair_hash"):
        raise ValueError("Selected pre-repair hash mismatch")
    v, f = read_mesh(body)
    vs, fs = read_mesh(selected)
    if (len(v) != receipt.get("vertex_count") or len(f) != receipt.get("face_count")
            or receipt.get("topology_label") != f"A_v{len(v)}"):
        raise ValueError("Final body topology differs from receipt")
    return receipt, params, body, selected, (np.array_equal(v, vs) and np.array_equal(f, fs))


def capture(args):
    root = args.output.resolve()
    images = [p.resolve(strict=True) for p in args.images]
    assets = args.assets_root.resolve(strict=True)
    if len(set(images)) < 3 or not all(p.is_file() for p in images) or not assets.is_dir():
        raise ValueError("Supply at least three distinct image files and a local model asset directory")
    root.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, "-m", "smii.app", "fit-from-images", "--subject-id", "personal",
               "--output", str(root), "--assets-root", str(assets), "--gender", args.gender,
               "--detector", "mediapipe", "--fit-mode", "reprojection", "--require-high-trust-detector",
               "--images", *map(str, images)]
    subprocess.run(command, check=True)
    receipt, params, body, selected, unchanged = inspect_capture(root, args.gender)
    if set(read_json(root / "personal_smplx_params.json")["images_used"]) != set(map(str, images)):
        raise ValueError("Fit did not retain all requested image identities")
    from smii.meshing import load_body_carrier_receipt_v2
    load_body_carrier_receipt_v2(root / "body_carrier_receipt.json")
    (root / "personal_native_params.json").write_text(json.dumps(params, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(f"Inspect original/selected/final meshes in {root}")
    print(f"Final body SHA256: {sha(body)}")
    print(f"Software body decision: {receipt['body_decision']}; blockers: {receipt.get('blockers')}")
    print(f"Final equals selected ordered geometry: {unchanged}")
    print("Independent anatomy and scale review is still required; no garment stage invoked.")
    return 0 if receipt.get("body_decision") == "promote" and receipt.get("promotion") == 1 else 1


def native_rom(args):
    root = args.capture.resolve(strict=True)
    payload_path = root / "personal_native_params.json"
    payload = read_json(payload_path)
    receipt, params, body, selected, unchanged = inspect_capture(root, payload["gender"])
    from smii.meshing import load_body_carrier_receipt_v2
    load_body_carrier_receipt_v2(root / "body_carrier_receipt.json")
    if payload != params or receipt.get("body_decision") != "promote" or receipt.get("promotion") != 1:
        raise ValueError("Selected parameters or software body gate not admitted")
    if args.reviewed_body_sha256 != sha(body):
        raise ValueError("Explicit reviewed final-body hash does not match current bytes")
    assets = args.assets_root.resolve(strict=True)
    poses, weights = args.poses.resolve(strict=True), args.weights.resolve(strict=True)
    if not assets.is_dir() or not poses.is_file() or not weights.is_file() or args.pose_limit < 1:
        raise ValueError("Invalid native ROM inputs")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    history = out / "native_history.npz"
    subprocess.run([sys.executable, "-m", "smii.rom.sampler_real", "--body", str(body),
                    "--params", str(payload_path), "--model-path", str(assets), "--poses", str(poses),
                    "--weights", str(weights), "--pose-limit", str(args.pose_limit), "--vertex-map", "error",
                    "--native-history-only", "--out-native-history", str(history)], check=True)
    with np.load(history, allow_pickle=False) as h:
        native, faces = h["neutral_vertices"], h["native_faces"]
        meta = json.loads(str(h["metadata_json"]))
        count = len(h["ordinal"])
    v, f = read_mesh(selected)
    same = np.array_equal(native, v) and np.array_equal(faces, f)
    provenance = meta.get("provenance", {})
    if (meta.get("schema") != "smii.native_rom_history.v1" or meta.get("promotion") != 0
            or provenance.get("params_hash") != sha(payload_path)
            or provenance.get("body_file_sha256") != sha(body)):
        raise ValueError("Unexpected native history authority or parameter lineage")
    print(f"Native history: {history}; admitted sampler poses: {count}")
    print(f"Native matches selected pre-repair geometry: {same}; final unchanged: {unchanged}")
    print("Native kinematic proxy only. No correspondence, physical demand or garment promotion.")
    return 0 if same and unchanged else 1


def garment(args):
    root = args.capture.resolve(strict=True)
    payload = read_json(root / "personal_native_params.json")
    receipt, params, body, _, _ = inspect_capture(root, payload["gender"])
    receipt_path = root / "body_carrier_receipt.json"
    from smii.meshing import load_body_carrier_receipt_v2
    load_body_carrier_receipt_v2(receipt_path)
    if payload != params or receipt.get("body_decision") != "promote" or receipt.get("promotion") != 1:
        raise ValueError("Selected body gate not admitted")
    body_hash = sha(body)
    if args.reviewed_body_sha256 != body_hash:
        raise ValueError("Explicit reviewed final-body hash does not match current bytes")
    archive = args.native_history.resolve(strict=True)
    from smii.rom.native_history import read_native_history
    native = read_native_history(archive)
    if native["meta"]["provenance"].get("body_file_sha256") != body_hash:
        raise ValueError("Native history belongs to another authorized body")
    if native["meta"]["provenance"].get("params_hash") != sha(root / "personal_native_params.json"):
        raise ValueError("Native history parameters differ from selected capture")
    from smii.pipelines.native_acceptance import run_bounded
    return run_bounded(args.case, args.output, timeout_s=args.timeout_s,
                       expected=(body_hash, sha(receipt_path), sha(archive)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--images", type=Path, nargs="+", required=True)
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--assets-root", type=Path, default=Path("assets/smplx"))
    c.add_argument("--gender", choices=("neutral", "male", "female"), default="neutral")
    r = sub.add_parser("native-rom")
    r.add_argument("--capture", type=Path, required=True)
    r.add_argument("--reviewed-body-sha256", required=True)
    r.add_argument("--output", type=Path, required=True)
    r.add_argument("--assets-root", type=Path, default=Path("assets/smplx"))
    r.add_argument("--poses", type=Path, required=True)
    r.add_argument("--weights", type=Path, default=Path("data/rom/joint_weights.json"))
    r.add_argument("--pose-limit", type=int, default=4)
    g = sub.add_parser("garment")
    g.add_argument("--capture", type=Path, required=True)
    g.add_argument("--reviewed-body-sha256", required=True)
    g.add_argument("--native-history", type=Path, required=True)
    g.add_argument("--case", type=Path, required=True, help="Trusted local physical case producer")
    g.add_argument("--output", type=Path, required=True)
    g.add_argument("--timeout-s", type=int, default=90)
    args = parser.parse_args(argv)
    try:
        return {"capture": capture, "native-rom": native_rom, "garment": garment}[args.command](args)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(f"Trial stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

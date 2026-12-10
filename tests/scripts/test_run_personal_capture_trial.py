import hashlib
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest


spec = importlib.util.spec_from_file_location("trial", Path("scripts/run_personal_capture_trial.py"))
trial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trial)


def put(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def fixture(root, *, decision="abstain", repaired=False, promoted=True):
    root.mkdir()
    images = []
    digest = hashlib.sha256()
    for i in range(3):
        p = root / f"view{i}.jpg"
        p.write_bytes(bytes([i]))
        images.append(str(p))
        digest.update(str(p).encode()+b"\0"+bytes([i])+b"\0")
    evidence = {"decision": decision}
    rh = hashlib.sha256(json.dumps(evidence, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    regression = {"betas": [0.1], "body_pose": [0.]*63, "global_orient": [0.]*3, "transl": [0.]*3,
                  "images_used": images, "optimization_report": {"carrier_pose": "model_reference_zero_pose"},
                  "measurement_refinement": {"betas": [0.2], "scale": 1.1, "translation": [0.]*3,
                      "refinement_receipt_hash": rh, "refinement_receipt": evidence}}
    v = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]], dtype=np.float32)
    f = np.array([[0,1,2]], dtype=np.int32)
    raw = root / f"{trial.STEM}_raw_reprojection.npz"
    candidate = root / f"{trial.STEM}_refined_pre_repair.npz"
    final = root / f"{trial.STEM}.npz"
    np.savez(raw, vertices=v, faces=f); np.savez(candidate, vertices=v*2, faces=f)
    use_refined = decision == "promote"
    selected = candidate if use_refined else raw
    np.savez(final, vertices=v*(2 if use_refined else 1)+(0.01 if repaired else 0), faces=f)
    receipt = {"schema_version": "smii.body_carrier_receipt.v2", "source_hash": digest.hexdigest(),
               "refinement_receipt_hash": rh, "refinement_decision": decision,
               "canonical_source": "refined_candidate" if use_refined else "raw_image_fit",
               "raw_reprojection_hash": trial.sha(raw), "refined_pre_repair_hash": trial.sha(candidate),
               "selected_pre_repair_hash": trial.sha(selected), "repaired_export_hash": trial.sha(final),
               "vertex_count": 3, "face_count": 1, "topology_label": "A_v3",
               "body_decision": "promote" if promoted else "abstain", "promotion": int(promoted)}
    put(root / "personal_smplx_params.json", regression); put(root / "body_carrier_receipt.json", receipt)
    put(root / "personal_native_params.json", trial.selected_parameters(regression, receipt, gender="neutral"))
    return root, regression, receipt


@pytest.mark.parametrize("decision", ["abstain", "reject", "promote"])
def test_selected_source(tmp_path, decision):
    root, _, _ = fixture(tmp_path / "fit", decision=decision)
    _, params, _, selected, unchanged = trial.inspect_capture(root, "neutral")
    assert unchanged and params["scale"] == (1.1 if decision == "promote" else 1.)
    assert params["betas"][0] == pytest.approx(.2 if decision == "promote" else .1)
    assert ("refined" in selected.name) == (decision == "promote")
    assert set(params["parameters"]) == {"betas", *trial.POSE_KEYS}


def test_changed_image_and_mesh_refuse(tmp_path):
    root, _, _ = fixture(tmp_path / "fit")
    image = root / "view0.jpg"
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="image source hash"):
        trial.inspect_capture(root, "neutral")
    image.write_bytes(b"\x00")
    (root / f"{trial.STEM}.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="lineage hash"):
        trial.inspect_capture(root, "neutral")


def test_repair_and_refinement_tamper(tmp_path):
    root, regression, receipt = fixture(tmp_path / "fit", repaired=True)
    assert not trial.inspect_capture(root, "neutral")[-1]
    regression["measurement_refinement"]["refinement_receipt"]["decision"] = "promote"
    with pytest.raises(ValueError, match="content hash"):
        trial.selected_parameters(regression, receipt, gender="neutral")
    regression["measurement_refinement"]["refinement_receipt"]["decision"] = "abstain"
    regression["body_pose"][0] = .01
    with pytest.raises(ValueError, match="non-reference"):
        trial.selected_parameters(regression, receipt, gender="neutral")


def test_native_rom_refuses_unreviewed_and_bad_body(tmp_path, monkeypatch):
    # Stub only the unavailable installed receipt validator; test the actual handoff gates.
    smii = types.ModuleType("smii"); meshing = types.ModuleType("smii.meshing")
    meshing.load_body_carrier_receipt_v2 = lambda path: None
    monkeypatch.setitem(sys.modules, "smii", smii); monkeypatch.setitem(sys.modules, "smii.meshing", meshing)
    root, _, _ = fixture(tmp_path / "fit")
    def args(root, digest):
        return ["native-rom", "--capture", str(root), "--reviewed-body-sha256", digest,
                "--output", str(tmp_path / "native"), "--poses", "missing.json"]
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("must not invoke sampler"))
    assert trial.main(args(root, "wrong")) == 2
    root, _, _ = fixture(tmp_path / "blocked", promoted=False)
    assert trial.main(args(root, trial.sha(root / f"{trial.STEM}.npz"))) == 2
    assert not (tmp_path / "native").exists()


def test_fresh_root_refusal(tmp_path, monkeypatch):
    root, regression, _ = fixture(tmp_path / "fit")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("must not invoke capture"))
    assert trial.main(["capture", "--output", str(root), "--assets-root", str(root),
                       "--images", *regression["images_used"]]) == 2


def test_capture_and_native_trial_command_handoff(tmp_path, monkeypatch):
    import shutil
    smii = types.ModuleType("smii"); meshing = types.ModuleType("smii.meshing")
    meshing.load_body_carrier_receipt_v2 = lambda path: None
    monkeypatch.setitem(sys.modules, "smii", smii); monkeypatch.setitem(sys.modules, "smii.meshing", meshing)
    source, regression, _ = fixture(tmp_path / "source", decision="promote")
    output = tmp_path / "output"
    native_output = tmp_path / "native"
    poses = tmp_path / "poses.json"; weights = tmp_path / "weights.json"
    poses.write_text('{}'); weights.write_text('{}')
    def fake(command, *, check):
        assert check is True
        if "smii.app" in command:
            assert command[command.index("--fit-mode")+1] == "reprojection"
            assert "--require-high-trust-detector" in command
            for path in source.iterdir():
                if path.suffix in (".npz", ".json") and path.name != "personal_native_params.json":
                    shutil.copyfile(path, output / path.name)
        else:
            assert "smii.rom.sampler_real" in command and "--native-history-only" in command
            assert command[command.index("--vertex-map")+1] == "error"
            assert command[command.index("--model-path")+1] == str(source)
            v, f = trial.read_mesh(output / f"{trial.STEM}.npz")
            meta = {"schema": "smii.native_rom_history.v1", "promotion": 0,
                    "provenance": {"params_hash": trial.sha(output / "personal_native_params.json"),
                                   "body_file_sha256": trial.sha(output / f"{trial.STEM}.npz")}}
            np.savez(native_output / "native_history.npz", neutral_vertices=v, native_faces=f,
                     ordinal=np.array([0]), metadata_json=np.array(json.dumps(meta)))
    monkeypatch.setattr(subprocess, "run", fake)
    assert trial.main(["capture", "--output", str(output), "--assets-root", str(source),
                       "--images", *regression["images_used"]]) == 0
    assert trial.main(["native-rom", "--capture", str(output), "--output", str(native_output),
                       "--reviewed-body-sha256", trial.sha(output / f"{trial.STEM}.npz"),
                       "--assets-root", str(source), "--poses", str(poses), "--weights", str(weights)]) == 0


def test_garment_uses_reviewed_inputs_and_refuses_archive_substitution(tmp_path, monkeypatch):
    root, _, _ = fixture(tmp_path / "fit", decision="promote")
    body_hash = trial.sha(root / f"{trial.STEM}.npz")
    archive = tmp_path / "history.npz"
    archive.write_bytes(b"controlled history")
    provenance = {"body_file_sha256": body_hash,
                  "params_hash": trial.sha(root / "personal_native_params.json")}
    calls = []
    def bounded(case, output, *, timeout_s, expected):
        calls.append((case, output, timeout_s, expected))
        return 124
    modules = {"smii.meshing": {"load_body_carrier_receipt_v2": lambda _: None},
               "smii.rom.native_history": {"read_native_history": lambda _: {"meta": {"provenance": provenance}}},
               "smii.pipelines.native_acceptance": {"run_bounded": bounded}}
    for name, attrs in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    for name in ("smii", "smii.rom", "smii.pipelines"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    case = tmp_path / "case.py"; output = tmp_path / "garment"
    args = ["garment", "--capture", str(root), "--native-history", str(archive),
            "--reviewed-body-sha256", body_hash, "--case", str(case), "--output", str(output)]
    assert trial.main(args) == 124
    assert calls == [(case, output, 90, (body_hash, trial.sha(root / "body_carrier_receipt.json"), trial.sha(archive)))]
    provenance["params_hash"] = "different"
    assert trial.main(args) == 2
    provenance["body_file_sha256"] = "different"
    assert trial.main(args) == 2
    assert len(calls) == 1

import hashlib
import json
import subprocess

import numpy as np
import pytest

from scripts import diagnose_material_transport as adapter


def _fixture(tmp_path):
    a = tmp_path / "a.npz"
    b = tmp_path / "b.npz"
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    faces = np.array([[0, 1, 2]])
    np.savez(a, vertices=vertices, faces=faces)
    np.savez(b, vertices=vertices + 1, faces=faces)
    seams = tmp_path / "seams.json"
    seams.write_text(json.dumps({"panels": {"left": {"edges": [[1, 0], {"edge": [0, 2]}]}}}))
    return a, b, seams


def _fake(request, **overrides):
    payload = json.loads(request)
    return {
        "schema": "slr.smii.material_transport_diagnostic.v1",
        "promotion": 0,
        "input_sha256": hashlib.sha256(request).hexdigest(),
        "a_sha256": payload["a"]["artifact_sha256"],
        "b_sha256": payload["b"]["artifact_sha256"],
        "shape_only": payload["shape_only"],
        **overrides,
    }


def test_bound_npz_ingress_and_order(tmp_path, monkeypatch):
    a, b, seams = _fixture(tmp_path)
    output = tmp_path / "out.json"

    def native(args, *, input, capture_output, timeout, check):
        assert args == ["native"] and capture_output and check and timeout == 90
        payload = json.loads(input)
        assert payload["a"]["artifact_sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()
        assert payload["a"]["seam_entries"] == [
            {"panel": "left", "ordinal": 0, "edge": [1, 0]},
            {"panel": "left", "ordinal": 1, "edge": [0, 2]},
        ]
        assert payload["shape_only"] is True
        return subprocess.CompletedProcess(args, 0, json.dumps(_fake(input)).encode())

    monkeypatch.setattr(adapter.subprocess, "run", native)
    adapter.run(a, b, output, "native", seams, shape_only=True)
    assert json.loads(output.read_text())["promotion"] == 0


@pytest.mark.parametrize("override", [
    {"promotion": 1}, {"promotion": False}, {"input_sha256": "bad"},
    {"b_sha256": "bad"}, {"shape_only": True}, {"schema": "wrong"},
])
def test_mismatched_native_output_refused(tmp_path, monkeypatch, override):
    a, b, _ = _fixture(tmp_path)
    output = tmp_path / "out.json"

    def native(args, **kwargs):
        return subprocess.CompletedProcess(args, 0, json.dumps(_fake(kwargs["input"], **override)).encode())

    monkeypatch.setattr(adapter.subprocess, "run", native)
    with pytest.raises(ValueError, match="does not match"):
        adapter.run(a, b, output, "native")
    assert not output.exists()


def test_invalid_bounds_and_noninteger_faces(tmp_path):
    a, b, _ = _fixture(tmp_path)
    with pytest.raises(ValueError, match="execution bound"):
        adapter.run(a, b, tmp_path / "out.json", "native", timeout=91)
    np.savez(a, vertices=np.zeros((3, 3)), faces=np.array([[0., 1., 2.]]))
    with pytest.raises(ValueError, match="integer"):
        adapter._mesh(a, None)

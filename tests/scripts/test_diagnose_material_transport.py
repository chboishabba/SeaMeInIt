import hashlib
import json

import numpy as np
import pytest

from scripts import diagnose_material_transport as diagnostic


def fixture(tmp_path):
    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    v = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    f = np.array([[0, 1, 2]])
    np.savez(a, vertices=v, faces=f)
    np.savez(b, vertices=v + 1, faces=f)
    return a, b


def test_actual_geometry_reopening_and_order(tmp_path):
    a, b = fixture(tmp_path)
    output = tmp_path / "result.json"
    report = tmp_path / "seams.json"
    report.write_text(json.dumps({"panels": {"left": {"edges": [[1, 0], {"edge": [0, 2]}]}}}))
    diagnostic.run(a, b, output, a_seams=report)
    result = json.loads(output.read_text())
    assert result["promotion"] == 0
    assert result["a_sha256"] == hashlib.sha256(a.read_bytes()).hexdigest()
    assert result["a_to_b"]["max_same_frame_reopen_error"] < 1e-12
    assert result["a_to_b"]["mean_surface_distance"] > 0
    assert [e["source_edge"] for e in result["a_to_b"]["seam_entries"]] == [[1, 0], [0, 2]]
    assert all(e["side_status"] == "not_established" for e in result["a_to_b"]["seam_entries"])


def test_shape_only_and_budget(tmp_path):
    a, b = fixture(tmp_path)
    output = tmp_path / "result.json"
    with pytest.raises(ValueError, match="budget"):
        diagnostic.run(a, b, output, max_pair_checks=5)
    assert not output.exists()
    diagnostic.run(a, b, output, shape_only=True, max_pair_checks=1)
    result = json.loads(output.read_text())
    assert "a_to_b" not in result
    assert result["a_shape"]["similarity_trace_ratio"] == pytest.approx(
        result["b_shape"]["similarity_trace_ratio"]
    )


def test_invalid_seam_rejected(tmp_path):
    a, b = fixture(tmp_path)
    report = tmp_path / "seams.json"
    report.write_text(json.dumps({"panels": {"left": {"edges": [[0, 5]]}}}))
    with pytest.raises(ValueError, match="invalid source seam"):
        diagnostic.run(a, b, tmp_path / "result.json", a_seams=report)

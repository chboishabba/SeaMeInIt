#!/usr/bin/env python3
"""NPZ/JSON ingress for SLR's native diagnostic material transport.

This adapter does not infer units, fit frames, solve seams, or promote receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def _mesh(path: Path, seam_report: Path | None) -> dict:
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as payload:
        vertices = payload["vertices"] if "vertices" in payload else payload["v"]
        faces = payload["faces"]
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.dtype.kind not in "fi":
            raise ValueError("vertices must be a numeric N x 3 array")
        if faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu":
            raise ValueError("faces must be an integer M x 3 array")
        result = {
            "artifact_sha256": hashlib.sha256(raw).hexdigest(),
            "vertices": vertices.tolist(),
            "faces": faces.tolist(),
            "seam_entries": [],
            "seam_report_sha256": None,
        }
    if seam_report is not None:
        raw_report = seam_report.read_bytes()
        report = json.loads(raw_report)
        result["seam_report_sha256"] = hashlib.sha256(raw_report).hexdigest()
        for panel_id, panel in report["panels"].items():
            for ordinal, entry in enumerate(panel["edges"]):
                edge = entry["edge"] if isinstance(entry, dict) else entry
                if len(edge) != 2 or any(type(v) is not int for v in edge):
                    raise ValueError("invalid seam edge")
                result["seam_entries"].append(
                    {"panel": panel_id, "ordinal": ordinal, "edge": edge}
                )
    return result


def run(
    a: Path,
    b: Path,
    output: Path,
    native: str,
    a_seams: Path | None = None,
    b_seams: Path | None = None,
    max_pair_checks: int = 250_000_000,
    timeout: float = 90.0,
    shape_only: bool = False,
) -> None:
    if not 0 < timeout <= 90 or not 0 < max_pair_checks <= 250_000_000:
        raise ValueError("invalid execution bound")
    mesh_a = _mesh(a, a_seams)
    mesh_b = _mesh(b, b_seams)
    request = json.dumps(
        {
            "a": mesh_a,
            "b": mesh_b,
            "shape_only": shape_only,
            "max_pair_checks": max_pair_checks,
        },
        separators=(",", ":"),
        allow_nan=False,
    ).encode()
    completed = subprocess.run(
        [native], input=request, capture_output=True, timeout=timeout, check=True
    )
    result = json.loads(completed.stdout)
    if (
        result.get("schema") != "slr.smii.material_transport_diagnostic.v1"
        or type(result.get("promotion")) is not int
        or result["promotion"] != 0
        or result.get("input_sha256") != hashlib.sha256(request).hexdigest()
        or result.get("a_sha256") != mesh_a["artifact_sha256"]
        or result.get("b_sha256") != mesh_b["artifact_sha256"]
        or result.get("shape_only") is not shape_only
    ):
        raise ValueError("native output does not match diagnostic request")
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".material-transport-", dir=output.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(completed.stdout)
            stream.write(b"\n")
        os.replace(name, output)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--a-seams", type=Path)
    parser.add_argument("--b-seams", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native", default="slr-smii-transport")
    parser.add_argument("--max-pair-checks", type=int, default=250_000_000)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--shape-only", action="store_true")
    args = parser.parse_args()
    run(
        args.a,
        args.b,
        args.output,
        args.native,
        args.a_seams,
        args.b_seams,
        args.max_pair_checks,
        args.timeout,
        args.shape_only,
    )


if __name__ == "__main__":
    main()

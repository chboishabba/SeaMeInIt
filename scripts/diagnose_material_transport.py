#!/usr/bin/env python3
"""Inspect two actual material surfaces using SMII's own geometry.

Diagnostic only: no inferred units, registration, seam identity or promotion.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from smii.meshing.material_geometry import (
    material_anchor,
    reopen_material,
    surface_shape,
)


def _mesh(path: Path):
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as payload:
        vertices = payload["vertices"] if "vertices" in payload else payload["v"]
        faces = payload["faces"]
    return vertices, faces, hashlib.sha256(raw).hexdigest()


def _direction(source, target, budget, seam_report):
    v, f, source_hash = source
    tv, tf, target_hash = target
    ids, weights, residual, distances = material_anchor(tv, tf, v, max_pairs=budget)
    reopened = reopen_material(tv, tf, ids, weights, residual)
    anchors = reopen_material(tv, tf, ids, weights, np.zeros_like(residual))
    entries = []
    report_hash = None
    if seam_report is not None:
        raw = seam_report.read_bytes()
        report_hash = hashlib.sha256(raw).hexdigest()
        report = json.loads(raw)
        edges = {tuple(sorted((int(face[i]), int(face[(i+1)%3]))))
                 for face in f for i in range(3)}
        for panel, payload in report["panels"].items():
            for ordinal, entry in enumerate(payload["edges"]):
                edge = entry["edge"] if isinstance(entry, dict) else entry
                if (len(edge) != 2 or any(type(i) is not int for i in edge)
                        or tuple(sorted(edge)) not in edges):
                    raise ValueError("invalid source seam edge")
                a, b = edge
                entries.append({
                    "panel": panel, "ordinal": ordinal, "source_edge": edge,
                    "same_face_anchor_segment": bool(ids[a] == ids[b]),
                    "anchor_chord_length": float(np.linalg.norm(anchors[a] - anchors[b])),
                    "requires_surface_path": bool(ids[a] != ids[b]),
                    "side_status": "not_established",
                })
    return {
        "source_sha256": source_hash, "target_sha256": target_hash,
        "source_seam_report_sha256": report_hash,
        "mean_surface_distance": float(distances.mean()),
        "max_surface_distance": float(distances.max()),
        "max_same_frame_reopen_error": float(np.linalg.norm(reopened - v, axis=1).max()),
        "face_ids": ids.tolist(), "weights": weights.tolist(),
        "local_residual": residual.tolist(), "anchor_distances": distances.tolist(),
        "seam_entries": entries,
    }


def run(a, b, output, *, shape_only=False, a_seams=None, b_seams=None,
        max_pair_checks=250_000_000):
    if not 0 < max_pair_checks <= 250_000_000:
        raise ValueError("invalid pair budget")
    ma, mb = _mesh(a), _mesh(b)
    result = {
        "schema": "smii.material_transport_diagnostic.v1",
        "promotion": 0,
        "claim": "stored-coordinate diagnostic; not anatomical correspondence",
        "a_sha256": ma[2], "b_sha256": mb[2],
        "a_shape": surface_shape(*ma[:2]), "b_shape": surface_shape(*mb[:2]),
        "shape_only": shape_only,
    }
    if not shape_only:
        ab, ba = len(ma[0]) * len(mb[1]), len(mb[0]) * len(ma[1])
        if ab + ba > max_pair_checks:
            raise ValueError("pair budget exceeded")
        result["a_to_b"] = _direction(ma, mb, ab, a_seams)
        result["b_to_a"] = _direction(mb, ma, ba, b_seams)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--a-seams", type=Path)
    parser.add_argument("--b-seams", type=Path)
    parser.add_argument("--shape-only", action="store_true")
    parser.add_argument("--max-pair-checks", type=int, default=250_000_000)
    args = parser.parse_args()
    run(args.a, args.b, args.output, shape_only=args.shape_only,
        a_seams=args.a_seams, b_seams=args.b_seams, max_pair_checks=args.max_pair_checks)


if __name__ == "__main__":
    main()

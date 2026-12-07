#!/usr/bin/env python3
"""Reopen movement evidence at a selected fabric triangle in a linked SMII run.

All input files must be from the trusted local run. This is an explanation
of the evaluated discrete pipeline, not manufacturing or causal authority.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from smii.rom.basis import KernelProjector, load_basis
from smii.rom.pointwise_reduction import reopen_point


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require_hash(receipt, name, path):
    if receipt.get(name) != sha(path):
        raise ValueError(f"Artifact hash mismatch: {name}")


def explain(args):
    panel = load_json(args.panel_receipt)
    solver = load_json(args.solver_receipt)
    seam = load_json(args.seam_cost_receipt)
    rom = load_json(args.rom_receipt)
    basis_receipt = load_json(args.basis_receipt)
    for receipt, name, path in (
        (panel, "uv_hash", args.panel_uvs),
        (panel, "solver_receipt_hash", args.solver_receipt),
        (solver, "seam_cost_receipt_hash", args.seam_cost_receipt),
        (seam, "costs_hash", args.costs),
        (seam, "rom_field_receipt_hash", args.rom_receipt),
        (rom, "fields_hash", args.rom_fields),
        (rom, "samples_hash", args.samples),
        (rom, "aggregation_summary_hash", args.summary),
        (rom, "basis_receipt_hash", args.basis_receipt),
        (basis_receipt, "basis_hash", args.basis),
    ):
        require_hash(receipt, name, path)
    summary = load_json(args.summary)["pointwise_reduction"]
    sample_payload = load_json(args.samples)
    samples = sample_payload["samples"] if isinstance(sample_payload, dict) else sample_payload
    basis = load_basis(args.basis)
    projector = KernelProjector(basis)
    with np.load(args.basis, allow_pickle=True) as stored_basis:
        basis_meta = stored_basis["meta"].item()
    with np.load(args.mesh, allow_pickle=False) as mesh:
        vertices = mesh["vertices"] if "vertices" in mesh else mesh["v"]
        faces = mesh["faces"] if "faces" in mesh else mesh["f"]
    if (basis_meta.get("source_mesh_hash") != sha(args.mesh)
            or basis.vertices is None or not np.array_equal(basis.vertices, vertices)):
        raise ValueError("Basis does not bind to the ordered source mesh.")
    if not 0 <= args.panel < panel["panel_count"]:
        raise ValueError("Panel index out of range.")
    key = f"panel_{args.panel}"
    with np.load(args.panel_uvs, allow_pickle=False) as uv:
        if str(uv["material_mesh_sha256"]) != sha(args.mesh):
            raise ValueError("Panel atlas does not bind to source mesh.")
        local_faces = uv[f"{key}_local_faces"]
        if not 0 <= args.face < len(local_faces):
            raise ValueError("Panel face index out of range.")
        rows = local_faces[args.face]
        ids = uv[f"{key}_source_vertex_ids"][rows]
        source_face = int(uv[f"{key}_source_face_ids"][args.face])
        if np.any(ids < 0) or source_face < 0:
            raise ValueError("Inserted or unresolved material needs an explicit source interface map.")
        if (source_face >= len(faces) or sorted(ids.tolist()) != sorted(faces[source_face].tolist())
                or not np.array_equal(uv[f"{key}_material_positions"][rows], vertices[ids])):
            raise ValueError("Panel material incidence mismatch.")
        w = np.asarray(args.barycentric, dtype=float)
        if w.shape != (3,) or not np.isfinite(w).all() or np.any(w < 0) or not np.isclose(w.sum(), 1., rtol=0, atol=1e-12):
            raise ValueError("Invalid barycentric point.")
        uv_point = (w @ uv[key][rows]).tolist()
        body_point = (w @ vertices[ids]).tolist()
    fields = {}
    with np.load(args.rom_fields, allow_pickle=False) as published:
        for name in args.field or sorted(summary["fields"]):
            result = reopen_point(summary, projector, name, ids.tolist(), w.tolist())
            for term, movement in zip(summary["fields"][name], result["movements"]):
                original = samples[term["ordinal"]]
                if (original.get("pose_id", f"sample_{term['ordinal']}") != term["pose_id"]
                        or float(original.get("weight", 1.)) != term["base_weight"]
                        or not np.array_equal(original["coeffs"][name], term["coefficients"])):
                    raise ValueError("Movement term does not reopen original coefficient sample.")
                movement["source_metadata"] = original.get("metadata")
                movement["pose_parameters"] = original.get("pose_parameters")
                movement["projection_residual_linf"] = original.get("projection_residual_linf")
            # Interpolation of a published nonlinear field is not the same as
            # evaluating a nonlinear statistic at an interpolated material point.
            result["interpolated_published"] = {
                stat: float(w @ published[f"{name}_{stat}"][ids])
                for stat in ("mean", "peak", "variance")
            }
            if not np.isclose(result["mean"], result["interpolated_published"]["mean"], rtol=1e-9, atol=1e-10):
                raise ValueError("Reopened mean disagrees with published field.")
            fields[name] = result
    edge_terms = []
    with np.load(args.costs, allow_pickle=False) as costs:
        lookup = {tuple(sorted(edge)): idx for idx, edge in enumerate(costs["edges"].tolist())}
        term_keys = sorted(k for k in costs.files if k.startswith("edge_term__"))
        if not term_keys:
            raise ValueError("Historical costs have no evaluated objective terms.")
        for a, b in zip(ids, np.roll(ids, -1)):
            edge = tuple(sorted((int(a), int(b))))
            index = lookup[edge]
            terms = {k.removeprefix("edge_term__"): float(costs[k][index]) for k in term_keys}
            total = float(costs["edge_costs"][index])
            if not np.isclose(sum(terms.values()), total, rtol=1e-9, atol=1e-10):
                raise ValueError("Edge objective terms do not reconstruct published cost.")
            edge_terms.append({"edge": edge, "cost": total, "terms": terms})
    return {
        "claim": "Evaluated material-point fields and local objective terms, not global causal sufficiency.",
        "panel": args.panel, "chart_face": args.face, "source_face": source_face,
        "source_vertices": ids.tolist(), "barycentric": w.tolist(),
        "uv_point": uv_point, "body_point": body_point,
        "fields": fields, "source_face_edge_objectives": edge_terms,
        "selected_backend": (panel.get("selected_backend_per_panel") or [None] * panel["panel_count"])[args.panel],
        "panel_distortion": panel["per_panel_distortion"][args.panel],
        "grain_direction": panel["grain_directions"][args.panel],
        "panel_promotion": panel["promotion"],
        "unresolved": ["global seam/operator counterfactual", "physical material response", "cut allowance realization"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel-receipt", "panel-uvs", "solver-receipt", "seam-cost-receipt",
                 "rom-receipt", "basis-receipt", "costs", "rom-fields", "summary",
                 "samples", "basis", "mesh"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--panel", type=int, required=True)
    parser.add_argument("--face", type=int, required=True)
    parser.add_argument("--barycentric", nargs=3, type=float, required=True)
    parser.add_argument("--field", action="append")
    args = parser.parse_args()
    print(json.dumps(explain(args), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()

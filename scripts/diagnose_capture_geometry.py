#!/usr/bin/env python3
"""Read actual model shape modes and nuisance-profiled capture response.

No anatomical label is inferred. Vertex IDs are those of the loaded model.
This diagnostic never changes a fit or grants body authorization.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from avatar_model import BodyModel
from smii.body.multiview.identifiability import profile_shape_jacobian, profiled_vertex_bounds
from smii.pipelines.differential_fit import data_gradients, shape_mode_displacements
from smii.pipelines.fit_from_images import _REPROJECTION_JOINT_INDEX


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_response(body, payload, *, max_rows=512, return_jacobians=False):
    """Reopen the exact historical weak-perspective point observation.

    Profile all free per-view body poses, orientations, scales and shifts.
    A joint-derived bbox adds no independent observation direction.
    """
    views = payload["per_view"]
    report = payload["optimization_report"]
    names = report["observed_joint_names"]
    observations = payload["observations"]
    count = len(views)
    if len(observations) != count or not count or not names:
        raise ValueError("Missing corresponding capture views")
    if 2 * len(names) * count > max_rows:
        raise ValueError("Capture Jacobian row budget exceeded")
    for view, observation in zip(views, observations):
        if view.get("image", view.get("image_path")) != observation["image"]:
            raise ValueError("Mismatched per-view observation identity")
    def leaf(values):
        return torch.as_tensor(values, dtype=body.dtype, device=body.device).clone().detach().requires_grad_(True)

    parameters = {
        "betas": leaf([payload["betas"]]),
        "body_pose": leaf([view["body_pose"] for view in views]),
        "global_orient": leaf([view["global_orient"] for view in views]),
        "scale": leaf(report["camera_scale"]).reshape(count, 1),
        "shift": leaf(report["camera_shift"]).reshape(count, 2),
    }
    indices = [_REPROJECTION_JOINT_INDEX[name] for name in names]
    confidence = torch.as_tensor(
        [[obs["confidences"].get(name, 1.) for name in names] for obs in observations],
        dtype=body.dtype, device=body.device,
    )
    if not torch.isfinite(confidence).all() or torch.any(confidence < 0):
        raise ValueError("Invalid observation confidences")
    joints = body.forward_parameters({
        "betas": parameters["betas"].repeat(count, 1),
        "body_pose": parameters["body_pose"],
        "global_orient": parameters["global_orient"],
        "transl": torch.zeros((count, 3), dtype=body.dtype, device=body.device),
    }, return_verts=True).joints
    centered = joints[:, indices, :] - joints[:, :1, :]
    projected = centered[..., :2] * parameters["scale"][:, None, :] + parameters["shift"][:, None, :]
    weighted = (projected * confidence.sqrt()[..., None]).reshape(-1)
    rows = []
    for index, value in enumerate(weighted):
        grad = data_gradients(value, parameters, retain_graph=index + 1 < weighted.numel())
        rows.append(torch.cat([g.detach().reshape(-1) for g in grad.values()]).cpu().numpy())
    jacobian = np.asarray(rows, dtype=float)
    k = parameters["betas"].numel()
    # Respect the source precision before interpreting near-null singular values.
    threshold = max(1e-10, 100 * float(torch.finfo(body.dtype).eps))
    if return_jacobians:
        return jacobian[:, :k], jacobian[:, k:], threshold
    return profile_shape_jacobian(jacobian[:, :k], jacobian[:, k:],
                                  rank_relative_threshold=threshold)


def inspect(body, payload, initial=None, *, profile=False, max_rows=512, pairwise_radii=None):
    model = body.model
    template = model.v_template.detach()
    modes = model.shapedirs.detach()
    betas = torch.as_tensor(payload["betas"], device=template.device, dtype=template.dtype)
    shaped, contributions = shape_mode_displacements(template, modes, betas)
    arrays = {
        "vertex_ids": np.arange(len(template), dtype=np.int64),
        "template": template.cpu().numpy(),
        "shape_only_vertices": shaped.detach().cpu().numpy(),
        "signed_mode_displacement": contributions.detach().cpu().numpy(),
        "faces": np.asarray(model.faces, dtype=np.int64),
    }
    metadata = {"claim": "pre-articulation shape only; no anatomical classification"}
    if initial is not None:
        initial_betas = torch.as_tensor(initial["betas"], device=template.device, dtype=template.dtype)
        if initial_betas.shape != betas.shape:
            raise ValueError("Initial and fitted shape modes differ")
        initial_shape, _ = shape_mode_displacements(template, modes, initial_betas)
        arrays["initial_shape_only_vertices"] = initial_shape.detach().cpu().numpy()
        arrays["fit_minus_initial"] = (shaped - initial_shape).detach().cpu().numpy()
        metadata["prior_only_half_beta_max_abs_error"] = float((betas - initial_betas / 2).abs().max())
    if pairwise_radii is not None and not profile:
        raise ValueError("Pairwise radii require capture profiling")
    if profile:
        j, n, threshold = capture_response(body, payload, max_rows=max_rows, return_jacobians=True)
        profiled, spectrum = profile_shape_jacobian(j, n, rank_relative_threshold=threshold)
        _, _, vt = np.linalg.svd(profiled, full_matrices=profiled.shape[0] < profiled.shape[1])
        rank = spectrum["profiled_shape_rank"]
        null = vt[rank:].T
        modes_np = modes[..., :betas.numel()].cpu().numpy()
        hidden = modes_np @ null
        arrays["profiled_shape_jacobian"] = profiled
        arrays["unresolved_shape_directions"] = null
        arrays["unresolved_vertex_displacement_gain"] = (
            np.linalg.svd(hidden, compute_uv=False)[:, 0] if null.shape[1]
            else np.zeros(len(template))
        )
        metadata["capture_spectrum"] = spectrum
        metadata["capture_model"] = "pelvis-centered weak-perspective; all declared nuisance columns free"
        metadata["gain_claim"] = "local template displacement per unit unresolved beta; not uncertainty radius"
        if pairwise_radii is not None:
            names = ("observation_radius", "shape_radius", "nuisance_radius", "observation_remainder_radius")
            if len(pairwise_radii) != len(names):
                raise ValueError("Four explicit pairwise radii required")
            policy = dict(zip(names, map(float, pairwise_radii)))
            bounds = profiled_vertex_bounds(j, n, modes_np, rank_relative_threshold=threshold, **policy)
            for key in ("vertex_bound", "resolved_gain", "unresolved_gain", "unconditional_bound"):
                arrays["pairwise_" + key] = bounds[key]
            metadata["pairwise_radius_policy"] = policy
            metadata["profiled_observation_radius"] = bounds["profiled_observation_radius"]
            metadata["pairwise_bound_scope"] = "conditional numerical shape-only bound; supplied radii not calibrated here"
    return arrays, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--initial-parameters", type=Path)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--gender", choices=("neutral", "male", "female"), default="neutral")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--max-rows", type=int, default=512)
    parser.add_argument("--pairwise-radii", nargs=4, type=float,
                        metavar=("OBS", "SHAPE", "NUISANCE", "REMAINDER"),
                        help="Explicit pairwise Euclidean radii; no inferred defaults")
    args = parser.parse_args()
    if not 0 < args.max_rows <= 4096:
        parser.error("max-rows must be in 1..4096")
    if args.pairwise_radii is not None and not args.profile:
        parser.error("--pairwise-radii requires --profile")
    payload = json.loads(args.parameters.read_text())
    initial = json.loads(args.initial_parameters.read_text()) if args.initial_parameters else None
    body = BodyModel(model_path=args.model_path, gender=args.gender,
                     batch_size=len(payload["per_view"]) if args.profile else 1,
                     num_betas=len(payload["betas"]), device="cpu")
    arrays, metadata = inspect(body, payload, initial, profile=args.profile, max_rows=args.max_rows,
                               pairwise_radii=args.pairwise_radii)
    asset = args.model_path / "smplx" / f"SMPLX_{args.gender.upper()}.npz"
    metadata.update({"parameter_sha256": sha(args.parameters), "model_sha256": sha(asset),
                     "initial_parameter_sha256": sha(args.initial_parameters) if args.initial_parameters else None})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.savez_compressed(output, **arrays, metadata_json=np.asarray(json.dumps(metadata, allow_nan=False)))


if __name__ == "__main__":
    main()

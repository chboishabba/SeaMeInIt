#!/usr/bin/env python3
"""Read actual model shape modes and nuisance-profiled capture response.

No anatomical label is inferred. Vertex IDs are those of the loaded model.
This diagnostic never changes a fit or grants body authorization.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from avatar_model import BodyModel
from smii.body.multiview.identifiability import profile_shape_jacobian, profiled_vertex_bounds
from smii.body.multiview.capture_remainder import skeleton_capture
from smii.body.multiview.active_capture import CaptureBlock, rank_acquisitions
from smii.body.multiview.surface_observability import skeletal_surface_modes, length_observation
from smii.body.multiview.silhouette_support import (
    support_observation, addressed_surface_rows, calibrated_mask_observation,
)
from smii.pipelines.differential_fit import data_gradients, shape_mode_displacements
from smii.pipelines.fit_from_images import _REPROJECTION_JOINT_INDEX


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_response(body, payload, *, max_rows=512, return_jacobians=False, return_observation=False):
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
    if return_observation:
        return jacobian[:, :k], jacobian[:, k:], threshold, weighted.detach().cpu().numpy()
    if return_jacobians:
        return jacobian[:, :k], jacobian[:, k:], threshold
    return profile_shape_jacobian(jacobian[:, :k], jacobian[:, k:],
                                  rank_relative_threshold=threshold)


def load_acquisition_plan(path):
    """Read local boolean NPY masks once and bind their exact bytes."""
    plan = json.loads(path.read_text())
    entries = plan.get("acquired_masks", {})
    if not isinstance(entries, dict) or len(entries) > 16:
        raise ValueError("Expected at most sixteen acquired mask records")
    for spec in entries.values():
        mask_path = path.parent / spec["file"]
        with mask_path.open("rb") as stream:
            raw = stream.read(16*1024*1024+1)
        if len(raw) > 16*1024*1024 or not raw.startswith(b"\x93NUMPY"):
            raise ValueError("Expected a bounded local NPY mask")
        spec["mask_sha256"] = hashlib.sha256(raw).hexdigest()
        mask = np.load(io.BytesIO(raw), allow_pickle=False)
        if mask.dtype != np.bool_ or mask.ndim != 2:
            raise ValueError("Expected a boolean two-dimensional mask")
        spec["mask"] = mask
    return plan


def plan_capture_acquisition(plan, rest, basis, parents, mean_pose, modes,
                             current, current_bound, shape_radius, *, shaped=None, faces=None):
    """Compare explicitly calibrated hypothetical views and signed template spans."""
    targets = np.asarray(plan["vertex_ids"])
    tolerance = np.asarray(plan["tolerances"], dtype=float)
    if (targets.ndim != 1 or targets.dtype.kind not in "iu" or not len(targets)
            or len(targets) > 4096 or len(np.unique(targets)) != len(targets)
            or np.any(targets < 0) or np.any(targets >= len(modes))):
        raise ValueError("Invalid acquisition target vertex roster")
    acquired = [current]
    acquired_reports = {}
    for key, spec in plan.get("acquired_masks", {}).items():
        if shaped is None:
            raise ValueError("Acquired masks need complete template geometry")
        result = calibrated_mask_observation(
            shaped, modes, spec["mask"], spec["plane"], spec["scale"],
            spec["shift"], spec["axes"], base_shape_radius=shape_radius/2,
            support_error=spec["support_error"])
        rows = result["rows"]
        acquired.append(CaptureBlock(rows, np.empty((len(rows), 0)),
            result["observation_radius"], 0., result["pairwise_remainder"]))
        acquired_reports[key] = {
            "mask_sha256": spec.get("mask_sha256"),
            "measured_support": result["measured_support"].tolist(),
            "base_residual": result["base_residual"],
            "support_error": spec["support_error"],
            "pairwise_remainder": result["pairwise_remainder"],
        }
    candidates = {}
    support_reports = {}
    for key, spec in plan["candidates"].items():
        if spec["kind"] == "skeletal_view":
            radii = np.asarray(spec["base_nuisance_radii"], dtype=float)
            if radii.shape != (3,) or not np.isfinite(radii).all() or np.any(radii < 0):
                raise ValueError("Expected rotation, scale and shift base radii")
            rr, rs, rt = radii
            angles = np.asarray(spec["angles"], dtype=float).reshape(1, len(rest), 3) + mean_pose
            confidence = np.asarray(spec["confidence"], dtype=float)
            if np.any(confidence < 0) or not np.isfinite(confidence).all():
                raise ValueError("Invalid hypothetical confidence")
            _, jac, rem, _ = skeleton_capture(
                rest, basis, parents, angles, [spec["scale"]], [spec["shift"]],
                spec["joint_ids"], np.sqrt(confidence)[None, :],
                shape_radius=shape_radius/2, rotation_radius=rr, scale_radius=rs)
            k = modes.shape[-1]
            # A zero radius means the corresponding coordinates are calibrated
            # and cannot be profiled out as free nuisance directions.
            free = np.repeat([rr > 0, rs > 0, rt > 0], [3*len(rest), 1, 2])
            candidates[key] = CaptureBlock(jac[:, :k], jac[:, k:][:, free],
                spec["observation_radius"], 2*float(np.linalg.norm(radii)), rem)
        elif spec["kind"] == "silhouette_support":
            if shaped is None:
                raise ValueError("Silhouette support needs complete template geometry")
            support = support_observation(shaped, modes, spec["axes"],
                                          base_shape_radius=shape_radius/2)
            rows = support["rows"]
            candidates[key] = CaptureBlock(rows, np.empty((len(rows), 0)),
                spec["observation_radius"], 0., support["pairwise_remainder"])
            support_reports[key] = {
                "base_support": support["base_support"].tolist(),
                "coordinate_remainder": support["coordinate_remainder"].tolist(),
                "possible_support_counts": support["possible_support_counts"].tolist(),
            }
        elif spec["kind"] == "template_triangle_points":
            if faces is None:
                raise ValueError("Triangle observations need original template faces")
            rows = addressed_surface_rows(modes, faces, spec["face_ids"],
                                          spec["barycentric"], spec["axes"])
            candidates[key] = CaptureBlock(rows, np.empty((len(rows), 0)),
                spec["observation_radius"], 0., 0.)
        elif spec["kind"] == "template_distance":
            i, j = spec["vertices"]
            if (shaped is None or np.shape(shaped) != modes.shape[:2]
                    or type(i) is not int or type(j) is not int or i == j
                    or not 0 <= i < len(modes) or not 0 <= j < len(modes)):
                raise ValueError("Invalid neutral-template distance addresses")
            row, obs, rem = length_observation(shaped[j]-shaped[i], modes[j]-modes[i],
                base_shape_radius=shape_radius/2, pairwise_length_radius=spec["observation_radius"])
            candidates[key] = CaptureBlock(row, np.empty((1, 0)), obs, 0., rem)
        elif spec["kind"] == "template_points":
            ids = np.asarray(spec["vertex_ids"])
            axes = np.asarray(spec["axes"], dtype=float)
            if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not 0 < len(ids) <= 4096
                    or np.any(ids < 0) or np.any(ids >= len(modes))
                    or axes.shape != (len(ids), 3) or not np.isfinite(axes).all()
                    or not np.allclose(np.linalg.norm(axes, axis=1), 1., rtol=0, atol=1e-8)):
                raise ValueError("Invalid calibrated template point projections")
            rows = np.einsum("vc,vck->vk", axes, modes[ids])
            candidates[key] = CaptureBlock(rows, np.empty((len(ids), 0)),
                spec["observation_radius"], 0., 0.)
        elif spec["kind"] == "signed_template_span":
            i, j = spec["vertices"]
            axis = np.asarray(spec["axis"], dtype=float)
            if (type(i) is not int or type(j) is not int or i == j
                    or not 0 <= i < len(modes) or not 0 <= j < len(modes)
                    or axis.shape != (3,) or not np.isfinite(axis).all()
                    or not np.isclose(np.linalg.norm(axis), 1., rtol=0, atol=1e-8)):
                raise ValueError("Invalid signed template span")
            response = axis @ (modes[j] - modes[i])
            candidates[key] = CaptureBlock(response[None, :], np.empty((1, 0)),
                spec["observation_radius"], 0., 0.)
        else:
            raise ValueError("Unsupported acquisition kind")
    result = rank_acquisitions(modes[targets], tolerance, acquired, candidates,
        shape_radius=shape_radius, radius_floor=plan["radius_floor"],
        max_certificates=plan.get("max_certificates", 256),
        min_improvement=plan.get("min_improvement", 1e-9))
    # Preserve the previous analytic reference envelope on the same domain.
    # Candidate ranking is recomputed after this conservative intersection.
    base = np.minimum(result["baseline"], current_bound[targets])
    options = {key: np.minimum(base, value) for key, value in result["options"].items()}
    worst = {key: float(np.max(value/tolerance)) for key, value in options.items()}
    before = float(np.max(base/tolerance))
    useful = [key for key in options if before-worst[key] > plan.get("min_improvement", 1e-9)]
    chosen = min(useful, key=lambda key: (worst[key], float(np.mean(options[key]/tolerance)), key),
                 default=None)
    return {
        "acquisition_target_vertices": targets,
        "acquisition_target_tolerances": tolerance,
        "acquisition_baseline": base,
        "acquisition_candidate_bounds": (np.stack(list(options.values())) if options
                                         else np.empty((0, len(targets)))),
    }, {
        "scope": "fixed-frame conditional evidence; candidates hypothetical; no provider or body certification",
        "candidate_ids": list(options),
        "baseline_worst_ratio": before,
        "candidate_worst_ratios": worst,
        "selected": chosen,
        "silhouette_support_diagnostics": support_reports,
        "acquired_mask_diagnostics": acquired_reports,
    }


def analytic_capture_reference(body, payload, shaped, modes, provider_observation,
                               provider_jacobian, domain, acquisition_plan=None):
    """Ideal joint-chain bound at the loaded model; not a provider certificate.

    Domain: pairwise ideal observation radius; four base-centered radii for
    beta, axis-angle, scale and shift. Confidence weights are fixed.
    """
    model = body.model
    if getattr(model, "joint_mapper", None) is not None:
        raise ValueError("Analytic reference requires unmapped skeletal joint IDs")
    values = np.asarray(domain, dtype=float)
    if values.shape != (5,) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Five finite nonnegative analytic domain radii required")
    obs, rb, rr, rs, rt = map(float, values)
    views = payload["per_view"]
    report = payload["optimization_report"]
    names = report["observed_joint_names"]
    ids = [_REPROJECTION_JOINT_INDEX[name] for name in names]
    count = len(views)
    k = modes.shape[-1]
    # Only the root and 21 body joints are admitted. Extra vertex-selected
    # landmarks, joint remappers, hand/face pose and pose correctives are not
    # part of this skeletal observation.
    joints = 22
    regressor = model.J_regressor.detach().cpu().numpy()[:joints]
    parents = model.parents.detach().cpu().numpy()[:joints]
    mean_pose = model.pose_mean.detach().cpu().numpy()[:3*joints].reshape(joints, 3)
    rest = regressor @ shaped
    basis = np.einsum("jv,vck->jck", regressor, modes)
    angles = np.concatenate((
        np.asarray([v["global_orient"] for v in views], dtype=float).reshape(count, 1, 3),
        np.asarray([v["body_pose"] for v in views], dtype=float).reshape(count, joints-1, 3),
    ), axis=1) + mean_pose
    weights = np.sqrt(np.asarray([[o["confidences"].get(name, 1.) for name in names]
                                 for o in payload["observations"]], dtype=float))
    y, jac, remainder, endpoint = skeleton_capture(
        rest, basis, parents, angles,
        np.asarray(report["camera_scale"], dtype=float).reshape(count),
        np.asarray(report["camera_shift"], dtype=float).reshape(count, 2),
        ids, weights, shape_radius=rb, rotation_radius=rr, scale_radius=rs,
    )
    if y.shape != provider_observation.shape or jac.shape != provider_jacobian.shape:
        raise ValueError("Analytic reference and provider observation dimensions differ")
    bounds = profiled_vertex_bounds(
        jac[:, :k], jac[:, k:], modes, observation_radius=obs,
        shape_radius=2*rb, nuisance_radius=2*float(np.linalg.norm([rr, rs, rt])),
        observation_remainder_radius=remainder,
    )
    arrays = {
        "analytic_reference_observation": y,
        "analytic_reference_jacobian": jac,
        "analytic_endpoint_remainder_by_joint": endpoint,
        "analytic_reference_vertex_bound": bounds["vertex_bound"],
    }
    metadata = {
        "scope": "ideal SO(3) skeletal observation only; no provider-wide or anatomical certificate",
        "domain": dict(zip(("pairwise_reference_observation", "base_shape", "base_rotation",
                             "base_scale", "base_shift"), map(float, values))),
        "pairwise_reference_remainder": remainder,
        "provider_base_observation_difference_l2": float(np.linalg.norm(y-provider_observation)),
        "provider_base_jacobian_difference_frobenius": float(np.linalg.norm(jac-provider_jacobian)),
        "profiled_observation_radius": bounds["profiled_observation_radius"],
        "profiled_shape_rank": bounds["spectrum"]["profiled_shape_rank"],
    }
    blind = skeletal_surface_modes(basis, modes, parents,
        relative_threshold=max(1e-10, 100*float(torch.finfo(body.dtype).eps)))
    for key in ("singular_values", "weak_directions", "vertex_gain", "raw_vertex_gain",
                "worst_direction", "worst_surface_displacement", "fixed_pose_path_gain"):
        arrays["skeleton_weak_" + key] = blind[key]
    metadata["skeletal_surface_observability"] = {
        "scope": "numerical near-null subspace of pelvis-centred rest joints; fixed identical poses",
        "rank": blind["rank"], "threshold": blind["threshold"],
        "centered_response_gain": blind["centered_response_gain"],
        "worst_relative_surface_vertex": blind["worst_vertex"],
        "vertex_gain_frame": "relative to root joint; raw_vertex_gain retains translation",
    }
    if acquisition_plan is not None:
        free = np.repeat([rr > 0, rs > 0, rt > 0], [count*3*joints, count, count*2])
        current = CaptureBlock(jac[:, :k], jac[:, k:][:, free], obs,
                               2*float(np.linalg.norm([rr, rs, rt])), remainder)
        extra, report = plan_capture_acquisition(acquisition_plan, rest, basis, parents,
            mean_pose, modes, current, bounds["vertex_bound"], 2*rb, shaped=shaped,
            faces=np.asarray(model.faces))
        arrays.update(extra)
        metadata["acquisition"] = report
    return arrays, metadata


def inspect(body, payload, initial=None, *, profile=False, max_rows=512, pairwise_radii=None,
            analytic_domain=None, acquisition_plan=None):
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
    if acquisition_plan is not None and analytic_domain is None:
        raise ValueError("Acquisition planning requires an analytic domain")
    if (pairwise_radii is not None or analytic_domain is not None) and not profile:
        raise ValueError("Capture bounds require capture profiling")
    if profile:
        j, n, threshold, provider_observation = capture_response(
            body, payload, max_rows=max_rows, return_observation=True)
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
        if analytic_domain is not None:
            reference_arrays, reference_metadata = analytic_capture_reference(
                body, payload, arrays["shape_only_vertices"], modes_np,
                provider_observation, np.concatenate((j, n), axis=1), analytic_domain,
                acquisition_plan=acquisition_plan)
            arrays.update(reference_arrays)
            metadata["analytic_capture_reference"] = reference_metadata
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
    parser.add_argument("--analytic-domain", nargs=5, type=float,
                        metavar=("OBS", "BETA", "ROT", "SCALE", "SHIFT"),
                        help="Ideal skeletal pairwise observation radius and four base-centered radii")
    parser.add_argument("--acquisition-plan", type=Path,
                        help="Local JSON hypothetical views and garment-relevant vertex targets")
    args = parser.parse_args()
    if args.acquisition_plan is not None and args.analytic_domain is None:
        parser.error("--acquisition-plan requires --analytic-domain")
    if not 0 < args.max_rows <= 4096:
        parser.error("max-rows must be in 1..4096")
    if (args.pairwise_radii is not None or args.analytic_domain is not None) and not args.profile:
        parser.error("capture bounds require --profile")
    payload = json.loads(args.parameters.read_text())
    initial = json.loads(args.initial_parameters.read_text()) if args.initial_parameters else None
    body = BodyModel(model_path=args.model_path, gender=args.gender,
                     batch_size=len(payload["per_view"]) if args.profile else 1,
                     num_betas=len(payload["betas"]), device="cpu")
    arrays, metadata = inspect(body, payload, initial, profile=args.profile, max_rows=args.max_rows,
                               pairwise_radii=args.pairwise_radii, analytic_domain=args.analytic_domain,
                               acquisition_plan=(load_acquisition_plan(args.acquisition_plan)
                                                 if args.acquisition_plan is not None else None))
    asset = args.model_path / "smplx" / f"SMPLX_{args.gender.upper()}.npz"
    metadata.update({"parameter_sha256": sha(args.parameters), "model_sha256": sha(asset),
                     "initial_parameter_sha256": sha(args.initial_parameters) if args.initial_parameters else None,
                     "acquisition_plan_sha256": sha(args.acquisition_plan) if args.acquisition_plan else None})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.savez_compressed(output, **arrays, metadata_json=np.asarray(json.dumps(metadata, allow_nan=False)))


if __name__ == "__main__":
    main()

"""Quantitative shape identifiability referee via singular value spectrum analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .camera import CameraModel, FloatArray


@dataclass(frozen=True)
class IdentifiabilitySpectrum:
    """Singular value spectrum and condition metrics for a camera configuration."""

    camera_count: int
    landmark_count: int
    shape_components: int
    singular_values: tuple[float, ...]
    condition_number: float
    effective_rank: int
    min_singular_value: float
    max_singular_value: float
    depth_uncertainty: float  # 1 / min_singular_value

    def to_dict(self) -> dict[str, object]:
        return {
            "camera_count": self.camera_count,
            "landmark_count": self.landmark_count,
            "shape_components": self.shape_components,
            "singular_values": [round(float(s), 4) for s in self.singular_values],
            "condition_number": round(float(self.condition_number), 2),
            "effective_rank": self.effective_rank,
            "min_singular_value": round(float(self.min_singular_value), 6),
            "max_singular_value": round(float(self.max_singular_value), 4),
            "depth_uncertainty": round(float(self.depth_uncertainty), 4),
        }


def compute_shape_jacobian(
    cameras: Sequence[CameraModel],
    mean_points: FloatArray,
    shape_bases: FloatArray,
) -> FloatArray:
    """Compute analytical shape Jacobian J_beta = d(2D_pixels) / d(beta).

    Parameters
    ----------
    cameras : Sequence[CameraModel]
        Calibrated camera models.
    mean_points : FloatArray
        (P, 3) canonical landmark coordinates in world space.
    shape_bases : FloatArray
        (P, 3, K) landmark displacement vectors per shape parameter.

    Returns
    -------
    FloatArray
        (2 * len(cameras) * P, K) stacked Jacobian matrix.
    """
    pts = np.asarray(mean_points, dtype=np.float64)
    bases = np.asarray(shape_bases, dtype=np.float64)
    P = len(pts)
    K = bases.shape[2]

    rows: list[np.ndarray] = []

    for cam in cameras:
        R, t = cam.R, cam.t
        fx, fy = cam.K[0, 0], cam.K[1, 1]

        # Camera frame coordinates: X_c = pts @ R.T + t
        pts_cam = pts @ R.T + t

        for p in range(P):
            x_c, y_c, z_c = pts_cam[p, 0], pts_cam[p, 1], pts_cam[p, 2]
            z_c = max(z_c, 1e-4)
            z_sq = z_c * z_c

            # d(u, v) / d(X_cam, Y_cam, Z_cam)
            d_pix_d_cam = np.array(
                [
                    [fx / z_c, 0.0, -fx * x_c / z_sq],
                    [0.0, fy / z_c, -fy * y_c / z_sq],
                ],
                dtype=np.float64,
            )

            # d(X_cam) / d(beta) = R @ bases[p, :, :] -> shape (3, K)
            d_cam_d_beta = R @ bases[p, :, :]

            # d(pix) / d(beta) = d_pix_d_cam @ d_cam_d_beta -> shape (2, K)
            j_p = d_pix_d_cam @ d_cam_d_beta
            rows.append(j_p)

    return np.vstack(rows) if rows else np.empty((0, K), dtype=np.float64)


def analyze_identifiability(
    cameras: Sequence[CameraModel],
    mean_points: FloatArray,
    shape_bases: FloatArray,
    rank_relative_threshold: float = 1e-4,
) -> IdentifiabilitySpectrum:
    """Analyze singular value spectrum, condition number, and depth uncertainty."""
    J = compute_shape_jacobian(cameras, mean_points, shape_bases)
    if J.size == 0 or J.shape[0] < J.shape[1]:
        return IdentifiabilitySpectrum(
            camera_count=len(cameras),
            landmark_count=len(mean_points),
            shape_components=shape_bases.shape[2] if shape_bases.ndim == 3 else 0,
            singular_values=(),
            condition_number=float("inf"),
            effective_rank=0,
            min_singular_value=0.0,
            max_singular_value=0.0,
            depth_uncertainty=float("inf"),
        )

    s = np.linalg.svd(J, compute_uv=False)
    max_s = float(s[0])
    min_s = float(s[-1])
    cond = max_s / max(min_s, 1e-12)
    cutoff = max_s * rank_relative_threshold
    eff_rank = int(np.sum(s > cutoff))
    uncertainty = 1.0 / max(min_s, 1e-12)

    return IdentifiabilitySpectrum(
        camera_count=len(cameras),
        landmark_count=len(mean_points),
        shape_components=int(shape_bases.shape[2]),
        singular_values=tuple(float(v) for v in s),
        condition_number=cond,
        effective_rank=eff_rank,
        min_singular_value=min_s,
        max_singular_value=max_s,
        depth_uncertainty=uncertainty,
    )


def linear_consumer_uncertainty(
    observation_jacobian: FloatArray,
    consumer_jacobian: FloatArray,
    *,
    observation_radius: float,
    parameter_radius: float,
    rank_relative_threshold: float = 1e-4,
) -> dict[str, float | int]:
    """Bound a linearized consumer difference, retaining unresolved directions.

    Radii bound differences between two admissible candidates, not noise on
    one observation. Include camera/pose nuisance columns in both matrices
    when those quantities are uncertain. Nonlinear remainder is not covered.
    """
    j = np.asarray(observation_jacobian, dtype=np.float64)
    q = np.asarray(consumer_jacobian, dtype=np.float64)
    if (j.ndim != 2 or q.ndim != 2 or j.shape[1] != q.shape[1]
            or not j.shape[1] or not q.shape[0]
            or not np.isfinite(j).all() or not np.isfinite(q).all()):
        raise ValueError("invalid observation or consumer Jacobian")
    if (not np.isfinite([observation_radius, parameter_radius, rank_relative_threshold]).all()
            or min(observation_radius, parameter_radius) < 0
            or not 0 < rank_relative_threshold < 1):
        raise ValueError("invalid uncertainty policy")
    if j.shape[0]:
        _, singular, vt = np.linalg.svd(j, full_matrices=j.shape[0] < j.shape[1])
        rank = int(np.count_nonzero(singular > singular[0] * rank_relative_threshold))
    else:
        singular = np.empty(0)
        vt = np.eye(j.shape[1])
        rank = 0
    resolved = q @ vt[:rank].T
    unresolved = q @ vt[rank:].T
    gain = float(np.linalg.norm(resolved / singular[:rank], ord=2)) if rank else 0.0
    hidden_gain = float(np.linalg.norm(unresolved, ord=2)) if unresolved.size else 0.0
    bound = min(
        gain * observation_radius + hidden_gain * parameter_radius,
        float(np.linalg.norm(q, ord=2)) * parameter_radius,
    )
    if not np.isfinite([gain, hidden_gain, bound]).all():
        raise ValueError("nonfinite consumer uncertainty")
    return {
        "effective_rank": rank,
        "parameter_dimension": j.shape[1],
        "resolved_gain": gain,
        "unresolved_gain": hidden_gain,
        "linearized_consumer_bound": bound,
    }


def profile_shape_jacobian(
    shape_jacobian: FloatArray, nuisance_jacobian: FloatArray,
    *, rank_relative_threshold: float = 1e-10,
) -> tuple[FloatArray, dict[str, object]]:
    """Remove the locally free camera/pose response space from shape evidence.

    This is an SVD diagnostic of the declared linearization, not a nonlinear
    identification certificate. Truncated nuisance directions remain a
    numerical residual; do not treat the reported rank as a hard guarantee.
    """
    j = np.asarray(shape_jacobian, dtype=np.float64)
    n = np.asarray(nuisance_jacobian, dtype=np.float64)
    if (j.ndim != 2 or n.ndim != 2 or j.shape[0] != n.shape[0]
            or not j.shape[0] or not j.shape[1]
            or not np.isfinite(j).all() or not np.isfinite(n).all()
            or not 0 < rank_relative_threshold < 1):
        raise ValueError("invalid shape/nuisance Jacobians")
    if n.shape[1]:
        u, singular, _ = np.linalg.svd(n, full_matrices=False)
        cutoff = singular[0] * rank_relative_threshold
        rank = int(np.count_nonzero(singular > cutoff))
        retained = u[:, :rank]
        profiled = j - retained @ (retained.T @ j)
        omitted = float(singular[rank]) if rank < len(singular) else 0.
    else:
        rank = 0
        profiled = j.copy()
        omitted = 0.
    shape_singular = np.linalg.svd(j, compute_uv=False)
    profiled_singular = np.linalg.svd(profiled, compute_uv=False)
    # Use the original response scale, otherwise roundoff after complete
    # nuisance cancellation can manufacture a full apparent rank.
    cutoff_shape = float(shape_singular[0]) * rank_relative_threshold
    return profiled, {
        "nuisance_rank": rank,
        "omitted_nuisance_operator_norm": omitted,
        "shape_singular_values": shape_singular.tolist(),
        "profiled_shape_singular_values": profiled_singular.tolist(),
        "profiled_shape_rank": int(np.count_nonzero(profiled_singular > cutoff_shape)),
        "shape_parameter_count": j.shape[1],
        "relative_threshold": rank_relative_threshold,
    }



def profiled_vertex_bounds(
    shape_jacobian, nuisance_jacobian, shape_modes, *,
    observation_radius, shape_radius, nuisance_radius, observation_remainder_radius,
    rank_relative_threshold=1e-10,
):
    """Bound each vertex's shape-only displacement for a pair of candidates.

    All radii use Euclidean norms in the declared weighted observation and
    parameter coordinates. The remainder bounds the error of the *difference*
    linearization. Shape modes are the actual linear template displacement
    map (V, 3, K); this is not a posed-mesh or anatomical acceptance bound.
    Floating SVD is numerical evidence, not an interval-arithmetic certificate.
    """
    j = np.asarray(shape_jacobian, dtype=float)
    n = np.asarray(nuisance_jacobian, dtype=float)
    q = np.asarray(shape_modes, dtype=float)
    radii = np.asarray([observation_radius, shape_radius, nuisance_radius,
                        observation_remainder_radius], dtype=float)
    if radii.shape != (4,) or not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError("explicit finite nonnegative pairwise radii required")
    profiled, spectrum = profile_shape_jacobian(
        j, n, rank_relative_threshold=rank_relative_threshold)
    if (q.ndim != 3 or q.shape[1:] != (3, j.shape[1]) or not len(q)
            or not np.isfinite(q).all()):
        raise ValueError("invalid linear template vertex modes")
    _, s, vt = np.linalg.svd(profiled, full_matrices=profiled.shape[0] < profiled.shape[1])
    rank = spectrum["profiled_shape_rank"]
    budget = float(radii[0] + radii[3]
                   + spectrum["omitted_nuisance_operator_norm"] * radii[2])
    visible = q @ vt[:rank].T
    hidden = q @ vt[rank:].T

    def gain(a):
        return np.linalg.svd(a, compute_uv=False)[:, 0] if a.shape[-1] else np.zeros(len(q))

    resolved_gain = gain(visible / s[:rank])
    unresolved_gain = gain(hidden)
    unconditional = gain(q) * radii[1]
    bound = np.minimum(unconditional, resolved_gain * budget + unresolved_gain * radii[1])
    if not np.isfinite(bound).all() or not np.isfinite(budget):
        raise ValueError("nonfinite profiled vertex bound")
    return {
        "vertex_bound": bound,
        "resolved_gain": resolved_gain,
        "unresolved_gain": unresolved_gain,
        "unconditional_bound": unconditional,
        "profiled_observation_radius": budget,
        "spectrum": spectrum,
    }


__all__ = [
    "profiled_vertex_bounds",
    "profile_shape_jacobian",
    "linear_consumer_uncertainty",
    "IdentifiabilitySpectrum",
    "analyze_identifiability",
    "compute_shape_jacobian",
]

"""Reopen compact ROM reductions at an explicit material point or edge.

A query is on the declared ordered basis carrier, never nearest geometry.
Mean terms are additive. Peaks and variance are distinct nonlinear consumers.
"""
from __future__ import annotations

import hashlib
from dataclasses import asdict
from typing import Mapping, Sequence

import numpy as np

from .aggregation import MovementTerm, RomAggregation
from .basis import KernelProjector


def matrix_digest(matrix: np.ndarray) -> str:
    array = np.ascontiguousarray(matrix, dtype="<f8")
    h = hashlib.sha256()
    h.update(np.asarray(array.shape, dtype="<i8").tobytes())
    h.update(array.tobytes())
    return h.hexdigest()


def reduction_payload(aggregation: RomAggregation, projector: KernelProjector) -> dict:
    return {
        "schema": "smii.pointwise_rom_reduction.v1",
        "basis_matrix_sha256": matrix_digest(projector.basis.matrix),
        "vertex_count": projector.vertex_count,
        "component_count": projector.component_count,
        "peak_policy": "all_admitted_including_zero_measure",
        "weight_policy": "base_measure_times_task_multiplier",
        "fields": {
            name: [asdict(term) for term in terms]
            for name, terms in aggregation.movement_terms.items()
        },
        "rejected": [
            {"ordinal": ordinal, "pose_id": pose, "reason_ids": reasons}
            for ordinal, pose, reasons in aggregation.rejected_movements
        ],
    }


def _point_row(matrix, indices, barycentric):
    idx = np.asarray(indices)
    w = np.asarray(barycentric, dtype=float)
    if (idx.ndim != 1 or idx.dtype.kind not in "iu" or not len(idx)
            or len(set(idx.tolist())) != len(idx)
            or idx.min() < 0 or idx.max() >= len(matrix)
            or w.shape != idx.shape or not np.isfinite(w).all()
            or np.any(w < 0) or not np.isclose(w.sum(), 1., rtol=0, atol=1e-12)):
        raise ValueError("invalid explicit material coordinates")
    return w @ matrix[idx]


def _reduce(terms: Sequence[MovementTerm], values: np.ndarray) -> dict:
    if not terms or values.shape != (len(terms),) or not np.isfinite(values).all():
        raise ValueError("missing or nonfinite movement values")
    weights = np.asarray([t.effective_weight for t in terms], dtype=float)
    total = float(weights.sum())
    if not np.isfinite(weights).all() or np.any(weights < 0) or not np.isfinite(total) or total <= 0:
        raise ValueError("invalid admitted measure")
    normalized = weights / total
    credits = normalized * values
    mean = float(credits.sum())
    variance_credits = normalized * (values - mean) ** 2
    peak = float(values.max())
    # Retain ties rather than inventing a unique peak cause.
    rows = [
        {
            "ordinal": term.ordinal, "pose_id": term.pose_id,
            "base_weight": term.base_weight, "task_weight": term.task_weight,
            "effective_weight": term.effective_weight,
            "normalized_weight": float(normalized[i]),
            "value": float(values[i]),
            "mean_contribution": float(credits[i]),
            "variance_contribution": float(variance_credits[i]),
            "attains_peak": bool(values[i] == peak),
        }
        for i, term in enumerate(terms)
    ]
    variance = float(variance_credits.sum())
    if not np.isfinite([mean, variance, peak]).all():
        raise ValueError("nonfinite reopened statistics")
    return {"mean": mean, "variance": variance, "peak": peak,
            "total_weight": total, "movements": rows}


def reopen_point(
    payload: Mapping, projector: KernelProjector, field: str,
    indices: Sequence[int], barycentric: Sequence[float],
    *, edge_difference: bool = False,
    vertex_error_bounds=None,
) -> dict:
    """Evaluate sample-wise before reduction, including interpolation.

    The edge consumer matches aggregate_fields' absolute endpoint difference,
    not the difference of aggregated peaks. No global decision causality claim.
    """
    matrix = projector.basis.matrix
    if (payload.get("schema") != "smii.pointwise_rom_reduction.v1"
            or payload.get("basis_matrix_sha256") != matrix_digest(matrix)):
        raise ValueError("reduction does not match the supplied basis")
    terms = [MovementTerm(**entry) for entry in payload["fields"][field]]
    coeffs = np.asarray([term.coefficients for term in terms], dtype=float)
    if coeffs.shape != (len(terms), projector.component_count):
        raise ValueError("invalid retained coefficient dimensions")
    row = _point_row(matrix, indices, barycentric)
    values = coeffs @ row
    if edge_difference:
        if len(indices) != 2 or len(set(indices)) != 2:
            raise ValueError("edge difference requires two distinct endpoints")
        values = np.abs(coeffs @ (matrix[indices[0]] - matrix[indices[1]]))
    result = _reduce(terms, values)
    result.update({
        "field": field, "indices": list(indices),
        "barycentric": list(barycentric),
        "consumer": "samplewise_absolute_edge_difference" if edge_difference else "samplewise_point",
    })
    if vertex_error_bounds is not None:
        bounds = np.asarray(vertex_error_bounds,dtype=float)
        if (bounds.shape != (len(terms),projector.vertex_count)
                or not np.isfinite(bounds).all() or np.any(bounds < 0)):
            raise ValueError("invalid same-carrier residual bounds")
        if edge_difference:
            errors = bounds[:,indices[0]] + bounds[:,indices[1]]
        else:
            errors = bounds[:,np.asarray(indices)] @ np.asarray(barycentric,dtype=float)
        result["samplewise_absolute_error_bounds"] = errors.tolist()
        result["consumer_intervals"] = samplewise_consumer_bounds(
            values,errors,[t.effective_weight for t in terms])
    return result


def projection_error_samples(matrix, coefficients, source_values):
    """Measured absolute reconstruction residual on the same finite carrier.

    One row per admitted movement. Source must be the actual uncompressed
    field in the same ordering and units; this is not a continuous bound.
    """
    b = np.asarray(matrix, dtype=float)
    c = np.asarray(coefficients, dtype=float)
    f = np.asarray(source_values, dtype=float)
    if (b.ndim != 2 or c.ndim != 2 or f.shape != (c.shape[0],b.shape[0])
            or c.shape[1] != b.shape[1] or not f.size
            or not all(np.isfinite(a).all() for a in (b,c,f))):
        raise ValueError("inconsistent projection/source arrays")
    err = np.abs(f - c @ b.T)
    if not np.isfinite(err).all():
        raise ValueError("nonfinite reconstruction residual")
    return err


def samplewise_consumer_bounds(values, errors, weights):
    """Finite mean/peak/variance intervals for supplied absolute error bounds.

    Peaks include all samples, even those with zero task weight.
    Variance uses the weighted pairwise identity via a centered L2 bound.
    Floating-point evaluation, not interval-arithmetic roundoff certification.
    """
    v,e,w = (np.asarray(a,dtype=float) for a in (values,errors,weights))
    if (v.ndim != 1 or not v.size or e.shape != v.shape or w.shape != v.shape
            or not all(np.isfinite(a).all() for a in (v,e,w))
            or np.any(e < 0) or np.any(w < 0) or not np.isfinite(w.sum()) or w.sum() <= 0):
        raise ValueError("invalid samplewise error or measure")
    w = w/w.sum()
    mean = float(w @ v)
    mean_error = float(w @ e)
    std = float(np.sqrt(w @ (v-mean)**2))
    std_error = float(np.sqrt(w @ e**2))
    result = {"mean":(mean-mean_error,mean+mean_error),
              "peak":(float(np.max(v-e)),float(np.max(v+e))),
              "variance":(max(0.,std-std_error)**2,(std+std_error)**2)}
    if not np.isfinite(list(result.values())).all():
        raise ValueError("nonfinite consumer bounds")
    return result

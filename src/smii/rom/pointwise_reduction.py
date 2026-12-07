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
    return result

"""Material-domain geometry, not anatomical registration or receipt authority.

Proof: DASHI.Geometry.SeaMeInItMorphologyHyperfabricExact and MaterialFibreExact.
All coordinates are in the caller's declared frame; no inferred units or axes.
"""
from __future__ import annotations

import numpy as np


def vertices_array(vertices):
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or not len(v) or not np.isfinite(v).all():
        raise ValueError("expected finite nonempty Nx3 vertices")
    return v


def triangles(vertices, faces):
    v = vertices_array(vertices)
    f = np.asarray(faces)
    if (f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= len(v)):
        raise ValueError("invalid triangular indices")
    return v[f]


def frame(tri):
    e = tri[:, 1] - tri[:, 0]
    f = tri[:, 2] - tri[:, 0]
    cross = np.cross(e, f)
    area2 = np.linalg.norm(cross, axis=1)
    lengths = np.linalg.norm(e, axis=1) * np.linalg.norm(f, axis=1)
    valid = np.isfinite(area2) & np.isfinite(lengths) & (lengths > 0)
    valid &= area2 > 1e-12 * lengths
    return e, f, cross, area2, valid


def surface_shape(vertices, faces):
    """Area-integrated covariance, invariant to vertex sampling and similarity."""
    t = triangles(vertices, faces)
    origin = t[0, 0].copy()
    t = t - origin
    _, _, _, area2, valid = frame(t)
    if not valid.all():
        raise ValueError("degenerate or nonfinite surface triangle")
    w = area2 / 2
    area = float(w.sum())
    s = t.sum(axis=1)
    centroid = np.einsum("n,ni->i", w, s) / (3 * area)
    second = (np.einsum("n,ni,nj->ij", w, s, s)
              + np.einsum("n,nki,nkj->ij", w, t, t)) / (12 * area)
    cov = second - np.outer(centroid, centroid)
    trace = float(np.trace(cov))
    if not np.isfinite(trace) or trace <= 0 or not np.isfinite(cov).all():
        raise ValueError("invalid covariance")
    eig = np.linalg.eigvalsh(cov)[::-1]
    return {"area": area, "centroid": (centroid + origin).tolist(),
            "axis_span": np.ptp(t.reshape(-1, 3), axis=0).tolist(),
            "covariance_eigenvalue_ratios": (eig / eig[0]).tolist(),
            "similarity_trace_ratio": float(np.sum((cov / trace) ** 2))}


def deformation_stretches(reference, posed, faces):
    """Two singular values of the material triangle map; no global injectivity claim.

    Reference and posed vertices must already have shared material identities.
    A rank loss returns zero stretch rather than masquerading as a rotation.
    """
    a = triangles(reference, faces)
    b = triangles(posed, faces)
    if np.shape(reference) != np.shape(posed):
        raise ValueError("material vertex count changed")
    e, f, _, area2, valid = frame(a)
    if not valid.all():
        raise ValueError("singular reference triangle")
    length = np.linalg.norm(e, axis=1)
    # R is the reference tangent coordinate matrix of the two material edges.
    r = np.zeros((len(a), 2, 2))
    r[:, 0, 0] = length
    r[:, 0, 1] = np.einsum("ni,ni->n", e, f) / length
    r[:, 1, 1] = area2 / length
    tangent = np.stack((b[:, 1] - b[:, 0], b[:, 2] - b[:, 0]), axis=2)
    gradient = tangent @ np.linalg.inv(r)
    if not np.isfinite(gradient).all():
        raise ValueError("nonfinite deformation gradient")
    return np.linalg.svd(gradient, compute_uv=False)


def same_ordered_geometry(source, target, source_faces, target_faces, *, tolerance):
    """Conservative same-frame representation check, not proof of anatomical identity."""
    a, b = vertices_array(source), vertices_array(target)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("invalid tolerance")
    if source_faces is None or target_faces is None or a.shape != b.shape:
        return False
    triangles(a, source_faces)
    triangles(b, target_faces)
    if not np.array_equal(source_faces, target_faces):
        return False
    return bool(np.max(np.linalg.norm(a - b, axis=1)) <= tolerance)


def material_anchor(vertices, faces, samples, *, max_pairs=250_000_000):
    """Bounded exhaustive closest closed triangle, then tangent/normal residual.

    Returns face IDs, normalized barycentric coordinates, local residual and
    anchor distance. These are geometric candidates only, never anatomy.
    """
    t = triangles(vertices, faces)
    p = vertices_array(samples)
    if len(t) * len(p) > max_pairs:
        raise ValueError("material acquisition pair budget exceeded")
    e, f, normal, area2, valid = frame(t)
    if not valid.all():
        raise ValueError("singular material chart")
    n = normal / area2[:, None]
    ee = np.einsum("ni,ni->n", e, e)
    ef = np.einsum("ni,ni->n", e, f)
    ff = np.einsum("ni,ni->n", f, f)
    det = area2 ** 2
    ids, weights, residuals, distances = [], [], [], []
    rows = np.arange(len(t))
    for sample in p:
        d = sample - t[:, 0]
        u = np.einsum("ni,ni->n", d, e)
        v = np.einsum("ni,ni->n", d, f)
        b = (ff * u - ef * v) / det
        c = (ee * v - ef * u) / det
        w = np.column_stack((1 - b - c, b, c))
        best = np.einsum("ni,nij->nj", w, t)
        dist = np.sum((sample - best) ** 2, axis=1)
        dist[np.any(w < 0, axis=1)] = np.inf
        for i, j in ((0, 1), (1, 2), (2, 0)):
            edge = t[:, j] - t[:, i]
            alpha = np.clip(np.einsum("ni,ni->n", sample - t[:, i], edge)
                            / np.einsum("ni,ni->n", edge, edge), 0, 1)
            q = t[:, i] + alpha[:, None] * edge
            ds = np.sum((sample - q) ** 2, axis=1)
            better = ds < dist
            ws = np.zeros_like(w)
            ws[rows, i] = 1 - alpha
            ws[rows, j] = alpha
            w[better] = ws[better]
            best[better] = q[better]
            dist[better] = ds[better]
        k = int(np.argmin(dist))
        delta = sample - best[k]
        frame_k = np.column_stack((e[k], f[k], n[k]))
        ids.append(k)
        weights.append(w[k])
        residuals.append(np.linalg.solve(frame_k, delta))
        distances.append(np.sqrt(dist[k]))
    result = tuple(np.asarray(x) for x in (ids, weights, residuals, distances))
    if not all(np.isfinite(x).all() for x in result):
        raise ValueError("nonfinite material acquisition")
    return result


def reopen_material(vertices, faces, ids, weights, residual):
    """Lift points using an explicitly ordered face chart and local residual."""
    t = triangles(vertices, faces)
    ids = np.asarray(ids)
    w, r = np.asarray(weights, dtype=float), np.asarray(residual, dtype=float)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids)
            or ids.min() < 0 or ids.max() >= len(t)
            or w.shape != (len(ids), 3) or r.shape != w.shape
            or not np.isfinite(w).all() or not np.isfinite(r).all()
            or np.any(w < 0) or np.any(w > 1)
            or not np.allclose(w.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("invalid material coordinates")
    t = t[ids]
    e, f, cross, area2, valid = frame(t)
    if not valid.all():
        raise ValueError("singular material chart")
    result = (np.einsum("ni,nij->nj", w, t) + r[:, :1] * e
              + r[:, 1:2] * f + r[:, 2:] * cross / area2[:, None])
    return vertices_array(result)

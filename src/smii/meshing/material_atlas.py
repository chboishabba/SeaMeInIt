"""Exact-in-model affine overlap transport on ordered material triangles.

The caller establishes common source face identity. No spatial nearest-point
identification, arbitrary remesh correspondence, or full atlas coverage.
"""
from dataclasses import dataclass
import hashlib
import numpy as np


@dataclass(frozen=True)
class MaterialChart:
    carrier_id: str
    source_face: int
    source_corners: tuple[int, int, int]
    xy: np.ndarray

    def __post_init__(self):
        corners = tuple(self.source_corners)
        xy = np.array(self.xy, dtype=float, copy=True)
        if (not isinstance(self.carrier_id,str) or not self.carrier_id
                or not isinstance(self.source_face, (int, np.integer)) or self.source_face < 0
                or len(corners) != 3 or len(set(corners)) != 3
                or any(not isinstance(i, (int, np.integer)) or i < 0 for i in corners)
                or xy.shape != (3, 2) or not np.isfinite(xy).all()):
            raise ValueError("invalid ordered material triangle")
        matrix = (xy[1:] - xy[0]).T
        singular = np.linalg.svd(matrix, compute_uv=False)
        if singular[-1] <= 1e-12 * singular[0]:
            raise ValueError("singular or ill-conditioned material chart")
        xy.setflags(write=False)
        object.__setattr__(self, "xy", xy)
        object.__setattr__(self, "source_corners", corners)

    def transition_to(self, other):
        if (self.carrier_id != other.carrier_id or self.source_face != other.source_face
                or set(self.source_corners) != set(other.source_corners)):
            raise ValueError("no established common face/corner identity")
        target = other.xy[[other.source_corners.index(i) for i in self.source_corners]]
        a = (self.xy[1:] - self.xy[0]).T
        b = (target[1:] - target[0]).T
        j = np.linalg.solve(a.T, b.T).T
        return AffineOverlap(j, target[0] - j @ self.xy[0])


@dataclass(frozen=True)
class AffineOverlap:
    jacobian: np.ndarray
    offset: np.ndarray

    def __post_init__(self):
        j = np.array(self.jacobian, dtype=float, copy=True)
        t = np.array(self.offset, dtype=float, copy=True)
        if (j.shape != (2, 2) or t.shape != (2,)
                or not np.isfinite(j).all() or not np.isfinite(t).all()):
            raise ValueError("invalid affine overlap")
        singular = np.linalg.svd(j, compute_uv=False)
        if singular[-1] <= 1e-12 * singular[0]:
            raise ValueError("singular overlap")
        j.setflags(write=False)
        t.setflags(write=False)
        object.__setattr__(self, "jacobian", j)
        object.__setattr__(self, "offset", t)

    def point(self, x):
        return self.jacobian @ np.asarray(x, dtype=float) + self.offset

    def tangent(self, v):
        return self.jacobian @ np.asarray(v, dtype=float)

    def covector(self, p):
        return np.linalg.solve(self.jacobian.T, np.asarray(p, dtype=float))

    def metric(self, g):
        inv = np.linalg.inv(self.jacobian)
        return inv.T @ np.asarray(g, dtype=float) @ inv

    @property
    def orientation(self):
        return int(np.linalg.slogdet(self.jacobian)[0])

    def then(self, other):
        return AffineOverlap(other.jacobian @ self.jacobian,
                             other.jacobian @ self.offset + other.offset)

    def inverse(self):
        inv = np.linalg.inv(self.jacobian)
        return AffineOverlap(inv, -inv @ self.offset)


def material_charts_for_cut(reference_vertices, source_faces, cut_chart, uv_m):
    """Construct overlap charts from the existing cut-corner geometry.

    Source hash binds the actual reference geometry and ordered incidence;
    it is not a posed-mesh hash or a claim of cross-remesh identity.
    Different source carriers need an explicit common-refinement map.
    """
    from .material_geometry import triangles, frame
    ref = np.asarray(reference_vertices,dtype=float)
    faces = np.asarray(source_faces)
    if not frame(triangles(ref,faces))[-1].all():
        raise ValueError("singular source material carrier")
    h = hashlib.sha256()
    for array,dtype in ((ref,"<f8"),(faces,"<i8")):
        a = np.ascontiguousarray(array,dtype=dtype)
        h.update(np.asarray(a.shape,dtype="<i8").tobytes())
        h.update(a.tobytes())
    carrier_id = h.hexdigest()
    ids = np.asarray(cut_chart.source_face_ids)
    corners = np.asarray(cut_chart.source_vertex_ids)
    local = np.asarray(cut_chart.faces)
    uv = np.asarray(uv_m,dtype=float)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids)
            or len(set(ids.tolist())) != len(ids) or ids.min() < 0 or ids.max() >= len(faces)
            or corners.ndim != 1 or corners.dtype.kind not in "iu" or not len(corners)
            or corners.min() < 0 or corners.max() >= len(ref)
            or local.shape != (len(ids),3) or local.dtype.kind not in "iu"
            or local.min() < 0 or local.max() >= len(corners)
            or uv.shape != (len(corners),2) or not np.isfinite(uv).all()):
        raise ValueError("invalid cut chart source incidence")
    if not np.array_equal(corners[local],faces[ids]):
        raise ValueError("cut chart does not reopen ordered source corners")
    return {int(fid):MaterialChart(carrier_id,int(fid),tuple(corners[row]),uv[row])
            for fid,row in zip(ids,local)}

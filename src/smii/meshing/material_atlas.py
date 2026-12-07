"""Exact-in-model affine overlap transport on ordered material triangles.

The caller establishes common source face identity. No spatial nearest-point
identification, arbitrary remesh correspondence, or full atlas coverage.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MaterialChart:
    source_face: int
    source_corners: tuple[int, int, int]
    xy: np.ndarray

    def __post_init__(self):
        corners = tuple(self.source_corners)
        xy = np.array(self.xy, dtype=float, copy=True)
        if (not isinstance(self.source_face, (int, np.integer)) or self.source_face < 0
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
        if (self.source_face != other.source_face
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

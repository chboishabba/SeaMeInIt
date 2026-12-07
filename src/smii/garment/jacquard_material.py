"""Finite Jacquard-to-material coordinate interpreter, not a loom driver.

Mask execution follows DASHI JacquardOperationalSemanticsExact. Yarn length
and mass are supplied in SI units; crossing counts alone do not imply density
or support. Candidate response requires a calibrated coupon/material model.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np


@dataclass(frozen=True)
class WeavePatch:
    # Rows are weft picks, columns warp ends. True means warp-over.
    crossings: np.ndarray
    # Actual cut chart/material address at each crossing.
    source_face_ids: np.ndarray
    barycentric: np.ndarray
    # Measured or designed yarn path lengths in this material patch.
    warp_lengths_m: np.ndarray
    weft_lengths_m: np.ndarray
    warp_linear_density_kg_m: np.ndarray
    weft_linear_density_kg_m: np.ndarray
    area_m2: float
    # Projected physical widths along the cross-warp / cross-weft axes.
    width_m: float
    length_m: float

    def __post_init__(self):
        c = np.asarray(self.crossings)
        if c.ndim != 2 or not min(c.shape) or c.dtype.kind != "b":
            raise ValueError("lift masks must be a nonempty Boolean grid")
        rows, cols = c.shape
        sites = np.asarray(self.source_face_ids)
        w = np.asarray(self.barycentric, dtype=float)
        if (sites.shape != c.shape or sites.dtype.kind not in "iu" or np.any(sites < 0)
                or w.shape != (*c.shape,3) or not np.isfinite(w).all()
                or np.any(w < 0) or not np.allclose(w.sum(axis=-1),1,rtol=0,atol=1e-12)):
            raise ValueError("missing or invalid crossing material address")
        for name, size in (("warp_lengths_m",cols),("weft_lengths_m",rows),
                           ("warp_linear_density_kg_m",cols),("weft_linear_density_kg_m",rows)):
            a = np.asarray(getattr(self,name),dtype=float)
            if a.shape != (size,) or not np.isfinite(a).all() or np.any(a <= 0):
                raise ValueError(f"invalid positive yarn measurement: {name}")
            a = a.copy()
            a.setflags(write=False)
            object.__setattr__(self,name,a)
        dimensions = [self.area_m2,self.width_m,self.length_m]
        if not np.isfinite(dimensions).all() or min(dimensions) <= 0:
            raise ValueError("invalid measured material patch dimensions")
        for name,a in (("crossings",c),("source_face_ids",sites),("barycentric",w)):
            a = a.copy()
            a.setflags(write=False)
            object.__setattr__(self,name,a)

    @property
    def schedule(self):
        return tuple(tuple(bool(x) for x in row) for row in self.crossings)

    @property
    def density_kg_m2(self):
        mass = (self.warp_lengths_m @ self.warp_linear_density_kg_m
                + self.weft_lengths_m @ self.weft_linear_density_kg_m)
        return float(mass / self.area_m2)

    def topology_observables(self):
        c = self.crossings
        return {
            "warp_end_density_per_m": c.shape[1] / self.width_m,
            "weft_pick_density_per_m": c.shape[0] / self.length_m,
            "warp_over_fraction": float(c.mean()),
            "warp_transition_counts": np.count_nonzero(c[1:] != c[:-1],axis=0),
            "weft_transition_counts": np.count_nonzero(c[:,1:] != c[:,:-1],axis=1),
            "areal_density_kg_m2": self.density_kg_m2,
        }

    def check_chart(self, source_face_ids):
        """Refuse accidental cross-chart source addressing.

        A selected chart's actual UV map and grain transform must establish
        the crossing coordinates before constructing the patch. This checks
        face membership, not that a proposed warp line is physically feasible.
        """
        if not set(self.source_face_ids.ravel()).issubset(set(source_face_ids)):
            raise ValueError("crossing addresses outside selected chart")

    def evaluate(self, coupon_response: Callable, strain, history):
        """Query the chosen response law using the full weave, not its count.

        The callback is the existing constitutive/calibration owner or a
        diagnostic competitor. The caller must retain applicability and
        uncertainty separately; this function cannot confer physical authority.
        """
        return coupon_response(self, strain, history)

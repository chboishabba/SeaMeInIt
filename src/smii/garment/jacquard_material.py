"""Finite Jacquard-to-material coordinate interpreter, not a loom driver.

Mask execution follows DASHI JacquardOperationalSemanticsExact. Yarn length
and mass are supplied in SI units; crossing counts alone do not imply density
or support. Candidate response requires a calibrated coupon/material model.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Callable
import numpy as np
from .spatial_weave import SpatialWeaveControl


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
    chart_sha256: str | None = None
    crossing_uv_m: np.ndarray | None = None
    grain_angle_rad: float | None = None
    spatial_control: SpatialWeaveControl | None = None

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


        if self.spatial_control is not None:
            self.spatial_control.check_patch(rows, cols, self.width_m, self.length_m)

        if self.crossing_uv_m is not None:
            xy = np.asarray(self.crossing_uv_m,dtype=float)
            if (xy.shape != (*c.shape,2) or not np.isfinite(xy).all()
                    or self.chart_sha256 is None or self.grain_angle_rad is None
                    or not np.isfinite(self.grain_angle_rad)):
                raise ValueError("invalid bound crossing coordinates")
            xy = xy.copy()
            xy.setflags(write=False)
            object.__setattr__(self,"crossing_uv_m",xy)
        elif self.chart_sha256 is not None or self.grain_angle_rad is not None:
            raise ValueError("incomplete bound chart identity")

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
            "local_warp_density_per_m": (None if self.spatial_control is None else
                                        1. / self.spatial_control.warp_cell_widths_m),
            "local_weft_density_per_m": (None if self.spatial_control is None else
                                        1. / self.spatial_control.weft_cell_lengths_m),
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


def chart_digest(chart, uv_m):
    h=hashlib.sha256()
    for data,dtype in ((chart.source_face_ids,"<i8"),(chart.source_vertex_ids,"<i8"),
                       (chart.faces,"<i8"),(uv_m,"<f8")):
        a=np.ascontiguousarray(data,dtype=dtype)
        h.update(np.asarray(a.shape,dtype="<i8").tobytes())
        h.update(a.tobytes())
    return h.hexdigest()


def bind_weave_rectangle(chart, uv_m, crossings, *, origin_m, width_m, length_m,
                         grain_angle_rad, warp_lengths_m,weft_lengths_m,
                         warp_linear_density_kg_m,weft_linear_density_kg_m,
                         spatial_control=None):
    """Map an actual physical warp/weft rectangle onto the selected cut chart.

    A rectangle is one accessible finite patch, not a requirement on the
    panel's outline. Adjacent triangles sharing an edge reopen the same
    point; ties are resolved by ordered source face. Yarn path lengths are
    external data (crimp is not inferred from planar pitch).
    """
    from shapely.geometry import Polygon
    from .joint_metric import planar_embedding

    uv=np.asarray(uv_m,dtype=float)
    mask=np.asarray(crossings)
    origin=np.asarray(origin_m,dtype=float)
    if (mask.ndim!=2 or not min(mask.shape) or mask.dtype.kind!="b"
            or origin.shape!=(2,) or not np.isfinite(origin).all()
            or not np.isfinite([width_m,length_m,grain_angle_rad]).all()
            or min(width_m,length_m)<=0 or not planar_embedding(chart,uv)):
        raise ValueError("invalid selected chart or physical weave rectangle")
    warp=np.asarray([np.cos(grain_angle_rad),np.sin(grain_angle_rad)])
    weft=np.asarray([-warp[1],warp[0]])
    patch=Polygon([origin,origin+warp*length_m,
                   origin+warp*length_m+weft*width_m,origin+weft*width_m])
    boundary=Polygon(uv[list(chart.boundary_cycles[0])])
    if not boundary.covers(patch):
        raise ValueError("weave rectangle is outside selected chart")
    rows,cols=mask.shape
    if spatial_control is None:
        row_centres=(np.arange(rows)+.5)*length_m/rows
        col_centres=(np.arange(cols)+.5)*width_m/cols
    else:
        spatial_control.check_patch(rows,cols,width_m,length_m)
        row_centres,col_centres=spatial_control.centres()
    xy=origin+row_centres[:,None,None]*warp+col_centres[None,:,None]*weft
    triangle=uv[chart.faces]
    mat=np.stack((triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0]),axis=-1)
    inverses=np.linalg.inv(mat)
    source=np.empty(mask.shape,dtype=np.int64)
    bary=np.empty((*mask.shape,3),dtype=float)
    for r in range(rows):
        for c in range(cols):
            p=xy[r,c]
            bc=np.einsum("nij,nj->ni",inverses,p-triangle[:,0])
            weights=np.column_stack((1-bc.sum(axis=1),bc))
            candidates=np.flatnonzero(np.min(weights,axis=1)>=-1e-12)
            if not len(candidates):
                raise ValueError("crossing has no chart address")
            i=min(candidates,key=lambda i:chart.source_face_ids[i])
            w=np.maximum(weights[i],0.)
            w=w/w.sum()
            if not np.allclose(w@triangle[i],p,rtol=0,atol=1e-10):
                raise ValueError("crossing address fails geometric reopening")
            source[r,c]=chart.source_face_ids[i]
            bary[r,c]=w
    return WeavePatch(mask,source,bary,warp_lengths_m,weft_lengths_m,
                      warp_linear_density_kg_m,weft_linear_density_kg_m,
                      width_m*length_m,width_m,length_m,chart_digest(chart,uv),
                      xy,float(grain_angle_rad),spatial_control)


def verify_bound_chart(patch,chart,uv_m):
    uv=np.asarray(uv_m,dtype=float)
    if patch.chart_sha256!=chart_digest(chart,uv) or patch.crossing_uv_m is None:
        raise ValueError("weave patch is not bound to selected chart")
    lookup={f:i for i,f in enumerate(chart.source_face_ids)}
    patch.check_chart(lookup)
    for r,c in np.ndindex(patch.crossings.shape):
        i=lookup[int(patch.source_face_ids[r,c])]
        if not np.allclose(patch.barycentric[r,c]@uv[chart.faces[i]],
                           patch.crossing_uv_m[r,c],rtol=0,atol=1e-10):
            raise ValueError("crossing fails chart readback")
    return True


@dataclass(frozen=True)
class WeaveProcessEnvelope:
    """Declared finite process limits, not a universal loom model.

    Width is relaxed patch width, not reed width. Float limits count
    consecutive crossings in either face direction on this finite patch;
    joining repeats or neighboring patches requires separate continuity.
    Feed-force bounds are actual supplied N, never inferred from density.
    """
    max_relaxed_width_m: float
    max_warp_ends: int
    max_weft_picks: int
    max_warp_float_picks: int
    max_weft_float_ends: int
    warp_feed_range_n: tuple[float,float]
    weft_feed_range_n: tuple[float,float]

    def __post_init__(self):
        counts = (self.max_warp_ends,self.max_weft_picks,
                  self.max_warp_float_picks,self.max_weft_float_ends)
        if (any(type(x) is not int or x < 1 for x in counts)
                or not np.isfinite(self.max_relaxed_width_m) or self.max_relaxed_width_m <= 0):
            raise ValueError("invalid process envelope")
        for limits in (self.warp_feed_range_n,self.weft_feed_range_n):
            if len(limits)!=2 or not np.isfinite(limits).all() or not 0 <= limits[0] <= limits[1]:
                raise ValueError("invalid process force envelope")


def _longest_crossing_run(word):
    longest = run = 1
    for a,b in zip(word,word[1:]):
        run = run+1 if a==b else 1
        longest = max(longest,run)
    return longest


def check_weave_process(patch, chart, uv_m, envelope):
    """Check an actual chart-bound finite patch against supplied limits.

    This does not certify loom take-up, reed width, selvage, yarn path,
    neighboring-patch continuity or effective mechanical response.
    """
    verify_bound_chart(patch,chart,uv_m)
    rows,cols=patch.crossings.shape
    warp_run=max(_longest_crossing_run(word) for word in patch.crossings.T)
    weft_run=max(_longest_crossing_run(word) for word in patch.crossings)
    reasons=[]
    if patch.width_m>envelope.max_relaxed_width_m:
        reasons.append("relaxed_width")
    if cols>envelope.max_warp_ends or rows>envelope.max_weft_picks:
        reasons.append("end_pick_capacity")
    if warp_run>envelope.max_warp_float_picks or weft_run>envelope.max_weft_float_ends:
        reasons.append("crossing_run")
    control=patch.spatial_control
    for name,limits in (("warp_feed_tension_n",envelope.warp_feed_range_n),
                        ("weft_feed_tension_n",envelope.weft_feed_range_n)):
        field=None if control is None else getattr(control,name)
        if field is None:
            reasons.append("unknown_"+name)
        elif np.any(field<limits[0]) or np.any(field>limits[1]):
            reasons.append(name)
    return {"within_declared_envelope":not reasons,"reasons":tuple(reasons),
            "max_warp_run_picks":warp_run,"max_weft_run_ends":weft_run,
            "patch":patch,"promotion":0}

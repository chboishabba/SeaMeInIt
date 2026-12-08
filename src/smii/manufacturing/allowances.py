"""Seam allowance geometry construction and outward polygon buffering."""

from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

ALLOWANCE_BY_METHOD: dict[str, float] = {
    "home_sewing": 15.0,  # 15 mm
    "overlock": 10.0,  # 10 mm
    "flatlock": 8.0,  # 8 mm
    "bonded": 5.0,  # 5 mm
    "welded": 3.0,  # 3 mm
    "laser_cut": 2.0,  # 2 mm
}


def compute_seam_allowance_offset(
    boundary_points: np.ndarray,
    allowance_mm: float,
    join_style: str = "mitre",
    mitre_limit: float = 2.0,
) -> np.ndarray:
    """Compute exact outward polygon offset with seam allowance using Shapely.

    Parameters
    ----------
    boundary_points : np.ndarray
        Array of shape (N, 2) defining the ordered boundary loop in mm.
    allowance_mm : float
        Outward seam allowance offset distance in mm.
    join_style : str
        Join style ('mitre', 'round', or 'bevel').
    mitre_limit : float
        Maximum ratio of mitre distance to offset distance.

    Returns
    -------
    np.ndarray
        Array of shape (M, 2) containing the offset cutting boundary loop.
    """
    pts = np.asarray(boundary_points, dtype=np.float64)
    if len(pts) < 3:
        raise ValueError("Boundary loop must contain at least 3 points.")

    poly = Polygon(pts)
    if not poly.is_valid:
        # Buffer(0) cleans minor self-intersections
        poly = poly.buffer(0)

    if allowance_mm <= 0.0:
        if poly.exterior is not None:
            return np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
        return pts

    # Outward buffer
    offset_poly = poly.buffer(
        allowance_mm,
        join_style=join_style,
        mitre_limit=mitre_limit,
    )

    if offset_poly.is_empty:
        raise ValueError("Seam allowance offset resulted in empty geometry.")

    # In case buffering creates a MultiPolygon, select the largest component by area
    if offset_poly.geom_type == "MultiPolygon":
        largest = max(offset_poly.geoms, key=lambda g: g.area)
        coords = np.asarray(largest.exterior.coords[:-1], dtype=np.float64)
    else:
        coords = np.asarray(offset_poly.exterior.coords[:-1], dtype=np.float64)

    return coords


__all__ = [
    "ALLOWANCE_BY_METHOD",
    "compute_seam_allowance_offset",
]


def strict_variable_allowance(boundary_points, edge_width_mm, *, coverage_padding_mm=1e-8):
    """Outward bevel-joined per-edge allowance, without geometry repair.

    The supplied loop must be simple, positive CCW and disk-bounding.
    Union the base polygon, outward edge strips and bevel corner wedges.
    Refuse detached material, interior holes or loss of base coverage.
    No implicit fallback to zero allowance or largest component.
    """
    from shapely.ops import unary_union
    if not np.isfinite(coverage_padding_mm) or not 0<=coverage_padding_mm<=1e-4:
        raise ValueError("invalid numerical allowance padding")
    pts=np.asarray(boundary_points,dtype=float)
    widths=np.asarray(edge_width_mm,dtype=float)
    if (pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<3
            or widths.shape!=(len(pts),) or not np.isfinite(pts).all()
            or not np.isfinite(widths).all() or np.any(widths<0)):
        raise ValueError("invalid variable allowance boundary")
    poly=Polygon(pts)
    if not poly.is_valid or not poly.exterior.is_ccw or poly.area<=0:
        raise ValueError("allowance requires simple oriented disk boundary")
    nxt=np.roll(pts,-1,axis=0)
    e=nxt-pts
    l=np.linalg.norm(e,axis=1)
    if np.any(l<=0) or not np.isfinite(l).all():
        raise ValueError("degenerate boundary segment")
    outward=np.column_stack((e[:,1],-e[:,0]))/l[:,None]
    delta=widths[:,None]*outward
    parts=[poly]
    for i in range(len(pts)):
        if widths[i]>0:
            p=Polygon([pts[i],nxt[i],nxt[i]+delta[i],pts[i]+delta[i]])
            if not p.is_valid or p.area<=0:
                raise ValueError("invalid allowance strip")
            parts.append(p)
        a,b=delta[i-1],delta[i]
        corner=Polygon([pts[i],pts[i]+a,pts[i]+b])
        if corner.area>0:
            if not corner.is_valid:
                raise ValueError("invalid allowance corner")
            parts.append(corner)
    cut=unary_union(parts)
    if cut.geom_type!="Polygon" or not cut.is_valid or len(cut.interiors):
        raise ValueError("allowance union failed strict material topology")
    padding=0.
    if not all(cut.covers(p) for p in parts):
        # GEOS overlay can round a strip intersection off its generating
        # line. Only permit an explicitly bounded OUTWARD construction;
        # do not discard slivers, holes, components or input material.
        if coverage_padding_mm==0:
            raise ValueError("allowance union failed strict material coverage")
        expanded=cut.buffer(coverage_padding_mm,join_style="round",quad_segs=8)
        if (expanded.geom_type!="Polygon" or not expanded.is_valid or len(expanded.interiors)
                or not expanded.covers(cut) or not all(expanded.covers(p) for p in parts)):
            raise ValueError("allowance union failed bounded outward material coverage")
        cut=expanded
        padding=float(coverage_padding_mm)
    contour=np.asarray(cut.exterior.coords[:-1],dtype=float)
    if not cut.exterior.is_ccw:
        contour=contour[::-1]
    return {"cut_contour_mm":contour.copy(),"base_area_mm2":float(poly.area),
            "cut_area_mm2":float(cut.area),"edge_width_mm":widths.copy(),
            "coverage_padding_mm":padding}

"""Deterministic 2D sheet nesting for garment cutting layouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from shapely.geometry import box, Polygon

from smii.garment.pattern_model import PatternChart
from .allowances import compute_seam_allowance_offset


@dataclass(frozen=True)
class NestingConfig:
    fabric_width_mm: float = 1500.0  # 150 cm fabric standard width
    clearance_mm: float = 10.0
    allowance_mm: float = 10.0
    allowed_rotations_deg: tuple[int, ...] = (0, 180)
    allow_mirroring: bool = False
    deterministic_seed: int = 0


@dataclass(frozen=True)
class Placement:
    chart_id: str
    x_mm: float
    y_mm: float
    rotation_deg: int
    mirrored: bool
    bounds_mm: tuple[float, float, float, float]  # (min_x, min_y, max_x, max_y)
    offset_contour_mm: np.ndarray  # Shifted to placed coordinate
    chart_affine: np.ndarray | None = None
    chart_translation_mm: np.ndarray | None = None


@dataclass(frozen=True)
class NestingResult:
    placements: tuple[Placement, ...]
    fabric_length_mm: float
    fabric_width_mm: float
    utilization: float
    collision_count: int
    unplaced_chart_ids: tuple[str, ...]


def nest_charts_deterministic(
    charts: Sequence[PatternChart],
    config: NestingConfig | None = None,
    *, cut_contours_mm=None, rotations_by_chart=None,
) -> NestingResult:
    """Pack pattern charts onto a continuous fabric roll using deterministic shelf packing."""
    cfg = config or NestingConfig()
    fabric_w = cfg.fabric_width_mm
    clearance = cfg.clearance_mm
    allowance = cfg.allowance_mm

    if (not np.isfinite([fabric_w,clearance,allowance]).all()
            or fabric_w<=0 or min(clearance,allowance)<0 or not cfg.allowed_rotations_deg
            or any(not np.isfinite(a) for a in cfg.allowed_rotations_deg)):
        raise ValueError("invalid nesting policy")
    if cut_contours_mm is not None and set(cut_contours_mm)!={c.chart_id for c in charts}:
        raise ValueError("strict cut contours must cover actual charts")
    if rotations_by_chart is not None and set(rotations_by_chart)!={c.chart_id for c in charts}:
        raise ValueError('grain-admitted rotation roster must cover charts')
    chart_data=[]
    unplaced=[]
    total_chart_area=0.
    for chart in charts:
        if len(chart.boundary_loops)!=1:
            raise ValueError("nesting requires explicit single disk outline")
        pts=chart.uv_mm[chart.boundary_loops[0]]
        cut_pts=(compute_seam_allowance_offset(pts,allowance)
                 if cut_contours_mm is None else np.asarray(cut_contours_mm[chart.chart_id],dtype=float))
        poly=Polygon(cut_pts)
        if (not poly.is_valid or poly.area<=0 or not poly.covers(Polygon(pts))):
            raise ValueError("invalid or incomplete cut contour")
        options=[]
        rotations=cfg.allowed_rotations_deg if rotations_by_chart is None else rotations_by_chart[chart.chart_id]
        if any(a not in cfg.allowed_rotations_deg for a in rotations):
            raise ValueError('rotation outside declared machine policy')
        for angle in rotations:
            r=np.deg2rad(angle)
            affine=np.array([[np.cos(r),-np.sin(r)],[np.sin(r),np.cos(r)]])
            transformed=cut_pts@affine.T
            origin=transformed.min(axis=0)
            w,h=np.ptp(transformed,axis=0)
            if w+2*clearance<=fabric_w:
                options.append((h,w,abs(angle),angle,affine,origin,transformed-origin))
        if not options:
            unplaced.append(chart.chart_id)
            continue
        h,w,_,angle,affine,origin,normalized=min(options,key=lambda row:row[:4])
        total_chart_area+=poly.area
        chart_data.append({"chart":chart,"norm_pts":normalized,"width":w,"height":h,
                           "affine":affine,"origin":origin,"angle":angle})

    # Sort descending by height for optimal shelf packing
    sorted_items = sorted(chart_data, key=lambda item: item["height"], reverse=True)

    curr_x = clearance
    curr_y = clearance
    shelf_height = 0.0
    placements: list[Placement] = []

    for item in sorted_items:
        w = item["width"]
        h = item["height"]
        cid = item["chart"].chart_id

        # Check if exceeds fabric width
        if w + 2 * clearance > fabric_w:
            unplaced.append(cid)
            continue

        # Check if needs new shelf
        if curr_x + w + clearance > fabric_w:
            curr_x = clearance
            curr_y += shelf_height + clearance
            shelf_height = 0.0

        # Place piece at (curr_x, curr_y)
        placed_pts = item["norm_pts"].copy()
        placed_pts[:, 0] += curr_x
        placed_pts[:, 1] += curr_y

        p_min_x = curr_x
        p_min_y = curr_y
        p_max_x = curr_x + w
        p_max_y = curr_y + h

        placements.append(
            Placement(
                chart_id=cid,
                x_mm=curr_x,
                y_mm=curr_y,
                rotation_deg=item["angle"],
                mirrored=False,
                bounds_mm=(p_min_x, p_min_y, p_max_x, p_max_y),
                offset_contour_mm=placed_pts,
                chart_affine=item["affine"],
                chart_translation_mm=np.array([curr_x,curr_y])-item["origin"],
            )
        )

        curr_x += w + clearance
        shelf_height = max(shelf_height, h)

    total_length = curr_y + shelf_height + clearance if placements else 0.0
    total_sheet_area = fabric_w * total_length if total_length > 0 else 1.0
    utilization = min(1.0, max(0.0, total_chart_area / total_sheet_area))

    # Collision test using Shapely bounding boxes
    collision_count = 0
    boxes = [box(*p.bounds_mm) for p in placements]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i].intersection(boxes[j]).area > 1e-4:
                collision_count += 1

    return NestingResult(
        placements=tuple(placements),
        fabric_length_mm=total_length,
        fabric_width_mm=fabric_w,
        utilization=utilization,
        collision_count=collision_count,
        unplaced_chart_ids=tuple(unplaced),
    )


__all__ = [
    "NestingConfig",
    "NestingResult",
    "Placement",
    "nest_charts_deterministic",
]

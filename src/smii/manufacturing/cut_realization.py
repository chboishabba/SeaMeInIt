"""Actual selected cut geometry -> paired seams -> strict fabrication layout."""
from dataclasses import replace
import numpy as np
from shapely.geometry import LineString,Point,Polygon
from ..garment.pattern_model import PatternChart,PatternFeature,PatternMark,MarkKind
from ..garment.seam_topology import ordered_cut_seams
from .allowances import strict_variable_allowance
from .nesting import NestingConfig,nest_charts_deterministic


def compile_cut_realization(domain,uv_m,*,seam_allowance_mm,opening_allowance_mm,
                            fabric_width_mm,clearance_mm,notch_depth_mm=0.,
                            seam_type="overlock",allowed_rotations_deg=(0,180),
                            chart_grain_angles_rad=None,sheet_warp_angle_rad=None,
                            grain_tolerance_rad=None,coverage_padding_mm=1e-8):
    """Strict finite sewing route, with paired source-parameter notch marks.

    The process producer owns the declared widths, fabric and rotations.
    No physical stitch strength, accessibility or calibration inferred.
    """
    if (len(domain.charts)!=len(uv_m)
            or not np.isfinite([seam_allowance_mm,opening_allowance_mm,notch_depth_mm]).all()
            or min(seam_allowance_mm,opening_allowance_mm,notch_depth_mm)<0
            or notch_depth_mm>seam_allowance_mm):
        raise ValueError("invalid sewing geometry policy")
    ids=[f"derived_{i}" for i in range(len(domain.charts))]
    rotations=None
    grain=None
    if any(v is not None for v in (chart_grain_angles_rad,sheet_warp_angle_rad,grain_tolerance_rad)):
        if (chart_grain_angles_rad is None or sheet_warp_angle_rad is None or grain_tolerance_rad is None
                or len(chart_grain_angles_rad)!=len(domain.charts)
                or not np.isfinite([sheet_warp_angle_rad,grain_tolerance_rad]).all()
                or not 0<=grain_tolerance_rad<np.pi/2):
            raise ValueError('explicit chart law and sheet warp grain policy required')
        rotations={}
        angles={}
        for i,values in enumerate(chart_grain_angles_rad):
            a=np.asarray(values,dtype=float)
            if a.shape not in ((1,),(len(domain.charts[i].faces),)) or not np.isfinite(a).all():
                raise ValueError('invalid chart material grain roster')
            # Undirected material axes, not oriented arrows. Every face
            # must align with the SAME declared warp direction on the sheet.
            allowed=[]
            for deg in allowed_rotations_deg:
                error=np.abs((a+np.deg2rad(deg)-sheet_warp_angle_rad+np.pi/2)%np.pi-np.pi/2)
                if np.all(error<=grain_tolerance_rad):
                    allowed.append(deg)
            if not allowed:
                return None
            rotations[ids[i]]=tuple(allowed)
            angles[ids[i]]=a.copy()
        grain={'sheet_warp_angle_rad':float(sheet_warp_angle_rad),
               'tolerance_rad':float(grain_tolerance_rad),'chart_angles_rad':angles}
    seams=ordered_cut_seams(domain,ids,allowance_mm=seam_allowance_mm,seam_type=seam_type)
    seam_edges={(cid,a,b) for pair in domain.seam_pairs.values() for cid,a,b,_ in pair}
    charts=[]
    contours={}
    widths={}
    padding={}
    for i,(chart,uv) in enumerate(zip(domain.charts,uv_m)):
        if not chart.is_disk or len(chart.boundary_cycles)!=1:
            raise ValueError("strict sewing requires actual disk chart")
        u=np.asarray(uv,dtype=float)*1000.
        loop=chart.boundary_cycles[0]
        w=[seam_allowance_mm if (i,a,b) in seam_edges else opening_allowance_mm
           for a,b in zip(loop,loop[1:]+loop[:1])]
        allowance=strict_variable_allowance(u[list(loop)],w,coverage_padding_mm=coverage_padding_mm)
        padding[ids[i]]=allowance["coverage_padding_mm"]
        contours[ids[i]]=allowance["cut_contour_mm"]
        widths[ids[i]]=allowance["edge_width_mm"]
        charts.append(PatternChart(ids[i],ids[i],np.asarray(chart.source_face_ids),
            u,chart.faces,(np.asarray(loop),),chart.source_vertex_ids))
    lookup={chart.chart_id:chart for chart in charts}
    features={c.chart_id:[] for c in charts}
    notch_pairs=[]
    def mark_side(side,seam_id,edge_index,fraction):
        c=lookup[side.chart_id]
        local=side.local_half_edges
        pairs=list(zip(local[::2],local[1::2]))
        path=c.uv_mm[[pairs[0][0]]+[q[1] for q in pairs]]
        features[c.chart_id].append(PatternFeature(f"{seam_id}_{'r' if side.reversed else 'l'}_sew",
            seam_id,"paired_seam",(PatternMark(MarkKind.SEW,tuple(map(tuple,path))),)))
        if notch_depth_mm==0:
            return None
        a,b=c.uv_mm[list(pairs[edge_index])]
        p=(1-fraction)*a+fraction*b
        d=b-a
        normal=np.array([d[1],-d[0]])/np.linalg.norm(d)
        polygon=Polygon(contours[c.chart_id])
        # Use the actual allowance contour, not the presumed strip edge.
        span=float(np.linalg.norm(np.ptp(contours[c.chart_id],axis=0)))+1.
        hit=polygon.boundary.intersection(LineString([p,p+span*normal]))
        points=([hit] if hit.geom_type=="Point" else
                list(hit.geoms) if hit.geom_type=="MultiPoint" else [])
        distances=sorted(float((np.array(q.coords[0])-p)@normal) for q in points)
        positive=[v for v in distances if v>1e-8]
        if not positive or positive[0]+1e-8<notch_depth_mm:
            raise ValueError("paired notch cannot reopen actual allowance contour")
        end=p+positive[0]*normal
        inner=end-notch_depth_mm*normal
        if not polygon.buffer(1e-8).covers(LineString([inner,end])):
            raise ValueError("notch lies outside declared cut geometry")
        feature=PatternFeature(f"{seam_id}_{'r' if side.reversed else 'l'}_notch",
            seam_id,"paired_seam_notch",(PatternMark(MarkKind.NOTCH,(tuple(inner),tuple(end))),))
        features[c.chart_id].append(feature)
        return {"chart_id":c.chart_id,"source_edge":side.source_edge_ids[2*edge_index:2*edge_index+2],
                "fraction":fraction,"sew_point_mm":p,"cut_point_mm":end}
    for seam in seams:
        l,r=seam.left,seam.right
        if l.source_edge_ids!=tuple(reversed(r.source_edge_ids)):
            raise ValueError("seam chain source reversal lost")
        local=l.local_half_edges
        points=lookup[l.chart_id].uv_mm[np.asarray(local).reshape(-1,2)]
        lengths=np.linalg.norm(points[:,1]-points[:,0],axis=1)
        if not np.isfinite(lengths).all() or np.any(lengths<=0):
            raise ValueError("invalid sew chain length")
        i=int(np.searchsorted(np.cumsum(lengths),lengths.sum()/2))
        # A paired interior marker on the same source edge, never two
        # independently chosen UV arc-length locations.
        a=mark_side(l,seam.seam_id,i,.5)
        b=mark_side(r,seam.seam_id,len(lengths)-1-i,.5)
        if a is not None:
            if a["source_edge"]!=b["source_edge"][::-1]:
                raise ValueError("paired notch material identity lost")
            notch_pairs.append((seam.seam_id,a,b))
    charts=tuple(replace(c,features=tuple(features[c.chart_id])) for c in charts)
    nesting=nest_charts_deterministic(charts,NestingConfig(fabric_width_mm=fabric_width_mm,
        clearance_mm=clearance_mm,allowed_rotations_deg=tuple(allowed_rotations_deg)),
        cut_contours_mm=contours,rotations_by_chart=rotations)
    if nesting.unplaced_chart_ids or nesting.collision_count:
        return None
    return {"charts":charts,"seams":seams,"cut_contours_mm":contours,
            "edge_width_mm":widths,"coverage_padding_mm":padding,"notch_pairs":tuple(notch_pairs),"nesting":nesting,
            "grain_policy":grain,
            "fabric_area_m2":nesting.fabric_width_mm*nesting.fabric_length_mm/1e6,
            "promotion":0}

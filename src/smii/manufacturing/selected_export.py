"""Strict selected-layout SVG/DXF serialization and geometric readback.

Consumes winning charts, marks, allowances and affine placements as-is.
Canonical sheet coordinates are Cartesian millimetres. SVG reverses its
downward display Y; DXF retains Cartesian Y. No refit, reflatten, guessed
allowance, nesting, or physical manufacturing certification here.
"""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import xml.etree.ElementTree as ET
import numpy as np
from shapely.geometry import Polygon,LineString,Point,box
from shapely.strtree import STRtree


def _points(a):
    p=np.asarray(a,dtype=float)
    if p.ndim!=2 or p.shape[1]!=2 or not len(p) or not np.isfinite(p).all():
        raise ValueError("invalid selected layout coordinates")
    return p


def _close(a,b,tol):
    if np.shape(a)!=np.shape(b) or not np.allclose(a,b,rtol=0,atol=tol):
        raise ValueError("serialized or selected geometry changed")


def selected_primitives(pattern,layout,*,tolerance_mm=1e-7):
    """Reopen retained winning affine and verify actual material geometry."""
    if not np.isfinite(tolerance_mm) or not 0<tolerance_mm<=1e-4:
        raise ValueError("invalid export verification tolerance")
    nesting=layout["nesting"]
    width,height=float(nesting.fabric_width_mm),float(nesting.fabric_length_mm)
    if (not np.isfinite([width,height]).all() or min(width,height)<=0
            or nesting.unplaced_chart_ids or nesting.collision_count):
        raise ValueError("incomplete selected nesting")
    charts={c.chart_id:c for c in pattern.charts}
    placed={p.chart_id:p for p in nesting.placements}
    retained={c.chart_id:c for c in layout["charts"]}
    if (not charts or len(charts)!=len(pattern.charts) or len(placed)!=len(nesting.placements)
            or len(retained)!=len(layout["charts"]) or set(charts)!=set(placed)
            or set(charts)!=set(retained) or set(charts)!=set(layout["cut_contours_mm"])):
        raise ValueError("selected layout chart roster mismatch")
    if tuple(pattern.seams)!=tuple(layout["seams"]):
        raise ValueError("selected seam identity changed")
    sheet=box(0.,0.,width,height)
    primitives=[]
    polys=[]
    manifest=[]
    grain=layout.get("grain_policy")
    def emit(chart_id,layer,points,closed=False,feature=None):
        p=_points(points)
        if len(p)<(3 if closed else 2):
            raise ValueError("degenerate selected vector primitive")
        primitives.append({"id":str(len(primitives)),"chart_id":chart_id,"layer":layer,
            "closed":bool(closed),"points_mm":p.copy(),"feature_id":feature})
    for cid,c in charts.items():
        old=retained[cid]
        for name in ("uv_mm","local_faces","source_vertex_ids","source_face_ids"):
            if not np.array_equal(getattr(c,name),getattr(old,name)):
                raise ValueError("selected chart changed")
        if (c.region_id!=old.region_id or c.features!=old.features or len(c.boundary_loops)!=1
                or len(old.boundary_loops)!=1 or not np.array_equal(c.boundary_loops[0],old.boundary_loops[0])):
            raise ValueError("selected marks or boundary changed")
        p=placed[cid]
        R=np.asarray(p.chart_affine,dtype=float)
        shift=np.asarray(p.chart_translation_mm,dtype=float)
        if (R.shape!=(2,2) or shift.shape!=(2,) or not np.isfinite(R).all()
                or not np.isfinite(shift).all() or p.mirrored
                or not np.allclose(R.T@R,np.eye(2),rtol=0,atol=1e-12)
                or abs(np.linalg.det(R)-1)>1e-12):
            raise ValueError("strict layout requires proper retained rigid transform")
        def move(a):
            return _points(a)@R.T+shift
        cut=move(layout["cut_contours_mm"][cid])
        _close(cut,p.offset_contour_mm,tolerance_mm)
        # Use actual placed contour, not reconstructed geometry.
        cut=_points(p.offset_contour_mm)
        base=move(c.uv_mm[c.boundary_loops[0]])
        polygon,base_poly=Polygon(cut),Polygon(base)
        if (not polygon.is_valid or not base_poly.is_valid or min(polygon.area,base_poly.area)<=0
                or not polygon.buffer(tolerance_mm).covers(base_poly)
                or not sheet.buffer(tolerance_mm).covers(polygon)):
            raise ValueError("invalid selected material or sheet coverage")
        polys.append(polygon)
        emit(cid,"CUT",cut,True)
        emit(cid,"BASE",base,True)
        for feature in c.features:
            for mark in feature.marks:
                kind=mark.kind.value
                pts=move(mark.points_mm)
                if kind not in ("sew","notch") or (kind=="notch" and feature.kind!="paired_seam_notch"):
                    raise ValueError("unsupported mark in strict sewing layout")
                line=LineString(pts)
                if line.length<=0 or not polygon.buffer(tolerance_mm).covers(line):
                    raise ValueError("mark outside selected material")
                if kind=="notch" and polygon.boundary.distance(Point(pts[-1]))>tolerance_mm:
                    raise ValueError("notch lost selected contour endpoint")
                emit(cid,kind.upper(),pts,feature=feature.feature_id)
        if grain is not None:
            a=np.asarray(grain["chart_angles_rad"][cid],dtype=float)
            angle=float(grain["sheet_warp_angle_rad"])
            limit=float(grain["tolerance_rad"])
            axis=np.array([np.cos(angle),np.sin(angle)])
            actual=np.column_stack((np.cos(a),np.sin(a)))@R.T
            error=np.arctan2(np.abs(actual[:,0]*axis[1]-actual[:,1]*axis[0]),
                             np.abs(actual@axis))
            if (a.shape not in ((1,),(len(c.local_faces),)) or not np.isfinite(error).all()
                    or not np.isfinite(limit) or not 0<=limit<np.pi/2 or np.any(error>limit+1e-12)):
                raise ValueError("selected transform violates actual sheet warp policy")
            center=np.asarray(base_poly.representative_point().coords[0])
            extent=float(np.linalg.norm(np.ptp(base,axis=0)))+1.
            hit=base_poly.intersection(LineString([center-extent*axis,center+extent*axis]))
            segments=[hit] if hit.geom_type=="LineString" else list(getattr(hit,"geoms",()))
            valid=[q for q in segments if q.geom_type=="LineString" and q.length>0
                   and q.distance(Point(center))<=tolerance_mm]
            if not valid:
                raise ValueError("grain mark cannot reopen chart interior")
            ends=np.asarray(max(valid,key=lambda q:q.length).coords)[[0,-1]]
            mid=ends.mean(axis=0)
            emit(cid,"GRAIN",mid+.8*(ends-mid))
        manifest.append({"chart_id":cid,"chart_affine":R.tolist(),
            "chart_translation_mm":shift.tolist(),"cut_contour_mm":cut.tolist(),
            "edge_width_mm":np.asarray(layout["edge_width_mm"][cid]).tolist(),
            "coverage_padding_mm":float(layout.get("coverage_padding_mm",{}).get(cid,0.)),
            "chart":c.to_dict()})
    tree=STRtree(polys)
    for i,p in enumerate(polys):
        for j in tree.query(p):
            if j<i and p.intersection(polys[j]).area>tolerance_mm**2:
                raise ValueError("selected placed material overlaps")
    return {"width_mm":width,"height_mm":height,"primitives":tuple(primitives),
            "charts":manifest,"grain_scope":"declared sheet warp" if grain is not None else "unvalidated; no grain mark"}


def render_selected_svg(geometry):
    """Millimetre SVG, with no decorative or guessed cutting primitives."""
    ns="http://www.w3.org/2000/svg"
    width,height=geometry["width_mm"],geometry["height_mm"]
    root=ET.Element("svg",xmlns=ns,width=f"{width:.17g}mm",height=f"{height:.17g}mm",
        viewBox=f"0 0 {width:.17g} {height:.17g}",attrib={"data-units":"mm","data-promotion":"0"})
    colors={"CUT":"#222222","BASE":"#888888","SEW":"#2563eb","NOTCH":"#059669","GRAIN":"#9333ea"}
    for row in geometry["primitives"]:
        p=row["points_mm"].copy()
        p[:,1]=height-p[:,1]
        ET.SubElement(root,"polygon" if row["closed"] else "polyline",
            id="primitive_"+row["id"],points=" ".join(f"{x:.17g},{y:.17g}" for x,y in p),
            fill="none",stroke=colors[row["layer"]],attrib={"stroke-width":"0.1",
            "data-layer":row["layer"],"data-chart":row["chart_id"]})
    return ET.tostring(root,encoding="unicode",xml_declaration=True)


def verify_selected_svg(text,geometry,tolerance_mm):
    root=ET.fromstring(text)
    w,h=geometry["width_mm"],geometry["height_mm"]
    if root.tag!="{http://www.w3.org/2000/svg}svg" or root.get("data-units")!="mm":
        raise ValueError("SVG units or root changed")
    if not all(root.get(k,"").endswith("mm") for k in ("width","height")):
        raise ValueError("SVG physical units missing")
    _close([float(root.get("width")[:-2]),float(root.get("height")[:-2])],[w,h],tolerance_mm)
    _close(list(map(float,root.get("viewBox").split())),[0.,0.,w,h],tolerance_mm)
    if len(root)!=len(geometry["primitives"]):
        raise ValueError("SVG primitive roster changed")
    for element,row in zip(root,geometry["primitives"]):
        tag="polygon" if row["closed"] else "polyline"
        if (element.tag!="{http://www.w3.org/2000/svg}"+tag or element.get("id")!="primitive_"+row["id"]
                or element.get("data-layer")!=row["layer"] or element.get("data-chart")!=row["chart_id"]
                or element.get("transform") is not None):
            raise ValueError("SVG primitive identity changed")
        p=np.array([list(map(float,v.split(","))) for v in element.get("points").split()])
        p[:,1]=h-p[:,1]
        _close(p,row["points_mm"],tolerance_mm)


def _write_dxf(path,geometry):
    import ezdxf
    doc=ezdxf.new("R2010")
    doc.units=4  # INSUNITS: millimetres
    doc.appids.new("SMII")
    for layer in ("CUT","BASE","SEW","NOTCH","GRAIN"):
        doc.layers.new(layer)
    model=doc.modelspace()
    for row in geometry["primitives"]:
        entity=model.add_lwpolyline(row["points_mm"].tolist(),close=row["closed"],
                                    dxfattribs={"layer":row["layer"]})
        entity.set_xdata("SMII",[(1000,row["id"]),(1000,row["chart_id"])])
    doc.saveas(path)


def verify_selected_dxf(path,geometry,tolerance_mm):
    import ezdxf
    doc=ezdxf.readfile(path)
    if doc.units!=4 or doc.audit().errors:
        raise ValueError("DXF units or structure invalid")
    entities=list(doc.modelspace())
    if len(entities)!=len(geometry["primitives"]):
        raise ValueError("DXF primitive roster changed")
    for entity,row in zip(entities,geometry["primitives"]):
        if (entity.dxftype()!="LWPOLYLINE" or entity.dxf.layer!=row["layer"]
                or bool(entity.closed)!=row["closed"]
                or [v.value for v in entity.get_xdata("SMII")]!=[row["id"],row["chart_id"]]
                or entity.dxf.elevation!=0 or tuple(entity.dxf.extrusion)!=(0.,0.,1.)):
            raise ValueError("DXF primitive identity changed")
        points=entity.get_points("xyseb")
        if any(any(v!=0 for v in p[2:]) for p in points):
            raise ValueError("DXF unexpected widths or bulges")
        _close([p[:2] for p in points],row["points_mm"],tolerance_mm)


def selected_assembly_arrays(pattern,physical,*,tolerance_mm):
    """Reopen actual per-history solved assembly against winning chart incidence.

    Keep split nodes and zero-weight movements. This is serialization of
    admitted numerical states, not a new mechanics solve or calibration.
    """
    histories=tuple(physical["histories"])
    if not histories:
        raise ValueError("missing selected physical history")
    first=histories[0]["result"]["assembly"]
    faces=np.asarray(first["faces"])
    n=first["node_count"]
    maps=tuple(np.asarray(m) for m in first["chart_to_assembly"])
    rest=np.asarray(first["face_rest_uv"])
    pairs=np.asarray(first["seam_node_pairs"])
    if (type(n) is not int or n<1 or len(maps)!=len(pattern.charts)
            or faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "iu"
            or not len(faces) or faces.min()<0 or faces.max()>=n
            or rest.shape!=(len(faces),3,2)
            or pairs.ndim!=2 or pairs.shape[1]!=2 or pairs.dtype.kind not in "iu"
            or np.any(pairs<0) or np.any(pairs>=n)):
        raise ValueError("invalid selected assembly incidence")
    source=np.full(n,-1,dtype=int)
    seen=set()
    for c,m in zip(pattern.charts,maps):
        if (m.shape!=(len(c.uv_mm),) or m.dtype.kind not in "iu" or np.any(m<0)
                or np.any(m>=n)):
            raise ValueError("invalid selected chart assembly map")
        for v,s in zip(m,c.source_vertex_ids):
            if source[v] not in (-1,s):
                raise ValueError("selected assembly source address conflict")
            source[v]=s
        for fid,local in zip(c.source_face_ids,c.local_faces):
            if fid in seen or not 0<=fid<len(faces) or not np.array_equal(faces[fid],m[local]):
                raise ValueError("selected assembly face incidence changed")
            seen.add(fid)
            _close(rest[fid]*1000.,c.uv_mm[local],tolerance_mm)
    if seen!=set(range(len(faces))) or np.any(source<0):
        raise ValueError("selected assembly coverage incomplete")
    by_chart={c.chart_id:m for c,m in zip(pattern.charts,maps)}
    expected=set()
    for seam in pattern.seams:
        left,right=seam.left,seam.right
        if (not left.local_half_edges or len(left.local_half_edges)!=len(right.local_half_edges)
                or left.source_edge_ids!=right.source_edge_ids[::-1]):
            raise ValueError("selected assembly seam side identity changed")
        u=by_chart[left.chart_id][list(left.local_half_edges)]
        v=by_chart[right.chart_id][list(right.local_half_edges[::-1])]
        for a,b in zip(u,v):
            if first["ideal_weld"]:
                if a!=b:
                    raise ValueError("selected ideal seam is not welded")
            elif a!=b:
                expected.add(tuple(sorted((int(a),int(b)))))
    if len(pairs)!=len(expected) or {tuple(sorted(map(int,p))) for p in pairs}!=expected:
        raise ValueError("selected assembly seam links changed")
    keys=[]
    xyz=[]
    temp=[]
    weights=[]
    for row in histories:
        result=row["result"]
        a=result["assembly"]
        key=(row["ordinal"],row["pose_id"])
        if (type(key[0]) is not int or key[0]<0 or not isinstance(key[1],str)
                or key in keys or not result["converged"] or a["node_count"]!=n
                or a["ideal_weld"]!=first["ideal_weld"] or not np.array_equal(a["faces"],faces)
                or not np.array_equal(a["face_rest_uv"],rest)
                or not np.array_equal(a["seam_node_pairs"],pairs)
                or len(a["chart_to_assembly"])!=len(maps)
                or any(not np.array_equal(m,k) for m,k in zip(maps,a["chart_to_assembly"]))
                or not np.array_equal(result["assembly_to_source"],source)):
            raise ValueError("selected history incidence or admission changed")
        x=np.asarray(result["xyz_m"],dtype=float)
        t=np.asarray(result["thermal"]["temperature_k"],dtype=float)
        w=float(row["weight"])
        if (x.shape!=(n,3) or t.shape!=(n,) or not np.isfinite(x).all()
                or not np.isfinite(t).all() or np.any(t<=0) or not np.isfinite(w) or w<0
                or len(result["chart_xyz_m"])!=len(maps) or len(result["chart_temperature_k"])!=len(maps)):
            raise ValueError("invalid selected solved history")
        for m,cx,ct in zip(maps,result["chart_xyz_m"],result["chart_temperature_k"]):
            if not np.array_equal(cx,x[m]) or not np.array_equal(ct,t[m]):
                raise ValueError("selected history chart readback changed")
        keys.append(key)
        xyz.append(x)
        temp.append(t)
        weights.append(w)
    if not any(w>0 for w in weights):
        raise ValueError("selected history measure missing")
    extra={}
    for field,shape in (("assembled_applied_n",(n,3)),("assembled_heat_w",(n,))):
        if any(field in row["result"] for row in histories):
            values=[np.asarray(row["result"][field],dtype=float) for row in histories]
            if any(v.shape!=shape or not np.isfinite(v).all() for v in values):
                raise ValueError("invalid selected physical load history")
            extra[field]=np.stack(values)
    thermal=[row["result"]["thermal"] for row in histories]
    if any(t.get("thermal_dt_s") is not None for t in thermal):
        dt=np.asarray([t["thermal_dt_s"] for t in thermal],dtype=float)
        if not np.isfinite(dt).all() or np.any(dt<=0):
            raise ValueError("invalid selected thermal chronology")
        extra["thermal_dt_s"]=dt
        for field in ("capacity_j_per_k","previous_temperature_k","storage_rate_w"):
            values=np.asarray([t[field] for t in thermal],dtype=float)
            if values.shape!=(len(histories),n) or not np.isfinite(values).all():
                raise ValueError("invalid selected thermal state history")
            extra[field]=values
        cap=extra["capacity_j_per_k"]
        old=extra["previous_temperature_k"]
        if (np.any(cap<=0) or np.any(old<=0) or not np.all(cap==cap[0])
                or not np.array_equal(old[1:],np.asarray(temp)[:-1])
                or not np.allclose(extra["storage_rate_w"],cap/dt[:,None]*(np.asarray(temp)-old),
                                   rtol=1e-10,atol=1e-10)):
            raise ValueError("selected thermal predecessor or storage changed")
    states=[row["result"].get("friction_state") for row in histories]
    if bool(physical.get("friction_scope"))!=any(s is not None for s in states):
        raise ValueError("selected friction scope and history disagree")
    if any(s is not None for s in states):
        from ..garment.friction_history import TangentialReturn
        from ..garment.friction_transport import transport_predecessor,verify_crossing,frame_body_reaction
        if any(s is None for s in states):
            raise ValueError("selected friction history incomplete")
        previous=None
        original_bf=None
        for x,s,row in zip(xyz,states,histories):
            a=np.asarray(s["frame_axes"])
            N=np.asarray(s["normal_load_n"])
            k=np.asarray(s["stiffness_n_per_m"])
            mu=np.asarray(s["mu"])
            ids=np.asarray(s["body_face_ids"])
            if (a.shape!=(n,3,2) or not np.allclose(np.swapaxes(a,1,2)@a,np.eye(2),atol=1e-10,rtol=0)
                    or any(v.shape!=(n,) for v in (N,k,mu,ids))
                    or ids.dtype.kind not in "iu" or np.any(ids<0)
                    or np.any(N<0) or np.any(k<=0) or np.any(mu<0)
                    or not all(np.isfinite(v).all() for v in (a,N,k,mu))
                    or type(s["reaction_iterations"]) is not int or s["reaction_iterations"]<1
                    or not np.isfinite(s["reaction_tolerance_n"]) or s["reaction_tolerance_n"]<=0
                    or not np.isfinite(s["actual_normal_reaction_n"]).all()
                    or np.shape(s["actual_normal_reaction_n"])!=(n,)
                    or np.any(np.abs(s["actual_normal_reaction_n"]-N)>s["reaction_tolerance_n"])):
                raise ValueError("selected friction frame or reaction changed")
            result=row["result"]
            body=result["friction_body_xyz_m"]
            bf=result["friction_body_faces"]
            cage=result["surface_cage"]
            if (original_bf is not None and not np.array_equal(bf,original_bf)) or (
                    hasattr(cage,"body") and (not np.array_equal(body,cage.body)
                    or not np.array_equal(bf,cage.body_faces))):
                raise ValueError("selected friction body incidence changed")
            original_bf=bf
            if previous is not None:
                keep=(previous["normal_load_n"]>0)&(N>0)
                expected=transport_predecessor(body,bf,ids,previous,N,s["plastic_before_m"])
                if (not np.array_equal(k,previous["stiffness_n_per_m"])
                        or not np.array_equal(mu,previous["mu"])
                        or not np.allclose(s["plastic_before_m"][keep],expected[keep],rtol=0,atol=1e-12)):
                    raise ValueError("selected friction predecessor changed")
            result=row["result"]
            terms=result["friction_terms"]
            if len(terms)!=1 or not isinstance(terms[0],TangentialReturn):
                raise ValueError("selected friction operator changed")
            term=terms[0]
            actual=term.verify_reactions(x,result["surface_cage"],result["mechanical"]["balance"],ids,
                                        tolerance_n=s["reaction_tolerance_n"])
            if not np.array_equal(actual,s["actual_normal_reaction_n"]):
                raise ValueError("selected friction reaction readback changed")
            for field,value in term.state(x).items():
                if np.shape(s[field])!=value.shape or not np.allclose(s[field],value,rtol=1e-10,atol=1e-12):
                    raise ValueError("selected friction response changed")
            verify_crossing(body,bf,ids,previous,s)
            body_force=frame_body_reaction(body,bf,ids,x,term)
            if not np.allclose(s["body_tangential_reaction_n"],body_force,rtol=0,atol=1e-12):
                raise ValueError("selected friction body work adjoint changed")
            previous=s
        extra["friction_body_xyz_m"]=np.stack([row["result"]["friction_body_xyz_m"] for row in histories])
        extra["friction_body_faces"]=bf
        extra.update({"friction_"+key:np.stack([s[key] for s in states]) for key in states[0]})
    return {"faces":faces,"face_rest_uv_m":rest,"assembly_to_source":source,
            **extra,
            "seam_node_pairs":pairs,"ideal_weld":np.array(first["ideal_weld"]),
            "ordinal":np.array([k[0] for k in keys]),"pose_id":np.array([k[1] for k in keys]),
            "weight":np.array(weights),"xyz_m":np.stack(xyz),"temperature_k":np.stack(temp),
            **{f"chart_{i}_to_assembly":m for i,m in enumerate(maps)}}


def write_selected_layout(pattern,report,output_dir,*,tolerance_mm=1e-7):
    """Write and read back SVG/DXF + material identity manifest atomically.

    Refuse existing target directory. The caller owns downstream machine
    and physical validation; the returned promotion is always zero.
    """
    layout=report["evaluation"]["process_evaluation"]["strict_cut_realization"]
    geometry=selected_primitives(pattern,layout,tolerance_mm=tolerance_mm)
    physical=report["evaluation"].get("assembled_physics")
    assembly=None if physical is None else selected_assembly_arrays(pattern,physical,tolerance_mm=tolerance_mm)
    if assembly is not None and "admitted_history_demand" in report:
        roster=[(int(r["ordinal"]),str(r["pose_id"]),float(r["weight"])) for r in report["admitted_history_demand"]]
        actual=list(zip(assembly["ordinal"],assembly["pose_id"],assembly["weight"]))
        if roster!=actual:
            raise ValueError("selected export lost original admitted history roster")
    calibration=report["evaluation"]["process_evaluation"].get("material_calibration")
    thermal_calibration=report["evaluation"]["process_evaluation"].get("thermal_calibration")
    registration=report.get("registered_body_transport")
    if registration is not None and registration["target_carrier_sha256"]!=report.get("body_carrier_sha256"):
        raise ValueError("selected registered body carrier changed")
    target=Path(output_dir)
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        raise ValueError("selected export target already exists")
    with TemporaryDirectory(dir=target.parent,prefix=".smii-layout-") as temporary:
        stage=Path(temporary)/"layout"
        stage.mkdir()
        svg=stage/"pattern.svg"
        dxf=stage/"pattern.dxf"
        svg.write_text(render_selected_svg(geometry),encoding="utf-8")
        _write_dxf(dxf,geometry)
        verify_selected_svg(svg.read_text(encoding="utf-8"),geometry,tolerance_mm)
        verify_selected_dxf(dxf,geometry,tolerance_mm)
        files=[svg,dxf]
        if assembly is not None:
            asset=stage/"assembly.npz"
            np.savez_compressed(asset,**assembly)
            with np.load(asset,allow_pickle=False) as data:
                if set(data.files)!=set(assembly) or any(not np.array_equal(data[k],v) for k,v in assembly.items()):
                    raise ValueError("serialized assembly readback changed")
            files.append(asset)
        grain=layout.get("grain_policy")
        grain_record=None if grain is None else {**grain,"chart_angles_rad":{k:v.tolist() for k,v in grain["chart_angles_rad"].items()}}
        notches=[(name,*({**side,"source_edge":list(map(int,side["source_edge"])),
                     "sew_point_mm":side["sew_point_mm"].tolist(),"cut_point_mm":side["cut_point_mm"].tolist()}
                     for side in (a,b))) for name,a,b in layout["notch_pairs"]]
        manifest={"schema":"smii.selected_layout.v1","promotion":0,
            "source_mesh_sha256":pattern.source_mesh_sha256,"units":"mm",
            "registered_body_transport":registration,
            "material_calibration":calibration,
            "thermal_calibration":thermal_calibration,
            "seam_calibration":None if physical is None else physical.get("seam_calibration"),
            "seam_quadrature":None if physical is None else physical.get("seam_quadrature"),
            "incident_guard":False if physical is None else physical.get("incident_guard",False),
            "friction_scope":None if physical is None else physical.get("friction_scope"),
            "cut_backend_comparison":report.get("cut_backend_comparison"),
            "coordinate_system":"Cartesian sheet; SVG y=height-y",
            "sheet_mm":[geometry["width_mm"],geometry["height_mm"]],
            "grain_scope":geometry["grain_scope"],"grain_policy":grain_record,
            "notch_pairs":notches,"verification_tolerance_mm":tolerance_mm,
            "assembly_history_count":0 if assembly is None else len(assembly["ordinal"]),
            "charts":geometry["charts"],"seams":[s.to_dict() for s in pattern.seams],
            "primitives":[{**r,"points_mm":r["points_mm"].tolist()} for r in geometry["primitives"]],
            "sha256":{p.name:sha256(p.read_bytes()).hexdigest() for p in files}}
        (stage/"manifest.json").write_text(json.dumps(manifest,allow_nan=False,indent=2),encoding="utf-8")
        os.rename(stage,target)
    return {"svg":target/"pattern.svg","dxf":target/"pattern.dxf",
            "manifest":target/"manifest.json",
            **({"assembly":target/"assembly.npz"} if assembly is not None else {}),"promotion":0}

"""Original ROM identity -> source-addressed sewn physical history.

A source history is a declared cloth correspondence, not inferred anatomy.
All accepted ordinals, including zero-weight samples, must be present.
"""
from dataclasses import dataclass
from copy import deepcopy
from types import MappingProxyType
from hashlib import sha256
import numpy as np

from .separator_design import welded_cut_incidence, solve_coupled_cut
from ..rom.basis import matrix_digest


@dataclass(frozen=True)
class BoundHistory:
    ordinal: int
    pose_id: str
    weight: float
    xyz_m: np.ndarray
    source: object
    demand: object


def _array(value, shape, *, boolean=False):
    a=np.array(value,copy=True)
    if boolean and a.dtype.kind!="b":
        raise ValueError("expected explicit Boolean constraints")
    if not boolean:
        a=a.astype(float)
    if a.shape!=shape or not np.isfinite(a).all():
        raise ValueError("invalid source history field")
    a.setflags(write=False)
    return a


def carrier_digest(vertices, faces):
    h=sha256()
    for value,dtype in ((vertices,"<f8"),(faces,"<i8")):
        a=np.ascontiguousarray(value,dtype=dtype)
        h.update(np.asarray(a.shape,dtype="<i8").tobytes())
        h.update(a.tobytes())
    return h.hexdigest()


def bind_rom_histories(aggregation, projector, source_histories, required_fields, node_count,
                       *, source_carrier_sha256):
    """Bind exact original admitted ordinal/pose identities and field residuals.

    source_histories[(ordinal, pose_id)] contains xyz_m, applied_n,
    free_mask, fixed_k, heat_w, separator, optional lower_bound_m, and
    demand[field] (uncompressed same-carrier vertex values). The caller
    owns cloth correspondence, units, physical boundary conditions and
    provenance. This is not an anatomical registration algorithm.
    """
    fields=tuple(required_fields)
    if not fields or len(set(fields))!=len(fields) or projector.vertex_count!=node_count:
        raise ValueError("required demand fields and source carrier must agree")
    n=node_count
    basis=np.asarray(projector.basis.matrix,dtype=float)
    if basis.shape!=(n,projector.component_count) or not np.isfinite(basis).all():
        raise ValueError("invalid original basis")
    if aggregation.basis_matrix_sha256!=matrix_digest(basis):
        raise ValueError("original aggregation basis is absent or mismatched")
    terms={}
    weights={}
    for field in fields:
        rows=aggregation.movement_terms[field]
        by_key={}
        for row in rows:
            key=(row.ordinal,row.pose_id)
            w=float(row.effective_weight)
            if (type(row.ordinal) is not int or not isinstance(row.pose_id,str)
                    or not row.pose_id or key in by_key
                    or not np.isfinite([row.base_weight,row.task_weight,w]).all()
                    or min(row.base_weight,row.task_weight,w)<0
                    or not np.isclose(w,row.base_weight*row.task_weight,rtol=1e-12,atol=0)):
                raise ValueError("invalid original ROM term")
            if key in weights and weights[key]!=w:
                raise ValueError("different measures for one history")
            weights[key]=w
            by_key[key]=row
        terms[field]=by_key
    keys=set(weights)
    rejected={i for i,_,_ in aggregation.rejected_movements}
    ordinals={i for i,_ in keys}
    if (len(keys)!=aggregation.sample_count or len(ordinals)!=len(keys)
            or ordinals & rejected or ordinals|rejected!=set(range(aggregation.total_samples))
            or set(source_histories)!=keys
            or any(set(rows)!=keys for rows in terms.values())
            or not np.isfinite(sum(weights.values())) or sum(weights.values())<=0):
        raise ValueError("incomplete or inconsistent admitted history coverage")
    bound=[]
    for ordinal,pose_id in sorted(keys):
        key=(ordinal,pose_id)
        raw=source_histories[key]
        if raw.get("source_carrier_sha256")!=source_carrier_sha256:
            raise ValueError("history references a different source carrier")
        if (any(type(v) is not int or not 0<=v<n for v in raw["fixed_k"])
                or any(type(v) is not int or not 0<=v<n for v in raw["separator"])):
            raise ValueError("invalid source thermal node identity")
        xyz=_array(raw["xyz_m"],(n,3))
        source={"applied_n":_array(raw["applied_n"],(n,3)),
                "free_mask":_array(raw["free_mask"],(n,3),boolean=True),
                "heat_w":_array(raw["heat_w"],(n,)),
                "fixed_k":MappingProxyType(dict(raw["fixed_k"])),
                "separator":tuple(raw["separator"])}
        if "lagged_friction" in raw:
            from .shell_energy import LaggedFriction
            lag=LaggedFriction.bind(**dict(raw["lagged_friction"]))
            if lag.reference_xyz.shape!=(n,3):
                raise ValueError("lagged friction does not match cloth carrier")
            source["lagged_friction"]=lag
        if "body_surface" in raw:
            from ..meshing.material_geometry import triangles,frame
            body,faces=raw["body_surface"]
            body=np.array(body,dtype=float,copy=True)
            faces=np.array(faces,copy=True)
            if not frame(triangles(body,faces))[-1].all():
                raise ValueError("singular history body surface")
            body.setflags(write=False)
            faces.setflags(write=False)
            source["body_surface"]=(body,faces)
        if "lower_bound_m" in raw:
            lower=np.array(raw["lower_bound_m"],dtype=float,copy=True)
            if lower.shape!=(n,3) or np.isnan(lower).any() or np.isposinf(lower).any():
                raise ValueError("invalid source contact lower bounds")
            lower.setflags(write=False)
            source["lower_bound_m"]=lower
        demand={}
        for field in fields:
            actual=_array(raw["demand"][field],(n,))
            coeff=_array(terms[field][key].coefficients,(basis.shape[1],))
            reconstructed=_array(basis@coeff,(n,))
            transfer=_array(raw.get("demand_transfer_error",{}).get(field,np.zeros(n)),(n,))
            if np.any(transfer<0):
                raise ValueError("negative demand transfer error")
            error=_array(np.abs(actual-reconstructed)+transfer,(n,))
            demand[field]=MappingProxyType({"actual":actual,"reconstructed":reconstructed,
                                            "absolute_error":error,"transfer_error":transfer})
        bound.append(BoundHistory(ordinal,pose_id,weights[key],xyz,
                     MappingProxyType(source),MappingProxyType(demand)))
    return tuple(bound)


def assembly_source_order(domain, assembly, n):
    """Refuse ambiguous source loads: require bijection after declared sewing."""
    lookup={}
    for chart,mapping in zip(domain.charts,assembly["chart_to_assembly"]):
        for v,s in zip(mapping,chart.source_vertex_ids):
            v,s=int(v),int(s)
            if v in lookup and lookup[v]!=s:
                raise ValueError("weld joins distinct source identities")
            lookup[v]=s
    if (set(lookup)!=set(range(assembly["node_count"]))
            or len(lookup)!=n or set(lookup.values())!=set(range(n))):
        raise ValueError("source load transport requires bijective sewn node correspondence")
    return np.array([lookup[v] for v in range(n)],dtype=int)


def history_evaluator(bound, history_gate, conductance_for_design, solver_policy=None, *,
                      trajectory_segments=(),sweep_policy=None):
    """Evaluate every admitted history before weighting the actual solved energy."""
    policy=dict(solver_policy or {})
    if any(k in policy for k in ('stitch_stiffness_n_per_m','seam_conductance_w_per_k')):
        raise ValueError('compliant seams require explicit per-cut-node history loads and constraints')
    segments=tuple((tuple(a),tuple(b)) for a,b in trajectory_segments)
    roster={(row.ordinal,row.pose_id):row for row in bound}
    if (segments and sweep_policy is None) or (sweep_policy is not None and not segments):
        raise ValueError("declare both trajectory segments and swept clearance policy")
    if any(a not in roster or b not in roster or a==b for a,b in segments):
        raise ValueError("trajectory must use actual distinct admitted history identities")
    if segments and any("body_surface" not in roster[key].source for pair in segments for key in pair):
        raise ValueError("swept trajectory requires actual body surfaces")
    if "lower_bound_m" in policy or "body_surface" in policy or "shell_reference_xyz" in policy or "lagged_friction" in policy:
        raise ValueError("contact and reference geometry belong to source history/candidate")

    def evaluate(design_id,domain,uv,laws,motions,weights):
        if (len(motions)!=len(bound) or not np.array_equal(motions,np.stack([b.xyz_m for b in bound]))
                or not np.allclose(weights,np.array([b.weight for b in bound])/sum(b.weight for b in bound),
                                   rtol=1e-12,atol=0)):
            raise ValueError("physical evaluation lost original admitted histories")
        try:
            assembly=welded_cut_incidence(domain,uv)
            order=assembly_source_order(domain,assembly,len(bound[0].xyz_m))
        except ValueError:
            # A candidate-specific incidence refusal must not abort the
            # remaining finite cut/material family.
            return None
        inverse=np.argsort(order)
        conductivity=np.array(conductance_for_design(design_id,deepcopy(domain),tuple(a.copy() for a in uv),laws),
                              dtype=float,copy=True)
        if (conductivity.shape!=(len(laws),) or not np.isfinite(conductivity).all()
                or np.any(conductivity<=0)):
            raise ValueError("invalid design-specific sheet conductance")
        reports=[]
        energy=[]
        dissipated=[]
        for row in bound:
            src=row.source
            fixed={int(inverse[v]):t for v,t in src["fixed_k"].items()}
            separator=[int(inverse[v]) for v in src["separator"]]
            lower=src.get("lower_bound_m")
            lag=src.get("lagged_friction")
            friction=None if lag is None else {"reference_xyz":lag.reference_xyz[order],
                "normals":lag.normals[order],"normal_load_n":lag.normal_load_n[order],
                "mu":lag.mu[order],"smoothing_m":lag.smoothing_m}
            # Candidate material rest is independent of posed body geometry.
            # For curved rest use a separately supplied source rest producer;
            # a preferred angle is explicit in this finite route.
            try:
                result=solve_coupled_cut(domain,uv,row.xyz_m[order],laws,conductivity,
                    src["applied_n"][order],src["free_mask"][order],fixed,
                    src["heat_w"][order],separator,
                    lower_bound_m=None if lower is None else lower[order],
                    body_surface=src.get("body_surface"),lagged_friction=friction,**policy)
            except (ValueError,np.linalg.LinAlgError):
                return None
            if not result["converged"]:
                return None
            # Reopen consumer geometry in original source order, but retain
            # actual chart and assembly realization for manufacturing.
            result["source_xyz_m"]=result["xyz_m"][inverse].copy()
            result["source_temperature_k"]=result["thermal"]["temperature_k"][inverse].copy()
            result["assembly_to_source"]=order.copy()
            result["seam_source_edges"]=tuple(sorted(domain.seam_pairs))
            if not history_gate(row,deepcopy(result)):
                return None
            response=result["mechanical"]["response"]
            e=float(response.get("total_stored_energy_j",response["energy_j"].sum()))
            if not np.isfinite(e) or e<0:
                raise ValueError("invalid solved material energy")
            energy.append(e)
            dissipated.append(float(response.get("incremental_dissipation_j",0.)))
            reports.append({"ordinal":row.ordinal,"pose_id":row.pose_id,
                            "weight":row.weight,"result":result})
        swept=[]
        if segments:
            from .surface_contact import swept_mesh_clearance
            solved={(r["ordinal"],r["pose_id"]):r["result"] for r in reports}
            for a,b in segments:
                x0,x1=solved[a],solved[b]
                body0,bf0=roster[a].source["body_surface"]
                body1,bf1=roster[b].source["body_surface"]
                if not np.array_equal(bf0,bf1):
                    raise ValueError("swept body incidence changed")
                report=swept_mesh_clearance(x0["xyz_m"],x1["xyz_m"],assembly["faces"],
                    body0,body1,bf0,**dict(sweep_policy))
                if not report["clear"]:
                    return None
                swept.append((a,b,report))
        return {"objective_j":float(np.asarray(weights)@energy),
                "swept_trajectory":tuple(swept),
                "history_energy_j":tuple(energy),"history_dissipation_j":tuple(dissipated),"histories":tuple(reports),"promotion":0}
    return evaluate


def demand_upper(row, field):
    """Conservative finite source-field upper enclosure, not a continuous bound."""
    d=row.demand[field]
    upper=d["reconstructed"]+d["absolute_error"]
    if not np.isfinite(upper).all():
        raise ValueError("nonfinite upper demand")
    return np.maximum(upper,d["actual"])


def demand_lower(row, field):
    d=row.demand[field]
    lower=d["reconstructed"]-d["absolute_error"]
    if not np.isfinite(lower).all():
        raise ValueError("nonfinite lower demand")
    return np.minimum(lower,d["actual"])


def finite_demand_gate(row, report, *, temperature_cap_field=None,
                       line_force_floor_field=None, source_directions=None,
                       seam_risk_field=None, seam_risk_threshold=None,
                       seam_footprint_radius_m=None):
    """Explicit finite physical consumers on the solved SOURCE carrier.

    Temperature cap is a nodal absolute K field (piecewise-linear model).
    Line force floor is N/m, constant achieved triangle resultant checked
    against the largest upper nodal demand on each triangle. Direction is
    an explicit nonzero coefficient pair in the ordered current edge basis
    (x1-x0,x2-x0), not a world axis or inferred anatomical direction.
    Seam risk is a declared scalar P1 field; every face whose upper nodal
    risk exceeds the threshold is conservatively considered risky. A
    centroid/triangle-radius lower distance bound rejects seam footprints
    that could touch those faces in the solved world embedding. This is
    a conservative Euclidean broad phase for a surface-distance footprint,
    not a collision, pressure, chafe, continuous ROM or calibrated model.
    """
    if all(v is None for v in (temperature_cap_field,line_force_floor_field,seam_risk_field)):
        raise ValueError("at least one explicit physical demand consumer required")
    if not report["converged"]:
        return False
    if temperature_cap_field is not None:
        cap=demand_lower(row,temperature_cap_field)
        if np.any(cap<=0):
            raise ValueError("temperature cap must be absolute K")
        if np.any(report["source_temperature_k"]>cap):
            return False
    order=np.asarray(report["assembly_to_source"])
    faces=order[report["assembly"]["faces"]]
    xyz=np.asarray(report["source_xyz_m"])
    triangles=xyz[faces]
    if line_force_floor_field is not None:
        directions=np.asarray(source_directions,dtype=float)
        if directions.shape!=(len(faces),2) or not np.isfinite(directions).all():
            raise ValueError("explicit direction per ordered source face required")
        edges=triangles[:,1:]-triangles[:,:1]
        v=np.einsum("fi,fij->fj",directions,edges)
        norm=np.linalg.norm(v,axis=1)
        if not np.isfinite(norm).all() or np.any(norm<=0):
            raise ValueError("singular source direction")
        v=v/norm[:,None]
        N=report["mechanical"]["response"]["current_line_force_n_per_m"]
        achieved=np.einsum("fi,fij,fj->f",v,N,v)
        floor=demand_upper(row,line_force_floor_field)
        if np.any(floor<0):
            raise ValueError("line force floor must be nonnegative N/m")
        if not np.isfinite(achieved).all() or np.any(achieved<floor[faces].max(axis=1)):
            return False
    if seam_risk_field is not None:
        if (seam_risk_threshold is None or seam_footprint_radius_m is None
                or not np.isfinite([seam_risk_threshold,seam_footprint_radius_m]).all()
                or seam_footprint_radius_m<0):
            raise ValueError("explicit seam risk threshold and footprint radius required")
        risky=triangles[demand_upper(row,seam_risk_field)[faces].max(axis=1)>seam_risk_threshold]
        if len(risky):
            center=risky.mean(axis=1)
            radius=np.linalg.norm(risky-center[:,None,:],axis=2).max(axis=1)
            for a,b in report["seam_source_edges"]:
                edge=xyz[b]-xyz[a]
                length2=float(edge@edge)
                if not np.isfinite(length2) or length2<=0:
                    return False
                t=np.clip((center-xyz[a])@edge/length2,0.,1.)
                distance=np.linalg.norm(center-(xyz[a]+t[:,None]*edge),axis=1)
                if not np.isfinite(distance).all() or np.any(distance<=radius+seam_footprint_radius_m):
                    return False
    return True

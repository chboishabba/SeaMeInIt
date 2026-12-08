"""Complete sampler-native kinematic history bundle; no physical load inference."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os
import numpy as np
from ..meshing.material_geometry import triangles, frame, deformation_stretches


def write_native_history(path, neutral_vertices, native_faces, rows, rejected,
                         *, total_samples, provenance):
    """Persist every native accepted pose, uncompressed proxy and ordinal.

    These are sampler-side legality admissions, not downstream PDA or
    human-fit admission. Rejected ordinals are explicit. No target remap.
    """
    v=np.asarray(neutral_vertices,dtype=float)
    faces=np.asarray(native_faces)
    if not frame(triangles(v,faces))[-1].all():
        raise ValueError("singular native reference")
    rows=tuple(rows)
    rejected=tuple(rejected)
    if not rows or not isinstance(provenance,dict) or not provenance:
        raise ValueError("nonempty native history and provenance required")
    ordinals=np.array([r["metadata"]["source_ordinal"] for r in rows])
    dropped=np.array([r["ordinal"] for r in rejected],dtype=np.int64)
    poses=np.stack([r["vertices"] for r in rows]).astype(float)
    fields=np.stack([r["field"] for r in rows]).astype(float)
    weights=np.array([r["weight"] for r in rows],dtype=float)
    if (type(total_samples) is not int or total_samples<1
            or ordinals.dtype.kind not in "iu" or ordinals.shape!=(len(rows),)
            or len(set(ordinals))!=len(rows) or len(set(dropped))!=len(rejected)
            or np.any(ordinals[1:]<=ordinals[:-1])
            or any(type(row["ordinal"]) is not int for row in rejected)
            or set(ordinals)&set(dropped)
            or set(ordinals)|set(dropped)!=set(range(total_samples))
            or poses.shape!=(len(rows),*v.shape) or fields.shape!=(len(rows),len(v))
            or not all(np.isfinite(a).all() for a in (poses,fields,weights))
            or np.any(weights<0)):
        raise ValueError("incomplete or invalid native roster")
    if any(np.any(deformation_stretches(v,pose,faces)[:,1]<=1e-12) for pose in poses):
        raise ValueError("singular native posed material deformation")
    meta={"schema":"smii.native_rom_history.v1",
          "field_semantics":"kinematic seam_sensitivity proxy, not physical demand",
          "admission":"sampler legality only",
          "total_samples":total_samples,"provenance":provenance,
          "rejected":list(rejected),"promotion":0}
    target=Path(path)
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with NamedTemporaryFile(dir=target.parent,suffix=".npz",delete=False) as stream:
            tmp=stream.name
            np.savez_compressed(stream,neutral_vertices=v,native_faces=faces,
                ordinal=ordinals,pose_id=np.array([str(r["pose_id"]) for r in rows]),
                weight=weights,posed_vertices=poses,seam_sensitivity=fields,
                metadata_json=np.array(json.dumps(meta,allow_nan=False)))
        os.replace(tmp,target)
    finally:
        if tmp is not None and os.path.exists(tmp):
            os.unlink(tmp)
    return target


def read_native_history(path):
    """Read exact native geometry and sample roster without pickle."""
    with np.load(path,allow_pickle=False) as payload:
        a={key:payload[key].copy() for key in payload.files}
    meta=json.loads(str(a.pop("metadata_json")))
    if meta.get("schema")!="smii.native_rom_history.v1" or meta.get("promotion")!=0:
        raise ValueError("invalid native history schema")
    v,f=a["neutral_vertices"],a["native_faces"]
    if not frame(triangles(v,f))[-1].all():
        raise ValueError("singular native history reference")
    ids=a["ordinal"]
    n=len(ids)
    rejected=meta["rejected"]
    dropped=[row["ordinal"] for row in rejected]
    if (not n or ids.shape!=(n,) or ids.dtype.kind not in "iu"
            or len(set(ids))!=n or any(type(i) is not int for i in dropped)
            or np.any(ids[1:]<=ids[:-1])
            or len(set(dropped))!=len(dropped) or set(ids)&set(dropped)
            or set(ids)|set(dropped)!=set(range(meta["total_samples"]))
            or a["pose_id"].shape!=(n,) or a["pose_id"].dtype.kind!="U"
            or a["weight"].shape!=(n,) or np.any(a["weight"]<0)
            or a["posed_vertices"].shape!=(n,*v.shape)
            or a["seam_sensitivity"].shape!=(n,len(v))
            or not all(np.isfinite(a[key]).all() for key in
                       ("weight","posed_vertices","seam_sensitivity"))):
        raise ValueError("invalid native history roster or arrays")
    if any(np.any(deformation_stretches(v,pose,f)[:,1]<=1e-12) for pose in a["posed_vertices"]):
        raise ValueError("singular native posed material deformation")
    for value in a.values():
        value.setflags(write=False)
    return {**a,"meta":meta}


def aggregate_native_history(path, projector, *, required_fields,
                             demand_provider, observations_provider, gate,sequence_policy=None,
                             registered_transport=None):
    """Recover original ordinals after native legality and original PDA gating.

    Demand and gate observations must be supplied independently. The native
    kinematic proxy is a named input, never silently treated as N/m, Pa or K.
    Returns original RomAggregation with original source ordinals plus actual
    uncompressed body histories suitable for the independent cloth adapter.
    """
    from dataclasses import replace
    from .aggregation import RomSample, aggregate_fields, RejectionReason
    from ..garment.history_physics import carrier_digest
    fields=tuple(required_fields)
    if (not fields or len(set(fields))!=len(fields) or gate is None
            or not callable(demand_provider) or not callable(observations_provider)):
        raise ValueError("explicit physical demand, observations and admission gate required")
    bundle=read_native_history(path)
    if sequence_policy not in (None,"sampler_admitted"):
        raise ValueError("invalid native sequence policy")
    if (bundle["meta"]["rejected"] and "seam_tear_risk_dynamic" in gate.rules
            and sequence_policy!="sampler_admitted"):
        raise ValueError("native gaps require explicit sampler-admitted fatigue clock")
    v,f=bundle["neutral_vertices"],bundle["native_faces"]
    registration=None
    if registered_transport is not None:
        from ..meshing.registered_body_transport import RegisteredBodyTransport, RegisteredBodyAtlas, OrderedBodyTransport
        if not isinstance(registered_transport,(RegisteredBodyTransport,RegisteredBodyAtlas,OrderedBodyTransport)):
            raise ValueError("expected explicit registered body transport")
        registered_transport.validate_native(v,f)
        v,f=registered_transport.target_vertices,registered_transport.target_faces
        registration=registered_transport.evidence()
    if (projector.basis.vertices is None
            or not np.array_equal(projector.basis.vertices,v)
            or projector.vertex_count!=len(v)):
        raise ValueError("basis is not bound to native reference vertices")
    ids=bundle["ordinal"]
    samples=[]
    actual=[]
    digest=carrier_digest(v,f)
    for ordinal,pid,weight,pose,proxy in zip(ids,bundle["pose_id"],bundle["weight"],
            bundle["posed_vertices"],bundle["seam_sensitivity"]):
        key=(int(ordinal),str(pid))
        if registered_transport is not None:
            # Preserve the native roster; a failed target pose refuses the
            # registration, never silently drops a rare movement.
            pose=registered_transport.pose(pose)
            proxy=registered_transport.proxy(proxy)
        raw=demand_provider(key,pose.copy(),proxy.copy())
        if set(raw)!=set(fields):
            raise ValueError("demand provider did not supply every required field")
        demand={field:np.array(raw[field],dtype=float,copy=True) for field in fields}
        fits={field:projector.fit_field(value) for field,value in demand.items()}
        obs=observations_provider(key,pose.copy())
        from collections.abc import Mapping
        if (not isinstance(obs,Mapping) or any(not isinstance(k,str) or
                not isinstance(v,(int,float,bool,np.number,np.bool_)) or not np.isfinite(v)
                for k,v in obs.items())):
            raise ValueError("invalid native PDA observations")
        obs={k:bool(v) if isinstance(v,(bool,np.bool_)) else float(v) for k,v in obs.items()}
        samples.append(RomSample(key[1],{field:fit["coefficients"] for field,fit in fits.items()},
                           observations=obs,weight=float(weight)))
        actual.append({"source_carrier_sha256":digest,"xyz_m":pose.copy(),"demand":demand})
    # Existing original gate and reduction own this admission, not the reader.
    a=aggregate_fields(samples,projector,field_keys=fields,gate=gate)
    terms={field:tuple(replace(term,ordinal=int(ids[term.ordinal])) for term in ts)
           for field,ts in a.movement_terms.items()}
    rejected=tuple((int(ids[i]),pid,reasons) for i,pid,reasons in a.rejected_movements)
    native=tuple((row["ordinal"],str(row["pose_id"]),(str(row["reason"]),))
                 for row in bundle["meta"]["rejected"])
    total=bundle["meta"]["total_samples"]
    reasons=a.rejection_report.reasons
    if native:
        reasons=tuple(reasons)+(RejectionReason("sampler_legality_filter",
            "Rejected by native sampler legality filter","error",len(native)),)
    rr=replace(a.rejection_report,total_samples=total,rejected_samples=total-a.sample_count,
               rejection_rate=(total-a.sample_count)/total,reasons=reasons)
    result=replace(a,total_samples=total,rejection_report=rr,movement_terms=terms,
                   rejected_movements=tuple(sorted(native+rejected)))
    by_original={int(i):row for i,row in zip(ids,actual)}
    histories={(t.ordinal,t.pose_id):by_original[t.ordinal] for t in terms[fields[0]]}
    return {"aggregation":result,"body_histories":histories,"reference_vertices":v,
            "reference_faces":f,"native_metadata":bundle["meta"],"registered_body_transport":registration,
            "pda_sequence_scope":"ordered sampler-admitted subsequence; native gaps are not elapsed-time samples",
            "promotion":0}

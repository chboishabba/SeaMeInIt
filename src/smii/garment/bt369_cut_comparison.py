"""Original BT369 candidate generator joined to the whole physical cut search.

BT369 receives no privileged UV, constitutive or manufacturing acceptance.
The measured serializer field must refer to the same ordered source carrier.
"""
from types import SimpleNamespace
import numpy as np
from .cut_domain import materialize_cut_domain,incidence


def merge_bt369_candidates(vertices,faces,forest,forbidden_edges,*,failure_field,
                           source_carrier_sha256,distortion_threshold,provenance,
                           policies=None,max_policies=18,max_nodes=4096):
    from .history_physics import carrier_digest
    from ..unwrap.bt369_pattern_serializer import (
        BT369PatternPolicy,build_bt369_pattern_partition,default_bt369_pattern_policy_grid)
    if (carrier_digest(vertices,faces)!=source_carrier_sha256
            or not isinstance(provenance,str) or not provenance.strip()
            or type(max_nodes) is not int or max_nodes<1 or len(vertices)>max_nodes
            or type(max_policies) is not int or not 1<=max_policies<=18):
        raise ValueError("BT369 requires same measured carrier and bounded policy budget")
    grid=default_bt369_pattern_policy_grid() if policies is None else tuple(
        BT369PatternPolicy(**dict(policy)) for policy in policies)
    if not grid or len(grid)>max_policies:
        raise ValueError("BT369 policy budget exceeded")
    v=np.asarray(vertices,dtype=float); f=np.asarray(faces)
    forbidden={tuple(sorted(e)) for e in forbidden_edges}
    internal={e:rows for e,rows in incidence(f).items() if len(rows)==2}
    aliases={}
    def add(cut,source):
        aliases.setdefault(cut,[]).append(source)
    for candidate in forest:
        add(tuple(sorted(tuple(sorted(e)) for e in candidate)),{"backend":"dual_forest"})
    refused=[]
    for policy in grid:
        result=build_bt369_pattern_partition(vertices=v,panel=SimpleNamespace(faces=f),
            failure_field=failure_field,distortion_threshold=distortion_threshold,
            policy=policy,panel_id="whole_source")
        label={"backend":"bt369","policy":policy.policy_key,"topology_hash":result.topology_hash}
        cut=tuple(sorted({tuple(sorted(c.mesh_edge)) for c in result.cut_edges}))
        if (not result.face_coverage_complete or not result.faces_pairwise_disjoint
                or any(e not in internal for e in cut)):
            raise ValueError("BT369 original incidence or coverage changed")
        for c in result.cut_edges:
            if {c.face_a,c.face_b}!={r[0] for r in internal[tuple(sorted(c.mesh_edge))]}:
                raise ValueError("BT369 cut does not reopen its original face adjacency")
        try:
            if forbidden.intersection(cut):
                raise ValueError("prohibited_footprint")
            domain=materialize_cut_domain(v,f,cut)
            partition=sorted(tuple(sorted(c.source_face_ids)) for c in domain.charts)
            if partition!=sorted(tuple(sorted(c)) for c in result.partition):
                raise ValueError("BT369 face partition does not reopen")
            if not all(c.is_disk for c in domain.charts):
                raise ValueError("not_disk_chart")
        except ValueError as exc:
            refused.append({**label,"cut":cut,"reason":str(exc)})
            continue
        add(cut,label)
    return tuple(aliases),{"source_carrier_sha256":source_carrier_sha256,
        "failure_field_provenance":provenance,"policy_count":len(grid),
        "candidate_origins":tuple((cut,tuple(labels)) for cut,labels in aliases.items()),
        "topology_refusals":tuple(refused),"promotion":0}


def score_backend_families(metadata,comparisons):
    """Use actual fully evaluated joint score, not a serializer proxy."""
    aliases=dict(metadata["candidate_origins"])
    out={name:{"evaluated":0,"refused":0,"best":None} for name in ("dual_forest","bt369")}
    for material,rows in comparisons:
        for cut,score,status in rows:
            for backend in {label["backend"] for label in aliases[cut]}:
                group=out.setdefault(backend,{"evaluated":0,"refused":0,"best":None})
                if score is None:
                    group["refused"]+=1
                else:
                    group["evaluated"]+=1
                    candidate=(score,material,cut)
                    if group["best"] is None or candidate<group["best"]:
                        group["best"]=candidate
    out["bt369"]["topology_policy_refusals"]=len(metadata["topology_refusals"])
    return {**metadata,"same_objective_comparison":out}

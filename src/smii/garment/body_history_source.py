"""Produce independent cloth histories from admitted body ROM and declared anchors.

Kinematic geometry and scalar demand pullback are explicit. Physical loads,
thermal anchors and constraints must be supplied by an independent policy;
neither seam sensitivity nor body displacement is converted into pressure.
"""
from dataclasses import replace
import numpy as np
from ..rom.basis import KernelBasis, KernelProjector, matrix_digest
from ..rom.aggregation import FieldStats
from .history_physics import carrier_digest, bind_rom_histories


def produce_cloth_histories(body_vertices,body_faces,cloth_vertices,cloth_faces,
        correspondence,aggregation,projector,body_histories,required_fields,
        boundary_conditions,*,reference_tolerance_m,common_refinement=None,retain_body_surface=False):
    fields=tuple(required_fields)
    if (not fields or len(set(fields))!=len(fields) or not callable(boundary_conditions)
            or not np.isfinite(reference_tolerance_m) or reference_tolerance_m<0):
        raise ValueError("explicit demand and boundary producer required")
    if (not np.array_equal(correspondence.body_faces,body_faces)
            or correspondence.body_count!=len(body_vertices)
            or projector.vertex_count!=len(body_vertices)
            or aggregation.basis_matrix_sha256!=matrix_digest(projector.basis.matrix)):
        raise ValueError("body correspondence or original basis mismatch")
    if (projector.basis.vertices is not None
            and not np.array_equal(projector.basis.vertices,body_vertices)):
        raise ValueError("basis reference vertices mismatch")
    reopened=correspondence.geometry(body_vertices)
    if (reopened.shape!=np.shape(cloth_vertices)
            or not np.isfinite(cloth_vertices).all()
            or np.max(np.linalg.norm(reopened-cloth_vertices,axis=1))>reference_tolerance_m):
        raise ValueError("cloth reference does not reopen from declared anchors")
    body_digest=carrier_digest(body_vertices,body_faces)
    cloth_digest=carrier_digest(cloth_vertices,cloth_faces)
    transfer=correspondence.scalar
    if common_refinement is not None:
        if (not np.array_equal(common_refinement.source_faces,body_faces)
                or not np.array_equal(common_refinement.target_faces,cloth_faces)
                or len(common_refinement.source_uv)!=len(body_vertices)
                or len(common_refinement.target_uv)!=len(cloth_vertices)
                or not np.allclose(correspondence.scalar(common_refinement.source_uv),
                                   common_refinement.target_uv,rtol=0,atol=1e-10)):
            raise ValueError("common refinement does not match declared body/cloth addresses")
        transfer=common_refinement.project
    cloth_basis=KernelBasis.from_arrays(transfer(projector.basis.matrix),
                     vertices=cloth_vertices,normalization=("common_chart_Galerkin" if common_refinement is not None
                                                           else "body_basis_P1_pullback"))
    cp=KernelProjector(cloth_basis)
    terms={field:tuple(aggregation.movement_terms[field]) for field in fields}
    first=terms[fields[0]]
    keys={(t.ordinal,t.pose_id) for t in first}
    if (len(keys)!=len(first) or set(body_histories)!=keys
            or any(len(ts)!=len(keys) or {(t.ordinal,t.pose_id) for t in ts}!=keys
                   for ts in terms.values())):
        raise ValueError("body history roster mismatch")
    stats={}
    for field,ts in terms.items():
        v=np.stack([cp.project(t.coefficients) for t in ts])
        w=np.asarray([t.effective_weight for t in ts],dtype=float)
        if not np.isfinite(w).all() or np.any(w<0) or not np.isfinite(w.sum()) or w.sum()<=0:
            raise ValueError("invalid transferred history measure")
        w=w/w.sum()
        mean=w@v
        stats[field]=FieldStats(mean,v.max(axis=0),w@((v-mean)**2),len(ts))
    ca=replace(aggregation,per_field=stats,per_edge_field={},diagnostics={},edges=None,
               movement_terms=terms,basis_matrix_sha256=matrix_digest(cloth_basis.matrix))
    histories={}
    provenance={}
    for key in sorted(keys):
        raw=body_histories[key]
        if raw.get("source_carrier_sha256")!=body_digest:
            raise ValueError("body history references different carrier")
        pose=np.array(raw["xyz_m"],dtype=float,copy=True)
        xyz=correspondence.geometry(pose)
        demand={field:transfer(raw["demand"][field]) for field in fields}
        transfer_error=({field:common_refinement.nodal_error_envelope(
                    raw["demand"][field],demand[field]) for field in fields}
                    if common_refinement is not None else {})
        # Policy returns physical cloth-node arrays, not inferred body-node
        # forces. It may use measurements, prescribed loads or a calibrated
        # model, and must declare what it is doing.
        bc=dict(boundary_conditions(key,pose.copy(),xyz.copy(),
                     {k:v.copy() for k,v in demand.items()}))
        origin=bc.pop("provenance",None)
        if not isinstance(origin,str) or not origin.strip():
            raise ValueError("physical boundary conditions require provenance")
        if set(bc)&{"xyz_m","demand","source_carrier_sha256","demand_transfer_error","body_surface"}:
            raise ValueError("boundary policy cannot replace geometry or demand")
        provenance[key]=origin
        histories[key]={**bc,"source_carrier_sha256":cloth_digest,
                        "xyz_m":xyz,"demand":demand,"demand_transfer_error":transfer_error}
        if retain_body_surface:
            histories[key]["body_surface"]=(pose.copy(),np.array(body_faces,copy=True))
    bound=bind_rom_histories(ca,cp,histories,fields,len(cloth_vertices),
                              source_carrier_sha256=cloth_digest)
    return {"aggregation":ca,"projector":cp,"source_histories":histories,
            "bound":bound,"body_carrier_sha256":body_digest,
            "cloth_carrier_sha256":cloth_digest,
            "body_basis_sha256":aggregation.basis_matrix_sha256,
            "correspondence":correspondence,"boundary_provenance":provenance,
            "demand_scope":("common-chart P1 overlay enclosure" if common_refinement is not None
                            else "nodal pullback; no continuous cross-face envelope"),
            "common_refinement":common_refinement,
            "promotion":0}

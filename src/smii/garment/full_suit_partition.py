"""Full-suit garment partitioner integrating region atlas, seam topology, and conformal unwrapping."""

from __future__ import annotations

import hashlib
from copy import deepcopy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .chart_unwrap import (
    UnwrapConfig,
    extract_boundary_loops,
    solve_sparse_lscm,
    unwrap_chart,
)
from .pattern_model import FullSuitPattern, PatternChart
from .region_atlas import RegionAtlas, RegionAtlasConfig
from .rom_relief import minimum_rom_relief, open_mesh_along_route
from .seam_topology import SeamTopologyExtractor


def _compute_mesh_sha256(vertices: np.ndarray, faces: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(vertices).tobytes())
    h.update(np.ascontiguousarray(faces).tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class FullSuitPartitionConfig:
    atlas_config: RegionAtlasConfig | None = None
    unwrap_config: UnwrapConfig | None = None
    allowance_mm: float = 10.0
    seam_type: str = "overlock"
    apply_rom_relief: bool = True


class FullSuitPartitioner:
    """End-to-end full-suit partitioner generating 2D pattern charts and global seam topology."""

    def __init__(self, config: FullSuitPartitionConfig | None = None) -> None:
        self.config = config or FullSuitPartitionConfig()
        atlas_cfg = self.config.atlas_config or RegionAtlasConfig(z_coronal=-0.035)
        self.atlas = RegionAtlas(atlas_cfg)
        self.seam_extractor = SeamTopologyExtractor(
            allowance_mm=self.config.allowance_mm,
            default_seam_type=self.config.seam_type,
        )

    def partition(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        vertex_costs: np.ndarray | None = None,
    ) -> tuple[FullSuitPattern, dict[str, Any]]:
        """Transform 3D body geometry into a validated FullSuitPattern."""
        verts = np.asarray(vertices, dtype=np.float64)
        tri_faces = np.asarray(faces, dtype=np.int64)
        mesh_sha = _compute_mesh_sha256(verts, tri_faces)

        # 1. Segment mesh faces into garment regions
        regions = self.atlas.build_regions(verts, tri_faces)

        # 2. Extract global seam graph and boundary edge classifications
        seams, boundary_kinds = self.seam_extractor.extract_seams(verts, tri_faces, regions)

        # 3. Conformal unwrap for each chart with physical scale in mm
        charts: list[PatternChart] = []
        chart_map: dict[str, PatternChart] = {}
        for r in regions:
            sub_faces = tri_faces[r.source_face_ids]
            unique_v, inv_map = np.unique(sub_faces, return_inverse=True)
            local_verts = verts[unique_v]
            local_faces = inv_map.reshape(sub_faces.shape).astype(np.int64)

            chart: PatternChart | None = None
            if (
                self.config.apply_rom_relief
                and ("sleeve" in r.region_id or "leg" in r.region_id)
                and len(local_faces) >= 4
            ):
                try:
                    loops = extract_boundary_loops(local_faces)
                    if loops:
                        start_v = int(loops[0][0])
                        if "sleeve_left" in r.region_id:
                            end_v = int(np.argmax(local_verts[:, 0]))
                        elif "sleeve_right" in r.region_id:
                            end_v = int(np.argmin(local_verts[:, 0]))
                        else:
                            end_v = int(np.argmin(local_verts[:, 1]))

                        if start_v != end_v:
                            if vertex_costs is not None:
                                costs = np.asarray(vertex_costs[unique_v], dtype=np.float64)
                            else:
                                costs = np.zeros(len(local_verts), dtype=np.float64)

                            route = minimum_rom_relief(
                                local_verts, local_faces, costs, start_v, end_v
                            )
                            new_verts, new_faces, source_sub = open_mesh_along_route(
                                local_verts, local_faces, route
                            )
                            cfg_u = self.config.unwrap_config or UnwrapConfig()
                            uv_m = solve_sparse_lscm(new_verts, new_faces, cfg_u)
                            uv_mm = uv_m * 1000.0
                            new_loops = extract_boundary_loops(new_faces)
                            actual_source_ids = unique_v[source_sub].astype(np.int64)
                            chart = PatternChart(
                                chart_id=r.region_id,
                                region_id=r.region_id,
                                source_face_ids=r.source_face_ids,
                                uv_mm=uv_mm,
                                local_faces=new_faces,
                                boundary_loops=new_loops,
                                source_vertex_ids=actual_source_ids,
                            )
                except Exception:
                    chart = None

            if chart is None:
                chart = unwrap_chart(
                    verts,
                    tri_faces,
                    region_id=r.region_id,
                    source_face_ids=r.source_face_ids,
                    config=self.config.unwrap_config,
                )

            charts.append(chart)
            chart_map[r.region_id] = chart

        # 4. Measure seam arc-length errors across connected charts
        seam_diagnostics: list[dict[str, Any]] = []
        for s in seams:
            l_chart = chart_map.get(s.left.chart_id)
            r_chart = chart_map.get(s.right.chart_id)
            l3d, r3d, e_3d = self.seam_extractor.compute_3d_seam_lengths(verts, s)
            e_uv = (
                self.seam_extractor.compute_uv_seam_error(s, l_chart, r_chart)
                if l_chart and r_chart
                else 0.0
            )
            seam_diagnostics.append(
                {
                    "seam_id": s.seam_id,
                    "left_chart": s.left.chart_id,
                    "right_chart": s.right.chart_id,
                    "length_left_3d_mm": float(l3d * 1000.0),
                    "length_right_3d_mm": float(r3d * 1000.0),
                    "error_3d_relative": float(e_3d),
                    "error_uv_relative": float(e_uv),
                }
            )

        pattern = FullSuitPattern(
            source_mesh_sha256=mesh_sha,
            regions=regions,
            charts=tuple(charts),
            seams=seams,
            boundary_kinds=boundary_kinds,
        )

        diagnostics = {
            "source_mesh_sha256": mesh_sha,
            "region_count": len(regions),
            "chart_count": len(charts),
            "seam_count": len(seams),
            "total_faces": len(tri_faces),
            "total_vertices": len(verts),
            "seam_diagnostics": seam_diagnostics,
        }

        return pattern, diagnostics


    def partition_from_cut_candidates(
        self, vertices, faces, motions, weights, candidates, forbidden_edges,
        law_for_chart, *, seam_weight_j_per_m, max_relative_seam_mismatch,
        material_id="diagnostic_membrane", chart_geometry=None,
        response_admissible=None, process_evaluate=None, assembled_evaluate=None,
        score_ceiling_j=None, prune_outer_score=True,
    ):
        """Whole-domain alternative to named region partitioning.

        Candidates can come from the existing BT369 partition/cut trees or
        the bounded exact oracle. No prescribed number of regions. This
        emits an inspectable FullSuitPattern, never Gate-7 authority.
        """
        from .cut_domain import incidence, select_cut_domain_result
        from .joint_metric import evaluate_domain
        from ..meshing.material_atlas import material_charts_for_cut
        from .pattern_model import GarmentRegion, SeamSide, SeamConnection, BoundaryKind

        xyz = np.asarray(vertices,dtype=float)
        tri = np.asarray(faces)
        policy = dict(seam_weight_j_per_m=seam_weight_j_per_m,
                      max_relative_seam_mismatch=max_relative_seam_mismatch,
                      chart_geometry=chart_geometry,response_admissible=response_admissible,
                      assembled_evaluate=(None if assembled_evaluate is None else
                          lambda *args: assembled_evaluate(material_id,*args)))

        def evaluate(domain,ceiling=None):
            from .seam_topology import ordered_cut_seams
            try:
                ordered_cut_seams(domain,[f"derived_{i}" for i in range(len(domain.charts))],
                    allowance_mm=self.config.allowance_mm,seam_type=self.config.seam_type)
            except ValueError:
                return None
            result = evaluate_domain(domain,motions,weights,law_for_chart,score_ceiling_j=ceiling,**policy)
            if result is None or process_evaluate is None:
                return result
            process = process_evaluate(material_id,deepcopy(domain),deepcopy(result))
            if process is None:
                return None
            # The producer supplies machine feasibility and an explicitly
            # objective-scaled nonnegative cost in joule-equivalent units.
            cost = float(process["objective_cost_j"])
            if not np.isfinite(cost) or cost < 0:
                raise ValueError("invalid manufacturing objective cost")
            score = result["score_j"] + cost
            if not np.isfinite(score):
                raise ValueError("nonfinite joint design objective")
            return {**result,"mechanical_seam_score_j":result["score_j"],
                    "score_j":score,"process_evaluation":deepcopy(process)}

        best, comparisons = select_cut_domain_result(xyz,tri,candidates,forbidden_edges,evaluate,
            evaluate_bounded=evaluate if prune_outer_score else None,score_ceiling_j=score_ceiling_j)
        if best is None:
            return None, {"promotion":0,"comparisons":comparisons,
                          "blocker":"no_feasible_evaluated_candidate"}
        key, domain, result = best
        charts = []
        regions = []
        material_atlas = {}
        for cid, (chart,uv) in enumerate(zip(domain.charts,result["uv_m"])):
            name = f"derived_{cid}"
            source_charts = material_charts_for_cut(xyz,tri,chart,uv)
            if material_atlas.keys() & source_charts.keys():
                raise ValueError("selected charts overlap source-face ownership")
            material_atlas.update({fid:(name,local) for fid,local in source_charts.items()})
            ids = np.asarray(chart.source_face_ids,dtype=np.int64)
            regions.append(GarmentRegion(name,ids,material_id,(0.,0.,0.)))
            charts.append(PatternChart(
                name,name,ids,uv*1000.,chart.faces,
                tuple(np.asarray(loop,dtype=np.int64) for loop in chart.boundary_cycles),
                chart.source_vertex_ids,
            ))
        if set(material_atlas) != set(range(len(tri))):
            raise ValueError("selected material atlas does not cover source faces")
        from .seam_topology import ordered_cut_seams
        seams=ordered_cut_seams(domain,[c.chart_id for c in charts],
            allowance_mm=self.config.allowance_mm,seam_type=self.config.seam_type)
        boundaries={seam.seam_id:BoundaryKind.SEAM for seam in seams}
        for e,rows in incidence(tri).items():
            if len(rows)==1:
                boundaries[f"opening_{e[0]}_{e[1]}"] = BoundaryKind.OPENING
        strict=result.get("process_evaluation",{}).get("strict_cut_realization")
        if strict is not None:
            if tuple(c.chart_id for c in strict["charts"])!=tuple(c.chart_id for c in charts):
                raise ValueError("selected process chart identity changed")
            for a,b in zip(strict["charts"],charts):
                if (not np.array_equal(a.uv_mm,b.uv_mm) or not np.array_equal(a.local_faces,b.local_faces)
                        or not np.array_equal(a.source_vertex_ids,b.source_vertex_ids)):
                    raise ValueError("selected process geometry changed")
            charts=list(strict["charts"])
            seams=strict["seams"]
        pattern = FullSuitPattern(_compute_mesh_sha256(xyz,tri),tuple(regions),
                                  tuple(charts),tuple(seams),boundaries)
        return pattern, {"promotion":0,"selected_cut":key[1],
                         "comparisons":comparisons,"evaluation":result,
                         "material_atlas":material_atlas,
                         "claim":"diagnostic metric/cut realization, contact and manufacture not accepted"}


    def partition_from_design_candidates(
        self, vertices, faces, motions, weights, cuts, forbidden_edges,
        designs, *, seam_weight_j_per_m, max_relative_seam_mismatch,
        response_admissible, process_evaluate=None, assembled_evaluate=None,
        prune_outer_score=True,
    ):
        """Evaluate a whole-domain finite joint cut/material/rest-metric family.

        designs: iterable of (unique design id, law_for_chart, chart_geometry).
        Each law may return a spatial per-face field. A geometry callback may
        supply a candidate rest chart; None uses the existing LSCM path.
        The same caller-defined demand gate receives the actual response for
        EVERY pose, including zero-weight poses. None is a diagnostic-only
        comparison, not evidence of support. No independent regional minima
        are stitched together. This is exhaustive only for the declared family.
        """
        family=tuple(designs)
        cut_family=tuple(tuple(cut) for cut in cuts)
        forbidden=tuple(forbidden_edges)
        motions=np.array(motions,dtype=float,copy=True)
        weights=np.array(weights,dtype=float,copy=True)
        motions.setflags(write=False)
        weights.setflags(write=False)
        if not family or not cut_family:
            raise ValueError("nonempty declared design and cut families required")
        ids=[d[0] for d in family]
        if any(not isinstance(x,str) or not x for x in ids) or len(set(ids))!=len(ids):
            raise ValueError("unique nonempty material design ids required")
        best=None
        comparisons=[]
        for name, law, geometry in family:
            pattern, report=self.partition_from_cut_candidates(
                vertices,faces,motions,weights,cut_family,forbidden,law,
                seam_weight_j_per_m=seam_weight_j_per_m,
                max_relative_seam_mismatch=max_relative_seam_mismatch,
                material_id=name,chart_geometry=geometry,
                response_admissible=response_admissible,process_evaluate=process_evaluate,
                assembled_evaluate=assembled_evaluate,prune_outer_score=prune_outer_score,
                score_ceiling_j=None if best is None else best[0][0])
            comparisons.append((name,report["comparisons"]))
            if pattern is None:
                continue
            key=(report["evaluation"]["score_j"],name,report["selected_cut"])
            if best is None or key<best[0]:
                best=(key,pattern,report)
        if best is None:
            return None,{"promotion":0,"joint_comparisons":comparisons,
                         "blocker":"no_feasible_joint_design"}
        key,pattern,report=best
        return pattern,{**report,"selected_material_design":key[1],
                        "joint_comparisons":comparisons,
                        "demand_gate_supplied":response_admissible is not None,
                        "process_evaluator_supplied":process_evaluate is not None,
                        "assembled_evaluator_supplied":assembled_evaluate is not None,
                        "claim":"finite joint design comparison; no contact or manufacturing promotion"}


    def partition_from_rom_histories(self, vertices, faces, aggregation, projector,
            source_histories, required_fields, cuts, forbidden_edges, designs, *,
            history_gate, seam_weight_j_per_m, max_relative_seam_mismatch,
            process_evaluate, conductance_for_design, solver_policy=None, cut_generation=None, manufacturing_policy=None,
            trajectory_segments=(),sweep_policy=None,split_load_policy=None,prune_outer_score=True,calibrated_materials=None,calibrated_sheets=None):
        """Use admitted original ROM identities and coupled physics before selection.

        The source history producer supplies explicitly source-addressed cloth
        initial positions, loads and boundary conditions, plus uncompressed
        demand values for each required field. No body-to-cloth inference.
        Both physical demand and process gates are mandatory on this route.
        """
        from .history_physics import bind_rom_histories, history_evaluator, carrier_digest
        if not all(callable(x) for x in (history_gate,process_evaluate,conductance_for_design)):
            raise ValueError("coupled ROM route requires physical/process gates and design conductance")
        bound=bind_rom_histories(aggregation,projector,source_histories,
                                 required_fields,len(vertices),source_carrier_sha256=carrier_digest(vertices,faces))
        generated=False
        backend_comparison=None
        if cuts is None:
            from .cut_domain import geometry_cut_family,incidence
            from .history_physics import demand_upper
            if cut_generation is None:
                raise ValueError("generated cuts require explicit risk and search policy")
            cfg=dict(cut_generation)
            bt369=cfg.pop("bt369",None)
            field=cfg.pop("risk_field")
            risk_scale=float(cfg.pop("risk_scale"))
            length_scale=float(cfg.pop("length_scale"))
            if not np.isfinite([risk_scale,length_scale]).all() or min(risk_scale,length_scale)<0:
                raise ValueError("invalid cut generation ranking weights")
            risk=np.maximum.reduce([demand_upper(row,field) for row in bound])
            xyz=np.asarray(vertices,dtype=float)
            costs={e:float(np.linalg.norm(xyz[e[0]]-xyz[e[1]])*(length_scale+risk_scale*max(0.,risk[e[0]],risk[e[1]])))
                   for e,rows in incidence(faces).items() if len(rows)==2}
            forbidden_edges=tuple(forbidden_edges)
            cuts=geometry_cut_family(vertices,faces,costs,forbidden_edges,**cfg)
            if bt369 is not None:
                from .bt369_cut_comparison import merge_bt369_candidates
                cuts,backend_comparison=merge_bt369_candidates(vertices,faces,cuts,forbidden_edges,**dict(bt369))
                # A backend comparison needs measured scores, not incumbent-pruned unknown scores.
                prune_outer_score=False
            generated=True
            if not cuts:
                return None,{"promotion":0,"blocker":"no_generated_disk_candidate","cut_backend_comparison":backend_comparison}
        elif cut_generation is not None:
            raise ValueError("choose supplied cuts or generated whole-domain family")
        seam_line=(solver_policy or {}).get("seam_line_law")
        if seam_line is not None:
            from .seam_calibration import CalibratedSeamLine
            if not isinstance(seam_line,CalibratedSeamLine):
                raise ValueError("expected calibrated seam line")
            if seam_line.evidence["seam_process"]!=self.config.seam_type:
                raise ValueError("selected sewing process differs from measured seam coupon")
            for roster in (calibrated_materials,calibrated_sheets):
                if roster is not None and any(m.evidence["material_lot"]!=seam_line.evidence["material_lot"] for m in roster.values()):
                    raise ValueError("seam and fabric coupons have different material lots")
        if calibrated_materials is not None or calibrated_sheets is not None:
            from .material_calibration import CalibratedMembrane,CalibratedSheet
            materials=None if calibrated_materials is None else dict(calibrated_materials)
            sheets=None if calibrated_sheets is None else dict(calibrated_sheets)
            designs=tuple(designs)
            names={d[0] for d in designs}
            for roster,kind in ((materials,CalibratedMembrane),(sheets,CalibratedSheet)):
                if roster is not None and (set(roster)!=names
                        or not all(isinstance(m,kind) for m in roster.values())):
                    raise ValueError("measured material roster must cover actual design candidates")
            if materials is not None and sheets is not None:
                if any(materials[n].evidence["material_lot"]!=sheets[n].evidence["material_lot"] for n in names):
                    raise ValueError("mechanical and thermal coupons have different material lots")
            previous_process=process_evaluate
            def process_evaluate(name,domain,result):
                material=None if materials is None else materials[name]
                sheet=None if sheets is None else sheets[name]
                if ((material is not None and not material.check_selected(result))
                        or (sheet is not None and not sheet.check_selected(result))):
                    return None
                evidence=previous_process(name,domain,result)
                if evidence is None:
                    return None
                return {**evidence,
                        "material_calibration":None if material is None else deepcopy(material.evidence),
                        "thermal_calibration":None if sheet is None else deepcopy(sheet.evidence)}
        if manufacturing_policy is not None:
            from ..manufacturing.cut_realization import compile_cut_realization
            mp=dict(manufacturing_policy)
            rate=float(mp.pop("fabric_cost_j_per_m2"))
            if "chart_grain_angles_rad" in mp:
                raise ValueError("grain axes must come from selected material laws")
            grain_declared=any(k in mp for k in ("sheet_warp_angle_rad","grain_tolerance_rad"))
            if not np.isfinite(rate) or rate<0:
                raise ValueError("invalid fabric area objective rate")
            original_process=process_evaluate
            def process_evaluate(name,domain,result):
                try:
                    axes=tuple(tuple(law["grain_angle_rad"] for law in laws)
                               for laws in result["chart_material_laws"]) if grain_declared else None
                    layout=compile_cut_realization(domain,result["uv_m"],
                        seam_allowance_mm=self.config.allowance_mm,seam_type=self.config.seam_type,
                        chart_grain_angles_rad=axes,**mp)
                except ValueError:
                    return None
                if layout is None:
                    return None
                physical_process=original_process(name,domain,{**result,"strict_cut_realization":deepcopy(layout)})
                if physical_process is None:
                    return None
                base=float(physical_process["objective_cost_j"])
                if not np.isfinite(base) or base<0:
                    raise ValueError("invalid physical process objective")
                return {**physical_process,"objective_cost_j":base+rate*layout["fabric_area_m2"],
                    "strict_cut_realization":layout}
        evaluate=history_evaluator(bound,history_gate,conductance_for_design,solver_policy,
            trajectory_segments=trajectory_segments,sweep_policy=sweep_policy,split_load_policy=split_load_policy)
        pattern,report=self.partition_from_design_candidates(
            vertices,faces,[row.xyz_m for row in bound],
            [row.weight for row in bound],cuts,forbidden_edges,designs,
            seam_weight_j_per_m=seam_weight_j_per_m,
            max_relative_seam_mismatch=max_relative_seam_mismatch,
            response_admissible=None,process_evaluate=process_evaluate,
            assembled_evaluate=evaluate,prune_outer_score=prune_outer_score)
        if backend_comparison is not None:
            from .bt369_cut_comparison import score_backend_families
            backend_comparison=score_backend_families(backend_comparison,report["joint_comparisons"])
        return pattern,{**report,"history_gate_supplied":True,"geometry_generated_cuts":generated,
            "cut_backend_comparison":backend_comparison,
            "source_carrier_sha256":carrier_digest(vertices,faces),
            "basis_matrix_sha256":aggregation.basis_matrix_sha256,
            "admitted_history_demand":tuple({"ordinal":r.ordinal,"pose_id":r.pose_id,
                "weight":r.weight,"fields":{k:dict(v) for k,v in r.demand.items()}}
                for r in bound)}


    def partition_from_body_histories(self, body_vertices, body_faces,
            cloth_vertices, cloth_faces, correspondence, aggregation, projector,
            body_histories, required_fields, boundary_conditions, cuts,
            forbidden_edges, designs, *, reference_tolerance_m, common_refinement=None, **policy):
        """Independent body -> cloth source producer -> existing physical search.

        Body-to-cloth anchors are explicit and may be many-to-one. The
        source boundary producer provides actual cloth loads and constraints;
        the geometry map is a kinematic initializer, not a contact equation.
        """
        from .body_history_source import produce_cloth_histories
        source=produce_cloth_histories(body_vertices,body_faces,cloth_vertices,
            cloth_faces,correspondence,aggregation,projector,body_histories,
            required_fields,boundary_conditions,reference_tolerance_m=reference_tolerance_m,
            common_refinement=common_refinement,
            retain_body_surface=((policy.get("solver_policy") or {}).get("surface_policy") is not None
                                 or policy.get("sweep_policy") is not None))
        pattern,report=self.partition_from_rom_histories(cloth_vertices,cloth_faces,
            source["aggregation"],source["projector"],source["source_histories"],
            required_fields,cuts,forbidden_edges,designs,**policy)
        return pattern,{**report,"body_carrier_sha256":source["body_carrier_sha256"],
            "body_basis_sha256":source["body_basis_sha256"],
            "boundary_provenance":source["boundary_provenance"],
            "body_cloth_correspondence":source["correspondence"],
            "demand_scope":source["demand_scope"],
            "common_refinement":source["common_refinement"]}


    def partition_from_native_history(self,archive,projector,cloth_vertices,cloth_faces,
            correspondence,required_fields,demand_provider,observations_provider,gate,
            boundary_conditions,cuts,forbidden_edges,designs,*,reference_tolerance_m,
            common_refinement=None,sequence_policy=None,registered_transport=None,**policy):
        """Original native archive -> PDA -> independent cloth -> actual pattern.

        Demand/observations, anatomical correspondence and physical boundary
        conditions are explicit independent producers. No proxy-to-pressure
        inference or body/carrier normalization. Finite acceptance only.
        """
        from ..rom.native_history import aggregate_native_history
        required_fields=tuple(required_fields)
        source=aggregate_native_history(archive,projector,required_fields=required_fields,
            demand_provider=demand_provider,observations_provider=observations_provider,
            gate=gate,sequence_policy=sequence_policy,registered_transport=registered_transport)
        pattern,report=self.partition_from_body_histories(source["reference_vertices"],
            source["reference_faces"],cloth_vertices,cloth_faces,correspondence,
            source["aggregation"],projector,source["body_histories"],required_fields,
            boundary_conditions,cuts,forbidden_edges,designs,
            reference_tolerance_m=reference_tolerance_m,common_refinement=common_refinement,
            **policy)
        return pattern,{**report,"native_metadata":source["native_metadata"],
            "pda_sequence_scope":source["pda_sequence_scope"],
            "registered_body_transport":source["registered_body_transport"],
            "original_rejected_movements":source["aggregation"].rejected_movements,
            "original_total_samples":source["aggregation"].total_samples}


def save_full_suit_pattern(
    pattern: FullSuitPattern,
    npz_path: Path | str,
) -> None:
    """Save pattern charts and geometry arrays into a compressed NPZ bundle."""
    target = Path(npz_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, Any] = {
        "source_mesh_sha256": np.array([pattern.source_mesh_sha256]),
        "chart_count": np.array([len(pattern.charts)]),
    }

    for i, c in enumerate(pattern.charts):
        prefix = f"chart_{i}_{c.chart_id}_"
        arrays[f"{prefix}uv_mm"] = c.uv_mm
        arrays[f"{prefix}source_face_ids"] = c.source_face_ids
        arrays[f"{prefix}source_vertex_ids"] = c.source_vertex_ids
        arrays[f"{prefix}local_faces"] = c.local_faces
        arrays[f"{prefix}features_json"] = np.array(
            [json.dumps([feature.to_dict() for feature in c.features])]
        )

    np.savez_compressed(target, **arrays)


def export_selected_pattern(pattern: FullSuitPattern, report, output_dir: Path | str, *,
                            tolerance_mm=1e-7):
    """Use the actual selected strict fabrication layout; never reflatten."""
    from ..manufacturing.selected_export import write_selected_layout
    if pattern is None:
        raise ValueError("cannot export a refused design")
    return write_selected_layout(pattern,report,output_dir,tolerance_mm=tolerance_mm)


__all__ = [
    "FullSuitPartitionConfig",
    "FullSuitPartitioner",
    "save_full_suit_pattern",
    "export_selected_pattern",
]

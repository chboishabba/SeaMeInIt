"""Numerical whole-domain metric/material reference for cut candidate search.

Uses the existing LSCM backend on actual cut corners. The membrane model is
a declared orthotropic Green-strain diagnostic, not contact or PPE validation.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np
from shapely.geometry import Polygon, Point, LineString
from shapely.strtree import STRtree

from .chart_unwrap import solve_sparse_lscm
from .cut_domain import CutChart, CutDomain


@dataclass(frozen=True)
class MembraneLaw:
    # Effective extensional coefficients in N/m; not yarn Young modulus.
    warp: float
    weft: float
    shear: float
    coupling: float
    min_stretch: tuple[float, float]
    max_stretch: tuple[float, float]
    max_abs_cosine: float
    grain_angle_rad: float = 0.0

    def __post_init__(self):
        vals = [self.warp,self.weft,self.shear,self.coupling,
                *self.min_stretch,*self.max_stretch,self.max_abs_cosine,self.grain_angle_rad]
        if (not np.isfinite(vals).all()
                or min(self.warp,self.weft,self.shear) <= 0
                or abs(self.coupling) >= np.sqrt(self.warp)*np.sqrt(self.weft)
                or len(self.min_stretch) != 2 or len(self.max_stretch) != 2
                or any(a <= 0 or b < a for a,b in zip(self.min_stretch,self.max_stretch))
                or not 0 <= self.max_abs_cosine < 1):
            raise ValueError("invalid positive definite membrane law or strain limits")


def planar_embedding(chart: CutChart, uv):
    """Strict finite triangle-intersection referee with indexed broad phase.

    Adjacent triangles may share precisely their declared common subface.
    Positive area or disk topology alone cannot establish this.
    """
    uv = np.asarray(uv,dtype=float)
    if not chart.is_disk or uv.shape != (len(chart.vertices),2) or not np.isfinite(uv).all():
        return False
    coords = uv[chart.faces]
    a,b = coords[:,1]-coords[:,0],coords[:,2]-coords[:,0]
    if np.any(a[:,0]*b[:,1]-a[:,1]*b[:,0] <= 0):
        return False
    boundary = Polygon(uv[list(chart.boundary_cycles[0])])
    if not boundary.is_valid or boundary.area <= 0:
        return False
    polygons = [Polygon(t) for t in coords]
    if any(not p.is_valid or p.area<=0 for p in polygons):
        return False
    tree=STRtree(polygons)
    for i,p in enumerate(polygons):
        # Disjoint bounding boxes cannot intersect. Shared material
        # vertices/edges have identical coordinates, hence cannot be
        # excluded by this broad phase. Keep the original exact GEOS
        # predicates on every remaining pair, including touches.
        for j in sorted(int(j) for j in tree.query(p) if j<i):
            q = polygons[j]
            inter = p.intersection(q)
            common = sorted(set(chart.faces[i]).intersection(chart.faces[j]))
            if len(common) == 0:
                if not inter.is_empty:
                    return False
            elif len(common) == 1:
                if not inter.equals(Point(uv[common[0]])):
                    return False
            elif len(common) == 2:
                if not inter.equals(LineString(uv[common])):
                    return False
            else:
                return False
    return True


def metric_response(uv, local_faces, posed_vertices, law: MembraneLaw):
    """Return directional stretches, shear and membrane energy per face.

    UV coordinates are physical unstressed material metres. Posed geometry
    is a material correspondence, not a spatial nearest-neighbour mapping.
    """
    if not isinstance(law, MembraneLaw):
        laws = tuple(law)
        if len(laws) != len(local_faces) or not all(isinstance(x, MembraneLaw) for x in laws):
            raise ValueError("expected a material law at every face")
        parts = [metric_response(uv,local_faces[i:i+1],posed_vertices,x)
                 for i,x in enumerate(laws)]
        return {"stretch":np.concatenate([p["stretch"] for p in parts]),
                "cosine":np.concatenate([p["cosine"] for p in parts]),
                "energy_j":np.concatenate([p["energy_j"] for p in parts]),
                "second_piola_n_per_m":np.concatenate([p["second_piola_n_per_m"] for p in parts]),
                "first_piola_n_per_m":np.concatenate([p["first_piola_n_per_m"] for p in parts]),
                "internal_corner_force_n":np.concatenate([p["internal_corner_force_n"] for p in parts]),
                "current_line_force_n_per_m":np.concatenate([p["current_line_force_n_per_m"] for p in parts]),
                "admissible":all(p["admissible"] for p in parts)}
    u = np.asarray(uv,dtype=float)[local_faces]
    p = np.asarray(posed_vertices,dtype=float)[local_faces]
    du = np.stack((u[:,1]-u[:,0],u[:,2]-u[:,0]),axis=-1)
    dx = np.stack((p[:,1]-p[:,0],p[:,2]-p[:,0]),axis=-1)
    determinant = np.linalg.det(du)
    if np.any(determinant <= 0) or not np.isfinite(dx).all():
        raise ValueError("invalid material metric")
    deformation = dx @ np.linalg.inv(du)
    c,s = np.cos(law.grain_angle_rad),np.sin(law.grain_angle_rad)
    grain = np.asarray([[c,-s],[s,c]])
    fg = deformation @ grain
    metric = fg.transpose(0,2,1) @ fg
    if not np.isfinite(metric).all() or np.any(np.linalg.eigvalsh(metric)[:,0] <= 0):
        raise ValueError("singular assembled metric")
    stretch = np.sqrt(np.diagonal(metric,axis1=1,axis2=2))
    cosine = metric[:,0,1] / (stretch[:,0]*stretch[:,1])
    e0,e1 = (metric[:,0,0]-1)/2,(metric[:,1,1]-1)/2
    engineering_shear = metric[:,0,1]
    energy_density = .5*(law.warp*e0**2 + law.weft*e1**2
                         + 2*law.coupling*e0*e1 + law.shear*engineering_shear**2)
    energy = energy_density * determinant / 2
    if not np.isfinite(energy).all() or np.any(energy < 0):
        raise ValueError("nonfinite or negative membrane energy")
    # dW/dE for the SAME declared Green strain energy. Off-diagonal
    # terms use the symmetric-tensor contraction (gamma=2 E12).
    # S is a reference-area membrane resultant; F S F^T / J is its
    # current-area, world-frame pushforward (N/m), NOT contact pressure.
    second_piola = np.empty_like(metric)
    second_piola[:,0,0] = law.warp*e0 + law.coupling*e1
    second_piola[:,1,1] = law.weft*e1 + law.coupling*e0
    second_piola[:,0,1] = second_piola[:,1,0] = law.shear*engineering_shear
    # Work-conjugate first Piola resultant in the original UV basis.
    # Nodal internal force is minus the discrete energy gradient.
    first_piola = fg @ second_piola @ grain.T
    inv_du = np.linalg.inv(du)
    grad_shape = np.concatenate((-inv_du.sum(axis=1)[:,None,:], inv_du), axis=1)
    corner_force = -(determinant/2)[:,None,None] * (grad_shape @ first_piola.transpose(0,2,1))
    if not np.isfinite(corner_force).all():
        raise ValueError("nonfinite membrane force")
    area_ratio = np.sqrt(np.linalg.det(metric))
    current = (fg @ second_piola @ fg.transpose(0,2,1))/area_ratio[:,None,None]
    if not np.isfinite(current).all() or not np.isfinite(second_piola).all():
        raise ValueError("nonfinite membrane resultant")
    admissible = (np.all(stretch >= law.min_stretch)
                  and np.all(stretch <= law.max_stretch)
                  and np.all(np.abs(cosine) <= law.max_abs_cosine))
    return {"stretch":stretch,"cosine":cosine,"energy_j":energy,
            "second_piola_n_per_m":second_piola,
            "first_piola_n_per_m":first_piola,
            "internal_corner_force_n":corner_force,
            "current_line_force_n_per_m":current,
            "admissible":bool(admissible)}


def assemble_internal_force(local_faces, corner_force, vertex_count):
    """Scatter signed work-conjugate corner forces onto actual material nodes.

    Repeated vertices across incident triangles are summed. Seam contact
    requires an explicit constraint/reaction model; never merge merely
    spatially coincident nodes here.
    """
    faces = np.asarray(local_faces)
    forces = np.asarray(corner_force, dtype=float)
    if (not isinstance(vertex_count, (int, np.integer)) or vertex_count <= 0
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in "iu"
            or not len(faces) or faces.min() < 0 or faces.max() >= vertex_count
            or forces.shape != (*faces.shape, 3) or not np.isfinite(forces).all()):
        raise ValueError("invalid membrane force incidence")
    result = np.zeros((vertex_count, 3))
    np.add.at(result, faces.ravel(), forces.reshape(-1,3))
    if not np.isfinite(result).all():
        raise ValueError("nonfinite assembled force")
    return result


def equilibrium_residual(internal_n, applied_n, free_mask):
    """Force-balance residual at FREE Cartesian degrees of freedom.

    Applied forces must include any independently solved external/contact
    reactions. Constrained residual is a reaction demand, not a free force.
    No claim of existence, contact feasibility, or nonlinear convergence.
    """
    internal = np.asarray(internal_n, dtype=float)
    applied = np.asarray(applied_n, dtype=float)
    free = np.asarray(free_mask)
    if (internal.ndim != 2 or internal.shape[1] != 3 or not len(internal)
            or applied.shape != internal.shape or free.shape != internal.shape
            or free.dtype.kind != "b" or not np.isfinite(internal).all()
            or not np.isfinite(applied).all()):
        raise ValueError("invalid equilibrium inputs")
    net = internal + applied
    if not np.isfinite(net).all():
        raise ValueError("nonfinite balance")
    return {"free_residual_n":np.where(free, net, 0.),
            "constraint_reaction_demand_n":np.where(free, 0., -net),
            "max_free_component_n":float(np.max(np.abs(net[free]))) if np.any(free) else None}


class ObjectiveBoundPruned(ValueError):
    """Actual outer score floor is strictly worse than an admitted incumbent."""
    def __init__(self, floor_j, ceiling_j):
        self.floor_j=float(floor_j)
        self.ceiling_j=float(ceiling_j)
        super().__init__(f"objective_floor:{self.floor_j:.17g}>{self.ceiling_j:.17g}")


def evaluate_domain(domain: CutDomain, motions, weights, law_for_chart,
                    *, seam_weight_j_per_m, max_relative_seam_mismatch,
                    chart_geometry=None, response_admissible=None,
                    assembled_evaluate=None, score_ceiling_j=None):
    """Solve every chart, evaluate the same admitted motions, compare seam sides.

    Returns None on geometric/material refusal. All admitted motions (even
    zero task weight) participate in hard strain limits. Contact footprint
    exclusions, assembly allowances and physical response remain independent.
    The caller must supply valid material correspondence and source units.
    """
    motion = np.asarray(motions,dtype=float)
    w = np.asarray(weights,dtype=float)
    if (motion.ndim != 3 or motion.shape[2] != 3 or not len(motion)
            or not np.isfinite(motion).all()
            or w.shape != (len(motion),) or not np.isfinite(w).all()
            or np.any(w < 0) or not np.isfinite(w.sum()) or w.sum() <= 0
            or not np.isfinite([seam_weight_j_per_m,max_relative_seam_mismatch]).all()
            or min(seam_weight_j_per_m,max_relative_seam_mismatch) < 0):
        raise ValueError("invalid admitted motion family or cost policy")
    w = w / w.sum()
    charts_uv = []
    local_energy = []
    local_response = []
    local_laws = []
    face_laws = {}
    reflections = []
    for chart_id, chart in enumerate(domain.charts):
        if not chart.is_disk or max(chart.source_vertex_ids) >= motion.shape[1]:
            return None
        uv = (solve_sparse_lscm(chart.vertices, chart.faces) if chart_geometry is None
              else np.array(chart_geometry(chart_id,chart),dtype=float,copy=True))
        if uv.shape != (len(chart.vertices),2):
            return None
        if not np.isfinite(uv).all():
            return None
        xyz = uv[chart.faces]
        a,b = xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]
        signed = a[:,0]*b[:,1]-a[:,1]*b[:,0]
        reflected = bool(np.all(signed < 0))
        if reflected:
            uv = uv.copy()
            uv[:,1] *= -1
        if not planar_embedding(chart,uv):
            return None
        law = law_for_chart(chart_id,chart,uv)
        if not isinstance(law,MembraneLaw):
            law = tuple(law)
            if len(law) != len(chart.faces):
                raise ValueError("material field must match ordered chart faces")
        for fid, item in zip(chart.source_face_ids,
                             (law,)*len(chart.faces) if isinstance(law,MembraneLaw) else law):
            if fid in face_laws or not isinstance(item,MembraneLaw):
                raise ValueError("invalid or duplicate source face law")
            face_laws[int(fid)] = item
        terms = []
        responses = []
        for i, pose in enumerate(motion) if assembled_evaluate is None else ():
            try:
                result = metric_response(uv,chart.faces,pose[chart.source_vertex_ids],law)
            except (ValueError,np.linalg.LinAlgError):
                return None
            if not result["admissible"]:
                return None
            if response_admissible is not None and not response_admissible(chart_id,chart,i,result):
                return None
            terms.append(w[i]*result["energy_j"])
            responses.append(result)
        charts_uv.append(uv)
        if assembled_evaluate is None:
            local_energy.append(np.stack(terms))
        local_response.append(tuple(responses))
        local_laws.append((asdict(law),) if isinstance(law,MembraneLaw)
                          else tuple(asdict(item) for item in law))
        reflections.append(reflected)
    seam_length = 0.
    mismatches = {}
    for e, sides in domain.seam_pairs.items():
        lengths = [float(np.linalg.norm(charts_uv[c][a]-charts_uv[c][b]))
                   for c,a,b,_ in sides]
        if not min(lengths) > 0:
            return None
        mismatch = abs(lengths[0]-lengths[1])/max(lengths)
        if mismatch > max_relative_seam_mismatch:
            return None
        seam_length += sum(lengths)/2
        mismatches[e] = mismatch
    # The exact same seam summand occurs in the final score; both the
    # physical stored-energy objective and downstream process cost are
    # nonnegative by their existing contracts. Strict inequality preserves
    # equal-score deterministic tie selection. Never use the finite
    # initializer's different potential/thermal objective here.
    seam_floor=seam_weight_j_per_m*seam_length
    if not np.isfinite(seam_floor):
        return None
    if score_ceiling_j is not None:
        if not np.isfinite(score_ceiling_j) or score_ceiling_j<0:
            raise ValueError('invalid admitted objective ceiling')
        if seam_floor>score_ceiling_j:
            raise ObjectiveBoundPruned(seam_floor,score_ceiling_j)
    physical = None
    if assembled_evaluate is not None:
        if response_admissible is not None:
            raise ValueError("use assembled history gate, not prescribed-pose gate")
        if set(face_laws)!=set(range(len(face_laws))):
            raise ValueError("incomplete source face law coverage")
        physical = assembled_evaluate(domain,tuple(charts_uv),
            tuple(face_laws[i] for i in range(len(face_laws))),motion,w)
        if physical is None:
            return None
        mechanical = float(physical["objective_j"])
        if not np.isfinite(mechanical) or mechanical < 0:
            raise ValueError("invalid assembled history objective")
    else:
        mechanical = sum(a.sum() for a in local_energy)
    score = float(mechanical + seam_floor)
    if not np.isfinite(score):
        return None
    return {"score_j":score,"uv_m":tuple(charts_uv),
            "movement_face_energy_j":tuple(local_energy),
            "movement_face_response":tuple(local_response),
            "chart_material_laws":tuple(local_laws),
            "chart_reflections":tuple(reflections),"seam_mismatch":mismatches,
            "seam_length_m":seam_length,
            "assembled_physics":physical,
            "mechanical_objective_j":mechanical,
            "seam_objective_j":seam_floor,
            "claim":"evaluated membrane reference; no contact or manufacturing promotion"}

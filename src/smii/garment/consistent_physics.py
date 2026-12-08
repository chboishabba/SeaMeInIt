"""Consistent P1 physical operators on actual cut incidence.

JMD/SMII integration of standard linear finite-element mass quadrature.
All loads are prescribed in the declared material/reference measure, not
follower pressure, and all seam jumps are between actual paired sides.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse


def integrate_face_field(reference_xyz,faces,corner_values,node_count):
    """Integrate N_i times a P1 field over reference triangles.

    corner_values shape (F,3,...) in source-face corner order. Returns
    integrated nodal force/heat when supplied N/m² or W/m² respectively.
    """
    from ..meshing.material_geometry import triangles,frame
    t=triangles(reference_xyz,faces)
    _,_,_,area2,valid=frame(t)
    q=np.asarray(corner_values,dtype=float)
    if (not valid.all() or q.ndim not in (2,3) or q.shape[:2]!=(len(faces),3)
            or not np.isfinite(q).all() or node_count!=len(reference_xyz)):
        raise ValueError("invalid reference face field")
    a=area2.reshape((-1,)+(1,)*(q.ndim-1))/24
    local=a*(q+q.sum(axis=1,keepdims=True))
    result=np.zeros((node_count,)+q.shape[2:])
    np.add.at(result,np.asarray(faces).ravel(),local.reshape((-1,)+q.shape[2:]))
    return result


@dataclass(frozen=True)
class ConsistentSeam:
    jump: object
    length_m: np.ndarray
    stiffness_n_per_m2: float
    conductance_w_per_mk: float
    segments: tuple

    @classmethod
    def bind(cls,domain,uv,assembly,law):
        if (not np.isfinite([law.stiffness_n_per_m2,law.conductance_w_per_mk]).all()
                or min(law.stiffness_n_per_m2,law.conductance_w_per_mk)<=0):
            raise ValueError("invalid positive seam line coefficients")
        if assembly["ideal_weld"]:
            raise ValueError("consistent seam requires compliant incidence")
        maps=assembly["chart_to_assembly"]
        rows=[]; cols=[]; values=[]; lengths=[]; segments=[]
        # Two-point Gauss rule exactly integrates quadratic jump energy.
        for sides in domain.seam_pairs.values():
            (c,a,b,_),(d,e,f,_)=sides
            length=(np.linalg.norm(uv[c][a]-uv[c][b])+np.linalg.norm(uv[d][e]-uv[d][f]))/2
            if not np.isfinite(length) or length<=0:
                raise ValueError("invalid paired seam length")
            ids=(int(maps[c][a]),int(maps[c][b]),int(maps[d][f]),int(maps[d][e]))
            segments.append(ids)
            for t in ((1-1/np.sqrt(3))/2,(1+1/np.sqrt(3))/2):
                rows.extend([len(lengths)]*4); cols.extend(ids)
                values.extend([1-t,t,-(1-t),-t]); lengths.append(length/2)
        J=sparse.csr_matrix((values,(rows,cols)),shape=(len(lengths),assembly["node_count"]))
        J.eliminate_zeros()
        return cls(J,np.asarray(lengths),law.stiffness_n_per_m2,law.conductance_w_per_mk,tuple(segments))

    def matrix(self,coefficient):
        return (self.jump.T@sparse.diags(coefficient*self.length_m)@self.jump).tocsc()

    def response(self,xyz):
        x=np.asarray(xyz,dtype=float)
        if x.shape!=(self.jump.shape[1],3) or not np.isfinite(x).all():
            raise ValueError("invalid consistent seam geometry")
        d=self.jump@x
        w=self.stiffness_n_per_m2*self.length_m
        return float(.5*np.sum(w[:,None]*d*d)),-np.asarray(self.jump.T@(w[:,None]*d))

    def mechanical_metric(self):
        return sparse.kron(self.matrix(self.stiffness_n_per_m2),sparse.eye(3),format="csc")

    def thermal_matrix(self):
        return self.matrix(self.conductance_w_per_mk)

    def heat_flux(self,temperature):
        return self.conductance_w_per_mk*self.length_m*(self.jump@temperature)

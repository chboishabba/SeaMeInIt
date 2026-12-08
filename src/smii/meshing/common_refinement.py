"""Common-refinement transport on a declared shared planar material chart.

JMD / DASHI integration; classical P1 Galerkin transfer. The chart is
supplied by the caller: equal coverage is NOT anatomical registration.
Coordinates and integration measure are chart units, not surface area
unless the chart has that measure. Sparse indexed overlay with dense comparator.
"""
from dataclasses import dataclass
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union
from shapely.strtree import STRtree
from scipy import sparse
from scipy.sparse.linalg import splu
from functools import cached_property


def _mesh(uv, faces):
    u=np.array(uv,dtype=float,copy=True)
    f=np.array(faces,copy=True)
    if (u.ndim!=2 or u.shape[1]!=2 or not len(u) or not np.isfinite(u).all()
            or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.dtype.kind not in "iu"
            or set(f.ravel())!=set(range(len(u)))):
        raise ValueError("invalid common-chart mesh")
    t=u[f]
    a,b=t[:,1]-t[:,0],t[:,2]-t[:,0]
    det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    if np.any(det<=0):
        raise ValueError("nonpositive common-chart orientation")
    p=[Polygon(row) for row in t]
    union=unary_union(p)
    area=sum(x.area for x in p)
    if not union.is_valid or abs(union.area-area)>1e-11*area:
        raise ValueError("overlapping chart faces")
    u.setflags(write=False)
    f.setflags(write=False)
    return u,f,t,p,union


def _bary(tri, x):
    a=np.linalg.solve((tri[1:]-tri[0]).T,(x-tri[0]).T).T
    return np.column_stack((1-a.sum(axis=1),a))


@dataclass(frozen=True)
class CommonRefinement:
    source_uv: np.ndarray
    target_uv: np.ndarray
    source_faces: np.ndarray
    target_faces: np.ndarray
    source_mass: np.ndarray
    target_mass: np.ndarray
    cross_mass: np.ndarray
    cells: tuple
    chart_id: str
    visited_pairs: int = 0
    backend: str = 'dense'

    @cached_property
    def _source_factor(self):
        return splu(self.source_mass.tocsc()) if sparse.issparse(self.source_mass) else None

    @cached_property
    def _target_factor(self):
        return splu(self.target_mass.tocsc()) if sparse.issparse(self.target_mass) else None

    def _solve(self, side, rhs, *, transpose=False):
        matrix=self.source_mass if side=="source" else self.target_mass
        factor=self._source_factor if side=="source" else self._target_factor
        result=(factor.solve(rhs,trans="T" if transpose else "N") if factor is not None
                else np.linalg.solve(matrix.T if transpose else matrix,rhs))
        residual=(matrix.T if transpose else matrix)@result-rhs
        if (not np.isfinite(result).all() or not np.isfinite(residual).all()
                or np.max(np.abs(residual),initial=0.)>1e-9*max(np.max(np.abs(rhs),initial=0.),1e-30)):
            raise ValueError("common refinement mass solve residual refused")
        return result

    def project(self, values):
        v=np.asarray(values,dtype=float)
        if v.ndim not in (1,2) or len(v)!=self.source_mass.shape[0] or not np.isfinite(v).all():
            raise ValueError("invalid source field")
        result=self._solve('target',self.cross_mass@v)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite Galerkin transfer")
        return result

    def reverse_project(self, values):
        v=np.asarray(values,dtype=float)
        if v.ndim not in (1,2) or len(v)!=self.target_mass.shape[0] or not np.isfinite(v).all():
            raise ValueError("invalid target field")
        return self._solve('source',self.cross_mass.T@v)

    def pullback_load(self, target_load):
        """Adjoint of project: nodal integrated forces, not force densities."""
        f=np.asarray(target_load,dtype=float)
        if f.ndim not in (1,2) or len(f)!=self.target_mass.shape[0] or not np.isfinite(f).all():
            raise ValueError("invalid target nodal load")
        return self.cross_mass.T@self._solve('target',f,transpose=True)

    def error_by_target_face(self, source, target):
        """Max absolute P1 difference on the actual overlay polygon vertices."""
        s,t=np.asarray(source,dtype=float),np.asarray(target,dtype=float)
        if (s.shape!=(self.source_mass.shape[0],) or t.shape!=(self.target_mass.shape[0],)
                or not np.isfinite(s).all() or not np.isfinite(t).all()):
            raise ValueError("invalid scalar fields")
        error=np.zeros(len(self.target_faces))
        for i,j,bs,bt in self.cells:
            err=np.max(np.abs(bs@s[self.source_faces[i]]-bt@t[self.target_faces[j]]))
            error[j]=max(error[j],err)
        return error


    def nodal_error_envelope(self, source, target):
        """Every target vertex bounds all incident face transfer discrepancies.

        Thus P1 interpolation of this envelope bounds the source/target
        difference throughout the common refinement, not just at vertices.
        """
        face_error=self.error_by_target_face(source,target)
        error=np.zeros(self.target_mass.shape[0])
        np.maximum.at(error,self.target_faces.ravel(),np.repeat(face_error,3))
        return error


def build_common_refinement(source_uv,source_faces,target_uv,target_faces, *,
                            chart_id,max_pairs=250000,max_nodes=2048,backend='auto'):
    """Overlay two positive P1 triangulations of the same declared chart.

    Each positive-area convex intersection is integrated with degree-two
    quadrature on its fan triangles. Coverage must agree in both directions.
    Floating polygon predicates and quadrature, not exact-real certificates.
    """
    if not isinstance(chart_id,str) or not chart_id:
        raise ValueError("explicit common material chart identity required")
    if (backend not in ('auto','dense','sparse') or type(max_pairs) is not int or max_pairs<1
            or type(max_nodes) is not int or max_nodes<1):
        raise ValueError('invalid overlay budget')
    sparse_mode=backend=='sparse' or (backend=='auto' and max(len(source_uv),len(target_uv))>256)
    if (len(source_uv)>max_nodes or len(target_uv)>max_nodes
            or (not sparse_mode and len(source_faces)*len(target_faces)>max_pairs)):
        raise ValueError("common-refinement reference budget exceeded")
    su,sf,st,sp,sd=_mesh(source_uv,source_faces)
    tu,tf,tt,tp,td=_mesh(target_uv,target_faces)
    area=max(sd.area,td.area)
    if sd.symmetric_difference(td).area>1e-11*area:
        raise ValueError("common chart coverage mismatch")
    shapes=((len(su),len(su)),(len(tu),len(tu)),(len(tu),len(su)))
    buffers=[([],[],[]) for _ in shapes]
    matrices=None if sparse_mode else [np.zeros(shape) for shape in shapes]
    def add(which,left,right,block):
        if sparse_mode:
            r,c,v=buffers[which]
            r.extend(np.repeat(left,len(right)))
            c.extend(np.tile(right,len(left)))
            v.extend(block.ravel())
        else:
            matrices[which][np.ix_(left,right)]+=block
    tree=STRtree(tp) if sparse_mode else None
    visited=0
    cells=[]
    sa=np.zeros(len(sf))
    ta=np.zeros(len(tf))
    q=np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
    for i,p in enumerate(sp):
        candidates=sorted(map(int,tree.query(p))) if sparse_mode else range(len(tp))
        for j in candidates:
            visited+=1
            if visited>max_pairs:
                raise ValueError('common-refinement pair budget exceeded')
            overlap=p.intersection(tp[j])
            if overlap.area<=0:
                continue
            if overlap.geom_type!="Polygon" or len(overlap.interiors):
                raise ValueError("invalid triangle intersection")
            x=np.asarray(overlap.exterior.coords[:-1],dtype=float)
            bs,bt=_bary(st[i],x),_bary(tt[j],x)
            if (np.min(bs)<-1e-9 or np.min(bt)<-1e-9
                    or not np.isfinite(bs).all() or not np.isfinite(bt).all()):
                raise ValueError("invalid overlay barycentric coordinates")
            bs.setflags(write=False)
            bt.setflags(write=False)
            cells.append((i,j,bs,bt))
            sa[i]+=overlap.area
            ta[j]+=overlap.area
            for k in range(1,len(x)-1):
                tri=x[[0,k,k+1]]
                a,b=tri[1]-tri[0],tri[2]-tri[0]
                w=abs(a[0]*b[1]-a[1]*b[0])/6
                qs,qt=q@bs[[0,k,k+1]],q@bt[[0,k,k+1]]
                add(0,sf[i],sf[i],w*(qs.T@qs))
                add(1,tf[j],tf[j],w*(qt.T@qt))
                add(2,tf[j],sf[i],w*(qt.T@qs))
    for observed,polys in ((sa,sp),(ta,tp)):
        expected=np.array([p.area for p in polys])
        if not np.allclose(observed,expected,rtol=1e-9,atol=0):
            raise ValueError("incomplete face-level overlay coverage")
    if sparse_mode:
        matrices=[sparse.coo_matrix((v,(r,c)),shape=shape).tocsc()
                  for (r,c,v),shape in zip(buffers,shapes)]
        for a in matrices:
            a.eliminate_zeros()
            if not np.isfinite(a.data).all():
                raise ValueError("nonfinite overlay matrix")
        Ms,Mt,C=matrices
        # Full positive-area P1 coverage gives SPD mass in exact geometry.
        # Verify numerical nonsingularity and constant-preserving row sums.
        try:
            result=CommonRefinement(su,tu,sf,tf,Ms,Mt,C,tuple(cells),chart_id,visited,"sparse")
            result._source_factor
            result._target_factor
        except RuntimeError as exc:
            raise ValueError("singular sparse overlay mass") from exc
        for a in matrices:
            for v in (a.data,a.indices,a.indptr):
                v.setflags(write=False)
    else:
        Ms,Mt,C=matrices
        np.linalg.cholesky(Ms)
        np.linalg.cholesky(Mt)
        for a in matrices:
            a.setflags(write=False)
        result=CommonRefinement(su,tu,sf,tf,Ms,Mt,C,tuple(cells),chart_id,visited,"dense")
    for m,c in ((Ms,C.T),(Mt,C)):
        x=m@np.ones(m.shape[1])
        y=c@np.ones(c.shape[1])
        if np.any(x<=0) or not np.allclose(x,y,rtol=1e-9,atol=0):
            raise ValueError("overlay constant reproduction refused")
    return result

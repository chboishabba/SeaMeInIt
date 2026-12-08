"""Common-refinement transport on a declared shared planar material chart.

JMD / DASHI integration; classical P1 Galerkin transfer. The chart is
supplied by the caller: equal coverage is NOT anatomical registration.
Coordinates and integration measure are chart units, not surface area
unless the chart has that measure. Dense bounded reference implementation.
"""
from dataclasses import dataclass
import numpy as np
from shapely.geometry import Polygon
from shapely.ops import unary_union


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

    def project(self, values):
        v=np.asarray(values,dtype=float)
        if v.ndim not in (1,2) or len(v)!=len(self.source_mass) or not np.isfinite(v).all():
            raise ValueError("invalid source field")
        result=np.linalg.solve(self.target_mass,self.cross_mass@v)
        if not np.isfinite(result).all():
            raise ValueError("nonfinite Galerkin transfer")
        return result

    def reverse_project(self, values):
        v=np.asarray(values,dtype=float)
        if v.ndim not in (1,2) or len(v)!=len(self.target_mass) or not np.isfinite(v).all():
            raise ValueError("invalid target field")
        return np.linalg.solve(self.source_mass,self.cross_mass.T@v)

    def pullback_load(self, target_load):
        """Adjoint of project: nodal integrated forces, not force densities."""
        f=np.asarray(target_load,dtype=float)
        if f.ndim not in (1,2) or len(f)!=len(self.target_mass) or not np.isfinite(f).all():
            raise ValueError("invalid target nodal load")
        return self.cross_mass.T@np.linalg.solve(self.target_mass.T,f)

    def error_by_target_face(self, source, target):
        """Max absolute P1 difference on the actual overlay polygon vertices."""
        s,t=np.asarray(source,dtype=float),np.asarray(target,dtype=float)
        if (s.shape!=(len(self.source_mass),) or t.shape!=(len(self.target_mass),)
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
        error=np.zeros(len(self.target_mass))
        np.maximum.at(error,self.target_faces.ravel(),np.repeat(face_error,3))
        return error


def build_common_refinement(source_uv,source_faces,target_uv,target_faces, *,
                            chart_id,max_pairs=250000,max_nodes=2048):
    """Overlay two positive P1 triangulations of the same declared chart.

    Each positive-area convex intersection is integrated with degree-two
    quadrature on its fan triangles. Coverage must agree in both directions.
    Floating polygon predicates and quadrature, not exact-real certificates.
    """
    if not isinstance(chart_id,str) or not chart_id:
        raise ValueError("explicit common material chart identity required")
    if (len(source_uv)>max_nodes or len(target_uv)>max_nodes
            or len(source_faces)*len(target_faces)>max_pairs):
        raise ValueError("common-refinement reference budget exceeded")
    su,sf,st,sp,sd=_mesh(source_uv,source_faces)
    tu,tf,tt,tp,td=_mesh(target_uv,target_faces)
    area=max(sd.area,td.area)
    if sd.symmetric_difference(td).area>1e-11*area:
        raise ValueError("common chart coverage mismatch")
    Ms=np.zeros((len(su),len(su)))
    Mt=np.zeros((len(tu),len(tu)))
    C=np.zeros((len(tu),len(su)))
    cells=[]
    sa=np.zeros(len(sf))
    ta=np.zeros(len(tf))
    q=np.array([[2/3,1/6,1/6],[1/6,2/3,1/6],[1/6,1/6,2/3]])
    for i,p in enumerate(sp):
        for j,r in enumerate(tp):
            overlap=p.intersection(r)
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
                Ms[np.ix_(sf[i],sf[i])]+=w*(qs.T@qs)
                Mt[np.ix_(tf[j],tf[j])]+=w*(qt.T@qt)
                C[np.ix_(tf[j],sf[i])]+=w*(qt.T@qs)
    for observed,polys in ((sa,sp),(ta,tp)):
        expected=np.array([p.area for p in polys])
        if not np.allclose(observed,expected,rtol=1e-9,atol=0):
            raise ValueError("incomplete face-level overlay coverage")
    np.linalg.cholesky(Ms)
    np.linalg.cholesky(Mt)
    for a in (Ms,Mt,C):
        a.setflags(write=False)
    return CommonRefinement(su,tu,sf,tf,Ms,Mt,C,tuple(cells),chart_id)

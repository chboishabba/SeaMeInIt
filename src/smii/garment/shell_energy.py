"""Discrete oriented hinge energy and analytic nodal forces.

A bounded effective shell law; calibrated hinge stiffness in joules is
supplied, not inferred from a yarn bending rigidity. Classical discrete
shell prior art: Grinspun, Hirani, Desbrun, Schroeder, Discrete Shells
(2003), DOI 10.2312/SCA03/062-067. This periodic cosine law is not
claimed to reproduce their specific constitutive discretization.
"""
from dataclasses import dataclass
import numpy as np
from .cut_domain import incidence
from ..meshing.material_geometry import triangles,frame


def _unit(v):
    l=np.linalg.norm(v)
    if not np.isfinite(l) or l<=1e-15:
        raise ValueError("degenerate shell edge or normal")
    return v/l,l


def _normal_adjoint(t,g):
    e,f=t[1]-t[0],t[2]-t[0]
    n,l=_unit(np.cross(e,f))
    h=(g-n*(n@g))/l
    u,v=np.cross(f,h),np.cross(h,e)
    return np.array([-u-v,u,v])


@dataclass(frozen=True)
class HingeBending:
    faces: np.ndarray
    hinges: tuple
    stiffness_j: np.ndarray
    rest_phase: np.ndarray

    @classmethod
    def bind(cls,reference_xyz,faces,stiffness_j,*,preferred_angle_rad=None):
        f=np.array(faces,copy=True)
        t=triangles(reference_xyz,f)
        if not frame(t)[-1].all():
            raise ValueError("singular shell reference")
        hinges=[]
        for edge,rows in sorted(incidence(f).items()):
            if len(rows)>2 or (len(rows)==2 and rows[0][2:]!=rows[1][2:][::-1]):
                raise ValueError("nonoriented shell hinge")
            if len(rows)==2:
                i,_,a,b=rows[0]
                j=rows[1][0]
                hinges.append((i,j,a,b))
        k=np.broadcast_to(np.asarray(stiffness_j,dtype=float),(len(hinges),)).copy()
        if not np.isfinite(k).all() or np.any(k<0):
            raise ValueError("invalid hinge energy coefficient")
        if preferred_angle_rad is None:
            angles=[]
            x=np.asarray(reference_xyz,dtype=float)
            for i,j,a,b in hinges:
                ni,_=_unit(np.cross(t[i,1]-t[i,0],t[i,2]-t[i,0]))
                nj,_=_unit(np.cross(t[j,1]-t[j,0],t[j,2]-t[j,0]))
                u,_=_unit(x[b]-x[a])
                angles.append(np.arctan2(u@np.cross(ni,nj),ni@nj))
            theta=np.array(angles)
        else:
            theta=np.broadcast_to(np.asarray(preferred_angle_rad,dtype=float),(len(hinges),)).copy()
        if not np.isfinite(theta).all():
            raise ValueError("invalid preferred hinge angles")
        phase=np.column_stack((np.cos(theta),np.sin(theta)))
        for a in (f,k,phase):
            a.setflags(write=False)
        return cls(f,tuple(hinges),k,phase)

    def response(self,xyz):
        x=np.asarray(xyz,dtype=float)
        t=triangles(x,self.faces)
        if not frame(t)[-1].all():
            raise ValueError("singular current shell")
        grad=np.zeros_like(x)
        energy=0.
        for (i,j,a,b),k,(co,si) in zip(self.hinges,self.stiffness_j,self.rest_phase):
            ni,_=_unit(np.cross(t[i,1]-t[i,0],t[i,2]-t[i,0]))
            nj,_=_unit(np.cross(t[j,1]-t[j,0],t[j,2]-t[j,0]))
            u,l=_unit(x[b]-x[a])
            cross=np.cross(ni,nj)
            energy+=k*max(0.,1.-co*(ni@nj)-si*(u@cross))
            gi=-k*(co*nj+si*np.cross(nj,u))
            gj=-k*(co*ni+si*np.cross(u,ni))
            gu=-k*si*cross
            ge=(gu-u*(u@gu))/l
            np.add.at(grad,self.faces[i],_normal_adjoint(t[i],gi))
            np.add.at(grad,self.faces[j],_normal_adjoint(t[j],gj))
            grad[a]-=ge
            grad[b]+=ge
        if not np.isfinite(energy) or not np.isfinite(grad).all():
            raise ValueError("nonfinite hinge response")
        return float(energy),-grad


@dataclass(frozen=True)
class StitchSprings:
    """Independent paired cloth nodes; zero-gap isotropic spring model."""
    pairs: np.ndarray
    stiffness_n_per_m: np.ndarray

    @classmethod
    def bind(cls,pairs,stiffness_n_per_m):
        p=np.array(pairs,copy=True)
        if (p.ndim!=2 or p.shape[1]!=2 or p.dtype.kind not in "iu"
                or np.any(p<0) or np.any(p[:,0]==p[:,1])):
            raise ValueError("invalid stitch pair incidence")
        k=np.broadcast_to(np.asarray(stiffness_n_per_m,dtype=float),(len(p),)).copy()
        if not np.isfinite(k).all() or np.any(k<0):
            raise ValueError("invalid stitch stiffness")
        p.setflags(write=False)
        k.setflags(write=False)
        return cls(p,k)

    def response(self,xyz):
        x=np.asarray(xyz,dtype=float)
        if x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all() or np.any(self.pairs>=len(x)):
            raise ValueError("invalid stitch geometry")
        d=x[self.pairs[:,1]]-x[self.pairs[:,0]]
        f=self.stiffness_n_per_m[:,None]*d
        out=np.zeros_like(x)
        np.add.at(out,self.pairs[:,0],f)
        np.add.at(out,self.pairs[:,1],-f)
        return float(.5*np.sum(f*d)),out


@dataclass(frozen=True)
class LaggedFriction:
    """One regularized incremental sliding potential with supplied lagged load.

    The reference follows the independently known obstacle motion.
    This is not an exact static stick law, and contact opening requires
    the caller to refresh/remove the lagged capacity.
    """
    reference_xyz: np.ndarray
    normals: np.ndarray
    capacity_n: np.ndarray
    smoothing_m: float
    normal_load_n: np.ndarray
    mu: np.ndarray

    @classmethod
    def bind(cls,reference_xyz,normals,normal_load_n,mu,*,smoothing_m):
        x=np.array(reference_xyz,dtype=float,copy=True)
        n=np.array(normals,dtype=float,copy=True)
        l=np.array(normal_load_n,dtype=float,copy=True)
        friction=np.broadcast_to(np.asarray(mu,dtype=float),(len(x),)).copy()
        if (x.ndim!=2 or x.shape[1]!=3 or not len(x) or n.shape!=x.shape
                or l.shape!=(len(x),) or not all(np.isfinite(a).all() for a in (x,n,l,friction))
                or np.any(l<0) or np.any(friction<0)
                or not np.isfinite(smoothing_m) or smoothing_m<=0
                or not np.allclose(np.linalg.norm(n,axis=1),1.,rtol=0,atol=1e-10)):
            raise ValueError("invalid declared lagged friction state")
        cap=l*friction
        if not np.isfinite(cap).all():
            raise ValueError("nonfinite friction capacity")
        for a in (x,n,cap,l,friction):
            a.setflags(write=False)
        return cls(x,n,cap,float(smoothing_m),l,friction)

    def response(self,xyz):
        x=np.asarray(xyz,dtype=float)
        if x.shape!=self.reference_xyz.shape or not np.isfinite(x).all():
            raise ValueError("invalid sliding geometry")
        d=x-self.reference_xyz
        t=d-(d*self.normals).sum(axis=1)[:,None]*self.normals
        s=np.sqrt(np.sum(t*t,axis=1)+self.smoothing_m**2)
        force=-self.capacity_n[:,None]*t/s[:,None]
        energy=float(self.capacity_n@(s-self.smoothing_m))
        if not np.isfinite(energy) or not np.isfinite(force).all():
            raise ValueError("nonfinite friction response")
        return energy,force

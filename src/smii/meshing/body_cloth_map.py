"""Explicit body/cloth incidence, moving offsets and virtual-work pullback.

This is a declared material embedding, not inferred contact or anatomy.
A cloth node has its own identity and an explicit body-face anchor.
"""
from dataclasses import dataclass
import numpy as np
from .material_geometry import triangles, frame, reopen_material


@dataclass(frozen=True)
class BodyClothMap:
    body_faces: np.ndarray
    face_ids: np.ndarray
    barycentric: np.ndarray
    residual: np.ndarray
    body_count: int

    @classmethod
    def bind(cls, body_xyz, body_faces, cloth_xyz, face_ids, barycentric, residual,
             *, tolerance_m):
        b=np.asarray(body_xyz,dtype=float)
        c=np.asarray(cloth_xyz,dtype=float)
        f=np.array(body_faces,copy=True)
        ids=np.array(face_ids,copy=True)
        w=np.array(barycentric,dtype=float,copy=True)
        r=np.array(residual,dtype=float,copy=True)
        if not np.isfinite(tolerance_m) or tolerance_m<0:
            raise ValueError("invalid material correspondence tolerance")
        if c.ndim!=2 or c.shape[1]!=3 or not len(c) or not np.isfinite(c).all():
            raise ValueError("invalid independent cloth carrier")
        reopened=reopen_material(b,f,ids,w,r)
        if (c.shape!=reopened.shape
                or np.max(np.linalg.norm(c-reopened,axis=1))>tolerance_m):
            raise ValueError("declared body/cloth anchor does not reopen reference")
        for a in (f,ids,w,r):
            a.setflags(write=False)
        return cls(f,ids,w,r,len(b))

    def geometry(self, posed_body):
        if np.shape(posed_body)!=(self.body_count,3):
            raise ValueError("body carrier changed")
        return reopen_material(posed_body,self.body_faces,self.face_ids,
                               self.barycentric,self.residual)

    def scalar(self, body_values):
        """P1 point pullback, not conservative integrated-load transfer."""
        v=np.asarray(body_values,dtype=float)
        if v.ndim not in (1,2) or len(v)!=self.body_count or not np.isfinite(v).all():
            raise ValueError("invalid body scalar field")
        return np.einsum("ni,ni...->n...",self.barycentric,
                         v[self.body_faces[self.face_ids]])

    def _differential(self, posed_body):
        if np.shape(posed_body)!=(self.body_count,3):
            raise ValueError("body carrier changed")
        ids=self.body_faces[self.face_ids]
        t=triangles(posed_body,self.body_faces)[self.face_ids]
        e,f,c,a,valid=frame(t)
        if not valid.all():
            raise ValueError("singular moving body chart")
        n=c/a[:,None]
        alpha=self.barycentric.copy()
        alpha[:,0]-=self.residual[:,0]+self.residual[:,1]
        alpha[:,1:]+=self.residual[:,:2]
        return ids,e,f,n,a,alpha

    def tangent(self, posed_body, body_delta):
        d=np.asarray(body_delta,dtype=float)
        if d.shape!=(self.body_count,3) or not np.isfinite(d).all():
            raise ValueError("invalid body virtual displacement")
        ids,e,f,n,a,alpha=self._differential(posed_body)
        d=d[ids]
        dc=np.cross(d[:,1]-d[:,0],f)+np.cross(e,d[:,2]-d[:,0])
        dn=(dc-n*np.sum(n*dc,axis=1)[:,None])/a[:,None]
        return np.einsum("ni,nij->nj",alpha,d)+self.residual[:,2:]*dn

    def pullback_force(self, posed_body, cloth_force):
        """Transpose of moving-anchor differential, including normal offset.

        Forces are integrated nodal forces in world coordinates, not pressure.
        This is the virtual-work dual, not a physical contact solver.
        """
        q=np.asarray(cloth_force,dtype=float)
        if q.shape!=(len(self.face_ids),3) or not np.isfinite(q).all():
            raise ValueError("invalid cloth nodal force")
        ids,e,f,n,a,alpha=self._differential(posed_body)
        g=self.residual[:,2:]*(q-n*np.sum(n*q,axis=1)[:,None])/a[:,None]
        de,df=np.cross(f,g),np.cross(g,e)
        local=alpha[:,:,None]*q[:,None,:]
        local[:,0]-=de+df
        local[:,1]+=de
        local[:,2]+=df
        result=np.zeros((self.body_count,3))
        np.add.at(result,ids.ravel(),local.reshape(-1,3))
        if not np.isfinite(result).all():
            raise ValueError("nonfinite work-dual force")
        return result

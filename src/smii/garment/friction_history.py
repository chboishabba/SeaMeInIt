"""Rate-independent elastic/Coulomb return map on declared body faces.

A declared face identity supplies a co-moving orthonormal material frame.
An adjacent declared switch reopens the previous plastic anchor by unfolding.
Normal load is checked against the final local cage reaction. No automatic
face acquisition, impact, heat conversion or continuous contact onset.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class TangentialReturn:
    origins: np.ndarray
    axes: np.ndarray  # n x 3 x 2, orthonormal tangent columns
    anchor: np.ndarray  # retained plastic position in material frame
    stiffness: np.ndarray
    normal_load: np.ndarray
    mu: np.ndarray

    @classmethod
    def bind(cls, body, faces, face_ids, seed, stiffness, normal_load, mu, previous=None):
        x=np.asarray(seed,dtype=float)
        b=np.asarray(body,dtype=float)
        f=np.asarray(faces)
        ids=np.asarray(face_ids)
        k,N,m=(np.asarray(a,dtype=float).copy() for a in (stiffness,normal_load,mu))
        n=len(x)
        if (x.shape!=(n,3) or not n or b.ndim!=2 or b.shape[1]!=3
                or f.ndim!=2 or f.shape[1]!=3 or f.dtype.kind not in 'iu'
                or not len(f) or np.any(f<0) or np.any(f>=len(b))
                or ids.shape!=(n,) or ids.dtype.kind not in 'iu' or np.any(ids<0) or np.any(ids>=len(f))
                or any(a.shape!=(n,) for a in (k,N,m)) or np.any(k<=0) or np.any(N<0) or np.any(m<0)
                or not all(np.isfinite(a).all() for a in (x,b,k,N,m,k*0+N*m))):
            raise ValueError('invalid tangential return-map domain')
        tri=b[f[ids]]
        e=tri[:,1]-tri[:,0]; h=tri[:,2]-tri[:,0]
        l=np.linalg.norm(e,axis=1); normal=np.cross(e,h); a=np.linalg.norm(normal,axis=1)
        if np.any(l<=1e-15) or np.any(a<=1e-15):
            raise ValueError('singular friction material frame')
        e=e/l[:,None]; normal=normal/a[:,None]; h=np.cross(normal,e)
        axes=np.stack((e,h),axis=2)
        origins=tri[:,0].copy()
        anchor=np.einsum('nji,nj->ni',axes,x-origins)
        if previous is not None:
            old=np.asarray(previous['plastic_after_m'],dtype=float)
            active=np.asarray(previous['normal_load_n'])>0
            if old.shape!=anchor.shape or active.shape!=(n,) or not np.isfinite(old).all():
                raise ValueError('invalid predecessor friction state')
            keep=active & (N>0)
            from .friction_transport import transport_predecessor
            anchor=transport_predecessor(b,f,ids,previous,N,anchor)
        for z in (origins,axes,anchor,k,N,m):
            z.setflags(write=False)
        return cls(origins,axes,anchor,k,N,m)

    def local(self, xyz):
        x=np.asarray(xyz,dtype=float)
        if x.shape!=self.origins.shape or not np.isfinite(x).all():
            raise ValueError('invalid friction geometry')
        return np.einsum('nji,nj->ni',self.axes,x-self.origins)

    def state(self,xyz):
        q=self.local(xyz); d=q-self.anchor
        length=np.linalg.norm(d,axis=1)
        cap=self.mu*self.normal_load
        radius=cap/self.stiffness
        ratio=np.divide(np.minimum(radius,length),length,out=np.zeros_like(length),where=length>0)
        elastic=d*ratio[:,None]
        slip=d-elastic
        opened=self.normal_load==0
        # Open contact releases any residual anchor. No work is assigned
        # to unobserved contact onset or to free motion while open.
        slip[opened]=0.
        stored=.5*self.stiffness*np.sum(elastic*elastic,axis=1)
        dissipated=cap*np.linalg.norm(slip,axis=1)
        after=q-elastic
        force=-np.einsum('nji,ni->nj',self.axes,self.stiffness[:,None]*elastic)
        mode=np.where(opened,0,np.where(length<=radius,1,2))
        return {'plastic_before_m':self.anchor.copy(),'plastic_after_m':after,
                'local_position_m':q,'elastic_m':elastic,'slip_increment_m':slip,
                'normal_load_n':self.normal_load.copy(),'capacity_n':cap,
                'stiffness_n_per_m':self.stiffness.copy(),'mu':self.mu.copy(),
                'mode':mode,'stored_j':stored,'dissipated_j':dissipated,'force_n':force,
                'frame_origin_m':self.origins.copy(),'frame_axes':self.axes.copy()}

    def response(self,xyz):
        s=self.state(xyz)
        return float(np.sum(s['stored_j']+s['dissipated_j'])),s['force_n']

    def energy_components(self,xyz):
        s=self.state(xyz)
        return float(s['stored_j'].sum()),float(s['dissipated_j'].sum())

    def unary_cost(self,i,x):
        d=self.axes[i].T@(x-self.origins[i])-self.anchor[i]
        r=np.linalg.norm(d); k=self.stiffness[i]; cap=self.mu[i]*self.normal_load[i]
        e=min(r,cap/k)
        return float(.5*k*e*e+cap*(r-e))

    def tangent_metric(self,xyz):
        """PSD Hessian of reduced incremental potential away from yield."""
        d=self.local(xyz)-self.anchor
        blocks=[]
        for a,k,N,mu,v in zip(self.axes,self.stiffness,self.normal_load,self.mu,d):
            r=np.linalg.norm(v)
            cap=mu*N
            if cap==0:
                H=np.zeros((2,2))
            elif r<=cap/k:
                H=k*np.eye(2)
            else:
                u=v/r
                H=cap/r*(np.eye(2)-np.outer(u,u))
            blocks.append(sparse.csr_matrix(a@H@a.T))
        return sparse.block_diag(blocks,format='csc')

    def normal_reactions(self,xyz,cage,balance,face_ids,*,tolerance_n):
        """Check supplied normal load against actual aligned body cage rows.

        Nonmatching body-face reactions refuse rather than contribute to
        an unrelated contact's friction capacity. Cage force is numerical,
        not an independently calibrated pressure measurement.
        """
        local=cage.snapshot(xyz) if hasattr(cage,'snapshot') else cage
        ids=np.asarray(face_ids)
        actual=np.zeros(len(ids))
        unmatched=np.zeros(len(ids))
        normals=np.cross(self.axes[:,:,0],self.axes[:,:,1])
        for rid,lam in zip(balance['active_surface_rows'],balance['surface_multipliers_n']):
            kind,_,face,v,_=local.row_incidence[rid]
            if kind!='body' or lam<=0:
                continue
            row=local.matrix[rid,3*v:3*v+3]
            n=np.asarray(row.toarray() if hasattr(row,'toarray') else row).ravel()
            if face!=ids[v] or abs(n@normals[v])<1-1e-8:
                unmatched[v]+=lam
            else:
                actual[v]+=lam
        if np.any(unmatched>tolerance_n):
            raise ValueError('friction contact feature or normal changed')
        return actual

    def verify_reactions(self,xyz,cage,balance,face_ids,*,tolerance_n):
        actual=self.normal_reactions(xyz,cage,balance,face_ids,tolerance_n=tolerance_n)
        if np.any(np.abs(actual-self.normal_load)>tolerance_n):
            raise ValueError('prescribed friction normal load differs from cage reaction')
        return actual

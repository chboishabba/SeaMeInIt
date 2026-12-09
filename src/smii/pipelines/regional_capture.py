"""Sparse material factor assembly with shared separator DOFs and pulled bounds.

One global vertex assignment; regional labels own factors, not copies of
vertices. Real-arithmetic inequalities evaluated in float64.
"""
import warnings
import numpy as np
from scipy import sparse
from scipy.optimize import minimize, NonlinearConstraint
from scipy.sparse.linalg import lsqr


def _matrix(blocks, cols, k):
    blocks=np.asarray(blocks); cols=np.asarray(cols)
    n,r,w=blocks.shape
    rr=np.broadcast_to(np.arange(n*r).reshape(n,r,1),blocks.shape)
    cc=np.broadcast_to(cols[:,None,:],blocks.shape)
    keep=(cc>=0)&(blocks!=0)
    mat=sparse.csr_matrix((blocks[keep],(rr[keep],cc[keep])),shape=(n*r,k))
    mat.eliminate_zeros()
    return mat


def _gather(x,cols):
    return np.r_[x,0.][cols]


def pulled_coordinate_bounds(Q, free, D, targets, row_groups, *, max_queries, max_iterations):
    """Local adjoint proposals; residual is paid on ALL selected-row support.

    For a pair of feasible scaled states each scalar row differs by <=2.
    t=Q^T w+r gives |t*d|<=2||w||_1+2 sum_v ||r_v||_2.
    This remains true for an incomplete solve and any chosen row subset.
    """
    n=len(free); k=3*n
    index={int(j):i for i,j in enumerate(free)}
    out={}; paid=0
    column_rows=Q.tocsc()
    group_rows={}
    for row,g in enumerate(row_groups): group_rows.setdefault(int(g),[]).append(row)
    for vertex in targets:
        if vertex not in index or paid>=max_queries:
            out[int(vertex)]=np.full(3,2*D); continue
        i=index[vertex]; cols=np.arange(3*i,3*i+3)
        incident=np.unique(np.concatenate([column_rows.indices[column_rows.indptr[j]:column_rows.indptr[j+1]] for j in cols]))
        groups=np.unique(row_groups[incident])
        rows=np.array(sorted(row for g in groups for row in group_rows[int(g)]),dtype=int)
        S=Q[rows]; active=np.unique(S.indices); active=np.union1d(active,cols)
        B=S[:,active].tocsr()
        values=[]
        for j in cols:
            if paid>=max_queries or not len(rows):
                values.append(2*D); continue
            t=np.zeros(len(active)); t[np.searchsorted(active,j)]=1.
            w=lsqr(B.T,t,atol=1e-10,btol=1e-10,iter_lim=max_iterations)[0]
            paid+=1
            residual=t-B.T@w
            # Each vertex has one Euclidean ball, including separator DOFs.
            group=np.unique(active//3,return_inverse=True)[1]
            mass=np.sqrt(np.bincount(group,weights=residual**2)).sum()
            value=2*D*(np.abs(w).sum()+mass)
            values.append(min(2*D,float(value)) if np.isfinite(value) else 2*D)
        out[int(vertex)]=np.array(values)
    return out,paid


def solve_regional(v,f,bound_rows,free,D,ridge,smooth,face_regions,*,normal_type,
                   max_factor_entries,max_iterations,targets,max_queries,
                   schur=False,max_block_dofs=384,max_qr_entries=5_000_000,schur_resident=None, parent_regions=(),
                   max_projected_entries=5_000_000, initializer_tolerance_m=None,max_local_separator_dofs=81,
                   separator_row_mode='projected'):
    """Compile constant-width face factors; solve shared sparse system.

    A feasible converged least-squares candidate avoids nonlinear iteration.
    Otherwise use sparse trust-constr with exact local constraint Hessians.
    Holdout is not passed into this function.
    """
    k=3*len(free); index=np.full(len(v),-1,dtype=int); index[free]=np.arange(len(free))
    m=sum(len(a) for _,_,a in bound_rows); nm=sum(len(a) for w,_,a in bound_rows if isinstance(w,normal_type))
    edges=np.unique(np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1),axis=0)
    edge_cols=index[edges]; edge_cols=edge_cols[np.any(edge_cols>=0,axis=1)]
    # Charge worst-case local 9x9 Hessian entries and all linear factors.
    # This is a factor-entry budget, not a total sparse factorization RSS cap.
    if 160*m+400*nm+36*len(edge_cols)+18*len(free)>max_factor_entries:
        raise ValueError('regional factor budget exceeded')
    def columns(ids):
        q=index[ids]; return np.where(q[:,None]>=0,3*q[:,None]+np.arange(3),-1).ravel()
    def point(w): return D*np.hstack([a*np.eye(3) for a in w])
    C,P,p0,Z,z0,zlo,regions=[],[],[],[],[],[],[]
    NC,E,F,e0,f0,N,sin2,area,nregions=[],[],[],[],[],[],[],[],[]
    for view,vis,addresses in bound_rows:
        for i,ad in enumerate(addresses):
            ids=f[ad.face_id]; base=vis.R@(ad.barycentric@v[ids])+vis.t
            M=vis.R@point(ad.barycentric); L=np.column_stack((np.diag(np.diag(vis.K)[:2]),vis.K[:2,2]-view.pixels[i]))
            low,high=view.depth_bounds_m[i]; scale=view.pixel_error_px[i]*high
            if not np.isfinite(scale) or scale<=0: raise ValueError('invalid scaled pixel budget')
            C.append(columns(ids)); P.append(L@M/scale); p0.append(L@base/scale); Z.append(M[2]/high); z0.append(base[2]/high); zlo.append(low/high); regions.append(face_regions[ad.face_id])
            if isinstance(view,normal_type):
                e,h=v[ids[1]]-v[ids[0]],v[ids[2]]-v[ids[0]]
                NC.append(columns(ids)); E.append(point([-1,1,0])); F.append(point([-1,0,1])); e0.append(e); f0.append(h)
                N.append(view.normals_world[i]/np.linalg.norm(view.normals_world[i])); sin2.append(np.sin(view.angular_radius_rad[i])**2); area.append(np.linalg.norm(np.cross(e,h))); nregions.append(face_regions[ad.face_id])
    C,P,p0,Z,z0,zlo,regions=map(np.asarray,(C,P,p0,Z,z0,zlo,regions))
    NC=np.asarray(NC,dtype=int).reshape(nm,9); E,F=np.asarray(E).reshape(nm,3,9),np.asarray(F).reshape(nm,3,9)
    e0,f0,N=np.asarray(e0).reshape(nm,3),np.asarray(f0).reshape(nm,3),np.asarray(N).reshape(nm,3)
    sin2,area=np.asarray(sin2),np.asarray(area)
    if np.any(sin2<=0) or np.any(area<=0): raise ValueError('invalid normal cone scale')
    se=np.sqrt(sin2)*(np.linalg.norm(e0,axis=1)+2*D); sf=np.sqrt(sin2)*(np.linalg.norm(f0,axis=1)+2*D)
    H=np.stack((np.einsum('ni,nik->nk',N,E)/se[:,None],np.einsum('ni,nik->nk',N,F)/sf[:,None]),axis=1)
    h=np.stack((np.einsum('ni,ni->n',N,e0)/se,np.einsum('ni,ni->n',N,f0)/sf),axis=1)
    Q=sparse.vstack((_matrix(P,C,k),_matrix(H,NC,k)),format='csr'); q=np.r_[p0.ravel(),h.ravel()]
    row_groups=np.r_[np.repeat(regions,2),np.repeat(np.asarray(nregions,dtype=int),2)]
    EC=np.where(edge_cols[:,:,None]>=0,3*edge_cols[:,:,None]+np.arange(3),-1).reshape(-1,6)
    R=sparse.vstack((D*np.sqrt(ridge)*sparse.eye(k),_matrix(np.broadcast_to(D*np.sqrt(smooth)*np.hstack((np.eye(3),-np.eye(3))),(len(EC),3,6)),EC,k)),format='csr')
    A=sparse.vstack((Q,R),format='csr'); rhs=np.r_[-q,np.zeros(R.shape[0])]
    if not np.isfinite(A.data).all() or not np.isfinite(rhs).all() or not np.isfinite(Z).all() or not np.isfinite(z0).all(): raise ValueError('nonfinite regional system')
    scale=np.sqrt(np.asarray(A.power(2).sum(axis=0)).ravel())
    if not np.isfinite(scale).all() or np.any(scale<=0): raise ValueError('invalid regional column scale')
    scaled=A.multiply(1/scale).tocsr()
    incident={int(j):set() for j in free}
    for face,reg in zip(f,face_regions):
        for j in face:
            if int(j) in incident: incident[int(j)].add(int(reg))
    separator=np.array([j for j,reg in incident.items() if len(reg)>1],dtype=int)
    schur_info=None; pending=None
    if schur:
        from .regional_schur import RegionalSchur
        owner_ids={int(label):i for i,label in enumerate(np.unique(face_regions))}
        owners=np.repeat([owner_ids[next(iter(incident[int(j)]))] if len(incident[int(j)])==1 else -1 for j in free],3)
        from .schur_refinement import nested_separator, bounded_correction, metric_residual
        levels=[]; previous_labels=face_regions
        for labels in parent_regions:
            labels=np.asarray(labels)
            if labels.shape!=face_regions.shape or labels.dtype.kind not in 'iu' or np.any(labels<0):
                raise ValueError('invalid parent material regions')
            # A fine region must have exactly one parent.
            parent_of={}
            for child,parent in zip(previous_labels,labels):
                if parent_of.setdefault(int(child),int(parent))!=int(parent):
                    raise ValueError('parent material regions are not nested')
            incident_parent={int(j):set() for j in free}
            for face,reg in zip(f,labels):
                for j in face:
                    if int(j) in incident_parent: incident_parent[int(j)].add(int(reg))
            ids={int(label):i for i,label in enumerate(np.unique(labels))}
            levels.append(np.repeat([ids[next(iter(incident_parent[int(j)]))] if len(incident_parent[int(j)])==1 else -1 for j in free],3))
            previous_labels=labels
        def solve(factor,rhs,initial,previous=None):
            if initial is not None and initializer_tolerance_m is not None:
                state=bounded_correction(factor,rhs,initial,scale,D,ridge,initializer_tolerance_m,
                    max_active=max_local_separator_dofs,max_iterations=max_iterations,max_projected_entries=max_projected_entries)
                if state is not None: return state
            if levels:
                return nested_separator(factor,rhs,levels,initial=initial,max_iterations=max_iterations,
                    max_block_dofs=max_block_dofs,max_qr_entries=max_qr_entries,max_projected_entries=max_projected_entries,previous=previous,
                    compact_rows=separator_row_mode!='projected',compress_panels=separator_row_mode=='panel')
            return factor.solve_separator(rhs,max_iterations=max_iterations,initial_separator=initial)
        custom=solve if levels or initializer_tolerance_m is not None else None
        warm=False
        if schur_resident is None:
            factor=RegionalSchur(scaled,owners,max_block_dofs=max_block_dofs,max_qr_entries=max_qr_entries)
            state=solve(factor,rhs,None)
        else:
            from .addressed_capture import carrier_id
            key=(carrier_id(v,f),D,tuple(map(int,free)))
            pending,warm=schur_resident.stage(key,scaled,owners,rhs,scale,
                max_block_dofs=max_block_dofs,max_qr_entries=max_qr_entries,max_iterations=max_iterations,solve=custom)
            _,factor,state,_=pending
        refinement=getattr(state,'refinement',None)
        if refinement is not None and refinement['mode']=='bounded':
            x=state.read(np.arange(k)); bnd,_=metric_residual(state,scale,D,ridge)
            if not np.isfinite(bnd) or bnd>initializer_tolerance_m:
                raise ValueError('bounded initializer residual unresolved')
            stationarity=None
        else: x,stationarity=state.full_readback()
        x=x/scale
        linear_iterations=state.iterations; linear_route='regional_schur_qr'
        denom=D*ridge
        error_bound=float(np.linalg.norm(A.T@(A@x-rhs))/denom) if denom>0 and np.isfinite(denom) else np.inf
        schur_info={'separator_dofs':len(factor.separator),'interior_blocks':len(factor.blocks),
                    'qr_entries':factor.qr_entries,'relative_stationarity':stationarity,
                    'reopened_blocks':state.reopened_blocks,'reused_blocks':factor.reused_blocks,
                    'refactored_blocks':factor.refactored_blocks,'warm_separator':warm,
                    'initializer_error_bound_m':error_bound if np.isfinite(error_bound) else None,
                    'refinement':refinement}
    else:
        start=lsqr(scaled,rhs,atol=1e-13,btol=1e-13,iter_lim=max_iterations)
        if start[1] not in (0,1,2,4,5): raise ValueError('regional initialization unresolved')
        x=start[0]/scale; linear_iterations=start[2]; linear_route='sparse_lsqr'
    guard=1-1e-8; BC=np.arange(k).reshape(-1,3)
    # All normal cone polynomials use the same oriented original triangle.
    T=guard*np.eye(3)[None]-(np.eye(3)[None]-N[:,:,None]*N[:,None,:])/sin2[:,None,None]
    d2c=(np.cross(E.transpose(0,2,1)[:,:,None,:],F.transpose(0,2,1)[:,None,:,:])+np.cross(E.transpose(0,2,1)[:,None,:,:],F.transpose(0,2,1)[:,:,None,:]))/area[:,None,None,None]
    def values(x):
        p=np.einsum('nij,nj->ni',P,_gather(x,C))+p0; z=np.einsum('ni,ni->n',Z,_gather(x,C))+z0
        y=_gather(x,NC); e=np.einsum('nij,nj->ni',E,y)+e0; h=np.einsum('nij,nj->ni',F,y)+f0
        c=np.cross(e,h)/area[:,None]; dc=(np.cross(E.transpose(0,2,1),h[:,None,:])+np.cross(e[:,None,:],F.transpose(0,2,1)))/area[:,None,None]
        return p,z,c,dc
    def cons(x):
        p,z,c,_=values(x)
        return np.r_[guard*z*z-np.sum(p*p,1),z-zlo,1-z,guard-np.sum(x.reshape(-1,3)**2,1),np.einsum('ni,ni->n',N,c),np.einsum('ni,nij,nj->n',c,T,c)]
    def jac(x):
        p,z,c,dc=values(x)
        blocks=[(2*guard*z[:,None]*Z-2*np.einsum('ni,nij->nj',p,P),C),(Z,C),(-Z,C),(-2*x.reshape(-1,3),BC),(np.einsum('ni,nji->nj',N,dc),NC),(2*np.einsum('ni,nij,nkj->nk',c,T,dc),NC)]
        return sparse.vstack([_matrix(a[:,None,:],b,k) for a,b in blocks],format='csr')
    def hess(x,lam):
        _,_,c,dc=values(x); l0=lam[:m]; lb=lam[3*m:3*m+len(free)]; ln=lam[3*m+len(free):]
        hp=2*l0[:,None,None]*(guard*Z[:,:,None]*Z[:,None,:]-np.einsum('nki,nkj->nij',P,P))
        hb=-2*lb[:,None,None]*np.eye(3)[None]
        hn=ln[:nm,None,None]*np.einsum('ni,njki->njk',N,d2c)+2*ln[nm:,None,None]*(np.einsum('nki,nij,nlj->nkl',dc,T,dc)+np.einsum('ni,nij,nklj->nkl',c,T,d2c))
        rr=[]; cc=[]; vv=[]
        for block,cols in ((hp,C),(hb,BC),(hn,NC)):
            a=np.broadcast_to(cols[:,:,None],block.shape); b=np.broadcast_to(cols[:,None,:],block.shape); keep=(a>=0)&(b>=0)&(block!=0)
            rr.append(a[keep]); cc.append(b[keep]); vv.append(block[keep])
        return sparse.csr_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(k,k))
    iterations=0; route=linear_route
    if np.any(cons(x)<0):
        def fun(x):
            r=A@x-rhs; return float(r@r),2*(A.T@r)
        Hobj=2*(A.T@A).tocsr()
        # SciPy otherwise falls back to dense SVD for singular Jacobians.
        with warnings.catch_warnings():
            warnings.filterwarnings('error',message='.*Singular Jacobian matrix.*',category=UserWarning)
            try:
                sol=minimize(fun,x,jac=True,hess=lambda _:Hobj,method='trust-constr',constraints=[NonlinearConstraint(cons,0,np.inf,jac=jac,hess=hess)],options={'maxiter':max_iterations,'sparse_jacobian':True,'factorization_method':'AugmentedSystem','gtol':1e-9,'xtol':1e-11,'barrier_tol':1e-10})
            except UserWarning as exc:
                raise ValueError('regional sparse factorization unresolved') from exc
        if not sol.success or not np.isfinite(sol.x).all() or np.min(cons(sol.x))<-1e-10: raise ValueError('regional constrained solve unresolved: '+str(sol.message))
        x=sol.x; iterations=sol.nit; route='sparse_trust_constr'
    if not np.isfinite(x).all(): raise ValueError('nonfinite regional solution')
    bounds,paid=pulled_coordinate_bounds(Q,free,D,targets,row_groups,max_queries=max_queries,max_iterations=max_iterations)
    return x,{'route':route,'iterations':iterations,'linear_iterations':linear_iterations,'schur':schur_info,'factor_nnz':int(A.nnz),'camera_factors':m,'normal_factors':nm,'region_count':len(np.unique(face_regions)),'separator_vertex_ids':separator,'coordinate_queries':paid,'coordinate_bounds':bounds,'pixel_row_rank':None,'combined_row_rank':None,'_pending_schur':pending}

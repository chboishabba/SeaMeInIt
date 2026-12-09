"""Direct calibrated material observations, without point triangulation.

Perspective cones are convex at positive depth; oriented face normal cones
are nonlinear. Bounded dense local optimizer, not whole-body authorization.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from .addressed_capture import PinholeVisibility
from .addressed_rgb import UVRGBView, _check_point
from .photometric_capture import photometric_normal
from ..meshing.material_geometry import triangles, frame, deformation_stretches


@dataclass(frozen=True)
class UVNormalView(UVRGBView):
    normals_world: np.ndarray
    angular_radius_rad: np.ndarray
    lighting_capture_ids: tuple[str, ...]


def photometric_rgb_view(view, lights, intensity, error, *, lighting_capture_ids,
                         angular_model_error_rad):
    """Bind calibrated world-frame lights to oriented planar face normals.

    Model error must pay for smooth-surface vs flat triangle discrepancy,
    lighting, shadow/specular and calibration effects not already covered.
    All channels here are one linear intensity channel, not encoded RGB.
    """
    L,y,e,extra=map(lambda x:np.asarray(x,dtype=float),
                    (lights,intensity,error,angular_model_error_rad))
    ids=tuple(lighting_capture_ids); n=len(view.parts)
    if (L.ndim!=2 or L.shape[1]!=3 or len(ids)!=len(L) or len(set(ids))!=len(ids)
            or y.shape!=(n,len(L)) or e.shape!=y.shape or extra.shape!=(n,)
            or not np.isfinite(extra).all() or np.any(extra<0)):
        raise ValueError('invalid photometric face roster')
    rows=[photometric_normal(L,yi,ei) for yi,ei in zip(y,e)]
    radii=np.array([r['angular_radius_rad'] for r in rows])+extra
    if np.any(radii>=np.pi/2):
        raise ValueError('unresolved oriented face normal')
    return UVNormalView(**vars(view),normals_world=np.array([r['normal'] for r in rows]),
                        angular_radius_rad=radii,lighting_capture_ids=ids)


def fit_direct_capture(reference_vertices, faces, atlas, training, holdout, *,
                       provenance, max_displacement_m, min_stretch, max_stretch,
                       ridge_weight, smooth_weight, max_checks,
                       max_free_vertices=128, max_dense_entries=2_000_000,
                       max_iterations=500, face_regions=None,
                       max_factor_entries=5_000_000, bound_vertex_ids=(), max_bound_queries=96,
                       regional_schur=False, max_block_dofs=384, max_qr_entries=5_000_000,
                       schur_resident=None, parent_regions=(), max_projected_entries=5_000_000,
                       initializer_tolerance_m=None, max_local_separator_dofs=81,
                       separator_row_mode='projected'):
    """Fit original camera cones and optional oriented face normals.

    Each view has its own roster; neither matching rows nor common anchors
    are required. Holdout never enters objective/constraints. All geometry
    and original observation gates rechecked after optimizer success.
    """
    v=np.asarray(reference_vertices,dtype=float); f=np.asarray(faces); t=triangles(v,f)
    D=float(max_displacement_m); train,test=tuple(training),tuple(holdout)
    if (not train or not test or not frame(t)[-1].all() or len(v)!=atlas.vertex_count
            or not np.array_equal(f,atlas.faces) or not isinstance(provenance,str) or not provenance.strip()
            or not np.isfinite([D,min_stretch,max_stretch,ridge_weight,smooth_weight]).all()
            or D<=0 or not 0<min_stretch<=1<=max_stretch or ridge_weight<=0 or smooth_weight<0
            or any(type(k) is not int or k<1 for k in (max_checks,max_free_vertices,max_dense_entries,max_iterations))):
        raise ValueError('invalid direct capture policy')
    ids=[a.capture_id for a in train+test]
    ids += [i for a in train+test if isinstance(a,UVNormalView) for i in a.lighting_capture_ids]
    if any(not isinstance(i,str) or not i.strip() for i in ids) or len(set(ids))!=len(ids):
        raise ValueError('distinct capture and lighting identities required')
    cost=0; max_uv=max(len(g[0]) for g in atlas.groups.values())
    for a in train+test:
        p,u,x,e,z=map(np.asarray,(a.parts,a.uv,a.pixels,a.pixel_error_px,a.depth_bounds_m)); n=len(p) if p.ndim==1 else 0
        if (not 0<n<=4096 or p.dtype.kind not in 'iu' or u.shape!=(n,2) or x.shape!=(n,2)
                or e.shape!=(n,) or z.shape!=(n,2) or not all(np.isfinite(k).all() for k in (u,x,e,z))
                or np.any(e<=0) or np.any(z[:,0]<=0) or np.any(z[:,1]<z[:,0])):
            raise ValueError('invalid direct pixel roster')
        if isinstance(a,UVNormalView):
            N,theta=map(np.asarray,(a.normals_world,a.angular_radius_rad))
            if (N.shape!=(n,3) or theta.shape!=(n,) or not np.isfinite(N).all() or not np.isfinite(theta).all()
                    or not np.allclose(np.linalg.norm(N,axis=1),1,rtol=0,atol=1e-10)
                    or np.any(theta<=0) or np.any(theta>=np.pi/2) or len(a.lighting_capture_ids)<3):
                raise ValueError('invalid oriented normal roster')
        cost+=n*(2*len(f)+max_uv)
    if cost>max_checks:
        raise ValueError('direct capture visibility budget exceeded')
    def bind(views):
        rows=[]; support=np.zeros(len(v),dtype=bool)
        for view in views:
            vis=PinholeVisibility(v,f,view.camera); addresses=[]
            for i in range(len(view.parts)):
                a=atlas.resolve(int(view.parts[i]),view.uv[i],max_checks=max_checks)
                vis.reopen(a,view.pixels[i],pixel_tolerance=view.reference_pixel_tolerance,max_checks=max_checks)
                corners=f[a.face_id]; normal=isinstance(view,UVNormalView)
                if normal and np.min(a.barycentric)<=1e-9:
                    raise ValueError('face normal requires strict interior material address')
                support[corners if normal else corners[a.barycentric>0]]=True
                addresses.append(a)
            rows.append((view,vis,addresses))
        return rows,support
    a,observed=bind(train); b,validated=bind(test)
    if np.any(observed & ~validated):
        raise ValueError('held-out capture does not cover fitted vertex support')
    free=np.flatnonzero(observed); k=3*len(free)
    m=sum(len(row[2]) for row in a); nm=sum(len(row[2]) for row in a if isinstance(row[0],UVNormalView))
    regional = face_regions is not None
    if type(regional_schur) is not bool or (regional_schur and not regional):
        raise ValueError("regional Schur requires explicit face regions")
    parent_regions=tuple(parent_regions)
    if (separator_row_mode not in ('projected','complement','panel')
            or (separator_row_mode!='projected' and (not regional_schur or not parent_regions))
            or len(parent_regions)>8 or type(max_projected_entries) is not int or max_projected_entries<1
            or type(max_local_separator_dofs) is not int or max_local_separator_dofs<1
            or (parent_regions and not regional_schur)
            or (initializer_tolerance_m is not None and (not regional_schur or schur_resident is None
                or not np.isfinite(initializer_tolerance_m) or initializer_tolerance_m<=0))):
        raise ValueError('invalid nested or bounded Schur policy')
    pending=None
    if schur_resident is not None:
        from .regional_schur import SchurCaptureResident
        if not regional_schur or not isinstance(schur_resident,SchurCaptureResident):
            raise ValueError('Schur resident requires explicit regional Schur route')
    if regional:
        from .regional_capture import solve_regional
        labels=np.asarray(face_regions); targets=np.asarray(bound_vertex_ids)
        if (labels.shape!=(len(f),) or labels.dtype.kind not in "iu" or np.any(labels<0)
                or targets.ndim!=1 or (len(targets) and (targets.dtype.kind not in "iu" or np.any(targets<0) or np.any(targets>=len(v))))
                or type(max_factor_entries) is not int or max_factor_entries<1
                or type(max_bound_queries) is not int or max_bound_queries<0):
            raise ValueError("invalid regional capture policy")
        scaled,region_info=solve_regional(v,f,a,free,D,ridge_weight,smooth_weight,labels,
            normal_type=UVNormalView,max_factor_entries=max_factor_entries,max_iterations=max_iterations,
            targets=np.unique(targets).astype(int),max_queries=max_bound_queries,
            schur=regional_schur,max_block_dofs=max_block_dofs,max_qr_entries=max_qr_entries,
            schur_resident=schur_resident,parent_regions=parent_regions,
            max_projected_entries=max_projected_entries,initializer_tolerance_m=initializer_tolerance_m,
            max_local_separator_dofs=max_local_separator_dofs,separator_row_mode=separator_row_mode)
        pending=region_info.pop('_pending_schur')
    else:
        region_info=None
    # Bound local dense dimensions before allocation; not a byte/RSS cap.
    if not regional:
        if len(free)>max_free_vertices or k*(k+8*m+16*nm+len(free))>max_dense_entries:
            raise ValueError('direct local dense solver budget exceeded')
        index={int(j):i for i,j in enumerate(free)}
        def point_map(corners,weights):
            M=np.zeros((3,k))
            for j,w in zip(corners,weights):
                if int(j) in index:
                    col=3*index[int(j)]; M[:,col:col+3]+=D*w*np.eye(3)
            return M
        P,p0,Z,z0,zlo,zhi=[],[],[],[],[],[]
        E,F,e0,f0,N,theta,area=[],[],[],[],[],[],[]
        for view,vis,addresses in a:
            for i,ad in enumerate(addresses):
                ids=f[ad.face_id]; w=ad.barycentric; base=vis.R@(w@v[ids])+vis.t; M=vis.R@point_map(ids,w)
                L=np.column_stack((np.diag(np.diag(vis.K)[:2]),vis.K[:2,2]-view.pixels[i]))
                low,high=view.depth_bounds_m[i]; scale=view.pixel_error_px[i]*high
                if not np.isfinite(scale) or scale<=0:
                    raise ValueError('invalid scaled pixel budget')
                P.append(L@M/scale); p0.append(L@base/scale)
                Z.append(M[2]/high); z0.append(base[2]/high); zlo.append(low/high); zhi.append(1.)
                if isinstance(view,UVNormalView):
                    e,fv=v[ids[1]]-v[ids[0]],v[ids[2]]-v[ids[0]]
                    E.append(point_map(ids,[-1,1,0])); F.append(point_map(ids,[-1,0,1]))
                    e0.append(e); f0.append(fv); N.append(view.normals_world[i]/np.linalg.norm(view.normals_world[i])); theta.append(view.angular_radius_rad[i]); area.append(np.linalg.norm(np.cross(e,fv)))
        P,p0,Z,z0,zlo,zhi=map(np.asarray,(P,p0,Z,z0,zlo,zhi))
        E,F=np.asarray(E).reshape(nm,3,k),np.asarray(F).reshape(nm,3,k)
        e0,f0,N=np.asarray(e0).reshape(nm,3),np.asarray(f0).reshape(nm,3),np.asarray(N).reshape(nm,3)
        theta,area=map(np.asarray,(theta,area)); sin2=np.sin(theta)**2
        if np.any(sin2<=0):
            raise ValueError('normal cone angle underflow')
        # Linear normal centre residuals use the original two triangle edges.
        # Normalize by reference edge length + maximum change, not an inferred normal.
        se=np.sin(theta)*(np.linalg.norm(e0,axis=1)+2*D); sf=np.sin(theta)*(np.linalg.norm(f0,axis=1)+2*D)
        if not np.isfinite(se).all() or not np.isfinite(sf).all() or np.any(se<=0) or np.any(sf<=0):
            raise ValueError('invalid scaled normal budget')
        H=np.concatenate((np.einsum('ni,nik->nk',N,E)/se[:,None],np.einsum('ni,nik->nk',N,F)/sf[:,None]),axis=0)
        h=np.r_[np.einsum('ni,ni->n',N,e0)/se,np.einsum('ni,ni->n',N,f0)/sf]
        edges=np.unique(np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1),axis=0)
        # Sparse topology regularizer without a dense all-mesh matrix.
        edges=np.array([[index.get(int(i),-1),index.get(int(j),-1)] for i,j in edges],dtype=int)
        edges=edges[np.any(edges>=0,axis=1)]
        Q=np.vstack((P.reshape(-1,k),H)); q=np.r_[p0.ravel(),h]
        if not all(np.isfinite(x).all() for x in (Q,q,Z,z0,E,F,area)):
            raise ValueError('nonfinite direct capture system')
        # Factor the positive regularizer separately instead of forming Q^T Q.
        # This gives a stable LS centre even along weak observation directions.
        R=np.eye(len(free))*ridge_weight
        for i,j in edges:
            if i>=0: R[i,i]+=smooth_weight
            if j>=0: R[j,j]+=smooth_weight
            if i>=0 and j>=0:
                R[i,j]-=smooth_weight; R[j,i]-=smooth_weight
        reg=D*np.kron(np.linalg.cholesky(R).T,np.eye(3))
        start=np.linalg.lstsq(np.vstack((Q,reg)),np.r_[-q,np.zeros(k)],rcond=None)[0]
        if not np.isfinite(start).all():
            raise ValueError('nonfinite direct capture initialization')
        def objective(x):
            res=Q@x+q; u=x.reshape(-1,3); padded=np.vstack((u,np.zeros((1,3))))
            diff=padded[edges[:,0]]-padded[edges[:,1]]
            grad=np.zeros_like(padded); np.add.at(grad,edges[:,0],diff); np.add.at(grad,edges[:,1],-diff)
            value=res@res+D*D*(ridge_weight*(x@x)+smooth_weight*np.sum(diff*diff))
            g=2*(Q.T@res+D*D*(ridge_weight*x+smooth_weight*grad[:-1].ravel()))
            return value,g
        # Small conservative interior guard avoids accepting numerical boundary
        # overshoots; it may refuse a boundary-only feasible domain.
        guard=1-1e-8
        def constraints(x, jac=False):
            p=P@x+p0; z=Z@x+z0; u=x.reshape(-1,3)
            ee=E@x+e0; ff=F@x+f0; c=np.cross(ee,ff)/area[:,None]
            dot=np.einsum('ni,ni->n',N,c); cross=np.cross(c,N)
            if not jac:
                return np.r_[guard*z*z-np.sum(p*p,axis=1),z-zlo,zhi-z,guard-np.sum(u*u,axis=1),
                             dot,guard*np.sum(c*c,axis=1)-np.sum(cross*cross,axis=1)/sin2]
            dc=(np.cross(E.transpose(0,2,1),ff[:,None,:])+np.cross(ee[:,None,:],F.transpose(0,2,1)))/area[:,None,None]
            d_dot=np.einsum('nki,ni->nk',dc,N); d_cross=np.cross(dc,N[:,None,:])
            Jball=np.zeros((len(free),k)); Jball[np.arange(len(free))[:,None],3*np.arange(len(free))[:,None]+np.arange(3)]=-2*u
            return np.vstack((2*guard*z[:,None]*Z-2*np.einsum('ni,nik->nk',p,P),Z,-Z,Jball,d_dot,
                              2*guard*np.einsum('ni,nki->nk',c,dc)-2*np.einsum('ni,nki->nk',cross,d_cross)/sin2[:,None]))
        sol=minimize(objective,start,jac=True,method='SLSQP',
                     constraints=[{'type':'ineq','fun':constraints,'jac':lambda x:constraints(x,True)}],
                     options={'maxiter':max_iterations,'ftol':1e-11})
        if not sol.success or not np.isfinite(sol.x).all():
            raise ValueError('direct capture optimizer unresolved: '+str(sol.message))
        scaled=sol.x
    x=v.copy(); x[free]+=D*scaled.reshape(-1,3); delta=x-v
    stretch=deformation_stretches(v,x,f); new=frame(triangles(x,f)); old=frame(t)
    if (not new[-1].all() or np.max(np.linalg.norm(delta,axis=1))>D or np.min(stretch)<min_stretch
            or np.max(stretch)>max_stretch or np.any(np.einsum('ni,ni->n',new[2],old[2])<=0)):
        raise ValueError('direct fitted geometry outside declared envelope')
    def recheck(rows):
        records=[]
        for view,_,addresses in rows:
            vis=PinholeVisibility(x,f,view.camera); pixel=[]; normal=[]
            for i,ad in enumerate(addresses):
                p=ad.barycentric@x[f[ad.face_id]]
                pixel.append(_check_point(p,vis,view.pixels[i],view.pixel_error_px[i],view.depth_bounds_m[i]))
                vis.reopen(ad,view.pixels[i],pixel_tolerance=view.pixel_error_px[i],max_checks=max_checks)
                if isinstance(view,UVNormalView):
                    n=new[2][ad.face_id]/new[3][ad.face_id]; ref=view.normals_world[i]
                    angle=float(np.arctan2(np.linalg.norm(np.cross(n,ref)),n@ref))
                    if angle>view.angular_radius_rad[i]:
                        raise ValueError('fitted face outside measured normal cone')
                    normal.append(angle)
            records.append({'capture_id':view.capture_id,'pixel_error_px':np.array(pixel),'normal_error_rad':np.array(normal)})
        return records
    tr,te=recheck(a),recheck(b)
    # Uniform pairwise outer bound on training-domain differences. Each
    # normalized pixel block has norm <=1; each normal tangent row has
    # absolute value <=1. The full scaled displacement radius is sqrt(n).
    # Retain all discarded right-singular directions, never call them zero.
    if regional:
        bound=np.full(len(v),2*D); axis_bound=np.full((len(v),3),2*D)
        for j,values in region_info['coordinate_bounds'].items():
            axis_bound[j]=values; bound[j]=min(2*D,float(np.linalg.norm(values)))
        pixel_rank=combined_rank=None; iterations=region_info['iterations']
    else:
        _,sing,vt=np.linalg.svd(Q,full_matrices=len(Q)<k)
        rank=int(np.count_nonzero(sing>1e-10*sing[0]))
        vr=vt[:rank].T; vu=vt[rank:].T
        gain=vr/sing[:rank] if rank else vr
        residual_radius=2*np.sqrt(m+2*nm); prior_radius=2*np.sqrt(len(free))
        bound=np.full(len(v),2*D); axis_bound=np.full((len(v),3),2*D)
        for i,j in enumerate(free):
            sl=slice(3*i,3*i+3)
            obs_gain=np.linalg.norm(gain[sl],2) if rank else 0.
            null_gain=np.linalg.norm(vu[sl],2) if rank<k else 0.
            bound[j]=D*min(2.,residual_radius*obs_gain+prior_radius*null_gain)
            axis_bound[j]=D*np.minimum(2.,residual_radius*np.linalg.norm(gain[sl],axis=1)
                                          +prior_radius*np.linalg.norm(vu[sl],axis=1))
        pixel_rank=int(np.linalg.matrix_rank(P.reshape(-1,k)))
        combined_rank=int(np.linalg.matrix_rank(Q)); iterations=sol.nit
    # Untouched vertices remain at the reference in this candidate. The
    # declared physical prior, not a zero measurement bound, is retained.
    # Rank of depth-cleared numerator and tangent centre rows, not a
    # uniqueness proof for inequality constraints or the nonlinear inverse.
    result={'vertices_m':x,'faces':f.copy(),'displacement_m':delta,'stretch':stretch,
            'observed_vertices':observed,'holdout_touched_vertices':validated,
            'unobserved_vertex_ids':np.flatnonzero(~observed),'training':tr,'holdout':te,
            'pixel_row_rank':pixel_rank,
            'combined_row_rank':combined_rank,'free_dofs':k,'iterations':iterations,
            'regional':region_info,
            'training_pairwise_vertex_bound_m':bound,'training_pairwise_axis_bound_m':axis_bound,
            'bound_scope':'conditional on fixed nonfree reference vertices and declared training domain; nonfree prior retained',
            'visibility_checks':cost,'atlas_carrier_id':atlas.carrier_id,'provenance':provenance,
            'claim':'direct conditional calibrated surface candidate; prior and measurement not equivalent', 'promotion':0}
    if pending is not None:
        schur_resident.publish(pending)
        region_info['schur']['resident_generation']=schur_resident.generation
    return result

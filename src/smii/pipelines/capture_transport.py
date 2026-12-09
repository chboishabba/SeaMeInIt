"""Material-stencil transport and RTX-style swept visibility broad phase.

Real-arithmetic bounds implemented in float64, not interval certificates.
"""
import numpy as np
from .addressed_capture import _stencil


def stencil_transport(vertices, faces, anchor, observed, *, displacement_m):
    """p_observed = p_anchor + reference_offset + residual, ||residual||<=radius.

    Both stencils act on one ordered carrier with every vertex displacement
    bounded by displacement_m in Euclidean norm. No correspondence inferred.
    """
    v,f=np.asarray(vertices,dtype=float),np.asarray(faces)
    if (v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3
            or f.dtype.kind not in 'iu' or not np.isfinite(displacement_m) or displacement_m<0):
        raise ValueError('invalid displacement domain')
    st=[]
    for a in (anchor,observed):
        w=np.asarray(a.barycentric,dtype=float)
        if (not isinstance(a.face_id,(int,np.integer)) or not 0<=a.face_id<len(f) or w.shape!=(3,) or not np.isfinite(w).all()
                or np.any(w<0) or not np.isclose(w.sum(),1.,rtol=0,atol=1e-12)):
            raise ValueError('invalid material stencil')
        corners=f[a.face_id]
        if np.any(corners<0) or np.any(corners>=len(v)) or len(set(corners))!=3:
            raise ValueError('invalid ordered material face')
        st.append(_stencil(corners,w))
    ids=sorted(st[0].keys()|st[1].keys())
    diff=np.array([st[1].get(i,0.)-st[0].get(i,0.) for i in ids])
    offset=diff@v[ids]
    radius=float(displacement_m*np.abs(diff).sum())
    if not np.isfinite(offset).all() or not np.isfinite(radius):
        raise ValueError('nonfinite stencil transport')
    return offset,radius


def swept_other_faces(vis,address,*,displacement_m,slack=1e-10):
    """Potential other-face occluders over a per-vertex displacement ball.

    Adapt RTX positive-depth projected-box cone rejection and depth order.
    The target triangle itself is NOT certified nondegenerate/non-grazing.
    Empty candidate set means only other-face exclusion, not full visibility.
    Retain near-plane crossing, touching and all unresolved faces.
    """
    D=float(displacement_m); w=np.asarray(address.barycentric,dtype=float)
    if (not np.isfinite([D,slack]).all() or D<0 or slack<=0
            or not 0<=address.face_id<len(vis.faces) or w.shape!=(3,)
            or not np.isfinite(w).all() or np.any(w<0)
            or not np.isclose(w.sum(),1.,rtol=0,atol=1e-12)):
        raise ValueError('invalid swept visibility domain')
    # Per camera coordinate perturbation is bounded by row norm times D.
    delta=D*np.linalg.norm(vis.R,axis=1)
    t=w@vis.cam[vis.faces[address.face_id]]
    target_delta=delta*w.sum()
    lo,hi=t-target_delta,t+target_delta
    if lo[2]<=slack:
        raise ValueError('target swept depth reaches near plane')
    corners=np.array([lo[:2]/lo[2],lo[:2]/hi[2],hi[:2]/lo[2],hi[:2]/hi[2]])
    u,v=corners.min(0),corners.max(0)
    tri=vis.cam[vis.faces]
    l,h=tri.min(1)-delta,tri.max(1)+delta
    # Only intersections at positive depth, no farther than target.
    keep=(h[:,2]>=-slack)&(l[:,2]<=hi[2]+slack)
    positive=l[:,2]>slack
    for axis in range(2):
        lower=np.minimum(u[axis]*l[:,2],u[axis]*h[:,2])
        upper=np.maximum(v[axis]*l[:,2],v[axis]*h[:,2])
        # Relative roundoff guard is heuristic, not directed rounding.
        pad=slack*(1+np.maximum.reduce([np.abs(lower),np.abs(upper),np.abs(l[:,axis]),np.abs(h[:,axis])]))
        if not np.isfinite([lower,upper,pad]).all():
            raise ValueError('nonfinite swept visibility cone')
        keep &= ~positive | ((h[:,axis]>=lower-pad)&(l[:,axis]<=upper+pad))
    keep[address.face_id]=False
    if not np.isfinite([*u,*v,*lo,*hi]).all() or not np.isfinite(l).all() or not np.isfinite(h).all():
        raise ValueError('nonfinite swept visibility envelope')
    return np.flatnonzero(keep)


def swept_visibility_status(vis,address,*,displacement_m,slack=1e-10):
    """Sufficient real-arithmetic visibility condition on the swept domain.

    All potential other-face occluders must be excluded, the target plane
    must stay separated from the camera, and the target must stay in image.
    This is a numerical conditional diagnostic, not interval certification.
    """
    others=swept_other_faces(vis,address,displacement_m=displacement_m,slack=slack)
    w=np.asarray(address.barycentric,dtype=float)
    tri=vis.cam[vis.faces[address.face_id]]
    a=tri[0]; e,f=tri[1]-a,tri[2]-a
    d=displacement_m*np.linalg.norm(vis.R,2)
    normal=np.cross(e,f)
    # det(a+da,e+de,f+df); ||da||<=d, ||de||,||df||<=2d.
    cross_error=2*d*(np.linalg.norm(e)+np.linalg.norm(f))+4*d*d
    volume_error=d*np.linalg.norm(normal)+(np.linalg.norm(a)+d)*cross_error
    volume=abs(float(a@normal))
    margin=float(volume-volume_error)
    t=w@tri; delta=displacement_m*np.linalg.norm(vis.R,axis=1)*w.sum()
    lo,hi=t-delta,t+delta
    ratios=np.array([lo[:2]/lo[2],lo[:2]/hi[2],hi[:2]/lo[2],hi[:2]/hi[2]])
    screen=ratios*np.diag(vis.K)[:2]+vis.K[:2,2]
    screen_lo,screen_hi=screen.min(0),screen.max(0)
    if not np.isfinite([volume,volume_error,margin]).all() or not np.isfinite(screen).all():
        raise ValueError('nonfinite swept target plane envelope')
    clear_plane=margin>slack*(1+volume+volume_error)
    in_frame=bool(np.all(screen_lo>slack)&np.all(screen_hi<np.asarray(vis.size)-slack))
    return {'possible_other_occluders':others,'plane_volume_margin_m3':margin,
            'screen_bounds_px':np.stack((screen_lo,screen_hi)),
            'conditional_clear':bool(not len(others) and clear_plane and in_frame)}

"""Finite fullbright material matching with explicit unresolved candidates.

Canonical observer intervals and a complete candidate roster are supplied,
not inferred from raw images. Necessary tests never treat a base miss as
proof of a miss throughout a displacement domain.
"""
from dataclasses import dataclass
import numpy as np
from .addressed_capture import PinholeVisibility, carrier_id, _stencil
from .addressed_rgb import UVRGBView


@dataclass(frozen=True)
class CanonicalMaterialRoster:
    carrier_id: str
    target_id: str
    parts: np.ndarray
    uv: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def match_fullbright(reference_vertices,faces,atlas,roster,camera,capture_id,target_id,
                     pixels,pixel_error_px,depth_bounds_m,lower,upper,*,
                     displacement_m,appearance_error,complete_roster,
                     reference_pixel_tolerance,max_pairs,max_checks):
    """Return a UVRGBView on uniquely supported rows, plus unresolved roster.

    Completeness means the true address of each query belongs to this finite
    roster. All intervals refer to the same declared canonical observer and
    must include detector, footprint and material-model uncertainty. The
    extra appearance_error bounds any further channel discrepancy. Neither
    the completeness premise nor illumination invariance is inferred here.
    """
    if (roster.carrier_id!=atlas.carrier_id or target_id!=roster.target_id
            or not isinstance(target_id,str) or not target_id.strip()
            or not isinstance(capture_id,str) or not capture_id.strip()
            or type(complete_roster) is not bool
            or not np.isfinite(displacement_m) or displacement_m<0
            or not np.isfinite(reference_pixel_tolerance) or reference_pixel_tolerance<0
            or any(type(k) is not int or k<1 for k in (max_pairs,max_checks))):
        raise ValueError('invalid canonical matching policy')
    vis=PinholeVisibility(reference_vertices,faces,camera)
    if len(vis.vertices)!=atlas.vertex_count or not np.array_equal(vis.faces,atlas.faces):
        raise ValueError('canonical matching carrier incidence mismatch')
    if carrier_id(reference_vertices,faces)!=atlas.carrier_id:
        raise ValueError('canonical matching reference carrier mismatch')
    parts=np.asarray(roster.parts); uv,cl,ch,p,e,z,lo,hi,extra=map(lambda x:np.asarray(x,dtype=float),(roster.uv,roster.lower,roster.upper,pixels,pixel_error_px,depth_bounds_m,lower,upper,appearance_error))
    n=len(parts) if parts.ndim==1 else 0; m=len(p) if p.ndim==2 else 0
    if (not 0<n<=4096 or not 0<m<=4096 or parts.dtype.kind not in 'iu' or uv.shape!=(n,2)
            or cl.ndim!=2 or cl.shape[0]!=n or not 0<cl.shape[1]<=128 or ch.shape!=cl.shape
            or p.shape!=(m,2) or e.shape!=(m,) or z.shape!=(m,2) or lo.shape!=(m,cl.shape[1])
            or hi.shape!=lo.shape or extra.shape!=(cl.shape[1],)
            or not all(np.isfinite(x).all() for x in (uv,cl,ch,p,e,z,lo,hi,extra))
            or np.any(cl>ch) or np.any(lo>hi) or np.any(extra<0) or np.any(e<=0)
            or np.any(z[:,0]<=0) or np.any(z[:,1]<z[:,0]) or np.any(p<0) or np.any(p>=vis.size)):
        raise ValueError('invalid canonical matching roster')
    cost=n*max(len(g[0]) for g in atlas.groups.values())+m*len(faces)
    if n*m>max_pairs or cost>max_checks:
        raise ValueError('canonical matching work budget exceeded')
    addresses=[atlas.resolve(int(k),x,max_checks=max_checks) for k,x in zip(parts,uv)]
    keys=[tuple(sorted(_stencil(vis.faces[a.face_id],a.barycentric).items())) for a in addresses]
    if len(set(keys))!=n:
        raise ValueError('duplicate canonical material stencil')
    q=np.array([a.barycentric@vis.cam[vis.faces[a.face_id]] for a in addresses])
    radius=displacement_m*np.array([a.barycentric.sum() for a in addresses]); dz=radius*np.linalg.norm(vis.R[2])
    candidates=[]; status=[]; unique=[]
    for i in range(m):
        # A material whose canonical intervals cannot overlap is impossible.
        overlap=np.all((cl<=hi[i]+extra)&(ch>=lo[i]-extra),axis=1)
        L=np.column_stack((np.diag(np.diag(vis.K)[:2]),vis.K[:2,2]-p[i]))
        low=np.maximum(z[i,0],q[:,2]-dz); high=np.minimum(z[i,1],q[:,2]+dz)
        bound=e[i]*high+np.linalg.norm(L@vis.R,2)*radius
        numerator=np.linalg.norm(q@L.T,axis=1)
        if not np.isfinite([*bound,*numerator,*low,*high]).all():
            raise ValueError('nonfinite canonical geometry envelope')
        # Numerical slack retains boundary candidates; no interval rounding claim.
        pad=1e-10*(1+np.abs(bound)+numerator)
        depth_pad=1e-10*(1+np.abs(low)+np.abs(high))
        keep=np.flatnonzero(overlap&(low<=high+depth_pad)&(numerator<=bound+pad))
        candidates.append(keep)
        if not complete_roster: status.append('incomplete_roster'); continue
        if len(keep)!=1: status.append('no_candidate' if not len(keep) else 'ambiguous'); continue
        j=int(keep[0])
        try:
            vis.reopen(addresses[j],p[i],pixel_tolerance=reference_pixel_tolerance,max_checks=max_checks)
        except ValueError:
            status.append('reference_visibility_unresolved'); continue
        status.append('unique_conditional'); unique.append((i,j))
    # Do not manufacture a one-to-one identity when distinct query rows claim
    # the same candidate. Keep all such rows unresolved, even if repeated
    # samples could in fact refer to the same material point.
    counts={}
    for i,j in unique: counts[j]=counts.get(j,0)+1
    accepted=[]
    for i,j in unique:
        if counts[j]>1: status[i]='duplicate_candidate'
        else: accepted.append((i,j))
    accepted=np.asarray(accepted,dtype=int).reshape(-1,2); i,j=accepted.T
    view=None
    if len(accepted):
        view=UVRGBView(capture_id,camera,parts[j].copy(),uv[j].copy(),p[i].copy(),e[i].copy(),z[i].copy(),reference_pixel_tolerance)
    return {'view':view,'accepted_query_ids':i,'accepted_candidate_ids':j,'candidate_ids':candidates,
            'status':tuple(status),'target_id':target_id,'pair_checks':n*m,'visibility_budget':cost,
            'claim':'conditional finite-roster fullbright correspondence; no automatic image inference or authorization','promotion':0}

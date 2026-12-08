"""Discrete adjacent-face unfolding and frame-work adjoint.

An explicitly declared transition is evaluated in the current body geometry.
It is not a continuous contact tracker or an inferred material correspondence.
"""
import numpy as np
from .shell_energy import _normal_adjoint


def face_frame(t):
    e=t[1]-t[0]; n=np.cross(e,t[2]-t[0])
    le=np.linalg.norm(e); ln=np.linalg.norm(n)
    if min(le,ln)<=1e-15 or not np.isfinite([le,ln]).all():
        raise ValueError('singular contact transition frame')
    e=e/le; n=n/ln
    return np.column_stack((e,np.cross(n,e))),n


def edge_transition(body,faces,old_id,new_id):
    """Rigid isometry from old current tangent plane to adjacent new plane."""
    old,new=faces[old_id],faces[new_id]
    common=set(old)&set(new)
    if len(common)!=2:
        raise ValueError('contact transition requires a shared body edge')
    a,b=sorted(common)
    def orientation(f):
        return any(f[i]==a and f[(i+1)%3]==b for i in range(3))
    if orientation(old)==orientation(new):
        raise ValueError('contact transition requires oriented body incidence')
    o=body[a]; edge=body[b]-o; L=np.linalg.norm(edge)
    if not np.isfinite(L) or L<=1e-15:
        raise ValueError('singular contact transition edge')
    u=edge/L
    A,n=face_frame(body[old]); B,m=face_frame(body[new])
    R=np.column_stack((u,np.cross(m,u),m))@np.column_stack((u,np.cross(n,u),n)).T
    # Refuse a folded overlap in the unfolded material neighborhood.
    v=np.cross(m,u)
    old_corner=next(i for i in old if i not in common)
    new_corner=next(i for i in new if i not in common)
    if ((R@(body[old_corner]-o))@v)*((body[new_corner]-o)@v)>=0:
        raise ValueError('unfolded contact neighborhood not separated')
    def transport(q):
        p=body[old[0]]+A@q
        return B.T@(o+R@(p-o)-body[new[0]])
    return transport,o,u,v,L,B


def transport_predecessor(body,faces,ids,previous,normal_load,seed_local):
    """Reopen only loaded-to-loaded anchors; unloading retains reset policy."""
    out=np.array(seed_local,dtype=float,copy=True)
    keep=(np.asarray(previous['normal_load_n'])>0)&(normal_load>0)
    old=np.asarray(previous['plastic_after_m'])
    old_ids=np.asarray(previous.get('body_face_ids',ids))
    if (old.shape!=out.shape or old_ids.shape!=ids.shape or old_ids.dtype.kind not in 'iu'
            or np.any(old_ids<0) or np.any(old_ids>=len(faces)) or not np.isfinite(old).all()):
        raise ValueError('invalid predecessor friction address')
    for i in np.flatnonzero(keep):
        if old_ids[i]==ids[i]:
            out[i]=old[i]
        else:
            transform,*_=edge_transition(body,faces,int(old_ids[i]),int(ids[i]))
            out[i]=transform(old[i])
    return out


def verify_crossing(body,faces,ids,previous,state,tolerance_m=1e-9):
    """Check a declared switch has a material segment through its shared edge.

    This is in the current unfolded patch, not a continuous world-time proof.
    """
    if previous is None:
        return
    old_ids=np.asarray(previous['body_face_ids'])
    keep=(previous['normal_load_n']>0)&(state['normal_load_n']>0)&(old_ids!=ids)
    for i in np.flatnonzero(keep):
        a,b=int(old_ids[i]),int(ids[i])
        transform,o,u,v,L,B=edge_transition(body,faces,a,b)
        def inside(q,t):
            A,_=face_frame(t)
            uv=(t-t[0])@A
            w=np.linalg.solve(uv[1:].T,q)
            return min(w[0],w[1],1-w.sum())>=-1e-9
        q0=previous['local_position_m'][i]; q1=state['local_position_m'][i]
        if not inside(q0,body[faces[a]]) or not inside(q1,body[faces[b]]):
            raise ValueError('contact switch endpoint outside declared face')
        p0=body[faces[b,0]]+B@transform(q0)-o
        p1=body[faces[b,0]]+B@q1-o
        h0=p0@v; h1=p1@v
        if abs(h0-h1)<=tolerance_m:
            if max(abs(h0),abs(h1))>tolerance_m:
                raise ValueError('contact switch misses shared edge')
            t=0.
        else:
            t=h0/(h0-h1)
        if t< -1e-9 or t>1+1e-9 or not -tolerance_m<=(p0+t*(p1-p0))@u<=L+tolerance_m:
            raise ValueError('contact switch misses shared edge')


def frame_body_reaction(body,faces,ids,xyz,term):
    """Negative body gradient of frozen-anchor reduced friction potential.

    Includes frame rotation derivative; a simple barycentric counterforce
    at the projected point would lose the moment of an offset cloth node.
    """
    state=term.state(xyz)
    out=np.zeros_like(body,dtype=float)
    for i,face in enumerate(faces[ids]):
        t=body[face]; A,n=face_frame(t)
        if not np.allclose(A,term.axes[i],rtol=0,atol=1e-12) or not np.array_equal(t[0],term.origins[i]):
            raise ValueError('friction frame does not reopen actual body')
        e,h=A.T; r=xyz[i]-t[0]
        g=term.stiffness[i]*state['elastic_m'][i]
        ge=g[0]*r+g[1]*np.cross(r,n)
        gn=g[1]*np.cross(e,r)
        de=(ge-e*(e@ge))/np.linalg.norm(t[1]-t[0])
        force=-_normal_adjoint(t,gn)
        force[0]+=A@g+de; force[1]-=de
        np.add.at(out,face,force)
    if not np.isfinite(out).all():
        raise ValueError('nonfinite friction body reaction')
    return out

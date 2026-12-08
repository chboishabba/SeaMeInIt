"""Conservative incident triangle separation by moving shared-feature planes.

No positive thickness at a shared feature. Numerical Bernstein witnesses
prove separation of nonshared interiors in the declared linear motion model;
exhaustion is refusal, not a collision classification. No contact reactions.
"""
import numpy as np
from scipy.optimize import linprog


def incident_pair_clearance(a0,a1,b0,b1,ids_a,ids_b,*,max_depth=12,tolerance_m=1e-10,max_intervals=4096,return_static_normal=False):
    """Only the declared common vertices/edge may touch the separating plane.

    For split sewn nodes the plane passes through midpoint addresses. Every
    distinct common corner must stay in its own closed halfspace. Nonshared
    corners require strict separation. At a common edge, project the witness
    normal perpendicular to the moving midpoint edge, without normalization;
    signed gaps are cubics whose Bernstein coefficients bound the interval.
    """
    a0,a1,b0,b1=(np.asarray(q,dtype=float) for q in (a0,a1,b0,b1))
    ia,ib=tuple(ids_a),tuple(ids_b)
    common=sorted(set(ia)&set(ib))
    if (any(q.shape!=(3,3) or not np.isfinite(q).all() for q in (a0,a1,b0,b1))
            or len(ia)!=3 or len(ib)!=3 or len(set(ia))!=3 or len(set(ib))!=3
            or len(common) not in (1,2) or type(max_depth) is not int or not 0<=max_depth<=20
            or not np.isfinite(tolerance_m) or tolerance_m<=0
            or type(max_intervals) is not int or max_intervals<1):
        return None if return_static_normal else False
    if return_static_normal and (not np.array_equal(a0,a1) or not np.array_equal(b0,b1)):
        raise ValueError("incident normal is a static witness")
    indices=[(ia.index(k),ib.index(k)) for k in common]
    free=np.array([k not in common for k in ia+ib])
    def geometry(a,b):
        anchors=np.array([(a[i]+b[j])/2 for i,j in indices])
        # For common corners, use half the actual split directly to avoid
        # cancellation in an exact coincident endpoint.
        d=np.concatenate((a-anchors[0],anchors[0]-b))
        if len(common)==1:
            i,j=indices[0]
            d[i]=d[3+j]=(a[i]-b[j])/2
        return anchors,d
    def witness(a,b):
        anchor,d=geometry(a,b)
        edge=None if len(common)==1 else anchor[1]-anchor[0]
        scale=np.max(np.linalg.norm(d,axis=1))
        if scale<=0 or not np.isfinite(scale):
            return None
        # Cheap geometric witness for ordinary well-separated fans.
        rays=d[free].copy()
        if edge is not None:
            ee=edge@edge
            if ee<=tolerance_m**2:
                return None
            rays-=((rays@edge)/ee)[:,None]*edge
        lengths=np.linalg.norm(rays,axis=1)
        if np.all(lengths>tolerance_m):
            guess=(rays/lengths[:,None]).sum(axis=0)
            norm=np.linalg.norm(guess)
            if norm>1e-12:
                guess/=norm
                if np.all(d[free]@guess>tolerance_m):
                    if np.all(d[~free]@guess>=-tolerance_m):
                        return guess
        # Solve a tiny bounded LP only for a separating witness, not for
        # collision classification. The interval test below is controlling.
        A=np.column_stack((-d/scale,free.astype(float)))
        eq=None if edge is None else np.r_[edge/scale,0.][None,:]
        result=linprog([0.,0.,0.,-1.],A_ub=A,b_ub=np.zeros(6),
                       A_eq=eq,b_eq=None if eq is None else [0.],
                       bounds=[(-1.,1.)]*3+[(0.,None)],method="highs")
        if not result.success or result.x[3]*scale<=tolerance_m:
            return None
        n=result.x[:3]
        return n/np.linalg.norm(n)
    def interval(a,c,b,d,n):
        h0,q0=geometry(a,b); h1,q1=geometry(c,d)
        # When a common endpoint is coincident, its signed gap is
        # identically zero by construction (for either shared address).
        coincident=np.zeros(6,dtype=bool)
        for i,j in indices:
            if np.array_equal(a[i],b[j]) and np.array_equal(c[i],d[j]):
                coincident[i]=coincident[3+j]=True
        if len(common)==1:
            coeff=np.stack((q0@n,q1@n))
            scale=1.
        else:
            e0=h0[1]-h0[0]; e1=h1[1]-h1[0]
            def cross(u,v):
                return np.cross(u,np.cross(n,v))
            N0=cross(e0,e0); N1=(cross(e0,e1)+cross(e1,e0))/2; N2=cross(e1,e1)
            coeff=np.stack((q0@N0,(q1@N0+2*q0@N1)/3,
                            (2*q1@N1+q0@N2)/3,q1@N2))
            scale=max(e0@e0,e1@e1)
            # The exact moving-edge plane annihilates both midpoint
            # addresses. Compute split-corner coefficients relative to
            # their own midpoint, rather than relying on cancellation.
            for i,j in indices:
                u=(a[i]-b[j])/2; v=(c[i]-d[j])/2
                z=np.array([u@N0,(v@N0+2*u@N1)/3,(2*v@N1+u@N2)/3,v@N2])
                coeff[:,i]=coeff[:,3+j]=z
        if scale<=0 or not np.isfinite(coeff).all():
            return False
        # Strict numerical margin on nonshared corners. Distinct sewn
        # corners need actual nonnegative coefficients (no negative slack).
        return bool(np.all(coeff[:,free]>tolerance_m*scale)
                    and np.all(coeff[:,~free & ~coincident]>=0.))
    if return_static_normal:
        n=witness(a0,b0)
        if n is None or not interval(a0,a1,b0,b1,n):
            return None
        if len(common)==2:
            h,_=geometry(a0,b0)
            e=h[1]-h[0]
            n=np.cross(e,np.cross(n,e))
            n=n/np.linalg.norm(n)
        return n
    remaining=max_intervals
    def recurse(a,c,b,d,depth):
        nonlocal remaining
        remaining-=1
        if remaining<0:
            return False
        am=(a+c)/2; bm=(b+d)/2
        n=witness(am,bm)
        if n is None:
            return False
        if interval(a,c,b,d,n):
            return True
        return depth>0 and recurse(a,am,b,bm,depth-1) and recurse(am,c,bm,d,depth-1)
    return recurse(a0,a1,b0,b1,max_depth)

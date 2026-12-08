"""Conservative whole-face separation for independent cloth and body meshes.

Reference contact cage, NOT C-IPC or a general nonlinear contact solver.
For each pair retain a separating unit axis and enforce ALL support
inequalities. Linear feasible motion cannot tunnel through that pair.
False refusals are possible; never infer anatomy or pressure.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize, LinearConstraint, nnls
from ..meshing.material_geometry import triangles, frame


def separating_axis(a,b):
    """Find a witnessed support gap, not a claim of exact minimum distance."""
    ae=np.roll(a,-1,axis=0)-a
    be=np.roll(b,-1,axis=0)-b
    an=np.cross(ae[0],ae[1])
    bn=np.cross(be[0],be[1])
    axes=[an,bn]
    axes.extend(np.cross(e,f) for e in ae for f in be)
    axes.extend(np.cross(an,e) for e in ae)
    axes.extend(np.cross(bn,e) for e in be)
    for p in a:
        for j,q in enumerate(b):
            axes.append(p-q)
            e=be[j]
            if e@e>0:
                axes.append(p-q-e*np.clip((p-q)@e/(e@e),0.,1.))
    for p in b:
        for j,q in enumerate(a):
            e=ae[j]
            if e@e>0:
                axes.append(p-q-e*np.clip((p-q)@e/(e@e),0.,1.))
    best=(-np.inf,None)
    for axis in axes:
        norm=np.linalg.norm(axis)
        if not np.isfinite(norm) or norm<=1e-15:
            continue
        n=axis/norm
        for v in (n,-n):
            gap=float(np.min(a@v)-np.max(b@v))
            if gap>best[0]:
                best=(gap,v.copy())
    return best


@dataclass(frozen=True)
class SurfaceCage:
    matrix: np.ndarray
    offset: np.ndarray
    node_count: int
    clearance_m: float
    numerical_slack_m: float
    row_incidence: tuple
    body_node_count: int

    def gaps(self,x):
        return self.matrix@np.asarray(x,dtype=float).reshape(-1)-self.offset

    def feasible(self,x):
        g=self.gaps(x)
        return bool(np.isfinite(g).all() and np.all(g>=-self.numerical_slack_m))

    def project(self,trial,free,fixed,lower):
        """Euclidean projection onto declared linear contact cage + bounds."""
        mask=free.ravel()
        origin=np.asarray(fixed,dtype=float).ravel()
        target=np.asarray(trial,dtype=float).ravel()[mask]
        A=self.matrix[:,mask]
        rhs=self.offset-self.matrix[:,~mask]@origin[~mask]
        lo=np.asarray(lower).ravel()[mask]
        movable=np.any(A!=0.,axis=1)
        if np.any(rhs[~movable]>self.numerical_slack_m):
            raise ValueError("fixed nodes violate surface cage")
        constraints=LinearConstraint(A[movable],rhs[movable],np.inf) if np.any(movable) else None
        result=minimize(lambda z:.5*np.sum((z-target)**2),origin[mask],
            jac=lambda z:z-target,bounds=list(zip(lo,np.full(len(lo),np.inf))),
            constraints=[] if constraints is None else [constraints],method="SLSQP",
            options={"ftol":1e-13,"maxiter":150})
        x=origin.copy()
        x[mask]=result.x
        x=x.reshape(fixed.shape)
        if (not result.success or not self.feasible(x)
                or np.any(x<lower-self.numerical_slack_m)):
            raise ValueError("contact cage projection refused")
        return x

    def balance(self,x,net,free,lower):
        """Nonnegative active-constraint reaction and original force residual.

        Multipliers are cage reactions, not calibrated surface pressure.
        Include Cartesian lower constraints in the same active solve.
        """
        mask=free.ravel()
        g=self.gaps(x)
        if not self.feasible(x):
            raise ValueError("surface cage penetration")
        active=np.flatnonzero(g<=self.numerical_slack_m*10)
        rows=self.matrix[active]
        lower_active=np.flatnonzero(mask & np.isfinite(lower.ravel())
            & ((x-lower).ravel()<=self.numerical_slack_m*10))
        if len(lower_active):
            extra=np.eye(3*self.node_count)[lower_active]
            rows=np.vstack((rows,extra))
        reaction=np.zeros(3*self.node_count)
        multipliers=np.zeros(len(rows))
        if len(rows):
            movable=np.any(rows[:,mask]!=0.,axis=1)
            if np.any(movable):
                multipliers[movable],_=nnls(rows[movable][:,mask].T,-net.ravel()[mask])
            reaction=rows.T@multipliers
        body_reaction=np.zeros((self.body_node_count,3))
        for row_id,force in zip(active,multipliers[:len(active)]):
            kind,_,_,v,w=self.row_incidence[row_id]
            if kind=="body":
                body_reaction[w]-=force*self.matrix[row_id].reshape(-1,3)[v]
        return reaction.reshape(x.shape),{
            "active_surface_rows":active,
            "surface_multipliers_n":multipliers[:len(active)],
            "surface_body_reaction_n":body_reaction,
            "max_surface_complementarity_nm":float(np.max(np.abs(multipliers[:len(active)]*g[active]))) if len(active) else 0.,
            "min_surface_margin_m":float(np.min(g)) if len(g) else None,
            "max_surface_violation_m":float(max(0.,-np.min(g))) if len(g) else 0.}


def check_initial_exterior(x,b,body_faces):
    """Original closed-oriented winding admission, not injectivity."""
    from .cut_domain import incidence, _oriented_manifold
    bf=np.asarray(body_faces)
    if not _oriented_manifold(bf) or any(len(v)!=2 for v in incidence(bf).values()):
        raise ValueError("closed oriented body surface required")
    # Winding checks initial exterior for the declared closed model.
    # This is not a proof of source surface injectivity.
    for point in x:
        r=b-point
        l=np.linalg.norm(r,axis=2)
        u,v,w=r[:,0],r[:,1],r[:,2]
        det=np.einsum("ni,ni->n",u,np.cross(v,w))
        den=np.prod(l,axis=1)+(u*v).sum(axis=1)*l[:,2]+(v*w).sum(axis=1)*l[:,0]+(w*u).sum(axis=1)*l[:,1]
        winding=float(np.arctan2(det,den).sum()/(2*np.pi))
        if not np.isfinite(winding) or abs(winding)>1e-7:
            raise ValueError("initial cloth is not witnessed outside body")


def compile_surface_cage(cloth_xyz,cloth_faces,body_xyz,body_faces,*,
                         clearance_m, numerical_slack_m=1e-10,max_pairs=4096,
                         self_contact=True,max_matrix_entries=10_000_000,
                         require_outside_closed=True):
    """One conservative whole-domain branch of contact geometry.

    Every cloth/body pair and nonincident cloth/cloth pair is constrained.
    Adjacent self faces are outside this clearance model. Closed oriented
    bodies have an initial winding check; no injectivity certificate.
    """
    x=np.asarray(cloth_xyz,dtype=float)
    f=np.asarray(cloth_faces)
    a=triangles(x,f)
    b=triangles(body_xyz,body_faces)
    if (not frame(a)[-1].all() or not frame(b)[-1].all()
            or not np.isfinite([clearance_m,numerical_slack_m]).all()
            or not 0<numerical_slack_m<clearance_m/100
            or type(max_pairs) is not int or max_pairs<1):
        raise ValueError("invalid surface contact domain")
    count=len(a)*len(b)+(len(a)*(len(a)-1)//2 if self_contact else 0)
    if count>max_pairs:
        raise ValueError("surface contact pair budget exceeded")
    if (type(max_matrix_entries) is not int or max_matrix_entries<1
            or 9*count*x.size>max_matrix_entries):
        raise ValueError("surface contact matrix budget exceeded")
    if require_outside_closed:
        check_initial_exterior(x,b,body_faces)
    rows=[]
    offsets=[]
    provenance=[]
    bf=np.asarray(body_faces)
    def axis(p,q):
        gap,n=separating_axis(p,q)
        if n is None or gap<clearance_m:
            raise ValueError("no witnessed whole-face clearance")
        return n
    for i,p in enumerate(a):
        for j,q in enumerate(b):
            n=axis(p,q)
            support=int(np.argmax(q@n))
            rhs=float(q[support]@n+clearance_m)
            for v in f[i]:
                row=np.zeros_like(x)
                row[v]=n
                rows.append(row.ravel())
                offsets.append(rhs)
                provenance.append(("body",i,j,int(v),int(bf[j,support])))
    if self_contact:
        for i,p in enumerate(a):
            for j in range(i):
                if set(f[i])&set(f[j]):
                    continue
                n=axis(p,a[j])
                for v in f[i]:
                    for w in f[j]:
                        row=np.zeros_like(x)
                        row[v]=n
                        row[w]=-n
                        rows.append(row.ravel())
                        offsets.append(clearance_m)
                        provenance.append(("self",i,j,int(v),int(w)))
    A=np.asarray(rows,dtype=float).reshape(-1,x.size)
    h=np.asarray(offsets,dtype=float)
    A.setflags(write=False)
    h.setflags(write=False)
    cage=SurfaceCage(A,h,len(x),float(clearance_m),float(numerical_slack_m),
                     tuple(provenance),len(body_xyz))
    if not cage.feasible(x):
        raise ValueError("initial surface cage infeasible")
    return cage


def swept_pair_clearance(a0,a1,b0,b1,*,clearance_m,max_depth=12):
    """Conservative continuous clearance for linearly moving triangles.

    At each interval midpoint choose a witness axis; verify that every
    projected endpoint support gap meets clearance. For a fixed axis,
    each corner-pair gap is affine in time, so the whole interval passes.
    Exhausted or intersecting intervals refuse, never sample-promote.
    """
    if (not np.isfinite(clearance_m) or clearance_m<=0
            or type(max_depth) is not int or not 0<=max_depth<=20):
        raise ValueError("invalid swept clearance policy")
    a0,a1,b0,b1=(np.asarray(t,dtype=float) for t in (a0,a1,b0,b1))
    if any(t.shape!=(3,3) or not np.isfinite(t).all() for t in (a0,a1,b0,b1)):
        raise ValueError("invalid swept triangle")
    def recurse(a,c,b,d,depth):
        mid_a=(a+c)/2
        mid_b=(b+d)/2
        gap,n=separating_axis(mid_a,mid_b)
        if n is None or gap<clearance_m:
            return False
        if min(np.min(a@n)-np.max(b@n),np.min(c@n)-np.max(d@n))>=clearance_m:
            return True
        if depth==0:
            return False
        return recurse(a,mid_a,b,mid_b,depth-1) and recurse(mid_a,c,mid_b,d,depth-1)
    return recurse(a0,a1,b0,b1,max_depth)


def swept_mesh_clearance(cloth_start,cloth_end,cloth_faces,body_start,body_end,body_faces,
                         *,clearance_m,max_pairs=100000,max_depth=12,self_contact=True,
                         seam_node_pairs=None,max_visited_pairs=1000000,incident_guard=False):
    """Whole-domain swept sphere broad phase followed by retained-axis checks.

    The convex hull of six endpoint corners encloses every point of a
    linearly moving triangle. Its enclosing sphere is a conservative
    broad phase. Only near pairs require the adaptive narrow phase.
    No assumption that independently sampled poses define a physical
    interpolated trajectory; the caller explicitly declares this segment.
    """
    from scipy.spatial import cKDTree
    if (not np.isfinite(clearance_m) or clearance_m<=0
            or type(max_pairs) is not int or max_pairs<1
            or type(max_visited_pairs) is not int or max_visited_pairs<1
            or type(max_depth) is not int or not 0<=max_depth<=20):
        raise ValueError("invalid swept mesh budget")
    if incident_guard and not self_contact:
        raise ValueError("incident guard requires self contact")
    if np.shape(cloth_start)!=np.shape(cloth_end) or np.shape(body_start)!=np.shape(body_end):
        raise ValueError("swept carrier identity changed")
    cf=np.asarray(cloth_faces)
    from .trust_contact import seam_quotient
    adjacency=seam_quotient(len(cloth_start),cf,seam_node_pairs)
    a0,a1=triangles(cloth_start,cf),triangles(cloth_end,cf)
    b0,b1=triangles(body_start,body_faces),triangles(body_end,body_faces)
    def envelope(t0,t1):
        corners=np.concatenate((t0,t1),axis=1)
        c=corners.mean(axis=1)
        r=np.linalg.norm(corners-c[:,None],axis=2).max(axis=1)
        if not np.isfinite(c).all() or not np.isfinite(r).all():
            raise ValueError("nonfinite swept envelope")
        return c,r
    ca,ra=envelope(a0,a1)
    cb,rb=envelope(b0,b1)
    checked=0
    incident_checked=0
    visited=0
    def check(c,d,r,s,p0,p1,q0,q1,kind):
        nonlocal checked,visited,incident_checked
        tree=cKDTree(d)
        max_extent=float(np.max(np.abs(d)))
        max_radius=float(s.max())
        for i,x in enumerate(c):
            radius=r[i]+max_radius+clearance_m
            radius+=1e-12*max(1.,radius,float(np.linalg.norm(x)),max_extent)
            for j in sorted(tree.query_ball_point(x,np.nextafter(radius,np.inf))):
                visited+=1
                if visited>max_visited_pairs:
                    return ("broad_phase_budget",kind,i,j)
                if kind=="self" and j>=i:
                    continue
                incident=kind=="self" and bool(set(adjacency[i])&set(adjacency[j]))
                if incident and not incident_guard:
                    continue
                lower=np.linalg.norm(x-d[j])-r[i]-s[j]
                if lower>clearance_m+1e-12*max(1.,r[i]+s[j]):
                    continue
                checked+=1
                if checked>max_pairs:
                    return ("budget",kind,i,j)
                if incident:
                    from .incident_contact import incident_pair_clearance
                    incident_checked+=1
                    if not incident_pair_clearance(p0[i],p1[i],q0[j],q1[j],adjacency[i],adjacency[j],max_depth=max_depth):
                        return ("incident_unresolved_or_collision",kind,i,j)
                    continue
                if not swept_pair_clearance(p0[i],p1[i],q0[j],q1[j],
                                            clearance_m=clearance_m,max_depth=max_depth):
                    return ("unresolved_or_collision",kind,i,j)
        return None
    refusal=check(ca,cb,ra,rb,a0,a1,b0,b1,"body")
    if refusal is None and self_contact:
        refusal=check(ca,ca,ra,ra,a0,a1,a0,a1,"self")
    return {"clear":refusal is None,"checked_pairs":checked,"visited_pairs":visited,"incident_checked_pairs":incident_checked,"refusal":refusal,
            "promotion":0}

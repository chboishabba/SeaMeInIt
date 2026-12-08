"""Sparse trust-region whole-face contact on the existing surface geometry.

Positive clearance for nonincident face pairs only. Sewn incidence is
explicit; incident-face folding is outside this model. Floating numerical
slack is retained, not a certified exact collision predicate.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.optimize import lsq_linear
from ..meshing.material_geometry import triangles, frame
from .surface_contact import separating_axis, check_initial_exterior, swept_mesh_clearance


def seam_quotient(n, faces, pairs=None):
    """Contact adjacency only; never merge mechanical or thermal nodes."""
    p=np.arange(n)
    def root(i):
        while p[i]!=i:
            p[i]=p[p[i]]
            i=p[i]
        return i
    if pairs is not None:
        a=np.asarray(pairs)
        if (a.ndim!=2 or a.shape[1]!=2 or a.dtype.kind not in "iu"
                or np.any(a<0) or np.any(a>=n) or np.any(a[:,0]==a[:,1])):
            raise ValueError("invalid declared seam incidence")
        for i,j in a:
            i,j=root(i),root(j)
            p[max(i,j)]=min(i,j)
    return np.array([root(i) for i in range(n)])[faces]


@dataclass(frozen=True)
class SparseContactCage:
    matrix: object
    offset: np.ndarray
    center: np.ndarray
    trust_radius_m: float
    numerical_slack_m: float
    row_incidence: tuple
    body_node_count: int
    near_pairs: int
    visited_pairs: int

    @property
    def node_count(self):
        return len(self.center)

    def gaps(self,x):
        return self.matrix@np.asarray(x,dtype=float).ravel()-self.offset

    def feasible(self,x):
        x=np.asarray(x,dtype=float)
        return (x.shape==self.center.shape and np.isfinite(x).all()
                and np.max(np.abs(x-self.center))<=self.trust_radius_m+self.numerical_slack_m
                and np.all(self.gaps(x)>=-self.numerical_slack_m))

    def project(self,target,free,origin,lower,*,max_sweeps=200):
        """Dykstra projection: box plus sparse halfspaces, no dense QP.

        Each halfspace correction is a scalar along its sparse row.
        Exhausted iteration or failed final feasibility refuses the step.
        """
        if not np.array_equal(origin,self.center):
            raise ValueError("contact cage origin changed")
        free=np.asarray(free)
        if (free.shape!=origin.shape or free.dtype.kind!='b' or not np.any(free)
                or np.shape(target)!=origin.shape or np.shape(lower)!=origin.shape
                or type(max_sweeps) is not int or max_sweeps<1):
            raise ValueError('invalid sparse projection domain')
        mask=free.ravel()
        fixed=origin.ravel()
        z=np.asarray(target,dtype=float).ravel()[mask].copy()
        lo=np.maximum(np.asarray(lower).ravel()[mask],fixed[mask]-self.trust_radius_m)
        hi=fixed[mask]+self.trust_radius_m
        if not np.isfinite(z).all() or np.any(lo>hi):
            raise ValueError("invalid contact projection target")
        A=self.matrix[:,mask].tocsr()
        rhs=self.offset-self.matrix[:,~mask]@fixed[~mask]
        norm=np.asarray(A.multiply(A).sum(axis=1)).ravel()
        if np.any(rhs[norm==0]>self.numerical_slack_m):
            raise ValueError("immovable contact row")
        dual=np.zeros(len(rhs))
        box=np.zeros(len(z))
        tol=self.numerical_slack_m/8
        for _ in range(max_sweeps):
            old=z.copy()
            y=z+box
            z=np.clip(y,lo,hi)
            box=y-z
            for i in range(len(rhs)):
                if norm[i]==0:
                    continue
                start,end=A.indptr[i:i+2]
                ids=A.indices[start:end]
                w=A.data[start:end]
                y=z[ids]+dual[i]*w
                alpha=max(0.,(rhs[i]-w@y)/norm[i])
                z[ids]=y+alpha*w
                dual[i]=-alpha
            if (np.max(np.abs(z-old),initial=0.)<=tol
                    and np.all(z>=lo-tol) and np.all(z<=hi+tol)
                    and np.all(A@z>=rhs-tol)):
                x=fixed.copy()
                x[mask]=z
                x=x.reshape(origin.shape)
                if self.feasible(x) and np.all(x>=lower-self.numerical_slack_m):
                    return x
        raise ValueError("sparse contact projection budget exhausted")

    def balance(self,x,net,free,lower):
        if not self.feasible(x):
            raise ValueError("sparse contact cage infeasible")
        g=self.gaps(x)
        mask=free.ravel()
        active=np.flatnonzero(g<=10*self.numerical_slack_m)
        rows=self.matrix[active]
        lower_ids=np.flatnonzero(mask & np.isfinite(lower.ravel())
                & ((x-lower).ravel()<=10*self.numerical_slack_m))
        if len(lower_ids):
            extra=sparse.csr_matrix((np.ones(len(lower_ids)),
                (np.arange(len(lower_ids)),lower_ids)),shape=(len(lower_ids),x.size))
            rows=sparse.vstack((rows,extra),format="csr")
        multipliers=np.zeros(rows.shape[0])
        if len(multipliers):
            A=rows[:,mask].tocsc()
            movable=np.asarray(A.multiply(A).sum(axis=1)).ravel()>0
            if np.any(movable):
                fit=lsq_linear(A[movable].T,-net.ravel()[mask],bounds=(0.,np.inf),
                    tol=1e-13,lsmr_tol=1e-14,max_iter=200)
                if not fit.success or not np.isfinite(fit.x).all():
                    raise ValueError("sparse contact reaction solve refused")
                multipliers[movable]=fit.x
        reaction=np.asarray(rows.T@multipliers).reshape(x.shape)
        body=np.zeros((self.body_node_count,3))
        for i,force in zip(active,multipliers[:len(active)]):
            kind,_,_,v,w=self.row_incidence[i]
            if kind=="body":
                body[w]-=force*self.matrix[i,3*v:3*v+3].toarray().ravel()
        return reaction,{"active_surface_rows":active,
            "surface_multipliers_n":multipliers[:len(active)],
            "surface_body_reaction_n":body,
            "max_surface_complementarity_nm":float(np.max(np.abs(multipliers[:len(active)]*g[active]),initial=0.)),
            "min_surface_margin_m":float(g.min()) if len(g) else None,
            "max_surface_violation_m":float(max(0.,-g.min())) if len(g) else 0.,
            "surface_near_pairs":self.near_pairs,"surface_visited_pairs":self.visited_pairs,
            "surface_matrix_nnz":self.matrix.nnz}


class MovingSurfaceContact:
    """Reopen separating axes at each proposed/accepted geometry.

    Coordinate box radius rho implies Euclidean displacement <= sqrt(3)rho
    per corner. All pairs omitted by the sphere bound stay separated over
    that entire box. Independent swept verification precedes every step.
    """
    def __init__(self,cloth_xyz,cloth_faces,body_xyz,body_faces,*,clearance_m,
                 trust_radius_m,numerical_slack_m=1e-10,self_contact=True,
                 seam_node_pairs=None,require_outside_closed=True,max_pairs=100000,
                 max_visited_pairs=1000000,max_matrix_nnz=3000000,max_sweeps=200,
                 sweep_max_depth=12,incident_guard=False):
        self.faces=np.array(cloth_faces,copy=True)
        self.body=np.array(body_xyz,dtype=float,copy=True)
        self.body_faces=np.array(body_faces,copy=True)
        a=triangles(cloth_xyz,self.faces)
        self.b=triangles(self.body,self.body_faces)
        if (not len(a) or not len(self.b) or not frame(a)[-1].all()
                or not frame(self.b)[-1].all()
                or not np.isfinite([clearance_m,trust_radius_m,numerical_slack_m]).all()
                or not 0<numerical_slack_m<min(clearance_m/100,trust_radius_m/100)
                or any(type(q) is not int or q<1 for q in
                       (max_pairs,max_visited_pairs,max_matrix_nnz,max_sweeps))
                or type(sweep_max_depth) is not int or not 0<=sweep_max_depth<=20):
            raise ValueError("invalid trust contact policy")
        self.clearance_m=float(clearance_m)
        self.trust_radius_m=float(trust_radius_m)
        self.numerical_slack_m=float(numerical_slack_m)
        self.self_contact=bool(self_contact)
        self.incident_guard=bool(incident_guard)
        if self.incident_guard and not self.self_contact:
            raise ValueError("incident guard requires self contact")
        self.seam_node_pairs=None if seam_node_pairs is None else np.array(seam_node_pairs,copy=True)
        self.node_count=len(cloth_xyz)
        self.adjacency=seam_quotient(self.node_count,self.faces,self.seam_node_pairs)
        self.max_pairs=max_pairs
        self.max_visited_pairs=max_visited_pairs
        self.max_matrix_nnz=max_matrix_nnz
        self.max_sweeps=max_sweeps
        self.sweep_max_depth=sweep_max_depth
        for v in (self.faces,self.body,self.body_faces,self.b,self.adjacency,self.seam_node_pairs):
            if v is not None:
                v.setflags(write=False)
        self._cache=None
        self.snapshot(cloth_xyz)
        if require_outside_closed:
            # Whole-triangle body clearance has already been witnessed.
            # Winding is constant on each connected cloth component that
            # avoids the closed body surface. No need for V*F winding tests.
            from scipy.sparse.csgraph import connected_components
            edge=np.concatenate((self.faces[:,[0,1]],self.faces[:,[1,2]],self.faces[:,[2,0]]))
            graph=sparse.coo_matrix((np.ones(len(edge)),(edge[:,0],edge[:,1])),
                                    shape=(self.node_count,self.node_count)).tocsr()
            _,labels=connected_components(graph,directed=False)
            _,representatives=np.unique(labels,return_index=True)
            check_initial_exterior(np.asarray(cloth_xyz)[representatives],self.b,self.body_faces)

    def snapshot(self,x):
        x=np.array(x,dtype=float,copy=True)
        if x.shape!=(self.node_count,3) or not np.isfinite(x).all():
            raise ValueError("contact carrier changed")
        if self._cache is not None and np.array_equal(self._cache.center,x):
            return self._cache
        a=triangles(x,self.faces)
        if not frame(a)[-1].all():
            raise ValueError("singular moving cloth face")
        def spheres(t):
            c=t.mean(axis=1)
            r=np.linalg.norm(t-c[:,None],axis=2).max(axis=1)
            return c,r
        ca,ra=spheres(a)
        cb,rb=spheres(self.b)
        rho=np.sqrt(3)*(self.trust_radius_m+self.numerical_slack_m)
        data=[]; cols=[]; rows=[]; rhs=[]; provenance=[]
        near=visited=0
        def add(nodes,weights,h,record):
            if len(data)+3*len(nodes)>self.max_matrix_nnz:
                raise ValueError("sparse contact entry budget exceeded")
            for node,w in zip(nodes,weights):
                rows.extend([len(rhs)]*3)
                cols.extend(3*int(node)+np.arange(3))
                data.extend(w)
            rhs.append(h)
            provenance.append(record)
        def check(c,r,d,s,tri,kind,delta):
            nonlocal near,visited
            tree=cKDTree(d)
            rmax=float(s.max())
            margin=1e-12*max(1.,float(np.max(np.abs(c))),float(np.max(np.abs(d))),
                             rmax,float(r.max()),delta,self.clearance_m)
            for i,center in enumerate(c):
                radius=r[i]+rmax+delta+self.clearance_m+margin
                for j in sorted(tree.query_ball_point(center,np.nextafter(radius,np.inf))):
                    visited+=1
                    if visited>self.max_visited_pairs:
                        raise ValueError("contact broad phase budget exceeded")
                    if kind=="self" and j>=i:
                        continue
                    incident=kind=="self" and bool(set(self.adjacency[i])&set(self.adjacency[j]))
                    if incident and not self.incident_guard:
                        continue
                    if np.linalg.norm(center-d[j])-r[i]-s[j]>delta+self.clearance_m+margin:
                        continue
                    near+=1
                    if near>self.max_pairs:
                        raise ValueError("contact near pair budget exceeded")
                    if incident:
                        from .incident_contact import incident_pair_clearance
                        n=incident_pair_clearance(a[i],a[i],tri[j],tri[j],self.adjacency[i],self.adjacency[j],max_depth=0,tolerance_m=self.numerical_slack_m,return_static_normal=True)
                        if n is None:
                            raise ValueError("incident surface separation refused")
                        # The current separating feature plane supplies a
                        # zero-gap relative constraint for DISTINCT sewn
                        # corners. True shared nodes need no reaction row.
                        # Swept nonshared-interior admission remains independent.
                        for k in sorted(set(self.adjacency[i])&set(self.adjacency[j])):
                            v=int(self.faces[i][np.flatnonzero(self.adjacency[i]==k)[0]])
                            w=int(self.faces[j][np.flatnonzero(self.adjacency[j]==k)[0]])
                            if v!=w:
                                add((v,w),(n,-n),0.,("incident",i,j,v,w))
                        continue
                    gap,n=separating_axis(a[i],tri[j])
                    if n is None or gap<self.clearance_m-self.numerical_slack_m:
                        raise ValueError("no witnessed moving whole-face clearance")
                    if kind=="body":
                        w=int(np.argmax(tri[j]@n))
                        h=float(tri[j,w]@n+self.clearance_m)
                        for v in self.faces[i]:
                            add((v,),(n,),h,(kind,i,j,int(v),int(self.body_faces[j,w])))
                    else:
                        for v in self.faces[i]:
                            for w in self.faces[j]:
                                add((v,w),(n,-n),self.clearance_m,(kind,i,j,int(v),int(w)))
        check(ca,ra,cb,rb,self.b,"body",rho)
        if self.self_contact:
            check(ca,ra,ca,ra,a,"self",2*rho)
        A=sparse.csr_matrix((data,(rows,cols)),shape=(len(rhs),x.size))
        A.eliminate_zeros()
        h=np.array(rhs,dtype=float)
        x.setflags(write=False)
        h.setflags(write=False)
        for v in (A.data,A.indices,A.indptr):
            v.setflags(write=False)
        result=SparseContactCage(A,h,x,self.trust_radius_m,self.numerical_slack_m,
            tuple(provenance),len(self.body),near,visited)
        if not result.feasible(x):
            raise ValueError("moving cage initial gap refused")
        self._cache=result
        return result

    def feasible(self,x):
        try:
            return self.snapshot(x).feasible(x)
        except ValueError:
            return False

    def balance(self,x,net,free,lower):
        return self.snapshot(x).balance(x,net,free,lower)

    def validate_transition(self,a,b):
        report=swept_mesh_clearance(a,b,self.faces,self.body,self.body,self.body_faces,
            clearance_m=self.clearance_m-self.numerical_slack_m,
            max_pairs=self.max_pairs,max_depth=self.sweep_max_depth,
            max_visited_pairs=self.max_visited_pairs,
            self_contact=self.self_contact,seam_node_pairs=self.seam_node_pairs,incident_guard=self.incident_guard)
        if not report["clear"]:
            raise ValueError("moving contact swept transition refused")
        return report

    def project(self,trial,free,fixed,lower):
        cage=self.snapshot(fixed)
        x=cage.project(trial,free,fixed,lower,max_sweeps=self.max_sweeps)
        self.validate_transition(fixed,x)
        self.snapshot(x)  # new axis witnesses before admitting endpoint
        return x

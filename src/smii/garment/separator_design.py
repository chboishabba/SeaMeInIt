"""Mesh-incidence separator compilation for the existing nonary min-plus solver.

JMD / DASHI. Finite nodal state families, not continuous contact or shell
equilibrium. Face ownership is by reference centroid; a face crossing a
cell boundary remains a whole factor. Node identity, not proximity, glues
the states. All declared options must fit the explicit enumeration budget.
"""
from fractions import Fraction
from collections import Counter
from dataclasses import dataclass
from itertools import product
import json
import numpy as np

from ..unwrap.triadic_field import InterfaceOption, solve_interface_tree
from .joint_metric import metric_response


def thermal_face_matrix(xyz, sheet_conductance_w_per_k):
    """Linear triangle surface conduction, sheet conductance already includes thickness."""
    x = np.asarray(xyz,dtype=float)
    k = float(sheet_conductance_w_per_k)
    if x.shape != (3,3) or not np.isfinite(x).all() or not np.isfinite(k) or k <= 0:
        raise ValueError("invalid thermal triangle or sheet conductance")
    edges = (x[1:]-x[0]).T
    gram = edges.T@edges
    det = np.linalg.det(gram)
    if not np.isfinite(det) or det <= 0:
        raise ValueError("singular thermal triangle")
    grad = np.array([[-1.,-1.],[1.,0.],[0.,1.]])
    matrix = k*np.sqrt(det)/2 * (grad@np.linalg.solve(gram,grad.T))
    if not np.isfinite(matrix).all():
        raise ValueError("nonfinite conduction matrix")
    return matrix


def solve_thermal_separator(xyz, faces, conductance, fixed_k, heat_w, separator, *,
                            seam_links=None, seam_conductance_w_per_k=None,
                            backend='auto', max_schur_entries=1000000, consistent_seam=None,
                            capacity_j_per_k=None, previous_temperature_k=None, dt_s=None):
    """Static Dirichlet conduction with actual interior elimination/reopening.

    fixed_k maps node to prescribed absolute temperature. heat_w is nodal
    applied heating; remaining residual at fixed nodes is a reaction demand.
    Separator contains retained free nodes, other free nodes are eliminated.
    Dense small reference; rejects unanchored singular systems.
    """
    xyz,faces = np.asarray(xyz,dtype=float),np.asarray(faces)
    k,heat = np.asarray(conductance,dtype=float),np.asarray(heat_w,dtype=float)
    n = len(xyz)
    if (xyz.shape != (n,3) or not np.isfinite(xyz).all()
            or faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "iu"
            or not len(faces) or faces.min()<0 or faces.max()>=n
            or k.shape!=(len(faces),) or heat.shape!=(n,) or not np.isfinite(heat).all()
            or not fixed_k or any(type(i) is not int or not 0<=i<n for i in fixed_k)
            or any(not np.isfinite(t) or t<=0 for t in fixed_k.values())):
        raise ValueError("invalid thermal domain")
    from scipy import sparse
    from scipy.sparse.linalg import splu, LinearOperator, cg
    if backend not in ('auto','dense','sparse') or type(max_schur_entries) is not int or max_schur_entries<1:
        raise ValueError('invalid thermal backend policy')
    sparse_mode=backend=='sparse' or (backend=='auto' and n>256)
    rows=[]; cols=[]; values=[]
    K=None if sparse_mode else np.zeros((n,n))
    def add(ids,block):
        if sparse_mode:
            rows.extend(np.repeat(ids,len(ids)))
            cols.extend(np.tile(ids,len(ids)))
            values.extend(block.ravel())
        else:
            K[np.ix_(ids,ids)]+=block
    neighbors=[set() for _ in range(n)]
    for face,ki in zip(faces,k):
        add(face,thermal_face_matrix(xyz[face],ki))
        for v in face:
            neighbors[v].update(int(j) for j in face if j!=v)
    if (seam_links is None)!=(seam_conductance_w_per_k is None):
        raise ValueError("explicit seam links and conductance required together")
    links=np.empty((0,2),dtype=int) if seam_links is None else np.asarray(seam_links)
    if (links.ndim!=2 or links.shape[1]!=2 or links.dtype.kind not in "iu"
            or np.any(links<0) or np.any(links>=n) or np.any(links[:,0]==links[:,1])
            or len({tuple(sorted(row)) for row in links.tolist()})!=len(links)):
        raise ValueError("invalid thermal seam links")
    sk=np.broadcast_to(np.asarray(0. if seam_conductance_w_per_k is None else
                                  seam_conductance_w_per_k,dtype=float),(len(links),))
    if not np.isfinite(sk).all() or np.any(sk<0):
        raise ValueError("invalid thermal seam conductance")
    for (a,b),value in zip(links,sk):
        add(np.array([a,b]),value*np.array([[1.,-1.],[-1.,1.]]))
        if value>0:
            neighbors[a].add(int(b))
            neighbors[b].add(int(a))
    if consistent_seam is not None:
        from .consistent_physics import ConsistentSeam
        if not isinstance(consistent_seam,ConsistentSeam) or len(links) or consistent_seam.jump.shape[1]!=n:
            raise ValueError("invalid consistent thermal seam")
        M=consistent_seam.thermal_matrix().tocoo()
        for a,b,value in zip(M.row,M.col,M.data):
            if sparse_mode:
                rows.append(a); cols.append(b); values.append(value)
            else:
                K[a,b]+=value
        for a,b,c,d in consistent_seam.segments:
            for u,v in ((a,c),(b,d)):
                if u!=v:
                    neighbors[u].add(v); neighbors[v].add(u)
    transient=any(v is not None for v in (capacity_j_per_k,previous_temperature_k,dt_s))
    if transient:
        cap=np.asarray(capacity_j_per_k,dtype=float)
        old=np.asarray(previous_temperature_k,dtype=float)
        if (cap.shape!=(n,) or old.shape!=(n,) or not np.isfinite(cap).all()
                or not np.isfinite(old).all() or np.any(cap<=0) or np.any(old<=0)
                or dt_s is None or not np.isfinite(dt_s) or dt_s<=0):
            raise ValueError("invalid transient thermal state")
        rate=cap/dt_s
        heat=heat+rate*old
        if sparse_mode:
            rows.extend(range(n)); cols.extend(range(n)); values.extend(rate)
        else:
            K[np.diag_indices(n)]+=rate
    # Explicit anchor reachability: a floating component is singular even
    # when numerical Cholesky happens to accept a rounded zero pivot.
    reached=set(fixed_k)
    pending=list(reached)
    while pending:
        v=pending.pop()
        for j in neighbors[v]-reached:
            reached.add(j)
            pending.append(j)
    if not transient and len(reached)!=n:
        raise ValueError("thermal component lacks a Dirichlet anchor")
    if sparse_mode:
        K=sparse.coo_matrix((values,(rows,cols)),shape=(n,n)).tocsc()
        K.eliminate_zeros()
    fixed=sorted(fixed_k)
    free=sorted(set(range(n))-set(fixed))
    b=sorted(set(separator))
    if not b or not set(b).issubset(free):
        raise ValueError("separator must retain actual free nodes")
    i=sorted(set(free)-set(b))
    rhs=heat-K[:,fixed]@np.array([fixed_k[j] for j in fixed])
    t=np.zeros(n)
    t[fixed]=[fixed_k[j] for j in fixed]
    if sparse_mode:
        A=K[i,:][:,i].tocsc()
        B=K[i,:][:,b].tocsc()
        D=K[b,:][:,b].tocsc()
        try:
            lu=splu(A) if i else None
        except RuntimeError as exc:
            raise ValueError("singular sparse thermal interior") from exc
        y=lu.solve(rhs[i]) if i else np.empty(0)
        r=rhs[b]-B.T@y
        def action(z):
            return D@z-(B.T@lu.solve(B@z) if i else 0.)
        # Do not allocate an interior-by-interface dense inverse or a
        # dense Schur matrix when the declared budget would be exceeded.
        if len(b)*(len(i)+len(b))<=max_schur_entries:
            X=lu.solve(B.toarray()) if i else np.empty((0,len(b)))
            S=D.toarray()-B.T@X
            S=(S+S.T)/2
            np.linalg.cholesky(S)
            t[b]=np.linalg.solve(S,r)
            method='sparse_explicit_schur'
        else:
            S=None
            op=LinearOperator((len(b),len(b)),matvec=action,dtype=float)
            diag=D.diagonal()
            if np.any(diag<=0):
                raise ValueError("nonpositive thermal interface diagonal")
            pre=LinearOperator(op.shape,matvec=lambda z:z/diag,dtype=float)
            # Solve for a temperature increment to reduce cancellation
            # from the absolute-K offset.
            baseline=np.full(len(b),float(np.mean(t[fixed])))
            delta,info=cg(op,r-action(baseline),M=pre,rtol=1e-12,atol=1e-11,
                          maxiter=max(100,10*len(b)))
            if info!=0:
                raise ValueError("matrix-free thermal Schur solve did not converge")
            t[b]=baseline+delta
            method='sparse_matrix_free_schur'
        if i:
            t[i]=lu.solve(rhs[i]-B@t[b])
    else:
        A=K[np.ix_(i,i)]
        B=K[np.ix_(i,b)]
        D=K[np.ix_(b,b)]
        if i:
            np.linalg.cholesky(A)
            X=np.linalg.solve(A,B)
            y=np.linalg.solve(A,rhs[i])
            S=D-B.T@X
            r=rhs[b]-B.T@y
        else:
            S,r=D,rhs[b]
        np.linalg.cholesky(S)
        t[b]=np.linalg.solve(S,r)
        if i:
            t[i]=y-X@t[b]
        method='dense_schur'
    if not np.isfinite(t).all() or np.any(t<=0):
        raise ValueError("nonphysical absolute temperature")
    residual=K@t-heat
    return {"temperature_k":t,"free_residual_w":residual[free],
            "fixed_reaction_w":residual[fixed],"schur":S,
            "sheet_conductance_w_per_k":k.copy(),"thermal_backend":method,"matrix_nnz":int(K.nnz if sparse_mode else np.count_nonzero(K)),
            "seam_heat_flux_w":sk*(t[links[:,0]]-t[links[:,1]]),
            "consistent_seam_gauss_heat_w":None if consistent_seam is None else consistent_seam.heat_flux(t),
            "storage_rate_w":rate*(t-old) if transient else np.zeros(n),
            "thermal_dt_s":dt_s if transient else None,
            "capacity_j_per_k":cap.copy() if transient else None,
            "previous_temperature_k":old.copy() if transient else None,
            "interior":tuple(i),"separator":tuple(b),"promotion":0}


@dataclass(frozen=True)
class NodalFactor:
    name: str
    nodes: tuple[int, ...]
    evaluate: object  # returns nonnegative numerical cost or None (hard refusal)


class SeparatorBudgetExceeded(ValueError):
    pass


def _face_design_cost(rest, z, law, conductance, scale):
    law=law(z[:,3]) if callable(law) else law
    try:
        m=metric_response(rest,np.array([[0,1,2]]),z[:,:3],law)
        H=thermal_face_matrix(z[:,:3],conductance)
    except (ValueError,np.linalg.LinAlgError):
        return None
    if not m["admissible"]:
        return None
    t=z[:,3]-z[0,3]
    cost=float(m["energy_j"][0])+scale*max(0.,float(.5*t@H@t))
    if not np.isfinite(cost) or cost<0:
        raise ValueError("invalid coupled face objective")
    return Fraction.from_float(cost)


def compile_nodal_design(uv, faces, candidates, laws, conductance, *,
                         depth=1, thermal_scale_j_per_wk, max_trials=100000,
                         face_rest_uv=None, extra_factors=(), _face_cost_tables=None):
    """Compile actual mesh factors to nonary separator states and solve.

    candidates[v] lists finite (x,y,z,T) choices for a persistent cloth
    node, including any imposed displacement/temperature limits. Every
    face owns its mechanical energy plus a scaled thermal Dirichlet
    functional (not physical stored energy). A law may be callable on
    the face temperatures. No load, slip, contact or seam equality is
    invented; distinct cloth nodes remain distinct. The minimum is over
    the declared discrete family and numerical face costs only.
    """
    uv,faces=np.asarray(uv,dtype=float),np.asarray(faces)
    n=len(uv)
    if (uv.shape!=(n,2) or not np.isfinite(uv).all()
            or faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "iu"
            or not len(faces) or faces.min()<0 or faces.max()>=n
            or set(faces.ravel())!=set(range(n))
            or type(depth) is not int or not 0<=depth<=5
            or type(max_trials) is not int or max_trials<1
            or not np.isfinite(thermal_scale_j_per_wk) or thermal_scale_j_per_wk<0
            or len(candidates)!=n or len(laws)!=len(faces) or len(conductance)!=len(faces)):
        raise ValueError("invalid finite design domain")
    rest = uv[faces] if face_rest_uv is None else np.asarray(face_rest_uv,dtype=float)
    if rest.shape != (len(faces),3,2) or not np.isfinite(rest).all():
        raise ValueError("invalid per-face material rest coordinates")
    choices=tuple(np.array(c,dtype=float,copy=True) for c in candidates)
    if any(c.ndim!=2 or c.shape[1]!=4 or not len(c) or not np.isfinite(c).all()
           or np.any(c[:,3]<=0) for c in choices):
        raise ValueError("invalid nodal candidate family")
    if any(not np.isfinite(k) or k<=0 for k in conductance):
        raise ValueError("invalid sheet conductance")
    # A factor belongs to the least common nonary ancestor of its actual
    # nodal support. The existing min-plus solver charges it once there.
    # Face factors retain their historical centroid ownership.
    factors=tuple(extra_factors)
    names=[f.name for f in factors]
    if len(set(names))!=len(names) or any(not f.name or not callable(f.evaluate)
            or not f.nodes or len(set(f.nodes))!=len(f.nodes)
            or any(type(v) is not int or not 0<=v<n for v in f.nodes) for f in factors):
        raise ValueError("invalid extra factor support or identity")
    span=np.ptp(uv,axis=0)
    if np.any(span<=0):
        raise ValueError("degenerate reference extent")
    q=(uv[faces].mean(axis=1)-uv.min(axis=0))/span
    grid=np.clip(np.floor(q*3**depth).astype(int),0,3**depth-1)
    groups={():list(range(len(faces)))}
    for d in range(1,depth+1):
        for parent in [p for p in groups if len(p)==d-1 and groups[p]]:
            for j in range(9):
                groups[parent+(j,)]=[]
            div=3**(depth-d)
            for fid in groups[parent]:
                x,y=(grid[fid]//div)%3
                groups[parent+(int(3*y+x),)].append(fid)
    node_grid=np.clip(np.floor((uv-uv.min(axis=0))/span*3**depth).astype(int),0,3**depth-1)
    def address(v):
        return tuple(int(3*((node_grid[v,1]//3**(depth-d))%3)
                         +(node_grid[v,0]//3**(depth-d))%3)
                     for d in range(1,depth+1))
    owned={p:[] for p in groups}
    for factor in factors:
        addresses=[address(v) for v in factor.nodes]
        p=()
        for j in range(depth):
            if len({a[j] for a in addresses})!=1:
                break
            p=p+(addresses[0][j],)
        # Ensure the actual owning path exists even if no face centroid
        # lies in that cell. Every split has nine children.
        for j in range(len(p)):
            for k in range(9):
                groups.setdefault(p[:j]+(k,),[])
                owned.setdefault(p[:j]+(k,),[])
        owned.setdefault(p,[]).append(factor)
    # Count incidences only at their actual owners. A node is on a
    # separator iff at least one of its occurrences lies outside the
    # subtree. This replaces repeated global face/factor scans.
    counts={p:Counter() for p in groups}
    for p,ids in groups.items():
        if p+(0,) not in groups:
            for fid in ids:
                counts[p].update(map(int,faces[fid]))
        for factor in owned[p]:
            counts[p].update(factor.nodes)
    for p in sorted(groups,key=lambda a:(-len(a),a)):
        if p:
            counts[p[:-1]].update(counts[p])
    global_count=counts[()]
    support={p:set(c) for p,c in counts.items()}
    separators={p:tuple(sorted(v for v,k in c.items() if k<global_count[v]))
                for p,c in counts.items()}
    tables={}
    options={}
    trials=0

    def tick():
        nonlocal trials
        trials+=1
        if trials>max_trials:
            raise SeparatorBudgetExceeded("separator enumeration budget exceeded")

    def extra_cost(p,a):
        total=Fraction(0)
        for factor in owned[p]:
            value=factor.evaluate(np.array([choices[v][a[v]] for v in factor.nodes]))
            if value is None:
                return None
            q=Fraction(value)
            if q<0:
                raise ValueError("negative local factor cost; shift before compilation")
            total+=q
        return total

    def code(items):
        return json.dumps(items,separators=(",",":"))

    def remember(table, assignment, cost, payload, children=()):
        state=code(assignment)
        option=InterfaceOption(state,cost,payload,children)
        old=table.get(state)
        if old is None or cost<old[0]:
            table[state]=(cost,assignment,option)

    for p in sorted(groups,key=lambda a:(-len(a),a)):
        ids=groups[p]
        sep=separators[p]
        table={}
        if len(p)==depth or p+(0,) not in groups:
            local=sorted(support[p])
            for indices in product(*(range(len(choices[v])) for v in local)):
                tick()
                a=dict(zip(local,indices))
                cost=Fraction(0)
                feasible=True
                for fid in ids:
                    face=faces[fid]
                    z=np.array([choices[v][a[v]] for v in face])
                    value=(_face_design_cost(rest[fid],z,laws[fid],conductance[fid],
                                            thermal_scale_j_per_wk) if _face_cost_tables is None
                           else _face_cost_tables[fid][tuple(a[v] for v in face)])
                    if value is None:
                        feasible=False
                        break
                    cost+=value
                if feasible:
                    extra=extra_cost(p,a)
                    if extra is not None:
                        remember(table,tuple((v,a[v]) for v in sep),cost+extra,tuple(a.items()))
        else:
            children=[tables[p+(j,)] for j in range(9)]
            # Shared-prefix incidence is fixed by geometry. Index child
            # tables on precisely that overlap, so incompatible states
            # never enter the Cartesian product.
            prefix=set()
            indexed=[]
            for j,child in enumerate(children):
                shared=tuple(sorted(prefix & set(separators[p+(j,)])))
                index={}
                for row in child.values():
                    trace=dict(row[1])
                    key=tuple(trace[v] for v in shared)
                    index.setdefault(key,[]).append(row)
                indexed.append((shared,index))
                prefix.update(separators[p+(j,)])
            def join(j, a, combo):
                if j==9:
                    yield a,combo
                    return
                shared,index=indexed[j]
                key=tuple(a[v] for v in shared)
                for row in index.get(key,()):
                    tick()
                    yield from join(j+1,{**a,**dict(row[1])},combo+(row,))
            for a,combo in join(0,{},()):
                # The DP owns the total; the compiler discards only dominated
                # equivalent separator states after an exact compatibility join.
                required=set(sep)
                for factor in owned[p]:
                    required.update(factor.nodes)
                missing=sorted(required-set(a))
                for indexes in product(*(range(len(choices[v])) for v in missing)):
                    tick()
                    full={**a,**dict(zip(missing,indexes))}
                    extra=extra_cost(p,full)
                    if extra is None:
                        continue
                    total=extra+sum((v[0] for v in combo),Fraction(0))
                    state=tuple((v,full[v]) for v in sep)
                    key=code(state)
                    if key not in table or total<table[key][0]:
                        option=InterfaceOption(key,extra,tuple((v,full[v]) for v in missing),
                                               tuple(v[2].state for v in combo))
                        table[key]=(total,state,option)
        tables[p]=table
        options[p]=tuple(v[2] for v in table.values())
    plan=solve_interface_tree(options,root_state=code(()))
    if plan is None:
        return None
    selected={}
    def reopen(p):
        for v,index in p.option.payload:
            if v in selected and selected[v]!=index:
                raise ValueError("incompatible selected nodal state")
            selected[v]=index
        for child in p.children:
            reopen(child)
    reopen(plan)
    if set(selected)!=set(range(n)):
        raise ValueError("incomplete selected material coverage")
    return {"state":np.array([choices[v][selected[v]] for v in range(n)]),
            "objective":plan.total,"plan":plan,"separators":separators,
            "face_groups":groups,"factor_owners":{f.name:p for p,fs in owned.items() for f in fs},
            "selected_indices":tuple(selected[v] for v in range(n)),
            "trials":trials,"promotion":0}


def welded_cut_incidence(domain, uv_by_chart, *, weld=True):
    """Assemble only the declared oriented seam pairs of a CutDomain.

    Perfect no-slip, zero thermal resistance weld model. Each chart
    retains its own physical rest UV. A source vertex label alone never
    identifies two distinct cut corners. Return explicit chart->assembly
    maps, faces in source-face order and per-face material rest geometry.
    """
    if len(uv_by_chart)!=len(domain.charts) or not domain.charts:
        raise ValueError("missing cut chart rest coordinates")
    offsets=np.cumsum([0]+[len(c.vertices) for c in domain.charts])
    parent=list(range(int(offsets[-1])))

    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i

    def union(i,j):
        i,j=root(i),root(j)
        parent[max(i,j)]=min(i,j)

    pairs=set()
    for edge,sides in domain.seam_pairs.items():
        if len(sides)!=2:
            raise ValueError("unpaired seam")
        left,right=sides
        def endpoints(side):
            c,a,b,f=side
            chart=domain.charts[c]
            if f not in chart.source_face_ids:
                raise ValueError("seam not on declared oriented boundary")
            tri=tuple(chart.faces[list(chart.source_face_ids).index(f)])
            if (not any((a,b)==pair for pair in zip(tri,tri[1:]+tri[:1]))
                    or not any((a,b) in zip(loop,loop[1:]+loop[:1])
                               for loop in chart.boundary_cycles)):
                raise ValueError("seam not on declared oriented boundary")
            return tuple(int(chart.source_vertex_ids[i]) for i in (a,b))
        l,r=endpoints(left),endpoints(right)
        if l!=r[::-1] or set(l)!=set(edge):
            raise ValueError("seam source orientation mismatch")
        c,a,b,_=left
        d,e,f,_=right
        for u,v in ((int(offsets[c]+a),int(offsets[d]+f)),
                    (int(offsets[c]+b),int(offsets[d]+e))):
            if u!=v:
                pairs.add(tuple(sorted((u,v))))
            if weld:
                union(u,v)
    roots=sorted({root(i) for i in range(len(parent))})
    ids={v:i for i,v in enumerate(roots)}
    maps=tuple(np.array([ids[root(i)] for i in range(offsets[c],offsets[c+1])])
               for c in range(len(domain.charts)))
    records=[]
    for chart,mapping,uv in zip(domain.charts,maps,uv_by_chart):
        uv=np.asarray(uv,dtype=float)
        if uv.shape!=(len(mapping),2) or not np.isfinite(uv).all():
            raise ValueError("invalid chart rest coordinates")
        for fid,face in zip(chart.source_face_ids,chart.faces):
            mapped=mapping[face]
            if len(set(mapped))!=3:
                raise ValueError("weld collapses material triangle")
            records.append((int(fid),mapped,uv[face]))
    records.sort(key=lambda row:row[0])
    if [r[0] for r in records]!=list(range(len(records))):
        raise ValueError("cut domain lacks total unique source face coverage")
    return {"chart_to_assembly":maps,
            "faces":np.array([r[1] for r in records]),
            "face_rest_uv":np.array([r[2] for r in records]),
            "node_count":len(roots), "ideal_weld":weld,
            "seam_node_pairs":np.empty((0,2),dtype=int) if weld else
                np.asarray(sorted(pairs),dtype=int).reshape(-1,2)}


def compile_welded_cut_design(domain, uv_by_chart, partition_uv, candidates,
                              laws, conductance, **policy):
    """Run actual cut-corner assembly through the finite separator compiler."""
    assembly=welded_cut_incidence(domain,uv_by_chart)
    if len(partition_uv)!=assembly["node_count"]:
        raise ValueError("partition coordinates do not cover assembled nodes")
    result=compile_nodal_design(partition_uv,assembly["faces"],candidates,
        laws,conductance,face_rest_uv=assembly["face_rest_uv"],**policy)
    if result is None:
        return None
    return {**result,"assembly":assembly,
            "chart_states":tuple(result["state"][m] for m in assembly["chart_to_assembly"])}


def solve_coupled_cut(domain, uv_by_chart, initial_xyz, laws, conductance,
                      applied_n, free_mask, fixed_k, heat_w, separator, *,
                      max_coupling_steps=20, thermal_tolerance_w=1e-8,
                      force_tolerance_n=1e-7, membrane_steps=500,
                      lower_bound_m=None, body_surface=None,
                      hinge_stiffness_j=None, preferred_hinge_angle_rad=None,
                      shell_reference_xyz=None, surface_policy=None,lagged_friction=None,
                      stitch_stiffness_n_per_m=None,seam_conductance_w_per_k=None,
                      refinement_policy=None,thermal_solver_policy=None,metric_damping_n_per_m=None,seam_line_law=None,
                      seam_quadrature='lumped',thermal_step=None,tangential_return=None):
    """Staggered steady conduction and membrane solve on the SAME sewn nodes.

    Temperature-dependent face laws are evaluated at the actual nodal
    temperatures. Final thermal and mechanical residuals are evaluated at
    the SAME final geometry and temperature, not stale alternating states.
    A bounded failure remains nonconverged. No transient heat, general body
    collision, friction or stability/global minimum claim.
    """
    from .membrane_equilibrium import solve_membrane_equilibrium
    if seam_line_law is not None and (stitch_stiffness_n_per_m is not None or seam_conductance_w_per_k is not None):
        raise ValueError("choose measured seam line or explicit nodal coefficients")
    compliant=seam_line_law is not None or stitch_stiffness_n_per_m is not None
    if seam_line_law is None and compliant!=(seam_conductance_w_per_k is not None):
        raise ValueError("explicit mechanical and thermal seam laws required together")
    assembly=welded_cut_incidence(domain,uv_by_chart,weld=not compliant)
    consistent=None
    if seam_quadrature not in ("lumped","consistent") or (seam_quadrature=="consistent" and seam_line_law is None):
        raise ValueError("consistent seam requires measured line law")
    if seam_line_law is not None:
        from .seam_calibration import CalibratedSeamLine
        if not isinstance(seam_line_law,CalibratedSeamLine):
            raise ValueError("expected calibrated seam line")
        if seam_quadrature=='consistent':
            from .consistent_physics import ConsistentSeam
            consistent=ConsistentSeam.bind(domain,uv_by_chart,assembly,seam_line_law)
        else:
            stitch_stiffness_n_per_m,seam_conductance_w_per_k=seam_line_law.coefficients(domain,uv_by_chart,assembly)
    faces=assembly["faces"]
    x=np.array(initial_xyz,dtype=float,copy=True)
    if (x.shape!=(assembly["node_count"],3) or len(laws)!=len(faces)
            or type(max_coupling_steps) is not int or max_coupling_steps<1
            or type(membrane_steps) is not int or membrane_steps<0
            or not np.isfinite([thermal_tolerance_w,force_tolerance_n]).all()
            or min(thermal_tolerance_w,force_tolerance_n)<=0):
        raise ValueError("invalid coupled solver policy or assembly")
    cage=None
    terms=()
    hinge=None
    stitch=None
    if surface_policy is not None:
        if body_surface is None:
            raise ValueError("surface policy requires actual body surface")
        sp=dict(surface_policy)
        backend=sp.pop("backend","dense")
        if backend=="trust":
            from .trust_contact import MovingSurfaceContact
            if "seam_node_pairs" in sp:
                raise ValueError("contact seam incidence must come from actual assembly")
            cage=MovingSurfaceContact(x,faces,body_surface[0],body_surface[1],
                seam_node_pairs=assembly["seam_node_pairs"] if compliant else None,**sp)
        elif backend=="dense":
            from .surface_contact import compile_surface_cage
            cage=compile_surface_cage(x,faces,body_surface[0],body_surface[1],**sp)
        else:
            raise ValueError("unknown surface contact backend")
    friction=()
    if tangential_return is not None:
        from .friction_history import TangentialReturn
        if cage is None or lagged_friction is not None or not isinstance(tangential_return,TangentialReturn):
            raise ValueError("stateful friction requires exclusive actual surface contact")
        friction=(tangential_return,)
    if lagged_friction is not None:
        from .shell_energy import LaggedFriction
        if cage is None:
            raise ValueError("lagged sliding requires declared surface contact branch")
        friction=(LaggedFriction.bind(**lagged_friction),)
    if hinge_stiffness_j is not None:
        from .shell_energy import HingeBending
        if shell_reference_xyz is None and preferred_hinge_angle_rad is None:
            raise ValueError("explicit shell rest geometry or preferred angle required")
        hinge=HingeBending.bind(x if shell_reference_xyz is None else shell_reference_xyz,
            faces,hinge_stiffness_j,preferred_angle_rad=preferred_hinge_angle_rad)
        terms=(hinge,)
    if compliant:
        from .shell_energy import StitchSprings
        stitch=consistent if consistent is not None else StitchSprings.bind(assembly["seam_node_pairs"],stitch_stiffness_n_per_m)
        terms=terms+(stitch,)
    def material(t):
        return tuple(law(t[face].copy()) if callable(law) else law
                     for face,law in zip(faces,laws))
    def thermal(y):
        return solve_thermal_separator(y,faces,conductance,fixed_k,heat_w,separator,
            seam_links=assembly['seam_node_pairs'] if compliant and consistent is None else None,
            seam_conductance_w_per_k=seam_conductance_w_per_k,consistent_seam=consistent,
            **dict(thermal_solver_policy or {}),**dict(thermal_step or {}))
    def mechanical(y,t,steps):
        return solve_membrane_equilibrium(None,faces,y,material(t),applied_n,free_mask,
            face_rest_uv=assembly["face_rest_uv"],lower_bound_m=lower_bound_m,
            tolerance_n=force_tolerance_n,max_steps=steps,surface_cage=cage,
            stored_energy_terms=terms,dissipation_terms=friction,
            metric_damping_n_per_m=metric_damping_n_per_m)
    thermal_result=thermal(x)
    refinement=None
    if refinement_policy is not None:
        cfg=dict(refinement_policy)
        offsets=np.asarray(cfg.pop("displacements_m"),dtype=float)
        temps=np.asarray(cfg.pop("temperature_offsets_k"),dtype=float)
        scale=float(cfg.pop("thermal_scale_j_per_wk"))
        if (offsets.ndim!=2 or offsets.shape[1]!=3 or not len(offsets)
                or temps.ndim!=1 or not len(temps)
                or not np.isfinite(offsets).all() or not np.isfinite(temps).all()
                or not np.isfinite(scale) or scale<0):
            raise ValueError("invalid whole-domain refinement offsets")
        offsets=np.vstack((np.zeros(3),offsets))
        temps=np.r_[0.,temps]
        initial_temperature=thermal_result["temperature_k"]
        free=np.asarray(free_mask)
        if free.shape!=x.shape or free.dtype.kind!="b":
            raise ValueError("invalid refinement free DOFs")
        lower=np.full_like(x,-np.inf) if lower_bound_m is None else np.asarray(lower_bound_m)
        candidates=[]
        for i in range(len(x)):
            rows=[]
            for d,dt in product(offsets,[0.] if i in fixed_k else temps):
                position=x[i]+d*free[i]
                t=initial_temperature[i]+dt
                if t>0 and np.all(position>=lower[i]):
                    rows.append(np.r_[position,t])
            if not rows:
                raise ValueError("no local refinement candidate")
            candidates.append(np.unique(np.array(rows),axis=0))
        # Nonary address on actual initial geometry is only a partition
        # coordinate. It never changes material rest coordinates or identity.
        axes=np.argsort(-np.ptp(x,axis=0),kind="stable")[:2]
        partition_uv=x[:,axes]
        finite_cage=cage.snapshot(x) if hasattr(cage,'snapshot') else cage
        if hasattr(cage,'snapshot'):
            candidates=[a[np.max(np.abs(a[:,:3]-x[i]),axis=1)<=cage.trust_radius_m]
                        for i,a in enumerate(candidates)]
        fs,shift=physical_nodal_factors(len(x),hinge=hinge,stitch=stitch,
            seam_conductance_w_per_k=seam_conductance_w_per_k,
            thermal_scale_j_per_wk=scale,cage=finite_cage,friction=friction[0] if friction else None,
            applied_n=applied_n,heat_w=heat_w,candidates=candidates,thermal_step=thermal_step)
        refinement=refine_nodal_design(partition_uv,faces,candidates,laws,conductance,
            face_rest_uv=assembly["face_rest_uv"],thermal_scale_j_per_wk=scale,
            extra_factors=fs,objective_offset=shift,**cfg)
        if refinement["incumbent"] is not None:
            proposed=refinement["incumbent"]["state"][:,:3].copy()
            # Thermal is solved again at the proposed geometry; the finite
            # surrogate is not promoted into a coupled equilibrium result.
            try:
                if hasattr(cage,'validate_transition'):
                    cage.validate_transition(x,proposed)
                proposed_t=thermal(proposed)
                mechanical(proposed,proposed_t["temperature_k"],0)
            except (ValueError,np.linalg.LinAlgError):
                refinement={**refinement,"initializer_used":False}
            else:
                x,thermal_result=proposed,proposed_t
                refinement={**refinement,"initializer_used":True}
        else:
            refinement={**refinement,"initializer_used":False}
    history=[]
    converged=False
    for _ in range(max_coupling_steps):
        m=mechanical(x,thermal_result["temperature_k"],membrane_steps)
        x=m["xyz_m"]
        thermal_result=thermal(x)
        verified=mechanical(x,thermal_result["temperature_k"],0)
        heat_error=float(np.max(np.abs(thermal_result["free_residual_w"])))
        force_error=verified["balance"]["max_free_component_n"]
        history.append((force_error,heat_error))
        if verified["converged"] and heat_error<=thermal_tolerance_w:
            converged=True
            break
    return {"xyz_m":x,"thermal":thermal_result,"mechanical":verified,
            "converged":converged,"coupling_residual_history":tuple(history),
            "assembly":assembly,"promotion":0,
            "surface_cage":cage,"shell_terms":terms,"friction_terms":friction,
            "finite_refinement":refinement,
            "chart_xyz_m":tuple(x[m] for m in assembly["chart_to_assembly"]),
            "chart_temperature_k":tuple(thermal_result["temperature_k"][m]
                                        for m in assembly["chart_to_assembly"])}


def physical_nodal_factors(node_count, *, hinge=None, stitch=None,
                           seam_conductance_w_per_k=None, thermal_scale_j_per_wk=0.,
                           cage=None, friction=None, applied_n=None, heat_w=None,
                           candidates=None, process_cost_j=0.,thermal_step=None):
    """Compile existing physical response owners on their exact local supports.

    Thermal Dirichlet functional and dead-load potential are numerical
    design-surrogate terms, not the stored-energy selection objective or
    a certificate of equilibrium. Signed unary terms are shifted by their
    exact finite minimum; retain the offset for objective readback.
    """
    from .shell_energy import HingeBending
    factors=[]
    offset=Fraction(0)
    def add(name,nodes,fn):
        factors.append(NodalFactor(name,tuple(map(int,nodes)),fn))
    if not np.isfinite(thermal_scale_j_per_wk) or thermal_scale_j_per_wk<0:
        raise ValueError("invalid thermal objective scale")
    if hinge is not None:
        for i,((a,b,u,v),k,phase) in enumerate(zip(hinge.hinges,hinge.stiffness_j,hinge.rest_phase)):
            ids=tuple(sorted(set(hinge.faces[[a,b]].ravel())))
            index={j:t for t,j in enumerate(ids)}
            faces=np.array([[index[j] for j in row] for row in hinge.faces[[a,b]]])
            local=HingeBending(faces,((0,1,index[u],index[v]),),np.array([k]),np.array([phase]))
            def hinge_cost(z,h=local):
                try:
                    return h.response(z[:,:3])[0]
                except (ValueError,np.linalg.LinAlgError):
                    return None
            add(f"hinge:{i}",ids,hinge_cost)
    from .consistent_physics import ConsistentSeam
    if isinstance(stitch,ConsistentSeam):
        if seam_conductance_w_per_k is not None or stitch.jump.shape[1]!=node_count:
            raise ValueError("inconsistent finite seam ownership")
        for i,(row,length) in enumerate(zip(stitch.jump,stitch.length_m)):
            ids=tuple(map(int,row.indices))
            if not ids:
                continue
            w=row.data.copy()
            k=stitch.stiffness_n_per_m2*length
            h=stitch.conductance_w_per_mk*length
            add(f"consistent_seam:{i}",ids,lambda z,w=w,k=k,h=h:
                float(.5*k*np.sum((w@z[:,:3])**2)+.5*thermal_scale_j_per_wk*h*(w@(z[:,3]-z[0,3]))**2))
    elif stitch is not None:
        for i,((a,b),k) in enumerate(zip(stitch.pairs,stitch.stiffness_n_per_m)):
            add(f"stitch:{i}",(a,b),lambda z,k=k:float(.5*k*np.sum((z[0,:3]-z[1,:3])**2)))
        if seam_conductance_w_per_k is not None:
            sk=np.broadcast_to(np.asarray(seam_conductance_w_per_k,dtype=float),(len(stitch.pairs),))
            if not np.isfinite(sk).all() or np.any(sk<0):
                raise ValueError("invalid seam heat factor")
            for i,((a,b),k) in enumerate(zip(stitch.pairs,sk)):
                add(f"seam_heat:{i}",(a,b),lambda z,k=k:float(.5*thermal_scale_j_per_wk*k*(z[0,3]-z[1,3])**2))
    elif seam_conductance_w_per_k is not None:
        raise ValueError("thermal seam factors require actual paired incidence")
    if thermal_step is not None:
        cap=np.asarray(thermal_step["capacity_j_per_k"],dtype=float)
        old=np.asarray(thermal_step["previous_temperature_k"],dtype=float)
        dt=float(thermal_step["dt_s"])
        if (cap.shape!=(node_count,) or old.shape!=cap.shape or not np.isfinite(cap).all()
                or not np.isfinite(old).all() or np.any(cap<=0) or np.any(old<=0)
                or not np.isfinite(dt) or dt<=0):
            raise ValueError("invalid finite thermal storage state")
        for i,(c,t) in enumerate(zip(cap,old)):
            add(f"storage:{i}",(i,),lambda z,c=c,t=t:
                float(.5*thermal_scale_j_per_wk*c/dt*(z[0,3]-t)**2))
    if cage is not None:
        if cage.node_count!=node_count:
            raise ValueError("contact factor carrier mismatch")
        for i,(row,rhs) in enumerate(zip(cage.matrix,cage.offset)):
            if hasattr(row,'tocsr'):
                row=row.tocsr()
                ids=tuple(sorted(set(row.indices//3)))
                w=np.zeros((len(ids),3))
                lookup={v:j for j,v in enumerate(ids)}
                for col,value in zip(row.indices,row.data):
                    w[lookup[col//3],col%3]=value
            else:
                r=row.reshape(node_count,3)
                ids=tuple(np.flatnonzero(np.any(r!=0,axis=1)))
                w=r[list(ids)].copy()
            add(f"contact:{i}",ids,lambda z,w=w,h=rhs:
                0 if np.sum(w*z[:,:3])>=h-cage.numerical_slack_m else None)
    from .friction_history import TangentialReturn
    if isinstance(friction,TangentialReturn):
        if len(friction.origins)!=node_count:
            raise ValueError('friction factor carrier mismatch')
        for i in range(node_count):
            add(f'slip:{i}',(i,),lambda z,i=i:friction.unary_cost(i,z[0,:3]))
    elif friction is not None:
        if len(friction.reference_xyz)!=node_count:
            raise ValueError("friction factor carrier mismatch")
        for i,(x,n,cap) in enumerate(zip(friction.reference_xyz,friction.normals,friction.capacity_n)):
            def slip(z,x=x,n=n,cap=cap):
                d=z[0,:3]-x
                t=d-n*(n@d)
                return float(cap*(np.sqrt(t@t+friction.smoothing_m**2)-friction.smoothing_m))
            add(f"slip:{i}",(i,),slip)
    if applied_n is not None or heat_w is not None:
        if candidates is None or len(candidates)!=node_count:
            raise ValueError("signed potential needs actual finite candidate family")
        load=np.zeros((node_count,3)) if applied_n is None else np.asarray(applied_n,dtype=float)
        heat=np.zeros(node_count) if heat_w is None else np.asarray(heat_w,dtype=float)
        if load.shape!=(node_count,3) or heat.shape!=(node_count,) or not np.isfinite(load).all() or not np.isfinite(heat).all():
            raise ValueError("invalid potential source")
        for i,(f,q) in enumerate(zip(load,heat)):
            def signed(z,f=f,q=q):
                return Fraction.from_float(float(-f@z[0,:3]-thermal_scale_j_per_wk*q*z[0,3]))
            minimum=min(signed(np.asarray([z])) for z in candidates[i])
            offset+=minimum
            add(f"source:{i}",(i,),lambda z,fn=signed,m=minimum:fn(z)-m)
    if not np.isfinite(process_cost_j) or process_cost_j<0:
        raise ValueError("invalid fixed process cost")
    if process_cost_j:
        add("process:fixed",(0,),lambda z:float(process_cost_j))
    return tuple(factors),offset


def freeze_nodal_costs(uv,faces,candidates,laws,conductance,factors,*,max_trials,
                       thermal_scale_j_per_wk,face_rest_uv=None):
    """Evaluate each local state exactly once, before publishing any bound.

    Freeze callback results (including refusal), and obtain actual local
    minima. This is bounded by factor support, not the global Cartesian
    product. A negative callback value is refused, even if it would never
    be selected by the first relaxed solution.
    """
    uv=np.asarray(uv,dtype=float)
    faces=np.asarray(faces)
    choices=tuple(np.array(a,dtype=float,copy=True) for a in candidates)
    n=len(uv)
    if (uv.shape!=(n,2) or not np.isfinite(uv).all() or len(choices)!=n
            or faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "iu"
            or not len(faces) or faces.min()<0 or faces.max()>=n
            or set(faces.ravel())!=set(range(n))
            or len(laws)!=len(faces) or len(conductance)!=len(faces)
            or not np.isfinite(thermal_scale_j_per_wk) or thermal_scale_j_per_wk<0):
        raise ValueError("invalid frozen finite domain")
    if any(a.ndim!=2 or a.shape[1]!=4 or not len(a) or not np.isfinite(a).all()
           or np.any(a[:,3]<=0) or len(np.unique(a,axis=0))!=len(a) for a in choices):
        raise ValueError("frozen finite states must be unique, finite and positive K")
    if any(not np.isfinite(k) or k<=0 for k in conductance):
        raise ValueError("invalid sheet conductance")
    rest=uv[faces] if face_rest_uv is None else np.asarray(face_rest_uv,dtype=float)
    if rest.shape!=(len(faces),3,2) or not np.isfinite(rest).all():
        raise ValueError("invalid per-face rest geometry")
    for a in choices:
        a.setflags(write=False)
    trials=0
    def tick():
        nonlocal trials
        if trials>=max_trials:
            raise SeparatorBudgetExceeded("factor table budget exceeded")
        trials+=1
    face_tables=[]
    infeasible=False
    for i,face in enumerate(faces):
        table={}
        for indexes in product(*(range(len(choices[v])) for v in face)):
            tick()
            z=np.array([choices[v][j] for v,j in zip(face,indexes)])
            table[indexes]=_face_design_cost(rest[i],z,laws[i],conductance[i],thermal_scale_j_per_wk)
        infeasible |= all(v is None for v in table.values())
        face_tables.append(table)
    frozen=[]
    minima={}
    for f in factors:
        if (not f.name or not callable(f.evaluate) or not f.nodes
                or len(set(f.nodes))!=len(f.nodes)
                or any(type(v) is not int or not 0<=v<n for v in f.nodes)):
            raise ValueError("invalid frozen factor support")
        table={}
        for indexes in product(*(range(len(choices[v])) for v in f.nodes)):
            tick()
            z=np.array([choices[v][j] for v,j in zip(f.nodes,indexes)])
            key=tuple(z.ravel())
            value=f.evaluate(z.copy())
            if value is not None:
                value=Fraction(value)
                if value<0:
                    raise ValueError("negative local factor cost invalidates relaxation")
            table[key]=value
        available=[v for v in table.values() if v is not None]
        if not available:
            infeasible=True
        else:
            minima[f.name]=min(available)
        frozen.append(NodalFactor(f.name,f.nodes,lambda z,t=table:t[tuple(z.ravel())]))
    return choices,tuple(face_tables),tuple(frozen),minima,trials,infeasible


def refine_nodal_design(uv,faces,candidates,laws,conductance,*,extra_factors=(),
                        objective_offset=Fraction(0),initial_active=(),max_rounds=32,
                        max_trials=100000,**policy):
    """Whole relaxed solve -> reopen exact omitted-factor debt -> refine.

    All face factors are retained. Replace omitted frozen factors by
    their actual local minima and remove their hard guards; this enlarges
    the feasible family and lower-bounds the full finite objective.
    Each full-feasible reopened state is an upper bound. At least one
    omitted factor is restored per nonterminal round. Budget exhaustion
    retains only previously established bounds and full-feasible states.
    No claim about a continuous domain, physical equilibrium, or a
    different whole-garment manufacturing objective.
    """
    factors=tuple(extra_factors)
    by_name={f.name:f for f in factors}
    active=set(initial_active)
    if (len(by_name)!=len(factors) or not active.issubset(by_name)
            or type(max_rounds) is not int or max_rounds<1
            or type(max_trials) is not int or max_trials<1):
        raise ValueError("invalid factor refinement policy")
    offset=Fraction(objective_offset)
    lower=None
    upper=None
    incumbent=None
    history=[]
    try:
        candidates,face_tables,factors,minima,trials,infeasible=freeze_nodal_costs(
            uv,faces,candidates,laws,conductance,factors,max_trials=max_trials,
            thermal_scale_j_per_wk=policy['thermal_scale_j_per_wk'],
            face_rest_uv=policy.get('face_rest_uv'))
    except SeparatorBudgetExceeded:
        return {'status':'table_budget','lower':None,'upper':None,'incumbent':None,
                'history':(),'trials':max_trials,'promotion':0}
    if infeasible:
        return {'status':'infeasible','lower':None,'upper':None,'incumbent':None,
                'history':(),'trials':trials,'promotion':0}
    reason="round_budget"
    for _ in range(max_rounds):
        if trials>=max_trials:
            reason='trial_budget'
            break
        try:
            out=compile_nodal_design(uv,faces,candidates,laws,conductance,
                extra_factors=tuple(f for f in factors if f.name in active),
                max_trials=max_trials-trials,_face_cost_tables=face_tables,**policy)
        except SeparatorBudgetExceeded:
            trials=max_trials
            reason="trial_budget"
            break
        if out is None:
            reason="infeasible"
            if incumbent is not None:
                raise ValueError("inconsistent finite relaxation: feasible incumbent but empty relaxation")
            return {"status":reason,"lower":None,"upper":None,"incumbent":None,
                    "history":tuple(history),"trials":trials,"promotion":0}
        trials+=out["trials"]
        lb=out["objective"]+offset+sum((minima[f.name] for f in factors if f.name not in active),Fraction(0))
        if lower is not None and lb<lower:
            raise ValueError("nonmonotone finite factor lower bound")
        lower=lb
        debt=[]
        rejected=[]
        for f in factors:
            if f.name in active:
                continue
            v=f.evaluate(out["state"][list(f.nodes)].copy())
            if v is None:
                rejected.append(f.name)
            else:
                q=Fraction(v)
                if q<0:
                    raise ValueError("negative omitted factor invalidates relaxation")
                debt.append((q-minima[f.name],f.name))
        if not rejected:
            full=lb+sum((q for q,_ in debt),Fraction(0))
            if upper is None or full<upper:
                upper=full
                incumbent={**out,"objective":full,"relaxed_objective":lb,
                           "full_factor_names":tuple(by_name)}
        history.append({"active":tuple(sorted(active)),"lower":lower,"upper":upper,
                        "refused":tuple(rejected),"debt":tuple(debt)})
        if upper is not None and lower==upper:
            reason="exact_finite_optimum"
            break
        if upper is not None and lower>upper:
            raise ValueError("lower bound exceeds feasible incumbent")
        if rejected:
            active.add(min(rejected))
        elif debt:
            active.add(max(debt)[1])
        else:
            raise ValueError("unresolved objective without omitted factors")
        if trials>=max_trials:
            reason="trial_budget"
            break
    return {"status":reason,"lower":lower,"upper":upper,"incumbent":incumbent,
            "history":tuple(history),"trials":trials,"promotion":0}

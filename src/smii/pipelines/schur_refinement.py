"""Nested square-root separators and residual-bounded warm correction.

The reduced operator is explicitly sparse between levels, with bounded
local dense projection work. Full original measurement gates remain outside.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
from .regional_schur import RegionalSchur, _SchurState


def projected_columns(factor, columns, *, max_entries):
    """Materialize only selected projected columns, charging local fill."""
    ids=np.asarray(columns)
    if (ids.ndim!=1 or ids.dtype.kind not in "iu" or len(np.unique(ids))!=len(ids) or np.any(ids<0)
            or np.any(ids>=len(factor.separator)) or type(max_entries) is not int or max_entries<1):
        raise ValueError('invalid projected separator budget or columns')
    B=factor.As[:,ids].tocsr(); m,n=B.shape
    covered=np.zeros(m,dtype=bool); specs=[]; work=0
    for _,rows,Q,_,_ in factor.blocks:
        covered[rows]=True; local=B[rows]; active=np.unique(local.indices)
        work+=len(rows)*len(active)
        if work>max_entries: raise ValueError('separator projected fill budget exceeded')
        specs.append((rows,Q,local,active))
    other=np.flatnonzero(~covered); rest=B[other].tocoo(); work+=rest.nnz
    if work>max_entries: raise ValueError('separator projected fill budget exceeded')
    rr=[other[rest.row]]; cc=[rest.col]; vv=[rest.data]
    for rows,Q,local,active in specs:
        if not len(active): continue
        X=local[:,active].toarray(); X-=Q@(Q.T@X)
        i,j=np.nonzero(X); rr.append(rows[i]); cc.append(active[j]); vv.append(X[i,j])
    C=sparse.csr_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(m,n))
    if not np.isfinite(C.data).all(): raise ValueError('nonfinite projected separator')
    return C,work


def nested_separator(factor,rhs,levels,*,initial,max_iterations,max_block_dofs,max_qr_entries,max_projected_entries,previous=None,compact_rows=False,compress_panels=False):
    """Eliminate each nested level on its actual reduced row support.

    Levels label original columns; -1 denotes the retained separator.
    Each new ownership is restricted to surviving original columns.
    """
    F=factor; b=np.asarray(rhs,dtype=float); indices=np.arange(F.A.shape[1]); chain=[]
    retained_factors={}; old_factors=getattr(previous,"nested_factors",{})
    reused=[F.reused_blocks]; rebuilt=[F.refactored_blocks]
    sizes=[F.A.shape[1],len(F.separator)]; qr=F.qr_entries; projected=0
    row_sizes=[F.A.shape[0]]; nonzeros=[F.A.nnz]
    initial_ids=F.separator.copy(); initial=np.zeros(len(initial_ids)) if initial is None else np.asarray(initial,dtype=float)
    if (b.shape!=(F.A.shape[0],) or not np.isfinite(b).all()
            or initial.shape!=(len(initial_ids),) or not np.isfinite(initial).all()
            or any(type(n) is not int or n<1 for n in (max_iterations,max_block_dofs,max_qr_entries,max_projected_entries))
            or qr>max_qr_entries or type(compact_rows) is not bool
            or type(compress_panels) is not bool or (compress_panels and not compact_rows)):
        raise ValueError('invalid nested Schur RHS or budget')
    for labels in levels:
        labels=np.asarray(labels)
        if labels.shape!=(factor.A.shape[1],) or labels.dtype.kind!='i' or np.any(labels<-1):
            raise ValueError('invalid nested separator ownership')
        if not len(F.separator): break
        retained_indices=indices[F.separator]; owners=labels[retained_indices]
        if np.all(owners==-1): continue
        indices=retained_indices
        if projected>=max_projected_entries or qr>=max_qr_entries:
            raise ValueError('nested Schur aggregate budget exceeded')
        chain.append((F,b))
        if compact_rows:
            from .compact_schur import complementary_system
            B,b,cost=complementary_system(F,b,max_entries=max_projected_entries-projected,
                                          compress_panels=compress_panels)
        else:
            B,cost=projected_columns(F,np.arange(len(F.separator)),max_entries=max_projected_entries-projected)
            b=F.project(b)
        projected+=cost; row_sizes.append(B.shape[0]); nonzeros.append(B.nnz)
        key=tuple(map(int,indices)); old=old_factors.get(key)
        if old is not None and not np.array_equal(old.owners,owners): old=None
        F=RegionalSchur(B,owners,max_block_dofs=max_block_dofs,max_qr_entries=max_qr_entries-qr,previous=old)
        retained_factors[key]=F; reused.append(F.reused_blocks); rebuilt.append(F.refactored_blocks)
        qr+=F.qr_entries; sizes.append(len(F.separator))
    if chain:
        retained=indices[F.separator]
        start=initial[np.searchsorted(initial_ids,retained)]
    else: start=initial
    state=F.solve_separator(b,max_iterations=max_iterations,initial_separator=start)
    iterations=state.iterations
    for parent,old_rhs in reversed(chain):
        x,_=state.full_readback()
        state=_SchurState(parent,old_rhs,x,iterations)
    state.refinement={'mode':'nested' if chain else 'full','separator_sizes':sizes,
                      'projected_entries':projected,'total_qr_entries':qr,
                      'reused_by_level':reused,'refactored_by_level':rebuilt,
                      'compact_rows':compact_rows,'compress_panels':compress_panels,'row_sizes':row_sizes,'nonzeros_by_level':nonzeros}
    state.nested_factors=retained_factors
    return state


def metric_residual(state,scale,D,ridge):
    """Original unscaled ridge-LS error diagnostic, not anatomy uncertainty."""
    F=state.factor; x=state.read(np.arange(F.A.shape[1])); r=F.A@x-state.rhs
    g=scale*(F.A.T@r); denom=D*ridge
    bound=np.linalg.norm(g)/denom if np.isfinite(denom) and denom>0 else np.inf
    return float(bound) if np.isfinite(bound) else np.inf,g


def bounded_correction(factor,rhs,initial,scale,D,ridge,tolerance,*,max_active,max_iterations,max_projected_entries):
    """Try a 3-adic growing subset; accept only with the FULL residual bound.

    Numerical f64 check under caller's positive ridge premise; no certified
    interval arithmetic. Returning None requests the ordinary coupled solve.
    """
    if (not np.isfinite([D,ridge,tolerance]).all() or min(D,ridge,tolerance)<=0
            or type(max_active) is not int or max_active<1
            or type(max_iterations) is not int or max_iterations<1
            or type(max_projected_entries) is not int or max_projected_entries<1):
        raise ValueError('invalid bounded separator correction policy')
    initial=np.asarray(initial,dtype=float); scale=np.asarray(scale,dtype=float)
    if (initial.shape!=(len(factor.separator),) or scale.shape!=(factor.A.shape[1],)
            or not np.isfinite(initial).all() or not np.isfinite(scale).all() or np.any(scale<=0)):
        raise ValueError('invalid bounded separator coordinates')
    state=_SchurState(factor,rhs,initial,0); bound,_=metric_residual(state,scale,D,ridge)
    if bound<=tolerance:
        state.refinement={'mode':'bounded','active_dofs':0,'metric_bound_m':bound,'projected_entries':0}
        return state
    residual=factor.project(rhs-factor.As@initial)
    gradient=np.abs(factor.As.T@residual)
    if not np.isfinite(gradient).all(): return None
    order=np.argsort(-gradient,kind='stable'); limit=min(max_active,len(order)); size=min(3,limit); work=0; iterations=0
    while size:
        active=np.sort(order[:size])
        if work>=max_projected_entries or iterations>=max_iterations: break
        try:
            B,cost=projected_columns(factor,active,max_entries=max_projected_entries-work)
        except ValueError as exc:
            if 'fill budget' not in str(exc): raise
            break
        work+=cost
        out=lsqr(B,residual,atol=1e-13,btol=1e-13,iter_lim=max_iterations-iterations)
        iterations+=out[2]; s=initial.copy(); s[active]+=out[0]
        if np.isfinite(s).all():
            state=_SchurState(factor,rhs,s,iterations); bound,_=metric_residual(state,scale,D,ridge)
            if bound<=tolerance:
                state.refinement={'mode':'bounded','active_dofs':size,'metric_bound_m':bound,'projected_entries':work}
                return state
        if size==limit: break
        size=min(limit,3*size)
    return None

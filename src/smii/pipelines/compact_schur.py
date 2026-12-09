"""Complementary-row square-root reduction on existing regional QR blocks.

Retain the entire minimized residual, including rows with no separator
coefficients. Temporary Householder transforms of the existing thin Q
avoid materializing a complete orthogonal basis or altering readback.
"""
import numpy as np
from scipy import sparse
from scipy.linalg.lapack import dgeqrf, dormqr


def complementary_system(factor, rhs, *, max_entries, compress_panels=False):
    """Return compact separator matrix, transformed RHS and charged entries.

    Each disjoint m-by-n interior removes n residual coordinates. Optional
    second QR of tall separator panels retains their constant residual norm
    in one coefficient-free row. No rank assumption for this second QR.
    Charge local reflector/panel storage estimates before transformation;
    not a bound on LAPACK workspace, process RSS or floating roundoff.
    """
    b = np.asarray(rhs, dtype=float)
    m, k = factor.As.shape
    if (b.shape != (m,) or not np.isfinite(b).all()
            or type(max_entries) is not int or max_entries < 1
            or type(compress_panels) is not bool):
        raise ValueError('invalid complementary separator RHS or budget')
    covered = np.zeros(m, dtype=bool); specs = []; work = 0
    for cols, rows, Q, _, As in factor.blocks:
        covered[rows] = True
        active = np.unique(As.indices)
        # The square block has no complementary rows. No transform needed.
        if len(rows) == len(cols):
            continue
        work += len(rows)*(len(cols)+2*(len(active)+1))+len(cols)
        tail_rows = len(rows)-len(cols)
        if compress_panels and tail_rows > len(active):
            # Charge second factor, RHS and triangular output as well.
            work += tail_rows*(len(active)+2)+len(active)**2+len(active)
        if work > max_entries:
            raise ValueError('separator complementary fill budget exceeded')
        specs.append((rows, Q, As, active))
    other = np.flatnonzero(~covered); rest = factor.As[other].tocoo()
    work += rest.nnz+len(other)
    if work > max_entries:
        raise ValueError('separator complementary fill budget exceeded')
    rr = [rest.row]; cc = [rest.col]; vv = [rest.data]; values = [b[other]]
    offset = len(other); constant = 0.
    for rows, Q, As, active in specs:
        # Re-factor the thin orthonormal basis, not the original ill-
        # conditioned interior. Its span is unchanged in real arithmetic.
        raw, tau, _, info = dgeqrf(np.array(Q, order='F', copy=True), overwrite_a=1)
        if info != 0 or not np.isfinite(raw).all() or not np.isfinite(tau).all():
            raise ValueError('complementary Householder factor unresolved')
        panel = np.empty((len(rows), len(active)+1), order='F')
        panel[:, :-1] = As[:, active].toarray(); panel[:, -1] = b[rows]
        _, workspace, info = dormqr('L', 'T', raw, tau, panel, lwork=-1)
        if info != 0 or not np.isfinite(workspace[0]) or workspace[0] < 1:
            raise ValueError('complementary Householder workspace unresolved')
        transformed, _, info = dormqr('L', 'T', raw, tau, panel,
                                     lwork=int(workspace[0]), overwrite_c=1)
        if info != 0 or not np.isfinite(transformed).all():
            raise ValueError('complementary Householder application unresolved')
        tail = transformed[Q.shape[1]:]
        C,d = tail[:, :-1],tail[:, -1]
        if compress_panels and len(C)>len(active):
            n = len(active)
            if n:
                raw, tau, _, info = dgeqrf(np.array(C, order='F', copy=True), overwrite_a=1)
                if info != 0 or not np.isfinite(raw).all() or not np.isfinite(tau).all():
                    raise ValueError('separator panel QR unresolved')
                column = np.array(d[:,None], order='F', copy=True)
                _, workspace, info = dormqr('L', 'T', raw, tau, column, lwork=-1)
                if info != 0 or not np.isfinite(workspace[0]) or workspace[0] < 1:
                    raise ValueError('separator panel workspace unresolved')
                z, _, info = dormqr('L', 'T', raw, tau, column,
                                    lwork=int(workspace[0]), overwrite_c=1)
                if info != 0 or not np.isfinite(z).all():
                    raise ValueError('separator panel transform unresolved')
                C,d = np.triu(raw[:n]),z[:n,0]
                discarded = z[n:,0]
            else:
                discarded=d; C=C[:0]; d=d[:0]
            constant = np.hypot(constant, np.linalg.norm(discarded))
        i,j = np.nonzero(C)
        rr.append(offset+i); cc.append(active[j]); vv.append(C[i,j])
        values.append(d.copy()); offset += len(d)
    if constant != 0.:
        if not np.isfinite(constant):
            raise ValueError('nonfinite constant residual')
        values.append(np.array([constant])); offset += 1
    expected = m-(factor.A.shape[1]-k)
    if (offset>expected if compress_panels else offset!=expected):
        raise ValueError('complementary separator row accounting mismatch')
    B = sparse.csr_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(offset,k))
    return B, np.concatenate(values), work

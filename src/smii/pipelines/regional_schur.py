"""Square-root Schur elimination of fixed regional least-squares factors.

Retain one shared separator, eliminate independent interiors by thin QR,
apply the reduced operator without forming a dense Schur matrix. Factors
are reusable only for the identical fixed operator; new RHS gets new state.
"""
import numpy as np
from scipy import sparse
from scipy.linalg import solve_triangular
from scipy.sparse.linalg import LinearOperator, lsqr


class RegionalSchur:
    def __init__(self, A, owners, *, max_block_dofs, max_qr_entries):
        self.A = sparse.csr_matrix(A, dtype=float, copy=True)
        self.A.sum_duplicates(); self.A.eliminate_zeros()
        m, k = self.A.shape
        owners = np.asarray(owners)
        if (not m or not k or owners.shape != (k,) or owners.dtype.kind != 'i'
                or np.any(owners < -1) or not np.isfinite(self.A.data).all()
                or any(type(n) is not int or n < 1 for n in (max_block_dofs, max_qr_entries))):
            raise ValueError('invalid regional Schur operator or budget')
        self.separator = np.flatnonzero(owners == -1)
        self.As = self.A[:, self.separator].tocsr()
        csc = self.A.tocsc(); row_owner = np.full(m, -1, dtype=int)
        specs = []; entries = 0
        for group, label in enumerate(np.unique(owners[owners >= 0])):
            cols = np.flatnonzero(owners == label)
            rows = np.unique(np.concatenate([csc.indices[csc.indptr[j]:csc.indptr[j+1]] for j in cols]))
            if np.any(row_owner[rows] >= 0):
                raise ValueError('Schur row crosses distinct interiors; retain shared support')
            row_owner[rows] = group
            n = len(cols); entries += 2*len(rows)*n+n*n
            if n > max_block_dofs or entries > max_qr_entries:
                raise ValueError('regional Schur local QR budget exceeded')
            if len(rows) < n:
                raise ValueError('regional Schur interior rank unresolved')
            specs.append((cols, rows))
        self.blocks = []; self.block_for_col = np.full(k, -1, dtype=int)
        self.local_col = np.full(k, -1, dtype=int)
        self.local_col[self.separator] = np.arange(len(self.separator))
        for g, (cols, rows) in enumerate(specs):
            Q, R = np.linalg.qr(self.A[rows][:, cols].toarray(), mode='reduced')
            s = np.linalg.svd(R, compute_uv=False)
            if not np.isfinite(s).all() or s[-1] <= 1e-12*s[0]:
                raise ValueError('regional Schur interior rank unresolved')
            self.blocks.append((cols, rows, Q, R, self.As[rows]))
            self.block_for_col[cols] = g; self.local_col[cols] = np.arange(len(cols))
        self.qr_entries = entries
        self.operator = LinearOperator((m, len(self.separator)), dtype=float,
            matvec=lambda x: self.project(self.As@x), rmatvec=lambda y: self.As.T@self.project(y))

    def project(self, y):
        """Orthogonal residual projection, retaining separator-only rows."""
        out = np.asarray(y, dtype=float).reshape(-1).copy()
        if out.shape != (self.A.shape[0],):
            raise ValueError('invalid regional Schur row vector')
        for _, rows, Q, _, _ in self.blocks:
            out[rows] -= Q@(Q.T@out[rows])
        return out

    def solve_separator(self, rhs, *, max_iterations):
        rhs = np.asarray(rhs, dtype=float)
        if (rhs.shape != (self.A.shape[0],) or not np.isfinite(rhs).all()
                or type(max_iterations) is not int or max_iterations < 1):
            raise ValueError('invalid regional Schur RHS or iteration budget')
        if len(self.separator):
            out = lsqr(self.operator, self.project(rhs), atol=1e-13, btol=1e-13, iter_lim=max_iterations)
            if out[1] not in (0,1,2,4,5) or not np.isfinite(out[0]).all():
                raise ValueError('regional Schur separator solve unresolved')
            x, it = out[0], out[2]
        else:
            x, it = np.empty(0), 0
        return _SchurState(self, rhs, x, it)


class _SchurState:
    def __init__(self, factor, rhs, separator, iterations):
        self.factor = factor; self.rhs = rhs.copy(); self.separator = separator.copy()
        self.rhs.setflags(write=False); self.separator.setflags(write=False)
        self.iterations = iterations; self._cache = {}

    @property
    def reopened_blocks(self):
        return len(self._cache)

    def read(self, columns):
        """Reopen only requested interior blocks, for this immutable RHS."""
        F = self.factor; ids = np.asarray(columns)
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or np.any(ids < 0) or np.any(ids >= F.A.shape[1]):
            raise ValueError('invalid regional Schur readback columns')
        x = np.empty(len(ids))
        for g in np.unique(F.block_for_col[ids]):
            mask = F.block_for_col[ids] == g; local = F.local_col[ids[mask]]
            if g == -1:
                x[mask] = self.separator[local]; continue
            if g not in self._cache:
                _, rows, Q, R, As = F.blocks[g]
                value = solve_triangular(R, Q.T@(self.rhs[rows]-As@self.separator))
                if not np.isfinite(value).all():
                    raise ValueError('regional Schur interior readback unresolved')
                self._cache[g] = value
            x[mask] = self._cache[g][local]
        return x

    def full_readback(self):
        """Check original full stationarity, not only reduced equations."""
        F = self.factor; x = self.read(np.arange(F.A.shape[1]))
        fitted = F.A@x; residual = fitted-self.rhs
        scale = np.linalg.norm(F.A.data)*(np.linalg.norm(fitted)+np.linalg.norm(self.rhs))
        stationarity = np.linalg.norm(F.A.T@residual)
        if not np.isfinite([scale,stationarity]).all() or stationarity > 1e-10*scale:
            raise ValueError('regional Schur original stationarity unresolved')
        return x, float(stationarity/scale if scale else 0.)

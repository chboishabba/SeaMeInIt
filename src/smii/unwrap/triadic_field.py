"""Exact finite 3x3 refinement of an equal-area sampled field.

The tree is a codec for material/field data, not a planar isometry. Costs
are exact rational numbers on the declared integer sample grid.
"""
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Cell:
    address: tuple[int, ...]
    row: int
    col: int
    size: int
    mean: Fraction
    sse: Fraction
    max_residual: Fraction


@dataclass(frozen=True)
class Fit:
    size: int
    leaves: tuple[Cell, ...]
    objective: Fraction

    def decode(self):
        grid = [[None] * self.size for _ in range(self.size)]
        for cell in self.leaves:
            for r in range(cell.row, cell.row + cell.size):
                for c in range(cell.col, cell.col + cell.size):
                    if grid[r][c] is not None:
                        raise ValueError("overlapping triadic cells")
                    grid[r][c] = cell.mean
        if any(x is None for row in grid for x in row):
            raise ValueError("incomplete triadic cover")
        return grid


def fit_triadic(values, penalty, *, max_residual=None):
    """Minimize SSE + penalty * leaves over every pruning of this finite tree.

    Each leaf is represented by its exact mean, all samples have equal
    positive area. A residual cap restricts leaf admissibility. All nine
    children are retained on a split, so there are no uncovered cells.
    No inference of continuous extrema or general coupled seam optimality.
    """
    n = len(values)
    if n < 1 or n > 243 or any(len(row) != n for row in values):
        raise ValueError("expected square grid with size 3**depth <= 243")
    k = n
    while k > 1 and k % 3 == 0:
        k //= 3
    if k != 1:
        raise ValueError("grid side must be a power of three")
    if any(type(x) is not int for row in values for x in row):
        raise ValueError("exact integer field codes required")
    penalty = Fraction(penalty)
    cap = None if max_residual is None else Fraction(max_residual)
    if penalty < 0 or (cap is not None and cap < 0):
        raise ValueError("nonnegative penalty and residual cap required")

    def solve(r, c, size, address):
        xs = [values[i][j] for i in range(r,r+size) for j in range(c,c+size)]
        mean = Fraction(sum(xs),len(xs))
        sse = sum(x*x for x in xs) - len(xs)*mean*mean
        residual = max(abs(min(xs)-mean),abs(max(xs)-mean))
        cell = Cell(address,r,c,size,mean,sse,residual)
        coarse = (sse+penalty,(cell,)) if cap is None or residual <= cap else None
        if size == 1:
            return coarse
        child = size//3
        branches = [
            solve(r+i*child,c+j*child,child,address+(3*i+j,))
            for i in range(3) for j in range(3)
        ]
        fine = (sum(cost for cost,_ in branches),
                tuple(cell for _,leaves in branches for cell in leaves))
        # Coarse on a tie: deterministic lowest-cardinality at this node.
        return coarse if coarse is not None and coarse[0] <= fine[0] else fine

    objective, leaves = solve(0,0,n,())
    return Fit(n,leaves,objective)


def reopen_residual(values, fit):
    """Return the exact discarded fine field, not just a residual norm."""
    coarse = fit.decode()
    return [[Fraction(x)-coarse[r][c] for c,x in enumerate(row)]
            for r,row in enumerate(values)]

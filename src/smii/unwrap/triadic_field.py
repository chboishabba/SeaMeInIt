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


@dataclass(frozen=True)
class InterfaceOption:
    # Boundary state and required child states are discrete producer codes.
    # Local cost includes every cross-child term charged at this node.
    state: str
    cost: Fraction
    payload: object
    child_states: tuple[str, ...] = ()


@dataclass(frozen=True)
class InterfacePlan:
    address: tuple[int, ...]
    option: InterfaceOption
    children: tuple["InterfacePlan", ...]
    total: Fraction


def solve_interface_tree(options, *, root_state=None):
    """Exact finite min-plus elimination over a declared nine-child tree.

    For each coarse cell retain a table indexed by its boundary state.
    A split requires ALL nine child states and a supplied local coupling
    cost. A missing state is infeasible, not zero. A terminal option is a
    complete feasible coarse realization on that cell. This solves only
    the enumerated family; all nonlocal interactions must be retained in
    the separator states or charged at an ancestor by the producer.
    """
    options = {tuple(k):tuple(v) for k,v in options.items()}
    if () not in options or any(any(type(i) is not int or not 0 <= i < 9 for i in k)
                                 or (k and k[:-1] not in options) for k in options):
        raise ValueError("invalid rooted nonary option tree")
    tables = {}
    for addr in sorted(options,key=lambda k:(-len(k),k)):
        table = {}
        for opt in options[addr]:
            if (not isinstance(opt, InterfaceOption) or not isinstance(opt.state,str)
                    or not opt.state or type(opt.cost) not in (int,Fraction)
                    or opt.cost < 0 or len(opt.child_states) not in (0,9)
                    or any(not isinstance(s,str) or not s for s in opt.child_states)):
                raise ValueError("invalid interface option")
            child_plans = ()
            if opt.child_states:
                if any(addr+(i,) not in tables for i in range(9)):
                    raise ValueError("split lacks nine child domains")
                child_plans = tuple(tables[addr+(i,)].get(s)
                                    for i,s in enumerate(opt.child_states))
                if any(p is None for p in child_plans):
                    continue
            cost = Fraction(opt.cost) + sum((p.total for p in child_plans),Fraction(0))
            plan = InterfacePlan(addr,opt,child_plans,cost)
            old = table.get(opt.state)
            if old is None or cost < old.total:
                table[opt.state] = plan
        tables[addr] = table
    if root_state is not None:
        return tables[()].get(root_state)
    return min(tables[()].values(),key=lambda p:(p.total,p.option.state),default=None)

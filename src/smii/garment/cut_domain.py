"""Actual cut-corner domains for the existing ROM relief and chart solvers.

A cut is not merely removal of a face adjacency. Preserve the oriented
half-edge pair and source face/corner identities, including nonseparating cuts.
"""
from __future__ import annotations

from collections import defaultdict, Counter
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Iterable

import numpy as np

from .rom_relief import ReliefRoute, open_mesh_along_route

Edge = tuple[int, int]


def edge(a, b):
    return tuple(sorted((int(a), int(b))))


def incidence(faces):
    result = defaultdict(list)
    for i, face in enumerate(faces):
        for k in range(3):
            a, b = int(face[k]), int(face[(k + 1) % 3])
            result[edge(a, b)].append((i, k, a, b))
    return result


def components(nodes, links):
    remaining = set(nodes)
    result = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        group = [start]
        for v in group:
            for w in sorted(links.get(v, ())):
                if w in remaining:
                    remaining.remove(w)
                    group.append(w)
        result.append(tuple(sorted(group)))
    return result


def _oriented_manifold(faces):
    inc = incidence(faces)
    if any(len(rows) > 2 or (len(rows) == 2 and rows[0][2:] != rows[1][2:][::-1])
           for rows in inc.values()):
        return False
    # Each vertex link is one path (boundary) or one cycle (interior).
    links = defaultdict(lambda: defaultdict(set))
    counts = defaultdict(Counter)
    for a, b, c in faces.tolist():
        for v, x, y in ((a,b,c),(b,c,a),(c,a,b)):
            links[v][x].add(y)
            links[v][y].add(x)
            counts[v][edge(x,y)] += 1
    for v, graph in links.items():
        degrees = [len(xs) for xs in graph.values()]
        if (any(n != 1 for n in counts[v].values())
                or any(d not in (1,2) for d in degrees)
                or degrees.count(1) not in (0,2)
                or len(components(graph, graph)) != 1):
            return False
    return True


def _boundary_cycles(inc):
    next_vertex = {}
    incoming = Counter()
    for rows in inc.values():
        if len(rows) == 1:
            _, _, a, b = rows[0]
            if a in next_vertex:
                raise ValueError("branched directed boundary")
            next_vertex[a] = b
            incoming[b] += 1
    if set(next_vertex) != set(incoming) or any(n != 1 for n in incoming.values()):
        raise ValueError("open or branched boundary")
    remaining = set(next_vertex)
    cycles = []
    while remaining:
        start = min(remaining)
        cycle = []
        v = start
        while v in remaining:
            remaining.remove(v)
            cycle.append(v)
            v = next_vertex[v]
        if v != start or len(cycle) < 3:
            raise ValueError("boundary is not a simple cycle")
        cycles.append(tuple(cycle))
    return tuple(cycles)


@dataclass(frozen=True)
class CutChart:
    source_face_ids: tuple[int, ...]
    source_vertex_ids: np.ndarray
    vertices: np.ndarray
    faces: np.ndarray
    boundary_cycles: tuple[tuple[int, ...], ...]
    euler: int
    manifold: bool

    @property
    def is_disk(self):
        return self.manifold and self.euler == 1 and len(self.boundary_cycles) == 1


@dataclass(frozen=True)
class CutDomain:
    charts: tuple[CutChart, ...]
    # Each pair is (chart id, ordered local endpoint a, endpoint b, source face id).
    seam_pairs: dict[Edge, tuple[tuple[int, int, int, int], tuple[int, int, int, int]]]


def materialize_cut_domain(vertices, faces, cuts: Iterable[Edge]) -> CutDomain:
    xyz = np.asarray(vertices, dtype=float)
    tri = np.asarray(faces)
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all()
            or tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in "iu"
            or not len(tri) or np.any(tri < 0) or np.any(tri >= len(xyz))
            or any(len(set(row)) != 3 for row in tri.tolist())
            or len({tuple(sorted(row)) for row in tri.tolist()}) != len(tri)):
        raise ValueError("invalid source triangle incidence")
    tri = tri.astype(np.int64, copy=False)
    cut = {edge(a,b) for a,b in cuts}
    inc = incidence(tri)
    if not _oriented_manifold(tri):
        raise ValueError("source is not an oriented triangle manifold")
    if not cut.issubset(inc):
        raise ValueError("cut outside source one-skeleton")
    # Existing openings are not paired seams.
    internal = {e for e in cut if len(inc[e]) == 2}
    opened, remapped, source = open_mesh_along_route(
        xyz, tri, ReliefRoute((), tuple(sorted(internal)), 0.0)
    )
    if not np.array_equal(source[remapped], tri):
        raise ValueError("cut lost source corner identity")
    graph = defaultdict(set)
    for e, rows in inc.items():
        if e not in internal and len(rows) == 2:
            a, b = rows[0][0], rows[1][0]
            graph[a].add(b)
            graph[b].add(a)
    charts = []
    local_corner = {}
    for cid, ids in enumerate(components(range(len(tri)), graph)):
        unique, inverse = np.unique(remapped[list(ids)], return_inverse=True)
        local_faces = inverse.reshape(-1,3)
        local_inc = incidence(local_faces)
        valid = _oriented_manifold(local_faces)
        loops = _boundary_cycles(local_inc) if valid else ()
        chi = len(unique) - len(local_inc) + len(ids)
        for i, fid in enumerate(ids):
            for k in range(3):
                local_corner[fid,k] = (cid, int(local_faces[i,k]))
        charts.append(CutChart(ids, source[unique], opened[unique], local_faces, loops, chi, valid))
    pairs = {}
    for e in sorted(internal):
        sides = []
        for f,k,a,b in inc[e]:
            c, x = local_corner[f,k]
            _, y = local_corner[f,(k+1)%3]
            chart = charts[c]
            if tuple(chart.source_vertex_ids[[x,y]]) != (a,b):
                raise ValueError("seam source incidence mismatch")
            if not any((x,y) in zip(loop, loop[1:]+loop[:1]) for loop in chart.boundary_cycles):
                raise ValueError("cut half-edge not materialized as boundary")
            sides.append((c,x,y,f))
        if sides[0][:3] == sides[1][:3] or (
            sides[0][0] == sides[1][0] and sides[0][1:3] == sides[1][1:3][::-1]
        ):
            raise ValueError("collapsed parallel cut edges require explicit half-edge backend")
        pairs[e] = tuple(sides)
    return CutDomain(tuple(charts), pairs)


def exact_cut_family(internal_edges, *, max_edges=12):
    """Full variable-cardinality oracle on a bounded WHOLE domain.

    This exponential reference is not the full-body production search.
    Larger domains must supply coarse BT369/cut-tree candidates and refine
    them; no claim of exhaustion beyond the explicit family.
    """
    edges = tuple(sorted({edge(a,b) for a,b in internal_edges}))
    if len(edges) > max_edges:
        raise ValueError("exact cut enumeration budget exceeded")
    for k in range(len(edges)+1):
        yield from combinations(edges,k)


def _select_cut_domain(vertices, faces, candidates, forbidden_edges, evaluate, score_of, *,
                       evaluate_bounded=None,score_ceiling_j=None):
    """Choose among actual materialized candidates, not topology scores alone.

    The caller supplies conservative prohibited FOOTPRINT edges over admitted
    histories and a physical/chart evaluator. None is an infeasible candidate.
    This returns only the best evaluated member, never fabrication authority.
    """
    forbidden = {edge(a,b) for a,b in forbidden_edges}
    evaluated = []
    best = None
    for candidate in candidates:
        cut = tuple(sorted({edge(a,b) for a,b in candidate}))
        if forbidden.intersection(cut):
            evaluated.append((cut, None, "prohibited_footprint"))
            continue
        try:
            domain = materialize_cut_domain(vertices, faces, cut)
        except ValueError as exc:
            evaluated.append((cut, None, str(exc)))
            continue
        if not all(chart.is_disk for chart in domain.charts):
            evaluated.append((cut, None, "not_disk_chart"))
            continue
        if evaluate_bounded is None:
            payload=evaluate(domain)
        else:
            from .joint_metric import ObjectiveBoundPruned
            ceiling=score_ceiling_j if best is None else min(best[0][0],score_ceiling_j if score_ceiling_j is not None else best[0][0])
            try:
                payload=evaluate_bounded(domain,ceiling)
            except ObjectiveBoundPruned as exc:
                evaluated.append((cut,None,str(exc)))
                continue
        if payload is None:
            evaluated.append((cut, None, "evaluation_refused"))
            continue
        score = score_of(payload)
        if not np.isfinite(score) or score < 0:
            raise ValueError("invalid evaluated objective")
        evaluated.append((cut, float(score), "evaluated"))
        key = (float(score), cut)
        if best is None or key < best[0]:
            best = (key, domain, payload)
    return best, evaluated


def select_cut_domain(vertices, faces, candidates, forbidden_edges,
                      evaluate: Callable[[CutDomain], float | None]):
    """Legacy scalar evaluator: preserve the existing selected-pair API."""
    best, compared = _select_cut_domain(
        vertices, faces, candidates, forbidden_edges, evaluate, lambda x: x)
    return (None if best is None else best[:2]), compared


def select_cut_domain_result(vertices, faces, candidates, forbidden_edges, evaluate, *,
                             evaluate_bounded=None,score_ceiling_j=None):
    """Keep the actual winning evaluation, rather than re-solving it later.

    A repeated callback may produce another chart/material state with the
    same scalar objective. The selected payload is part of the result.
    """
    return _select_cut_domain(vertices, faces, candidates, forbidden_edges,
                              evaluate, lambda x: x["score_j"],evaluate_bounded=evaluate_bounded,
                              score_ceiling_j=score_ceiling_j)


def geometry_cut_family(vertices,faces,edge_cost,forbidden_edges=(),*,max_candidates=64,
                        coarse_fractions=(0.,.125,.25,.5,1.),max_trials=256):
    """Whole-carrier dual forest seeds, followed by bounded seam removal.

    Retain expensive-to-cut edges first; forbidden internal edges are
    mandatory glue, never cut. For each coarse retained forest fraction
    materialize and check disks. Restore compatible additional edges in
    cost order. No fixed chart count, and no global optimality assertion.
    """
    xyz=np.asarray(vertices,dtype=float)
    tri=np.asarray(faces)
    if (type(max_candidates) is not int or max_candidates<1 or not coarse_fractions
            or type(max_trials) is not int or max_trials<1
            or any(not np.isfinite(q) or not 0<=q<=1 for q in coarse_fractions)):
        raise ValueError("invalid geometry cut budget")
    # Validate original carrier rather than rely on the graph alone.
    if (xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all()
            or tri.ndim!=2 or tri.shape[1]!=3 or tri.dtype.kind not in "iu"
            or not len(tri) or tri.min()<0 or tri.max()>=len(xyz)
            or not _oriented_manifold(tri)):
        raise ValueError("invalid source carrier")
    inc=incidence(tri)
    internal={e for e,rows in inc.items() if len(rows)==2}
    forbidden={edge(a,b) for a,b in forbidden_edges}
    if not forbidden.issubset(inc):
        raise ValueError("forbidden edge outside source")
    mandatory=internal&forbidden
    allowed=internal-mandatory
    costs={e:float(edge_cost[e]) for e in allowed}
    if any(not np.isfinite(v) or v<0 for v in costs.values()):
        raise ValueError("invalid source edge cut cost")
    ranking=sorted(allowed,key=lambda e:(-costs[e],e))
    seen=set()
    out=[]
    trials=0
    def consider(cut):
        nonlocal trials
        key=tuple(sorted(cut))
        if key in out:
            return True
        if key in seen or len(out)>=max_candidates or trials>=max_trials:
            return False
        seen.add(key)
        trials+=1
        try:
            d=materialize_cut_domain(xyz,tri,key)
        except ValueError:
            return False
        if not all(c.is_disk for c in d.charts):
            return False
        out.append(key)
        return True
    consider(())
    parent=list(range(len(tri)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def glue(e):
        a,b=(root(row[0]) for row in inc[e])
        if a==b:
            return False
        parent[max(a,b)]=min(a,b)
        return True
    for e in mandatory:
        glue(e)
    forest=[e for e in ranking if glue(e)]
    for q in sorted(set(coarse_fractions),reverse=True):
        cut=allowed-set(forest[:int(np.ceil(q*len(forest)))])
        if not consider(cut) and tuple(sorted(cut)) not in out:
            continue
        # Actual disk validation on every reverse move, not a graph proxy.
        for e in ranking:
            if len(out)>=max_candidates or trials>=max_trials:
                break
            if e in cut and consider(cut-{e}):
                cut=cut-{e}
    return tuple(out)

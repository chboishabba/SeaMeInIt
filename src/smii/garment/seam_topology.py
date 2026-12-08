"""Global seam topology and edge classification for full-suit garment construction."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .pattern_model import BoundaryKind, GarmentRegion, PatternChart, SeamConnection, SeamSide

Edge = tuple[int, int]


def _normalize_edge(u: int, v: int) -> Edge:
    return (u, v) if u < v else (v, u)


class SeamTopologyExtractor:
    """Classifies mesh edges into interior, seam cuts, and intentional openings."""

    def __init__(self, allowance_mm: float = 10.0, default_seam_type: str = "overlock") -> None:
        self.allowance_mm = allowance_mm
        self.default_seam_type = default_seam_type

    def extract_seams(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        regions: Sequence[GarmentRegion],
    ) -> tuple[tuple[SeamConnection, ...], dict[str, BoundaryKind]]:
        """Extract all seam connections and boundary classifications across regions."""
        tri_faces = np.asarray(faces, dtype=np.int64)

        # Map each face ID to its region ID
        face_to_region: dict[int, str] = {}
        for region in regions:
            for fid in region.source_face_ids:
                face_to_region[int(fid)] = region.region_id

        # Index every edge across all faces: edge -> list of (face_id, region_id)
        edge_incidents: dict[Edge, list[tuple[int, str]]] = {}
        for fid, face in enumerate(tri_faces):
            r_id = face_to_region.get(fid, "")
            v0, v1, v2 = int(face[0]), int(face[1]), int(face[2])
            for e in (_normalize_edge(v0, v1), _normalize_edge(v1, v2), _normalize_edge(v2, v0)):
                edge_incidents.setdefault(e, []).append((fid, r_id))

        # Group seam edges by region pair
        pair_to_edges: dict[tuple[str, str], list[Edge]] = {}
        boundary_kinds: dict[str, BoundaryKind] = {}

        for edge, incidents in edge_incidents.items():
            if len(incidents) == 1:
                # Genuine boundary / opening edge of the mesh
                r_id = incidents[0][1]
                b_name = f"opening_{r_id}_{edge[0]}_{edge[1]}"
                boundary_kinds[b_name] = BoundaryKind.OPENING
            elif len(incidents) == 2:
                r1, r2 = incidents[0][1], incidents[1][1]
                if r1 != r2:
                    # Seam edge between two distinct regions
                    pair = (r1, r2) if r1 < r2 else (r2, r1)
                    pair_to_edges.setdefault(pair, []).append(edge)

        # Build SeamConnection for each region pair with shared seam edges
        seams: list[SeamConnection] = []
        for (r1, r2), edge_list in sorted(pair_to_edges.items()):
            seam_id = f"seam_{r1}_{r2}"
            boundary_kinds[seam_id] = BoundaryKind.SEAM

            # Unique ordered vertices in this seam
            seam_verts_set: set[int] = set()
            for u, v in edge_list:
                seam_verts_set.add(u)
                seam_verts_set.add(v)
            seam_verts = tuple(sorted(seam_verts_set))

            # Encode edge IDs as flat tuple of alternating vertices
            flat_edge_ids: list[int] = []
            for u, v in edge_list:
                flat_edge_ids.extend([u, v])

            left_side = SeamSide(
                chart_id=r1,
                source_edge_ids=tuple(flat_edge_ids),
                boundary_vertex_ids=seam_verts,
                reversed=False,
            )
            right_side = SeamSide(
                chart_id=r2,
                source_edge_ids=tuple(flat_edge_ids),
                boundary_vertex_ids=seam_verts,
                reversed=True,
            )

            seams.append(
                SeamConnection(
                    seam_id=seam_id,
                    left=left_side,
                    right=right_side,
                    allowance_mm=self.allowance_mm,
                    seam_type=self.default_seam_type,
                )
            )

        return tuple(seams), boundary_kinds

    @staticmethod
    def compute_3d_seam_lengths(
        vertices: np.ndarray,
        seam: SeamConnection,
    ) -> tuple[float, float, float]:
        """Compute 3D arc-length for left and right seam sides, and relative mismatch E_seam."""
        verts = np.asarray(vertices, dtype=np.float64)

        def _side_len(side: SeamSide) -> float:
            total = 0.0
            edges = side.source_edge_ids
            for i in range(0, len(edges) - 1, 2):
                u, v = edges[i], edges[i + 1]
                total += float(np.linalg.norm(verts[u] - verts[v]))
            return total

        l_left = _side_len(seam.left)
        l_right = _side_len(seam.right)
        max_l = max(l_left, l_right, 1e-12)
        e_seam = abs(l_left - l_right) / max_l
        return l_left, l_right, e_seam

    @staticmethod
    def compute_uv_seam_error(
        seam: SeamConnection,
        left_chart: PatternChart,
        right_chart: PatternChart,
    ) -> float:
        """Compute relative length mismatch E_seam in 2D flattened fabrication coordinates (mm)."""

        def _uv_length(side: SeamSide, chart: PatternChart) -> float:
            edges = side.source_edge_ids
            if not edges or len(edges)%2 or side.chart_id != chart.chart_id:
                return float("inf")
            directed = {(int(a),int(b)) for loop in chart.boundary_loops
                        for a,b in zip(loop,np.roll(loop,-1))}
            local = side.local_half_edges
            if local:
                if len(local) != len(edges) or min(local)<0 or max(local)>=len(chart.uv_mm):
                    return float("inf")
                pairs = list(zip(local[::2],local[1::2]))
                if any(pair not in directed for pair in pairs):
                    return float("inf")
                if tuple(int(chart.source_vertex_ids[i]) for i in local) != edges:
                    return float("inf")
            else:
                # Legacy source-only lookup must be unique on the boundary.
                # A nonseparating cut may have two valid local sides with
                # identical source IDs; neither may silently replace the other.
                lookup = {}
                for a,b in directed:
                    key = _normalize_edge(int(chart.source_vertex_ids[a]),int(chart.source_vertex_ids[b]))
                    lookup.setdefault(key,[]).append((a,b))
                pairs = []
                for u,v in zip(edges[::2],edges[1::2]):
                    matches = lookup.get(_normalize_edge(u,v),[])
                    if len(matches)!=1:
                        return float("inf")
                    pairs.append(matches[0])
            lengths = [float(np.linalg.norm(chart.uv_mm[a]-chart.uv_mm[b])) for a,b in pairs]
            if not np.isfinite(lengths).all() or min(lengths)<=0:
                return float("inf")
            return sum(lengths)

        l_left = _uv_length(seam.left, left_chart)
        l_right = _uv_length(seam.right, right_chart)
        if not np.isfinite([l_left,l_right]).all():
            return float("inf")
        max_l = max(l_left, l_right, 1e-12)
        return abs(l_left - l_right) / max_l


__all__ = [
    "Edge",
    "SeamTopologyExtractor",
]


def ordered_cut_seams(domain,chart_ids,*,allowance_mm,seam_type):
    """Trace paired directed local boundary edges, stopping at junctions.

    Continuation must agree on BOTH local sides, not merely source vertex
    labels. A same-chart slit is allowed. A closed trace with swapped
    side identity is refused rather than silently twisted.
    """
    if len(chart_ids)!=len(domain.charts) or len(set(chart_ids))!=len(chart_ids):
        raise ValueError("invalid chart identities")
    if not np.isfinite(allowance_mm) or allowance_mm<0:
        raise ValueError("invalid seam allowance")
    graph={}
    records={}
    def ends(l,r):
        return ((l[0],l[1]),(r[0],r[2])),((l[0],l[2]),(r[0],r[1]))
    def key(p):
        return tuple(sorted(p))
    for e,pair in sorted(domain.seam_pairs.items()):
        if len(pair)!=2:
            raise ValueError("unpaired seam edge")
        l,r=pair
        for cid,a,b,fid in pair:
            c=domain.charts[cid]
            if (fid not in c.source_face_ids
                    or not any((a,b) in zip(loop,loop[1:]+loop[:1]) for loop in c.boundary_cycles)):
                raise ValueError("seam side is not an oriented cut boundary")
        x=tuple(int(domain.charts[l[0]].source_vertex_ids[i]) for i in l[1:3])
        y=tuple(int(domain.charts[r[0]].source_vertex_ids[i]) for i in r[1:3])
        if x!=y[::-1] or set(x)!=set(e):
            raise ValueError("paired seam source orientation mismatch")
        start,end=ends(l,r)
        if key(start)==key(end):
            raise ValueError("collapsed paired seam edge")
        records[e]=(l,r)
        for endpoint in (start,end):
            graph.setdefault(key(endpoint),[]).append(e)
    remaining=set(records)
    seams=[]
    def make_side(rows,rev):
        cid=rows[0][0]
        if any(a[0]!=cid for a in rows) or any(a[2]!=b[1] for a,b in zip(rows,rows[1:])):
            raise ValueError("noncontiguous seam side")
        local=tuple(v for row in rows for v in row[1:3])
        source=tuple(int(domain.charts[cid].source_vertex_ids[v]) for v in local)
        path=tuple(int(domain.charts[cid].source_vertex_ids[v]) for v in
                   [rows[0][1]]+[row[2] for row in rows])
        return SeamSide(chart_ids[cid],source,path,rev,local)
    while remaining:
        # Prefer a real endpoint/junction, otherwise start a closed loop.
        endpoint_candidates=sorted((p,e) for p,es in graph.items() if len(es)!=2
                                   for e in es if e in remaining)
        if endpoint_candidates:
            start_key,e=endpoint_candidates[0]
        else:
            e=min(remaining)
            start_key=key(ends(*records[e])[0])
        l,r=records[e]
        if key(ends(l,r)[0])!=start_key:
            l,r=r,l
        start,current=ends(l,r)
        left=[l]
        right=[r]
        remaining.remove(e)
        while len(graph[key(current)])==2:
            candidates=[v for v in graph[key(current)] if v in remaining]
            if not candidates:
                if key(current)==key(start) and current!=start:
                    raise ValueError("closed seam swaps local sides")
                break
            e=candidates[0]
            a,b=records[e]
            if ends(a,b)[0]!=current:
                a,b=b,a
            if ends(a,b)[0]!=current:
                # Local orientation cannot be continued; keep two explicit
                # chains rather than silently reverse a half-edge.
                break
            _,current=ends(a,b)
            left.append(a)
            right.append(b)
            remaining.remove(e)
        i=len(seams)
        seams.append(SeamConnection(f"chain_{i}",make_side(left,False),
            make_side(right[::-1],True),float(allowance_mm),seam_type))
    return tuple(seams)

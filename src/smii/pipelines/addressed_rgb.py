"""Bounded-error calibrated RGB triangulation of persistent material points."""
from dataclasses import dataclass
import numpy as np
from .addressed_capture import PinholeVisibility, _same, _stencil
from .addressed_scan import ScanObservation, fit_addressed_scan


def _check_point(point, vis, pixel, error, depths):
    p = vis.R @ point + vis.t
    if not np.isfinite(p).all() or not depths[0] <= p[2] <= depths[1]:
        raise ValueError('point outside declared depth domain')
    px = np.diag(vis.K)[:2]*p[:2]/p[2]+vis.K[:2,2]
    residual = float(np.linalg.norm(px-pixel))
    if not np.isfinite(residual) or residual > error or np.any(px<0) or np.any(px>=vis.size):
        raise ValueError('point outside measured pixel envelope')
    return residual


def triangulate_point(views, pixels, errors, depth_bounds, *, max_radius_m, rank_threshold=1e-10):
    """Numerical outer ellipsoid for fixed calibrated pinhole observations.

    Views are validated PinholeVisibility instances. Every admissible point
    obeys its supplied camera-z interval and pixel L2 error. No probabilistic
    or interval-arithmetic guarantee; camera/correspondence error must be paid
    by the caller's observation bounds. Refuse if the LS centre is infeasible.
    """
    views=tuple(views)
    p,e,d=(np.asarray(a,dtype=float) for a in (pixels,errors,depth_bounds))
    m=len(views)
    if (not 2<=m<=64 or p.shape!=(m,2) or e.shape!=(m,) or d.shape!=(m,2)
            or not all(np.isfinite(a).all() for a in (p,e,d)) or np.any(e<=0)
            or np.any(d[:,0]<=0) or np.any(d[:,1]<d[:,0])
            or not np.isfinite(max_radius_m) or max_radius_m<=0
            or not 0<rank_threshold<1):
        raise ValueError('invalid triangulation domain')
    origin=-views[0].R.T@views[0].t
    rows, rhs=[],[]
    for v,px,err,domain in zip(views,p,e,d):
        if np.any(px<0) or np.any(px>=v.size):
            raise ValueError('measured pixel outside image')
        # z * (project(X)-px) = L * (R X + t).
        L=np.column_stack((np.diag(np.diag(v.K)[:2]), v.K[:2,2]-px))
        weight=err*domain[1]
        if not np.isfinite(weight) or weight<=0:
            raise ValueError('invalid scaled pixel budget')
        rows.append((L@v.R)/weight)
        rhs.append((-L@(v.R@origin+v.t))/weight)
    A,y=np.vstack(rows),np.concatenate(rhs)
    if not np.isfinite(A).all() or not np.isfinite(y).all():
        raise ValueError('nonfinite triangulation system')
    U,s,Vt=np.linalg.svd(A,full_matrices=False)
    if s[-1]<=rank_threshold*s[0]:
        raise ValueError('unresolved triangulation rank')
    local=Vt.T@((U.T@y)/s); point=origin+local
    residual=float(np.linalg.norm(A@local-y))
    # Each normalized 2-row block has norm <=1. Orthogonal LS residual
    # implies ||A(X-centre)||<=sqrt(m-residual^2). Use the looser sqrt(m)
    # to avoid cancellation near the feasibility boundary.
    axes=np.sqrt(m)/s
    radius=float(axes[-1])
    if not np.isfinite(radius) or radius>max_radius_m:
        raise ValueError('triangulation uncertainty exceeds metric budget')
    pixel_residuals=np.array([_check_point(point,v,px,err,z)
                             for v,px,err,z in zip(views,p,e,d)])
    return {'point_m':point,'radius_m':radius,'principal_radii_m':axes,
            'principal_directions':Vt.T,'normalized_residual':residual,
            'pixel_residuals':pixel_residuals}


@dataclass(frozen=True)
class UVRGBView:
    capture_id: str
    camera: object
    parts: np.ndarray
    uv: np.ndarray
    pixels: np.ndarray
    pixel_error_px: np.ndarray
    depth_bounds_m: np.ndarray
    reference_pixel_tolerance: float


@dataclass(frozen=True)
class UVRGBGroup:
    group_id: str
    views: tuple[UVRGBView, ...]


def fit_uv_rgb_scan(reference_vertices, faces, atlas, training, holdout, *,
                    max_checks, max_point_radius_m, **fit_policy):
    """Triangulate independent same-pose groups, fit existing addressed scan.

    Within a group rows must identify the same material stencil in each
    camera. Holdout is disjoint by capture IDs, not statistical proof.
    Original pixel/depth constraints and visibility are rechecked after fit.
    """
    train,test=tuple(training),tuple(holdout); groups=train+test
    if (not train or not test or type(max_checks) is not int or max_checks<1
            or len(reference_vertices)!=atlas.vertex_count or not np.array_equal(faces,atlas.faces)):
        raise ValueError('invalid RGB fit carrier or policy')
    ids=[g.group_id for g in groups]; captures=[v.capture_id for g in groups for v in g.views]
    if (any(not isinstance(i,str) or not i.strip() for i in ids+captures)
            or len(set(ids))!=len(ids) or len(set(captures))!=len(captures)):
        raise ValueError('distinct group and independent capture identities required')
    cost=0; max_uv=max(len(g[0]) for g in atlas.groups.values())
    for g in groups:
        if not 2<=len(g.views)<=64:
            raise ValueError('each group needs multiple views')
        n=len(g.views[0].parts)
        if not 0<n<=4096:
            raise ValueError('invalid RGB point roster')
        for v in g.views:
            if (np.shape(v.parts)!=(n,) or np.asarray(v.parts).dtype.kind not in 'iu'
                    or np.shape(v.uv)!=(n,2) or np.shape(v.pixels)!=(n,2)
                    or np.shape(v.pixel_error_px)!=(n,) or np.shape(v.depth_bounds_m)!=(n,2)):
                raise ValueError('mismatched RGB observation roster')
            cost+=n*(2*len(faces)+max_uv)
    if cost>max_checks:
        raise ValueError('RGB aggregate visibility budget exceeded')
    rows=[]; bound_records=[]; addresses_by_group=[]
    for g in groups:
        views=[PinholeVisibility(reference_vertices,faces,v.camera) for v in g.views]
        addresses=[]; points=[]; radii=[]; metrics=[]
        for i in range(len(g.views[0].parts)):
            resolved=[]
            for view,vis in zip(g.views,views):
                a=atlas.resolve(int(view.parts[i]),view.uv[i],max_checks=max_checks)
                vis.reopen(a,view.pixels[i],pixel_tolerance=view.reference_pixel_tolerance,max_checks=max_checks)
                resolved.append(a)
            # Exact equality of normalized floating stencils is intentional:
            # even a small UV discrepancy is not free metric information.
            first=_stencil(atlas.faces[resolved[0].face_id],resolved[0].barycentric)
            if any(not _same(first,_stencil(atlas.faces[a.face_id],a.barycentric),0.) for a in resolved[1:]):
                raise ValueError('RGB views do not share an identical material stencil')
            pixels=[v.pixels[i] for v in g.views]; errors=[v.pixel_error_px[i] for v in g.views]
            depths=[v.depth_bounds_m[i] for v in g.views]
            out=triangulate_point(views,pixels,errors,depths,max_radius_m=max_point_radius_m)
            addresses.append(resolved); points.append(out['point_m']); radii.append(out['radius_m']); metrics.append(out)
        rows.append(ScanObservation(g.group_id,np.array([a[0].face_id for a in addresses]),
                    np.array([a[0].barycentric for a in addresses]),np.asarray(points),np.asarray(radii)))
        addresses_by_group.append(addresses); bound_records.append(metrics)
    result=fit_addressed_scan(reference_vertices,faces,rows[:len(train)],rows[len(train):],**fit_policy)
    for g,addresses in zip(groups,addresses_by_group):
        for j,v in enumerate(g.views):
            vis=PinholeVisibility(result['vertices_m'],faces,v.camera)
            for i,aa in enumerate(addresses):
                a=aa[j]; point=a.barycentric@result['vertices_m'][atlas.faces[a.face_id]]
                _check_point(point,vis,v.pixels[i],v.pixel_error_px[i],v.depth_bounds_m[i])
                vis.reopen(a,v.pixels[i],pixel_tolerance=v.pixel_error_px[i],max_checks=max_checks)
    result.update(atlas_carrier_id=atlas.carrier_id,atlas_sha256=getattr(atlas,'atlas_sha256',None),
                  triangulation=bound_records,group_ids=ids,capture_ids=captures,visibility_checks=cost,
                  claim='conditional addressed RGB scan candidate; unobserved geometry remains prior; no authorization')
    return result

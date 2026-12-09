"""Observed material-address scan fitting; not a body authorization producer.

The reference is the actual supplied articulated model in the calibrated scan
frame. Unknown vertices remain at their reference positions and are explicitly
unobserved. No sphere, nearest anatomical match or template-only confidence.
"""
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
from ..meshing.material_geometry import triangles,frame,deformation_stretches


@dataclass(frozen=True)
class ScanObservation:
    capture_id: str
    face_ids: np.ndarray
    barycentric: np.ndarray
    points_m: np.ndarray
    error_m: np.ndarray


def _operator(row,faces,n):
    ids=np.asarray(row.face_ids)
    w=np.asarray(row.barycentric,dtype=float)
    p=np.asarray(row.points_m,dtype=float)
    e=np.asarray(row.error_m,dtype=float)
    if (not isinstance(row.capture_id,str) or not row.capture_id.strip()
            or ids.ndim!=1 or ids.dtype.kind not in "iu" or not len(ids)
            or ids.min()<0 or ids.max()>=len(faces)
            or w.shape!=(len(ids),3) or p.shape!=w.shape or e.shape!=(len(ids),)
            or not all(np.isfinite(a).all() for a in (w,p,e))
            or np.any(e<=0) or np.any(w<0) or np.any(w>1)
            or not np.allclose(w.sum(axis=1),1.,rtol=0,atol=1e-12)):
        raise ValueError("invalid addressed scan observations")
    A=sparse.csr_matrix((w.ravel(),(np.repeat(np.arange(len(ids)),3),faces[ids].ravel())),
                        shape=(len(ids),n))
    A.eliminate_zeros()
    return A,p,e


def fit_addressed_scan(reference_vertices,faces,training,holdout,*,provenance,
                       max_displacement_m,min_stretch,max_stretch,
                       ridge_weight,smooth_weight,max_iterations=1000):
    """Sparse fit of observed residuals, independent capture check.

    Minimize weighted squared addressed scan residual + explicit displacement
    and edge-difference penalties. Unobserved vertices are not free unknowns.
    Regularization is a prior, not an uncertainty certificate. No automatic
    anatomical correspondence, collision/rig or final BodyCarrier promotion.
    """
    v=np.asarray(reference_vertices,dtype=float)
    f=np.asarray(faces)
    t=triangles(v,f)
    if (not frame(t)[-1].all() or not isinstance(provenance,str) or not provenance.strip()
            or not np.isfinite([max_displacement_m,min_stretch,max_stretch,ridge_weight,smooth_weight]).all()
            or max_displacement_m<=0 or not 0<min_stretch<=1<=max_stretch
            or ridge_weight<=0 or smooth_weight<0 or type(max_iterations) is not int or max_iterations<1):
        raise ValueError("invalid addressed scan policy")
    train=tuple(training); test=tuple(holdout)
    if not train or not test or {r.capture_id for r in train}&{r.capture_id for r in test}:
        raise ValueError("independent scan capture required")
    def stack(rows):
        parts=[_operator(r,f,len(v)) for r in rows]
        return sparse.vstack([p[0] for p in parts],format="csr"),np.vstack([p[1] for p in parts]),np.concatenate([p[2] for p in parts])
    A,y,err=stack(train)
    B,z,eta=stack(test)
    observed=np.asarray(A.getnnz(axis=0)>0)
    validated=np.asarray(B.getnnz(axis=0)>0)
    if np.any(observed & ~validated):
        raise ValueError("held-out capture does not cover fitted vertex support")
    # Only measured support can move. Regularization on its actual
    # reference edges also anchors transitions to unobserved vertices.
    edges=np.unique(np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1),axis=0)
    L=sparse.csr_matrix((np.tile([1.,-1.],len(edges)),(np.repeat(np.arange(len(edges)),2),edges.ravel())),
                        shape=(len(edges),len(v)))
    D=sparse.vstack((A[:,observed].multiply(1/err[:,None]),
                     np.sqrt(ridge_weight)*sparse.eye(int(observed.sum())),
                     np.sqrt(smooth_weight)*L[:,observed]),format="csr")
    rhs=np.vstack(((y-A@v)/err[:,None],np.zeros((observed.sum()+len(edges),3))))
    delta=np.zeros_like(v)
    for i in range(3):
        sol=lsqr(D,rhs[:,i],atol=1e-12,btol=1e-12,iter_lim=max_iterations)
        if sol[1] not in (0,1,2,4,5):
            raise ValueError("addressed scan inverse did not converge")
        delta[observed,i]=sol[0]
    x=v+delta
    train_error=np.linalg.norm(A@x-y,axis=1)
    hold_error=np.linalg.norm(B@x-z,axis=1)
    stretch=deformation_stretches(v,x,f)
    if (not np.isfinite(x).all() or np.max(np.linalg.norm(delta,axis=1))>max_displacement_m
            or np.min(stretch)<min_stretch or np.max(stretch)>max_stretch):
        raise ValueError("fitted scan geometry outside declared envelope")
    if np.any(train_error>err) or np.any(hold_error>eta):
        raise ValueError("addressed scan residual exceeds measurement envelope")
    # Same incidence and calibrated frame: reject local normal reversal.
    n0=frame(t)[2]; n1=frame(triangles(x,f))[2]
    if np.any(np.einsum("ij,ij->i",n0,n1)<=0):
        raise ValueError("addressed scan face orientation reversed")
    return {"vertices_m":x,"faces":f.copy(),"observed_vertices":observed,
            "holdout_touched_vertices":validated,"displacement_m":delta,
            "unobserved_vertex_ids":np.flatnonzero(~observed),
            "training_error_m":train_error,"holdout_error_m":hold_error,
            "stretch":stretch,"provenance":provenance,
            "claim":"addressed scan candidate, unobserved geometry remains prior; no anatomical authorization",
            "promotion":0}


@dataclass(frozen=True)
class UVDepthCapture:
    """Measured part-UV pixels and camera-axis depth in one registered pose."""
    capture_id: str
    camera: object
    parts: np.ndarray
    uv: np.ndarray
    pixels: np.ndarray
    depths_m: np.ndarray
    error_m: np.ndarray
    pixel_tolerance: float


def fit_uv_depth_scan(reference_vertices, faces, atlas, training, holdout, *,
                      max_checks_per_capture, **fit_policy):
    """Resolve and validate measured UV-depth data through the existing fitter.

    All cameras must observe the same declared articulated reference carrier.
    Recheck reference visibility at the fitted geometry, including holdout.
    No detector inference, automatic registration, or body authorization.
    """
    from .addressed_capture import Address, PinholeVisibility, bind_depth_capture
    train, test = tuple(training), tuple(holdout)
    if (not train or not test
            or len({c.capture_id for c in train+test}) != len(train)+len(test)
            or type(max_checks_per_capture) is not int or max_checks_per_capture < 1):
        raise ValueError("unique independent capture identities and explicit budget required")
    def bind(c):
        # Charge both reference and fitted full-mesh checks, plus UV lookup.
        if len(c.parts)*(2*len(faces)+max(len(g[0]) for g in atlas.groups.values())) > max_checks_per_capture:
            raise ValueError("capture check budget exceeded across both visibility passes")
        vis = PinholeVisibility(reference_vertices, faces, c.camera)
        return ScanObservation(**bind_depth_capture(
            atlas, vis, c.capture_id, c.parts, c.uv, c.pixels,
            c.depths_m, c.error_m, pixel_tolerance=c.pixel_tolerance,
            max_checks=max_checks_per_capture))
    a, b = tuple(map(bind, train)), tuple(map(bind, test))
    result = fit_addressed_scan(reference_vertices, faces, a, b, **fit_policy)
    reopened = []
    for capture, row in zip(train+test, a+b):
        vis = PinholeVisibility(result["vertices_m"], result["faces"], capture.camera)
        residuals = []
        for fid, weights, pixel in zip(row.face_ids, row.barycentric, capture.pixels):
            px, _ = vis.reopen(Address(int(fid), weights), pixel,
                               pixel_tolerance=capture.pixel_tolerance,
                               max_checks=max_checks_per_capture)
            residuals.append(float(np.linalg.norm(px-pixel)))
        reopened.append({"capture_id": capture.capture_id, "count": len(residuals),
                         "max_fitted_reprojection_error_px": max(residuals)})
    result["atlas_carrier_id"] = atlas.carrier_id
    result["atlas_sha256"] = getattr(atlas, "atlas_sha256", None)
    result["atlas_unmapped_face_ids"] = getattr(atlas, "unmapped_face_ids", None)
    result["fitted_visibility"] = reopened
    result["claim"] = ("addressed UV-depth scan candidate with reference and fitted mesh "
                       "visibility checks; unobserved geometry remains prior; no authorization")
    return result

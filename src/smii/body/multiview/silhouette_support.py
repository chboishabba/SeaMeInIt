"""Fixed-frame affine surface support, allowing extremal addresses to change.

This observes the convex hull of an orthographic silhouette, not its full
boundary or concavities. Calibration and foreground provenance are external.
"""
import numpy as np


def _unit_axes(axes, dimension):
    a = np.asarray(axes, dtype=float)
    if (a.ndim != 2 or a.shape[1] != dimension or not 0 < len(a) <= 4096
            or not np.isfinite(a).all()
            or not np.allclose(np.linalg.norm(a, axis=1), 1., atol=1e-8, rtol=0)):
        raise ValueError('invalid unit support directions')
    return a


def support_observation(vertices, modes, axes, *, base_shape_radius):
    """Exact real-arithmetic pairwise remainder of max-affine support rows.

    Mesh vertices are in one calibrated neutral frame. Directions are in the
    image plane lifted into that frame. No visibility of individual points
    is assumed; the complete surface roster must be supplied. Each row is
    the mean of slopes of exact base maximizers (a subgradient).
    """
    x, b = (np.asarray(y, dtype=float) for y in (vertices, modes))
    a = _unit_axes(axes, 3)
    r = float(base_shape_radius)
    if (x.ndim != 2 or x.shape[1] != 3 or not len(x)
            or b.ndim != 3 or b.shape[:2] != x.shape or not b.shape[-1]
            or not np.isfinite(x).all() or not np.isfinite(b).all()
            or not np.isfinite(r) or r < 0):
        raise ValueError('invalid affine support domain')
    base, rows, errors, counts = [], [], [], []
    for u in a:
        values = x @ u
        slopes = np.einsum('c,vck->vk', u, b)
        top = np.max(values)
        gap = top-values
        ties = gap == 0
        row = slopes[ties].mean(axis=0)
        # E(h) = max_i [(a_i-row)h - gap_i] >= 0. Its exact maximum
        # over the ball is max_i [r ||a_i-row|| - gap_i].
        upper = r*np.linalg.norm(slopes-row, axis=1)-gap
        error = max(0., float(np.max(upper)))
        base.append(top); rows.append(row); errors.append(error)
        # An address excluded by this test cannot beat the base tie mean.
        counts.append(int(np.count_nonzero(upper >= 0)))
    base, rows, errors = map(np.asarray, (base, rows, errors))
    pair = float(np.linalg.norm(errors))
    if not all(np.isfinite(y).all() for y in (base, rows, errors, pair)):
        raise ValueError('nonfinite support envelope')
    return {'base_support': base, 'rows': rows, 'coordinate_remainder': errors,
            'pairwise_remainder': pair, 'possible_support_counts': np.asarray(counts)}


def mask_support(mask, axes):
    """Support of union of foreground pixel cells in pixel coordinates.

    Pixel centre coordinates are (column, row), with unit-square cells.
    A foreground mask touching the image boundary is rejected: the full
    silhouette may be clipped. This does not bound segmentation error.
    """
    m = np.asarray(mask)
    a = _unit_axes(axes, 2)
    if m.ndim != 2 or m.dtype != np.bool_ or min(m.shape) < 3 or not m.any():
        raise ValueError('expected nonempty boolean foreground mask')
    if m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any():
        raise ValueError('foreground touches image boundary')
    # A linear functional reaches its row maximum at the left or right
    # occupied cell. Retain O(height) row extrema, not every foreground pixel.
    y = np.flatnonzero(m.any(axis=1))
    left = m.argmax(axis=1)[y]
    right = (m.shape[1]-1-m[:, ::-1].argmax(axis=1))[y]
    return np.asarray([np.max(u[0]*(right if u[0]>=0 else left)+u[1]*y)
                       +.5*np.abs(u).sum() for u in a])


def addressed_surface_rows(modes, faces, face_ids, barycentric, axes):
    """Affine fixed-frame rows at actual triangle material addresses.

    Face roster must be the original ordered template connectivity; the
    caller establishes chart correspondence, visibility and calibration.
    """
    b = np.asarray(modes, dtype=float)
    f, ids = np.asarray(faces), np.asarray(face_ids)
    w = np.asarray(barycentric, dtype=float)
    a = _unit_axes(axes, 3)
    if (b.ndim != 3 or b.shape[1] != 3 or not len(b) or not b.shape[-1]
            or not np.isfinite(b).all() or f.ndim != 2 or f.shape[1] != 3
            or f.dtype.kind not in 'iu' or np.any(f<0) or np.any(f>=len(b))
            or ids.shape != (len(a),) or ids.dtype.kind not in 'iu'
            or np.any(ids<0) or np.any(ids>=len(f))
            or w.shape != (len(a),3) or not np.isfinite(w).all() or np.any(w<0)
            or not np.allclose(w.sum(axis=1),1.,rtol=0,atol=1e-8)):
        raise ValueError('invalid triangle material addresses')
    if np.any(np.diff(np.sort(f[ids],axis=1),axis=1)==0):
        raise ValueError('degenerate triangle address')
    # Normalize accepted rounding error, making the address affine.
    w = w/w.sum(axis=1,keepdims=True)
    return np.einsum('vc,vi,vick->vk', a, w, b[f[ids]])


def calibrated_mask_observation(vertices, modes, mask, plane, scale, shift, axes,
                                *, base_shape_radius, support_error):
    """Bind a measured mask to a fixed orthographic template-frame support.

    Pixel projection is scale * plane @ x + shift. support_error is an
    externally justified L2 residual radius in template units for EACH
    admissible candidate relative to this measured mask. It must cover
    segmentation, rasterization and any residual calibration errors.
    The base is required to fit that observation before ranking acquisitions.
    """
    p, t = np.asarray(plane, dtype=float), np.asarray(shift, dtype=float)
    a = _unit_axes(axes, 2)
    s, err = float(scale), float(support_error)
    if (p.shape != (2,3) or t.shape != (2,) or not np.isfinite(p).all()
            or not np.isfinite(t).all() or not np.isfinite([s,err]).all()
            or s <= 0 or err < 0 or not np.allclose(p@p.T,np.eye(2),rtol=0,atol=1e-8)):
        raise ValueError('invalid fixed orthographic mask calibration')
    result = support_observation(vertices, modes, a@p, base_shape_radius=base_shape_radius)
    measured = (mask_support(mask,a)-a@t)/s
    residual = float(np.linalg.norm(result['base_support']-measured))
    if not np.isfinite(residual) or residual > err:
        raise ValueError('base surface outside declared measured-mask tolerance')
    return {**result, 'measured_support': measured, 'base_residual': residual,
            'observation_radius': 2*err}


def segmentation_bounds(segmentation):
    """Uncalibrated mask bbox for stream quality, never a body certificate."""
    if segmentation is None:
        return None
    scores = np.asarray(segmentation)
    if (scores.ndim != 2 or min(scores.shape) < 3 or not np.isfinite(scores).all()
            or np.any(scores < 0) or np.any(scores > 1)):
        return None
    try:
        right, left, bottom, top = mask_support(scores >= .5, [[1,0],[-1,0],[0,1],[0,-1]])
    except ValueError:
        return None
    h,w = scores.shape
    return (np.array([-left,-top,right,bottom])+.5)/np.array([w,h,w,h])

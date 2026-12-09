"""Analytic observation remainder for a rooted affine-joint SO(3) skeleton.

All radii describe a ball around one declared linearization. This is the
ideal exponential-map skeleton, not an interval certificate for a provider.
"""
import numpy as np
from scipy.linalg import expm, expm_frechet


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def skeleton_capture(rest, modes, parents, angles, scales, shifts, ids, weights,
                     *, shape_radius, rotation_radius, scale_radius):
    """Return exact-model observation, Jacobian and uniform pairwise remainder.

    Rest joints are at the base beta. Modes are rest-joint derivatives.
    Rotations are axis-angle vectors (including root), one stack per view.
    Weights are square roots of confidence. Radii are global Euclidean
    distances from the base (not pairwise distances). Jacobian column order:
    beta, all nonroot rotations, all root rotations, scales, shifts.
    """
    rest, modes, angles, scales, shifts, weights = (
        np.asarray(a, dtype=float) for a in (rest, modes, angles, scales, shifts, weights))
    parents, ids = np.asarray(parents), np.asarray(ids)
    radii = np.asarray([shape_radius, rotation_radius, scale_radius], dtype=float)
    if (rest.ndim != 2 or rest.shape[1] != 3 or not len(rest)
            or modes.ndim != 3 or modes.shape[:2] != rest.shape or not modes.shape[2]
            or parents.shape != (len(rest),) or parents.dtype.kind not in 'iu'
            or parents[0] != -1 or any(not 0 <= p < i for i, p in enumerate(parents[1:], 1))
            or angles.ndim != 3 or angles.shape[1:] != rest.shape or not len(angles)
            or scales.shape != (len(angles),) or shifts.shape != (len(angles), 2)
            or ids.ndim != 1 or not len(ids) or ids.dtype.kind not in 'iu'
            or np.any(ids < 0) or np.any(ids >= len(rest))
            or weights.shape != (len(angles), len(ids)) or np.any(weights < 0)
            or radii.shape != (3,) or np.any(radii < 0)
            or not all(np.isfinite(a).all() for a in (rest, modes, angles, scales, shifts, weights, radii))):
        raise ValueError('invalid skeleton observation domain')
    views, joints, _ = angles.shape
    k = modes.shape[2]
    rb, rr, rs = radii
    paths = [()]
    for p in parents[1:]:
        paths.append(paths[p] + (int(p),))
    offsets = rest[1:] - rest[parents[1:]]
    basis = modes[1:] - modes[parents[1:]]
    bnorm = np.linalg.norm(basis, ord=2, axis=(1, 2))
    dnorm = np.linalg.norm(offsets, axis=1)
    # Each path of length l has sum of rotation increments <= sqrt(l)*rr.
    a = np.sqrt([len(p) for p in paths[1:]]) * rr
    delta = a * dnorm + bnorm * rb
    remainder = .5 * a**2 * dnorm + a * bnorm * rb
    # Accumulate edge bounds through the same parent chain as geometry.
    joint_delta = np.zeros(joints)
    joint_remainder = np.zeros(joints)
    for i, p in enumerate(parents[1:], 1):
        joint_delta[i] = joint_delta[p] + delta[i-1]
        joint_remainder[i] = joint_remainder[p] + remainder[i-1]
    endpoint = weights * (np.abs(scales[:, None]) * joint_remainder[ids]
                          + rs * joint_delta[ids])
    pair = 2 * np.linalg.norm(endpoint)
    obs = np.empty((views, len(ids), 2))
    jac = np.zeros((views, len(ids), 2, k + views * (3*joints+3)))
    for v in range(views):
        local = [expm(skew(w)) for w in angles[v]]
        deriv = [[expm_frechet(skew(w), skew(u), compute_expm=False)
                  for u in np.eye(3)] for w in angles[v]]
        rotation = np.empty((joints, 3, 3))
        rotation[0] = local[0]
        dr = np.zeros((joints, joints, 3, 3, 3))
        dr[0, 0] = deriv[0]
        pos = np.zeros((joints, 3))
        db = np.zeros((joints, 3, k))
        da = np.zeros((joints, 3, joints, 3))
        for i, p in enumerate(parents[1:], 1):
            pos[i] = pos[p] + rotation[p] @ offsets[i-1]
            db[i] = db[p] + rotation[p] @ basis[i-1]
            da[i] = da[p] + np.einsum('abij,j->iab', dr[p], offsets[i-1])
            rotation[i] = rotation[p] @ local[i]
            dr[i] = dr[p] @ local[i]
            dr[i, i] = rotation[p] @ np.asarray(deriv[i])
        obs[v] = weights[v, :, None] * (scales[v] * pos[ids, :2] + shifts[v])
        factor = weights[v, :, None, None] * scales[v]
        jac[v, :, :, :k] = factor * db[ids, :2]
        start = k + v * 3*(joints-1)
        jac[v, :, :, start:start+3*(joints-1)] = factor * da[ids, :2, 1:].reshape(len(ids), 2, -1)
        start = k + views*3*(joints-1) + v*3
        jac[v, :, :, start:start+3] = factor * da[ids, :2, 0]
        start = k + views*3*joints
        jac[v, :, :, start+v] = weights[v, :, None] * pos[ids, :2]
        jac[v, :, :, start+views+2*v:start+views+2*v+2] = weights[v, :, None, None] * np.eye(2)
    if not all(np.isfinite(x).all() for x in (obs, jac, endpoint, pair)):
        raise ValueError('nonfinite skeleton observation bound')
    return obs.ravel(), jac.reshape(obs.size, -1), float(pair), endpoint

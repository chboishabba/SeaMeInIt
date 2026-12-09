"""Surface consumers of the pelvis-centred affine skeleton.

Numerical near-null diagnostics, not an assertion of an exact kernel for
floating point model assets. All observations use declared material addresses.
"""
import numpy as np


def skeletal_surface_modes(joint_modes, surface_modes, parents, *, relative_threshold=1e-6):
    """Find shape directions weakly observed even by the full rest skeleton.

    Per-joint path gain bounds ideal pelvis-centred posed joint displacement
    for *fixed identical rotations*, uniformly over all those rotations.
    It is not a bound on two independently posed observations.
    """
    a, q = (np.asarray(x, dtype=float) for x in (joint_modes, surface_modes))
    p = np.asarray(parents)
    if (q.ndim != 3 or q.shape[1] != 3 or not len(q) or not q.shape[2]
            or a.ndim != 3 or a.shape[1:] != q.shape[1:] or not len(a)
            or p.shape != (len(a),) or p.dtype.kind not in 'iu' or p[0] != -1
            or any(not 0 <= parent < i for i, parent in enumerate(p[1:], 1))
            or not np.isfinite(a).all() or not np.isfinite(q).all()
            or not 0 < relative_threshold < 1):
        raise ValueError('invalid skeletal surface domain')
    k = q.shape[-1]
    centered = (a-a[:1]).reshape(-1,k)
    _, s, vt = np.linalg.svd(centered, full_matrices=len(centered)<k)
    # Reference the uncentred response too, so cancellation roundoff does
    # not create rank when the entire skeleton only translates.
    scale = max(float(s[0]), float(np.linalg.norm(a.reshape(-1,k),2)))
    rank = int(np.count_nonzero(s > relative_threshold*scale))
    v = vt[rank:].T
    dim = v.shape[1]
    relative = q-a[0]
    hidden = relative@v
    if dim:
        u, g, vh = np.linalg.svd(hidden, full_matrices=False)
        gain = g[:,0]
        worst_vertex = int(np.argmax(gain))
        direction = v@vh[worst_vertex,0]
        # Deterministic sign convention for visualization only.
        if direction[np.argmax(np.abs(direction))] < 0:
            direction = -direction
        edge = (a[1:]-a[p[1:]])@v
        path = np.zeros(len(a))
        for i,parent in enumerate(p[1:],1):
            path[i] = path[parent]+np.linalg.norm(edge[i-1],2)
        residual = float(np.linalg.norm(centered@v,2))
    else:
        gain = np.zeros(len(q)); direction = np.zeros(k)
        path = np.zeros(len(a)); residual = 0.; worst_vertex = None
    return {'singular_values':s, 'rank':rank, 'weak_directions':v,
            'centered_response_gain':residual, 'vertex_gain':gain,
            'worst_vertex':worst_vertex, 'worst_direction':direction,
            'worst_surface_displacement':relative@direction,
            'raw_vertex_gain': (np.linalg.svd(q@v, compute_uv=False)[:,0]
                                if dim else np.zeros(len(q))),
            'fixed_pose_path_gain':path, 'threshold':relative_threshold*scale}


def length_observation(base_delta, mode_delta, *, base_shape_radius, pairwise_length_radius):
    """Squared-length affine constraint with an exact quadratic remainder bound.

    A and B are fixed neutral-template material addresses. Input length
    radius bounds the difference of their Euclidean lengths across a pair.
    Returned observation radius and remainder are in squared length units.
    No linearization of the norm or nonzero base length is required.
    """
    d, b = (np.asarray(x,dtype=float) for x in (base_delta,mode_delta))
    r, eps = base_shape_radius, pairwise_length_radius
    if (d.shape != (3,) or b.ndim != 2 or b.shape[0] != 3 or not b.shape[1]
            or not np.isfinite(d).all() or not np.isfinite(b).all()
            or not np.isfinite([r,eps]).all() or min(r,eps)<0):
        raise ValueError('invalid length observation domain')
    change = r*np.linalg.norm(b,2)
    upper = np.linalg.norm(d)+change
    response = (2*d@b)[None,:]
    # Both squared increments lie in [0, change^2], so their difference
    # costs change^2, not twice change^2.
    observation = float(2*upper*eps)
    remainder = float(change**2)
    if not np.isfinite(response).all() or not np.isfinite([observation,remainder]).all():
        raise ValueError('nonfinite length observation bound')
    return response, observation, remainder

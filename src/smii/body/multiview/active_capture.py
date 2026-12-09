"""Consumer-directed acquisition on a fixed, declared shape domain.

Every block constrains the same pairwise beta difference. Future observation
radii are hypothetical calibrated bounds, not measurements. No authorization.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CaptureBlock:
    shape: np.ndarray
    nuisance: np.ndarray
    observation_radius: float
    nuisance_radius: float
    remainder_radius: float


def _constraints(block, k, floor, rank_threshold):
    j, n = (np.asarray(x, dtype=float) for x in (block.shape, block.nuisance))
    radii = np.array([block.observation_radius, block.nuisance_radius,
                      block.remainder_radius], dtype=float)
    if (j.ndim != 2 or j.shape[1] != k or not len(j) or n.ndim != 2
            or len(n) != len(j) or not np.isfinite(j).all() or not np.isfinite(n).all()
            or radii.shape != (3,) or not np.isfinite(radii).all() or np.any(radii < 0)):
        raise ValueError('invalid observation block')
    obs, rn, rem = radii
    gain = np.linalg.norm(n, 2) if n.size else 0.
    options = [(j, obs + rem + gain*rn)]
    if n.size and rn > 0:
        u, s, _ = np.linalg.svd(n, full_matrices=False)
        rank = np.count_nonzero(s > s[0]*rank_threshold)
        u = u[:, :rank]
        pj = j-u@(u.T@j)
        pn = n-u@(u.T@n)
        options.append((pj, obs+rem+np.linalg.norm(pn, 2)*rn))
    result = []
    for a, budget in options:
        z = a/max(float(budget), floor)
        h = np.linalg.qr(z, mode="r")
        if not np.isfinite(h).all():
            raise ValueError('nonfinite observation precision')
        result.append(h)
    return result


def _combine(factors, weights):
    # Keep square-root precision; do not square the condition number.
    return np.linalg.qr(np.vstack([np.sqrt(w)*r for w,r in zip(weights,factors)]), mode="r")


def _envelope(q, r):
    # ||R b|| <= 1; R is full rank because the shape ball has positive weight.
    z = np.linalg.solve(r.T, q.reshape(-1, q.shape[-1]).T).T.reshape(q.shape)
    return np.linalg.svd(z, compute_uv=False)[:, 0]


def rank_acquisitions(shape_modes, tolerances, current, candidates, *, shape_radius,
                      radius_floor, mix=(.25, .5, .75, .9), rank_threshold=1e-10,
                      min_improvement=1e-9, max_certificates=256):
    """Rank finite independent acquisition options by worst normalized vertex bound.

    Current/candidate blocks share beta but may have distinct nuisance coordinates.
    Each observation constraint and the shape ball give quadratic inequalities.
    Convex mixtures are valid outer ellipsoids; old envelopes remain available.
    Bounded deterministic mixture search, not optimal experimental design.
    """
    q, tol = np.asarray(shape_modes, dtype=float), np.asarray(tolerances, dtype=float)
    mix = tuple(mix)
    if (q.ndim != 3 or q.shape[1] != 3 or not q.shape[0] or not q.shape[2]
            or tol.shape != (len(q),) or not np.isfinite(q).all()
            or not np.isfinite(tol).all() or np.any(tol <= 0)
            or not np.isfinite([shape_radius, radius_floor, rank_threshold, min_improvement]).all()
            or shape_radius < 0 or radius_floor <= 0 or not 0 < rank_threshold < 1
            or min_improvement < 0 or not mix or any(not 0 < x < 1 for x in mix)
            or type(max_certificates) is not int or max_certificates < 1):
        raise ValueError('invalid acquisition policy')
    if any(not isinstance(key, str) or not key for key in candidates):
        raise ValueError('invalid acquisition ID')
    k = q.shape[-1]
    # Validate all blocks even if the shape domain is a singleton.
    old = [h for b in current for h in _constraints(b, k, radius_floor, rank_threshold)]
    new = {key: _constraints(b, k, radius_floor, rank_threshold) for key,b in candidates.items()}
    if shape_radius == 0:
        zero = np.zeros(len(q))
        return {'baseline': zero, 'options': {key: zero.copy() for key in sorted(new)},
                'worst': {key: 0. for key in sorted(new)}, 'selected': None}
    prior = np.eye(k)/shape_radius
    # Use all original current constraints and their mean; preserve prior.
    bases = [prior]
    if old:
        for h in [*old, _combine(old, [1/len(old)]*len(old))]:
            bases.extend(_combine((prior,h), (1-a,a)) for a in mix)
    count = len(bases)+sum(len(bases)*len(mix)*len(hs) for hs in new.values())
    if count > max_certificates:
        raise ValueError('acquisition certificate budget exceeded')
    baseline = np.minimum.reduce([_envelope(q,h) for h in bases])
    options = {}
    for key, hs in sorted(new.items()):
        bound = baseline.copy()
        for h in hs:
            for base in bases:
                for a in mix:
                    bound = np.minimum(bound, _envelope(q, _combine((base,h), (1-a,a))))
        options[key] = bound
    worst = {key: float(np.max(b/tol)) for key,b in options.items()}
    if not np.isfinite(baseline/tol).all() or not all(np.isfinite(x) for x in worst.values()):
        raise ValueError('nonfinite normalized acquisition bound')
    before = float(np.max(baseline/tol))
    useful = [key for key in options if before-worst[key] > min_improvement]
    selected = min(useful, key=lambda key: (worst[key], float(np.mean(options[key]/tol)), key), default=None)
    return {'baseline': baseline, 'options': options, 'worst': worst, 'selected': selected}

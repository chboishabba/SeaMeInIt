import numpy as np
import pytest
from smii.body.multiview.capture_remainder import skeleton_capture


def case():
    rng = np.random.default_rng(369)
    rest = rng.normal(size=(5, 3))
    modes = rng.normal(size=(5, 3, 2)) * .2
    parents = np.array([-1, 0, 1, 1, 3])
    angles = rng.normal(size=(2, 5, 3))
    scales = np.array([1.2, .8])
    shifts = rng.normal(size=(2, 2))
    ids = np.arange(5)
    weights = rng.uniform(0, 1, (2, 5))
    return rng, (rest, modes, parents, angles, scales, shifts, ids, weights)


def perturb(args, d):
    rest, modes, parents, angles, scales, shifts, ids, weights = args
    k = modes.shape[2]
    v, j, _ = angles.shape
    a = k + v * 3 * (j-1)
    b = a + v * 3
    rot = np.concatenate((d[a:b].reshape(v, 1, 3), d[k:a].reshape(v, j-1, 3)), axis=1)
    return rest + modes @ d[:k], modes, parents, angles + rot, scales + d[b:b+v], shifts + d[b+v:].reshape(v, 2), ids, weights


def test_jacobian():
    rng, args = case()
    policy = dict(shape_radius=0., rotation_radius=0., scale_radius=0.)
    y, j, bound, _ = skeleton_capture(*args, **policy)
    assert bound == 0.
    for _ in range(12):
        d = rng.normal(size=j.shape[1]); d /= np.linalg.norm(d)
        plus = skeleton_capture(*perturb(args, 1e-5*d), **policy)[0]
        minus = skeleton_capture(*perturb(args, -1e-5*d), **policy)[0]
        np.testing.assert_allclose((plus-minus)/2e-5, j@d, atol=1e-8, rtol=1e-7)


@pytest.mark.parametrize('radius', [.01, .1, .5])
def test_pairwise_remainder(radius):
    rng, args = case()
    policy = dict(shape_radius=radius, rotation_radius=radius, scale_radius=radius)
    y, j, bound, local = skeleton_capture(*args, **policy)
    assert bound > 0.
    for _ in range(30):
        ds = []
        for _ in range(2):
            d = rng.normal(size=j.shape[1])
            for sl in (slice(0,2), slice(2,32), slice(32,34)):
                d[sl] *= radius / np.linalg.norm(d[sl])
            ds.append(d)
        z = [skeleton_capture(*perturb(args, d), **policy)[0] for d in ds]
        err = z[0]-z[1]-j@(ds[0]-ds[1])
        assert np.linalg.norm(err) <= bound + 1e-12
        assert np.all(np.linalg.norm(err.reshape(local.shape+(2,)), axis=-1) <= 2*local+1e-12)


def test_scale_shape_cross_term():
    args = (np.array([[0.,0.,0.],[1.,0.,0.]]), np.array([[[0.],[0.],[0.]],[[1.],[0.],[0.]]]), [-1,0], np.zeros((1,2,3)), [1.], [[0.,0.]], [1], [[1.]])
    y,j,bound,local = skeleton_capture(*args,shape_radius=.2,rotation_radius=0.,scale_radius=.3)
    assert local[0,0] == pytest.approx(.06)
    assert bound == pytest.approx(.12)


def test_bad_domain():
    _, args = case()
    with pytest.raises(ValueError):
        skeleton_capture(*args,shape_radius=0.,rotation_radius=-1.,scale_radius=0.)

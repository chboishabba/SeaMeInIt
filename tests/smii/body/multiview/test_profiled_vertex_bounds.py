import numpy as np
import pytest
from smii.body.multiview.identifiability import profiled_vertex_bounds


def test_hidden_depth_and_independent_view():
    q = np.zeros((2, 3, 2))
    q[0, 0, 0] = q[1, 2, 1] = 1
    policy = dict(observation_radius=.05, shape_radius=2., nuisance_radius=2.,
                  observation_remainder_radius=0.)
    front = profiled_vertex_bounds(np.eye(2), [[0.], [1.]], q, **policy)
    np.testing.assert_allclose(front['vertex_bound'], [.05, 2.])
    side = profiled_vertex_bounds(np.vstack((np.eye(2), [0., 1.])),
                                 [[0.], [1.], [0.]], q, **policy)
    np.testing.assert_allclose(side['vertex_bound'], [.05, .05])


def test_omitted_nuisance_and_remainder_cannot_disappear():
    q = np.array([[[0., 1.], [0., 0.], [0., 0.]]])
    result = profiled_vertex_bounds(np.eye(2), np.diag([1., .001]), q,
        observation_radius=0., shape_radius=2., nuisance_radius=100.,
        observation_remainder_radius=.02, rank_relative_threshold=.01)
    assert result['profiled_observation_radius'] == pytest.approx(.12)
    assert result['vertex_bound'][0] == pytest.approx(.12)


def test_pairwise_bounds_on_rectangular_rank_deficient_systems():
    rng = np.random.default_rng(369)
    for m, k, p in [(2, 5, 1), (8, 3, 2), (6, 4, 8), (5, 4, 0)]:
        for _ in range(50):
            j = rng.normal(size=(m, k))
            n = rng.normal(size=(m, p))
            q = rng.normal(size=(7, 3, k))
            b, c, e = rng.normal(size=k), rng.normal(size=p), rng.normal(size=m)*.01
            y = j @ b + n @ c + e
            result = profiled_vertex_bounds(j, n, q, observation_radius=np.linalg.norm(y),
                shape_radius=np.linalg.norm(b), nuisance_radius=np.linalg.norm(c),
                observation_remainder_radius=np.linalg.norm(e))
            assert np.all(np.linalg.norm(q @ b, axis=1) <= result['vertex_bound'] + 1e-10)


@pytest.mark.parametrize('radius', [-1., np.inf, np.nan])
def test_invalid_radii_refused(radius):
    with pytest.raises(ValueError):
        profiled_vertex_bounds([[1.]], np.zeros((1, 0)), np.ones((1, 3, 1)),
            observation_radius=radius, shape_radius=1., nuisance_radius=0.,
            observation_remainder_radius=0.)

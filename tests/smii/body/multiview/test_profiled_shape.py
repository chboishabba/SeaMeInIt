import numpy as np
import pytest

from smii.body.multiview.identifiability import profile_shape_jacobian


def test_connected_but_aliased_shape_response():
    j = np.array([[1.], [2.]])
    profiled, report = profile_shape_jacobian(j, j.copy())
    np.testing.assert_allclose(profiled, 0., atol=1e-14)
    assert report["profiled_shape_rank"] == 0
    assert report["nuisance_rank"] == 1


def test_calibrated_nuisance_reopens_shape_response():
    j = np.array([[1.], [2.]])
    profiled, report = profile_shape_jacobian(j, np.empty((2, 0)))
    np.testing.assert_array_equal(profiled, j)
    assert report["profiled_shape_rank"] == 1


def test_only_independent_shape_direction_survives():
    j = np.eye(2)
    profiled, report = profile_shape_jacobian(j, np.array([[1.], [0.]]))
    np.testing.assert_allclose(profiled, [[0., 0.], [0., 1.]])
    assert report["profiled_shape_rank"] == 1


def test_truncated_nuisance_residual_retained():
    _, report = profile_shape_jacobian(np.eye(2), np.diag([1., 1e-12]))
    assert report["omitted_nuisance_operator_norm"] == pytest.approx(1e-12)
    assert report["nuisance_rank"] == 1

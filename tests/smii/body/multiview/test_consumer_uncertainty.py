import numpy as np
import pytest

from smii.body.multiview.identifiability import linear_consumer_uncertainty


def test_hidden_depth_cannot_be_paid_by_small_image_residual():
    bound = linear_consumer_uncertainty(
        np.array([[1., 0.]]), np.array([[0., 1.]]),
        observation_radius=0., parameter_radius=2.,
    )
    assert bound["effective_rank"] == 1
    assert bound["unresolved_gain"] == pytest.approx(1.)
    assert bound["linearized_consumer_bound"] == pytest.approx(2.)


def test_second_view_observes_depth():
    bound = linear_consumer_uncertainty(
        np.eye(2), np.array([[0., 1.]]),
        observation_radius=.05, parameter_radius=2.,
    )
    assert bound["unresolved_gain"] == 0.
    assert bound["linearized_consumer_bound"] == pytest.approx(.05)


def test_empty_observation_retains_entire_parameter_uncertainty():
    bound = linear_consumer_uncertainty(
        np.zeros((0, 3)), np.eye(3),
        observation_radius=0., parameter_radius=1.,
    )
    assert bound["effective_rank"] == 0
    assert bound["linearized_consumer_bound"] == pytest.approx(1.)

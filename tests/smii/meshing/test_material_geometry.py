import numpy as np
import pytest

from smii.meshing.material_geometry import (
    deformation_stretches,
    material_anchor,
    reopen_material,
    same_ordered_geometry,
    surface_shape,
)

V = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
F = np.array([[0, 1, 2]])


def test_opposite_valid_rotations_collapse_when_averaged():
    rot = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    a, b = V @ rot, V @ rot.T
    np.testing.assert_allclose(deformation_stretches(V, a, F), 1.)
    np.testing.assert_allclose(deformation_stretches(V, b, F), 1.)
    np.testing.assert_allclose(deformation_stretches(V, (a + b) / 2, F), 0.)


def test_anisotropic_deformation_and_rigid_invariance():
    posed = V * [3., .5, 1.] + [10., 5., -2.]
    np.testing.assert_allclose(deformation_stretches(V, posed, F), [[3., .5]])
    np.testing.assert_allclose(deformation_stretches(V, V + 42, F), 1.)


def test_similarity_invariant_is_not_shape_equivalence():
    a = surface_shape(V, F)
    b = surface_shape(7 * V[:, [1, 0, 2]] + 100, F)
    c = surface_shape(V * [4., 1., 1.], F)
    assert b["area"] == pytest.approx(49 * a["area"])
    assert a["similarity_trace_ratio"] == pytest.approx(b["similarity_trace_ratio"])
    assert abs(a["similarity_trace_ratio"] - c["similarity_trace_ratio"]) > .1


def test_surface_moments_survive_subdivision():
    v = np.vstack((V, V.mean(axis=0)))
    f = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3]])
    a, b = surface_shape(V, F), surface_shape(v, f)
    assert a["area"] == pytest.approx(b["area"])
    np.testing.assert_allclose(a["centroid"], b["centroid"])
    np.testing.assert_allclose(a["covariance_eigenvalue_ratios"], b["covariance_eigenvalue_ratios"])


def test_material_fibre_reopens_off_surface_and_reversed_chart():
    points = np.array([[.1, .1, 0.], [.2, .1, .3], [1.2, .2, -.4], [-.4, -.2, 0.]])
    ids, w, r, distance = material_anchor(V, F, points)
    np.testing.assert_allclose(reopen_material(V, F, ids, w, r), points, atol=1e-12)
    assert distance[2] > .4
    assert not np.array_equal(w[0], w[1])
    reverse = r[:, [1, 0, 2]].copy()
    reverse[:, 2] *= -1
    np.testing.assert_allclose(
        reopen_material(V, F[:, [0, 2, 1]], ids, w[:, [0, 2, 1]], reverse),
        points, atol=1e-12,
    )


def test_equal_count_does_not_prove_identity():
    assert same_ordered_geometry(V, V, F, F, tolerance=0)
    assert not same_ordered_geometry(V, V[::-1], F, F, tolerance=0)
    assert not same_ordered_geometry(V, V, F, F[:, ::-1], tolerance=0)
    assert not same_ordered_geometry(V, V, F, None, tolerance=0)


@pytest.mark.parametrize("bad", [np.zeros((3, 3)), V * np.nan])
def test_invalid_reference_refused(bad):
    with pytest.raises(ValueError):
        deformation_stretches(bad, V, F)
    with pytest.raises(ValueError):
        material_anchor(bad, F, V)


def test_pair_budget_and_malformed_weights_refused():
    with pytest.raises(ValueError, match="budget"):
        material_anchor(V, F, V, max_pairs=2)
    with pytest.raises(ValueError, match="coordinates"):
        reopen_material(V, F, [0], [[2., 0., 0.]], [[0., 0., 0.]])

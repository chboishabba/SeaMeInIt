import pytest

torch = pytest.importorskip("torch")

from smii.pipelines.differential_fit import (  # noqa: E402
    DifferentialTransportError,
    audit_response,
    data_gradients,
    shape_mode_displacements,
)


def inputs():
    return {
        "beta": torch.tensor([0.4, 0.8], requires_grad=True),
        "pose": torch.tensor([0.2, 0.3], requires_grad=True),
    }


def test_correct_data_response():
    report = audit_response(lambda p: p["beta"] ** 2 + p["pose"].sin(), inputs())
    assert len(report["checks"]) == 4
    assert max(row["error"] for row in report["checks"]) < 1e-4


def test_prior_cannot_disguise_disconnected_data_gradient():
    p = inputs()
    image = (p["beta"].detach() ** 2 + p["pose"].sin()).sum()
    total = image + p["beta"].square().sum()
    assert total.requires_grad
    with pytest.raises(DifferentialTransportError, match="absent for beta"):
        data_gradients(image, p, retain_graph=True)


def test_fabricated_zero_gradient_refused():
    with pytest.raises(DifferentialTransportError, match="intervention mismatch"):
        audit_response(
            lambda p: p["beta"].detach() ** 2 + 0 * p["beta"] + p["pose"].sin(),
            inputs(),
        )


def test_genuine_zero_response_admitted():
    report = audit_response(lambda p: 0 * p["beta"] + p["pose"].sin(), inputs())
    assert all(row["adjoint"] == 0 and row["secants"] == [0, 0]
               for row in report["checks"] if row["parameter"] == "beta")


def test_local_shape_modes_reconstruct_and_reopen():
    template = torch.arange(12, dtype=torch.float64).reshape(4, 3)
    modes = torch.arange(36, dtype=torch.float64).reshape(4, 3, 3)
    betas = torch.tensor([2., -3., .5], dtype=torch.float64)
    shaped, terms = shape_mode_displacements(template, modes, betas)
    torch.testing.assert_close(shaped, template + modes @ betas)
    # The half-initialization regularizer has half the pre-articulation displacement.
    half, _ = shape_mode_displacements(template, modes, betas / 2)
    torch.testing.assert_close(half - template, (shaped - template) / 2)
    # Reopening a mode uses the retained signed contribution at every material point.
    removed = betas.clone()
    removed[1] = 0
    other, _ = shape_mode_displacements(template, modes, removed)
    torch.testing.assert_close(shaped - other, terms[..., 1])


def test_pelvis_centering_is_translation_gauge():
    joints = torch.arange(15, dtype=torch.float64).reshape(5, 3)
    translated = joints + torch.tensor([8., -3., 11.])
    torch.testing.assert_close(translated - translated[0], joints - joints[0])

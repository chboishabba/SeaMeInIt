"""Functional capture interventions: verify data response independently of priors.

A finite probe is a numerical discrimination, not global identifiability.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping

import torch
from torch import Tensor


class DifferentialTransportError(RuntimeError):
    """The executed image transport disagrees with its intervention contract."""


def data_gradients(data: Tensor, parameters: Mapping[str, Tensor], *, retain_graph: bool):
    if not data.requires_grad or not torch.isfinite(data).all():
        raise DifferentialTransportError("Nonfinite or disconnected image objective")
    names = tuple(parameters)
    gradients = torch.autograd.grad(
        data, tuple(parameters.values()), allow_unused=True, retain_graph=retain_graph
    )
    for name, gradient in zip(names, gradients):
        if gradient is None:
            raise DifferentialTransportError(f"Image derivative absent for {name}")
        if not torch.isfinite(gradient).all():
            raise DifferentialTransportError(f"Nonfinite image derivative for {name}")
    return dict(zip(names, gradients))


def audit_response(
    observe: Callable[[Mapping[str, Tensor]], Tensor],
    parameters: Mapping[str, Tensor],
    *,
    step: float = 0.002,
    atol: float = 0.0002,
    rtol: float = 0.03,
) -> dict:
    """Compare directional VJPs to independent forward central differences.

    Camera and every non-probed input remain fixed. Probe projected points,
    not the loss (whose derivative can legitimately vanish at a stationary fit).
    """
    if not 0 < step or min(atol, rtol) < 0:
        raise ValueError("Invalid differential probe policy")
    base = {name: value.detach().clone().requires_grad_(True)
            for name, value in parameters.items()}
    result = observe(base)
    if not result.numel() or not torch.isfinite(result).all():
        raise DifferentialTransportError("Invalid image observation")
    generator = torch.Generator(device="cpu").manual_seed(369)
    checks = []
    for _ in range(2):
        probe = torch.randn(result.shape, generator=generator, dtype=result.dtype).to(result.device)
        probe = probe / torch.linalg.vector_norm(probe)
        derivatives = data_gradients((probe * result).sum(), base, retain_graph=True)
        for name, value in base.items():
            direction = torch.randn(value.shape, generator=generator, dtype=value.dtype).to(value.device)
            direction = direction / torch.linalg.vector_norm(direction)
            adjoint = float((derivatives[name] * direction).sum().detach())
            finite = []
            with torch.no_grad():
                for h in (step, step / 2):
                    plus = dict(base)
                    minus = dict(base)
                    plus[name] = value + h * direction
                    minus[name] = value - h * direction
                    secant = (observe(plus) - observe(minus)) / (2 * h)
                    if not torch.isfinite(secant).all():
                        raise DifferentialTransportError(f"Nonfinite intervention for {name}")
                    finite.append(float((probe * secant).sum()))
            error = max(abs(adjoint - x) for x in finite)
            tolerance = atol + rtol * max(abs(adjoint), *(abs(x) for x in finite))
            if error > tolerance:
                raise DifferentialTransportError(
                    f"Image derivative/forward intervention mismatch for {name}: "
                    f"AD={adjoint}, FD={finite}, tolerance={tolerance}"
                )
            checks.append({"parameter": name, "adjoint": adjoint,
                           "secants": finite, "error": error, "tolerance": tolerance})
    return {"schema": "smii.image_differential_probe.v1", "checks": checks,
            "step": step, "atol": atol, "rtol": rtol,
            "claim": "sampled differential correspondence, not identifiability"}


def shape_mode_displacements(template: Tensor, shapedirs: Tensor, betas: Tensor):
    """Exact pre-articulation shape expansion, ordered by original vertex/mode.

    Does not claim to decompose posed vertices or expression/pose correctives.
    """
    if (template.ndim != 2 or template.shape[1] != 3 or shapedirs.ndim != 3
            or shapedirs.shape[:2] != template.shape or betas.ndim != 1
            or shapedirs.shape[2] < betas.numel()):
        raise ValueError("Invalid shape mode dimensions")
    terms = shapedirs[..., :betas.numel()] * betas
    result = template + terms.sum(dim=-1)
    if not torch.isfinite(terms).all() or not torch.isfinite(result).all():
        raise ValueError("Nonfinite shape expansion")
    return result, terms

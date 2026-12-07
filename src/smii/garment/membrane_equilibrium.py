"""Bounded displacement-controlled / dead-load membrane equilibrium.

Consumes the existing joint_metric energy and analytic internal force.
No contact, bending, friction, buckling, or global minimum claim.
"""
import numpy as np
from .joint_metric import metric_response, assemble_internal_force, equilibrium_residual


def solve_membrane_equilibrium(uv, faces, initial_xyz, law, applied_n, free_mask,
                               *, tolerance_n=1e-8, max_steps=500,
                               initial_step_m_per_n=1., max_backtracks=40):
    """Conservative backtracked descent on the declared finite membrane.

    The constraints are fixed Cartesian DOFs and the existing hard material
    envelope. Every accepted state is admissible; the returned converged
    flag certifies only the requested finite residual tolerance.
    Dead loads are constant in the world frame; no follower force model.
    """
    x = np.array(initial_xyz, dtype=float, copy=True)
    load = np.array(applied_n, dtype=float, copy=True)
    free = np.array(free_mask, copy=True)
    if (not np.isfinite([tolerance_n, initial_step_m_per_n]).all()
            or tolerance_n <= 0 or initial_step_m_per_n <= 0
            or type(max_steps) is not int or max_steps < 0
            or type(max_backtracks) is not int or max_backtracks < 1
            or not np.any(free)):
        raise ValueError("invalid equilibrium solver policy")

    def state(y):
        result = metric_response(uv, faces, y, law)
        if not result["admissible"]:
            return None
        internal = assemble_internal_force(faces, result["internal_corner_force_n"], len(y))
        balance = equilibrium_residual(internal, load, free)
        potential = float(result["energy_j"].sum() - np.sum(load*y))
        if not np.isfinite(potential):
            raise ValueError("nonfinite total potential")
        return potential, balance, result

    current = state(x)
    if current is None:
        raise ValueError("initial geometry outside declared material envelope")
    history = [current[0]]
    reason = "step_budget"
    for _ in range(max_steps):
        if current[1]["max_free_component_n"] <= tolerance_n:
            reason = "free_force_tolerance"
            break
        direction = current[1]["free_residual_n"]
        squared = float(np.sum(direction**2))
        step = initial_step_m_per_n
        accepted = False
        for _ in range(max_backtracks):
            trial = x + step*direction
            try:
                nxt = state(trial)
            except (ValueError, np.linalg.LinAlgError):
                nxt = None
            if nxt is not None and nxt[0] <= current[0] - 1e-4*step*squared:
                x, current = trial, nxt
                history.append(current[0])
                accepted = True
                break
            step *= .5
        if not accepted:
            reason = "no_admissible_descent"
            break
    converged = current[1]["max_free_component_n"] <= tolerance_n
    if converged:
        reason = "free_force_tolerance"
    return {"xyz_m": x, "converged": converged, "reason": reason,
            "balance": current[1], "response": current[2],
            "potential_history_j": tuple(history), "promotion": 0}

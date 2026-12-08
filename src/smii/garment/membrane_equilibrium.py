"""Bounded displacement-controlled / dead-load membrane equilibrium.

Consumes the existing joint_metric energy and analytic internal force.
Optional nodal unilateral Cartesian contact; no general body collision,
bending, friction, buckling, or global minimum claim.
"""
import numpy as np
from .joint_metric import metric_response, assemble_internal_force, equilibrium_residual


def solve_membrane_equilibrium(uv, faces, initial_xyz, law, applied_n, free_mask,
                               *, tolerance_n=1e-8, max_steps=500,
                               initial_step_m_per_n=1., max_backtracks=40,
                               face_rest_uv=None, lower_bound_m=None, surface_cage=None,
                               stored_energy_terms=(), dissipation_terms=(), metric_damping_n_per_m=None):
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

    faces = np.asarray(faces)
    if (x.ndim!=2 or x.shape[1]!=3 or not len(x)
            or load.shape!=x.shape or free.shape!=x.shape or free.dtype.kind!="b"
            or not np.isfinite(x).all() or not np.isfinite(load).all()
            or faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype.kind not in "iu"
            or not len(faces) or faces.min()<0 or faces.max()>=len(x)):
        raise ValueError("invalid assembled membrane domain")
    lower = (np.full_like(x,-np.inf) if lower_bound_m is None
             else np.array(lower_bound_m,dtype=float,copy=True))
    if (lower.shape!=x.shape or np.isnan(lower).any() or np.isposinf(lower).any()
            or np.any(x<lower)):
        raise ValueError("initial geometry violates unilateral bounds")
    rest = None if face_rest_uv is None else np.asarray(face_rest_uv,dtype=float)
    if rest is not None:
        if rest.shape!=(len(faces),3,2) or not np.isfinite(rest).all():
            raise ValueError("invalid face rest geometry")
        expanded=np.arange(3*len(faces)).reshape(-1,3)

    stored_energy_terms=tuple(stored_energy_terms)
    dissipation_terms=tuple(dissipation_terms)
    if surface_cage is not None and not surface_cage.feasible(x):
        raise ValueError("initial surface cage infeasible")

    def state(y):
        if surface_cage is not None and not surface_cage.feasible(y):
            return None
        if rest is None:
            result = metric_response(uv, faces, y, law)
        else:
            result = metric_response(rest.reshape(-1,2),expanded,
                                     y[faces].reshape(-1,3),law)
        if not result["admissible"]:
            return None
        internal = assemble_internal_force(faces, result["internal_corner_force_n"], len(y))
        stored_extra=0.
        dissipation=0.
        for terms,stored in ((stored_energy_terms,True),(dissipation_terms,False)):
            for term in terms:
                energy,force=term.response(y)
                force=np.asarray(force,dtype=float)
                if (force.shape!=y.shape or not np.isfinite(force).all()
                        or not np.isfinite(energy) or energy<0):
                    raise ValueError("invalid extra mechanical response")
                internal=internal+force
                if stored:
                    stored_extra+=float(energy)
                elif hasattr(term,'energy_components'):
                    elastic,plastic=term.energy_components(y)
                    stored_extra+=elastic
                    dissipation+=plastic
                else:
                    dissipation+=float(energy)
        result={**result,"extra_stored_energy_j":stored_extra,
                "incremental_dissipation_j":dissipation,
                "total_stored_energy_j":float(result["energy_j"].sum()+stored_extra)}
        net = internal + load
        # On an active lower bound, reaction can only push in the positive
        # Cartesian direction. Fixed DOFs have separate reaction demand.
        contact = np.where(free & (y==lower),np.maximum(-net,0.),0.)
        surface_report={}
        if surface_cage is not None:
            contact,surface_report=surface_cage.balance(y,net,free,lower)
        balance = equilibrium_residual(internal, load+contact, free)
        balance.update(surface_report)
        balance["unconstrained_force_n"]=np.where(free,net,0.)
        balance["contact_reaction_n"] = contact
        balance["active_contact"] = free & (y==lower)
        balance["max_penetration_m"] = float(np.max(np.maximum(lower-y,0.)))
        potential = float(result["total_stored_energy_j"]+dissipation - np.sum(load*y))
        if not np.isfinite(potential):
            raise ValueError("nonfinite total potential")
        return potential, balance, result

    current = state(x)
    if current is None:
        raise ValueError("initial geometry outside declared material envelope")
    if metric_damping_n_per_m is not None and (not np.isfinite(metric_damping_n_per_m) or metric_damping_n_per_m<=0):
        raise ValueError('invalid metric damping')
    metric_steps=0
    history = [current[0]]
    reason = "step_budget"
    for _ in range(max_steps):
        if current[1]["max_free_component_n"] <= tolerance_n:
            reason = "free_force_tolerance"
            break
        force = (current[1]["free_residual_n"] if surface_cage is None
                     else current[1]["unconstrained_force_n"])
        gradient_force=current[1]["unconstrained_force_n"]
        directions=[]
        if metric_damping_n_per_m is not None:
            from .sparse_membrane import metric_direction
            try:
                direction=metric_direction(np.asarray(uv)[faces] if rest is None else rest,
                    faces,x,law,force,free,damping_n_per_m=metric_damping_n_per_m,
                    stored_energy_terms=stored_energy_terms+dissipation_terms)
                directions.append((direction,True))
            except (ValueError,RuntimeError,np.linalg.LinAlgError):
                pass
        directions.append((initial_step_m_per_n*force,False))
        accepted=False
        for direction,used_metric in directions:
            step=1.
            for _ in range(max_backtracks):
                try:
                    trial = np.maximum(x + step*direction,lower) if surface_cage is None else (
                        surface_cage.project(x+step*direction,free,x,lower))
                    # Armijo uses the actual negative potential gradient,
                    # not the preconditioned step (which has different units).
                    descent=float(np.sum(gradient_force*(trial-x)))
                    nxt = state(trial)
                except (ValueError, RuntimeError, np.linalg.LinAlgError):
                    nxt = None
                if nxt is not None and descent>0 and nxt[0] <= current[0] - 1e-4*descent:
                    x, current = trial, nxt
                    history.append(current[0])
                    metric_steps+=int(used_metric)
                    accepted = True
                    break
                step *= .5
            if accepted:
                break
        if not accepted:
            reason = "no_admissible_descent"
            break
    converged = current[1]["max_free_component_n"] <= tolerance_n
    if converged:
        reason = "free_force_tolerance"
    return {"xyz_m": x, "converged": converged, "reason": reason,
            "balance": current[1], "response": current[2],
            "potential_history_j": tuple(history), "metric_steps":metric_steps, "promotion": 0}


def solve_welded_membrane_equilibrium(domain, uv_by_chart, initial_xyz, law,
                                     applied_n, free_mask, **policy):
    """Consume explicit sewn incidence, not common source labels.

    The assembled node order comes from welded_cut_incidence. This is an
    ideal no-slip seam model; the returned nodal reaction is not stitch
    strength, chafe, friction or calibrated body pressure.
    """
    from .separator_design import welded_cut_incidence
    assembly=welded_cut_incidence(domain,uv_by_chart)
    if len(initial_xyz)!=assembly["node_count"]:
        raise ValueError("initial geometry does not cover welded assembly")
    result=solve_membrane_equilibrium(None,assembly["faces"],initial_xyz,law,
        applied_n,free_mask,face_rest_uv=assembly["face_rest_uv"],**policy)
    return {**result,"assembly":assembly,
            "chart_xyz_m":tuple(result["xyz_m"][m] for m in assembly["chart_to_assembly"])}

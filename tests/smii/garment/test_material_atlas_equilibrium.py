import numpy as np
import pytest

from smii.meshing.material_atlas import MaterialChart
from smii.garment.joint_metric import MembraneLaw, metric_response, assemble_internal_force
from smii.garment.membrane_equilibrium import solve_membrane_equilibrium


def test_atlas_cocycle_dual_and_antipodal_orientation():
    a = MaterialChart(7, (0,1,2), [[0,0],[1,0],[0,1]])
    b = MaterialChart(7, (0,2,1), [[3,4],[3,6],[2,4]])
    c = MaterialChart(7, (1,2,0), [[1,2],[0,4],[0,1]])
    ab, bc, ac = a.transition_to(b), b.transition_to(c), a.transition_to(c)
    x, v, p = np.array([.2,.3]), np.array([.3,.4]), np.array([2.,3.])
    assert ab.orientation == -1
    np.testing.assert_allclose(ab.then(bc).point(x), ac.point(x))
    np.testing.assert_allclose(ab.inverse().point(ab.point(x)), x)
    np.testing.assert_allclose(ab.covector(p) @ ab.tangent(v), p @ v)
    np.testing.assert_allclose(ab.tangent(v) @ ab.metric(np.eye(2)) @ ab.tangent(v), v @ v)
    with pytest.raises(ValueError, match="common face"):
        a.transition_to(MaterialChart(8, (0,1,2), a.xy))


def test_internal_force_is_negative_energy_gradient():
    uv = np.array([[0.,0.],[1.,0.],[0.,1.]])
    faces = np.array([[0,1,2]])
    x = np.array([[0.,0.,0.],[1.2,.1,.2],[.1,1.1,.3]])
    law = MembraneLaw(4.,2.,3.,.5,(.1,.1),(4.,4.),.99,.37)
    def energy(y):
        return metric_response(uv, faces, y, law)["energy_j"].sum()
    res = metric_response(uv, faces, x, law)
    force = assemble_internal_force(faces, res["internal_corner_force_n"],len(x))
    np.testing.assert_allclose(force.sum(axis=0),0.,atol=1e-12)
    np.testing.assert_allclose(np.cross(x,force).sum(axis=0),0.,atol=1e-12)
    for i,j in np.ndindex(x.shape):
        d = np.zeros_like(x)
        d[i,j] = 1e-6
        assert force[i,j] == pytest.approx(-(energy(x+d)-energy(x-d))/2e-6, abs=1e-8)


def test_anchored_membrane_recovers_prescribed_load():
    uv = np.array([[0.,0.],[1.,0.],[0.,1.]])
    faces = np.array([[0,1,2]])
    x = np.column_stack((uv,np.zeros(3)))
    law = MembraneLaw(4.,2.,3.,0.,(.1,.1),(4.,4.),.99)
    free = np.zeros_like(x,dtype=bool)
    free[1,0] = True
    load = np.zeros_like(x)
    load[1,0] = .528
    result = solve_membrane_equilibrium(uv,faces,x,law,load,free,tolerance_n=1e-7)
    assert result["converged"] and result["promotion"] == 0
    assert result["xyz_m"][1,0] == pytest.approx(1.2,abs=1e-7)
    np.testing.assert_array_equal(result["xyz_m"][~free],x[~free])
    assert np.all(np.diff(result["potential_history_j"])<=0)
    assert result["balance"]["max_free_component_n"]<=1e-7
    refused = solve_membrane_equilibrium(uv,faces,x,law,load,free,max_steps=0)
    assert not refused["converged"]

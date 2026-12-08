import numpy as np
import pytest
from smii.garment.cut_domain import materialize_cut_domain
from smii.garment.separator_design import welded_cut_incidence, solve_thermal_separator
from smii.garment.shell_energy import StitchSprings


def test_compliant_cut_keeps_nodes_and_conserves_seam_heat_and_force():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    domain=materialize_cut_domain(v,f,[(0,2)])
    uv=tuple(c.vertices[:,:2] for c in domain.charts)
    ideal=welded_cut_incidence(domain,uv)
    actual=welded_cut_incidence(domain,uv,weld=False)
    assert ideal["node_count"]==4 and actual["node_count"]==6
    pairs=actual["seam_node_pairs"]
    assert pairs.shape==(2,2)
    x=np.concatenate([c.vertices for c in domain.charts])
    spring=StitchSprings.bind(pairs,10.)
    assert spring.response(x)[0]==pytest.approx(0.)
    x[actual["chart_to_assembly"][1],2]+=.1
    energy,force=spring.response(x)
    assert energy==pytest.approx(.1)
    np.testing.assert_allclose(force.sum(axis=0),0.,atol=1e-12)
    fixed={int(actual["chart_to_assembly"][0][0]):300.,
           int(actual["chart_to_assembly"][1][0]):310.}
    free=sorted(set(range(6))-set(fixed))
    report=solve_thermal_separator(x,actual["faces"],np.ones(2),fixed,np.zeros(6),free,
        seam_links=pairs,seam_conductance_w_per_k=2.)
    np.testing.assert_allclose(report["free_residual_w"],0.,atol=1e-10)
    assert abs(report["fixed_reaction_w"].sum())<1e-10
    t=report["temperature_k"]
    np.testing.assert_allclose(report["seam_heat_flux_w"],2*(t[pairs[:,0]]-t[pairs[:,1]]))
    assert np.any(abs(report["seam_heat_flux_w"])>0)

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


def test_reference_area_split_conserves_force_heat_and_virtual_work():
    from smii.garment.history_physics import reference_area_load_partition
    v=np.array([[0.,0.,0.],[2.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    faces=np.array([[0,1,2],[0,2,3]])
    d=materialize_cut_domain(v,faces,[(0,2)])
    uv=tuple(c.vertices[:,:2] for c in d.charts)
    a=welded_cut_incidence(d,uv,weld=False)
    transfer=reference_area_load_partition(d,a,4)
    np.testing.assert_allclose(transfer.weights[transfer.order==0],[2/3,1/3])
    np.testing.assert_allclose(transfer.weights[transfer.order==2],[2/3,1/3])
    rng=np.random.default_rng(5)
    load=rng.normal(size=(4,3))
    heat=np.arange(4,dtype=float)
    displacement=rng.normal(size=(6,3))
    np.testing.assert_allclose(transfer.distribute(load).sum(axis=0),load.sum(axis=0))
    assert transfer.distribute(heat).sum()==pytest.approx(heat.sum())
    assert np.sum(transfer.distribute(load)*displacement)==pytest.approx(
        np.sum(load*transfer.readback(displacement)),abs=1e-12)
    np.testing.assert_allclose(transfer.readback(v[transfer.order]),v)


def test_compliant_history_evaluates_actual_split_nodes_and_refinement():
    from types import SimpleNamespace
    from smii.garment.history_physics import BoundHistory,history_evaluator,finite_demand_gate
    from smii.garment.joint_metric import MembraneLaw
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    d=materialize_cut_domain(v,f,[(0,2)])
    uv=tuple(c.vertices[:,:2] for c in d.charts)
    law=MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)
    free=np.zeros((4,3),dtype=bool)
    free[2,0]=True
    load=np.zeros_like(v)
    load[2,0]=.1
    source={"applied_n":load,"free_mask":free,"heat_w":np.zeros(4),
            "fixed_k":{0:300.,1:320.,3:300.},"separator":(2,)}
    field={"actual":np.full(4,330.),"reconstructed":np.full(4,330.),"absolute_error":np.zeros(4)}
    rows=tuple(BoundHistory(i,"same",float(1-i),v,source,{"cap":field}) for i in range(2))
    seen=[]
    def gate(row,result):
        seen.append(row.ordinal)
        assert result["source_readback_semantics"]!="bijective"
        assert len(result["xyz_m"])==6
        assert result["finite_refinement"]["incumbent"] is not None
        assert result["finite_refinement"]["initializer_used"]
        # A hot split side cannot be masked by an averaged source readback.
        import copy
        bad=copy.deepcopy(result)
        index=np.flatnonzero(bad["assembly_to_source"]==2)[0]
        bad["thermal"]["temperature_k"][index]=331.
        assert not finite_demand_gate(row,bad,temperature_cap_field="cap")
        return finite_demand_gate(row,result,temperature_cap_field="cap")
    policy={"stitch_stiffness_n_per_m":5.,"seam_conductance_w_per_k":2.,
        "refinement_policy":{"displacements_m":[[-.02,0.,0.],[.02,0.,0.]],
            "temperature_offsets_k":[-1.,1.],"thermal_scale_j_per_wk":.01}}
    with pytest.raises(ValueError,match="reference_area"):
        history_evaluator(rows,gate,lambda *_:[1.,1.],policy)
    evaluate=history_evaluator(rows,gate,lambda *_:[1.,1.],policy,split_load_policy="reference_area")
    report=evaluate("material",d,uv,[law]*2,[v,v],[1.,0.])
    assert report is not None and seen==[0,1]
    result=report["histories"][0]["result"]
    assert result["converged"]
    assert result["mechanical"]["response"]["extra_stored_energy_j"]>0
    assert result["mechanical"]["balance"]["max_free_component_n"]<=1e-7
    assert np.max(np.abs(result["thermal"]["free_residual_w"]))<=1e-8
    assert report["objective_j"]==report["history_energy_j"][0]

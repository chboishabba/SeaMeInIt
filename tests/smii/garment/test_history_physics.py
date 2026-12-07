import numpy as np
import pytest
from dataclasses import replace
from functools import partial

from smii.rom.aggregation import RomSample, aggregate_fields
from smii.rom.basis import KernelBasis, KernelProjector
from smii.garment.history_physics import (
    carrier_digest, bind_rom_histories, finite_demand_gate,
)
from smii.garment.full_suit_partition import FullSuitPartitioner
from smii.garment.joint_metric import MembraneLaw


def fixture():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    projector=KernelProjector(KernelBasis.from_arrays(np.ones((4,1)),vertices=v))
    samples=[RomSample("same",{"cap":[330.],"risk":[0.]},weight=1.),
             RomSample("same",{"cap":[330.],"risk":[1.]},weight=0.)]
    agg=aggregate_fields(samples,projector,field_keys=["cap","risk"])
    histories={}
    for i in range(2):
        free=np.zeros((4,3),dtype=bool)
        free[2,0]=True
        applied=np.zeros((4,3))
        applied[2,0]=.1
        histories[i,"same"]={"source_carrier_sha256":carrier_digest(v,f),
            "xyz_m":v.copy(),"applied_n":applied,"free_mask":free,
            "fixed_k":{0:300.,1:320.,3:300.},"heat_w":np.zeros(4),
            "separator":[2],"demand":{"cap":np.full(4,330.),"risk":np.full(4,i)}}
    return v,f,projector,agg,histories


def test_original_basis_and_all_history_coverage():
    v,f,p,a,h=fixture()
    bind=lambda agg,projector,history: bind_rom_histories(
        agg,projector,history,("cap","risk"),len(v),source_carrier_sha256=carrier_digest(v,f))
    rows=bind(a,p,h)
    assert [(r.ordinal,r.pose_id,r.weight) for r in rows]==[(0,"same",1.),(1,"same",0.)]
    np.testing.assert_array_equal(rows[1].demand["risk"]["absolute_error"],0.)
    with pytest.raises(ValueError,match="coverage"):
        bind(a,p,{(0,"same"):h[0,"same"]})
    wrong=KernelProjector(KernelBasis.from_arrays(np.ones((4,1))*2))
    with pytest.raises(ValueError,match="basis"):
        bind(a,wrong,h)
    with pytest.raises(ValueError,match="basis"):
        bind(replace(a,basis_matrix_sha256=None),p,h)
    h[1,"same"]["source_carrier_sha256"]="wrong"
    with pytest.raises(ValueError,match="different source carrier"):
        bind(a,p,h)


def test_whole_candidate_selection_solves_all_histories_before_weighting():
    v,f,p,a,h=fixture()
    law=lambda *_:MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)
    geom=lambda _,chart:chart.vertices[:,:2]
    seen=[]
    process=[]
    def gate(row,result):
        seen.append((row.ordinal,len(result["seam_source_edges"])))
        return finite_demand_gate(row,result,temperature_cap_field="cap",
            seam_risk_field="risk",seam_risk_threshold=.5,seam_footprint_radius_m=.01)
    def manufacturing(name,domain,result):
        process.append((name,len(domain.seam_pairs)))
        assert len(result["assembled_physics"]["histories"])==2
        # A consumer cannot replace the retained winning realization.
        result["score_j"]=99.
        return {"objective_cost_j":1.}
    pattern,report=FullSuitPartitioner().partition_from_rom_histories(
        v,f,a,p,h,("cap","risk"),[[(0,2)],[]],[],[("fabric",law,geom)],
        history_gate=gate,seam_weight_j_per_m=.2,max_relative_seam_mismatch=.01,
        process_evaluate=manufacturing,
        conductance_for_design=lambda name,domain,uv,laws:[1.]*len(laws))
    assert pattern is not None and report["selected_cut"]==()
    assert (1,1) in seen and (1,0) in seen
    assert process==[("fabric",0)]
    e=report["evaluation"]
    assert e["score_j"]==pytest.approx(1.+e["assembled_physics"]["history_energy_j"][0])
    assert e["movement_face_energy_j"]==()
    assert e["assembled_physics"]["histories"][1]["weight"]==0.
    assert e["assembled_physics"]["histories"][1]["result"]["converged"]


def test_builtin_line_force_and_temperature_gates_on_source_order():
    v,f,p,a,h=fixture()
    rows=bind_rom_histories(a,p,h,("cap","risk"),len(v),
                            source_carrier_sha256=carrier_digest(v,f))
    # Synthetic constant N/m on each face; risk is deliberately interpreted
    # as a line-force floor ONLY in this unit test.
    report={"converged":True,"source_xyz_m":v,"source_temperature_k":np.full(4,310.),
            "assembly_to_source":np.arange(4),"assembly":{"faces":f},
            "mechanical":{"response":{"current_line_force_n_per_m":np.broadcast_to(
                np.diag([2.,.1,0.]),(2,3,3))}},
            "seam_source_edges":((0,2),)}
    directions=np.array([[1.,0.],[1.,-1.]])
    assert finite_demand_gate(rows[1],report,temperature_cap_field="cap",
        line_force_floor_field="risk",source_directions=directions)
    assert not finite_demand_gate(rows[1],report,line_force_floor_field="risk",
        source_directions=np.array([[-1.,1.],[0.,1.]]))
    assert not finite_demand_gate(rows[1],report,seam_risk_field="risk",
        seam_risk_threshold=.5,seam_footprint_radius_m=.01)
    report["source_temperature_k"][0]=331.
    assert not finite_demand_gate(rows[1],report,temperature_cap_field="cap")

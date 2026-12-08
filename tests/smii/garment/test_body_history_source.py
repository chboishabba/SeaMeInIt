import numpy as np
import pytest
from smii.rom.basis import KernelBasis,KernelProjector
from smii.rom.aggregation import RomSample,aggregate_fields
from smii.meshing.body_cloth_map import BodyClothMap
from smii.meshing.common_refinement import build_common_refinement
from smii.garment.history_physics import carrier_digest
from smii.garment.body_history_source import produce_cloth_histories


def test_original_body_history_on_different_cloth_carrier_with_overlay_error():
    u=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    f=np.array([[0,1,2],[0,2,3]])
    b=np.column_stack((u,np.zeros(4)))
    t=np.vstack((u,[.3,.6]))
    tf=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
    c=np.column_stack((t,np.full(5,.1)))
    ids=np.array([0,0,0,1,1])
    weights=np.array([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.,0.,1.],[.4,.3,.3]])
    residual=np.tile([0.,0.,.1],(5,1))
    mapping=BodyClothMap.bind(b,f,c,ids,weights,residual,tolerance_m=1e-12)
    overlay=build_common_refinement(u,f,t,tf,chart_id="declared")
    p=KernelProjector(KernelBasis.from_arrays(np.eye(4),vertices=b))
    source=np.array([0.,0.,1.,0.])
    a=aggregate_fields([RomSample("same",{"risk":source},weight=1.),
                       RomSample("same",{"risk":2*source},weight=0.)],
                       p,field_keys=["risk"])
    rows={(i,"same"):{"source_carrier_sha256":carrier_digest(b,f),
                      "xyz_m":b+[0.,0.,.2*i],
                      "demand":{"risk":(i+1)*source}} for i in range(2)}
    def bc(key,body,cloth,demand):
        assert len(body)==4 and len(cloth)==5
        free=np.zeros((5,3),dtype=bool)
        free[4,0]=True
        return {"provenance":"explicit synthetic fixture","applied_n":np.zeros((5,3)),
                "free_mask":free,"heat_w":np.zeros(5),
                "fixed_k":{0:300.,1:300.,2:300.,3:300.},"separator":[4]}
    out=produce_cloth_histories(b,f,c,tf,mapping,a,p,rows,("risk",),bc,
                    reference_tolerance_m=1e-12,common_refinement=overlay)
    assert out["body_carrier_sha256"]!=out["cloth_carrier_sha256"]
    assert out["projector"].vertex_count==5
    assert out["bound"][1].weight==0.
    np.testing.assert_allclose(out["bound"][1].xyz_m,c+[0.,0.,.2])
    d=out["bound"][1].demand["risk"]
    assert np.max(d["transfer_error"])>0
    np.testing.assert_allclose(d["absolute_error"],d["transfer_error"],atol=1e-12)
    assert out["boundary_provenance"][1,"same"]=="explicit synthetic fixture"
    for i,j,bs,bt in overlay.cells:
        error=np.abs(bs@(2*source[f[i]])-bt@d["reconstructed"][tf[j]])
        assert np.all(error<=bt@d["absolute_error"][tf[j]]+1e-12)
    def missing_provenance(*args):
        r=bc(*args)
        del r["provenance"]
        return r
    with pytest.raises(ValueError,match="provenance"):
        produce_cloth_histories(b,f,c,tf,mapping,a,p,rows,("risk",),
            missing_provenance,reference_tolerance_m=1e-12,common_refinement=overlay)


def test_native_archive_reopens_original_ordinals_after_pda(tmp_path):
    from smii.rom.native_history import write_native_history,aggregate_native_history
    from smii.rom.gates import RomGate,CouplingRule
    b=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    rows=[{"pose_id":"same","weight":w,"vertices":b+[0.,0.,.1*i],
           "field":np.full(3,i,dtype=float),"metadata":{"source_ordinal":i}}
          for i,w in [(0,1.),(2,1.),(3,0.)]]
    native=[{"ordinal":1,"pose_id":"native_rejected","reason":"sampler_legality_filter","score":1.}]
    path=write_native_history(tmp_path/"native.npz",b,f,rows,native,
                             total_samples=4,provenance={"fixture":"native"})
    p=KernelProjector(KernelBasis.from_arrays(np.eye(3),vertices=b))
    out=aggregate_native_history(path,p,required_fields=("risk",),
        demand_provider=lambda key,pose,proxy:{"risk":proxy},
        observations_provider=lambda key,pose:{"block":key[0]==2},
        gate=RomGate([CouplingRule("block","synthetic PDA block",threshold=.5)]))
    a=out["aggregation"]
    assert a.total_samples==4 and a.sample_count==2
    assert [r.ordinal for r in a.movement_terms["risk"]]==[0,3]
    assert [r[0] for r in a.rejected_movements]==[1,2]
    assert a.rejection_report.rejected_samples==2
    assert set(out["body_histories"])=={(0,"same"),(3,"same")}
    np.testing.assert_array_equal(out["body_histories"][3,"same"]["xyz_m"],rows[2]["vertices"])
    assert a.movement_terms["risk"][1].effective_weight==0.


def test_native_gap_fatigue_and_singular_geometry_refusal(tmp_path):
    from smii.rom.native_history import write_native_history,aggregate_native_history
    from smii.rom.gates import RomGate,CouplingRule
    b=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    rows=[{"pose_id":"same","weight":1.,"vertices":b+[0.,0.,.1*i],
           "field":np.full(3,i,dtype=float),"metadata":{"source_ordinal":i}}
          for i in (0,2)]
    native=[{"ordinal":1,"pose_id":"native_rejected","reason":"sampler_legality_filter","score":1.}]
    path=write_native_history(tmp_path/"native.npz",b,f,rows,native,
                             total_samples=3,provenance={"fixture":"native"})
    p=KernelProjector(KernelBasis.from_arrays(np.eye(3),vertices=b))
    kw=dict(required_fields=("risk",),demand_provider=lambda key,pose,proxy:{"risk":proxy},
        observations_provider=lambda key,pose:{"seam_tear_risk":.5},
        gate=RomGate([CouplingRule("seam_tear_risk_dynamic","synthetic fatigue",threshold=.99)]))
    with pytest.raises(ValueError,match="fatigue clock"):
        aggregate_native_history(path,p,**kw)
    result=aggregate_native_history(path,p,sequence_policy="sampler_admitted",**kw)
    assert [t.ordinal for t in result["aggregation"].movement_terms["risk"]]==[0,2]
    assert "not elapsed-time" in result["pda_sequence_scope"]
    invalid=[{**rows[0],"vertices":np.zeros_like(b)},rows[1]]
    with pytest.raises(ValueError,match="singular native posed"):
        write_native_history(tmp_path/"bad.npz",b,f,invalid,native,
                             total_samples=3,provenance={"fixture":"native"})


def test_native_archive_to_independent_cloth_physical_history(tmp_path):
    from smii.rom.native_history import write_native_history,aggregate_native_history
    from smii.rom.gates import RomGate,CouplingRule
    from smii.garment.history_physics import history_evaluator,finite_demand_gate
    from smii.garment.cut_domain import materialize_cut_domain
    from smii.garment.joint_metric import MembraneLaw
    b=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    c=np.array([[0.,0.,.1],[1.,0.,.1],[0.,1.,.1],[.3,.3,.1]])
    cf=np.array([[0,1,3],[1,2,3],[2,0,3]])
    mapping=BodyClothMap.bind(b,f,c,np.zeros(4,dtype=int),
        np.array([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[.4,.3,.3]]),
        np.tile([0.,0.,.1],(4,1)),tolerance_m=1e-12)
    overlay=build_common_refinement(b[:,:2],f,c[:,:2],cf,chart_id="explicit_triangle")
    rows=[{"pose_id":"same","weight":float(i==0),"vertices":b+[0.,0.,.1*i],
           "field":np.full(3,i,dtype=float),"metadata":{"source_ordinal":i}}
          for i in (0,2,3)]
    native=[{"ordinal":1,"pose_id":"native_rejected","reason":"sampler_legality_filter","score":1.}]
    path=write_native_history(tmp_path/"native.npz",b,f,rows,native,
                             total_samples=4,provenance={"fixture":"native"})
    p=KernelProjector(KernelBasis.from_arrays(np.eye(3),vertices=b))
    source=aggregate_native_history(path,p,required_fields=("cap",),
        demand_provider=lambda key,pose,proxy:{"cap":np.full(3,330.)},
        observations_provider=lambda key,pose:{"block":key[0]==2},
        gate=RomGate([CouplingRule("block","synthetic PDA block",threshold=.5)]))
    def bc(key,body,cloth,demand):
        free=np.zeros((4,3),dtype=bool)
        free[3,0]=True
        load=np.zeros((4,3))
        load[3,0]=.01
        return {"provenance":"synthetic independent boundary fixture","applied_n":load,
            "free_mask":free,"fixed_k":{0:300.,1:310.,2:300.},"heat_w":np.zeros(4),"separator":[3]}
    cloth=produce_cloth_histories(b,f,c,cf,mapping,source["aggregation"],p,
        source["body_histories"],("cap",),bc,reference_tolerance_m=1e-12,
        common_refinement=overlay)
    bound=cloth["bound"]
    assert [row.ordinal for row in bound]==[0,3]
    assert [row.weight for row in bound]==[1.,0.]
    law=MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)
    d=materialize_cut_domain(c,cf,[])
    uv=tuple(ch.vertices[:,:2] for ch in d.charts)
    seen=[]
    def gate(row,result):
        seen.append(row.ordinal)
        return finite_demand_gate(row,result,temperature_cap_field="cap")
    evaluate=history_evaluator(bound,gate,lambda *_:[1.]*3)
    report=evaluate("material",d,uv,[law]*3,[r.xyz_m for r in bound],[1.,0.])
    assert report is not None and seen==[0,3]
    assert report["histories"][1]["weight"]==0.
    assert report["histories"][1]["result"]["converged"]
    assert report["objective_j"]==report["history_energy_j"][0]

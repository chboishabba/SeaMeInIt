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

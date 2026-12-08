import numpy as np
import pytest
from smii.meshing.registered_body_transport import RegisteredBodyTransport,RegisteredBodyAtlas


def test_registered_closed_body_atlas_reopens_refined_face_and_refuses_bad_overlap():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    f=np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]])
    x=np.vstack((v,v[f[0]].mean(axis=0)))
    g=np.array([[0,2,4],[2,1,4],[1,0,4],*f[1:]])
    charts=[]
    uv=np.array([[0.,0.],[1.,0.],[0.,1.]])
    for i in range(4):
        sf=np.array([i])
        tf=np.arange(3) if i==0 else np.array([i+2])
        a=np.unique(f[sf])
        b=np.unique(g[tf])
        su=np.empty((len(a),2))
        su[np.searchsorted(a,f[i])]=uv
        tu=np.array([su[np.searchsorted(a,j)] if j!=4 else uv.mean(axis=0) for j in b])
        p=RegisteredBodyTransport.bind(v[a],np.searchsorted(a,f[sf]),x[b],
            np.searchsorted(b,g[tf]),su,tu,chart_id=str(i),provenance="synthetic face atlas",
            max_offset_m=1e-9,min_stretch=.5,max_stretch=2.)
        charts.append((sf,tf,p))
    policy=dict(geometry_tolerance_m=1e-9,proxy_tolerance=1e-9,min_stretch=.5,max_stretch=2.)
    atlas=RegisteredBodyAtlas.bind(v,f,x,g,charts,**policy)
    posed=v@np.diag([1.1,.9,1.2])+[.2,.3,.4]
    np.testing.assert_allclose(atlas.pose(posed),x@np.diag([1.1,.9,1.2])+[.2,.3,.4],atol=1e-12)
    np.testing.assert_allclose(atlas.proxy(v[:,0]),x[:,0],atol=1e-12)
    assert len(atlas.evidence()["patches"])==4
    with pytest.raises(ValueError,match="cover both carriers"):
        RegisteredBodyAtlas.bind(v,f,x,g,charts[:-1],**policy)
    sf,tf,p=charts[-1]
    wrong=RegisteredBodyTransport.bind(p.native_vertices,p.native_faces,p.target_vertices,
        p.target_faces,p.overlay.source_uv,np.roll(p.overlay.target_uv,1,axis=0),
        chart_id="wrong",provenance="deliberately incorrect synthetic chart",
        max_offset_m=2.,min_stretch=.5,max_stretch=2.)
    with pytest.raises(ValueError,match="shared material address disagreement"):
        RegisteredBodyAtlas.bind(v,f,x,g,charts[:-1]+[(sf,tf,wrong)],**policy)


def test_whole_pose_overlay_catches_between_vertex_error():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    g=np.array([[0,1,3],[1,2,3]])
    reg=RegisteredBodyTransport.bind(v,f,v,g,v[:,:2],v[:,:2],
        chart_id="opposite diagonals",provenance="synthetic shared material",
        max_offset_m=1e-9,max_pose_offset_m=.01,min_stretch=.1,max_stretch=3.)
    p=v.copy()
    p[2,2]=.2
    np.testing.assert_allclose(reg.anchors.geometry(p),p,atol=1e-12)
    with pytest.raises(ValueError,match="whole-chart posed offset"):
        reg.pose(p)
    with pytest.raises(ValueError,match="source changed"):
        reg.validate_native(v,f[::-1])


def build_case(work_dir):
    from pathlib import Path
    from runpy import run_path
    base=run_path(str(Path(__file__).with_name('test_public_native_acceptance.py')))['build_case']
    from smii.rom.native_history import read_native_history
    from smii.rom.basis import KernelBasis,KernelProjector
    from smii.meshing.body_cloth_map import BodyClothMap
    from smii.meshing.common_refinement import build_common_refinement
    case=base(work_dir)
    native=read_native_history(case["archive"])
    v,f=native["neutral_vertices"],native["native_faces"]
    cloth=case["cloth_vertices"]
    g=case["cloth_faces"]
    x=cloth.copy()
    x[:,2]=.02
    reg=RegisteredBodyTransport.bind(v,f,x,g,v[:,:2],x[:,:2],
        chart_id="native_to_person",provenance="synthetic registered remesh",
        max_offset_m=.021,min_stretch=.9,max_stretch=1.1)
    case["registered_transport"]=reg
    case["projector"]=KernelProjector(KernelBasis.from_arrays(np.eye(4),vertices=x))
    case["correspondence"]=BodyClothMap.bind(x,g,cloth,np.array([0,0,1,0]),
        np.array([[1.,0.,0.],[0.,1.,0.],[0.,1.,0.],[0.,0.,1.]]),
        np.tile([0.,0.,.08],(4,1)),tolerance_m=1e-12)
    case["common_refinement"]=build_common_refinement(x[:,:2],g,cloth[:,:2],g,chart_id="person_to_cloth")
    def demand(key,pose,proxy):
        assert len(proxy)==4
        return {"cap":np.full(4,330.)}
    case["demand_provider"]=demand
    return case


def test_public_registered_native_to_independent_cloth(tmp_path):
    from smii.garment.full_suit_partition import FullSuitPartitioner,export_selected_pattern
    case=build_case(tmp_path)
    case.pop("scope")
    observed=[]
    original=case["demand_provider"]
    def record(key,pose,proxy):
        observed.append((key[0],len(pose),float(pose[0,2])))
        return original(key,pose,proxy)
    case["demand_provider"]=record
    pattern,report=FullSuitPartitioner().partition_from_native_history(**case)
    assert pattern is not None and report["selected_material_design"]=="a"
    assert [r[:2] for r in observed]==[(0,4),(2,4),(3,4)]
    np.testing.assert_allclose([r[2] for r in observed],[.02,.22,.32])
    assert report["registered_body_transport"]["target_carrier_sha256"]==report["body_carrier_sha256"]
    assert [r[0] for r in report["original_rejected_movements"]]==[1,2]
    paths=export_selected_pattern(pattern,report,tmp_path/"registered")
    import json
    assert json.loads(paths["manifest"].read_text())["registered_body_transport"]==report["registered_body_transport"]
    with np.load(paths["assembly"],allow_pickle=False) as data:
        np.testing.assert_array_equal(data["ordinal"],[0,3])
        np.testing.assert_array_equal(data["weight"],[1.,0.])


def test_registered_bounded_worker_keeps_lineage(tmp_path):
    import json
    from pathlib import Path
    from smii.pipelines.native_acceptance import run_bounded
    target=tmp_path/"registered-run"
    assert run_bounded(Path(__file__),target,timeout_s=90)==0
    checkpoint=json.loads((target/"checkpoint.json").read_text())
    manifest=json.loads((target/"selected"/"manifest.json").read_text())
    assert checkpoint["phase"]=="complete"
    assert checkpoint["registered_body_transport"]==manifest["registered_body_transport"]
    assert checkpoint["zero_weight_count"]==1

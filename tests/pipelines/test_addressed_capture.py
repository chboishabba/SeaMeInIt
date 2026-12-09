import numpy as np
import pytest
from types import SimpleNamespace
from smii.pipelines.addressed_capture import PartUVAtlas, PinholeVisibility, carrier_id, bind_depth_capture


def fixture():
    v=np.array([[0.,0.,2.],[1.,0.,3.],[0.,1.,4.],[1.,1.,3.]])
    f=np.array([[0,1,2],[1,3,2]])
    h=carrier_id(v,f)
    u=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    charts=[SimpleNamespace(carrier_id=h,source_face=i,source_corners=tuple(row[::-1]),xy=u[row[::-1]]) for i,row in enumerate(f)]
    camera=SimpleNamespace(K=np.array([[200.,0.,200.],[0.,200.,200.],[0.,0.,1.]]),R=np.eye(3),t=np.zeros(3),distortion=np.zeros(5),image_size=(400,400))
    return v,f,h,charts,camera


def project(v):
    return 200*v[:2]/v[2]+200


def test_part_uv_glue_and_order():
    v,f,h,c,cam=fixture(); atlas=PartUVAtlas(v,f,c,[1,1],expected_carrier_id=h)
    a=atlas.resolve(1,[.2,.3]); assert a.face_id==0
    np.testing.assert_allclose(a.barycentric,[.5,.2,.3])
    a=atlas.resolve(1,[.5,.5]); assert a.face_id==0
    np.testing.assert_allclose(a.barycentric,[0,.5,.5])
    with pytest.raises(ValueError,match='outside'): atlas.resolve(1,[1.1,.4])
    with pytest.raises(ValueError,match='carrier mismatch'): PartUVAtlas(v,f,c,[1,1],expected_carrier_id='bad')


def test_non_glued_overlap_refused():
    v,f,h,c,cam=fixture(); c[1].xy=c[0].xy.copy()
    atlas=PartUVAtlas(v,f,c,[1,1],expected_carrier_id=h)
    with pytest.raises(ValueError,match='ambiguous'): atlas.resolve(1,[.2,.3])


def test_perspective_roundtrip_and_shared_edge():
    v,f,h,c,cam=fixture(); atlas=PartUVAtlas(v,f,c,[1,1],expected_carrier_id=h); vis=PinholeVisibility(v,f,cam)
    rng=np.random.default_rng(369)
    for _ in range(100):
        w=rng.dirichlet(np.ones(3)); a=atlas.resolve(1,w[1:]); point=w@v[f[0]]
        px,z=vis.reopen(a,project(point),pixel_tolerance=1e-9)
        np.testing.assert_allclose(vis.scan_points([px],[z])[0],point,atol=1e-12)
    a=atlas.resolve(1,[.5,.5]); vis.reopen(a,project(a.barycentric@v[f[a.face_id]]),pixel_tolerance=1e-9)


def test_occlusion_and_equal_depth_refusal():
    v,f,h,c,cam=fixture(); atlas=PartUVAtlas(v,f,c,[1,1],expected_carrier_id=h)
    a=atlas.resolve(1,[.2,.3]); px=project(a.barycentric@v[f[0]])
    for factor,word in [(.5,'occluded'),(1.,'equal-depth')]:
        vis=PinholeVisibility(np.vstack((v,factor*v[f[0]])),np.vstack((f,[4,5,6])),cam)
        with pytest.raises(ValueError,match=word): vis.reopen(a,px,pixel_tolerance=1e-9)


def test_depth_binding_and_gates():
    v,f,h,c,cam=fixture(); atlas=PartUVAtlas(v,f,c,[1,1],expected_carrier_id=h); vis=PinholeVisibility(v,f,cam)
    uv=np.array([[.2,.3],[.4,.2]]); points=np.array([atlas.resolve(1,u).barycentric@v[f[0]] for u in uv]); pixels=np.array([project(p) for p in points])
    out=bind_depth_capture(atlas,vis,'scan-A',[1,1],uv,pixels,points[:,2],[.01,.01],pixel_tolerance=1e-9)
    np.testing.assert_allclose(out['points_m'],points); assert out['capture_id']=='scan-A'
    with pytest.raises(ValueError,match='budget'): bind_depth_capture(atlas,vis,'scan-A',[1,1],uv,pixels,points[:,2],[.01,.01],pixel_tolerance=1e-9,max_checks=1)
    with pytest.raises(ValueError,match='reprojection'): vis.reopen(atlas.resolve(1,uv[0]),pixels[0]+10,pixel_tolerance=1.)
    with pytest.raises(ValueError,match='near plane'): PinholeVisibility(v-[0,0,3],f,cam)
    with pytest.raises(ValueError,match='incidence'): bind_depth_capture(atlas,PinholeVisibility(v,f[::-1],cam),'scan-A',[1,1],uv,pixels,points[:,2],[.01,.01],pixel_tolerance=1e-9)


def test_existing_sparse_scan_fit_and_independent_holdout():
    from smii.meshing.material_atlas import MaterialChart
    from smii.pipelines.addressed_scan import UVDepthCapture, fit_uv_depth_scan
    v,f,h,c,cam=fixture()
    atlas=PartUVAtlas(v,f,[MaterialChart(a.carrier_id,a.source_face,a.source_corners,a.xy) for a in c],[1,1],expected_carrier_id=h)
    truth=v.copy(); truth[:3,2]+=[.006,.009,.012]
    def capture(name,shift,uv):
        camera=SimpleNamespace(**vars(cam)); camera.t=np.array([shift,0.,0.])
        p=np.array([atlas.resolve(1,u).barycentric@truth[f[0]] for u in uv])+camera.t
        pixels=np.array([project(x) for x in p])
        return UVDepthCapture(name,camera,np.ones(len(uv),dtype=int),np.array(uv),pixels,p[:,2],np.full(len(uv),.0001),1.)
    a=capture('train',0.,[[.1,.1],[.7,.1],[.1,.7]])
    b=capture('holdout',.04,[[.2,.2],[.5,.2],[.2,.5]])
    policy=dict(provenance='synthetic independent camera fixture',max_displacement_m=.05,min_stretch=.9,max_stretch=1.1,ridge_weight=.01,smooth_weight=.01)
    result=fit_uv_depth_scan(v,f,atlas,[a],[b],max_checks_per_capture=1000,**policy)
    assert result['promotion']==0 and result['atlas_carrier_id']==h
    assert result['unobserved_vertex_ids'].tolist()==[3]
    np.testing.assert_allclose(result['vertices_m'],truth,atol=1e-8)
    assert max(result['holdout_error_m'])<1e-8
    assert len(result['fitted_visibility'])==2
    with pytest.raises(ValueError,match='unique independent'): fit_uv_depth_scan(v,f,atlas,[a],[a],max_checks_per_capture=1000,**policy)
    with pytest.raises(ValueError,match='both visibility'): fit_uv_depth_scan(v,f,atlas,[a],[b],max_checks_per_capture=15,**policy)


def test_fitted_visibility_rejects_new_occluder():
    from smii.meshing.material_atlas import MaterialChart
    from smii.pipelines.addressed_scan import UVDepthCapture, fit_uv_depth_scan
    _,_,_,_,cam=fixture()
    v=np.array([[0.,0.,3.],[.6,0.,3.],[0.,.6,3.],[.9,0.,2.],[1.5,0.,2.],[.9,.6,2.]])
    f=np.array([[0,1,2],[3,4,5]]); h=carrier_id(v,f)
    atlas=PartUVAtlas(v,f,[MaterialChart(h,i,tuple(row),[[0,0],[1,0],[0,1]]) for i,row in enumerate(f)],[1,2],expected_carrier_id=h)
    truth=v.copy(); truth[3:,0]-=.9
    def capture(name,uv):
        parts=np.repeat([1,2],len(uv)); coords=np.tile(uv,(2,1))
        points=np.array([atlas.resolve(int(p),u).barycentric@truth[f[int(p)-1]] for p,u in zip(parts,coords)])
        return UVDepthCapture(name,cam,parts,coords,np.array([project(x) for x in points]),points[:,2],np.full(len(points),.001),100.)
    a=capture('train',[[.1,.1],[.7,.1],[.1,.7]])
    b=capture('holdout',[[.2,.2],[.5,.2],[.2,.5]])
    with pytest.raises(ValueError,match='occluded'):
        fit_uv_depth_scan(v,f,atlas,[a],[b],max_checks_per_capture=1000,provenance='synthetic moving occluder',max_displacement_m=1.,min_stretch=.9,max_stretch=1.1,ridge_weight=.0001,smooth_weight=0.)


def test_densepose_mat_loader_seam_duplicates_and_missing_face(tmp_path):
    import hashlib
    from scipy.io import savemat
    from smii.pipelines.addressed_capture import load_densepose_atlas
    v,f,h,c,cam=fixture(); path=tmp_path/'UV_Processed.mat'
    table=dict(All_Faces=[[1,2,3],[4,5,6]],All_FaceIndices=[[1,1]],All_vertices=[[1,2,3,2,4,3]],
        All_U_norm=[[0,1,0,1,1,0]],All_V_norm=[[0,0,1,0,1,1]])
    savemat(path,table); digest=hashlib.sha256(path.read_bytes()).hexdigest()
    atlas=load_densepose_atlas(path,v,f,expected_carrier_id=h,expected_atlas_sha256=digest)
    assert atlas.atlas_sha256==digest and len(atlas.unmapped_face_ids)==0
    np.testing.assert_allclose(atlas.resolve(1,[.5,.5]).barycentric,[0,.5,.5])
    with pytest.raises(ValueError,match='hash'): load_densepose_atlas(path,v,f,expected_carrier_id=h,expected_atlas_sha256='bad')
    other=np.array([[0,1,2],[0,3,2]])
    with pytest.raises(ValueError,match='absent'): load_densepose_atlas(path,v,other,expected_carrier_id=carrier_id(v,other),expected_atlas_sha256=digest)
    table['All_Faces']=[[1,2,3]]; table['All_FaceIndices']=[[1]]
    savemat(path,table); digest=hashlib.sha256(path.read_bytes()).hexdigest()
    atlas=load_densepose_atlas(path,v,f,expected_carrier_id=h,expected_atlas_sha256=digest)
    assert atlas.unmapped_face_ids.tolist()==[1]

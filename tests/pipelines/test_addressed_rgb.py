import numpy as np
import pytest
from types import SimpleNamespace
from smii.pipelines.addressed_capture import PartUVAtlas, PinholeVisibility, carrier_id
from smii.pipelines.addressed_rgb import triangulate_point, UVRGBView, UVRGBGroup, fit_uv_rgb_scan
from smii.meshing.material_atlas import MaterialChart


def camera(baseline):
    return SimpleNamespace(K=np.array([[800.,0.,400.],[0.,800.,400.],[0.,0.,1.]]),R=np.eye(3),t=np.array([-baseline,0.,0.]),distortion=np.zeros(5),image_size=(800,800))


def fixture():
    v=np.array([[0.,0.,2.],[.3,0.,2.],[0.,.3,2.],[.3,.3,2.]])
    f=np.array([[0,1,2],[1,3,2]]); h=carrier_id(v,f)
    uv=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    atlas=PartUVAtlas(v,f,[MaterialChart(h,i,tuple(row),uv[row]) for i,row in enumerate(f)],[1,1],expected_carrier_id=h)
    return v,f,atlas


def project(p,c):
    x=p@c.R.T+c.t
    return x[...,:2]/x[...,2,None]*np.diag(c.K)[:2]+c.K[:2,2]


def test_finite_domain_ellipsoid_contains_noisy_truth():
    v,f,_=fixture(); cams=[camera(0),camera(.2),camera(-.2)]; views=[PinholeVisibility(v,f,c) for c in cams]
    rng=np.random.default_rng(369)
    for _ in range(200):
        truth=np.array([.1,.1,2.])+rng.uniform(-.05,.05,3)
        noise=rng.normal(size=(3,2)); noise*=.25/np.linalg.norm(noise,axis=1,keepdims=True)
        pixels=np.array([project(truth,c) for c in cams])+noise
        out=triangulate_point(views,pixels,[1.]*3,[[1.8,2.2]]*3,max_radius_m=.1)
        diff=truth-out['point_m']
        assert np.linalg.norm(diff)<=out['radius_m']+1e-12
        assert np.linalg.norm(out['principal_directions'].T@diff/out['principal_radii_m'])<=1+1e-12


def test_baseline_and_rank_refusal():
    v,f,_=fixture(); point=np.array([.1,.1,2.]); bounds=[[1.8,2.2]]*2
    def run(b,limit):
        cams=[camera(0),camera(b)]
        return triangulate_point([PinholeVisibility(v,f,c) for c in cams],[project(point,c) for c in cams],[.5,.5],bounds,max_radius_m=limit)
    assert run(.3,1.)['radius_m']<run(.03,1.)['radius_m']/9
    with pytest.raises(ValueError,match='rank'): run(0.,1.)
    with pytest.raises(ValueError,match='metric budget'): run(.001,.03)


def test_inconsistent_pixels_and_depth_refused():
    v,f,_=fixture(); cams=[camera(0),camera(.3)]; views=[PinholeVisibility(v,f,c) for c in cams]
    px=np.array([project(np.array([.1,.1,2.]),c) for c in cams])
    with pytest.raises(ValueError,match='depth domain'): triangulate_point(views,px,[.5,.5],[[1.,1.5]]*2,max_radius_m=1.)
    px[1,1]+=20
    with pytest.raises(ValueError,match='pixel envelope'): triangulate_point(views,px,[.5,.5],[[1.,3.]]*2,max_radius_m=1.)


def groups(truth,atlas):
    def group(name,bases,uv):
        uv=np.array(uv); points=np.array([atlas.resolve(1,u).barycentric@truth[atlas.faces[0]] for u in uv]); n=len(uv)
        return UVRGBGroup(name,tuple(UVRGBView(name+str(i),c,np.ones(n,dtype=int),uv.copy(),project(points,c),np.full(n,.1),np.tile([1.8,2.2],(n,1)),3.) for i,c in enumerate(map(camera,bases))))
    return group('train',[0.,.3],[[.1,.1],[.7,.1],[.1,.7]]),group('hold',[-.25,.25],[[.2,.2],[.5,.2],[.2,.5]])


def fit(v,f,atlas,a,b,**overrides):
    policy=dict(max_checks=1000,max_point_radius_m=.02,provenance='synthetic RGB fixture',max_displacement_m=.05,min_stretch=.9,max_stretch=1.1,ridge_weight=.01,smooth_weight=.01)
    return fit_uv_rgb_scan(v,f,atlas,[a],[b],**(policy|overrides))


def test_rgb_only_inverse_and_holdout():
    v,f,atlas=fixture(); truth=v.copy(); truth[:3,2]+=[.006,.009,.012]; a,b=groups(truth,atlas)
    out=fit(v,f,atlas,a,b)
    np.testing.assert_allclose(out['vertices_m'],truth,atol=1e-7)
    assert out['unobserved_vertex_ids'].tolist()==[3] and out['promotion']==0
    assert max(out['holdout_error_m'])<1e-7
    assert len(out['triangulation'])==2
    with pytest.raises(ValueError,match='independent capture'): fit(v,f,atlas,a,a)
    with pytest.raises(ValueError,match='aggregate visibility'): fit(v,f,atlas,a,b,max_checks=1)


def test_mismatched_material_and_original_pixel_gate():
    from dataclasses import replace
    v,f,atlas=fixture(); truth=v.copy(); truth[:3,2]+=[.006,.009,.012]; a,b=groups(truth,atlas)
    uv=a.views[1].uv.copy(); uv[0,0]+=.0001
    broken=replace(a,views=(a.views[0],replace(a.views[1],uv=uv)))
    with pytest.raises(ValueError,match='identical material stencil'): fit(v,f,atlas,broken,b)
    # A strong ridge can give a point inside the metric outer ball but
    # outside the original pixel envelopes; the final gate must reject it.
    with pytest.raises(ValueError,match='pixel envelope'): fit(v,f,atlas,a,b,ridge_weight=1e4)

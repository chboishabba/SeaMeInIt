import numpy as np
import pytest
from dataclasses import replace
from smii.pipelines.addressed_rgb import UVRGBView
from smii.pipelines.direct_capture import UVNormalView, photometric_rgb_view, fit_direct_capture
from test_addressed_rgb import fixture, camera, project, groups


def fit(v,f,atlas,a,b,**kw):
    policy=dict(provenance='synthetic direct capture',max_displacement_m=.05,min_stretch=.9,max_stretch=1.1,ridge_weight=.01,smooth_weight=.01,max_checks=1000)
    return fit_direct_capture(v,f,atlas,a,b,**(policy|kw))


def test_direct_unmatched_rosters():
    v,f,atlas=fixture(); truth=v.copy(); truth[:3,2]+=[.006,.009,.012]; a,b=groups(truth,atlas)
    view=a.views[1]; uv=np.array([[.12,.19],[.67,.15],[.1,.65],[.21,.31]])
    p=np.array([atlas.resolve(1,u).barycentric@truth[f[0]] for u in uv])
    view=replace(view,parts=np.ones(4,dtype=int),uv=uv,pixels=project(p,view.camera),pixel_error_px=np.full(4,.1),depth_bounds_m=np.tile([1.8,2.2],(4,1)))
    out=fit(v,f,atlas,[a.views[0],view],b.views)
    np.testing.assert_allclose(out['vertices_m'],truth,atol=1e-7)
    assert out['unobserved_vertex_ids'].tolist()==[3] and out['promotion']==0
    assert out['pixel_row_rank']==out['combined_row_rank']==9
    assert max(max(x['pixel_error_px']) for x in out['holdout'])<1e-5


def normal_fixture():
    v,f,atlas=fixture(); truth=v.copy(); truth[:3,2]+=[-.006,0,.006]
    n=np.cross(truth[1]-truth[0],truth[2]-truth[0]); n/=np.linalg.norm(n)
    uv=np.array([[1/3,1/3]]); ad=atlas.resolve(1,uv[0]); p=ad.barycentric@truth[f[0]]
    def make(name,b):
        c=camera(b); return UVRGBView(name,c,np.array([1]),uv.copy(),project(p[None],c),np.array([.1]),np.array([[1.8,2.2]]),3.)
    a=[make('train0',0.),make('train1',.3)]; b=[make('hold0',-.3),make('hold1',.15)]
    L=np.array([[.6,0,.8],[-.6,0,.8],[0,.6,.8],[0,-.6,.8]])
    def normal(view):
        return photometric_rgb_view(view,L,(L@(.5*n))[None],np.full((1,4),.0001),lighting_capture_ids=tuple(view.capture_id+'-light'+str(i) for i in range(4)),angular_model_error_rad=[.0001])
    return v,f,atlas,truth,n,a,b,normal(a[0]),normal(b[0])


def test_photometric_normal_recovers_tilt():
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture()
    base=fit(v,f,atlas,a,b)
    np.testing.assert_allclose(base['vertices_m'],v,atol=1e-10)
    out=fit(v,f,atlas,[na,a[1]],[nb,b[1]])
    assert out['pixel_row_rank']==3 and out['combined_row_rank']==5
    assert np.max(np.linalg.norm(out['vertices_m']-truth,axis=1))<.0004
    assert out['holdout'][0]['normal_error_rad'][0]<nb.angular_radius_rad[0]
    assert out['unobserved_vertex_ids'].tolist()==[3]


def test_heldout_normals_are_not_training_and_wrong_direction_refused():
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture()
    with pytest.raises(ValueError,match='normal cone'): fit(v,f,atlas,a,[nb,b[1]])
    wrong=replace(nb,normals_world=-nb.normals_world)
    with pytest.raises(ValueError,match='normal cone'): fit(v,f,atlas,[na,a[1]],[wrong,b[1]])
    with pytest.raises(ValueError,match='identities'): fit(v,f,atlas,[na,a[1]],[replace(nb,lighting_capture_ids=na.lighting_capture_ids),b[1]])


def test_budget_and_boundary_refusal():
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture()
    with pytest.raises(ValueError,match='dense solver budget'): fit(v,f,atlas,a,b,max_free_vertices=2)
    with pytest.raises(ValueError,match='visibility budget'): fit(v,f,atlas,a,b,max_checks=1)
    uv=np.array([[0.,.5]]); ad=atlas.resolve(1,uv[0]); p=ad.barycentric@v[f[0]]
    with pytest.raises(ValueError,match='strict interior'): fit(v,f,atlas,[replace(na,uv=uv,pixels=project(p[None],na.camera)),a[1]],b)


def test_active_pixel_cone_and_inconsistent_refusal():
    v,f,atlas=fixture(); c=camera(0.); uv=np.array([[0.,0.]]); p=project(v[[0]],c)
    def obs(name,offset):
        return UVRGBView(name,c,np.array([1]),uv.copy(),p+np.array([offset,0]),np.array([1.]),np.array([[1.9,2.1]]),3.)
    a=[obs('t'+str(i),d) for i,d in enumerate([0,0,0,1.8])]
    out=fit(v,f,atlas,a,[obs('h',.9)],ridge_weight=1000.)
    assert out['iterations']>1
    assert all(r['pixel_error_px'][0]<=1. for r in out['training'])
    assert out['training_pairwise_axis_bound_m'][0,2]==pytest.approx(.1)
    with pytest.raises(ValueError,match='optimizer unresolved|pixel envelope'):
        fit(v,f,atlas,a[:3]+[obs('t3',2.5)],[obs('h',.9)],ridge_weight=1000.)


def test_remaining_tangent_fibre_and_pairwise_bounds():
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture()
    base=fit(v,f,atlas,a,b); out=fit(v,f,atlas,[na,a[1]],[nb,b[1]])
    assert np.max(out['training_pairwise_axis_bound_m'][:3,2])<.02
    assert np.all(base['training_pairwise_axis_bound_m'][:3,2]==.1)
    assert np.all(out['training_pairwise_axis_bound_m'][:3,:2]==.1)
    # Same centroid and oriented plane; arbitrary in-plane displacement
    # pair gives the same original pixels and normals (not merely a Jacobian).
    rng=np.random.default_rng(369); e=truth[1]-truth[0]; e/=np.linalg.norm(e)
    h=np.cross(n,e)
    for _ in range(100):
        d=rng.uniform(-.008,.008,(2,2))@np.stack((e,h))
        x=truth.copy(); x[0]+=d[0]; x[1]+=d[1]; x[2]-=d.sum(0)
        assert np.max(np.linalg.norm(x-v,axis=1))<.05
        cx=np.cross(x[1]-x[0],x[2]-x[0]); cx/=np.linalg.norm(cx)
        np.testing.assert_allclose(cx,n,atol=1e-12)
        np.testing.assert_allclose(x[:3].mean(0),truth[:3].mean(0),atol=1e-12)
        assert np.all(np.abs(x-truth)<=out['training_pairwise_axis_bound_m']+1e-12)


def test_active_normal_cone_with_competing_prior():
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture()
    radius=.01
    aa=replace(na,angular_radius_rad=np.array([radius])); bb=replace(nb,angular_radius_rad=np.array([radius]))
    out=fit(v,f,atlas,[aa,a[1]],[bb,b[1]],ridge_weight=1e5)
    assert out['iterations']>1
    angle=out['training'][0]['normal_error_rad'][0]
    assert .99*radius<angle<=radius

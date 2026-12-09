import numpy as np
import pytest
from smii.pipelines.photometric_capture import reflectance_rows,reflectance_bounds,srgb8_linear_intervals,photometric_normal


def test_metamer_current_rgb_not_fullbright():
    A=np.array([[1.,1.]])
    r=reflectance_bounds(A,[1.],[1.],[[1.,1.],[1.,0.]])
    np.testing.assert_allclose(r['lower'],[1.,0.]); np.testing.assert_allclose(r['upper'],[1.,1.])
    r=reflectance_bounds(np.vstack((A,[1.,0.])),[1.,.2],[1.,.2],[[1.,0.]])
    np.testing.assert_allclose(r['lower'],[.2]); np.testing.assert_allclose(r['upper'],[.2])


def test_random_target_enclosure():
    rng=np.random.default_rng(369)
    for _ in range(50):
        W=rng.random((3,8)); E=rng.random((2,8)); A=reflectance_rows(W,E); rho=rng.random(8)
        y=A@rho; e=.01; T=rng.normal(size=(4,8))
        out=reflectance_bounds(A,y-e,y+e,T)
        assert np.all(T@rho>=out['lower']-1e-10) and np.all(T@rho<=out['upper']+1e-10)
        # Independent random points in measurement domain where feasible.
        for _ in range(10):
            x=np.clip(rho+rng.normal(0,.001,8),0,1)
            if np.all(np.abs(A@x-y)<=e):
                assert np.all(T@x>=out['lower']-1e-10) and np.all(T@x<=out['upper']+1e-10)


def test_fullbright_refusal_and_quantization():
    with pytest.raises(ValueError,match='infeasible'): reflectance_bounds([[1.]], [2.],[3.],[[1.]])
    c=np.arange(1,255); lo,hi=srgb8_linear_intervals(c)
    def encode(x): return np.floor(255*np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)+.5)
    np.testing.assert_array_equal(encode((lo+hi)/2),c)
    with pytest.raises(ValueError,match='clipped'): srgb8_linear_intervals([0,255])


def test_normal_bound_and_degeneracy():
    L=np.array([[.6,0,.8],[-.6,0,.8],[0,.6,.8],[0,-.6,.8]])
    rng=np.random.default_rng(77)
    for _ in range(100):
        n=np.r_[rng.uniform(-.2,.2,2),1.]; n/=np.linalg.norm(n); rho=.5
        y=L@(rho*n)+rng.uniform(-.001,.001,4)
        r=photometric_normal(L,y,np.full(4,.002))
        assert np.arccos(np.clip(n@r['normal'],-1,1))<=r['angular_radius_rad']+1e-12
        assert r['albedo_interval'][0]<=rho<=r['albedo_interval'][1]
    with pytest.raises(ValueError,match='rank'): photometric_normal(np.ones((3,3)),np.ones(3),np.full(3,.01))
    with pytest.raises(ValueError,match='direction'): photometric_normal(L,np.zeros(4),np.ones(4)*.01)


def test_addressed_relighting():
    from smii.pipelines.addressed_capture import PinholeVisibility
    from smii.pipelines.photometric_capture import addressed_reflectance
    from test_addressed_rgb import fixture, camera, project
    v,f,atlas=fixture(); cams=[camera(0),camera(.3)]
    views=[PinholeVisibility(v,f,c) for c in cams]
    uv=np.array([[.2,.3],[.2,.3]]); a=atlas.resolve(1,uv[0]); point=a.barycentric@v[f[a.face_id]]
    pixels=[project(point,c) for c in cams]
    W=np.eye(3); E=np.array([[.2,.8,.4],[.8,.2,.9]]); rho=np.array([.3,.6,.8]); A=reflectance_rows(W,E).reshape(2,3,3)
    y=A@rho; err=.001
    out=addressed_reflectance(atlas,views,[1,1],uv,pixels,A,y-err,y+err,W,pixel_tolerance=[1e-8]*2,max_checks=100)
    assert out['promotion']==0 and np.all(out['lower']<=rho) and np.all(out['upper']>=rho)
    assert max(out['target_width'])<.003
    uv[1,0]+=.001
    with pytest.raises(ValueError,match='stencils differ'):
        addressed_reflectance(atlas,views,[1,1],uv,pixels,A,y-err,y+err,W,pixel_tolerance=[1.]*2,max_checks=100)

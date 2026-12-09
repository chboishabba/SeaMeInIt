import numpy as np
import pytest
from smii.body.multiview.surface_observability import skeletal_surface_modes, length_observation
from smii.body.multiview.active_capture import CaptureBlock, rank_acquisitions
from smii.body.multiview.capture_remainder import skeleton_capture


def fixture():
    q=np.zeros((4,3,3)); q[:,0,0]=1.; q[1,1,1]=1.; q[2,2,2]=1.; q[3,2,2]=-1.
    # Jreg averages opposing surface points: depth cancels, translation is a gauge.
    reg=np.array([[1,0,0,0],[0,1,0,0],[0,0,.5,.5]])
    return reg@np.array([[0.,0.,0.],[0.,1.,0.],[1.,2.,0.],[-1.,2.,0.]]),np.einsum('jv,vck->jck',reg,q),q,np.array([-1,0,1])


def test_all_pose_collision():
    rest,a,q,p=fixture(); out=skeletal_surface_modes(a,q,p)
    assert out['rank']==1
    assert out['centered_response_gain']==pytest.approx(0.)
    assert out['weak_directions'].shape==(3,2)
    assert out['vertex_gain'][2]==pytest.approx(1.)
    assert out['vertex_gain'][0]==pytest.approx(0.)
    assert out['raw_vertex_gain'][0]==pytest.approx(1.)
    assert np.linalg.norm(out['worst_surface_displacement'][out['worst_vertex']])==pytest.approx(1.)
    rng=np.random.default_rng(369)
    for _ in range(20):
        angles=rng.normal(size=(1,3,3)); b=out['weak_directions']@rng.normal(size=2)
        args=(a,p,angles,[1.],[[0.,0.]],[0,1,2],[[1.,1.,1.]])
        policy=dict(shape_radius=0.,rotation_radius=0.,scale_radius=0.)
        np.testing.assert_allclose(skeleton_capture(rest,*args,**policy)[0],skeleton_capture(rest+a@b,*args,**policy)[0],atol=1e-12)


def test_weak_not_exact_and_uniform_path_gain():
    rest,a,q,p=fixture(); a[2,2,2]=1e-8
    out=skeletal_surface_modes(a,q,p)
    assert 0 < out['centered_response_gain'] < out['threshold']
    assert out['fixed_pose_path_gain'][2]>0
    rng=np.random.default_rng(9)
    for _ in range(20):
        b=out['weak_directions']@rng.normal(size=2); angles=rng.normal(size=(1,3,3))
        args=(a,p,angles,[1.],[[0.,0.]],[0,1,2],[[1.,1.,1.]])
        policy=dict(shape_radius=0.,rotation_radius=0.,scale_radius=0.)
        diff=skeleton_capture(rest+a@b,*args,**policy)[0]-skeleton_capture(rest,*args,**policy)[0]
        assert np.all(np.linalg.norm(diff.reshape(3,2),axis=1)<=out['fixed_pose_path_gain']*np.linalg.norm(b)+1e-12)


def test_full_rank_and_invalid_domain():
    a=np.zeros((2,3,1)); a[1,0,0]=1.
    out=skeletal_surface_modes(a,a,[-1,0]); assert out['weak_directions'].shape==(1,0)
    assert out['worst_vertex'] is None
    with pytest.raises(ValueError): skeletal_surface_modes(a,a,[-1,1])


def test_length_exact_pairwise_budget():
    rng=np.random.default_rng(369)
    for _ in range(200):
        d=rng.normal(size=3); B=rng.normal(size=(3,4)); r=.3
        b,c=rng.normal(size=(2,4)); b*=r/np.linalg.norm(b); c*=r/np.linalg.norm(c)
        x,y=np.linalg.norm(d+B@b),np.linalg.norm(d+B@c)
        row,obs,rem=length_observation(d,B,base_shape_radius=r,pairwise_length_radius=abs(x-y))
        assert abs(x*x-y*y-(row@(b-c))[0])<=rem+1e-12
        assert abs(x*x-y*y)<=obs+1e-12


def test_length_candidate_and_degenerate_span():
    q=np.zeros((1,3,1)); q[0,2,0]=1
    def block(d):
        row,obs,rem=length_observation(d,q[0],base_shape_radius=.1,pairwise_length_radius=.001)
        return CaptureBlock(row,np.empty((1,0)),obs,0.,rem)
    result=rank_acquisitions(q,[.02],[],{'depth':block([0,0,1]),'orthogonal':block([1,0,0]),'zero':block([0,0,0])},shape_radius=.2,radius_floor=1e-8)
    assert result['selected']=='depth'
    assert result['options']['depth'][0]<.02
    assert result['options']['orthogonal'][0]==pytest.approx(.2)
    assert result['options']['zero'][0]==pytest.approx(.2)

import numpy as np
import pytest
from smii.body.multiview.silhouette_support import support_observation, mask_support, addressed_surface_rows


def test_switching_and_tie():
    x=np.array([[1.,0.,0.],[.9,0.,0.]])
    b=np.zeros((2,3,1)); b[1,0,0]=1.
    a=[[1.,0.,0.]]
    stable=support_observation(x,b,a,base_shape_radius=.05)
    assert stable['pairwise_remainder']==0.
    assert stable['possible_support_counts'].tolist()==[1]
    switched=support_observation(x,b,a,base_shape_radius=.2)
    assert switched['pairwise_remainder']==pytest.approx(.1)
    assert switched['possible_support_counts'].tolist()==[2]
    x[1,0]=1.
    tie=support_observation(x,b,a,base_shape_radius=.2)
    assert tie['rows'][0,0]==pytest.approx(.5)
    assert tie['pairwise_remainder']==pytest.approx(.1)


def test_random_pairwise_and_exact_coordinate_max():
    rng=np.random.default_rng(369)
    for _ in range(100):
        x=rng.normal(size=(12,3)); b=rng.normal(size=(12,3,4))
        a=rng.normal(size=(5,3)); a/=np.linalg.norm(a,axis=1,keepdims=True)
        r=.3; out=support_observation(x,b,a,base_shape_radius=r)
        h,k=rng.normal(size=(2,4)); h*=r/np.linalg.norm(h); k*=r/np.linalg.norm(k)
        def support(z): return np.max((x+b@z)@a.T,axis=0)
        err=support(h)-support(k)-out['rows']@(h-k)
        assert np.all(np.abs(err)<=out['coordinate_remainder']+1e-12)
        assert np.linalg.norm(err)<=out['pairwise_remainder']+1e-12
        for i,u in enumerate(a):
            diff=np.einsum('c,vck->vk',u,b)-out['rows'][i]
            norms=np.linalg.norm(diff,axis=1)
            z=r*diff[np.argmax(r*norms-(out['base_support'][i]-x@u))]
            if np.linalg.norm(z)>0: z*=r/np.linalg.norm(z)
            assert support(z)[i]-out['base_support'][i]-out['rows'][i]@z==pytest.approx(out['coordinate_remainder'][i],abs=1e-12)


def test_mask_cell_support_and_clipping():
    m=np.zeros((8,9),dtype=bool); m[2:5,3:7]=True
    assert mask_support(m,[[1,0],[-1,0],[0,1],[0,-1]]).tolist()==[6.5,-2.5,4.5,-1.5]
    m[0,3]=True
    with pytest.raises(ValueError,match='boundary'): mask_support(m,[[1,0]])


def test_triangle_addresses():
    b=np.arange(24,dtype=float).reshape(4,3,2)
    f=[[0,1,2],[1,2,3]]; w=[[.2,.3,.5],[1.,0.,0.]]; a=[[1,0,0],[0,1,0]]
    j=addressed_surface_rows(b,f,[0,1],w,a)
    np.testing.assert_allclose(j[0],np.asarray(w[0])@b[:3,0]); np.testing.assert_allclose(j[1],b[1,1])
    with pytest.raises(ValueError): addressed_surface_rows(b,f,[0,1],[[1.2,-.2,0],[1,0,0]],a)


def test_same_hull_different_interior():
    x=np.array([[-1.,0.,0.],[1.,0.,0.],[0.,-1.,0.],[0.,1.,0.],[0.,0.,0.]])
    b=np.zeros((5,3,1)); b[-1,0,0]=1
    a=np.column_stack((np.cos(np.linspace(0,2*np.pi,64)),np.sin(np.linspace(0,2*np.pi,64)),np.zeros(64)))
    out=support_observation(x,b,a,base_shape_radius=.2)
    assert not out['rows'].any() and out['pairwise_remainder']==0.
    assert np.linalg.norm(b[-1])==1.


def test_actual_mask_calibration_and_provenance_gate():
    from smii.body.multiview.silhouette_support import calibrated_mask_observation, segmentation_bounds
    mask=np.zeros((8,9),dtype=bool); mask[2:5,3:7]=True
    x=np.array([[2.5,1.5,0.],[6.5,1.5,0.],[6.5,4.5,0.],[2.5,4.5,0.]])
    b=np.zeros((4,3,1)); b[:,0,0]=1
    axes=[[1,0],[-1,0],[0,1],[0,-1]]
    out=calibrated_mask_observation(x,b,mask,[[1,0,0],[0,1,0]],1.,[0.,0.],axes,base_shape_radius=.1,support_error=.01)
    assert out['base_residual']==0. and out['observation_radius']==.02
    assert out['pairwise_remainder']==0.
    with pytest.raises(ValueError,match='outside'):
        calibrated_mask_observation(x+1,b,mask,[[1,0,0],[0,1,0]],1.,[0.,0.],axes,base_shape_radius=.1,support_error=.01)
    assert segmentation_bounds(None) is None
    np.testing.assert_allclose(segmentation_bounds(mask.astype(float)),[3/9,2/8,7/9,5/8])
    mask[0,0]=True
    assert segmentation_bounds(mask.astype(float)) is None


def test_row_extrema_match_full_foreground_enumeration():
    rng=np.random.default_rng(73)
    for _ in range(30):
        m=np.zeros((19,27),dtype=bool); m[1:-1,1:-1]=rng.random((17,25))<.2
        a=rng.normal(size=(20,2)); a/=np.linalg.norm(a,axis=1,keepdims=True)
        y,x=np.nonzero(m)
        expected=np.max(np.column_stack((x,y))@a.T,axis=0)+.5*np.abs(a).sum(axis=1)
        np.testing.assert_allclose(mask_support(m,a),expected,atol=1e-12)

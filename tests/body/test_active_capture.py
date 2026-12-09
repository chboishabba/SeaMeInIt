import numpy as np
import pytest
from smii.body.multiview.active_capture import CaptureBlock, rank_acquisitions


def block(j,n=None,obs=.05,rn=0.,rem=0.):
    j=np.array(j,dtype=float)
    return CaptureBlock(j,np.empty((len(j),0)) if n is None else np.array(n,dtype=float),obs,rn,rem)


def test_side_wins_and_free_pose_cannot_fake_information():
    q=np.zeros((2,3,2)); q[0,0,0]=q[1,2,1]=1
    out=rank_acquisitions(q,[.1,.1],[block([[1,0]])],{
        'front':block([[1,0]]),'side':block([[0,1]]),
        'free_side':block([[0,1]],[[1]],rn=2.)},shape_radius=2.,radius_floor=1e-8)
    assert out['selected']=='side'
    assert out['baseline'][1]==pytest.approx(2.)
    assert max(out['options']['side'])<.13
    assert out['options']['front'][1]==pytest.approx(2.)
    assert out['options']['free_side'][1]==pytest.approx(2.)


def test_duplicate_or_zero_response_abstains():
    q=np.zeros((1,3,2)); q[0,2,1]=1
    out=rank_acquisitions(q,[.1],[block([[1,0]])],{'repeat':block([[1,0]]), 'zero':block([[0,0]])},shape_radius=2.,radius_floor=1e-8)
    assert out['selected'] is None


def test_random_feasible_pairs_remain_inside_every_envelope():
    rng=np.random.default_rng(369)
    for _ in range(100):
        k=4; q=rng.normal(size=(8,3,k)); b=rng.normal(size=k); radius=np.linalg.norm(b)
        blocks=[]
        for m,p in [(3,2),(5,1)]:
            j=rng.normal(size=(m,k)); n=rng.normal(size=(m,p)); c=rng.normal(size=p); e=rng.normal(size=m)*.1
            blocks.append(block(j,n,np.linalg.norm(j@b+n@c+e),np.linalg.norm(c),np.linalg.norm(e)))
        out=rank_acquisitions(q,np.ones(len(q)),blocks[:1],{'new':blocks[1]},shape_radius=radius,radius_floor=1e-8)
        actual=np.linalg.norm(q@b,axis=1)
        assert np.all(actual<=out['baseline']+1e-10)
        assert np.all(actual<=out['options']['new']+1e-10)
        assert np.all(out['options']['new']<=out['baseline'])


def test_zero_radius_and_budget_refusal():
    q=np.ones((1,3,1)); b=block([[1]])
    assert rank_acquisitions(q,[1],[],{'a':b},shape_radius=0.,radius_floor=1e-8)['selected'] is None
    with pytest.raises(ValueError,match='budget'):
        rank_acquisitions(q,[1],[b],{'a':b},shape_radius=1.,radius_floor=1e-8,max_certificates=1)

import numpy as np
import pytest
from scipy import sparse
from dataclasses import replace
from smii.pipelines.regional_schur import RegionalSchur, SchurCaptureResident
from test_regional_schur import random_operator
from test_regional_capture import grid_fixture
from test_direct_capture import fit, normal_fixture


def factor(A, owners, previous=None):
    return RegionalSchur(A,owners,max_block_dofs=10,max_qr_entries=10000,previous=previous)


def test_retained_operator_edits_match_cold_and_propagate():
    rng=np.random.default_rng(369)
    for _ in range(20):
        A,owners=random_operator(rng); rhs=rng.normal(size=A.shape[0])
        F=factor(A,owners); old=F.solve_separator(rhs,max_iterations=200); x,_=old.full_readback()
        for mode in ('rhs','separator','interior','append','remove'):
            B=A.toarray(); b=rhs.copy(); b[0]+=.1
            if mode=='separator': B[0,20]+=.2
            if mode=='interior': B[0,0]+=.2
            if mode=='append':
                row=np.zeros(B.shape[1]); row[0]=.5; row[20]=.2
                B=np.vstack((B,row)); b=np.r_[b,.3]
            if mode=='remove': B=B[1:]; b=b[1:]
            G=factor(B,owners,F)
            assert G.reused_blocks==(4 if mode in ('rhs','separator') else 3)
            # Cold matrix rebuild and independent dense least squares.
            state=G.solve_separator(b,max_iterations=200,initial_separator=old.separator)
            y,_=state.full_readback(); expected=np.linalg.lstsq(B,b,rcond=None)[0]
            np.testing.assert_allclose(y,expected,atol=1e-10)
            np.testing.assert_allclose(y,factor(B,owners).solve_separator(b,max_iterations=200).full_readback()[0],atol=1e-10)
            assert np.linalg.norm(y[5:20]-x[5:20])>1e-8
            np.testing.assert_allclose(old.full_readback()[0],x,atol=0,rtol=0)
            assert G.blocks[-1][2] is F.blocks[-1][2]


def test_support_change_and_rank_refusal_are_nonmutating():
    rng=np.random.default_rng(72); A,owners=random_operator(rng); F=factor(A,owners)
    rhs=rng.normal(size=A.shape[0]); old=F.solve_separator(rhs,max_iterations=100); x,_=old.full_readback()
    B=A.toarray(); B[0,5]=1.
    with pytest.raises(ValueError,match='crosses distinct interiors'): factor(B,owners,F)
    B=A.toarray(); B[:,0]=B[:,1]
    with pytest.raises(ValueError,match='rank unresolved'): factor(B,owners,F)
    with pytest.raises(ValueError,match='column ownership'): factor(A,np.roll(owners,1),F)
    with pytest.raises(ValueError,match='initial separator'): F.solve_separator(rhs,max_iterations=100,initial_separator=[0.])
    np.testing.assert_array_equal(old.full_readback()[0],x)


def test_resident_capture_edit_and_failed_holdout_rollback():
    v,f,atlas,truth,a,b,labels=grid_fixture(12)
    resident=SchurCaptureResident()
    policy=dict(face_regions=labels,regional_schur=True,max_checks=2_000_000,max_iterations=3000)
    first=fit(v,f,atlas,a,b,schur_resident=resident,**policy)
    assert resident.generation==1 and first['regional']['schur']['refactored_blocks']==16
    p=a[0].pixels.copy(); p[0,0]+=.002
    edit=[replace(a[0],pixels=p),a[1]]
    out=fit(v,f,atlas,edit,b,schur_resident=resident,**policy)
    cold=fit(v,f,atlas,edit,b,**policy)
    info=out['regional']['schur']; assert info['reused_blocks']==15 and info['refactored_blocks']==1
    assert info['warm_separator'] and resident.generation==2
    np.testing.assert_allclose(out['vertices_m'],cold['vertices_m'],atol=1e-8)
    # Holdout-only corruption cannot publish a newly staged resident.
    bad=b[0].pixels.copy(); bad[0,0]+=.5
    snapshot=resident._snapshot
    with pytest.raises(ValueError,match='pixel envelope'):
        fit(v,f,atlas,edit,[replace(b[0],pixels=bad),b[1]],schur_resident=resident,**policy)
    assert resident.generation==2 and resident._snapshot is snapshot
    with pytest.raises(ValueError,match='QR budget'):
        fit(v,f,atlas,edit,b,schur_resident=resident,max_qr_entries=1,**policy)
    assert resident.generation==2 and resident._snapshot is snapshot
    repeat=fit(v,f,atlas,edit,b,schur_resident=resident,**policy)
    assert repeat['regional']['linear_iterations']==0 and resident.generation==3
    assert repeat['regional']['schur']['reused_blocks']==16
    np.testing.assert_array_equal(repeat['vertices_m'],out['vertices_m'])


def test_active_normal_resident_is_initializer_not_measurement():
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture(); resident=SchurCaptureResident()
    aa=replace(na,angular_radius_rad=np.array([.01])); bb=replace(nb,angular_radius_rad=np.array([.01]))
    policy=dict(face_regions=[0,1],regional_schur=True,ridge_weight=1e5,schur_resident=resident)
    out=fit(v,f,atlas,[aa,a[1]],[bb,b[1]],**policy)
    assert out['regional']['route']=='sparse_trust_constr' and resident.generation==1
    out=fit(v,f,atlas,[aa,a[1]],[bb,b[1]],**policy)
    assert out['regional']['route']=='sparse_trust_constr' and resident.generation==2
    assert out['regional']['schur']['reused_blocks']==1
    assert out['regional']['linear_iterations']==0
    assert .0099<out['training'][0]['normal_error_rad'][0]<=.01

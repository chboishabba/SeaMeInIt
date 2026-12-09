import numpy as np
import pytest
from scipy import sparse
from dataclasses import replace
from smii.pipelines.regional_schur import RegionalSchur
from test_regional_capture import grid_fixture
from test_direct_capture import fit, normal_fixture


def random_operator(rng, blocks=4, width=5, sep=6):
    k=blocks*width+sep
    owners=np.r_[np.repeat(np.arange(blocks),width),np.full(sep,-1)]
    A=np.zeros((blocks*(width+5)+sep,k))
    for i in range(blocks):
        rows=slice(i*(width+5),(i+1)*(width+5)); A[rows,i*width:(i+1)*width]=rng.normal(size=(width+5,width))
        if sep: A[rows,-sep:]=rng.normal(size=(width+5,sep))
    if sep: A[-sep:,-sep:]=np.eye(sep)
    return sparse.csr_matrix(A),owners


def test_repeated_rhs_selective_readback_and_operator_adjoint():
    rng=np.random.default_rng(369)
    for _ in range(30):
        A,owners=random_operator(rng)
        F=RegionalSchur(A,owners,max_block_dofs=10,max_qr_entries=10000)
        s=rng.normal(size=6); y=rng.normal(size=A.shape[0])
        np.testing.assert_allclose((F.operator@s)@y,s@(F.operator.T@y),atol=1e-11)
        np.testing.assert_allclose(F.project(F.project(y)),F.project(y),atol=1e-12)
        for _ in range(5):
            rhs=rng.normal(size=A.shape[0]); expected=np.linalg.lstsq(A.toarray(),rhs,rcond=None)[0]
            state=F.solve_separator(rhs,max_iterations=100)
            np.testing.assert_allclose(state.read([20,25]),expected[[20,25]],atol=1e-10); assert state.reopened_blocks==0
            np.testing.assert_allclose(state.read([0,2,0]),expected[[0,2,0]],atol=1e-10); assert state.reopened_blocks==1
            state.read([1]); assert state.reopened_blocks==1
            x,r=state.full_readback(); assert state.reopened_blocks==4 and r<1e-10
            np.testing.assert_allclose(x,expected,atol=1e-10)


def test_operator_edges_and_refusals():
    rng=np.random.default_rng(19)
    for blocks,sep in [(0,6),(4,0)]:
        A,owners=random_operator(rng,blocks=blocks,sep=sep)
        F=RegionalSchur(A,owners,max_block_dofs=10,max_qr_entries=10000)
        rhs=rng.normal(size=A.shape[0]); x,_=F.solve_separator(rhs,max_iterations=100).full_readback()
        np.testing.assert_allclose(x,np.linalg.lstsq(A.toarray(),rhs,rcond=None)[0],atol=1e-10)
    with pytest.raises(ValueError,match='crosses distinct interiors'):
        RegionalSchur([[1,1],[1,0]],[0,1],max_block_dofs=10,max_qr_entries=100)
    with pytest.raises(ValueError,match='rank unresolved'):
        RegionalSchur([[1,1],[1,1]],[0,0],max_block_dofs=10,max_qr_entries=100)
    with pytest.raises(ValueError,match='QR budget'):
        RegionalSchur(np.eye(3),[0,0,0],max_block_dofs=2,max_qr_entries=100)
    with pytest.raises(ValueError,match='QR budget'):
        RegionalSchur(np.eye(3),[0,0,0],max_block_dofs=3,max_qr_entries=1)
    A,owners=random_operator(rng); F=RegionalSchur(A,owners,max_block_dofs=10,max_qr_entries=10000)
    with pytest.raises(ValueError,match='separator solve unresolved'): F.solve_separator(rng.normal(size=A.shape[0]),max_iterations=1)


def test_actual_regional_schur_capture():
    v,f,atlas,truth,a,b,labels=grid_fixture(12)
    policy=dict(face_regions=labels,max_checks=2_000_000,max_iterations=3000,bound_vertex_ids=[0,77,143])
    base=fit(v,f,atlas,a,b,**policy); out=fit(v,f,atlas,a,b,regional_schur=True,**policy)
    assert out['regional']['route']=='regional_schur_qr'
    info=out['regional']['schur']; assert info['separator_dofs']==189 and info['interior_blocks']==16
    assert info['relative_stationarity']<1e-10 and out['regional']['linear_iterations']<base['regional']['linear_iterations']
    np.testing.assert_allclose(out['vertices_m'],base['vertices_m'],atol=1e-8)
    np.testing.assert_allclose(out['training_pairwise_axis_bound_m'],base['training_pairwise_axis_bound_m'],atol=1e-10)
    assert out['promotion']==0
    with pytest.raises(ValueError,match='QR budget'): fit(v,f,atlas,a,b,regional_schur=True,max_qr_entries=1,**policy)
    with pytest.raises(ValueError,match='explicit face regions'): fit(v,f,atlas,a,b,regional_schur=True,max_checks=2_000_000)


def test_schur_initialization_does_not_drop_active_normal_or_holdout():
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture()
    aa=replace(na,angular_radius_rad=np.array([.01])); bb=replace(nb,angular_radius_rad=np.array([.01]))
    out=fit(v,f,atlas,[aa,a[1]],[bb,b[1]],face_regions=[0,1],regional_schur=True,ridge_weight=1e5)
    assert out['regional']['route']=='sparse_trust_constr' and out['regional']['schur'] is not None
    assert .0099<out['training'][0]['normal_error_rad'][0]<=.01
    with pytest.raises(ValueError,match='normal cone'): fit(v,f,atlas,a,[nb,b[1]],face_regions=[0,1],regional_schur=True)


def test_larger_connected_capture():
    v,f,atlas,truth,a,b,_=grid_fixture(18)
    labels=np.repeat([i//3+6*(j//3) for j in range(17) for i in range(17)],2)
    policy=dict(face_regions=labels,max_checks=6_000_000,max_iterations=5000)
    base=fit(v,f,atlas,a,b,**policy); out=fit(v,f,atlas,a,b,regional_schur=True,**policy)
    info=out['regional']['schur']
    assert out['free_dofs']==972 and info['separator_dofs']==465 and info['interior_blocks']==36
    np.testing.assert_allclose(out['vertices_m'],base['vertices_m'],atol=1e-8)
    assert out['regional']['linear_iterations']<base['regional']['linear_iterations']
    assert max(max(x['pixel_error_px']) for x in out['holdout'])<.1
    assert out['promotion']==0

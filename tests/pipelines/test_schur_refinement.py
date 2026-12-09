import numpy as np
import pytest
from scipy import sparse
from dataclasses import replace
from smii.pipelines.regional_schur import RegionalSchur, SchurCaptureResident
from smii.pipelines.schur_refinement import projected_columns, nested_separator, bounded_correction, metric_residual
from test_regional_capture import grid_fixture
from test_direct_capture import fit, normal_fixture


def hierarchy(side):
    # Nest the caller's actual 3-by-3 face cells in larger 3-adic patches.
    return [np.repeat([(i//9)+(side+7)//9*(j//9) for j in range(side-1) for i in range(side-1)],2),
            np.zeros(2*(side-1)**2,dtype=int)]


def test_projected_columns_and_nested_capture():
    v,f,atlas,truth,a,b,labels=grid_fixture(12)
    policy=dict(face_regions=labels,regional_schur=True,max_checks=2_000_000,max_iterations=3000)
    cold=fit(v,f,atlas,a,b,**policy)
    out=fit(v,f,atlas,a,b,parent_regions=hierarchy(12),**policy)
    info=out['regional']['schur']['refinement']
    assert info['mode']=='nested' and info['separator_sizes'][0:2]==[432,189]
    assert info['separator_sizes'][-1]==0 and 0<info['separator_sizes'][2]<189
    np.testing.assert_allclose(out['vertices_m'],cold['vertices_m'],atol=1e-8)
    assert out['promotion']==0
    with pytest.raises(ValueError,match='fill budget'):
        fit(v,f,atlas,a,b,parent_regions=hierarchy(12),max_projected_entries=1,**policy)
    bad=np.arange(len(f))
    with pytest.raises(ValueError,match='not nested'):
        fit(v,f,atlas,a,b,parent_regions=[bad],**policy)


def test_random_projected_operator_and_nested_readback():
    rng=np.random.default_rng(369)
    # Four fine interiors, two coarse interiors, one global separator.
    owners=np.array([0,1,2,3,-1,-1,-1]); parent=np.array([0,0,1,1,0,1,-1]); root=np.zeros(7,dtype=int)
    for _ in range(40):
        A=np.vstack((np.eye(7),np.zeros((12,7))))
        for i in range(4):
            A[7+3*i:10+3*i,[i,4+i//2,6]]=rng.normal(size=(3,3))
        F=RegionalSchur(A,owners,max_block_dofs=10,max_qr_entries=10000)
        B,_=projected_columns(F,[0,2],max_entries=10000)
        np.testing.assert_allclose(B.toarray(),np.column_stack([F.operator@np.eye(3)[i] for i in [0,2]]),atol=1e-12)
        b=rng.normal(size=len(A))
        # A no-op parent level must not disturb the column mapping.
        state=nested_separator(F,b,[np.full(7,-1),parent,root],initial=rng.normal(size=3),max_iterations=100,max_block_dofs=10,max_qr_entries=10000,max_projected_entries=10000)
        x,_=state.full_readback()
        np.testing.assert_allclose(x,np.linalg.lstsq(A,b,rcond=None)[0],atol=1e-10)
        assert state.refinement['separator_sizes']==[7,3,1,0]


def test_bounded_correction_keeps_full_residual_and_refuses_truncation():
    # Positive ridge 1, two independent triples of separator coordinates.
    # An edit in three coordinates requires only the first triple.
    A=sparse.vstack((sparse.eye(6),sparse.diags([2.,3.,4.,5.,6.,7.])),format='csr')
    F=RegionalSchur(A,np.full(6,-1),max_block_dofs=10,max_qr_entries=1000)
    b=np.r_[np.zeros(6),[.1,.2,.3,0,0,0]]
    kwargs=dict(max_active=3,max_iterations=100,max_projected_entries=1000)
    state=bounded_correction(F,b,np.zeros(6),np.ones(6),1.,1.,1e-9,**kwargs)
    assert state.refinement['active_dofs']==3
    x=state.read(np.arange(6)); expected=np.linalg.lstsq(A.toarray(),b,rcond=None)[0]
    bound,_=metric_residual(state,np.ones(6),1.,1.)
    assert np.linalg.norm(x-expected)<=bound+1e-14 and bound<=1e-9
    b[-1]=.2
    assert bounded_correction(F,b,np.zeros(6),np.ones(6),1.,1.,1e-9,**kwargs) is None
    state=bounded_correction(F,b,np.zeros(6),np.ones(6),1.,1.,2.,**kwargs)
    assert state.refinement['active_dofs']==0
    expected=np.linalg.lstsq(A.toarray(),b,rcond=None)[0]
    assert np.linalg.norm(state.read(np.arange(6))-expected)<=state.refinement['metric_bound_m']


def test_resident_tolerance_replay_and_tightening():
    v,f,atlas,truth,a,b,labels=grid_fixture(12); resident=SchurCaptureResident()
    policy=dict(face_regions=labels,regional_schur=True,max_checks=2_000_000,max_iterations=3000,schur_resident=resident)
    base=fit(v,f,atlas,a,b,**policy)
    # Small tolerance can admit an unchanged separator, but still validates the full candidate.
    out=fit(v,f,atlas,a,b,initializer_tolerance_m=1e-6,**policy)
    ref=out['regional']['schur']['refinement']; assert ref['mode']=='bounded' and ref['active_dofs']==0
    assert ref['metric_bound_m']<=1e-6 and resident.generation==2
    # Changing the tolerance/route cannot blindly replay a bounded state as exact.
    out=fit(v,f,atlas,a,b,**policy)
    assert out['regional']['schur']['refinement'] is None and resident.generation==3
    np.testing.assert_allclose(out['vertices_m'],base['vertices_m'],atol=1e-8)
    bad=b[0].pixels.copy(); bad[0,0]+=.5
    old=resident._snapshot
    with pytest.raises(ValueError,match='pixel envelope'):
        fit(v,f,atlas,a,[replace(b[0],pixels=bad),b[1]],initializer_tolerance_m=1e-6,**policy)
    assert resident._snapshot is old and resident.generation==3


def test_nested_retained_upper_factors():
    rng=np.random.default_rng(77)
    owners=np.array([0,1,2,3,-1,-1,-1]); parent=np.array([0,0,1,1,0,1,-1]); root=np.zeros(7,dtype=int)
    A=np.vstack((np.eye(7),np.zeros((12,7))))
    for i in range(4): A[7+3*i:10+3*i,[i,4+i//2,6]]=rng.normal(size=(3,3))
    opts=dict(max_block_dofs=10,max_qr_entries=10000); solve_opts=dict(**opts,max_iterations=100,max_projected_entries=10000)
    F=RegionalSchur(A,owners,**opts); b=rng.normal(size=len(A))
    old=nested_separator(F,b,[parent,root],initial=None,**solve_opts)
    B=A.copy(); B[7,0]+=.1; b[7]+=.2
    G=RegionalSchur(B,owners,previous=F,**opts)
    new=nested_separator(G,b,[parent,root],initial=old.separator,previous=old,**solve_opts)
    assert new.refinement['reused_by_level']==[3,1,0]
    assert new.refinement['refactored_by_level']==[1,1,1]
    np.testing.assert_allclose(new.full_readback()[0],np.linalg.lstsq(B,b,rcond=None)[0],atol=1e-10)
    replay=nested_separator(RegionalSchur(B,owners,previous=G,**opts),b,[parent,root],initial=new.separator,previous=new,**solve_opts)
    assert replay.refinement['reused_by_level']==[4,2,1]
    np.testing.assert_allclose(replay.full_readback()[0],new.full_readback()[0],atol=1e-12)


def test_nested_larger_capture_and_retained_edit():
    side=18; v,f,atlas,truth,a,b,_=grid_fixture(side)
    labels=np.repeat([i//3+6*(j//3) for j in range(side-1) for i in range(side-1)],2)
    policy=dict(face_regions=labels,regional_schur=True,max_checks=6_000_000,max_iterations=5000,parent_regions=hierarchy(side))
    resident=SchurCaptureResident()
    out=fit(v,f,atlas,a,b,schur_resident=resident,**policy)
    assert out['regional']['schur']['refinement']['separator_sizes']==[972,465,105,0]
    p=a[0].pixels.copy(); p[0,0]+=.002
    edit=[replace(a[0],pixels=p),a[1]]
    out=fit(v,f,atlas,edit,b,schur_resident=resident,**policy)
    assert resident.generation==2
    assert out['regional']['schur']['refinement']['reused_by_level']==[35,3,0]
    cold=fit(v,f,atlas,edit,b,**policy)
    np.testing.assert_allclose(out['vertices_m'],cold['vertices_m'],atol=1e-8)
    assert max(max(x['pixel_error_px']) for x in out['holdout'])<.1


def test_nested_active_normal_retains_constrained_solve():
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture()
    aa=replace(na,angular_radius_rad=np.array([.01])); bb=replace(nb,angular_radius_rad=np.array([.01]))
    out=fit(v,f,atlas,[aa,a[1]],[bb,b[1]],face_regions=[0,1],regional_schur=True,parent_regions=[[0,0]],ridge_weight=1e5)
    assert out['regional']['route']=='sparse_trust_constr'
    assert .0099<out['training'][0]['normal_error_rad'][0]<=.01


def test_compact_panel_direct_capture_and_original_gates():
    v,f,atlas,truth,a,b,labels=grid_fixture(12)
    policy=dict(face_regions=labels,regional_schur=True,parent_regions=hierarchy(12),
                max_checks=2_000_000,max_iterations=3000)
    original=fit(v,f,atlas,a,b,**policy)
    resident=SchurCaptureResident()
    compact=fit(v,f,atlas,a,b,separator_row_mode='panel',schur_resident=resident,**policy)
    info=compact['regional']['schur']['refinement']
    assert info['compress_panels'] and info['row_sizes'][-1]<info['row_sizes'][0]//2
    np.testing.assert_allclose(compact['vertices_m'],original['vertices_m'],atol=1e-8)
    assert compact['promotion']==0 and resident.generation==1
    bad=b[0].pixels.copy(); bad[0,0]+=.5
    previous=resident._snapshot
    with pytest.raises(ValueError,match='pixel envelope'):
        fit(v,f,atlas,a,[replace(b[0],pixels=bad),b[1]],separator_row_mode='panel',
            schur_resident=resident,**policy)
    assert resident._snapshot is previous and resident.generation==1


def test_compact_panel_active_normal_retains_constrained_solve():
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture()
    aa=replace(na,angular_radius_rad=np.array([.01])); bb=replace(nb,angular_radius_rad=np.array([.01]))
    out=fit(v,f,atlas,[aa,a[1]],[bb,b[1]],face_regions=[0,1],regional_schur=True,
            parent_regions=[[0,0]],separator_row_mode='panel',ridge_weight=1e5)
    assert out['regional']['route']=='sparse_trust_constr'
    assert .0099<out['training'][0]['normal_error_rad'][0]<=.01

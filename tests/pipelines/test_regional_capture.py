import numpy as np
import pytest
from dataclasses import replace
from scipy import sparse
from smii.pipelines.addressed_capture import PartUVAtlas, carrier_id
from smii.pipelines.addressed_rgb import UVRGBView
from smii.pipelines.regional_capture import pulled_coordinate_bounds
from smii.meshing.material_atlas import MaterialChart
from test_direct_capture import fit, normal_fixture
from test_addressed_rgb import fixture, camera, project, groups


def test_shared_separator_and_local_solver_agreement():
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture()
    dense=fit(v,f,atlas,[na,a[1]],[nb,b[1]])
    out=fit(v,f,atlas,[na,a[1]],[nb,b[1]],face_regions=[0,1],bound_vertex_ids=[0,1,2,3])
    np.testing.assert_allclose(out['vertices_m'],dense['vertices_m'],atol=1e-7)
    assert out['regional']['separator_vertex_ids'].tolist()==[1,2]
    assert out['regional']['coordinate_queries']==9
    assert max(out['training_pairwise_axis_bound_m'][:3,2])<.014
    assert np.all(out['training_pairwise_axis_bound_m'][:3,:2]==.1)
    assert out['promotion']==0


def test_sparse_active_normal_and_pixel_cones():
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture()
    aa=replace(na,angular_radius_rad=np.array([.01])); bb=replace(nb,angular_radius_rad=np.array([.01]))
    out=fit(v,f,atlas,[aa,a[1]],[bb,b[1]],face_regions=[0,1],ridge_weight=1e5)
    assert out['regional']['route']=='sparse_trust_constr'
    assert .0099<out['training'][0]['normal_error_rad'][0]<=.01
    v,f,atlas=fixture(); c=camera(0.); uv=np.array([[0.,0.]]); p=project(v[[0]],c)
    def obs(name,offset):
        return UVRGBView(name,c,np.array([1]),uv.copy(),p+np.array([offset,0]),np.array([1.]),np.array([[1.9,2.1]]),3.)
    a=[obs('t'+str(i),d) for i,d in enumerate([0,0,0,1.8])]
    out=fit(v,f,atlas,a,[obs('h',.9)],face_regions=[0,1],ridge_weight=1000.)
    assert out['regional']['route']=='sparse_trust_constr'
    assert all(r['pixel_error_px'][0]<=1. for r in out['training'])
    with pytest.raises(ValueError,match='regional|pixel envelope'):
        fit(v,f,atlas,a[:3]+[obs('t3',2.5)],[obs('h',.9)],face_regions=[0,1],ridge_weight=1000.,max_iterations=60)


def test_pulled_bound_retains_separator_residual_and_budget():
    # A local sum with unknown opposite endpoint cannot identify either endpoint.
    Q=sparse.csr_matrix([[1.,0,0,1.,0,0],[0,0,0,1.,0,0]])
    b,k=pulled_coordinate_bounds(Q,np.arange(2),.05,[0,1],np.array([0,1]),max_queries=1,max_iterations=50)
    assert k==1 and np.all(b[0]==.1) and np.all(b[1]==.1)
    rng=np.random.default_rng(369)
    for _ in range(40):
        A=rng.normal(size=(8,9))*100
        A[:4,6:]=0; A[4:,:3]=0
        S=sparse.csr_matrix(A); out,_=pulled_coordinate_bounds(S,np.arange(3),.05,[0,1,2],np.repeat([0,1],4),max_queries=9,max_iterations=2)
        u=rng.normal(size=9); u*=min(1/np.max(np.linalg.norm(u.reshape(-1,3),axis=1)),1/np.max(np.abs(A@u)))
        for j in range(3): assert np.all(.1*np.abs(u.reshape(-1,3)[j])<=out[j]+1e-12)


def grid_fixture(side):
    uv=np.array([(i/(side-1),j/(side-1)) for j in range(side) for i in range(side)])
    v=np.column_stack((.4*uv,np.full(len(uv),2.)))
    f=[]; labels=[]
    for j in range(side-1):
        for i in range(side-1):
            a=j*side+i; f.extend([[a,a+1,a+side],[a+1,a+side+1,a+side]])
            labels.extend([i//3+4*(j//3)]*2)
    f=np.array(f); h=carrier_id(v,f); atlas=PartUVAtlas(v,f,[MaterialChart(h,i,tuple(row),uv[row]) for i,row in enumerate(f)],np.ones(len(f),dtype=int),expected_carrier_id=h)
    truth=v.copy(); truth[:,2]+=.004+.002*uv[:,0]
    w=np.array([.2,.3,.5]); u=w@uv[f]; p=w@truth[f]
    def obs(name,baseline):
        c=camera(baseline); return UVRGBView(name,c,np.ones(len(u),dtype=int),u,project(p,c),np.full(len(u),.1),np.tile([1.8,2.2],(len(u),1)),3.)
    return v,f,atlas,truth,[obs('a',0),obs('b',.3)],[obs('c',-.3),obs('d',.15)],np.array(labels)


def test_connected_mesh_above_dense_cap():
    v,f,atlas,truth,a,b,labels=grid_fixture(12)
    policy=dict(max_checks=2_000_000,max_iterations=3000)
    with pytest.raises(ValueError,match='dense solver budget'): fit(v,f,atlas,a,b,**policy)
    out=fit(v,f,atlas,a,b,face_regions=labels,bound_vertex_ids=[0,77,143],max_bound_queries=6,**policy)
    assert out['free_dofs']==432 and out['regional']['region_count']==16
    assert out['regional']['factor_nnz']<100*len(v)
    assert out['regional']['coordinate_queries']==6 and np.all(out['training_pairwise_axis_bound_m'][143]==.1)
    assert np.max(np.linalg.norm(out['vertices_m']-truth,axis=1))<.008
    assert max(max(x['pixel_error_px']) for x in out['holdout'])<.1
    assert len(out['regional']['separator_vertex_ids'])>0
    with pytest.raises(ValueError,match='factor budget'): fit(v,f,atlas,a,b,face_regions=labels,max_factor_entries=1,**policy)


def test_regional_original_holdout_and_policy():
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture()
    with pytest.raises(ValueError,match='normal cone'): fit(v,f,atlas,a,[nb,b[1]],face_regions=[0,1])
    with pytest.raises(ValueError,match='regional capture policy'): fit(v,f,atlas,a,b,face_regions=[0])


def test_sparse_constraint_derivatives(monkeypatch):
    import smii.pipelines.regional_capture as rc
    original=rc.minimize
    rng=np.random.default_rng(19)
    def checked(fun,x,**kwargs):
        c=kwargs['constraints'][0]
        p=x+rng.normal(0,.01,len(x)); d=rng.normal(size=len(x)); d/=np.linalg.norm(d)
        lam=rng.normal(size=len(c.fun(p))); step=1e-6
        J=c.jac(p); H=c.hess(p,lam)
        assert sparse.issparse(J) and sparse.issparse(H)
        np.testing.assert_allclose(J@d,(c.fun(p+step*d)-c.fun(p-step*d))/(2*step),rtol=1e-5,atol=2e-7)
        np.testing.assert_allclose(H@d,(c.jac(p+step*d).T@lam-c.jac(p-step*d).T@lam)/(2*step),rtol=1e-5,atol=2e-6)
        np.testing.assert_allclose(H.toarray(),H.T.toarray(),atol=1e-9)
        return original(fun,x,**kwargs)
    monkeypatch.setattr(rc,'minimize',checked)
    v,f,atlas,truth,n,a,b,na,nb=normal_fixture()
    aa=replace(na,angular_radius_rad=np.array([.01])); bb=replace(nb,angular_radius_rad=np.array([.01]))
    out=fit(v,f,atlas,[aa,a[1]],[bb,b[1]],face_regions=[0,1],ridge_weight=1e5)
    assert out['regional']['route']=='sparse_trust_constr'

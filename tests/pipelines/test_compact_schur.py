import numpy as np
import pytest
from scipy import sparse
from smii.pipelines.regional_schur import RegionalSchur
from smii.pipelines.schur_refinement import nested_separator
from smii.pipelines.compact_schur import complementary_system


OPTS=dict(max_block_dofs=384,max_qr_entries=5_000_000)
SOLVE=dict(**OPTS,max_iterations=5000,max_projected_entries=5_000_000,initial=None)


def test_complement_preserves_objective_and_separator_gram():
    rng=np.random.default_rng(369)
    for _ in range(40):
        A=np.vstack((np.eye(7),np.zeros((12,7))))
        for i in range(4):
            A[7+3*i:10+3*i,[i,4+i//2,6]]=rng.normal(size=(3,3))
        owners=np.array([0,1,2,3,-1,-1,-1]); F=RegionalSchur(A,owners,**OPTS)
        b=rng.normal(size=len(A)); C,d,_=complementary_system(F,b,max_entries=10000)
        assert C.shape==(15,3)
        P=np.column_stack([F.operator@e for e in np.eye(3)])
        np.testing.assert_allclose((C.T@C).toarray(),P.T@P,atol=1e-11)
        for _ in range(5):
            s=rng.normal(size=3)
            np.testing.assert_allclose(np.linalg.norm(C@s-d),np.linalg.norm(F.project(F.As@s-b)),rtol=1e-12,atol=1e-12)
        levels=[np.array([0,0,1,1,0,1,-1]),np.zeros(7,dtype=int)]
        S=nested_separator(F,b,levels,compact_rows=True,**SOLVE)
        np.testing.assert_allclose(S.full_readback()[0],np.linalg.lstsq(A,b,rcond=None)[0],atol=1e-10)
        assert S.refinement['row_sizes']==[19,15,13]


def test_constant_residual_square_and_empty_cases():
    # square interior, residual-only row, and tall block with no separator
    A=np.array([[2.,0.,4.],[0.,1.,0.],[0.,2.,0.],[0.,0.,1.],[0.,0.,0.]])
    F=RegionalSchur(A,[0,1,-1],**OPTS); b=np.array([1.,2.,5.,3.,7.])
    C,d,_=complementary_system(F,b,max_entries=1000)
    assert C.shape==(3,1) and C.nnz==1
    np.testing.assert_allclose(np.linalg.norm(d-C@[2.]),np.linalg.norm(F.project(b-F.As@[2.])),atol=1e-12)
    F=RegionalSchur(np.eye(2),[0,0],**OPTS)
    C,d,_=complementary_system(F,[1.,2.],max_entries=1000)
    assert C.shape==(0,0) and len(d)==0
    F=RegionalSchur(np.eye(2),[-1,-1],**OPTS)
    C,d,_=complementary_system(F,[1.,2.],max_entries=1000)
    np.testing.assert_array_equal(C.toarray(),np.eye(2)); np.testing.assert_array_equal(d,[1.,2.])
    with pytest.raises(ValueError,match='fill budget'): complementary_system(F,[1.,2.],max_entries=1)
    with pytest.raises(ValueError,match='RHS'): complementary_system(F,[1.],max_entries=1000)


def grid_operator(side, edit=0.):
    # Independent assembly of the actual depth-cleared perspective model,
    # 2 training cameras, one barycentric point per triangle, ridge and
    # unique material-edge smoothness. Not the camera binding pipeline.
    uv=np.array([(i/(side-1),j/(side-1)) for j in range(side) for i in range(side)])
    v=np.column_stack((.4*uv,np.full(len(uv),2.)))
    f=[]; fine=[]; parent=[]
    for j in range(side-1):
        for i in range(side-1):
            a=j*side+i; f.extend([[a,a+1,a+side],[a+1,a+side+1,a+side]])
            fine.extend([(i//3,j//3)]*2); parent.extend([(i//9,j//9)]*2)
    f=np.array(f); n=len(v); k=3*n; D=.05; w=np.array([.2,.3,.5]); truth=v.copy(); truth[:,2]+=.004+.002*uv[:,0]
    rr=[]; cc=[]; vv=[]; rhs=[]
    def append(ids,block,b):
        rows=np.arange(len(rhs),len(rhs)+len(b)); rhs.extend(b)
        row,col=np.nonzero(block); rr.extend(rows[row]); cc.extend(np.asarray(ids)[col]); vv.extend(block[row,col])
    for camera in (0.,.3):
        t=np.array([-camera,0,0])
        for i,face in enumerate(f):
            q=w@truth[face]+t; p=800*q[:2]/q[2]+400
            if i==0 and camera==0: p[0]+=edit
            L=np.column_stack((800*np.eye(2),400-p)); base=w@v[face]+t
            append((3*face[:,None]+np.arange(3)).ravel(),L@(D*np.hstack([a*np.eye(3) for a in w]))/.22,-L@base/.22)
    for j in range(k): append([j],np.array([[D*.1]]),[0.])
    edges=np.unique(np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1),axis=0)
    for i,j in edges:
        append(np.r_[3*i+np.arange(3),3*j+np.arange(3)],D*.1*np.hstack((np.eye(3),-np.eye(3))),[0.,0.,0.])
    A=sparse.csr_matrix((vv,(rr,cc)),shape=(len(rhs),k)); scale=np.sqrt(np.asarray(A.power(2).sum(axis=0)).ravel()); A=A.multiply(1/scale).tocsr()
    def ownership(labels):
        roster=[set() for _ in range(n)]; lab={l:i for i,l in enumerate(sorted(set(labels)))}
        for face,label in zip(f,labels):
            for j in face: roster[j].add(lab[label])
        return np.repeat([next(iter(x)) if len(x)==1 else -1 for x in roster],3)
    return A,np.array(rhs),ownership(fine),[ownership(parent),np.zeros(k,dtype=int)],scale


@pytest.mark.parametrize('side',[12,18])
def test_connected_compact_grid_and_retained_edit(side):
    A,b,owners,levels,scale=grid_operator(side); F=RegionalSchur(A,owners,**OPTS)
    old=nested_separator(F,b,levels,**SOLVE)
    compact=nested_separator(F,b,levels,compact_rows=True,**SOLVE)
    x,_=compact.full_readback(); y,_=old.full_readback()
    np.testing.assert_allclose(x/scale,y/scale,atol=1e-9)
    assert compact.refinement['total_qr_entries']<old.refinement['total_qr_entries']
    assert compact.refinement['row_sizes'][-1]<old.refinement['row_sizes'][-1]
    B,c,owners,levels,newscale=grid_operator(side,.002)
    G=RegionalSchur(B,owners,previous=F,**OPTS)
    warm=nested_separator(G,c,levels,compact_rows=True,previous=compact,**{**SOLVE,'initial':compact.separator/scale[F.separator]*newscale[G.separator]})
    cold=nested_separator(RegionalSchur(B,owners,**OPTS),c,levels,compact_rows=True,**SOLVE)
    np.testing.assert_allclose(warm.full_readback()[0]/newscale,cold.full_readback()[0]/newscale,atol=1e-9)
    assert warm.refinement['reused_by_level'][0]>0 and warm.refinement['reused_by_level'][1]>0
    assert warm.refinement['refactored_by_level'][-1]==1
    with pytest.raises(ValueError,match='fill budget'): nested_separator(F,b,levels,compact_rows=True,**{**SOLVE,'max_projected_entries':1})


def test_panel_compression_preserves_constant_and_rank_deficiency():
    rng=np.random.default_rng(77)
    for _ in range(40):
        A=rng.normal(size=(30,5)); A[:,4]=A[:,3] # rank-deficient separator
        F=RegionalSchur(A,[0,0,-1,-1,-1],**OPTS); b=rng.normal(size=len(A))
        C,d,_=complementary_system(F,b,max_entries=10000,compress_panels=True)
        assert C.shape==(4,3) and C[-1].nnz==0 and d[-1]>0
        for _ in range(5):
            s=rng.normal(size=3)
            np.testing.assert_allclose(np.linalg.norm(C@s-d),np.linalg.norm(F.project(F.As@s-b)),rtol=1e-12,atol=1e-12)
        # Entire block's separator coefficients absent: preserve all cost in one row.
        G=RegionalSchur(A[:,:2],[0,0],**OPTS)
        C,d,_=complementary_system(G,b,max_entries=10000,compress_panels=True)
        assert C.shape==(1,0)
        np.testing.assert_allclose(d[0],np.linalg.norm(G.project(b)),atol=1e-12)


@pytest.mark.parametrize('side',[12,18,24])
def test_panel_compressed_capture_operator(side):
    A,b,owners,levels,scale=grid_operator(side); F=RegionalSchur(A,owners,**OPTS)
    # Compare against the previous one-level matrix-free separator solver.
    base=F.solve_separator(b,max_iterations=5000).full_readback()[0]
    state=nested_separator(F,b,levels,compact_rows=True,compress_panels=True,**SOLVE)
    x,_=state.full_readback()
    np.testing.assert_allclose(x/scale,base/scale,atol=1e-8)
    assert state.refinement['row_sizes'][-1]<A.shape[0]//2
    assert state.refinement['separator_sizes'][-1]==0
    B,c,owners,levels,newscale=grid_operator(side,.002)
    G=RegionalSchur(B,owners,previous=F,**OPTS)
    warm=nested_separator(G,c,levels,compact_rows=True,compress_panels=True,previous=state,**{**SOLVE,'initial':state.separator/scale[F.separator]*newscale[G.separator]})
    cold=G.solve_separator(c,max_iterations=5000).full_readback()[0]
    np.testing.assert_allclose(warm.full_readback()[0]/newscale,cold/newscale,atol=1e-8)
    assert warm.refinement['reused_by_level'][0]>0 and warm.refinement['reused_by_level'][1]>0


def test_larger_operator_budget_boundary():
    A,b,owners,levels,_=grid_operator(24); F=RegionalSchur(A,owners,**OPTS)
    for compact in (False,True):
        with pytest.raises(ValueError,match='QR budget'):
            nested_separator(F,b,levels,compact_rows=compact,**SOLVE)
    state=nested_separator(F,b,levels,compact_rows=True,compress_panels=True,**SOLVE)
    state.full_readback()
    assert state.refinement['total_qr_entries']<OPTS['max_qr_entries']

import json
import numpy as np
import pytest
from smii.meshing.common_refinement import build_common_refinement
from smii.meshing.body_cloth_map import BodyClothMap
from smii.meshing.material_geometry import reopen_material
from smii.rom.basis import KernelBasis, KernelProjector
from smii.rom.native_history import write_native_history


def square():
    u=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    s=np.array([[0,1,2],[0,2,3]])
    t=np.array([[0,1,3],[1,2,3]])
    return u,s,t


def test_overlay_integral_affine_work_and_noninverse():
    u,s,t=square()
    r=build_common_refinement(u,s,u,t,chart_id="square")
    assert len(r.cells)==4
    affine=3.+2*u[:,0]-u[:,1]
    np.testing.assert_allclose(r.project(affine),affine,atol=1e-12,rtol=0)
    a=np.array([0.,0.,1.,0.])
    b=r.project(a)
    np.testing.assert_allclose(b,[0.,.25,1.,.25],atol=1e-12,rtol=0)
    assert np.ones(4)@r.source_mass@a==pytest.approx(np.ones(4)@r.target_mass@b)
    np.testing.assert_allclose(r.error_by_target_face(a,b),[.25,.25],atol=1e-12)
    assert not np.allclose(r.reverse_project(b),a)
    f=np.array([1.,-2.,3.,4.])
    assert f@b==pytest.approx(r.pullback_load(f)@a)
    with pytest.raises(ValueError,match="coverage"):
        build_common_refinement(u,s,u*.5,t,chart_id="square")
    with pytest.raises(ValueError,match="orientation"):
        build_common_refinement(u,s,u,t[:,::-1],chart_id="square")
    with pytest.raises(ValueError,match="budget"):
        build_common_refinement(u,s,u,t,chart_id="square",max_pairs=1)


def test_overlay_different_node_counts_and_exact_affine_recovery():
    u,s,_=square()
    fine=np.vstack((u,[.5,.5]))
    faces=np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]])
    r=build_common_refinement(u,s,fine,faces,chart_id="square")
    values=np.array([1.,2.,4.,3.])
    p=r.project(values)
    np.testing.assert_allclose(p,[1.,2.,4.,3.,2.5],atol=1e-12)
    np.testing.assert_allclose(r.reverse_project(p),values,atol=1e-12)
    np.testing.assert_allclose(r.error_by_target_face(values,p),0.,atol=1e-12)


def test_moving_body_cloth_anchor_work_and_normal_derivative():
    u,s,_=square()
    xyz=np.column_stack((u,np.zeros(4)))
    ids=np.array([0,1,0])
    w=np.array([[.2,.3,.5],[.3,.4,.3],[.6,.3,.1]])
    residual=np.array([[.1,-.05,.3],[-.1,.2,.2],[.05,.05,.1]])
    cloth=reopen_material(xyz,s,ids,w,residual)
    m=BodyClothMap.bind(xyz,s,cloth,ids,w,residual,tolerance_m=1e-12)
    rng=np.random.default_rng(7)
    d=rng.normal(size=xyz.shape)
    q=rng.normal(size=cloth.shape)
    j=m.tangent(xyz,d)
    fd=(m.geometry(xyz+1e-6*d)-m.geometry(xyz-1e-6*d))/2e-6
    np.testing.assert_allclose(fd,j,atol=1e-9,rtol=0)
    assert np.sum(q*j)==pytest.approx(np.sum(d*m.pullback_force(xyz,q)),abs=1e-12)
    np.testing.assert_allclose(m.pullback_force(xyz,q).sum(axis=0),q.sum(axis=0))
    np.testing.assert_allclose(m.scalar(np.ones(4)),np.ones(3))
    with pytest.raises(ValueError,match="does not reopen"):
        BodyClothMap.bind(xyz,s,cloth+1.,ids,w,residual,tolerance_m=1e-12)


def test_nonorthogonal_weighted_basis_fit_and_rank():
    B=np.array([[1.,2.],[2.,0.],[3.,1.]])
    m=np.array([1.,2.,3.])
    p=KernelProjector(KernelBasis.from_arrays(B,mass_diagonal=m))
    y=B@np.array([2.,-1.])
    fit=p.fit_field(y)
    assert fit["rank"]==2
    np.testing.assert_allclose(fit["coefficients"],[2.,-1.],atol=1e-12)
    np.testing.assert_allclose(fit["residual"],0.,atol=1e-12)
    assert not np.allclose(p.encode(y),fit["coefficients"])
    rank_one=KernelProjector(KernelBasis.from_arrays(np.ones((3,2))))
    out=rank_one.fit_field([1.,2.,3.])
    assert out["rank"]==1
    np.testing.assert_allclose(out["coefficients"],[1.,1.])
    np.testing.assert_allclose(out["residual"],[-1.,0.,1.],atol=1e-12)


def test_native_history_keeps_zero_weight_and_rejections(tmp_path):
    u,s,_=square()
    xyz=np.column_stack((u,np.zeros(4)))
    rows=[{"pose_id":"same","weight":1.,"vertices":xyz,"field":np.ones(4),
           "metadata":{"source_ordinal":0}},
          {"pose_id":"same","weight":0.,"vertices":xyz+[0.,0.,.1],"field":np.arange(4.),
           "metadata":{"source_ordinal":2}}]
    rejected=[{"ordinal":1,"pose_id":"rejected","reason":"sampler_legality_filter","score":1.}]
    path=write_native_history(tmp_path/"native.npz",xyz,s,rows,rejected,
                              total_samples=3,provenance={"fixture":"native"})
    with np.load(path,allow_pickle=False) as z:
        np.testing.assert_array_equal(z["ordinal"],[0,2])
        np.testing.assert_array_equal(z["weight"],[1.,0.])
        np.testing.assert_array_equal(z["posed_vertices"][1],rows[1]["vertices"])
        np.testing.assert_array_equal(z["seam_sensitivity"][1],rows[1]["field"])
        assert json.loads(str(z["metadata_json"]))["rejected"]==rejected
    with pytest.raises(ValueError,match="roster"):
        write_native_history(tmp_path/"bad.npz",xyz,s,rows,[],
                             total_samples=3,provenance={"fixture":"native"})

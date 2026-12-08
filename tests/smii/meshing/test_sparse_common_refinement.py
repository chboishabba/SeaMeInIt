import numpy as np
import pytest
from smii.meshing.common_refinement import build_common_refinement


def grid(n,reverse=False):
    uv=np.array([(x/(n-1),y/(n-1)) for y in range(n) for x in range(n)])
    f=np.array([t for y in range(n-1) for x in range(n-1) for a in (n*y+x,)
                for t in (((a,a+1,a+n),(a+1,a+n+1,a+n)) if reverse else
                          ((a,a+1,a+n+1),(a,a+n+1,a+n)))])
    return uv,f


def test_sparse_overlay_matches_dense_and_work_adjoint():
    s,sf=grid(4)
    t,tf=grid(5,True)
    d=build_common_refinement(s,sf,t,tf,chart_id="declared",backend="dense")
    q=build_common_refinement(s,sf,t,tf,chart_id="declared",backend="sparse")
    for k in ("source_mass","target_mass","cross_mass"):
        np.testing.assert_allclose(getattr(q,k).toarray(),getattr(d,k),atol=1e-14)
    rng=np.random.default_rng(3)
    u=rng.normal(size=(len(s),3))
    f=rng.normal(size=(len(t),3))
    np.testing.assert_allclose(q.project(u),d.project(u),atol=1e-12)
    np.testing.assert_allclose(q.reverse_project(f),d.reverse_project(f),atol=1e-12)
    np.testing.assert_allclose(q.pullback_load(f),d.pullback_load(f),atol=1e-12)
    assert np.sum(q.project(u)*f)==pytest.approx(np.sum(u*q.pullback_load(f)),abs=1e-12)
    np.testing.assert_allclose(q.nodal_error_envelope(u[:,0],q.project(u)[:,0]),
                               d.nodal_error_envelope(u[:,0],d.project(u)[:,0]),atol=1e-12)
    assert q.visited_pairs<d.visited_pairs
    with pytest.raises(ValueError,match="pair budget"):
        build_common_refinement(s,sf,t,tf,chart_id="declared",backend="sparse",max_pairs=1)


def test_large_sparse_overlay_affine_and_conservation():
    s,sf=grid(25)
    t,tf=grid(26,True)
    q=build_common_refinement(s,sf,t,tf,chart_id="declared",backend="sparse",max_pairs=100000)
    assert q.visited_pairs<len(sf)*len(tf)//10
    assert q.source_mass.nnz<8*len(s) and q.target_mass.nnz<8*len(t)
    a=2+s[:,0]-3*s[:,1]
    b=2+t[:,0]-3*t[:,1]
    np.testing.assert_allclose(q.project(a),b,atol=1e-11,rtol=0)
    assert np.max(q.nodal_error_envelope(a,b))<1e-12
    f=np.sin(t[:,0]+t[:,1])
    assert q.pullback_load(f).sum()==pytest.approx(f.sum(),abs=1e-10)

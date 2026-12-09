import numpy as np
import pytest
from dataclasses import replace
from smii.pipelines.addressed_capture import Address, PinholeVisibility
from smii.pipelines.capture_transport import stencil_transport, swept_other_faces
from smii.pipelines.addressed_rgb import triangulate_point
from test_addressed_rgb import fixture, camera, project, groups, fit


def test_signed_stencil_bound_is_sharp_and_shared_edge_zero():
    v,f,_=fixture(); rng=np.random.default_rng(369); D=.05
    for _ in range(200):
        a,b=Address(0,rng.dirichlet(np.ones(3))),Address(1,rng.dirichlet(np.ones(3)))
        offset,r=stencil_transport(v,f,a,b,displacement_m=D)
        q=np.zeros(len(v)); q[f[a.face_id]]-=a.barycentric; q[f[b.face_id]]+=b.barycentric
        x=v+D*np.sign(q[:,None])*np.array([[0.,0.,1.]])
        diff=b.barycentric@x[f[1]]-a.barycentric@x[f[0]]-offset
        assert np.linalg.norm(diff)==pytest.approx(r,abs=1e-12)
    a,b=Address(0,np.array([0.,.5,.5])),Address(1,np.array([.5,0.,.5]))
    offset,r=stencil_transport(v,f,a,b,displacement_m=D)
    assert not offset.any() and r==0.
    with pytest.raises(ValueError,match='ordered material face'):
        stencil_transport(v,np.array([[-1,1,2],[1,3,2]]),a,b,displacement_m=D)


def test_transported_ellipsoids_contain_perturbed_material_points():
    v,f,_=fixture(); rng=np.random.default_rng(72); D=.02
    cams=[camera(0),camera(.3),camera(-.3)]; views=[PinholeVisibility(v,f,c) for c in cams]
    a=Address(0,np.array([.4,.3,.3])); aa=[a,Address(0,np.array([.399,.302,.299])),Address(0,np.array([.403,.298,.299]))]
    offsets,radii=map(np.asarray,zip(*(stencil_transport(v,f,a,b,displacement_m=D) for b in aa)))
    for _ in range(200):
        delta=rng.normal(size=v.shape); delta*=D*rng.random((len(v),1))/np.linalg.norm(delta,axis=1,keepdims=True)
        x=v+delta; truth=a.barycentric@x[f[0]]
        px=np.array([project(b.barycentric@x[f[0]],c) for b,c in zip(aa,cams)])
        noise=rng.normal(size=(3,2)); noise*=.05/np.linalg.norm(noise,axis=1,keepdims=True)
        out=triangulate_point(views,px+noise,[.5]*3,[[1.8,2.2]]*3,max_radius_m=.1,reference_offsets=offsets,transport_radii=radii)
        diff=truth-out['point_m']; assert np.linalg.norm(out['principal_directions'].T@diff/out['principal_radii_m'])<=1+1e-12
        assert out['pixel_residuals'][1] is None


def test_jittered_rgb_fit_and_cap():
    v,f,atlas=fixture(); truth=v.copy(); truth[:3,2]+=[.006,.009,.012]; a,b=groups(truth,atlas)
    def jitter(g):
        view=g.views[1]; uv=view.uv.copy(); uv[:,0]+=.001; uv[:,1]-=.001
        points=np.array([atlas.resolve(1,u).barycentric@truth[f[0]] for u in uv])
        return replace(g,views=(g.views[0],replace(view,uv=uv,pixels=project(points,view.camera))))
    a,b=map(jitter,(a,b))
    with pytest.raises(ValueError,match='identical material stencil'): fit(v,f,atlas,a,b)
    out=fit(v,f,atlas,a,b,max_transport_m=.002,inspect_swept_visibility=True)
    assert np.max(np.abs(out['vertices_m']-truth))<.0001
    assert out['unobserved_vertex_ids'].tolist()==[3] and out['promotion']==0
    assert out['triangulation'][0][0]['transport_radii_m'][1]>0
    assert 'possible_other_occluders' in out['triangulation'][0][0]
    with pytest.raises(ValueError,match='transport exceeds'): fit(v,f,atlas,a,b,max_transport_m=.0001)


def ray_hit(tri,ray):
    # independent 3D ray-triangle linear solve, not projected barycentrics
    m=np.column_stack((tri[1]-tri[0],tri[2]-tri[0],-ray))
    if abs(np.linalg.det(m))<1e-14: return None
    u,v,t=np.linalg.solve(m,-tri[0]); return t if u>=0 and v>=0 and u+v<=1 and t>0 else None


def test_swept_visibility_oracle_and_new_occluder():
    rng=np.random.default_rng(369); D=.08
    v=np.array([[-.1,-.1,2.],[.1,-.1,2.],[0,.2,2.],[-.05,-.05,1.],[.05,-.05,1.],[0,.1,1.]])+np.array([[0.,0.,0.]]*3+[[.12,0.,0.]]*3)
    # distant screen triangles and triangles behind the target
    distant=rng.uniform(-.03,.03,(90,3))+np.repeat(rng.uniform([.5,-.2,1.],[1.,.2,3.],(30,3)),3,axis=0)
    v=np.vstack((v,distant)); f=np.arange(len(v)).reshape(-1,3); a=Address(0,np.array([1/3]*3))
    vis=PinholeVisibility(v,f,camera(0)); keep=set(swept_other_faces(vis,a,displacement_m=D))
    assert 1 in keep and len(keep)<len(f)-1
    checked=0; hits=0
    for _ in range(300):
        delta=rng.normal(size=v.shape); delta*=D*rng.random((len(v),1))/np.linalg.norm(delta,axis=1,keepdims=True)
        x=v+delta; p=a.barycentric@x[f[0]]; ray=p/p[2]
        for j in range(1,len(f)):
            t=ray_hit(x[f[j]],ray); checked+=1
            if t is not None and t<=p[2]:
                hits+=1; assert j in keep
    # deterministic translated blocker + target shift creates an actual hit
    x=v.copy(); x[:3,0]+=.08; x[3:6,0]-=.08
    p=a.barycentric@x[f[0]]; t=ray_hit(x[f[1]],p/p[2]); assert t is not None and t<p[2]
    assert 1 in keep and checked==9300
    # Force a second random cohort into the newly occluding region without
    # exceeding the same displacement ball. This exercises actual hits.
    for _ in range(100):
        jitter=rng.normal(size=v.shape); jitter*=.005/np.linalg.norm(jitter,axis=1,keepdims=True)
        x=v+jitter; x[:3,0]+=.075; x[3:6,0]-=.075
        p=a.barycentric@x[f[0]]; ray=p/p[2]
        t=ray_hit(x[f[1]],ray)
        assert t is not None and t<p[2] and 1 in keep

    assert 1 not in set(swept_other_faces(vis,a,displacement_m=0.))


def test_near_plane_retention_and_target_refusal():
    v=np.array([[0.,0.,2.],[.2,0.,2.],[0.,.2,2.],[.1,.1,.05],[.2,.1,.05],[.1,.2,.05]])
    f=np.array([[0,1,2],[3,4,5]]); vis=PinholeVisibility(v,f,camera(0)); a=Address(0,np.array([.5,.25,.25]))
    assert 1 in swept_other_faces(vis,a,displacement_m=.1)
    with pytest.raises(ValueError,match='near plane'): swept_other_faces(vis,a,displacement_m=2.)


def test_uniform_clearance_plane_and_frame_gate():
    from smii.pipelines.capture_transport import swept_visibility_status
    v=np.array([[-.3,-.3,2.],[.3,-.3,2.],[0.,.3,2.]])
    f=np.array([[0,1,2]]); a=Address(0,np.array([1/3]*3)); c=camera(0)
    vis=PinholeVisibility(v,f,c)
    out=swept_visibility_status(vis,a,displacement_m=.01)
    assert out['conditional_clear'] and out['plane_volume_margin_m3']>0
    rng=np.random.default_rng(76)
    for _ in range(100):
        delta=rng.normal(size=v.shape); delta*=.01/np.linalg.norm(delta,axis=1,keepdims=True)
        x=v+delta; point=a.barycentric@x[f[0]]; px=project(point,c)
        PinholeVisibility(x,f,c).reopen(a,px,pixel_tolerance=1e-8)
        assert np.all(px>=out['screen_bounds_px'][0]) and np.all(px<=out['screen_bounds_px'][1])
    # The large domain permits degenerate/grazing triangles: no clearance.
    assert not swept_visibility_status(vis,a,displacement_m=.4)['conditional_clear']
    v[:,0]+=1.1; vis=PinholeVisibility(v,f,c)
    assert not swept_visibility_status(vis,a,displacement_m=.01)['conditional_clear']

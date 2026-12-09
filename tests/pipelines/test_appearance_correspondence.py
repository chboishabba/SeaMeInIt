import numpy as np
import pytest
from dataclasses import replace
from smii.pipelines.appearance_correspondence import CanonicalMaterialRoster, match_fullbright
from smii.pipelines.photometric_capture import reflectance_bounds, reflectance_rows
from test_addressed_rgb import fixture, camera, project
from test_direct_capture import fit


def canonical(rho,light):
    A=reflectance_rows(np.eye(3),[light]); out=reflectance_bounds(A,A@rho-.0001,A@rho+.0001,np.eye(3))
    return out['lower'],out['upper']


def scene():
    v,f,atlas=fixture(); uv=np.array([[.1,.1],[.7,.1],[.1,.7]])
    rho=np.array([[.2,.8,.4],[.6,.2,.3],[.4,.5,.8]])
    intervals=[canonical(x,[.2,.8,.4]) for x in rho]
    roster=CanonicalMaterialRoster(atlas.carrier_id,'linear canonical RGB',np.ones(3,dtype=int),uv,*map(np.asarray,zip(*intervals)))
    truth=v.copy(); truth[:3,2]+=[.006,.009,.012]
    points=np.array([atlas.resolve(1,u).barycentric@truth[f[0]] for u in uv])
    return v,f,atlas,roster,rho,truth,points


def match(v,f,atlas,roster,c,px,lo,hi,name='view',**kw):
    policy=dict(displacement_m=.05,appearance_error=np.zeros(3),complete_roster=True,reference_pixel_tolerance=3.,max_pairs=100,max_checks=1000)
    return match_fullbright(v,f,atlas,roster,c,name,roster.target_id,px,np.full(len(px),.1),np.tile([1.8,2.2],(len(px),1)),lo,hi,**(policy|kw))


def test_fullbright_correspondence_to_sparse_inverse():
    v,f,atlas,roster,rho,truth,points=scene(); views=[]
    for i,(baseline,order) in enumerate(zip([0,.3,-.3,.15],[[2,0,1],[1,2,0],[0,2,1],[1,0,2]])):
        c=camera(baseline); lo,hi=map(np.asarray,zip(*(canonical(rho[j],[.8,.2,.9]) for j in order)))
        out=match(v,f,atlas,roster,c,project(points[order],c),lo,hi,name=str(i))
        assert out['accepted_candidate_ids'].tolist()==order and out['promotion']==0
        views.append(out['view'])
    out=fit(v,f,atlas,views[:2],views[2:],face_regions=[0,1],bound_vertex_ids=[0,1,2])
    np.testing.assert_allclose(out['vertices_m'],truth,atol=1e-7)
    assert out['unobserved_vertex_ids'].tolist()==[3]


def test_ambiguity_incomplete_and_work_refusal():
    v,f,atlas,roster,rho,truth,points=scene(); c=camera(0.)
    broad=replace(roster,lower=np.zeros((3,3)),upper=np.ones((3,3)))
    lo,hi=np.zeros((1,3)),np.ones((1,3)); px=project(points[[0]],c)
    out=match(v,f,atlas,broad,c,px,lo,hi,displacement_m=.4)
    assert out['status']==('ambiguous',) and out['view'] is None
    a,b=canonical(rho[0],[.8,.2,.9])
    resolved=match(v,f,atlas,roster,c,px,a[None],b[None],displacement_m=.4)
    assert resolved['status']==('unique_conditional',) and resolved['accepted_candidate_ids'].tolist()==[0]
    out=match(v,f,atlas,broad,c,px,lo,hi)
    assert out['status']==('unique_conditional',) and out['accepted_candidate_ids'].tolist()==[0]
    out=match(v,f,atlas,roster,c,px,lo,hi,complete_roster=False)
    assert out['status']==('incomplete_roster',) and out['view'] is None
    with pytest.raises(ValueError,match='work budget'): match(v,f,atlas,roster,c,px,lo,hi,max_pairs=1)


def test_duplicate_queries_and_colour_collision_refused():
    v,f,atlas,roster,rho,truth,points=scene(); c=camera(0.)
    lo,hi=canonical(rho[0],[.8,.2,.9]); px=project(points[[0,0]],c)
    out=match(v,f,atlas,roster,c,px,np.tile(lo,(2,1)),np.tile(hi,(2,1)))
    assert out['status']==('duplicate_candidate','duplicate_candidate') and out['view'] is None
    out=match(v,f,atlas,roster,c,px[:1],np.ones((1,3)),np.ones((1,3)))
    assert out['status']==('no_candidate',) and out['view'] is None


def test_swept_geometry_never_discards_admissible_points():
    v,f,atlas,roster,rho,truth,points=scene(); c=camera(.3); rng=np.random.default_rng(369)
    for _ in range(100):
        delta=rng.normal(size=v.shape); delta*=.05*rng.random((len(v),1))/np.linalg.norm(delta,axis=1,keepdims=True)
        x=v+delta; j=int(rng.integers(3)); a=atlas.resolve(1,roster.uv[j]); p=a.barycentric@x[f[a.face_id]]
        noise=rng.normal(size=2); noise*=.09/np.linalg.norm(noise); px=project(p[None],c)+noise
        lo,hi=canonical(rho[j],[.8,.2,.9]); out=match(v,f,atlas,roster,c,px,lo[None],hi[None])
        assert j in out['candidate_ids'][0]


def test_duplicate_material_roster_and_target_mismatch():
    v,f,atlas,roster,rho,truth,points=scene(); c=camera(0.)
    uv=roster.uv.copy(); uv[1]=uv[0]
    px=project(points[[0]],c); lo,hi=np.zeros((1,3)),np.ones((1,3))
    with pytest.raises(ValueError,match='duplicate canonical material stencil'):
        match(v,f,atlas,replace(roster,uv=uv),c,px,lo,hi)
    with pytest.raises(ValueError,match='canonical matching policy'):
        match_fullbright(v,f,atlas,roster,c,'v','other target',px,[.1],[[1.8,2.2]],lo,hi,
            displacement_m=.05,appearance_error=np.zeros(3),complete_roster=True,
            reference_pixel_tolerance=3.,max_pairs=100,max_checks=1000)

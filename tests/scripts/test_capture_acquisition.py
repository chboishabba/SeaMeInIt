import numpy as np
import pytest
from smii.body.multiview.active_capture import CaptureBlock
from smii.body.multiview.capture_remainder import skeleton_capture
from scripts.diagnose_capture_geometry import plan_capture_acquisition


def fixture():
    rest=np.array([[0.,0.,0.],[1.,0.,0.]])
    modes=np.zeros((2,3,2)); modes[1,0,0]=modes[1,2,1]=1.
    parents=np.array([-1,0]); mean_pose=np.zeros((2,3))
    _,j,rem,_=skeleton_capture(rest,modes,parents,mean_pose[None],[1.],[[0.,0.]],[1],[[1.]],shape_radius=1.,rotation_radius=0.,scale_radius=0.)
    current=CaptureBlock(j[:,:2],np.empty((2,0)),.05,0.,rem)
    plan=dict(vertex_ids=[1],tolerances=[.1],radius_floor=1e-8,candidates={})
    return plan,(rest,modes,parents,mean_pose,modes,current,np.array([0.,2.]),2.)


def view(yaw,radius=0.):
    return dict(kind='skeletal_view',angles=[[0.,yaw,0.],[0.,0.,0.]],scale=1.,shift=[0.,0.],joint_ids=[1],confidence=[1.],base_nuisance_radii=[radius,0.,0.],observation_radius=.05)


def test_actual_skeletal_candidate_reuses_geometry():
    plan,args=fixture()
    plan['candidates']={'front':view(0.),'side':view(np.pi/2),'uncalibrated':view(np.pi/2,2.)}
    arrays, report=plan_capture_acquisition(plan,*args)
    assert report['selected']=='side'
    assert report['candidate_worst_ratios']['side']<1.
    assert report['candidate_worst_ratios']['front']==pytest.approx(20.)
    assert report['candidate_worst_ratios']['uncalibrated']==pytest.approx(20.)
    assert arrays['acquisition_candidate_bounds'].shape==(3,1)


def test_signed_span_and_prior_envelope():
    plan,args=fixture()
    plan['candidates']={'depth':dict(kind='signed_template_span',vertices=[0,1],axis=[0.,0.,1.],observation_radius=.05)}
    arrays,report=plan_capture_acquisition(plan,*args)
    assert report['selected']=='depth'
    assert report['candidate_worst_ratios']['depth']<1.
    args=(*args[:-2],np.array([0.,.01]),args[-1])
    arrays,report=plan_capture_acquisition(plan,*args)
    assert report['selected'] is None
    assert arrays['acquisition_baseline'][0]==pytest.approx(.01)


def test_surface_candidates_and_address_validation():
    plan,args=fixture()
    # Small declared shape domain; the surface point is sensitive to depth.
    rest,modes,parents,mean_pose,_,_,_,_=args
    rest=np.array([[0.,0.,0.],[0.,0.,1.]])
    _,j,rem,_=skeleton_capture(rest,modes,parents,mean_pose[None],[1.],[[0.,0.]],[1],[[1.]],shape_radius=.1,rotation_radius=0.,scale_radius=0.)
    current=CaptureBlock(j[:,:2],np.empty((2,0)),.001,0.,rem)
    args=(rest,modes,parents,mean_pose,modes,current,np.array([0.,.2]),.2)
    plan['tolerances']=[.02]
    plan['candidates']={
        'depth_point':dict(kind='template_points',vertex_ids=[1],axes=[[0.,0.,1.]],observation_radius=.001),
        'distance':dict(kind='template_distance',vertices=[0,1],observation_radius=.001),
    }
    shaped=rest
    arrays,report=plan_capture_acquisition(plan,*args,shaped=shaped)
    assert report['selected']=='depth_point'
    assert report['candidate_worst_ratios']['distance']<1.
    assert report['candidate_worst_ratios']['depth_point']<report['candidate_worst_ratios']['distance']
    with pytest.raises(ValueError,match='distance addresses'):
        plan_capture_acquisition(plan,*args)
    plan['candidates']['depth_point']['axes']=[[0.,0.,2.]]
    with pytest.raises(ValueError,match='point projections'):
        plan_capture_acquisition(plan,*args,shaped=shaped)

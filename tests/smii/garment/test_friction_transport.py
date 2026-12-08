import numpy as np
import pytest
from smii.garment.friction_history import TangentialReturn
from smii.garment.friction_transport import edge_transition,verify_crossing,frame_body_reaction


def test_folded_transition_and_frozen_frame_adjoint():
    b=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
    f=np.array([[0,1,2],[1,0,3]])
    x=np.array([[.2,.03,.1]])
    a=TangentialReturn.bind(b,f,[0],x,[100.],[2.],[.5])
    old=a.state(x+[.005,0,0]);old['body_face_ids']=np.array([0])
    change,*_=edge_transition(b,f,0,1)
    reverse,*_=edge_transition(b,f,1,0)
    np.testing.assert_allclose(reverse(change(old['plastic_after_m'][0])),old['plastic_after_m'][0],atol=1e-12)
    y=np.array([[.205,.1,.03]])
    term=TangentialReturn.bind(b,f,[1],y,[100.],[2.],[.5],old)
    state=term.state(y)
    verify_crossing(b,f,np.array([1]),old,state)
    np.testing.assert_allclose(term.anchor[0],change(old['plastic_after_m'][0]),atol=1e-12)
    assert state['mode'][0]==2 and state['dissipated_j'][0]>0
    force=frame_body_reaction(b,f,np.array([1]),y,term)
    cloth=state['force_n']
    np.testing.assert_allclose(force.sum(axis=0)+cloth.sum(axis=0),0.,atol=1e-12)
    np.testing.assert_allclose(np.cross(b,force).sum(axis=0)+np.cross(y,cloth).sum(axis=0),0.,atol=1e-12)
    rng=np.random.default_rng(12); vel=rng.normal(size=b.shape); eps=1e-7
    def energy(q):
        z=TangentialReturn.bind(q,f,[1],y,[100.],[2.],[.5])
        z=TangentialReturn(z.origins,z.axes,term.anchor,z.stiffness,z.normal_load,z.mu)
        return z.response(y)[0]
    derivative=(energy(b+eps*vel)-energy(b-eps*vel))/(2*eps)
    assert derivative==pytest.approx(-np.sum(force*vel),abs=1e-8)
    with pytest.raises(ValueError,match='outside'):
        verify_crossing(b,f,np.array([1]),old,term.state(y+[2.,0,0]))
    with pytest.raises(ValueError,match='oriented'):
        edge_transition(b,np.array([[0,1,2],[0,1,3]]),0,1)


def test_actual_declared_face_switch():
    from smii.garment.history_physics import BoundHistory,history_evaluator,finite_demand_gate
    from smii.garment.cut_domain import materialize_cut_domain
    from smii.garment.joint_metric import MembraneLaw
    b=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.],[0.,-2.,0.]])
    bf=np.array([[0,1,2],[1,0,3]])
    v=np.array([[.3,.1,.1],[.4,.1,.1],[.3,.2,.1]])
    f=np.array([[0,1,2]]); d=materialize_cut_domain(v,f,[])
    uv=tuple(c.vertices[:,:2] for c in d.charts)
    law=MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)
    field={'actual':np.full(3,330.),'reconstructed':np.full(3,330.),'absolute_error':np.zeros(3)}
    rows=[]
    for i,shift in ((0,0.),(1,-.4)):
        x=v+[0.,shift,0.]; free=np.zeros_like(v,dtype=bool);free[:,2]=True
        load=np.zeros_like(v);load[:,2]=-1.
        src={'applied_n':load,'free_mask':free,'heat_w':np.zeros(3),'fixed_k':{0:300.,2:300.},'separator':(1,), 'body_surface':(b,bf)}
        rows.append(BoundHistory(i,'same',float(i==0),x,src,{'cap':field}))
    policy={'surface_policy':{'backend':'trust','clearance_m':.1,'trust_radius_m':.02,'require_outside_closed':False},
        'metric_damping_n_per_m':.05,'friction_history':{'body_face_ids':[[0]*3,[1]*3],
        'stiffness_n_per_m':[100.]*3,'mu':[.05]*3,'reaction_tolerance_n':1e-6,
        'normal_load_mode':'coupled','steps':[((0,'same'),[0.]*3),((1,'same'),[0.]*3)]}}
    result=history_evaluator(tuple(rows),lambda r,o:finite_demand_gate(r,o,temperature_cap_field='cap'),lambda *_:[1.],policy)('m',d,uv,[law],[r.xyz_m for r in rows],[1.,0.])
    assert result is not None
    a,c=[r['result']['friction_state'] for r in result['histories']]
    np.testing.assert_array_equal(c['body_face_ids'],[1]*3)
    np.testing.assert_allclose(c['actual_normal_reaction_n'],1.,atol=1e-6)
    assert np.all(c['mode']==2)
    assert c['dissipated_j'].sum()==pytest.approx(3*.05*(.4-.0005))
    np.testing.assert_allclose(c['body_tangential_reaction_n'].sum(axis=0)+c['force_n'].sum(axis=0),0.,atol=1e-12)

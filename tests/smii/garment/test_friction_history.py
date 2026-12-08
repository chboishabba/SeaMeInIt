import numpy as np
import pytest
from smii.garment.friction_history import TangentialReturn
from smii.garment.separator_design import physical_nodal_factors


def test_return_map_stick_slip_reverse_open_and_frame_motion():
    b=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]])
    f=np.array([[0,1,2]])
    x=np.array([[.2,.2,.1]])
    def bind(body,seed,N=2.,previous=None):
        return TangentialReturn.bind(body,f,[0],seed,[100.],[N],[.5],previous)
    a=bind(b,x)
    s=a.state(x+[.005,0,0])
    assert s['mode'][0]==1 and s['force_n'][0,0]==pytest.approx(-.5)
    assert s['dissipated_j'][0]==0
    q=x+[.03,0,0]
    s=a.state(q)
    assert s['mode'][0]==2 and s['force_n'][0,0]==pytest.approx(-1.)
    assert s['stored_j'][0]==pytest.approx(.005)
    assert s['dissipated_j'][0]==pytest.approx(.02)
    fs,_=physical_nodal_factors(1,friction=a)
    assert fs[0].evaluate(np.column_stack((q,[300.])))==pytest.approx(a.response(q)[0])
    eps=1e-7
    fd=(a.response(q+[eps,0,0])[0]-a.response(q-[eps,0,0])[0])/(2*eps)
    assert fd==pytest.approx(-s['force_n'][0,0],abs=1e-8)
    R=np.array([[0.,-1,0],[1,0,0],[0,0,1]])
    shift=np.array([.4,.2,.3])
    moved=bind(b@R.T+shift,q@R.T+shift,previous=s)
    np.testing.assert_allclose(moved.state(q@R.T+shift)['force_n'],s['force_n']@R.T,atol=1e-12)
    reverse=moved.state((q-[.015,0,0])@R.T+shift)
    assert reverse['mode'][0]==1 and reverse['force_n'][0,1]==pytest.approx(.5)
    opened=bind(b,q,N=0.,previous=s).state(q+[.5,0,0])
    assert opened['mode'][0]==0 and opened['dissipated_j'][0]==0 and opened['stored_j'][0]==0
    closed=bind(b,q+[.5,0,0],previous=opened).state(q+[.5,0,0])
    assert closed['mode'][0]==1 and np.linalg.norm(closed['force_n'])==0


def test_actual_history_reaction_and_opening():
    from smii.garment.history_physics import BoundHistory,history_evaluator,finite_demand_gate
    from smii.garment.cut_domain import materialize_cut_domain
    from smii.garment.joint_metric import MembraneLaw
    v=np.array([[.1,.1,.1],[.3,.1,.1],[.1,.3,.1]])
    f=np.array([[0,1,2]])
    b=np.array([[0.,0.,0.],[2.,0.,0.],[0.,2.,0.]])
    d=materialize_cut_domain(v,f,[])
    uv=tuple(c.vertices[:,:2] for c in d.charts)
    law=MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)
    field={'actual':np.full(3,330.),'reconstructed':np.full(3,330.),'absolute_error':np.zeros(3)}
    rows=[]; steps=[]
    for i,N,fx,z in ((0,1.,.01,.1),(1,1.,.2,.1),(2,0.,0.,.2),(3,1.,0.,.1)):
        x=v.copy(); x[:,2]=z
        free=np.zeros_like(v,dtype=bool); free[:,2]=True; free[1,0]=True
        load=np.zeros_like(v); load[:,2]=-N; load[1,0]=fx
        src={'applied_n':load,'free_mask':free,'heat_w':np.zeros(3),'fixed_k':{0:300.,2:300.},
             'separator':(1,),'body_surface':(b,f)}
        rows.append(BoundHistory(i,'same',float(i==0),x,src,{'cap':field}))
        steps.append(((i,'same'),np.full(3,N)))
    policy={'surface_policy':{'backend':'trust','clearance_m':.1,'trust_radius_m':.05,'require_outside_closed':False},
            'metric_damping_n_per_m':.05,'membrane_steps':150,'max_coupling_steps':2,
            'friction_history':{'body_face_ids':[0]*3,'stiffness_n_per_m':[100.]*3,'mu':[.05]*3,
                'reaction_tolerance_n':1e-6,'steps':steps}}
    def evaluate(pol):
        return history_evaluator(tuple(rows),lambda r,o:finite_demand_gate(r,o,temperature_cap_field='cap'),lambda *_:[1.],pol)('m',d,uv,[law],[r.xyz_m for r in rows],[1.,0.,0.,0.])
    result=evaluate(policy)
    assert result is not None
    states=[r['result']['friction_state'] for r in result['histories']]
    print([(s['mode'].tolist(),s['actual_normal_reaction_n'].tolist(),s['dissipated_j'].sum()) for s in states])
    assert [s['mode'][1] for s in states]==[1,2,0,1]
    np.testing.assert_array_equal(states[1]['plastic_before_m'],states[0]['plastic_after_m'])
    assert states[1]['dissipated_j'].sum()>0
    assert states[2]['stored_j'].sum()==0 and states[3]['dissipated_j'].sum()==0
    bad={**policy,'friction_history':{**policy['friction_history'],'steps':[(steps[0][0],np.full(3,1.1)),*steps[1:]]}}
    assert evaluate(bad) is None
    coupled={**policy,'friction_history':{**policy['friction_history'],
        'normal_load_mode':'coupled','steps':[(key,np.zeros(3)) for key,_ in steps]}}
    recovered=evaluate(coupled)
    assert recovered is not None
    for a,row in zip(states,recovered['histories']):
        other=row['result']['friction_state']
        np.testing.assert_allclose(other['force_n'],a['force_n'],atol=1e-8)
        np.testing.assert_allclose(other['plastic_after_m'],a['plastic_after_m'],atol=1e-8)
        assert other['reaction_iterations']==(2 if np.any(a['normal_load_n']) else 1)
    assert evaluate({**coupled,'friction_history':{**coupled['friction_history'],
                    'max_reaction_iterations':1}}) is None


def test_public_friction_export(tmp_path):
    from test_public_native_acceptance import build_case
    from smii.garment.full_suit_partition import FullSuitPartitioner,export_selected_pattern
    from smii.manufacturing.selected_export import selected_assembly_arrays
    import json
    from copy import deepcopy
    c=build_case(tmp_path); c.pop('scope'); c['cuts']=[[]]
    c['solver_policy']['surface_policy']['clearance_m']=.099
    def bc(key,body,cloth,demand):
        free=np.zeros((4,3),dtype=bool); free[:,2]=True; free[3,0]=True
        load=np.zeros((4,3)); load[:,2]=-1.; load[3,0]=.01 if key[0]==0 else .2
        return dict(provenance='synthetic',applied_n=load,free_mask=free,
                    heat_w=np.zeros(4),fixed_k={0:300.,1:300.,2:300.},separator=[3])
    c['boundary_conditions']=bc
    c['solver_policy'].update(friction_history=dict(body_face_ids=[0]*4,
        stiffness_n_per_m=[100.]*4,mu=[.05]*4,reaction_tolerance_n=1e-6,
        normal_load_mode='coupled',steps=[((0,'same'),[0.]*4),((3,'same'),[0.]*4)]))
    pattern,report=FullSuitPartitioner().partition_from_native_history(**c)
    assert pattern is not None
    out=export_selected_pattern(pattern,report,tmp_path/'friction')
    manifest=json.loads(out['manifest'].read_text())
    assert 'coupled normal load' in manifest['friction_scope']
    with np.load(out['assembly'],allow_pickle=False) as a:
        np.testing.assert_array_equal(a['ordinal'],[0,3])
        np.testing.assert_array_equal(a['weight'],[1.,0.])
        np.testing.assert_array_equal(a['friction_plastic_after_m'][0],a['friction_plastic_before_m'][1])
        np.testing.assert_allclose(a['friction_actual_normal_reaction_n'],1.,atol=1e-6)
        assert a['friction_dissipated_j'][1].sum()>0
        np.testing.assert_array_equal(a['friction_reaction_iterations'],[2,2])
        np.testing.assert_allclose(a['friction_body_tangential_reaction_n'].sum(axis=1)+a['friction_force_n'].sum(axis=1),0.,atol=1e-12)
        np.testing.assert_allclose(np.cross(a['friction_body_xyz_m'],a['friction_body_tangential_reaction_n']).sum(axis=1)+np.cross(a['xyz_m'],a['friction_force_n']).sum(axis=1),0.,atol=1e-12)
    bad=deepcopy(report['evaluation']['assembled_physics'])
    bad['histories'][1]['result']['friction_state']['plastic_before_m'][0,0]+=.1
    with pytest.raises(ValueError,match='friction predecessor'):
        selected_assembly_arrays(pattern,bad,tolerance_mm=1e-7)
    bad=deepcopy(report['evaluation']['assembled_physics'])
    bad['histories'][1]['result']['friction_state']['body_tangential_reaction_n'][0,0]+=.1
    with pytest.raises(ValueError,match='body work adjoint'):
        selected_assembly_arrays(pattern,bad,tolerance_mm=1e-7)

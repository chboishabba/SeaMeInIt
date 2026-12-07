from types import SimpleNamespace as NS
import numpy as np
from smii.garment.history_physics import (
    carrier_digest, bind_rom_histories, history_evaluator, finite_demand_gate,
)
from smii.garment.joint_metric import MembraneLaw, evaluate_domain
from smii.rom.basis import matrix_digest
import pytest

v=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
f=np.array([[0,1,2],[0,2,3]])
basis=np.ones((4,1))
p=NS(vertex_count=4,component_count=1,basis=NS(matrix=basis))
def term(i,x): return NS(ordinal=i,pose_id='same',base_weight=float(1-i),task_weight=1.,effective_weight=float(1-i),coefficients=(x,))
a=NS(basis_matrix_sha256=matrix_digest(basis),movement_terms={'cap':[term(0,330.),term(1,330.)],'risk':[term(0,0.),term(1,1.)]},rejected_movements=(),sample_count=2,total_samples=2)
h={}
for i in range(2):
    free=np.zeros((4,3),dtype=bool);free[2,0]=True
    applied=np.zeros((4,3));applied[2,0]=.1
    h[i,'same']={'source_carrier_sha256':carrier_digest(v,f),'xyz_m':v.copy(),'applied_n':applied,'free_mask':free,'fixed_k':{0:300.,1:320.,3:300.},'heat_w':np.zeros(4),'separator':[2],'demand':{'cap':np.full(4,330.),'risk':np.full(4,i)}}

def bind(hh=h,aa=a,pp=p):return bind_rom_histories(aa,pp,hh,('cap','risk'),4,source_carrier_sha256=carrier_digest(v,f))

def chart(ids,faces,sourcefaces):
    return NS(vertices=v[ids],source_vertex_ids=np.array(ids),source_face_ids=sourcefaces,faces=np.array(faces),boundary_cycles=(tuple(range(len(ids))),),is_disk=True)
# Source order intentionally permuted. For the second chart, oriented edges
# preserve the source corner order despite local numbering.
one=NS(charts=(chart([2,3,0,1],[[2,3,0],[2,0,1]],(0,1)),),seam_pairs={})
two=NS(charts=(chart([0,1,2],[[0,1,2]],(0,)),chart([0,2,3],[[0,1,2]],(1,))),seam_pairs={(0,2):((0,2,0,0),(1,0,1,1))})
no_weld=NS(charts=two.charts,seam_pairs={})
uv=lambda d:tuple(c.vertices[:,:2] for c in d.charts)
laws=(MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99),)*2

def test_bind():
    r=bind(); assert [x.weight for x in r]==[1.,0.]
    np.testing.assert_array_equal(r[1].demand['risk']['absolute_error'],0.)
    with pytest.raises(ValueError,match='coverage'):bind({(0,'same'):h[0,'same']})
    wrong=NS(vertex_count=4,component_count=1,basis=NS(matrix=basis*2))
    with pytest.raises(ValueError,match='basis'):bind(pp=wrong)
    wrong=dict(h);wrong[1,'same']={**h[1,'same'],'source_carrier_sha256':'wrong'}
    with pytest.raises(ValueError,match='different source'):bind(wrong)

def test_actual_coupled_history():
    r=bind(); seen=[]
    def gate(row,res):
        seen.append((row.ordinal,len(res['seam_source_edges'])))
        assert res['coupling_residual_history'][-1][0]<=1e-7
        assert res['coupling_residual_history'][-1][1]<=1e-8
        return finite_demand_gate(row,res,temperature_cap_field='cap',seam_risk_field='risk',seam_risk_threshold=.5,seam_footprint_radius_m=.01)
    e=history_evaluator(r,gate,lambda *_:[1.,1.])
    args=([v,v],[1.,0.])
    assert e('fabric',two,uv(two),laws,*args) is None
    accepted=e('fabric',one,uv(one),laws,*args)
    assert accepted is not None
    assert seen==[(0,1),(1,1),(0,0),(1,0)]
    assert accepted['objective_j']==accepted['history_energy_j'][0]
    actual=accepted['histories'][1]['result']
    np.testing.assert_array_equal(actual['assembly_to_source'],[2,3,0,1])
    assert actual['source_xyz_m'][2,0]>1.
    print('accepted',accepted['objective_j'],actual['source_xyz_m'][2,0],actual['source_temperature_k'][2],actual['coupling_residual_history'])
    assert e('fabric',no_weld,uv(no_weld),laws,*args) is None
    assert history_evaluator(r,gate,lambda *_:[1.,1.],{'membrane_steps':0})('fabric',one,uv(one),laws,*args) is None

def test_consumer_directions():
    r=bind()[1]
    report={'converged':True,'source_xyz_m':v,'source_temperature_k':np.full(4,310.),'assembly_to_source':np.arange(4),'assembly':{'faces':f},'mechanical':{'response':{'current_line_force_n_per_m':np.broadcast_to(np.diag([2.,.1,0.]),(2,3,3))}},'seam_source_edges':((0,2),)}
    assert finite_demand_gate(r,report,temperature_cap_field='cap',line_force_floor_field='risk',source_directions=np.array([[1.,0.],[1.,-1.]]))
    assert not finite_demand_gate(r,report,line_force_floor_field='risk',source_directions=np.array([[-1.,1.],[0.,1.]]))
    assert not finite_demand_gate(r,report,seam_risk_field='risk',seam_risk_threshold=.5,seam_footprint_radius_m=.01)
    report['source_temperature_k'][0]=331.
    assert not finite_demand_gate(r,report,temperature_cap_field='cap')

def test_integrated_domain_objective():
    r=bind()
    gate=lambda row,report:finite_demand_gate(row,report,temperature_cap_field='cap',seam_risk_field='risk',seam_risk_threshold=.5,seam_footprint_radius_m=.01)
    physical=history_evaluator(r,gate,lambda *_:[1.,1.])
    kw=dict(seam_weight_j_per_m=.2,max_relative_seam_mismatch=.01,chart_geometry=lambda _,c:c.vertices[:,:2],assembled_evaluate=lambda *args:physical('fabric',*args))
    assert evaluate_domain(two,[v,v],[1.,0.],lambda *_:laws[0],**kw) is None
    result=evaluate_domain(one,[v,v],[1.,0.],lambda *_:laws[0],**kw)
    assert result is not None
    assert result['movement_face_energy_j']==()
    assert result['score_j']==result['assembled_physics']['history_energy_j'][0]
    # All-clear history policy: seam objective charged exactly once.
    kw['assembled_evaluate']=lambda *args:history_evaluator(r,lambda *_:True,lambda *_:[1.,1.])('fabric',*args)
    result=evaluate_domain(two,[v,v],[1.,0.],lambda *_:laws[0],**kw)
    assert result['score_j']==pytest.approx(result['assembled_physics']['history_energy_j'][0]+.2*np.sqrt(2))
    # No physical callback: prescribed-pose path remains available.
    del kw['assembled_evaluate']
    legacy=evaluate_domain(one,[v,v],[1.,0.],lambda *_:laws[0],**kw)
    assert legacy['score_j']==0. and len(legacy['movement_face_energy_j'])==1
    print('sewn score',result['score_j'],'seam',result['seam_objective_j'])

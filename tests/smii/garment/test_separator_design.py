from fractions import Fraction
from itertools import product
from types import SimpleNamespace
import numpy as np
import pytest

from smii.garment.joint_metric import MembraneLaw, metric_response
from smii.garment.separator_design import (
    compile_nodal_design, compile_welded_cut_design, welded_cut_incidence,
    solve_thermal_separator, thermal_face_matrix,
)


def grid():
    uv=np.array([(x,y) for y in range(3) for x in range(3)],dtype=float)
    faces=np.array([f for y in range(2) for x in range(2)
        for a in (3*y+x,) for f in ((a,a+1,a+4),(a,a+4,a+3))])
    return uv,faces


def law():
    return MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)


def test_geometry_compiler_matches_independent_exhaustive_search():
    uv,f=grid()
    base=np.column_stack((uv,np.zeros(len(uv)),300.+10*uv[:,0]))
    candidates=[row[None,:] for row in base]
    for v in (1,4):
        candidates[v]=np.array([base[v]+[dx,0.,0.,dt]
                                for dx,dt in product((-.1,0.,.1),(-5.,0.,5.))])
    scale=.01
    costs=[]
    for a,b in product(candidates[1],candidates[4]):
        z=base.copy()
        z[1],z[4]=a,b
        cost=Fraction(0)
        for face in f:
            m=metric_response(uv[face],np.array([[0,1,2]]),z[face,:3],law())
            H=thermal_face_matrix(z[face,:3],1.)
            t=z[face,3]-z[face[0],3]
            cost+=Fraction.from_float(float(m["energy_j"][0])+scale*max(0.,float(.5*t@H@t)))
        costs.append(cost)
    for depth in (0,1,2):
        out=compile_nodal_design(uv,f,candidates,[law()]*len(f),[1.]*len(f),
                                 depth=depth,thermal_scale_j_per_wk=scale)
        assert out["objective"]==min(costs)
        assert out["promotion"]==0
        assert set(i for p,ids in out["face_groups"].items()
                   if len(p)==depth for i in ids)==set(range(len(f)))
    with pytest.raises(ValueError,match="budget"):
        compile_nodal_design(uv,f,candidates,[law()]*len(f),[1.]*len(f),
                             depth=1,thermal_scale_j_per_wk=scale,max_trials=1)


def test_schur_reopens_monolithic_thermal_solution():
    uv,f=grid()
    xyz=np.column_stack((uv,np.zeros(len(uv))))
    fixed={i:300.+10*x for i,(x,y) in enumerate(uv) if x in (0,2)}
    heat=np.zeros(len(uv))
    heat[4]=2.
    result=solve_thermal_separator(xyz,f,[1.]*len(f),fixed,heat,[4])
    K=np.zeros((len(uv),len(uv)))
    for face in f:
        K[np.ix_(face,face)]+=thermal_face_matrix(xyz[face],1.)
    free=sorted(set(range(len(uv)))-set(fixed))
    ids=sorted(fixed)
    expected=np.linalg.solve(K[np.ix_(free,free)],
                             heat[free]-K[np.ix_(free,ids)]@np.array([fixed[i] for i in ids]))
    np.testing.assert_allclose(result["temperature_k"][free],expected,atol=1e-10,rtol=0)
    np.testing.assert_allclose(result["free_residual_w"],0.,atol=1e-10)
    assert result["interior"]==(1,7)
    assert sum(result["fixed_reaction_w"])==pytest.approx(-2.)
    with pytest.raises(ValueError):
        solve_thermal_separator(xyz,f,[1.]*len(f),fixed,heat,[0])


def test_only_oriented_seam_welds_and_retains_distinct_rest_geometry():
    a=np.array([[0.,0.],[1.,0.],[1.,1.]])
    b=np.array([[0.,0.],[1.,1.],[0.,1.]])
    def chart(ids,fid,uv):
        return SimpleNamespace(vertices=np.column_stack((uv,np.zeros(3))),
            source_vertex_ids=np.array(ids),source_face_ids=(fid,),
            faces=np.array([[0,1,2]]),boundary_cycles=((0,1,2),))
    charts=(chart([0,1,2],0,a),chart([0,2,3],1,b))
    domain=SimpleNamespace(charts=charts,seam_pairs={})
    assert welded_cut_incidence(domain,(a,b))["node_count"]==6
    domain.seam_pairs={(0,2):((0,2,0,0),(1,0,1,1))}
    uv=np.array([[0.,0.],[1.,0.],[1.,1.],[0.,1.]])
    rest=(a,b*1.1)
    assembly=welded_cut_incidence(domain,rest)
    assert assembly["node_count"]==4
    np.testing.assert_array_equal(assembly["faces"],[[0,1,2],[0,2,3]])
    np.testing.assert_array_equal(assembly["face_rest_uv"][1],rest[1])
    candidates=[[[x,y,0.,310.]] for x,y in uv]
    result=compile_welded_cut_design(domain,rest,uv,candidates,[law()]*2,[1.]*2,
                                     thermal_scale_j_per_wk=.01)
    np.testing.assert_array_equal(result["chart_states"][0][[0,2]],
                                  result["chart_states"][1][[0,1]])
    assert result["objective"]>0
    domain.seam_pairs={(0,2):((0,2,0,0),(1,1,0,1))}
    with pytest.raises(ValueError,match="oriented boundary"):
        welded_cut_incidence(domain,rest)


def test_unilateral_contact_reaction_is_not_free_force_or_penetration():
    from smii.garment.membrane_equilibrium import solve_membrane_equilibrium
    uv=np.array([[0.,0.],[1.,0.],[0.,1.]])
    xyz=np.array([[0.,0.,0.],[1.2,0.,0.],[0.,1.,0.]])
    faces=np.array([[0,1,2]])
    free=np.zeros((3,3),dtype=bool)
    free[1,0]=True
    lower=np.full((3,3),-np.inf)
    lower[1,0]=1.1
    out=solve_membrane_equilibrium(uv,faces,xyz,law(),np.zeros_like(xyz),free,
        lower_bound_m=lower,tolerance_n=1e-9)
    assert out["converged"]
    assert out["xyz_m"][1,0]==1.1
    assert out["balance"]["contact_reaction_n"][1,0]==pytest.approx(.231)
    assert out["balance"]["max_free_component_n"]<=1e-9
    assert out["balance"]["max_penetration_m"]==0.
    assert out["balance"]["constraint_reaction_demand_n"][1,0]==0.
    with pytest.raises(ValueError,match="unilateral"):
        solve_membrane_equilibrium(uv,faces,xyz,law(),np.zeros_like(xyz),free,
                                    lower_bound_m=lower+.2)


def test_continuous_welded_solver_uses_each_panel_rest_coordinates():
    from smii.garment.membrane_equilibrium import solve_welded_membrane_equilibrium
    a=np.array([[0.,0.],[1.,0.],[1.,1.]])
    b=np.array([[0.,0.],[1.,1.],[0.,1.]])
    def chart(ids,fid,uv):
        return SimpleNamespace(vertices=np.column_stack((uv,np.zeros(3))),
            source_vertex_ids=np.array(ids),source_face_ids=(fid,),
            faces=np.array([[0,1,2]]),boundary_cycles=((0,1,2),))
    domain=SimpleNamespace(charts=(chart([0,1,2],0,a),chart([0,2,3],1,b)),
        seam_pairs={(0,2):((0,2,0,0),(1,0,1,1))})
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    free=np.zeros_like(xyz,dtype=bool)
    free[2,0]=True
    out=solve_welded_membrane_equilibrium(domain,(a,b*1.1),xyz,[law()]*2,
        np.zeros_like(xyz),free,tolerance_n=1e-7)
    assert out["converged"]
    assert out["xyz_m"][2,0]>1.
    assert out["balance"]["max_free_component_n"]<=1e-7
    np.testing.assert_array_equal(out["chart_xyz_m"][0][[0,2]],
                                  out["chart_xyz_m"][1][[0,1]])


def test_coupled_cut_rechecks_mechanics_at_final_thermal_state():
    from smii.garment.separator_design import solve_coupled_cut
    a=np.array([[0.,0.],[1.,0.],[1.,1.]])
    b=np.array([[0.,0.],[1.,1.],[0.,1.]])
    def chart(ids,fid,uv):
        return SimpleNamespace(vertices=np.column_stack((uv,np.zeros(3))),
            source_vertex_ids=np.array(ids),source_face_ids=(fid,),
            faces=np.array([[0,1,2]]),boundary_cycles=((0,1,2),))
    domain=SimpleNamespace(charts=(chart([0,1,2],0,a),chart([0,2,3],1,b)),
        seam_pairs={(0,2):((0,2,0,0),(1,0,1,1))})
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.]])
    free=np.zeros_like(xyz,dtype=bool)
    free[2,0]=True
    def temperature_law(t):
        return MembraneLaw(4.+.01*(t.mean()-300.),2.,3.,.5,(.2,.2),(3.,3.),.99)
    loads=np.zeros_like(xyz)
    loads[2,0]=.1
    args=(domain,(a,b),xyz,[temperature_law]*2,[1.,1.],loads,free,
          {0:300.,1:320.,3:300.},np.zeros(4),[2])
    out=solve_coupled_cut(*args)
    assert out["converged"]
    assert out["xyz_m"][2,0]>1.
    assert out["coupling_residual_history"][-1][0]<=1e-7
    assert out["coupling_residual_history"][-1][1]<=1e-8
    np.testing.assert_array_equal(out["chart_temperature_k"][0][[0,2]],
                                  out["chart_temperature_k"][1][[0,1]])
    assert not solve_coupled_cut(*args,max_coupling_steps=1,membrane_steps=0)["converged"]


def test_floating_thermal_component_is_refused():
    xyz=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                  [2.,0.,0.],[3.,0.,0.],[2.,1.,0.]])
    with pytest.raises(ValueError,match="Dirichlet anchor"):
        solve_thermal_separator(xyz,np.array([[0,1,2],[3,4,5]]),
                                [1.,1.],{0:300.},np.zeros(6),[1])

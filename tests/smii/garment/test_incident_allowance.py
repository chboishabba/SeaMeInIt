import numpy as np
import pytest
from smii.garment.incident_contact import incident_pair_clearance
from smii.garment.surface_contact import swept_mesh_clearance
from smii.garment.trust_contact import MovingSurfaceContact
from smii.manufacturing.allowances import strict_variable_allowance
from smii.garment.consistent_physics import ConsistentSeam
from smii.garment.separator_design import physical_nodal_factors,welded_cut_incidence
from smii.garment.cut_domain import materialize_cut_domain
from test_scan_seam_calibration import seam_fit


def test_incident_edge_vertex_and_split_motion():
    a=np.array([[0.,0,0],[1,0,0],[0,1,0]])
    b=np.array([[0.,0,0],[1,0,0],[0,-1,0]])
    c=b.copy(); c[2]=[0,0,1]
    folded=b.copy(); folded[2]=[0,1,0]
    assert incident_pair_clearance(a,a,b,c,[0,1,2],[0,1,3])
    assert not incident_pair_clearance(a,a,b,folded,[0,1,2],[0,1,3])
    # Both endpoint poses separate, but the moving face crosses the
    # stationary face at the midpoint. Endpoint sampling alone fails.
    up=folded.copy(); up[2,2]=1.
    down=folded.copy(); down[2,2]=-1.
    assert incident_pair_clearance(a,a,up,up,[0,1,2],[0,1,3])
    assert incident_pair_clearance(a,a,down,down,[0,1,2],[0,1,3])
    assert not incident_pair_clearance(a,a,up,down,[0,1,2],[0,1,3])
    # A continuously turning shared edge, retaining a common vertex pair.
    R=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    assert incident_pair_clearance(a,a@R.T,b,b@R.T,[0,1,2],[0,1,3])
    q=np.array([[0.,0,0],[-1,0,0],[0,-1,0]])
    assert incident_pair_clearance(a,a,q,q,[0,1,2],[0,3,4])
    assert not incident_pair_clearance(a,a,q,a,[0,1,2],[0,3,4])
    # Actual split endpoints open outwards from the common seam, not a weld.
    assert incident_pair_clearance(a,a+[0,.01,0],b,b-[0,.01,0],[0,1,2],[0,1,3])
    assert not incident_pair_clearance(a,a-[0,.01,0],b,b+[0,.01,0],[0,1,2],[0,1,3])


def test_guard_in_actual_sweep_and_trust_snapshot():
    v=np.array([[0.,0,.2],[1,0,.2],[0,1,.2],[0,-1,.2]])
    f=np.array([[0,1,2],[1,0,3]])
    body=np.array([[-2.,-2.,0.],[4.,-2.,0.],[-2.,4.,0.]])
    bf=np.array([[0,1,2]])
    folded=v.copy(); folded[3]=v[2]
    assert swept_mesh_clearance(v,folded,f,body,body,bf,clearance_m=.05)["clear"]
    checked=swept_mesh_clearance(v,folded,f,body,body,bf,clearance_m=.05,incident_guard=True)
    assert not checked["clear"] and checked["refusal"][0]=="incident_unresolved_or_collision"
    assert checked["incident_checked_pairs"]==1
    m=MovingSurfaceContact(v,f,body,bf,clearance_m=.05,trust_radius_m=.1,
                           require_outside_closed=False,incident_guard=True)
    assert m.feasible(v) and not m.feasible(folded)
    with pytest.raises(ValueError,match="requires self contact"):
        swept_mesh_clearance(v,v,f,body,body,bf,clearance_m=.05,
                             incident_guard=True,self_contact=False)
    with pytest.raises(ValueError,match="swept"):
        m.validate_transition(v,folded)
    # Explicit cut-side sewn incidence is checked rather than exempted.
    split=v[[0,1,2,0,1,3]]
    sf=np.array([[0,1,2],[4,3,5]])
    pairs=np.array([[0,3],[1,4]])
    m=MovingSurfaceContact(split,sf,body,bf,clearance_m=.05,trust_radius_m=.1,
                           require_outside_closed=False,seam_node_pairs=pairs,incident_guard=True)
    opened=split.copy(); opened[:3,1]+=.01; opened[3:,1]-=.01
    assert m.validate_transition(split,opened)["clear"]
    folded=split.copy(); folded[5]=split[2]
    with pytest.raises(ValueError,match="swept"):
        m.validate_transition(split,folded)


def test_allowance_outward_coverage_and_invalid_boundary():
    pts=np.array([[1000.,0.],[0.,1000.],[0.,0.],[300.,300.]])
    widths=[4.,4.,10.,10.]
    from shapely.geometry import Polygon
    try:
        exact=strict_variable_allowance(pts,widths,coverage_padding_mm=0.)
    except ValueError as exc:
        assert "coverage" in str(exc)
    else:
        assert exact["coverage_padding_mm"]==0.
    out=strict_variable_allowance(pts,widths)
    assert out["coverage_padding_mm"] in (0.,1e-8)
    p=Polygon(out["cut_contour_mm"])
    assert p.is_valid and not p.interiors and p.covers(Polygon(pts))
    for i,width in enumerate(widths):
        a,b=pts[i],pts[(i+1)%len(pts)]
        d=b-a; n=width*np.array([d[1],-d[0]])/np.linalg.norm(d)
        assert p.covers(Polygon([a,b,b+n,a+n]))
    with pytest.raises(ValueError,match="oriented disk"):
        strict_variable_allowance(pts[::-1],widths)


def test_consistent_factors_equal_actual_energy_and_storage():
    v=np.array([[0.,0,0],[1,0,0],[1,1,0],[0,1,0]])
    f=np.array([[0,1,2],[0,2,3]])
    d=materialize_cut_domain(v,f,[(0,2)])
    uv=tuple(c.vertices[:,:2] for c in d.charts)
    a=welded_cut_incidence(d,uv,weld=False)
    seam=ConsistentSeam.bind(d,uv,a,seam_fit())
    rng=np.random.default_rng(1)
    x=np.concatenate([c.vertices for c in d.charts])+rng.uniform(-.01,.01,(6,3))
    t=300+rng.uniform(-1,1,6); cap=np.arange(1,7); old=np.full(6,300.)
    z=np.column_stack((x,t)); dt=.5; scale=.01
    fs,offset=physical_nodal_factors(6,stitch=seam,thermal_scale_j_per_wk=scale,
        thermal_step=dict(capacity_j_per_k=cap,previous_temperature_k=old,dt_s=dt))
    actual=sum(f.evaluate(z[list(f.nodes)]) for f in fs)
    expected=seam.response(x)[0]+.5*scale*(t-300)@seam.thermal_matrix()@(t-300)+.5*scale*np.sum(cap/dt*(t-old)**2)
    assert float(offset)==0 and actual==pytest.approx(expected,abs=1e-12)
    assert sum(f.name.startswith("storage:") for f in fs)==6


def test_previously_refused_fan_public_export_and_initializer(tmp_path):
    from test_public_native_acceptance import build_case
    from smii.garment.full_suit_partition import FullSuitPartitioner,export_selected_pattern
    import json
    c=build_case(tmp_path); c.pop("scope")
    c["cuts"]=[[(0,3),(1,3)]]; c["split_load_policy"]="reference_area"
    c["solver_policy"].update(seam_line_law=seam_fit(),seam_quadrature="consistent",
        thermal_history=dict(capacity_j_per_k=[2.]*4,initial_temperature_k=[300.]*4,
                             steps_s=[((0,"same"),.5),((3,"same"),.5)]),
        refinement_policy=dict(displacements_m=[[.0001,0,0]],temperature_offsets_k=[.001],
                               thermal_scale_j_per_wk=.01,max_trials=10000))
    c["solver_policy"]["surface_policy"]["incident_guard"]=True
    c["solver_policy"].update(membrane_steps=40,max_coupling_steps=3)
    pattern,report=FullSuitPartitioner().partition_from_native_history(**c)
    assert pattern is not None and report["selected_cut"]==((0,3),(1,3))
    for row in report["evaluation"]["assembled_physics"]["histories"]:
        result=row["result"]
        assert result["converged"] and result["finite_refinement"]["status"]=="exact_finite_optimum"
        cage=result["surface_cage"].snapshot(result["xyz_m"])
        assert any(row[0]=="incident" for row in cage.row_incidence)
        assert result["mechanical"]["balance"]["max_free_component_n"]<=1e-7
    out=export_selected_pattern(pattern,report,tmp_path/"fan")
    manifest=json.loads(out["manifest"].read_text())
    assert all(c["coverage_padding_mm"] in (0.,1e-8) for c in manifest["charts"])
    assert manifest["seam_quadrature"]=="consistent" and manifest["incident_guard"]

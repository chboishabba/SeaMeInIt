import json
from copy import deepcopy
from hashlib import sha256
import numpy as np
import pytest
from smii.garment.cut_domain import materialize_cut_domain
from smii.garment.pattern_model import FullSuitPattern
from smii.garment.history_physics import BoundHistory,history_evaluator,finite_demand_gate
from smii.garment.joint_metric import MembraneLaw
from smii.manufacturing.cut_realization import compile_cut_realization
from smii.manufacturing.selected_export import (write_selected_layout,selected_primitives,
    verify_selected_svg,verify_selected_dxf,selected_assembly_arrays)


def specimen():
    v=np.array([(x*.1,y*.1,.08) for y in range(3) for x in range(3)])
    f=np.array([t for y in range(2) for x in range(2) for a in (3*y+x,)
                for t in ((a,a+1,a+4),(a,a+4,a+3))])
    d=materialize_cut_domain(v,f,[(1,4),(4,7)])
    uv=tuple(c.vertices[:,:2] for c in d.charts)
    policy=dict(seam_allowance_mm=12.,opening_allowance_mm=4.,fabric_width_mm=300.,
        clearance_mm=5.,notch_depth_mm=2.,allowed_rotations_deg=(0,90,180,270),
        sheet_warp_angle_rad=np.pi/2,grain_tolerance_rad=1e-10)
    return v,f,d,uv,policy


def test_grain_rotation_is_real_constraint():
    _,_,d,uv,policy=specimen()
    layout=compile_cut_realization(d,uv,chart_grain_angles_rad=((0.,),(0.,)),**policy)
    assert layout is not None
    assert all(p.rotation_deg in (90,270) for p in layout["nesting"].placements)
    assert compile_cut_realization(d,uv,chart_grain_angles_rad=((0.,),(0.,)),
        **{**policy,"allowed_rotations_deg":(0,180)}) is None
    assert compile_cut_realization(d,uv,chart_grain_angles_rad=((0.,.2,0.,0.),(0.,)),**policy) is None


def test_actual_history_to_selected_vector_and_assembly_readback(tmp_path):
    v,f,d,uv,policy=specimen()
    body=np.array([[-1.,-1.,0.],[2.,-1.,0.],[-1.,2.,0.]])
    bf=np.array([[0,1,2]])
    free=np.zeros_like(v,dtype=bool)
    free[:,2]=True
    load=np.zeros_like(v)
    load[:,2]=-.01
    src={"applied_n":load,"free_mask":free,"heat_w":np.zeros(9),
         "fixed_k":{i:300.+i for i in range(9) if i!=4},"separator":(4,),"body_surface":(body,bf)}
    field={"actual":np.full(9,330.),"reconstructed":np.full(9,330.),"absolute_error":np.zeros(9)}
    rows=tuple(BoundHistory(i,"same",float(i==0),v,src,{"cap":field}) for i in (0,3))
    sp={"stitch_stiffness_n_per_m":5.,"seam_conductance_w_per_k":2.,
        "surface_policy":{"backend":"trust","clearance_m":.05,"trust_radius_m":.02,
                          "require_outside_closed":False},"metric_damping_n_per_m":.05}
    solve=history_evaluator(rows,lambda r,o:finite_demand_gate(r,o,temperature_cap_field="cap"),
        lambda *_:[1.]*len(f),sp,split_load_policy="reference_area")
    physical=solve("material",d,uv,[MembraneLaw(4.,2.,3.,.5,(.2,.2),(3.,3.),.99)]*len(f),
                   [v,v],[1.,0.])
    assert physical is not None
    layout=compile_cut_realization(d,uv,chart_grain_angles_rad=((0.,),(0.,)),**policy)
    pattern=FullSuitPattern("synthetic",(),layout["charts"],layout["seams"],{})
    report={"evaluation":{"process_evaluation":{"strict_cut_realization":layout},
                          "assembled_physics":physical},
            "admitted_history_demand":[{"ordinal":r.ordinal,"pose_id":r.pose_id,"weight":r.weight}
                                       for r in rows]}
    out=write_selected_layout(pattern,report,tmp_path/"selected")
    manifest=json.loads(out["manifest"].read_text())
    assert manifest["promotion"]==0 and manifest["assembly_history_count"]==2
    assert len(manifest["notch_pairs"])==1
    geometry=selected_primitives(pattern,layout)
    assert len(geometry["primitives"])==10
    verify_selected_svg(out["svg"].read_text(),geometry,1e-7)
    verify_selected_dxf(out["dxf"],geometry,1e-7)
    for key in ("svg","dxf","assembly"):
        assert manifest["sha256"][out[key].name]==sha256(out[key].read_bytes()).hexdigest()
    with np.load(out["assembly"],allow_pickle=False) as a:
        assert a["xyz_m"].shape==(2,12,3)
        np.testing.assert_array_equal(a["ordinal"],[0,3])
        np.testing.assert_array_equal(a["weight"],[1.,0.])
        np.testing.assert_allclose(a["xyz_m"][:,:,2],.05,atol=1e-9)
        assert len(a["seam_node_pairs"])==3 and not a["ideal_weld"]
    with pytest.raises(ValueError,match="target already exists"):
        write_selected_layout(pattern,report,tmp_path/"selected")
    bad=deepcopy(physical)
    bad["histories"][1]["result"]["chart_xyz_m"][0][0,0]+=1.
    with pytest.raises(ValueError,match="chart readback"):
        selected_assembly_arrays(pattern,bad,tolerance_mm=1e-7)
    with pytest.raises(ValueError,match="units"):
        verify_selected_svg(out["svg"].read_text().replace('data-units="mm"','data-units="cm"'),geometry,1e-7)
    no_grain=compile_cut_realization(d,uv,**{k:v for k,v in policy.items()
                     if k not in ("sheet_warp_angle_rad","grain_tolerance_rad")})
    p=FullSuitPattern("synthetic",(),no_grain["charts"],no_grain["seams"],{})
    assert not any(r["layer"]=="GRAIN" for r in selected_primitives(p,no_grain)["primitives"])

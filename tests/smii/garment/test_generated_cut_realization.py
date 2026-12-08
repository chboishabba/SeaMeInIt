import numpy as np
import pytest
from shapely.geometry import Polygon
from smii.garment.cut_domain import materialize_cut_domain,geometry_cut_family,incidence
from smii.garment.seam_topology import ordered_cut_seams
from smii.manufacturing.allowances import strict_variable_allowance
from smii.manufacturing.cut_realization import compile_cut_realization


def grid():
    v=np.array([(x*.1,y*.1,0.) for y in range(3) for x in range(3)])
    f=np.array([t for y in range(2) for x in range(2)
        for a in (3*y+x,) for t in ((a,a+1,a+4),(a,a+4,a+3))])
    return v,f


def test_actual_cut_family_obeys_forbidden_edges_and_disk_topology():
    v,f=grid()
    costs={e:1. for e,rows in incidence(f).items() if len(rows)==2}
    candidates=geometry_cut_family(v,f,costs,[(1,4)],max_candidates=12,max_trials=50)
    assert () in candidates and len(candidates)>1
    for cut in candidates:
        assert (1,4) not in cut
        assert all(c.is_disk for c in materialize_cut_domain(v,f,cut).charts)


def test_actual_ordered_two_edge_seam_and_strict_layout():
    v,f=grid()
    domain=materialize_cut_domain(v,f,[(1,4),(4,7)])
    seams=ordered_cut_seams(domain,["left","right"],allowance_mm=12.,seam_type="overlock")
    assert len(seams)==1
    s=seams[0]
    assert len(s.left.local_half_edges)==4
    assert s.left.source_edge_ids==s.right.source_edge_ids[::-1]
    assert s.left.local_half_edges[1]==s.left.local_half_edges[2]
    assert s.right.local_half_edges[1]==s.right.local_half_edges[2]
    uv=tuple(c.vertices[:,:2] for c in domain.charts)
    result=compile_cut_realization(domain,uv,seam_allowance_mm=12.,
        opening_allowance_mm=4.,fabric_width_mm=300.,clearance_mm=5.,
        notch_depth_mm=2.)
    assert result is not None and len(result["notch_pairs"])==1
    _,a,b=result["notch_pairs"][0]
    assert a["source_edge"]==b["source_edge"][::-1]
    assert a["fraction"]==b["fraction"]==.5
    assert len(result["nesting"].placements)==2
    for chart,placement in zip(result["charts"],sorted(result["nesting"].placements,key=lambda p:p.chart_id)):
        contour=result["cut_contours_mm"][chart.chart_id]
        transformed=contour@placement.chart_affine.T+placement.chart_translation_mm
        np.testing.assert_allclose(transformed,placement.offset_contour_mm)
        assert Polygon(contour).covers(Polygon(chart.uv_mm[chart.boundary_loops[0]]))
        assert set(result["edge_width_mm"][chart.chart_id])=={4.,12.}
    assert compile_cut_realization(domain,uv,seam_allowance_mm=12.,
        opening_allowance_mm=4.,fabric_width_mm=20.,clearance_mm=5.) is None


def test_variable_allowance_no_silent_invalid_geometry_repair():
    pts=np.array([[0.,0.],[10.,0.],[10.,10.],[0.,10.]])
    a=strict_variable_allowance(pts,[2.,0.,0.,0.])
    assert a["base_area_mm2"]==pytest.approx(100.)
    assert a["cut_area_mm2"]==pytest.approx(120.)
    np.testing.assert_allclose(np.ptp(a["cut_contour_mm"],axis=0),[10.,12.])
    with pytest.raises(ValueError,match="oriented"):
        strict_variable_allowance(pts[[0,2,1,3]],[1.]*4)

import xml.etree.ElementTree as ET

import pytest

from smii.seams.diagnostics import render_objective_breakdown_svg
from smii.seams.kernels import KernelWeights, kernel_weight_preset, validate_kernel_weights
from smii.seams.mdl import MDLPrior, mdl_prior_preset, validate_mdl_prior
from smii.seams.moves import merge_panels


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_invalid_objective_weights_fail_closed(value):
    with pytest.raises(ValueError):
        validate_kernel_weights(KernelWeights(rom_mean=value))
    with pytest.raises(ValueError):
        validate_mdl_prior(MDLPrior(seam_count=value))


def test_named_presets_are_valid_and_unknown_presets_fail():
    for name in ("balanced", "rom_sensitive", "manufacturing"):
        validate_kernel_weights(kernel_weight_preset(name))
    for name in ("balanced", "simple", "symmetric"):
        validate_mdl_prior(mdl_prior_preset(name))
    for factory in (kernel_weight_preset, mdl_prior_preset):
        with pytest.raises(ValueError):
            factory("missing")


def test_merge_reports_only_new_undirected_edges():
    same = merge_panels([(0, 1)], [(1, 0)])
    assert same.changed_edges == ()
    assert same.description == "no-op"
    extended = merge_panels([(0, 1)], [(1, 0), (2, 1)])
    assert extended.changed_edges == ((1, 2),)
    assert extended.edges == ((0, 1), (1, 2))


def test_objective_svg_is_deterministic_and_parseable(tmp_path):
    report = {"panels": {"p": {"edges": [{"rom_mean": 2.0}]}}, "mdl_breakdown": {"seam_count": 0.5}}
    path = render_objective_breakdown_svg(report, output=tmp_path / "objective.svg")
    first = path.read_bytes()
    render_objective_breakdown_svg(report, output=path)
    assert path.read_bytes() == first
    root = ET.fromstring(first)
    labels = [node.text for node in root.findall("{http://www.w3.org/2000/svg}text")]
    assert "rom_mean" in labels and "mdl" in labels
    assert "2" in labels and "0.5" in labels

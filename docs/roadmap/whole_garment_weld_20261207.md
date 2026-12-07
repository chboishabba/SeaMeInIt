# Whole-garment weld — 2026-12-07

Controlling product contract: [three independent results](three_result_product_contract.md).
Proofs lead implementation leads execution. Geometry is the deliverable;
receipts establish its provenance, not a substitute for it. This tranche
does not require SLR, factory infrastructure, a new body provider, or CI.

## Source reconciliation and exact work

DASHI PR #1578, SeaMeInIt PR #77. Existing owners reused:
SeaMeInItBT369SphereUnwrap, SewableCutAtlas, TypedHyperfabricCore,
TextileFibreHyperfabricExact, JacquardOperationalSemanticsExact,
JacquardPhysicalFibreBridgeExact, EffectiveFabricResponseExact,
AdaptiveWearableCompilerExact, ROMKernelFormalism and the existing
ROMSeamAtlas. PR #1291 is an additional pants/interface donor; #1576
is an oriented spectral seam donor, not a physical garment map.

New Agda source: SeaMeInItWholeGarmentWeldExact and aggregate import.
Local contact sections identify capture/demand at the same body address
and chart/textile at the same cloth address; body and cloth addresses
remain distinct. Uncut corner paths preserve source vertices.
Source-edge identity cannot determine the oriented sewing side.
The 369 refinement address reopens from parent and child; equal area
does not determine directional lengths. Jacquard crossing order remains
observable even when over-count is the same; compilation preserves the
crossing word and physical topology. Finite minimum selection requires
inhabited feasibility witnesses. Footprint safety is separate from
objective value. The finite plan recursion minimizes over alternatives
and independent products, with conservative pruning only on genuine
lower bounds. Residual-safe comparison requires the actual error bound.
These are written proofs, not kernel-checked proofs in this session.

Existing formal defects repaired: anti-starburst budget now uses the
actual Nat inequality; PipelineOrderWitness uses projections of the
same surface rather than unrelated copies; GarmentGate requires
nonempty actual panels and an inhabited all-panel predicate;
ROMSeamAtlasPromoted binds the selected actual garment and method run.
Remaining abstract geometry/physical predicates still need witnesses.

## Executed finite controls (not a physical fit)

- Exact triadic_field.py and test_triadic_field.py verified against
  committed Git blob IDs 4377a4196e074f0c1f14b50e5053d8518c4b5504 and
  d0c9f26226f5e44414e2f82175a75963864353bd: 8 pytest cases passed.
  Five cases compare against all 513 prunings of a depth-two tree.
  Integer codes and rational means/residuals, SSE plus leaf penalty.
  Residual cap cannot be exchanged for fewer cells.
- Actual cut_domain.py blob 1f4e919897b1aca063a5e1cda1bee34657faac43,
  with extracted existing open_mesh_along_route donor (function
  fingerprint 39174d74): three direct controls passed. Annulus:
  8 to 10 vertices, one panel both before and after the cut,
  Euler 0 to 1, boundary cycles 2 to 1, exact source-face readback.
  Candidate enumeration over two radial edges selects the other edge
  when the first is forbidden; disconnected vertex link refused.
- Independent SymPy derivation on unit sphere: in longitude and height
  coordinates the metric is diag(1-z^2,1/(1-z^2)), determinant one
  away from poles. Area preservation is not strain preservation.
- Independent finite 27x27 equal-area samples, quantum .01, penalty
  300, integer-code SSE+leaf penalty (not bits, not held-out error):
  linear x: 161 leaves, objective 123083.7778 vs best uniform
  127011.7778; polar cap: 105 leaves, 31500 vs 204300;
  localized bump: 49 leaves, 23189.3827 vs 52631.1111.
  The comparison is only against uniform levels of the same tree
  on the same quantized samples. No map-projection superiority claim.
  Sphere wrapper itself was not executed.

The old sphere benchmark mixes measurements and assumed score constants
and multipliers. Its output now explicitly has no measured winner.
Historical numbers retained as prototype scores only.

## P0 phase and deliverables

| Phase | Implemented / existing constructor | Exact remaining obligation and execution |
|---|---|---|
| G1–2 personal carrier | PR71, differential and morphology work, accepted-carrier contract | Preserve owner's goblin rejection; actual calibrated personal baseline, adequate observable geometry, local nonlinear uncertainty, dedicated subcarriers and rig. Do not promote rejected skull or substitute generic body. |
| G3–4 contact/movement | local contact hyperfabric, material fibre, source-corner path, PDA/ROM | Assemble global contact incidence, allow sliding/many-to-many and inserted cloth; exact atlas transitions, corner equivalence completeness, source coverage, tangent transport, coupled ROM and carrier binding; actual retained histories rather than averaged poses. |
| G5 field and textile | B0 ROM/fabric response, pointwise reduction; Jacquard program/physical assignment; jacquard_material.py | Gram and residual proof on actual carrier, consumer error bounds, joint correlations, calibrated nonlinear contact/slip/friction/thermal/fatigue and support. Actual warp/weft placement, variable pitch, clipped regions, yarn path/crimp and loom constraints. Validate coupon constitutive law and uncertainty; density and crossing count alone cannot determine support. |
| G6 coarse/fine geometry | BT369 equal-area carrier and face partition; exact finite nine-child optimizer and sphere wrapper | Bind six orientations, seam ledger and multi-channel residual to actual body mesh atlas; common refinement/interface consistency and valid coarse lower bounds for coupled states. Compare equal-budget measured maps and held-out samples, including poles/cut seam, Jacobian, roundtrip and physical distortion. No global planar isometry. |
| G7 free topology | cut_domain.py, Gate6 corrected incidence summary, existing corner split, exact small-domain oracle, FullSuitPartitioner.partition_from_cut_candidates | Prove source-face total partition, corner equivalence completeness, oriented gluing roundtrip, disk classification with manifold hypotheses, certified global embedding, and complete evaluated-family selection. Use existing BT369/PDA and other candidates on whole domain; refine without fixed panel count. Evaluate actual conservative seam footprint across admissible histories (currently caller supplied), not just centerline. Migrate legacy unwrap/panel chart paths; handle parallel cut edges explicitly. |
| G8 joint material/shape | joint_metric.py, per-face membrane law, local half-edge seam matching, derived FullSuitPattern, weave rectangle bind | Joint nonlinear shell/contact solve over material, grain, rest geometry, pretension, curvature, thickness and topology; lower bound/counterfactual search with interface state rather than independent leaves. Ordered seam-chain grouping, allowances/notches, inserted-material interfaces, physical distortion and risks. Repair P0 distortion and P2 foldovers using actual geometry, not a score. Manufacture-ready patterns and independent CAD checks. |
| G9 product and physical validation | original fabrication accessibility and adaptive suit owners | Sew-first where feasible; machine-specific woven/knit alternatives; real SVG/PDF/DXF and STL/STEP modules; fabricate and measure wear, ROM, pressure/shear, thermal, fatigue and safety. Under USD100 bulk humanitarian target is not specialist PPE certification. |

## Specific runtime boundaries

New cut route emits existing FullSuitPattern, promotion=0, not default
production route. It uses a caller-provided candidate family, movements,
forbidden footprint edges and material law. The finite exact cut oracle
is deliberately bounded (12 edges by default); no global full-body search
exhaustion. One seam connection per edge pending ordered-chain grouping.
Collapsed parallel cut edges refused until explicit half-edge backend.
Existing legacy _panel_chart_domains and unwrap_panels still need migration
to the same cut-corner representation. Local triangle orientation alone
does not establish global embedding.

The metric reference computes F=Dx Du^-1, G=F^T F in material grain
coordinates, orthotropic Green strain energy with N/m stiffness and
weighted per-motion face terms. It is a small-domain membrane model,
not calibrated contact, thermal, support or full shell simulation.
The strict intersection referee is quadratic in triangle count. Material
variation is per face; actual coupled material selection and model
calibration remain open.

WeavePatch retains the full lift mask, source face/barycentric crossing
address, yarn lengths and SI linear mass density. A physical warp/weft
rectangle binds to actual cut-chart coordinates with chart hash and
reopening check. Uniform rectangular patch only, not a variable-density
loom compiler. No density-to-support shortcut or fabrication authority.

## Next local acceptance

Agda aggregate: DASHI/Geometry/SeaMeInItGovernance.agda using the repo's
configured standard library. Agda compiler was unavailable here.
Run focused test_triadic_field.py and test_whole_garment_weld.py,
then existing cut-topology, seam-topology, full-suit partition,
manufacturing and full-suite tests. Ten new whole-garment tests are
written, not all executed here; three isolated cut controls are separate.
Previously reported full suite 628 pass / 4 fail / 3 skip remains
historical (parameter fixture, mesh hash and two UV archive assertions);
do not infer those regressions are repaired. Real asset, actual body
ROM and CAD execution remain open. Main contains owner rejection and RCA;
preserve this evidence during PR reconciliation. No historical artifacts
overwritten, no CI or merge requested.

## Literature calibration

Existing computational garment donors include OptCuts (Li et al.,
joint cut/geometry tradeoff), Pietroni et al. (2022 computational pattern
making, anisotropy and darts), and Wolff et al. (2023 body-movement-aware
garment optimization). These support comparison and reuse, not a claim
that existing DASHI or SMII beats them. The controlled finite
optimization is distinct from continuous geometry and constitutive
identification.

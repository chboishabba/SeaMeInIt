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


## 2026-12-07 — independent domain composition and joint material realization

Controlling proof roadmap: DASHI #1578
[reconciled G1–G9 plan](https://github.com/chboishabba/dashi_agda/blob/c87282ce2ccd6edaf1359f69605b06b4c2592187/Docs/roadmaps/SeaMeInItMorphologyHyperfabric20261206.md).
Body, ROM and demand are independently inspectable hyperfabrics; composition
retains every internal relation and adds site/history-indexed ports. Do
not identify garment with body. Existing G6 representation and G7 actual
back-transfer remain controlling, in addition to geometric chart refinement.

### Implemented

- spatial_weave.py (710a4609) and jacquard_material.py (25544c99):
  nonuniform positive relaxed warp-cell widths and weft-cell lengths,
  validated against physical rectangular patch extent, separate optional
  feed/relaxed force fields; material crossing centres bind to actual UV
  and source barycentric chart. Not arbitrary loom tension control, not
  fully two-dimensional nonseparable yarn geometry. Missing forces stay
  unknown, not inferred from pitch. Existing uniform route unchanged.
- joint_metric.py (e329f7a5, ee2db319): exact derivative formula of declared
  Green-strain energy, second Piola and current world-frame membrane
  resultant (N/m), per-history responses and selected actual material
  parameters; optional rest chart generator and hard response predicate
  checked even for zero-weight admitted motions. This does not calculate
  body contact pressure, clinical support, wrinkling or shell equilibrium.
- FullSuitPartitioner.partition_from_design_candidates (387bf727):
  enumerate declared complete design × cut family with same motion and
  demand policy. Retain each material alternative's cut comparisons;
  select finite minimum only over feasible evaluated candidates. A design
  can be a per-face material field and alternative rest-chart mapping.
  No independently optimized regions welded without interface state.
- cut_domain.py and partitioner (fb7fb1c, a7561d3e): preserve winning
  evaluated payload instead of re-invoking callbacks on the winner.
  Score equality is insufficient for source identity.
- Tests added in test_whole_garment_weld.py (5ca02d0, b207b95c), including
  nonuniform weave coordinate readback and rejection of inadequate
  directional response on zero-weight admitted motion.

### Local evidence

SpatialWeaveControl exact Git blob b86550f8c5e04d5f9c9e55a9c5cd0e28576acc69:
four isolated checks passed (nonuniform centres/density and independent
force, zero cell, negative force, coverage mismatch). MembraneLaw and
metric_response extracted from blob 7918ddc497ae730da2039a7396788eb9cad91ceb,
4535 chars, FNV32 d35e719c, four isolated checks passed: synthetic reference
and current resultants, central energy derivative, rotation objectivity,
soft/stiff contrast. At 20% extension the declared soft/stiff fixtures
give current directional resultants 0.0264/1.056 N/m; derivative
0.5279999999441287 vs 0.528 J per unit stretch. These are diagnostic
controls, not measured coupon data. Full integration, actual cut×material
test, Agda checking, licensed body/ROM and fabrication not run.

### Product deliverables and acceptance route

| Gate | Next exact product payment | Terminal evidence |
|---|---|---|
| G1–2 | actual corrected fit on personal source, nonlinear uncertainty and skull checkpoint, real rig | accepted personal carrier; preserve main goblin refusal until resolved |
| G3 | actual atlas transport across remesh/inserted material, transition/orientation and coverage | source-bound personal address and consumer readback |
| G4 | admitted ROM histories, anatomical coupling, contact and L3 scoped convergence | personal motion corpus, no flailing or averaged embedding |
| G5 | B0 Gram/residual and actual body/ROM/demand ports; calibrated physical response | reusable signed, directional, temporal demand/achieved fields |
| G6 | whole-carrier coarse/fine shared atlas, multichannel bounds, same-frame A/B | independent measured geometric comparison and fine reopening |
| G7 | whole-domain candidate producer, full seam footprint, actual return and oriented chains | feasible whole garment topology and valid chart cover |
| G8 | coupled contact/equilibrium/thermal solver, calibrated material family, separator state, shaping and machine restrictions | joint textile/rest geometry/seam selection and actual accessible manufacturing geometry |
| G9 | physical prototypes, measured fit/wear/ROM/thermal/fatigue, repair, safety and BOM | cutter-ready package and validated modular assembly; no specialist PPE claim without validation |

Parallelize G3–8 against independently admitted controlled carriers; no
requirement to wait for personal capture to test finite geometry. Real
personalized terminal cannot bypass G1–2. G8's diagnostic current
resultant is one step toward demand constraints, not a replacement for
the original full contact/material/thermal operator. The finite material
and cut family is externally generated; the general 369 separator
optimization, calibrated process compiler and physical shell solve remain.
Do not promote based on the diagnostic family or new receipt fields.

Relevant external comparators: Pietroni et al. 2022 DOI
10.1145/3528223.3530145; Wolff et al. 2023 DOI 10.1111/CGF.14728;
Kassaw and Ayele 2024 DOI 10.1080/15440478.2024.2334410; Singal et al.
2024 DOI 10.1038/s41467-024-46498-z; Christidi, Louter and Popescu 2026
DOI 10.1007/s44223-025-00111-5. The last provides a direct example of
inverse form finding to empirical knit-architecture assignment and
fabrication in a structural membrane under a prescribed load, not an
empirical wearable material database. JMD/DASHI owns the new
hyperfabric composition and conditional finite-search proof source.


## 2026-12-07 — P0 conjugated atlas and physical inverse tranche

Proof source: DASHI #1578, [P0 roadmap](https://github.com/chboishabba/dashi_agda/blob/2c1f4c92d5f26df14a20d95f6aa46edeee8b0f06/Docs/roadmaps/SeaMeInItMorphologyHyperfabric20261206.md).
The user's Loewner/E8 cross-pollination is used for reversible chart
composition, signed orientation and governed cube transport, not as an
anatomical symmetry or conformal strain-preservation assumption.
Attribution: Eleftherios Theodosiadis, Explicit Multi-slit Loewner Flows
and Their Geometry (2024), DOI 10.1007/s40315-024-00567-y; JMD/DASHI
owns the atlas/consumer/369 integration. E8 PR #1579 is a donor, not
merged or modified here.

| P0 | Implemented this tranche | Remaining terminal payment |
|---|---|---|
| 1 | material_atlas.py: affine source-corner rechart, dual and metric transport, actual reference-carrier digest; selected full cut cover returned by partitioner | common refinement across distinct source meshes, inserted domains, actual registration, A/B and global overlap evidence |
| 2 | pointwise_reduction.py: finite source reconstruction residual and samplewise mean/peak/variance intervals at actual point or edge query | actual ROM/B0 bounds and source payload, tensor transport, continuous history/calibration and certified numeric rounding |
| 3 | joint_metric.py: first Piola resultant, corner force assembly, free force balance; membrane_equilibrium.py: bounded anchored dead-load solver | actual seam/contact constraints and reactions, bending, friction/slip, heat transfer, empirical material laws and stability |
| 4 | full_suit_partition.py: process refusal and objective cost evaluated on each whole candidate before selection; jacquard_material.py: chart-bound finite weave limits and missing feed-force refusal | actual machine specific program, neighboring yarn continuity, reed/take-up, calibration and physical specimen |
| 5 | triadic_field.py: exact Fraction min-plus search for nine children with separator states, retains selected payloads, refuses missing interface states | actual coupled geometry-derived options/separator states, conservative fine residuals and whole-body production solve |

### Actual local acceptance

Executed pytest in isolated local namespace (no CI or checkout dependency):
8 passed in 0.06s. Exact committed Git blobs:
material_atlas.py ca42702cc680366d9d1c3717692a6d0d41e2a864,
membrane_equilibrium.py f34d1f9a60d0298531ce6d56e9f385112d905ed9,
test_material_atlas_equilibrium.py 417d1bbefa8a5a1fc97335dc73a2861d4bd43431,
test_conditioned_refinement.py 33420ea2681b20d9c283554bec4964c78dd28a4a.
Extracted matching functions, with original helper imports or extracted
material_geometry vertices_array/triangles/frame, not the full package:
joint_metric.py d77a867cd28041e857902cf4a76a980a369c7512, MembraneLaw,
metric_response, assemble_internal_force, equilibrium_residual,
7501 chars FNV32 509f838f;
triadic_field.py d9686d5209d02475beb6421516ad2043466a8d26,
InterfaceOption through solve_interface_tree 2715 chars FNV32 8115faec;
pointwise_reduction.py 41b44ec09f92da28ddd169133b00f341e9402749,
projection_error_samples and samplewise_consumer_bounds 2037 chars
FNV32 e30a9def.

Results: affine cocycle, dual pairing, metric and signed orientation;
wrong carrier and corner order rejected; numerical derivative, net
force and torque checks; anchored load .528 N produces x=1.2000000216193083
m vs analytic 1.2 m, free residual 7.177610505948451e-8 N in 37 accepted
steps, requested tolerance 1e-7 N. Zero-step budget refuses convergence.
Finite separator case gives feasible cost 36 vs incompatible independent
lower cost 16. ROM finite intervals enclose all eight corner perturbations,
including the zero-weight peak sample; actual projection error checked.
These are synthetic and finite scope, not fitted personal data or
calibration.

New whole-garment tests for finite process envelope and whole candidate
process selection / atlas consumption are committed (df6bdc26) but not
executed in the full package. No proof-kernel, complete integration,
licensed body, actual ROM, contact shell or physical wear acceptance.
Existing synthetic downstream route can proceed without Afflec acceptance;
the actual personalized terminal cannot. No new SLR dependency or CI.


## 2026-12-07 — physical separator compilation and coupled sewn reference

Proof counterpart: DASHI #1578
[updated P0 roadmap](https://github.com/chboishabba/dashi_agda/blob/2fe201c6cf37a5e27896e09ed1ed6df1cdb70ca2/Docs/roadmaps/SeaMeInItMorphologyHyperfabric20261206.md).
JMD/DASHI owns the integration; classical Schur/domain decomposition,
linear triangle FEM and unilateral contact retain their prior-art
ownership. #1291 original typed pants-gluing owner and #1579 original
cube/directional owner are donors, not merged or modified.

- separator_design.py: actual nodal separator sets from shared
  face incidence; centroid-based nonary partition in declared
  partition coordinates; each face is owned once, with its independent
  rest UV; nodal (xyz,T) choices, local membrane and geometry-dependent
  conduction functional. Indexed shared-state joins and same-trace
  minimum feed existing solve_interface_tree; selected node payloads
  reopen globally. Exact Fraction sum of numerical face objectives.
- Explicit oriented cut seam assembly: actual source face/boundary
  incidence verified, only declared seam endpoint pairs unioned,
  chart-to-assembly and independent rest UV retained. Ideal no-slip
  zero thermal resistance only. Coincident source labels do not merge.
- Steady sheet conduction: assemble K_f=k A B G^-1 B^T, reject
  unanchored connected components, Schur eliminate interior nodes,
  reconstruct and evaluate original heat residual. Dense reference.
- membrane_equilibrium.py: same existing energy/gradient solver extended
  to per-face rest charts and optional unilateral Cartesian nodal
  lower bounds. Projected descent and signed nonnegative contact
  reactions, independent fixed-coordinate reactions. Actual sewn
  equilibrium, not a general body-surface contact solver.
- solve_coupled_cut: steady thermal and mechanical solves alternate on
  the same assembled nodes, with temperature-dependent face laws.
  Both original residuals rechecked at the final common state. No
  promotion on iteration budget, no global stability claim.

### Actual isolated execution

15 pytest regressions passed in 0.45s, seven new + eight previous.
Exact Git blobs in isolated namespace:
separator_design.py a4fd10add32ec51c6b6c5990570f489f592560be;
membrane_equilibrium.py 85c5b11449c200e60b70f44266541a3b24a1f808;
test_separator_design.py a7f795b7ff5e10836c8bf9749d6899bda5020ed6.
Dependencies are the prior fingerprint-matched extracted joint_metric,
triadic_field, pointwise_reduction and material_geometry functions,
plus prior exact material_atlas and tests (see preceding entry).
The new seam fixtures supply cut-chart-shaped SimpleNamespace objects,
not the full cut-domain producer or full package.

Nine-node, eight-triangle mesh, 81 full state combinations, independent
exhaustive reference minimum 2.0. Depths 0/1/2 equal the reference
exactly; compiler trials 81/850/2417 (trial is a leaf assignment or
compatible join extension, not a whole state). Initial naive Cartesian
join exceeded 100000 trials; prefix-only checks reduced to 9922/11561
at depth 1/2; indexed join further reduced to 850/2417. On this small
fixture still more trials than exhaustive assignments, not a speedup
claim. Explicit insufficient budget refused.

Schur thermal fixture: eliminate interior 1,7, keep separator 4, 2 W
applied heat, free residual max 5.684341886080802e-14 W, agreement with
monolithic thermal solve. Floating component refused. Six cut nodes
remain separate without seam; four after declared seam. Independent
rest scale retained. Unilateral fixture .231 N reaction and zero
penetration. Coupled synthetic two-panel fixture .1 N load, final node
x=1.02775834 m, T=310.41827501 K; two outer iterations; final free force
8.573211232598688e-8 N, heat 5.684341886080802e-14 W. Zero-step
mechanical budget refuses convergence. No human body or coupon inference.

### Remaining production path

G1–2 actual accepted personal capture and G4 actual ROM unchanged.
G3 cross-remesh common refinement and source-bound registration remain.
G5 real ROM residuals and calibrated material/body demand remain.
G6/G7 finite mesh separator compiler available; actual whole-body
partition coordinates, scalable sparse elimination, cut-chain and
footprint geometry, A/B readback still required.
G8 actual body-surface contact/friction, bending, seam compliance,
transient thermal, calibrated law and process constraints remain.
The existing partition_from_design_candidates does not automatically
run solve_coupled_cut or compile_welded_cut_design; next weld these
consumers to actual motion/history, candidate process and final CAD
geometry without double-counting mechanical energy. G9 fabrication,
physical wear, heat, fatigue and safety remain unpaid.
No Agda kernel, complete package, CI, merge, SLR or physical acceptance.


## 2026-12-07 — admitted ROM histories feed actual sewn physical candidates

Proof counterpart: DASHI #1578
[updated P0 roadmap](https://github.com/chboishabba/dashi_agda/blob/7e225ee288f2eac2bda9f8bf69ae55123edaf623/Docs/roadmaps/SeaMeInItMorphologyHyperfabric20261206.md).
JMD/DASHI owns the integration. Classical FEM, steady sheet conduction,
domain decomposition, and conservative broad-phase distance bounds retain
prior-art ownership. Existing three independent product results and
G1–G9 remain the governing route, not a parallel architecture.

- Original RomAggregation now retains the canonical basis digest (original
  matrix_digest moved to basis.py, re-exported from pointwise_reduction).
  history_physics.py binds complete original admitted ordinal/pose roster
  including zero-weight histories, matches the actual basis, field measures
  and declared source reference geometry hash, and retains actual,
  reconstructed and absolute-error nodal demand values.
- Explicit source history input contains cloth initial geometry, loads,
  Boolean free DOFs, heat, temperature anchors, separator and optional
  Cartesian contact lower bounds. This data is not inferred from ROM
  coefficients or anatomical labels. A bijective source-to-sewn-node
  mapping is required; nonbijective or incompatible candidate refuses,
  without aborting the finite family. Solver and consumer readback
  preserve the actual source ordering.
- finite_demand_gate: conservative P1 temperature cap; explicit
  source-face directional N/m resultant against upper nodal demand;
  seam risk face/centroid bounding-ball separation from the actual sewn
  segment with declared footprint radius. May overreject due to the broad
  phase; no directed rounding, continuous-history or calibrated injury
  claim. No contact pressure inferred from membrane line resultants.
- evaluate_domain and FullSuitPartitioner now consume actual solved
  per-history energy in the whole candidate, replacing rather than
  double-counting prescribed-pose energy. Each geometry and material
  candidate evaluated with its source-face law and design-specific
  sheet conductance. All original admitted histories must converge
  and pass hard demand, even at zero statistical weight. Add seam and
  declared process cost once, before selection. Mandatory demand and
  process callbacks on partition_from_rom_histories; selected source
  demand/residual and assembled physical payload retained. Legacy
  diagnostic path remains. The separate finite nonary compiler is
  available but not automatically invoked as a continuous solver
  initializer in this new route. Temperature-dependent face laws are
  supported by the coupled solver itself; this entry point consumes
  current static MembraneLaw assignments.

### Executed local controls

4 passed in 0.66s on exact committed reference test
tests/smii/garment/test_history_physics_reference.py
blob 89e48ce710cfa05161438c75389beb4a8badd48b, and exact committed
history_physics.py blob 4c16422c72e071c2cedcdc41ab3daabb2c2a70e2,
membrane_equilibrium.py blob 85c5b11449c200e60b70f44266541a3b24a1f808.
Isolated namespace with matching joint_metric (blob
f6138e98d12a74d275fd0bc9babe6b01e5e2d14a) extracts:
MembraneLaw/metric_response/force/balance 7501 chars FNV32 509f838f;
planar_embedding/evaluate_domain 7026 chars FNV32 691dcaad.
separator_design.py blob a4fd10add32ec51c6b6c5990570f489f592560be:
thermal_face_matrix, solve_thermal_separator, welded_cut_incidence,
solve_coupled_cut, 9586 chars FNV32 827e3d4f. Canonical matrix_digest
function reproduced from original basis.py. Fixture supplies explicit
SimpleNamespace ROM roster and cut charts, not complete ROM/mesh
producer or FullSuitPartitioner.

Two admitted history IDs share the same pose name but different
ordinals/weights 1,0; same geometry and physical boundary conditions.
All-clear sewn case solves; zero-weight risk history disqualifies sewn
candidate while uncut candidate passes. Deliberately permuted source
ordering recovered. Wrong basis, missing zero-weight history, mismatched
source carrier, ambiguous unwelded assembly and zero-step solve refused.
Actual solved energy 0.001383679861952214 J, source x_2=1.0278951754533996 m,
T_2=310.4203462241005 K, free force 9.608940954031198e-8 N, heat 0 W.
All-clear sewn objective 0.28422639233657127 J includes seam
0.28284271247461906 J exactly once. Legacy prescribed-pose path
remains valid. Directional and temperature gates tested separately.
These are finite synthetic controls, not human fit, material coupon,
whole-production acceptance or continuous bounds.

Real producer-to-pattern tests committed in
tests/smii/garment/test_history_physics.py (26a5d9d9), not executed in
full package. Actual G1/G2 personal baseline and G4 motion acquisition
remain open; G3 common-refinement transport across remeshes and distinct
body/cloth carriers, G5 actual physical boundary-condition/demand source,
G6 scalable nonary/Schur refinement, G7 true seam chains and allowance,
G8 general contact, friction, bending, compliance and empirical
constitutive/process calibration, G9 production export and physical
acceptance remain. No new CI, SLR dependency, merge, kernel or hardware
execution.


## 2026-12-08 — actual upstream common refinement and native ROM transport

Proof counterpart: DASHI #1578
[updated mathematical roadmap](https://github.com/chboishabba/dashi_agda/blob/efbb094d6611a4d19b99e1cebab61bab222625e7/Docs/roadmaps/SeaMeInItMorphologyHyperfabric20261206.md).
JMD/DASHI owns integration; common refinement/Galerkin transfer,
weighted SVD and work adjoints are classical prior art.
Original ROM sample morphology/transfer contract remains valid:
no presumed true inverse on native/fitted topology.

- common_refinement.py: 48873d52, befda47b. Actual polygon
  overlay of distinct positive P1 triangulations on an explicitly
  shared chart, numerical area coverage checks, degree-two mass
  integration, forward and reverse Galerkin maps, adjoint nodal
  load map, per-face error and nodal incident-face envelope.
  Bounded dense reference; chart measure, not automatic physical
  area or anatomical registration.
- body_cloth_map.py d425db14: original material anchor readback
  with explicit body face, barycentric and tangent/normal residual;
  independent cloth IDs, analytic moving-anchor tangent including
  normalized normal derivative, transpose force scatter. No
  assumption of persistent physical contact or equal body/cloth
  mesh nodes.
- basis.py 72f071aa: actual weighted SVD least squares and rank,
  preserve historical encode adjoint. sampler_real.py eec9514e
  uses new fit and retains uncompressed remapped kinematic proxy
  and signed residual. Native archive writer and CLI 5adcbaca,
  7d6330da, 7d9ab199; original native legality rejection sink.
  Reader/aggregation 5910f4b6, 5c0be0ae restores original ordinal
  identities through original sequence-aware PDA aggregation,
  requires explicit demand/observations and reference-bound basis.
  Native sampler admission is not body fit or PDA acceptance.
- body_history_source.py bf8d18a2, 8c3585b2, 706cf768 and
  partition_from_body_histories 66d3ef83, 1bff893a: original
  body coefficients and uncompressed demand move through
  independent cloth anchors or actual common-chart Galerkin
  transfer. Verify matching ordered faces and anchor chart
  coordinates; retain transfer error through history_physics.py
  d8ce1d0d and original physical consumers. Explicit boundary
  producer must supply cloth loads, heat, DOFs, anchors and
  provenance. No pressure/load inferred from FD seam sensitivity.
  Nodal-only route has no cross-face guarantee; common-overlay
  route bounds P1 field in the declared chart, not continuous time.
  Existing whole-design solver is consumed, not replaced.

### Executed local controls

5 pytest cases passed in 0.09 s (initial 0.14 s).
Exact local Git blob matches:
common_refinement.py d7f8f6a701be7b3e7e261aacf2121da9e704c2cd;
body_cloth_map.py 500d1b45505df7ddcc5a75b3ffd398c7e39798db;
tests/smii/meshing/test_remesh_work.py
123f578772cc24b419563a322fe62293f20b4ccd.
Native writer initially exact blob
95cf7843e115d824ef6b41c155d44268dac1f68d; rerun after native
reader addition and ordering correction using latest writer prefix
from blob 715334a3861aa17da8433cd2ee8beef94de96d8c,
3000 chars FNV32 954e8230. Basis fit method extract from blob
7b18477dc0bea95825848d7d9d25ee7b15f1f3ee, trimmed method
1270 chars FNV32 da5469c5. Original relevant basis and
material_geometry helper excerpts copied into isolated namespace;
not full package or actual sampler CLI.
Square four-cell overlay, integral 1/3 vs .33333333333333326,
face discrepancy .25, reverse projection differs; affine
4-to-5-node nested transfer recovers exact-in-model field.
Separate irregular 4-to-5-node control: six overlay cells,
face errors .24511055, .24511055, .23076923, .23076923;
nodal error envelope upper discrepancy comparison maximum
floating slack 2.7755575615628914e-17. Moving-normal finite
difference max 6.19093665221726e-11; work discrepancy
2.7755575615628914e-17, net force sum to roundoff.
Nonorthogonal fit coefficients [2,-1] (old adjoint [61,15]);
weighted residual 4.44e-16. Rank-deficient fit rank one,
coefficients [1,1], residual [-1,0,1] to roundoff.
Native writer retained zero-weight sample, original ordinal,
actual pose and uncompressed proxy, explicit rejected ordinal;
missing roster refused.

Actual original ROM -> distinct cloth -> combined overlay
error regression and native archive -> original PDA ordinal
regression written in tests/smii/garment/test_body_history_source.py
(03d55394, e244249b), unexecuted. Full package, CLI, native
archive reader/aggregation and real-asset acceptance unpaid.
No clinical/physical validation or promoted garment.

### Remaining terminal producer cut

G1/G2 actual personal capture and anatomical baseline/goblin
refusal; G3 actual shared multi-chart correspondence and partial
coverage/inserted cloth identity; G4 actual admitted personal
ROM (native archive available, no asset execution); G5 calibrated
physical demand and boundary condition/observation providers;
G6 sparse scalable geometry/Schur/refinement and continuous
error; G7 generated cut candidates, actual ordered seam chains
and allowance geometry; G8 general anatomical contact/friction,
bending/seam compliance and physical/process calibration; G9
fabrication and real wear acceptance. Preserve existing hard
gates; no CI, merge, SLR dependency or kernel execution.

## 2026-12-08 — terminal-cut audit, physical geometry and fabrication weld

Reopened SMII #77 (starting f54a6dd0), DASHI #1578 (starting efbb094d), #1291 (e637a9a2), merged textile #842 and Jacquard #690, textile #838 and merged multiview SMII #71. Existing owners are not replaced: material hyperfabric/atlas, original BodyCarrier and ROM sampler, original finite conditioned minimum, nonary separator and Schur, original cut materializer, BT369, garment topology, manufacturing and physical validation. Rechecked actual textile master owners (QuasiStaticTextileLoadTransferExact, KineticSlipEvolutionExact, BendingTorsionTextileLawExact) against #1578. They supply dimensions and scalar force/slip/rod laws, not general shell contact. JMD/DASHI owns the integration, not classical FEM/contact/shell or tailoring prior art. Reference comparators: Li, Kaufman, Jiang, Codimensional Incremental Potential Contact (2021), arXiv:2012.04457; Grinspun, Hirani, Desbrun, Schroeder, Discrete Shells (2003), DOI 10.2312/SCA03/062-067; Pietroni et al., Computational Pattern Making from 3D Garment Models (2022), DOI 10.1145/3528223.3530145.

### Concrete payments this tranche

- surface_contact.py b87c762e..6d5ac971: retain oriented pair support inequalities on independent body and cloth triangles. For a common unit axis n, every corner-pair gap >= d proves whole-triangle clearance by convex combinations. Same-axis endpoint inequalities extend throughout a declared linear segment by affine interpolation. Different axes at endpoints are not sufficient (explicit tunnelling counterexample). Adaptive subdivision refuses unresolved pairs. Swept bounding sphere contains convex hull of six endpoint corners, KD tree broad phase, actual narrow-phase clearance and hard budget. Dense cage bounded by pair and matrix budgets, SLSQP projection, NNLS active multipliers, actual row incidence and opposite obstacle support reactions; initial exterior winding check for declared closed oriented body. No exact rounding, full self-intersection/injectivity, true pressure or general sliding contact claim. Incident self faces excluded; cage branch may overrefuse. Body support vertex at a tied support is a selected subgradient, not unique physical force distribution.
- shell_energy.py fb5b9623..718394e6: actual oriented hinge energy k(1-cos(theta-theta0)), supplied k in J, differentiated normalized triangle normals and edge; analytic forces. Independent stitch pair energy .5 k ||delta||^2, supplied N/m. Lagged friction D=mu*N*(sqrt(||P_t delta||^2+eps^2)-eps), opposing tangent force, independent N and mu retained; no static stick or dynamic feature switching theorem. No mesh-independent hinge calibration or inference from yarn EI.
- membrane_equilibrium.py c36a1025, separator_design.py 3c0484ad/c347a592: projected equilibrium with retained cage and analytic extra stored terms; actual projected step Armijo; distinct incremental dissipation; same-state steady thermal and mechanical residuals. history_physics.py and body_history_source.py 981817b9/b91f5a7f/9be5a4e9/96fe3f92/3d60f711: original per-history body surface, explicit lagged state, retained source order, all-history hard guard, actual stored energy once, declared trajectory pairs only. Not an automatically generated physical time trajectory. Separate compliant-seam mode c1aec715 keeps paired cut nodes unmerged, adds spring and thermal link k(Ta-Tb), positive-link connectivity and heat flux. 43054cfa refuses ambiguous history adapter loads in compliant mode. Explicit per-cut-node loading remains a real missing producer. Regression f4e10aae written, not run.
- cut_domain.py 48b96f9d/3116eac3 and FullSuitPartitioner 731ba444: bounded whole-carrier weighted dual forest seeds, expensive cut edges retained, forbidden edges mandatory glue, whole uncut seed and coarse fractions, reverse remove cuts only after actual materialized disk admission. Risk uses maximum upper envelope over every original admitted history, including zero measure. Actual candidate physical evaluation remains controlling, not the edge ranking. No exhaustive global-optimality claim.
- seam_topology.py f29fef1c and partition 53d1aac8: traverse ordered paired local boundary incidences, contiguous chains stop at junctions, same-chart slits allowed, swapped sides refused. Existing one-seam-per-edge output replaced on new route.
- allowances.py 1f78651a, nesting.py 40f31df7, svg_export.py f409298f, cut_realization.py d1464b22, partition 366a9cba: strict CCW disk per-edge width, outward strips/bevel wedges union, verify full coverage, no silent repair/largest-component selection; different opening/seam widths; paired notch source parameter and actual contour intersection; actual sheet width and placement, declared rotations, retained chart-to-sheet affine used for marks and grain; strict layout and explicit fabric-area objective before selection, retain winning pattern features. Legacy offset and manually constructed SVG placement fallback remain separate and should be migrated; existing grainline direction assumption remains to be calibrated. No optimal nesting or machine proof.

### Executed evidence, scope

Nine focused regressions passed locally (latest rerun 0.61 s) in isolated namespace. Exact Git blobs: surface_contact 1137c7007c63a75f7df1ce9b6ce8e8d5997298ac; shell_energy db2e21ba1f8c5c3388a02a7ae26bd3db9073c8; nesting 8148499c7d3cb6c36b75c3b0d06a5eeff6c828e5; cut_realization d1f13dd2601c279d3bb0217a50088b086dad4812; tests surface_shell c1c6174e8e3be1c77c259c71098bce95f870d64e and generated_cut_realization 13fdbd605a0ada82f95cbd6a11f0331a4aaa281b. Matching trimmed FNV32 function excerpts: cut_domain incidence e41e297e, materialize 06b1295c, generation e1e0c811; rom_relief open f85eb536; seam_topology chain f358a77c; strict allowance 53bed374. Other imports use minimal original helper/model excerpts; unused legacy allowance stub raises. Not full-package execution.
- Projection fixture at 0.1 m clearance, three 2 N reactions, opposite -6 N body reaction, complementarity <1e-10 N m; triangle-interior crossing and interior closed-body initialization refused; tunnelling refused despite clear endpoints; swept broad phase one narrow pair out of 100 obstacle triangles and budget refusal.
- Oriented hinge E=0.3507384321067514 J, finite difference max force discrepancy 1.956e-10 N, rigid transform invariance and net force/torque controls. Stitch pair .2 J and opposing 2 N forces; regularized sliding opposes tangential motion and respects capacity.
- Nine-node eight-face grid: eight distinct disk candidates with prohibited edge retained; actual two-edge seam becomes one ordered seam, paired notch at source edge midpoint, 12 mm seam versus 4 mm opening allowances; 300 mm by 218 mm sheet, 0.0654 m2, both placed contours reopen through actual retained affine. Single-edge allowance area 100 to 120 mm2, invalid boundary and too-narrow sheet refused.
- New history/shell/coupling/strict-selection integration and compliant-seam test source written, not executed. No SVG/DXF file generation, actual capture, personal ROM, full-package regression, physical machine, wear or Agda kernel execution.

### Reconciled terminal dependency cut (not another framework)

G1/G2: recover #71 actual multiview/capture and BodyCarrier producers; evaluate real baseline, nuisance quotient and morphology-conditioned registration/rig. Acceptance: observed geometry and consumer bounds, no template normalization of atypical anatomy and no goblin/flailing. Cannot infer from synthetic controls.
G3: existing material atlas/common-refinement/adjoints; generate actual global partial anatomical multi-chart maps, signed transition cocycles, overlap coverage and separate inserted cloth identities; reopen source/target A/B with measured geometry and directional tensor work. Nearest point is not evidence of identity.
G4: original native_history + PDA ordinal readback exists; execute on accepted body, preserve original histories, calibrated observation producer, actual continuous pose segments and measured interpolation error. No arbitrary interpolation asserted physical.
G5: recover original three-kernel ROM/demand/material construction (K_ROM, K_fab, B0); actual personal demand tensor and boundary/source-load producer, calibrated independent fabric and contact laws. Weld directional pushforward and virtual work on real common refinement. Split loads/heat/constraints consistently by actual cut incidence (conserve totals, preserve work, do not duplicate loads), independently declare seam resistance and spring calibration. Clinical/protective suitability requires empirical evidence.
G6: use existing conditioned/nonary/Schur owners, first solve whole coarse feasible geometry, then refine residual-bearing interfaces. Compile hinge (four corners), seam (paired nodes), thermal/contact and process factors into actual separator incidence. Allocate every cross-region factor once at a containing ancestor; retain all shared variables. Lower bound from relaxed admissible factor minima, upper bound actual admitted candidate; prune only when lower >= incumbent, terminate on declared gap or explicit budget. Need sparse factor/Schur and contact broad-phase assembly, actual full-body benchmarks, no unrestricted Cartesian explosion.
G7: generated cuts now available; weld BT369/mincut/graph/PDA P0/P2 and existing LSCM/xatlas candidate producers to actual whole-domain search; compare real objective, allow reverse move and topology change. Actual seam footprint includes physical allowance/material/stitch risk; exact source-parameter notch chains and strict layout now available. Do not impose named region count. Migrate legacy repair/placement paths.
G8: fixed-axis cage is feasible branch only. Reopen feature/axis after accepted collision-free steps, check complete swept trajectories, handle incident-face fold/self collision, certified numerical predicates, and production C-IPC comparison. Retain real contact/body work and active friction state including opening/stick/slip; consistent sparse tangent and calibration for resolution-aware hinges and seam springs. Transient thermal mass, convection, heat exchange and source terms; actual process/material/loom/knit inverse, calibrated tension/density and manufacturability. No safety assertion.
G9: consume winning actual chart/affine, physical state and material program in existing SVG/DXF/3D assembly exporters; verify serialized geometry, units, notch/allowance/grain and assembly reconstruction, independent physical fit/motion/thermal/fatigue validation and accessibility/cost targets. Actual fabrication/wear remains an external acceptance dependency.

Priority next: run integrated synthetic #77 suite (local bounded/checkpointed), fix defects rather than declare receipts; connect real body/ROM producer and build cross-factor coarse/fine compiler with measured upper/lower bounds. Actual capture/calibration cannot be supplied by a theorem. No CI, merge or external hardware run.

## 2026-12-08 — finite physical-factor closure and native history execution

**Paid on this branch.** Existing `compile_nodal_design` now consumes explicit hinge, stitch, seam-thermal, contact-cage, slip, signed external-work and thermal-source factors, plus fixed process cost (e2bc3621, 77518f72, 5659b0be). Face terms retain their original owner; additional factors belong at the least common nonary ancestor of their support. Bottom-up occurrence counts retain all crossing variables (073b3b76). Each finite local table is frozen once, including refusals; negative hidden costs are refused and omitted factors contribute their actual minima (67794883). Whole relaxed solve, reopen, restore failed guards or largest cost debt; a full-feasible incumbent bounds the same finite objective above. Budget exhaustion retains only earned bounds. Singular hinge candidates refuse locally (fb8ea379). This is exact rational summation of numerical table values, not certified real arithmetic.

The existing coupled cut solver accepts the finite incumbent as an optional initializer (c9734384), recomputes thermal state and rechecks physical equations; baseline fallback if the initializer cannot be admitted. Explicit displacement and temperature candidate offsets are required. Partition coordinates are two largest geometric extents, not a new material identity. Surrogate includes thermal functional and signed work; its bounds do NOT prune the different outer stored-energy design objective.

Compliant source history now uses explicit reference_area split-load policy (742c126c, 0e89f2c9, 21d9ecb3): normalized incident physical reference area /3 among copies, actual seam quotient must recover source identity. With duplication P and weighted distribution W, P^T W=I; W^T is virtual-work readback. Force, heat and lagged normal load distribute conservatively; fixed constraints replicate explicitly. Hard thermal/directional/seam checks retain actual split-side values, never rely on a weighted source average. No claim of inferred traction, general stick/slip or compliant self-contact closure.

Native archive write/read now validates posed material stretches and refuses singular deformation (f3bc12bb); dynamic fatigue across native rejects requires explicit sampler_admitted clock. Public partition_from_native_history connects original native archive/PDA -> independent cloth common refinement -> existing physical design entry (09509488). Native gaps are not elapsed time. Explicit demand, observations, correspondence and boundary producers remain mandatory.

**Executed local isolated suite:** 23/23 passed in 1.52 s after matching aggregation excerpt. Five focused physical/compliant regressions (46f0db7e, d6695f3b); four native regressions (e995de08, including two previously unexecuted). 81-state independent exhaustive comparison agrees at depths 0,1,2; 18 extra factors, exact target 58198800358583005/72057594037927936 (~0.8076706020457709); 7 refinement rounds, first two contact refusals, feasible incumbent from third, 1393 total trials. Depth trials 81,177,829 respectively: no speedup claim. Negative hidden factor and premature budget refusal tested. Compliant 4->6 nodes, unequal-area 2/3 and 1/3 share control, work and total conservation; solved x=1.02871276 and 1.02732897 m, T=311.5398753 and 309.28128031 K, free residual 7.054297118669339e-8 N, thermal residual 0 W, seam heat flux ~4.51719 W. Both original histories including weight zero evaluated; 331 K split-side refusal despite unchanged source mean. Finite initializer used, exact finite optimum 1352 trials. Native 3->4 body/cloth geometry survives ordinal 0 and 3, rejects 1 and 2 retained, weights 1 and 0, both coupled histories solved. No real asset run.

Provenance: isolated namespace, not full checkout. Exact Git blobs for three tests 950843038585324dc8af9e6d5fea156fb6bc1da2, 6f237b1932435d5daa9e745120df1f1d80daf2ac, d46fea8ad5655cced46373a64fc99aa7384f4a4d; native_history a434ec9c6d96e8389d31257e116f5bcd7c11b108, body_history_source 2b2de05fbdf89c926f8d4bb695af4372f054bc15, membrane_equilibrium 511ddcf454fa1ef52abd1a1e5a9201805548e033, shell_energy db2e21ba1f8c5c3388a02a7ae26bd3db9073c8, surface_contact 1137c7007c63a75f7df1ce9b6ce8e8d5997298ac. Matched trimmed FNV32 excerpts: separator_design blob 6207b02cade25f3c77f0809ce3f3fc2c50ddd436 (thermal face e360ce3b, compiler 7866176b, factors/refine 47a895b0, thermal separator e11f0b7e, assembly f9534e3f, coupled 65312309); history_physics blob 16adfd0f3d7eddda147cdd6e684b495007a58ccd (order 55637a68, load b44d28da, evaluator 91267489, gate 5fc40c1d, bind 8a3e2854); aggregation trimmed 14563 chars e904d1a8; joint metric class/response/force/residual 35c65f15/b76c793c/2cbddacd/6cdbcbd6; triadic interface c2c59cee; basis fit/digest da5469c5/bdd1dd45, gate fe33998e, stretches 4daa6420. Remaining helper excerpts as earlier isolated tests. No full-package, public partition_from_native_history, SMPL-X asset, physical machine or kernel execution.

**Remaining P0 (not another framework).** G1–G3 actual personal capture, anatomy/rig and global partial multi-chart correspondence; G4–G5 actual native trajectories/interpolation and calibrated physical demand, load and tensor producers. G6 finite cross-factor compiler/initializer paid; remaining sparse nonlinear equilibrium, bounded continuous candidate-resolution refinement, scalable factor generation/elimination and same-objective outer design bounds. Do not confuse nonary partition depth with continuous resolution or surrogate optimum with stored-energy objective. G7 full BT369/back-end candidate comparison and real footprint/grain/process constraints. G8 general contact feature switching, seam-aware self-contact (coincident split sides can otherwise falsely refuse), evolving stick/slip/open state, transient thermal, calibrated textile/seam/machine coefficients. G9 exact winning production export and real fit/motion/fatigue/cost acceptance. Next: run complete package on actual source assets with bounded local runner, then pay sparse physical residual and same-objective refinement. No new CI, SLR dependency, merge or hardware acceptance.

## 2026-12-08 — sparse physical solve and same-objective outer pruning

Recovery: starting #77 fffc3531, #1578 dec4ae5e, previous 23/23 isolated suite and native-history bridge already committed. Do not reopen the finite-factor/compiler or compliant load-partition architecture. This tranche pays concrete scale bottlenecks in existing owners.

- Sparse thermal assembly and Schur action (6315e450, 1a04faf1): keep actual triangle and seam conductance blocks, Dirichlet-anchor reachability, source heat and original separator. COO -> CSC incidence assembly; sparse interior LU. Evaluate S v = D v - B^T solve(A,B v); explicit dense Schur only within max_schur_entries budget, otherwise matrix-free CG on the retained interface with diagonal preconditioner. Reopen interior using same factorization and measure full original K T - q. Default auto selects sparse above 256 nodes. Sparse LU fill, work-array and CG iteration bounds are not total-memory/time guarantees; no direct dense inverse is formed. Existing dense reference retained. Caller can choose backend and Schur budget in coupled thermal_solver_policy. Positive absolute K and actual original residual remain controlling.
- Sparse membrane positive metric (2d402a2b, 8bc0b7fc, 1a04faf1, eddf2d86, b08117ce): actual anisotropic strain Jacobian in grain coordinates G=grad(N) R, F=x^T G, rows J=(G_1⊗F_1,G_2⊗F_2,G_1⊗F_2+G_2⊗F_1), with local constitutive C and reference area. Assemble H_GN=sum A J^T C J, solve damped sparse free-DOF metric step. This is PSD constitutive pullback, not full stress/shell/contact Hessian. Every step uses original energy, original hard envelope, actual projected displacement and **unprojected physical negative gradient** for Armijo (including opening a Cartesian active bound). Fallback to original projected force descent. Actual same-state residual remains controlling, no stability/global minimum claim. Optional metric_damping_n_per_m retained on original coupled route.
- Actual outer-score bound (42b3d0a5, 505a353b, 5f3d55e8): realized seam summand is computed from selected candidate rest charts before assembled history solves. Mechanical stored-energy and downstream process summands are nonnegative by existing contracts. Hence seam floor <= SAME outer score. Strictly worse than admitted incumbent skips expensive history solve, equal floor still evaluated (tie semantics). Propagate incumbent across cuts and materials; exhaustive opt-out prune_outer_score=False. A skipped candidate is explicitly pruned, not physically admitted or classified infeasible. Do not substitute previous finite initializer potential/thermal objective or unverified risk ranking for this bound. Bound is weak for low seam-cost candidates; stronger mechanics/process lower bounds remain.
- Strict planar referee (85d7ecb9): STRtree bounding box broad phase then unchanged GEOS common-subface intersection equality/refusal. Disjoint bounding boxes imply disjoint triangles; pairs sharing material coordinates remain in the query. No exact-real floating predicate guarantee or claim of subquadratic worst case when all boxes overlap.
- pyproject fbe2a3ee declares SciPy>=1.12, Shapely>=2.0, already used by original physical/geometry owners. No CI or new SLR dependency.

Executed: 28/28 local isolated regression tests, 2.69 s latest rerun; new exact committed tests test_sparse_physical_solver.py be4c43395935800a647e1114ce7b96fddbc89492 and test_outer_objective_bound.py c93b5ea4cf667a46aa6d5b988ab64ee5f672013f. Exact source blobs sparse_membrane c537d4f5daf2cbb3641c6c121dd2e3e7420cb9ba, membrane_equilibrium 6fe93ebde6b109438bf318b3f4b52b1dc54c8630. Matched thermal separator excerpt 6675 chars FNV32 261c74c9 from blob 27ef2be6fef5a72175d1ccbea17c6257b68488b1; joint_metric planar excerpt 1795/8c436635 and objective evaluator 6608/32b9efb0 from blob 35bea454ddb2a08f99a7731c088a22924cb9351c; cut selection 3089/f5b4c3e8 from blob 310b561a5c6df6433dceabc28bb82eb14a41e402. Original dependency excerpts as prior isolated suite. LSCM not exercised (explicit chart geometry); full public FullSuitPartitioner and installed package not executed. No GPU, actual body capture or physical asset run.
- Thermal grids 25/289/1681 nodes: 105/1377/8241 nonzeros, max free residual 1.8191e-13/5.1159e-13/6.2528e-13 W. Largest dense entries 2,825,761 vs sparse 8241 (~343x entry reduction, not total memory/runtime). 25-node dense versus explicit/matrix-free maximum temperature differences 1.14e-13 K and 5.68e-14 K. Applied 0.2 W balanced by fixed reaction to roundoff.
- Loaded planar square unrotated-law comparison original 33 accepted steps vs damped metric 8, residual 7.49e-8 N vs 7.41e-8 N, same extension ~1.1914879 m. Separate rotated-grain regression checks rest Hessian directional FD, PSD/symmetry, true energy monotonicity and same solution. Step-count reduction is not runtime speedup.
- Outer objective control with actual materialized square cut: exhaustive two callbacks vs bounded one; same best uncut candidate, equal bound retained. Callback synthetic nonnegative stored objective; full public selection integration still source-written. Indexed referee accepts actual 50-face disk and refuses deliberate positive-orientation overlapping nonincident triangles.
- Recovered DASHI BlockSchurStructure/BlockSchurCoercivity (existing), no duplicate generic inverse. WholeGarmentWeldExact strict outer-floor/tie proof d0b9f976 written; not Agda checked.

Remaining cut: G1-G5 actual acquisition, anatomy/rig/partial atlas, native asset ROM, calibrated demand/material and boundary data (cannot be generated by a theorem). G6 sparse thermal and membrane metric now paid; actual full-body benchmark, scalable contact cage/trust-region axis switching, sparse common refinement, continuous same-objective design bounds and sparse nonlinear shell/contact tangents remain. Outer seam floor paid, stronger admissible stored energy/process lower bounds and bounded topology/continuous resolution remain. G7 actual BT369/back-end comparison and footprint/grain/process constraints. G8 transient thermal, seam-aware self-contact, moving stick/slip/open state and calibrated physical textile/process inverse. G9 exact winning SVG/DXF/assembly serialization, actual fabrication/wear/fatigue/fit/cost. Next implementation priority: sparse contact trust region with complete swept guard and seam incidence, followed by actual public native-to-pattern/production integration and local asset run. Preserve all existing hard gates; no full-system promotion.

## 2026-12-08 — sparse moving contact and verified selected fabrication/assembly export

Recovery: existing #77 b75b5a84 and #1578 16c33cfa already contain finite factor ownership, split load partition, native/PDA source bridge, sparse Schur and membrane metric, strict seam-floor pruning, indexed planar checks. Do not replace them. Concrete payments:

- MovingSurfaceContact / SparseContactCage (8de13fc6, cbb2ae5d, 5d7d48eb, 2aac3fea). Coordinate trust box radius rho gives Euclidean corner displacement <= sqrt(3)*rho; convex combinations preserve bound. If centre distance exceeds initial enclosing radii + both displacement radii + clearance, every pair of moving points remains separated throughout the box (triangle inequality). KD-tree sphere broad phase, per-visit/near-pair/CSR-entry budgets, original actual separating-axis narrow phase. Body-contact rows <=3 entries, self-contact <=6. Projection uses bounded Dykstra iterations for trust/Cartesian box and actual sparse halfspaces; final feasibility and original energy Armijo authoritative, not a certified exact projection. Sparse bounded least-squares reaction on active original rows and Cartesian bounds; obstacle support work reaction retained, not physical pressure. Each trial independently swept-rechecked before reopening axes at endpoint. Finite initializer is restricted to the actual trust box, sparse rows compiled without dense materialization; initializer transition independently swept-rechecked before original thermal/mechanical residual. Original dense path retained. Existing closed-oriented winding check now uses one representative per actual connected cloth component AFTER whole-face body separation (winding locally constant off closed surface); no source injectivity theorem. Actual sewn pairs produce adjacency quotient ONLY for contact, not mechanical/thermal merging; same incidence in history sweep. Incident and seam-adjacent face interactions excluded from positive-clearance model, NOT a general self-contact/fold theorem. No arbitrary user exclusion at coupled/trajectory entry; actual assembly owns pairs. Lagged friction still requires independent supplied normal loads/history.
- Coupled surface_policy backend="trust", trust_radius_m explicit (425a7465); original history trajectory source order and actual seam adjacency (22d92e82). Fixed radius per solve, per-step backtracking and axis reopening. Bounded projection/near-pair refusal remains candidate failure, not infeasibility proof for unrestricted physical problem. No full C-IPC equivalence, exact-real CCD or evolving friction state.
- Strict grain policy (fcdedb83, db651d5a, e48a6ff6): actual per-face selected constitutive grain_angle_rad in chart coordinates. If explicit sheet_warp_angle_rad and grain_tolerance_rad supplied, each allowed rotation must map ALL chart face warp axes to same sheet axis modulo pi within tolerance. Nesting consumes only admitted rotations, refuses no allowed rotation. No inferred uniform sheet compatibility for spatially varying material. Legacy unvalidated path retained when policy omitted, strict exporter omits unvalidated grain marks. No calibration or directional nap assumption.
- Selected export (05adb438, 8e655d07, 036a7130, 370a14aa, f202c9ef, 6fc22b65): original FullSuitPattern and actual selected strict layout, no reflatten/renest/recompute allowances. Proper retained rigid transform, actual base/cut containment and sheet coverage, overlap, seam marks and notch endpoint verification; declared grain line clipped to actual chart interior. Canonical Cartesian mm, SVG y=height-y so no physical reflection versus DXF; exact decimal roundtrip to declared numerical tolerance, DXF R2010 INSUNITS=4 and readback audit via ezdxf. CUT/BASE/SEW/NOTCH/GRAIN separate layers; no decorative machine geometry. Manifest records source chart and seam IDs, original paired notch parameters, affine, widths and grain policy, file hashes. If actual assembled physics supplied, verify source/face incidence, seam links or ideal weld (including same-chart slit), original history roster when present, actual per-chart geometry and temperature readback, serialize all original XYZ/thermal states to assembly.npz without pickle; bitwise array reopening. Output staged and directory renamed after verification, refuse existing target; not a crash-durable transaction under concurrent writers. Public export_selected_pattern uses actual report; original SVG export accepts strict_layout. Legacy PDF/DXF path not replaced, legacy guessed grain/offset fallback not production authority. DXF optional manufacturing extra and test dependency declared. No machine feed/kerf, printing, physical tolerances, garment fit certification.
- DASHI existing SeaMeInItSweptSeparationExact (29c36498): boxSquaredRadius, cancelTrustPrefix, trustGap actual Nat numerator lemmas. Existing sweptGap remains controlling. Real triangle proof by convexity and triangle inequality; not a proof of floating KD-tree predicates or body topology. No Agda installed.

Executed 34/34 isolated regressions in 3.09 s (previous 28 plus four trust-contact and two selected-export). Exact Git blob matches: trust_contact 96643729fd28eb90454ca9707ecd67f5d8279744, surface_contact e0480a2fa834489857054bdd7dfd498e6158975d, pattern_model ffbcac6d6008d396f1f6b47e33eac7993cf9a3e9, selected_export 7fded618377252160ed09707521204503f99ab74, cut_realization 72863fb164faf3fb837f24d85a8ed33c91001df4, nesting 27f51771a0f2ca1714f0d97d66121e63232a0a60, test_trust_contact 48f9abfaecc8ddfbda06b034fd5f785bfbe18422, test_selected_export e872d6d42221ec86237198cec1fff85899bb5674. Matched trimmed FNV32: separator_design blob f9dbe0bcc42ab403cc72be52f71f8a241632fb5a, coupled 9142/fe155cc4, physical_factors 4887/bd6fa3cc; history_physics blob 862ca356c65facafe3ee6099511df6c9b580b883 evaluator 7381/f255efbf. Other dependency excerpts as earlier. Actual public FullSuitPartitioner and installed full package not executed; fixture invokes original history_evaluator, actual cut materializer and selected exporter, builds FullSuitPattern directly, not full native-to-selection CLI.

Controls: one of 1000 obstacle faces retained; 3 x 9 cage with 3 nnz; pair and entry budget guards; original fixed vertical axis [0,0,1] reopened to [0.80178373,0.26726124,0.53452248] after lateral translation 1.2 m, then descent 0.4 m passed swept path, direct tunnelling refused. 0.1 m clearance, 3 x 2 N reactions and opposite -6 N body reaction, zero measured complementarity. Closed interior component refused. Actual 4->6 cut nodes survive explicit seam adjacency and coupled finite initializer; separate nonincident duplicate-contact refusal. Fabrication history fixture uses actual 9-source-node, 8-face, 12-assembly-node compliant cut, 3 stitch links, ordinals 0/3 with weights 1/0, both force residuals 8.673617379884035e-18 N, z=.05 m contact clearance. Declared warp along sheet Y forces 90/270 rotations; actual selected rotation 90 for each panel, 300 x 247 mm sheet, 12/4 mm seam/opening widths, paired notch source parameter. 10 SVG/DXF primitives with identical coordinates after inverse SVG Y map, explicit physical units, all reopened to 1e-7 mm tolerance; two original 3D/temperature histories exact NPZ readback. Altered chart geometry and SVG units refused. Existing target refusal; no-grain route emits no inferred mark. Synthetic numeric and file evidence only; no real body/machine run.

Remaining terminal cut (coarse whole-first): G1-G3 actual personal capture/registration, multi-chart partial material mapping and sparse overlay; G4-G5 real native admitted ROM trajectories and calibrated independent demand/material/boundary producers. G6 sparse contact broad phase and local switching paid; remaining incident-feature CCD, scalable consistent shell/contact tangent and stronger same-outer-objective continuous bounds, real full-body profiling. G7 grain-admitted strict layout paid for declared uniform sheet; actual BT369/back-end candidate comparison, allowance/stitch footprint in source geometry, machine-specific material/process inverse. G8 actual incident-face/seam fold collision and complete stick/slip/open history, transient thermal and calibration. G9 selected SVG/DXF and assembly serialization/readback paid on synthetic fixture; actual public native-to-pattern-to-export route, full-package/real-asset acceptance and physical machine/wear/fit/thermal/fatigue/cost. Prioritize actual bounded installed-package and asset execution, not another receipt or conditional inverse. No CI, merge, SLR dependency or physical acceptance.

## 2026-12-08 — public native-to-production run convergence and sparse common refinement

Recovered #77 19603ae0, #1578 80332e7a, existing body lineage and sampler docs, original BodyCarrier V2 builder/consumer/loader, exact native archive writer, and all five FullSuitPartitioner public selection methods. No replacement geometry/receipt architecture. Existing RemeshWorkExact work dual is sufficient; do not add another generic inverse.

- Sparse common refinement b78c8d75: original same-chart P1 overlay, STRtree broad phase and actual GEOS positive-area polygon intersection, same degree-two quadrature, bidirectional union/face-level coverage and nonnegative barycentric checks. Dense comparator retained. Assemble Ms, Mt, C in sparse CSC; cached LU, actual mass-solve residual and constant reproduction checks; same transfer P=Mt^-1 C and exact-in-model work dual P^T=C^T Mt^-T. Source/target mass SPD in exact finite geometry by integral of squared P1 function with positive-area total face coverage. Sparse solve is numerical, not a certified exact inverse. Budget is actual visited candidate pairs in sparse mode and full pairs in dense mode; max_nodes retained; sparse LU fill and overlay intersections still bounded by explicit policy, no worst-case linear claim. Actual mesh correspondence/registration not inferred from same chart coverage.
- Native acceptance b875ba1a/a01a5e75/c4f42c8d/801b230b: actual public FullSuitPartitioner.partition_from_native_history -> original PDA -> independent cloth -> physical whole-design -> selected export. Trusted local build_case(work_dir) factory, explicit scope, no implicit calibration. 90s default child-process deadline, process-group kill on Linux, last atomic phase checkpoint and log, no output overwrite. Complete only after selected original roster, convergence and SVG/DXF/assembly readback. No mid-solver resume; checkpoint only phase-level. Personal scope requires original authorized final-export NPZ + BodyCarrier V2 receipt, actual original decide_body_authorization and can_consume_body_receipt_v2. Compare receipt-bound file bytes and native neutral ordered vertices/faces; recheck hashes before/after export. Critical remaining native-to-authorized remesh weld: the existing sampler's native neutral geometry is not necessarily identical to the repaired body. Existing nearest-neighbour seam-proxy remap does not establish a physical trajectory or material correspondence. Direct route deliberately refuses mismatch. Actual registered map and bounded pose readback needed, not template substitution. See docs/native_acceptance.md (16998251) for real sampler command and explicit case producer contract.
- Public integration fixture d85e3322/8ddcafcf: native source four ordinals, independent target cloth carrier, sparse overlay, original PDA native rejection 1 and downstream rejection 2, two material designs and two cut candidates, moving contact backend, sparse membrane, strict grain/process and actual selected SVG/DXF/assembly export. Actual selected material a and uncut chart, 3 face atlas entries, score 0.015254876589012357 J-equivalent, max force residual 7.606668290215113e-8 N, max heat residual 2.2737367544323206e-13 W, ordinals 0/3 and weights 1/0. Bounded subprocess complete and timeout 124 on stalled producer, no overwrite, missing personal authority refuses. Fixture is synthetic, never personal calibration.
- Executed isolated suite 40 passed, 1 deselected in 10.45 s; exact overlay blob ac4c704973da81f93e07be7892c7839818781d03, native_acceptance c3fcd96e9cf757c92e1c159506a0b6bab37105f4, test_sparse_common_refinement 3d4189a15b7436d3b2137ffdca8f41fff23596e9, test_public_native_acceptance 142ec970b128cd73fd84eed14b5450cda39dc6a3, material_atlas ca42702cc680366d9d1c3717692a6d0d41e2a864, body_history_source 2b2de05fbdf89c926f8d4bb695af4372f054bc15. Five actual public selection methods extracted from FullSuitPartitioner blob 60912bb842f7b46fa7502b9171adacb904c1f4db, trimmed 18080 chars FNV32 be86799; old named-region constructor dependencies omitted in isolated namespace, explicit chart geometry so LSCM not exercised. Other prior dependency excerpts as previous tranche. Full original BodyCarrier builder/loader test written, deselected because those old dependencies not reconstructed. Full checkout attempted with git ls-remote, DNS could not resolve github.com, installed smplx absent, no actual authorized asset locally. No claim of installed package, actual SMPL-X run, or Agda kernel acceptance.
- Large overlay fixture 625/676 nodes, 1152/1250 faces, visited 9216/1440000 Cartesian pairs (156.25x fewer pair visits), Ms/Mt/C nonzeros 4177/4526/8462, affine max 4.440892098500626e-15, overlay envelope max 8.881784197001252e-16, integrated load conservation and adjoint identity. Sparse-vs-dense comparison on different 16/25-node triangulations, same matrices/transfers/error envelope and work, explicit budget refusal. No measured speedup claim relative to unrun large dense comparator.
- Remaining genuine terminal cut: original authorized body/rig and actual native asset, registered native-to-final body trajectory and partial anatomical charts if different topology, actual calibrated demand/load/material/process producers. G6 sparse overlay and public finite selection integration now paid in synthetic isolated namespace; full package, actual full-body scale, consistent nonlinear shell tangent, continuous same-objective bounds remain. G7 real BT369/back-end comparison, physical allowance footprint, textile inverse; G8 incident-face/seam folds, evolving stick/slip and transient thermal; G9 public synthetic native-to-production route executed, installed-package and actual source-asset run, real physical fit/wear/thermal/cost remain. No CI, merge, new SLR dependency or fabricated physical authority. Next: real authorized native/repaired material map producer and actual bounded checkout execution, not another generic optimizer.

## 2026-12-08 — registered native-to-authorized body and product-level convergence

Recovery: #77 b455a4aa, #1578 7ab30bf3; original material geometry/frame/reopening, BodyClothMap moving normal differential/work adjoint, sparse common refinement, strict cut materialization/planar referee, BodyCarrier V2 and three_result_product_contract.md. No new general inverse, nearest-neighbour physical authority or template normalization.

- RegisteredBodyTransport / RegisteredBodyAtlas (386e4e17, 46432128, 09b191d8, 8e9a5b47). Caller declares common material chart coordinates/provenance. Validate each source/target disk by existing cut materialization and strict planar embedding, same chart coverage and actual sparse overlay. Locate target UV in native chart triangles, recover barycentric source stencil, express physical reference residual in actual tangent/normal frame; retain authorized target geometry, not template substitution. Every overlay vertex checked for reference offset; every original pose reopened with existing moving-anchor model, checked for target stretch and whole posed overlay distance. On a convex overlay polygon, difference of two P1 interpolants is affine, norm is convex, hence its maximum bounded by max at polygon vertices. Numerical tolerances, not exact-real certified predicates or empirical anatomical correctness. max_pose_offset_m defaults to explicit reference bound unless supplied separately. Closed body decomposed into strict embedded patches; actual ordered source and target face partition covers both carriers once. Glue shared target vertices by global native barycentric coefficient stencils (1e-12 numerical coefficient tolerance), then compare actual posed values and proxy values; retain one canonical occurrence, never average disagreement; recheck actual glued geometry against all patch bounds. Global stretch checked after assembly. Full target/source coverage required; partial/unmatched anatomy and automatic actual acquisition remain unpaid. Atlas checks finite histories, not continuous nonlinear moving-normal path or global self-injectivity.
- Original native aggregation/public selector/runner (2be2bf62,d0e6b3c6,0ce24f43,c696216f,9b517eba,ab4577e6,aeb64ade): optional registered_transport selects actual authorized target geometry and basis, reopens every original sampler-admitted pose before independent target demand and PDA. Native ordinal and original rejection roster unchanged; failed registration refuses, does not drop a movement. P1 proxy on target remains a kinematic proxy, never load/pressure. Exact target ordered geometry must match original BodyCarrier V2 authorized final file in personal worker; source archive provenance body_file_sha256 must match that file; old archives require reacquisition. Direct same-geometry branch retained. Actual selected registration lineage verified in export and retained manifest/checkpoint (2e6e2465). Native-only acquisition (71243ab8) avoids legacy target preflight only when no target outputs are consumed; requires archive path, error mapping mode, no nearest map; returns before remapped seam cost/coefficient outputs. Source-written only, real sampler/SMPL-X not executed. Case docs 9a50f0dc.
- Executed isolated suite 44 passed, 1 deselected in 12.02s. Four new registered tests: closed tetrahedron with 4 native -> 5 target nodes, 4 -> 6 faces across four explicit charts, exact affine movement reopening to 1e-12 and scalar reproduction; missing patch and mismatched shared material stencil refuse. Opposite diagonal triangulations same four nodal positions but raised one corner by .2m create .1m center discrepancy, so .01m posed overlay bound refuses despite exact nodal readback. Public registration from 3 native nodes -> 4 target nodes (target +.02m offset) -> independent 4-node cloth, actual demand/PDA sees registered pose heights .02/.22/.32m; retains native and PDA refusals 1/2, admits 0/3 with weights 1/0; selected design a, verified SVG/DXF/assembly and registration manifest. Registered bounded worker complete with same objective 0.015254876589012357 J-equivalent, force 7.606668290215113e-8 N, heat 2.2737367544323206e-13 W; checkpoint and selected manifest lineage agree. Exact source blobs registered_body_transport b753b98e68f2ee56eec5b147d9e068b222b6379a, native_history 7ad07a0404cd9f8f6b2474bd2152b5db7a73254c, native_acceptance ab5a221b22b95ec0d6a55636dcadbff089942668, selected_export 2ccd170c330e5759b23321879cf9eae902f39d01, test_registered_body_transport ddff317420e97ee5a19a9248ea327df1d9df983b. Public selection excerpt 18225 chars FNV32 04d7f036 from blob 37ab2c5521558f9e1c8469bd7733bda14de309ee. Existing legacy constructor imports omitted in reconstructed namespace, original full BodyCarrier dependency test deselected. No actual body asset, no installed full package, no real sampler execution. DASHI original RemeshWorkExact b550fbb9 adds normalized interpolation cap and concrete opposite-diagonal center loss; no kernel execution.

### Big picture / controlling product milestones (not another architecture)

The product has three persistent independent mathematical objects: personal body hyperfabric, personalized ROM/demand hyperfabric and emergent garment/realization hyperfabric. Changing fabric or cut must not redefine the person; changing task must not redefine their baseline. Typed contact, material correspondence, B0 coefficient and residual consumers link them, not literal cloth hyperfabric. Existing synthetic public route now demonstrates finite computational closure from native history (including registered remesh) to independently reopened physical fabrication geometry. It is not a product-ready full-body or clinically protective system.

P0-A first real body: accepted original image/scan capture and rig, actual registered charts, faithful observed anatomy and explicit partial/unobserved regions; original goblin/low-confidence and illegal ROM gates remain. Native archive-only acquisition, actual chart map and consumer-specific uncertainties, original real L0/L1/L2 plus L3 convergence (no universal completeness). Do not use the synthetic calibration or nearest-neighbour target costs as pressure.

P0-B first physically credible garment: independently measured/calibrated demand, fabric directional stiffness/stretch, seam/thermal properties and boundary conditions; bounded public full-package execution on actual authorized asset. Real BT369/chart candidates, physical stitch/allowance footprint, incident/seam-fold collision and evolving friction/transient heat where required. Compare at least one manufacturable conventional fabric against legacy baseline and actual fit/motion; report candidate budget, error, run time, material area and actual hardware cost. Optimize full garment not fixed seam count. First minimal garment need not solve advanced Jacquard or rigid modules. Geometry and garment constraints must not exclude actual body merely for convenience.

P0-C fabrication and repeatability: selected cutter-ready SVG/DXF and 3D assembly path already numerically exercised; install/run actual branch, verify physical print/cut scale and seam ease/marks, sew test sample, repeat fit/ROM/contact/thermal and durability measurements, revise model on measured residuals; costed BOM and fabrication labour/waste. A benign basic undergarment is the first proof of product, not specialist PPE or therapeutic device. Home sewing-first where accessible; industrial and spatial knit/weave follow as process alternatives, not forced prerequisites. Advanced jacquard density/feed tension/relaxed pitch and spatial stiffness fields distinct from knit topology; capability must be demonstrated by actual machine/material calibration. Heating/cooling, orthotics/footwear, rigid/protective modules, controller/power, repair and lifecycle acceptance require their own material/safety proofs and physical tests. Humanitarian USD<100 target is aspirational BOM+manufacture+distribution at scale, not achieved or estimated from synthetic objective J-equivalent.

Critical path now real source acquisition + registered body + calibrated demand/material + first actual whole-garment manufacturing/wear comparison. Sparse/finite algorithmic and export infrastructure is adequate for a bounded proof-of-concept attempt, but continuous global optimality, full-body runtime, real safety, unit economics and module integration are unproven. Prioritize actual checkout/asset acceptance and a minimal sewn specimen before more elaborate solver variants; retain unresolved constraints as explicit refusals rather than claim completion. No CI, merge or SLR dependency.

## 2026-12-08 — measured material inverse and first physical specimen

Recovered original joint_metric, separator_design, physical ROM closure, native acceptance and actual chart-law callback. Existing normalized fabric compliance profiles remain seam preferences, not measured N/m coefficients. Original fit_from_scan constructs a scaled sphere in create_parametric_mesh despite SMPL-X naming; do not use this ICP helper as anatomical capture truth. Real capture and registration remain open.

Actual implementation: material_calibration.py uses linear differences of four positive-definite MembraneLaw perturbations and original metric_response internal force, scattered over actual coupon triangles and aggregated by declared measured clamp-force channels. Weighted SVD gives the four constant Green-strain coefficients; full rank and conditioning required. With D=diag(1/error) A exact and true constant law explaining training within error, |theta_hat-theta| <= |D^+|1. Entire coefficient box must be positive definite, all training and independent holdout residuals within declared errors, holdout and solved histories inside training strain convex hull (no extrapolation guard, not uniform empirical validation). Actual arrays hash bound. Thermal fit uses original thermal_face_matrix at unit sheet conductance; intersect signed scalar heat-channel intervals, require positive finite identifiable interval, independent informative holdout and temperature support; no convection, storage, through-thickness or contact thermal claim. Public selector checks actual selected coefficients and every history including zero weight; matching material lot when both fits supplied. Actual selected sheet coefficients retained in thermal readback. Manifest and checkpoint retain both calibration records. Synthetic scope is refused when provided to personal acceptance; trusted code and scope labels are not authentication. Uncalibrated legacy diagnostic cases remain possible. Conditional material intervals not propagated through nonlinear equilibrium; physical parameter identification requires actual experimental data, not synthetic holdout.

Commits: 38d89d17 membrane inverse; 4f910b1f selection integration; 87ab8f6b array digest; 4bce46c4 actual callback signature; c8399ba0 thermal inverse; 67c9e25b joint gate; e38c9282 thermal readback; b58e79f5 manifest; 3571e773 checkpoint; 53d6913a joint tests. Protocol docs/material_coupon_calibration.md df973ce1. Prior art Wang/Ramamoorthi/O'Brien, Data-Driven Elastic Models for Cloth: Modeling and Measurement (2011), DOI 10.1145/1964921.1964966; JMD/SMII existing operator integration and bounded inverse distinct from their piecewise linear model.

Executed isolated suite 49 passed, 1 deselected, 12.31 s. Five calibration tests: synthetic known coefficients 120,80,30,20 N/m recovered to roundoff, conditional radii 0.1783997720,0.1907624459,0.1563072235,0.1813168332 N/m at .001 N channel errors, condition 1.6167817000, max training residual 1.4433e-15 N and holdout 1.6653e-16 N. Synthetic thermal known .3 W/K recovered, interval [.2999666666667,.3000333333333] W/K, zero holdout residual. Noisy enclosure, rank, independence, inconsistent holdout, positivity and thermal identifiability negative controls. Both fitted operators consumed in public native-to-pattern-to-export fixture. Source blob hashes matched for calibration c62b222e2d3248039367ebe4a9b30b5f6d82930d, tests 571aae933288cc496d444e27b21b4eca59192b9b, selected export 50387361fc519ee8ee0f986f1d5debcbada026b0 and worker 366b4da760ac563937e0613ae1feee258e885b47; other public methods and separator in source-reconstructed namespace. No installed-package/full original dependency run, real body acquisition, physical coupon test, fabrication, CI, Agda execution or SLR dependency. Existing BodyCarrier full dependency test still deselected.

Remaining P0 critical path: actual authorized body/rig and registration, original movement/demand and independent boundary source, physical coupon observations/fixture calibration, seam/stitch/contact characterization, real whole-body solve and actual competing topology/material run, fabricated passive garment and original assembly/wear-fit/physical ROM evidence. No further generic calibration receipts. The interval fits remove a numerical producer gap, not the need to measure physical materials. No claim of medical, thermal safety or production cost readiness.

## 2026-12-08 — observed body residual and measured seam line

Recovered original material_geometry, registered_body_transport, BodyCarrier V2, actual stitch/thermal link operators and sparse membrane metric. Legacy fit_from_scan constructs scaled sphere and performs rigid ICP, not body shape fitting; legacy output now explicitly diagnostic (95da554e) and numpy beta ambiguity fixed, backwards compatibility retained. No claim of actual SMPL-X execution or automatic anatomical correspondence.

- addressed_scan.py 9bc9ca72: actual explicit source face/barycentric scan addresses, independent held-out capture IDs, measured points and distance error, weighted sparse LSQR with displacement ridge and edge-difference regularization. Only vertices in measurement support may move; unobserved vertices stay prior. Held-out support and actual measurement residuals checked, bounded displacement/stretch/local orientation relative to calibrated frame. Interpolation support is NOT individual observability; regularized candidate not posterior uncertainty, global injectivity, rig or authorization. Caller must supply actual calibrated frame and anatomical addresses; independence is trusted evidence. Original final BodyCarrier gate remains authoritative.
- OrderedBodyTransport 5534ea45/7f038959/bb07bbdf: explicit same ordered material incidence, retain deterministic incident native face, one-hot barycentric address and actual tangent/normal residual, reuse BodyClothMap. Same topology means P1 difference affine on each shared face, maximum norm bounded by maximum nodal difference. Actual reference/pose stretch and offset checked; no inference of material identity from vertex count. Independent observed morphology preserved; unobserved prior remains unvalidated. Different topology still requires explicit RegisteredBodyAtlas. Native receiver and authorized target check consume ordered transport.
- seam_calibration.py a0f154ce: constant zero-gap isotropic seam line law, F=k_line L g, Q=h_line L deltaT; training interval intersection with positive finite coefficients, independent informative holdout, gap/temperature jump range. Actual evidence hashes and declared material lot/seam process. k_line N/m², h_line W/(m K). Compile mean paired rest edge length to half per actual endpoint pair, accumulating repeated links; identical shared endpoint has zero jump and no separate spring. Original StitchSprings and seam heat operator consume length-scaled nodal coefficients (09ca5ccf); actual history evaluator checks maximum observed gap/jump every history including zero weight (93a1f8dc). Selector binds sewing process and any supplied mechanical/thermal lot (0684e8ec). Personal worker refuses synthetic seam fit (156744c9); selected manifest retains calibration (457ee982). Legacy explicit per-node coefficients remain a separate policy. Uniform gap/jump gives subdivision invariance by existing splitLoadConservation in RemeshWorkExact; nonuniform gap/jump uses lumped endpoint quadrature, not exact consistent line integration. On one linear segment the normalized lumped squared jump minus exact integral is ||a-b||²/6. No strength, fatigue, chafe, hysteresis, anisotropic or stick/slip claim. No parameter uncertainty propagation.
- Stiff seam test exceeded initial 20s tool timeout because original GN metric omitted stitch tangent. Actual PSD Hessian H_stitch=(B^T diag(k_i) B) tensor I_3 using real pair incidence added to damped sparse membrane metric (504a3383/47308a42). Original complete force, energy, Armijo and physical gates unchanged. Not full nonlinear shell/contact tangent or global convergence theorem.

Execution: 52 passed, 1 deselected, 12.23s in isolated namespace; new exact test_scan_seam_calibration.py blob 3542fe8b7fd27132f8162ac18c8da605679e3a54, three tests passed .29s after tangent correction. Synthetic addressed scan .02m displacement on 3 vertices, fourth prior unchanged, actual held-out residual <1e-9m and translation readback, contradictory holdout and changed material incidence refused. Synthetic seam coefficients 2000 N/m² interval [1999,2001], .5 W/(m K) interval [.499,.501]; inconsistent independent holdout refused; actual 1m cut seam with 2/3/5 paired nodes: sum length 1m, constant .01m gap yields .1J and zero net internal force, summed conductance .5W/K. Actual coupled compliant history retains six assembly nodes, ordinals 0/1 with weights 1/0, original force <=1e-7N and thermal residual <=1e-8W. Exact blobs addressed_scan 70b64b4997d80c1ccb2984f628102f4039d2ff45, seam_calibration 87097352116b72897008d99c871b1195d919b3a0, registered_body_transport 036c74c0b8ea12911d7894be3d3b00bd5c833d52, native_history 52a26710a52aad82acad0da643cc386d26fb628d, native_acceptance f33c8f397fc2d443f4ed44b412cf521d30478328, selected_export 4217449f4850c48e8efa2aabc6205bab03d9f1a4, sparse_membrane 5df777b8f6f9b77f5f968fa4a6e7c7e468cb9a73, membrane_equilibrium eddf0a5dfef9ab3dd309fc850bba72dd8d83bcc2. Matched actual method excerpts: coupled 9746/d8a8cf5a from 887f945c43cfed4771f8e4f14af7a8b0e9b5904c; history evaluator 7737/3f1341cd from 4b247ea35199270a0e33652d90a54a33fe6efdc1; public selection 20849/4f497485 from b841337ced90b99ce83b8d44d36acbfc214a3394. The new seam test exercises actual history evaluator, not a new full public seam-calibrated export test. Prior public tests rerun. No full installed-package/actual real acquisition/physical coupon/actual fabrication; original BodyCarrier dependency test deselected; legacy sphere helper source change unexecuted. No Agda kernel/CI/new SLR dependency.

First specimen measurement protocol expanded in docs/material_coupon_calibration.md aaa4e0af. Critical path actual calibrated scan material addresses, original body authorization/rig and real ROM, actual independent demand/boundary/coupon data, physical garment solve and wear comparison. Do not use synthetic geometry or coefficients to fill missing source data. Existing physical closure owners remain. Remaining solver-specific gaps incident/seam fold contact, full shell tangent, time-dependent heat and friction, actual full-body benchmarks and topology/footprint comparison. No physical or clinical promotion.

## 2026-12-08 — consistent nonuniform seam, face loads, chronological storage

Recovered actual calibrated seam line, sparse stitch metric, original split-load partition, Schur thermal solver and selected assembly exporter. ConsistentSeam (a02385f1,1c44ca97) uses two-point Gauss quadrature of actual paired P1 edge jump. With oriented endpoint jumps a,b, E=k L (||a||²+a·b+||b||²)/6. Exact in the declared linear-jump model, invariant under exact subdivision; not a new seam constitutive law. Same sparse signed jump J supplies energy, force, PSD tangent and thermal matrix. Optional seam_quadrature="consistent", original lumped default retained. Actual mechanical metric incorporates the consistent term (44900b6f); original coupled solver adds seam thermal operator (06fb8011). No consistent transient finite-initializer factors yet; explicitly refuses their combined use, never drops them. No general maximum principle for consistent seam matrix, nonlinear friction, contact transfer, seam failure or fatigue proof.

Consistent face load operator integrates actual reference P1 density via A/12*(I+ones), accepts original cloth ordered face-corner traction N/m² and heat W/m², scatters directly to actual cut-side assembly. Original lumped loads separately distributed and added; no double counting assumed. These are explicit reference-area dead loads, not pressure inference or follower loads. Original history binder retains optional arrays, actual evaluator checks face coverage and integrates (909c3fb2). Virtual work and integrated loads conserved in finite model.

Explicit chronological thermal_history requires positive integrated source capacities, initial absolute temperature, exact admitted history key sequence and positive physical dt for every step. No implicit time from movement ordinal. Source capacity partition uses existing reference-area conservation, initial temp copied to split nodes, all candidates start same state; subsequent actual split-node temperature is retained. Backward Euler adds diagonal C/dt and predecessor RHS to original dense/sparse Schur. Thermal anchors still required; physical storage fixed, no capacity inference or calibration. Same-state coupled residual remains controlling; not continuous temporal accuracy or peak proof. Retains actual capacities/predecessor/durations/storage (bfdf6d84), actual loads and seam scope (6cee5f57), verified NPZ export and manifest (b0d6b9d6). Export checks chronological predecessor equality and storage readback, refuses tampering. Protocol docs/material_coupon_calibration.md dc71c112.

Actual isolated execution 57 passed, 1 deselected, 13.59s; five new controls. Exact blobs matched consistent_physics 27636e82ba3d7843b6bbc471831f921ad44005f8, sparse_membrane 266e50d48f9e801e108153bc91bc810f0cf55af8, selected_export 5a7248171087aad25927ba6f6b44a7819cd9736d, test_consistent_physics d8174fcefbd5f18ae70ef165a68849c9f1c5deb0. Other original functions patched in reconstructed namespace, not complete installed package. One metre seam with linear 0->.01m gap and 0->10K jump retains energy 1/30 J and integrated squared thermal jump 100/3 K²m at 2/3/5 paired nodes, force sum zero and tangent readback. Triangle area 1m², P1 traction corners 1/3/5 N/m² -> total 3N and exact work check. Dense/sparse implicit step match; storage equals heat plus fixed reactions. Two original histories on 6-node compliant assembly with face loads, .5s steps, zero-weight second movement and missing-roster refusal. Full public source-matched selection fixture 6 source nodes -> 8 assembly nodes, two rectangular charts, actual cut (1,4), material a, score .1017700179115721 J-equivalent, force residual 5.5194621763663505e-8N, max T 300.0018166069326 then 300.0031356411507 K. Actual SVG/DXF/NPZ manifest and predecessor-tampering refusal. Exported .002N, .04W, 12J/K each history, ordinals 0/3 weights 1/0. Initial forced triangle-fan cut (0,3),(1,3) solved physical residual but refused strict manufacturing allowance union coverage; unresolved numerical/geometric manufacturing gate, not weakened. No general cut-family feasibility or full-body scaling claim. Existing BodyCarrier dependency test deselected. Real capture/registration, measured material/line/heat capacity and boundary sources, actual garment fabrication and wearer validation remain unexecuted. No CI, merge, Agda execution or new SLR dependency.

Next critical cut: actual source acquisition and real specimen, incident/seam-fold collision, evolving contact/friction, heat capacity and environmental/contact boundary calibration, strict allowance robustness, BT369/backend comparison and full-body runtime. Do not treat synthetic thermal history as physiological validation.

## 2026-12-09 — incident-face sweep, bounded allowance recovery, complete finite physical factors

Recovered original moving trust cage, swept mesh clearance, actual seam quotient, calibrated consistent seam and transient storage factors, strict manufacturing allowance and selected export. No generic inverse or new physical authority.

- Incident contact (cf74d315,a398e2e7,1ff3eff3,178ff506,ab2d8a32,8691ebd1,e8604fb7,939f294f): explicit opt-in incident_guard=True on trust backend, requires self_contact. For shared vertex use a plane through common midpoint address; for shared edge e(t) use n(t)=e(t) cross (n0 cross e(t)) through first midpoint, so it also contains second midpoint. Nonshared corner gaps strictly positive in their own signed halfspaces; distinct sewn corner gaps nonnegative (no negative slack); exact coincident endpoints identically zero. Relative corner and edge coordinates affine in linear time, normal quadratic, gap cubic. Bernstein coefficients bound the complete interval; recursive subdivision and 4096 per-pair interval budget, cheap geometric witness then bounded small LP, original broad-phase pair/visit bounds. Refuse unsupported 3-shared-address duplicate, degenerate/unresolved or exhausted witness. No general exact-real CCD, finite-thickness or collision classification. Only common feature may meet the plane. Actual split sewn endpoints get zero-gap local sparse rows with equal/opposite forces from static witnessed separating normal; true shared nodes no artificial row. This is a conservative local plane cage reaction, not an exact nonlinear moving-plane contact derivative or calibrated pressure. Nonshared-interior sweep independently checked on each accepted step; no stick/slip/open evolution. Actual declared trajectory sweep cannot weaken requested incident_guard (5b9a81d6); selected manifest retains scope (a31f0013). Legacy nonincident-only mode retained. Zero-load guarded fan passed; loaded fan with guard but without split-endpoint reaction rows exceeded a 20s tool deadline. Adding actual rows recovered bounded loaded public solve with membrane_steps=40 and max_coupling_steps=3.
- Allowance (780abf20,6f77f5ab,e68aca41): reproduced previous triangle-fan failure: single valid no-hole Polygon union, one strip covers predicate false, difference area zero; bounded outward construction only after original valid disk topology, if strict covers fails. Default padding 1e-8 mm, explicit zero disables, capped 1e-4 mm. Require actual expanded valid single disk, covers original union AND every generating part; refuse otherwise. No buffer(0), largest-component selection, lost sliver or hole admission in strict path. Actual new contour, area/nesting and notch readback retained, per-chart padding in export. Numerical GEOS construction, not physical process tolerance or general proof every arbitrary cut is manufacturable.
- Finite initializer (ad28c6f3): consistent seam contributes nonnegative local Gauss factors on actual row support, .5 k ell ||Jx||² + .5 scale h ell (JT)²; thermal predecessor contributes unary .5 scale C/dt (T-Told)². Constant thermal mode removed before seam row application. Existing current sparse cage factors and signed dead-load shift retained. Exact finite surrogate optimum only, actual swept readmission and same-state mechanical/thermal residual still authoritative. No claim of continuous/global physical objective optimum or all incident sweep constraints compiled into finite tables. Removed combination refusal; actual public loaded fan uses both.
- Executed final isolated suite 62 passed, 1 deselected, 17.95s; five new focused tests 5.55s. Static and rotating common edge, shared vertex and split seam opening admitted; fold overlap and between-endpoint collision refused, old exemption negative control; invalid boundary and strict coverage controls; finite factor sum matches actual seam and storage. Original fan cut (0,3),(1,3) now selected with actual material a, 4 source -> 7 independent assembly nodes, both original ordinals 0/3 weights 1/0, consistent seam, timed storage, incident guard and finite initializer together. Score 1.2059469995133936 J-equivalent, force residual 8.106473840634176e-8 N, heat residual 1.1368683772161603e-13 W each; 4 incident rows, active incident reaction multipliers 0, .180648626597941, 0, .10000000000000002 N. Both finite surrogate optima exact and initializer used. Actual chart padding 0 and 1e-8 mm. SVG/DXF/assembly/manifest verified. Exact local Git blob matches incident_contact bb693f7754b4377414f5f3b0ce560d0c36d9c5e5, trust_contact 3c2753d112e24b81054ef34815a622855ac87f36, surface_contact 8ef17873f18b036c73938ac41a8388575fc9b626, cut_realization 78e2db78dacda9b1b3548c1cee20d943b4fd6a5b, selected_export 3c20f3d1460d352a9cd6fe1a8a50040ed90fa9ca, test_incident_allowance 77a2fae5f32e961c4ef051dc7e386de3cc5f2e69. Matched function excerpts: solve_coupled_cut 10382/89da2865 and physical_nodal_factors 6293/4c8e367e from 64074f8350d9a8d8faa41fe0748749cbb09c4466; history_evaluator 10646/70ec000c from 3aa8eb8874b5834dc8fa1931032c548bd96f8625; strict_variable_allowance 3248/fa16c9b1 from 2250a24cfca2beee678c344315b50e09dda5ef7e. Protocol docs/material_coupon_calibration.md 732e6535. No full checkout/actual personal asset, original BodyCarrier dependency test still deselected, no Agda kernel or CI, no SLR dependency.

Remaining: actual body and registered acquisition, measured independent demand, material/heat capacity/seam/contact/environmental data, actual garment manufacture and wear comparison. Numerical next high-alpha: evolving stick/slip contact with actual predecessor and physical normal load, finite-thickness and remaining incident contact reaction model, continuous-time thermal accuracy, robust actual allowance footprints and real BT369/back-end comparison, full-body scale and continuous same-objective bounds. The formerly failing fan is paid as a bounded synthetic numerical case, not general manufacturing or physical acceptance.

## 2026-12-09 — chronological tangential return and actual cage reaction fixed point

Recovered original LaggedFriction, membrane equilibrium, sparse metric, finite factors, actual cut-side transfer, moving cage balance, original selected export and DASHI KineticSlipEvolutionExact (one signed scalar kinetic step, not full geometry). Prior art Laursen/Simo 1993, A continuum-based finite element formulation for the implicit solution of multibody, large deformation-frictional contact problems, DOI 10.1002/nme.1620362005. Standard Coulomb/return mapping not claimed novel; JMD/SMII integration is restricted finite quasi-static model.

- TangentialReturn (316ed1bb, ac69d13e, 12bf646d): fixed declared actual body face IDs, co-rotating orthonormal axes and origin, persistent local plastic anchor. For d=q-p, cap=mu*N, elastic radial projection onto radius cap/k, slip=d-elastic. Reduced potential .5*k||elastic||²+cap||slip||, force -k elastic mapped through tangent axes; PSD reduced tangent kI in stick, cap/r*(I-u u^T) in slip. At yield choose stick-side tangent. Membrane objective separates elastic stored from plastic dissipation, original true energy Armijo/residual kept (9e029ce9, sparse metric d58f14ed, coupled/finite 3498ecb0). Same actual unary reduced potential in finite initializer, no premature state updates. At initial engagement/re-engagement seed geometry supplies stress-free anchor; zero normal load resets state (unloaded possibly touching, not geometric opening assertion), unobserved onset/release work not accounted. Co-rotating frame not full deforming surface convected metric; no kinetic/impact, heat conversion, wear or full elastic energy balance across opening.
- Original history evaluator (49debce3, f6863d37): explicit friction_history policy roster matches ALL admitted original keys in order including zero weights. Body face IDs fixed ordered incidence, source stiffness/load distributed by existing reference-area partition, mu copied, actual split state retained. Prescribed loads checked against actual aligned body cage multipliers; aggregate unmatched per-node body reaction refuses beyond tolerance. Coupled mode updates actual assembly normal force guess by bounded relaxed fixed point (zero seed allowed), repeats same increment from SAME previous accepted plastic state and original thermal predecessor, never commits trial slip. Require actual normal load within tolerance and zero/nonzero active status agreement before final commit, plus original same-state force/thermal convergence. Nonconvergence or budget exhaustion refuses candidate, not an infeasibility theorem. Initial frictionless trial can refuse. No global convergence/uniqueness claim, arbitrary switching of body face/normal, self-contact friction, tangential body wrench transfer, finite thickness, measured coefficient or actual physical contact calibration. Normal cage reaction is numerical constraint force, not pressure. Existing memoryless lagged policy retained and incompatible with chronological mode. No claim of coupled continuous trajectory unless separately declared and swept verified.
- Selected export (8f8ff8bd,7ff55086): retain actual friction arrays, frames, body face IDs, before/after plastic anchors, actual normal loads, elastic energy, dissipated energy, force, mode and reaction iterations. Scope/history coverage consistency, recompute from actual solved operator and same-state cage reaction, check persistent predecessor for loaded-to-loaded states and original incidence. NPZ verified readback, manifest friction scope. Tampered predecessor refusal. No independent empirical verification by serialization.
- Focused tests (02ba5f72,0c11630f) actual return map stick at .005m -> .5N, slip at .03m ->1N, .005J stored/.02J dissipated, FD and finite unary, rigid frame rotation, reversal, unload and reset. Actual 3-node history states at moving node 1,2,0,1, loaded normal reactions 1N each, slip energy .002600510649410323J. Incorrect prescribed 1.1N refused. Coupled zero guesses recover same plastic states/forces to 1e-8 and two iterations per loaded step, one for unloaded; one-iteration budget refusal. Initial stiff upper tangent caused sliding residual 3.5881466198262046e-6N after 2x150 steps; exact slip tangent corrected. Public uncut four-node native fixture ordinals 0/3 weights 1/0; both loaded steps coupled zero seeds, two iterations each, actual SVG/DXF/NPZ manifest and tamper refusal. This dedicated friction fixture is uncut; not a new demonstration of simultaneous friction with consistent seam/incident guard on fan or full-body mesh.
- Final isolated run 65 passed, 1 deselected, 18.48s; source exact blobs friction_history ca4d6896a5de6021b346b19622d58e583afbdb93, sparse_membrane d58f14ed62f84554ea3b58544725a4ae6aa1c97e, membrane_equilibrium 694b6325366c48c4c1b07027eda313248fd7cf20, selected_export 26fabc32b102b3a94036ce285db3750b8a7ebfcb, test_friction_history 4ba15d44b4a27914f778f7d7787484ad9f85c874; actual coupled excerpt 10738/5c4d708b, finite factors 6617/a43c341d from e43a706d0b16e4c5e5007423609fdfbe57950b57; history evaluator 15207/a8f353fa from dc9ca2155051f36c9ad338586fcac4972efe4d57. Protocol docs/material_coupon_calibration.md 704b6900. Earlier 62 isolated tests rerun. Original full BodyCarrier dependency test deselected; reconstructed namespace not full installed checkout, actual body/coupon/garment absent, no Agda execution, CI or new SLR dependency.

Remaining critical path actual authorized capture/registered anatomy, measured physical material/friction/environment/demand/heat capacity and actual full garment manufacture, real BT369/competing cut and footprint comparison/full-body performance. Numerical next priority actual changing contact features, finite thickness, calibrated friction/normal and body wrench transport, stable coupled convergence and history accuracy. Do not replace current actual gates with a new generic inverse; actual acquisition and first real specimen dominate product readiness.

## 2026-12-09 — adjacent material contact and original BT369 same-objective comparison

Recovered original TangentialReturn, coupled normal reaction iteration, actual frame normal adjoint from shell_energy, original BT369PatternPolicy/build_bt369_pattern_partition and 18-policy grid, documented Afflec P0/P2 competition, cut materialization and actual public whole-domain selector. No replacement BT369 or generic inverse.

- friction_transport.py 70aa90e4/214637e6: declared loaded-to-loaded adjacent face transition, current old/new face frames on actual ordered body incidence. Common oriented edge unit u, old/new normal n,m, R=[u,m×u,m][u,n×u,n]^T. R fixes edge, maps old tangent plane isometrically into new, opposite unfolded nonshared corners required. Reopen old retained local plastic position in old current frame, rotate about actual shared edge and reexpress in new frame. Same-face case unchanged. For switched loaded nodes actual previous/current local projected position must be inside respective current triangles, and unfolded segment intersects shared edge interval. This is a discrete current-geometry material crossing witness, not continuous world-time contact onset/trajectory, deforming-surface convected metric, automatic face acquisition or multi-edge tracking. Unloaded/reengaged policy unchanged. Invalid face ID, nonadjacent/misoriented edge, singular frames and failed crossing refuse. Original body cage and same-state normal reaction gate remain.
- Exact frozen-anchor body-frame work adjoint: q=A^T(x-o), g=k elastic, e first unit edge, n normalized face normal, h=n×e, r=x-o. Frame derivative ge=g1*r+g2*(r×n), gn=g2*(e×r); reuse original _normal_adjoint and edge normalization derivative. Body force negative gradient at frozen local anchor, load and active face, including rotation moment due to cloth offset; numerical virtual work, net force and moment verified. Not derivative of transported anchor through body/history, total normal+friction wrench, or calibrated pressure. Original solver consumes per-history body_face_ids (single source array broadcasts; full history array explicit), no trial-state commit, actual split-node state retained (f0555f80,aadf4817,1616c383). Selected export reopens actual predecessor transport and body adjoint, checks retained moving cage body geometry/face incidence, retains body geometry and tangential reaction arrays (a585b7c2,c07e8dc2,a50b4ffb); altered plastic state and body force refused. Actual folded isometry test and two-step planar loaded face switch: three nodes 1N each, .4m relative motion, mu .05, k 100N/m, slip dissipation 0.059925J, both original admitted histories retained. Public fixed-face uncut friction export also checks net force/moment; no dedicated public face-switch or simultaneous sewn-friction/incident full-body benchmark yet.
- bt369_cut_comparison.py 23b4351a/16fd8db4: call actual original generator with explicit whole-source failure_field, source carrier SHA256, positive threshold, provenance and policy/node budget; default 18-policy grid, max_nodes default 4096 because existing longest chord frame is quadratic. Reopen original face adjacency and actual cut domain, compare face partition, require all disks and hard forbidden footprints. Deduplicate exact cut sets, not merely component hash, retain all policy aliases and topology refusals. Merge with original dual-forest candidate family; same public material, UV callback, physical history, manufacturing and score gates. Explicit comparison mode disables incumbent score pruning so both backend scores are measured. No new UV backend, special BT promotion, or claim of global optimality. Selected comparison report retained in manifest. Synthetic fan test uses artificial failure field [0,2,0] (not measured Afflec residual), all 18 BT policies collapse to one actual cut ((1,3),(2,3)); one forest baseline () due to max_candidates=1, two material candidates each. Forest best a 0.015254876589012357 J-equivalent, BT best a 1.5536814574110835 J-equivalent, all four physical scores measured; uncut wins. Both material b scores 1.0152548765890124 / 2.5536814574110833. Prohibited edge (1,3) refuses all 18 BT policies, wrong carrier hash refuses. No claim BT universally inferior: artificial failure field and deliberately restricted baseline. Actual original Afflec P0/P2 data and LSCM/xatlas competition remain outstanding.
- Execution: complete isolated suite 68 passed, 1 deselected in 22.98s, then final focused six tests 6 passed in 2.56s after manifest and body reaction tamper checks. Exact original BT369 generator blob 7283847ec0892dc32050857a8bdf3d30246660e5 recovered and executed locally, exact adapter eb162285b6a55109201225c71f2910c356fa079b, friction_transport c2a21f53b3ee1680acc43a816160781d87cb9792, friction_history f3de13ef3cf16cddc3e30644b6a63642cbb1a039, selected_export 43592e55f94fe77c4fe262456b7f86ac96e19a85, test_friction_transport a5e2c48f8b9ef79a43c3fb91c2be73e97542a276, test_bt369_cut_comparison 07a2e55c3dc083872ce438d34178a850a80cc56d, test_friction_history 787fdd5818e10d012f1aaddb8344053224c6cce3. Original history_evaluator excerpt 15897/515241df from fce4c07171fce1e7acee46c6d80a2eabc8e18694; original public selection method excerpt 21596/b81e2f2a from bc12083adfb3d1d843860866f1d7a61067460b5d. Full installed package not executed, original BodyCarrier dependency test still deselected, GitHub checkout DNS failure reproduced, original real assets unavailable. No real body, coupons or fabricated garment, no Agda kernel/CI/SLR dependency.
- Remaining P0: actual automatic anatomical and contact address acquisition, multi-edge and deforming-surface contact, total normal/tangent work with actual calibrated contact and finite thickness, actual independent loads/material/thermal environmental measurements and body authorization, combined sewn-friction/incident and full-body benchmarks, actual original Afflec BT369/LSCM/xatlas vs dual-forest physical comparison, first manufactured specimen and wear residual. Current exact generator comparison pays infrastructure and finite synthetic execution, not real asset or product acceptance.

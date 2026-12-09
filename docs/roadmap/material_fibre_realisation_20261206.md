# Material-fibre and morphology realization — 2026-12-06

**Controlling product specification:** [Three-result product contract](three_result_product_contract.md). It reconciles the original design archives with the three independent results. The phase ledger below is implementation/evidence status, not a replacement for the product contract.


## Actual source evidence

SMII source commit: b1acb2bb3d605faa82c898529bb089f392ff2299.
Decoded the tracked, uncompressed NPZ members directly from the GitHub
connector; no synthetic mesh substitution. Git blob IDs (not raw SHA256):

- A: outputs/afflec_demo/afflec_body.npz, c3214fa0eb437a16c054a44fb8719b26001a74e9.
- B: outputs/suits/afflec_body/base_layer.npz, e0c4337b3f3c778fd7b4dcc5662c2653896238ba.
- tracked params: 28fec852889faa6d41a2c61031a4ab74878165ba.
- tracked measurement fit: fa9780c617b34fd52c40c82fb436567d10cf064d.

These paths are mutable in the original workflow. The February A/B report
and lineage files at the documented run paths return 404 on this commit;
do not equate these two tracked blobs to every historic A/B run.

| Quantity | A | B |
|---|---:|---:|
| Vertex / face count | 3240 / 6476 | 9438 / 18872 |
| Stored x span | 0.008210 | 1.705454 |
| Stored y span | 0.006017 | 1.769207 |
| Stored z span | 0.008402 | 0.317777 |
| Area in stored units squared | 0.0001853611 | 2.0263029 |
| Algebraic signed volume | -1.10215e-7 | 0.0907048 |
| Non-two-incident edges | 0 | 0 |
| Degenerate triangles (relative cross-product square <= 1e-24 e² f²) | 0 | 0 |
| Area covariance eigenvalue ratios | 1, .758306, .459443 | 1, .297212, .027089 |
| tr(C²)/tr(C)² | .363149 | .620986 |

Independent connector-side numerical experiment, including all face
first/second moments and 64x32 rasterized orthographic triangle silhouettes
in XY/XZ/YZ (independently fitted viewports). B has recognizable human
T-pose silhouette in XY; A is compact/distorted in all three views.
Stored coordinate unit equivalence is not established. The largest-axis
span ratio is about 211. Area-normalized covariance eigenvalue ratios and
trace ratio differ substantially, so an exact similarity (including arbitrary
rotation/reflection/scale and translation) cannot reconcile the two stored
triangular surfaces to floating-point tolerance. This is a shape discriminator,
not an anatomical classifier. Closed edge incidence alone does not prove
manifoldness or absence of self-intersections; algebraic volume is not
independently calibrated physical volume.

Nearest-vertex baseline in both directions, 256 deterministic vertex-index
samples floor(i*N/256), no inferred alignment:

| Direction | Mean distance | Maximum | Distinct target IDs |
|---|---:|---:|---:|
| A->B | .0929153 | .0966725 | 1 |
| B->A | .4909609 | 1.3509217 | 44 |

This is not the February seam-edge experiment. Do not compare these stored
units to a metre threshold without calibration.

Tracked A params carry scale 0.00729674731983858 and beta minimum
-111.25633239746094. Tracked measurement file carries inferred inseam
-22.4618655, thigh -6.1882695, calf -10.5191728, arm length 34.7323784,
residual 3.7458017. These corroborate the old unbounded fit failure, but
are not hash-bound to the mesh by an independently verified receipt.
Do not infer which precise historical stage generated A from path alone.
The current governed fitting path should not authorize these data;
fresh licensed-asset regeneration and independent image/geometry comparison
are the required discrimination. No reuse of A as production carrier.

## Proof -> SMII implementation -> run

DASHI PR #1578 owns the reusable mathematics; SeaMeInIt PR #77 owns all domain implementation. SLR PR #87 is closed unmerged and superseded; no external runtime dependency.

- New Agda module SeaMeInItMorphologyHyperfabricExact specializes TypedHyperfabricCore, ConsumerDescentMinimalObserverExact, MaterialFibreExact and the existing ROM tri-gates.
- SMII material_geometry provides triangle singular values, area covariance, bounded barycentric acquisition and separate tangent/normal residual reopening.
- Real sampler refuses nonfinite/shape-changing poses, singular deformation, unverified ordered geometry by default. Explicit nearest remains diagnostic; corresponding coefficient payloads cannot promote through the aggregate receipt writer.
- Final governed exporter checks persisted bytes, triangle rank and oriented edge incidence; complete anatomical and global manifold/self-contact checks remain unpaid.
- Capture consumer uncertainty implements a linearized SVD bound, not a global nonlinear capture certificate.
- Focused local execution: 15 passed in 0.07s. Nine geometry tests and three actual NPZ diagnostic tests used exact committed source/test blobs (geometry 50cb276ac7849c75eab74fc778f2f706fc229932 / b9fac962f07822a124d5746a076ec0754656e019; diagnostic d77a39e85971e05dc90f4f75d8997fad2a01c79a / 6b6eaab2d8c72b22d4e9afd1d7e4fa91e1b16999). Three consumer uncertainty cases ran the extracted numerical function with matching source fingerprint efe323d0 and test blob 16be49bdb3d67e43f4133ef5bce4b7739727d252. No mocked external runtime. Isolated namespace package harness, not the full SMII install. Full suite, real sampler integration regressions, fresh licensed body and Agda kernel check remain unexecuted.

Use current SMII environment:
```sh
python scripts/diagnose_material_transport.py \
  --a outputs/afflec_demo/afflec_body.npz \
  --b outputs/suits/afflec_body/base_layer.npz \
  --shape-only --output outputs/material_transport/shape.json
```
Omit --shape-only for bounded bidirectional candidate anchors; use seam report flags only with correctly bound inputs. No inferred anatomical correspondence.

## Whole-product frontier and next connected tranche

Acceptance specimen is the actual suit, not factory infrastructure.

| Requirement | Existing constructor / implementation | Actual remaining acceptance |
|---|---|---|
| Provider-independent capture | BodyCarrierReceipt v2; SMPL-X bootstrap | Synchronized calibrated body, image residuals and independent morphology on fresh assets; provider adapter must preserve landmarks/atlas/uncertainty |
| Body / ROM correspondence | MeshMorphologySeamProtocol, CoarseFineReopening; SMII diagnostic above | Same-source neutral and posed checkpoints; explicit units and pose; shared material atlas across remesh; actual A/B native seam paths and transported path comparison |
| ROM L0-L3 | SeaMeInItROMKernelFormalism, PDA and sampler_real | Real admitted movement corpus; joint couplings; consumer-specific rather than marginal-only completeness |
| Surface basis B0 | Cotangent basis and exact coarse/fine donor | Mass orthogonality; projection residual and consumer error bounds on accepted mesh; tensor transport and nonlinear contact remain separate |
| Coupled material/fit | Fabric configs, metric correction, seam costs, shell/undersuit | Joint rest metric, stiffness, curvature, pretension, clearance, contact, fatigue, thermal variables; actual material calibration |
| Cut and flatten | BT369/LSCM, operator-tree materialization, P2 recorded winner | P0 distortion residual; investigate P2 reported foldovers; ordered recomputation; exact boundary pairing and nonoverlap |
| Accessible manufacture | Gate 7 and finished seam receipts; textile/Jacquard donors | Complete cutter-ready SVG/PDF/DXF and assembly instructions; cost/repair and accessibility profile; physical coupons and textile inverse calibration |
| Thermal / rigid modular | Existing physical/adaptive closure, body field atlas | Heat/flow/contact model, thermal routing, clearance-aware CAD/STEP/STL, actuator/sensor/power/failsafe design; no life-critical use claim |
| Physical deployment | WearFit, PhysicalROM, controller and deployment receipts | Fabricated garment, measured task/comfort/pressure/thermal/fatigue, hardware tests, independent safety review |

Keep humanitarian low-cost target (under $100 bulk as a requirement,
not achieved result), inclusive fit, accessibility, repairability,
sustainable materials and specialty protective profiles visible. No
inference that a low-cost garment is certified for firefighting, diving or EVA.

Next highest-return payment: use the *actual* pre/post fit checkpoints to
locate first morphology divergence on fresh synchronized reference and
curated P3. Reuse existing transport/ROM constructors and SMII geometry module;
attach material coordinates at the generating/remeshing operation rather
than pretending nearest surface registration provides identity. Execute
both historical solve directions on calibrated comparable carriers; solve
native physical-domain strategy A remains provisional production default.
Then evaluate fields and panels on that same promoted carrier. No
weakened threshold or extra receipt-only task.

## Historical execution evidence (superseded adapter; not current run)

- Exact adapter blob 217602459edb293376d20031f908cc8d4d801487 and test
  blob 11cd52b6a68b8be842eaded8e502506efda15352 reconstructed locally and
  checked by git hash-object. Focused pytest: 8 passed in 0.05s.
  This tests the adapter with mocked native subprocess, not the native
  algorithm. No full suite or Ruff result claimed.
- Independent local SymPy: symbolic general 2x2 Gram inversion, 343 exact
  rational triangle residual/reversed-chart reopenings, and general symmetric
  3x3 covariance trace and trace-square identities under a rational rotation
  and scale all passed. This is exact reference arithmetic, not Agda or
  Rust acceptance.
- The actual tracked mesh experiment above ran independently using connector
  bytes and numerical surface integration/rasterization, not the Rust binary.
- No licensed fresh SMPL-X assets, Agda executable, Blender,
  or exact historical run-directory seam artifacts are available in this
  execution environment. Keep all claims diagnostic.


# SeaMeInIt morphology hyperfabric — phases and deliverables

**Authority:** DASHI mathematical owners -> SMII implementation -> actual geometry and corpus runs. No SLR dependency or factory work. Original goal: inclusive, repairable scan-to-fabrication protective wearable platform; not a new proof or receipt architecture.

## Controlling construction

Instantiate TypedHyperfabricCore with inhabited incidence at capture, body, motion, field and garment roles. At each shared material address p, the local stalk is Sigma(p, Local(role,p)); restriction is projection onto p. GlobalSection compatibility forces all roles to agree, and transports every role-specific witness to the common address. This is a pointwise glue theorem; global atlas coverage, orientations, transition cocycles and physical embedding validity still require their own proofs. Reuse the existing typed pants interface, coarse/fine reopening, ROM kernel formalism and consumer descent owners.

Goblin: observation kernel can erase a design-relevant depth coordinate. The exact finite front/side specimen proves non-descent and its repair by the missing observation. For linearized observation J and consumer Q, write J=U S V^T and decompose the candidate difference into retained V_r and unresolved V_n. If ||J delta||<=epsilon and ||delta||<=R, then
  ||Q delta|| <= ||Q V_r S_r^-1|| epsilon + ||Q V_n|| R.
Also ||Q delta|| <= ||Q|| R. This follows by orthogonal projection and the triangle/operator-norm inequalities; retain the unresolved term even if the reprojection residual vanishes. Camera/pose nuisance columns must be included; for nonlinear inference add a certified remainder on the admitted neighbourhood. This is a source derivation, not a checked real-analysis Agda proof.

Ogre: exact integer example of opposite quarter-turns preserving segment length, while the sum (twice the average) collapses the segment. Keep embedding and demand-field representations distinct. Area-normalized surface covariance invariant under similarity and the local material residual inverse are given in the existing bridge. A finite point readback is not a proof of anatomical registration. Equal vertex counts do not establish ordered material identity.

Flailing: existing ROM tri-gate meet must preserve geometry and contact obligations; the new proof inverts the meet, without letting one high score compensate for failure. Pointwise samples and time trajectories have different temporal obligations. For a reference triangle let R be the two-dimensional reference edge matrix in its orthonormal tangent frame; let P be the 3x2 matrix of posed edges. The local derivative F=P R^-1 satisfies F^T F=R^-T P^T P R^-1. Its two singular values separate rigid rotations (1,1), stretch and rank loss (zero). This is a derivation, not a global self-intersection theorem. Actual joint, contact, task and calibrated regional deformation envelopes remain required.

## Phase/deliverables ledger

| Phase | Proof source | Implementation | Run / terminal deliverable |
|---|---|---|---|
| G1 capture | exact observation non-descent; linearized bound derived | consumer uncertainty on J,Q | execute calibrated same-time views, bounded nonlinear uncertainty for actual anatomical consumers |
| G2 body shape | local surface rank/orientation and final-byte requirement | reject nonintegral serialization, degenerate faces, duplicate and inconsistent oriented incidence; reload final bytes | inspect raw, refined, repair, export checkpoints; local skull evidence and repair attribution; Afflec route audit |
| G3 material identity | pointwise inhabited hyperfabric compatibility and material fibre reopening | material anchors and local residuals in SMII; strict ordered geometry comparator | preserve source atlas at deformation/remesh, cross-face paths and seam sides on real comparable meshes |
| G4 movement | exact gate inversion, embedding vs demand, trajectory distinction | real sampler rank/finite/shape-fixed guards | admitted real corpus, calibrated regional stretch, coupling, contact and dynamics; legitimate extreme pose retained |
| G5 fields | existing three-kernel, consumer descent | block diagnostic sampler maps at field promotion | mass-weighted B0 error budgets, peaks/nonlinear consumers, tensor transport and history |
| G6 representation | exact averaging collapse control, frame/shape invariant | shape metrics and actual bidirectional diagnostic | independently rendered and measured same-frame artifacts; establish first divergent stage |
| G7 return | ordered material-path readback, typed gluing | barycentric candidate acquisition, no assumed inverse | actual A/B native seam solves, material atlas paths, retention and round-trip |
| G8 suit | metric/constitutive, textile/pants gluing, BT369 donors | retain existing SMII solvers | joint garment fit/clearance, P0 distortion and P2 foldover discrimination, accessible pattern package, thermal/rigid modules |
| G9 closure | global section theorem conditional on actual local witnesses | existing receipt chain, no new automatic authority | digital artifact accepted, fabricated suit, measured wear/ROM/thermal and independent safety validation |

Proof source and test source are not proof checking or physical validation. No SLR runtime. Agda compiler not available in this session; no kernel-check claim. Runtime geometry implementation uses existing SMII NumPy stack. Strict ordered-geometry admission currently deliberately refuses nonidentical neutral/reference arrays, including legitimate remeshes or differently posed carriers, until an explicit material correspondence is available; not a claim that those carriers are intrinsically invalid. No invented physical tissue limits, no weakening of existing policy. Humanitarian under-$100 bulk target remains a design target, not achieved cost or specialist PPE certification.


## 2026-12-07: production differential realization and pointwise readback

Reconciled PR #71 (merged multiview calibration/referee), historical
docs/b_ogre_and_afflec_crown_audit_20260311.md, and DASHI #107, #600/#601,
#1225, #1576, #1578. #71 addressed conditioning on synthetic known-camera
controls, not the gradient connection of the actual image-fitting loop.
At b1acb2bb, inference-only provider joints cut the image-loss gradient
from body shape and pose. The user's local RCA reports prior-only replay
to 2.4e-7 and unchanged heuristic pose. That replay is not independently
executed here; the source defect was independently verified. The old
skull-mode cause is not yet isolated; missing rear views remain a hypothesis.
The prior-only identity is ||beta||^2+||beta-beta0||^2 =
2||beta-beta0/2||^2+||beta0||^2/2.

### Implemented source

- Explicit functional provider forward with caller-owned tensors, distinct
  from no-grad inference state; the image fit uses it. Stateful setters
  no longer retain optimization graphs. Data gradients are validated
  separately from priors. Initial and final projected-point VJP/forward
  secant probes (two directions, two step sizes, fixed camera) discriminate
  disconnected, incorrect zero and genuinely zero responses. Sampling is
  not a full Jacobian proof; the provisional FD policy is h=.002,
  absolute tolerance=.0002, relative tolerance=.03.
- Pelvis-centered projection has a translation gauge. Set it to zero;
  preserve per-view pose/orientation in the evidence, use explicit zero
  model-reference pose/orientation/translation for the canonical
  reprojection result, not Euclidean average rotations. Existing
  heuristic-only regression semantics remain diagnostic legacy behaviour.
  Auto only falls back for missing capabilities/assets, not numerical
  failures; fallback is coarse. Reprojection lacking differential evidence
  is rejected by the existing diagnostic status calculation.
- Existing identifiability referee profiles free nuisance response:
  J_perp=(I-U_n U_n^T)J_beta. Track omitted nuisance operator norm and rank
  relative to original shape scale (not roundoff after cancellation).
  Diagnostic script uses the actual model's original vertex IDs, template,
  shape modes and fitted betas. Optionally reopen per-view weak perspective
  response with camera and pose columns and local unresolved vertex gain.
  No skull region inferred from height, no morphological classification.
- Previous tranche's committed pointwise reduction retains effective
  movement weights, source ordinal, coefficients, rejected movements,
  sampler metadata, projection residuals and actual edge objective terms.
  Restores saved basis mass measure. Selected chart atlas preserves original
  face/vertex incidence and distinct inserted material. Pointwise query
  traverses hash-linked inputs; original-face queries only. Mean contribution
  is additive, variance and peak must be evaluated sample-wise; local edge
  objective is not global design causality. Existing UV/manufacturing code
  and these additions still require integrated execution. Missing weighted
  physical fields cannot silently become zero evidence for promotion.

### Executed discrimination

- Local CPU PyTorch 2.10: 6 tests passed on exact committed helper
  blob 8dc95932030eb0be841838db1acb691a84535ae5 and test blob
  bd7e43e908ea829b3e2200ab083305928c222922.
- Four nuisance-profile tests passed, exact test blob
  eb380512a901b0a49b33397d0b47319a9bf6a9f0, extracted function matching
  FNV-1a fingerprint f6bfe3b5. Isolated namespace harness (not a full
  installed SMII checkout). Combined: 10 passed in 1.41 seconds.
- Correct and genuinely zero derivative admitted; disconnected and
  artificially zero reverse gradient refused despite finite forward output.
  Connected shape response completely aliased by nuisance gives rank zero;
  independent calibrated response survives. Exact linear shape-mode
  removal and half-initialization checked on controlled tensors.
- Functional provider test and connected/disconnected production
  reprojection fixture updated, not executed here. No full-suite, Ruff,
  Agda, real body, physical or manufacturing acceptance claimed.

### Actual local RCA deliverable

Use the existing licensed SMPL-X installation and saved raw regression JSON
(not a measurement-only fit or an aggregate report). On the unmodified
historical source files, run the read-only diagnostic:

```sh
python scripts/diagnose_capture_geometry.py \
  --model-path assets/smplx --gender neutral \
  --parameters /path/to/raw_regression.json \
  --initial-parameters /path/to/recovered_initial_parameters.json \
  --output outputs/capture_rca/shape_modes.npz --profile
```

Initial parameters are optional; profile requires per_view, observations
and optimization_report camera/joint entries. Explicit row budget; no
downloads. NPZ contains template, signed mode contributions, original faces,
shape-only vertices, optional initial difference and nuisance-profiled
vertex displacement gain. Inspect the same posterior skull vertices on
template, init, prior-only, fitted and actual mesh stages; no repair or
new fit is performed by this command. Profile reports a local gain, not
a calibrated uncertainty interval.

### Remaining connected P0 payment (not receipt proliferation)

| Phase | Existing geometry/proof owner | Exact remaining payment |
|---|---|---|
| G1 capture | #71 calibrated cameras/shape referee; differential/consumer descent | actual source asset, camera convention and full admitted nonlinear nuisance/shape uncertainty; verify new real optimizer with independent same-view intervention |
| G2/G4 body/motion | material hyperfabric, ROM gates, parent frame readback | exact initial skull-mode attribution; parent-relative rest-frame initializer using loaded skeleton, actual twist/coupling/contact constraints; distinguish valid extreme pose and trajectory from numerical flailing |
| G3/G6/G7 material/return | material fibre, typed pants interfaces, A/B owner | persistent material maps at actual remesh and deformation, ordered surface paths and inserted material side interfaces; execute calibrated A/B with actual comparable carriers |
| G5 field basis | three-kernel and consumer readback | calibrated material/contact/thermal laws, field-specific projection bounds and admitted real corpus; pointwise counterfactual recomputation of coupled design alternatives |
| G8 manufacturing | AdaptiveWearableCompiler, metric correction, BT369 and textile/Jacquard | P0 distortion, P2 foldovers, ordered cut/allowance boundary (not vertex array order), real seam pairing, complete pattern package and thermal/rigid CAD |
| G9 physical | physical/adaptive/deployment owners | manufactured specimen, measured wear/ROM/thermal/fatigue, hardware and independent safety validation |

Proof sources and actual runtime acceptance remain separate. The new functional
fit changes historical behaviour deliberately; a corrected gradient is not
proof of correct axes, calibration, skull morphology or pose. No SLR or
factory runtime dependency. No CI requested, no historical outputs replaced.

## 2026-12-07 — controlling product contract: three distinct results

Owner clarification: capture is a means to avoid manual measurements, not the
garment design engine. The three independently inspectable results are:

1. **Personal baseline body:** a geometrically faithful individual reference
   mesh, with units, material/anatomical coordinates, and uncertainty. SMPL-X
   is a bootstrap provider, not an imposed body shape or garment template.
   Reject reconstruction artifacts, not unusual genuine physiology. The
   owner's current goblin rejection on main remains controlling; a receipt
   or a corrected derivative does not supersede it.
2. **Personalized ROM/material demand:** apply the admitted, reusable ROM
   corpus/operator to that individual's baseline, keeping body identity
   fixed. Personalize joint ranges, anatomical topology, soft tissue,
   assistive-device interfaces and contact conditions where supported.
   Retain sample/task measures, local deformation, slip, friction, pressure,
   shear, support, clearance, heat and their uncertainty on the material
   manifold. The result is a point/field-wise design-demand object, not an
   averaged body mesh, seam template or final garment. Keep actual material
   response distinct from kinematic demand; evaluate fabric/weave/support
   choices against this demand. Reopen weighted contributions and peak
   cases, including the upstream source and operator identity.
3. **Algorithmically derived garment:** solve seam topology, panel geometry,
   fabric/weave/knit regime, grain, shaping, fit/standoff, and manufacture
   jointly against the personalized demand and functional requirements.
   No prescribed panel count, anatomical panel layout, seam location or
   panel shape. An anatomy mask or historical layout can be a diagnostic
   competitor, not a universal topology restriction. Preserve mandatory
   functional openings and user-specified constraints; safety exclusion
   regions derive from the individual's admitted fields and declared policy,
   not an assumed average anatomy. Optional symmetry must not override
   asymmetric physiology or accessibility.

The original CONTEXT.md sections 0–1 and docs/rom_definition.md already
separate the ROM derivation object from the body and field projection.
docs/pattern_flattening.md describes the legacy measurement-loop route.
scripts/solve_seams.py currently defaults to eight anchors: this is a
search seed/cardinality heuristic, not the product's required panel count.
Audit candidate generation, not just scoring: unrestricted variable
cardinality within a declared manufacturing/search budget, add/remove/move
seams, merge/split charts, darts/gussets/knit changes, and repeat the actual
field/flattening evaluation on each materialized alternative. No universal
named-zone exclusion or hard symmetry assumption unless justified by the
individual's requirements. Existing BT369, PDA/MDL, operator-tree and
material-hyperfabric owners remain the construction basis.

For a candidate seam set S, cut the *face adjacency* along S; valid chart
components and their topology determine the number of panels. Sewability
requires valid nonoverlapping planar charts, matched oriented seam
interfaces, feasible allowance/feature sizes, grain and process constraints.
The seam's physical footprint, not merely its graph centerline, must avoid
prohibited pressure/chafe/slip regions across the declared admissible ROM
and task/load profile. Distortion is a physical/material-relative residual:
a flat chart is not accepted merely because it has a low UV score if its
assembled deformation causes prohibited pressure, friction or shear.
Hard safety and manufacturing constraints are not compensated by a lower
weighted objective. Minimize remaining distortion and risk with material,
seam length, panel complexity and waste as declared objectives; count is a
derived outcome, not a target. If no feasible design is found within the
declared search, report the unresolved obstruction, do not silently relax
risk gates. No assertion of global optimality over an incomplete search.

Coarse-solve the entire garment domain before local chart refinement.
Use the same baseline/ROM identity across iterations; re-evaluate material
response and interface loading after cuts or shaping change. The three
results have independent acceptance: continue solver/physics work using
explicitly admitted controlled carriers even while actual personal capture
is withheld. End-to-end personal manufacture requires all three. The
pointwise explanation travels from finished chart through material
realization and physical objective to the weighted movements; globally
coupled choices require replayed alternatives, not invented additive
causality.

This clarification changes the acceptance target, not the user's original
product. It does not itself change or execute the solvers or close the
outstanding body, real ROM, physical fabric and manufacturing gates.

## 2026-12-07 whole-garment weld

See [whole-garment phase, executable controls and remaining exact obligations](whole_garment_weld_20261207.md). The three-result product contract remains controlling. The new bounded cut route and per-face textile/material evaluator are diagnostic, not production promotion. Preserve main's rejected-body evidence.


## 2026-12-09 — consumer-local capture uncertainty with omitted response

Extends the existing nuisance profiler and `scripts/diagnose_capture_geometry.py`.
No new body provider, registration policy, or automatic body authorization.
The original image-gradient RCA and owner's posterior skull rejection remain
controlling. The actual source shape modes are linear in the neutral template
betas; no equivalent claim is made for the posed/skinned mesh.

For a pair of admissible candidates let the difference in weighted observation
coordinates be y = J b + N c + e, where b is the shape difference, c is the
nuisance difference and e is the difference-linearization remainder. Let P
be the orthogonal projector away from retained nuisance left singular
vectors. Then ||PJ b|| <= ||y|| + ||PN|| ||c|| + ||e||. For the SVD of PJ,
split b into retained and unresolved right singular directions. At each
vertex with actual template mode matrix Q, use the smaller of:
- ||Q|| times the shape radius;
- ||Q V_r S_r^-1|| times the projected observation budget plus
  ||Q V_u|| times the shape radius.

The omitted nuisance operator norm is the first discarded nuisance singular
value in exact arithmetic. Rank is relative to the original shape response.
The bound is numerical, not interval-certified. All four radii must be
supplied in their declared pairwise coordinates. Neither the observation
remainder nor the radius of the admissible parameter domain is estimated by
this feature. The output may not override human or anatomical acceptance.
No claim is made that a side view necessarily constrains every real body mode.

```plantuml
@startuml
skinparam monochrome true
rectangle "Personal body / actual template modes Q" as B
rectangle "Capture observations / weighted J and N" as C
rectangle "Profile retained nuisance" as P
rectangle "Per-vertex conditional displacement envelope" as E
rectangle "Independent body acceptance" as A
C --> P
P --> E : residual + omitted response + remainder
B --> E : shape radius and Q
E ..> A : evidence only
@enduml
```

Run the existing capture diagnostic with `--profile --pairwise-radii OBS
SHAPE NUISANCE REMAINDER` and the existing asset/parameter options. All four
values are explicit pairwise Euclidean radii (weighted observation units,
beta coordinates, nuisance coordinates, observation remainder units). NPZ
adds per-vertex bound, resolved/unresolved gains and unconditional bound.
Metadata records the supplied policy. Omit the option to retain the prior
gain-only diagnostic. See [three-result contract](three_result_product_contract.md)
and DASHI's existing SeaMeInItDifferentialTransportExact owner, now extended
with a finite weak-nuisance cancellation witness and monotone budget lemma.

Local numerical harness: six tests passed, including 200 seeded rectangular
systems (1,400 vertex comparisons), hidden depth/independent view, omitted
nuisance and remainder, and invalid radii. Harness uses the new function and
the reproduced existing profiler, not a complete installed package.
Controlled example: hidden displacement bound 2 becomes .05 with an
independent observation; omitted nuisance .001 x 100 and remainder .02
give .12 even when observation difference is zero. These are illustrative
units, not Afflec results. No licensed asset, full-suite, Agda kernel,
Ruff or physical validation executed. No CI or binary committed.

Next: acquire calibrated view/noise and parameter-domain evidence, derive
a valid nonlinear observation remainder over the admitted domain, run the
actual asset diagnostic, and retain the owner's independent morphology gate.
Privacy: keep raw images, model assets, and subject-specific uncertainty
outputs local; commit only reproducible source and synthetic controls.


## 2026-12-09 — finite-domain skeletal observation remainder

The previous consumer-local bound now has an analytic nonlinear remainder for
the ideal exponential-map skeletal observation, constructed from the loaded
model's affine rest-joint regressor and parent chain. The production body
acceptance gate is unchanged.

For an edge with parent-path rotation product R, base offset d, affine shape
increment B delta-beta, and A = sum of the norms of ancestor axis-angle
increments, D <= A ||d|| + ||B|| r_beta and
E <= A^2 ||d|| / 2 + A ||B|| r_beta. This uses the derivative integral of the
matrix exponential on real skew matrices: orthogonal factors preserve norm;
the first and second directional derivatives of the product are bounded by A
and A^2 respectively. Cauchy-Schwarz supplies A <= sqrt(path length) r_rot.
Add the local D and E along each joint's actual ancestry. Orthographic
projection is a contraction; base scale s and scale increment radius r_s
give weighted endpoint remainder w (|s| E + r_s D). Affine camera shifts
introduce no additional remainder. For two candidates in the same
base-centered domain, twice the Euclidean norm of all endpoint envelopes
bounds their difference-linearization remainder.

The four domain radii are around one base, not pairwise. Only the supplied
observation radius is pairwise, and it concerns the *ideal reference*
observation. The shape and nuisance radii passed to the existing consumer
bound are twice their respective domain radii (combined Euclidean nuisance
radius). All confidence weights are fixed. Uniformly scaling all domain radii
by t scales this remainder by t^2; it does not necessarily scale total
consumer uncertainty by t^2.

Implementation:
- [Capture remainder](../../src/smii/body/multiview/capture_remainder.py)
  evaluates the reference observation and its analytic Jacobian using
  exponential Fréchet derivatives, plus the parent-chain envelope.
- [Capture diagnostic](../../scripts/diagnose_capture_geometry.py) offers
  the opt-in `--profile --analytic-domain OBS BETA ROT SCALE SHIFT` route
  alongside the previous provider diagnostic; it uses actual loaded neutral
  shape modes, joint regressor, parents, pose mean and recorded observations.
  The reference Jacobian and vertex bounds are stored separately from the
  provider results. Base observation and Jacobian discrepancies are measured,
  not asserted to be uniformly bounded. The reference admits only the root
  and 21 body joints, without a joint remapper or vertex-selected landmarks.
- [Tests](../../tests/body/test_capture_remainder.py) exercise the reference
  on synthetic rooted skeletons. The local harness passed six tests:
  twelve central-difference directions, ninety random candidate pairs
  across three domain radii, an exact camera/shape cross-term and invalid
  radius rejection. A second sweep visualized 264 sampled pairs. The core
  file's Git blob matched the committed source; test imports were adapted
  only for the isolated harness.

DASHI's existing SeaMeInItDifferentialTransportExact owner now includes
exact natural-number bilinear expansion, a concrete omitted-cross-term
counterexample, parent-path accumulation by induction and two-endpoint
budget composition. This is discrete algebraic formalization, not a
kernel proof of the continuous matrix-exponential derivative estimate.
Agda kernel execution, installed-package/CLI execution, real licensed-model
capture and uniform provider/reference correspondence remain outstanding.

Example synthetic bound: common radius .1 gives .48338481698, .05 gives
.120846204245, and .01 gives .00483384817, in the weighted observation
coordinates of the controlled skeleton. These are not anatomical errors in
millimetres. The geometric derivation is exact in real arithmetic; the
implementation uses ordinary floating point, not interval arithmetic.

Next P0: establish the declared domain and ideal observation radius from
actual calibrated capture evidence; either validate a uniform discrepancy
between the reference and the deployed provider or preserve separate
reference-only claims. Continue independent human morphology acceptance,
and never treat a small remainder or a small provider base discrepancy as
body authorization. No body asset or personal observation is committed.


## 2026-12-09 — consumer-directed active acquisition

The current capture reference and new acquisition scorer share the same
base-centered shape domain. Every observed or hypothetical block supplies a
pairwise observation budget, a nuisance radius, and a nonlinear remainder.
Both raw and nuisance-profiled constraints are retained; the latter charges
the actual residual nuisance matrix. A zero nuisance radius permits a known
coordinate to remain informative. The radius floor only enlarges a budget.

Each constraint ||A_i b|| <= rho_i and the shape ball supplies a normalized
quadratic majorant. For nonnegative weights summing to one, H is the
corresponding weighted sum of precision matrices, including a positive
shape-ball weight. Then b^T H b <= 1 and a vertex mode matrix Q gives
sqrt(lambda_max(Q H^-1 Q^T)). Square-root factors are combined by QR;
normal equations are not explicitly formed. A bounded finite mixture grid
is evaluated, with the minimum of valid per-vertex envelopes retained.
The existing analytic reference envelope remains available and the final
ranking intersects it rather than replacing it. No minimum-volume or
globally optimal acquisition claim is made.

The consumer objective is the maximum vertex displacement bound divided
by the explicitly declared vertex tolerance; mean normalized bound and
stable candidate ID break ties. Abstain if no candidate strictly improves
the worst ratio by the declared threshold. This is a one-step prediction,
not a claim of information already acquired or a calibrated camera design.

Implementation: [active capture scorer](../../src/smii/body/multiview/active_capture.py),
[existing capture diagnostic](../../scripts/diagnose_capture_geometry.py),
[scorer tests](../../tests/body/test_active_capture.py),
[planner tests](../../tests/scripts/test_capture_acquisition.py).
The diagnostic accepts an additional local acquisition-plan JSON file when
profile and analytic-domain are enabled. Plan fields:

- vertex_ids: unique original template vertex IDs (1–4096);
  tolerances: positive displacement tolerances, in template coordinate units,
  in the same order. No anatomical or clinical tolerances are invented.
- radius_floor: positive conservative observation-budget floor.
  Optional max_certificates (default 256), min_improvement (default 1e-9).
- candidates: map from stable candidate ID to one of:
  - skeletal_view: angles (22 x 3 root-first axis-angle parameters before
    adding model pose mean), scale, shift (length 2), joint_ids (actual
    skeletal indices), confidence (one per joint), base_nuisance_radii
    (rotation, scale, shift), observation_radius (pairwise ideal weighted
    observation radius). Candidate radii are supplied, not inferred.
  - signed_template_span: vertices (two original template IDs), axis
    (unit vector in the common template frame), observation_radius
    (pairwise signed span difference). This is not an arbitrary tape
    circumference or a Euclidean distance with unknown orientation.

Output retains target IDs, tolerances, baseline envelope, candidate envelope
rows in metadata candidate-ID order, worst ratios, selected ID or null, and
plan SHA-256. Keep capture and plan files local. No candidate visibility,
accessibility, calibrated pose or actual sensor noise is assumed merely
because the hypothetical geometry ranks well.

Local execution: six focused tests passed (0.73 s): exact scorer and
skeletal reference Git blobs, extracted diagnostic helper (4280 characters,
FNV-1a f2ca1b29), test imports adapted for the isolated harness. One hundred
seeded feasible pairs across eight consumer vertices checked both baseline
and candidate containment (1,600 comparisons). Exact ideal skeletal view
and signed span candidates exercised. Controlled two-mode case: current
depth bound 2; repeated front and free-pose side remain 2; calibrated side
0.0527027977 (worst normalized bound 0.5270279774 for tolerance 0.1).
No real body or integrated provider/CLI run, no interval arithmetic,
Agda kernel or full suite execution. The visual comparison is reproducible
from the scorer fixture; no binary committed.

Prior art: Stephen Boyd and Lieven Vandenberghe, Convex Optimization
(2004), section 7.5, DOI 10.1017/CBO9780511804441; Yukai Tang,
Jean-Bernard Lasserre and Heng Yang, Uncertainty quantification of
set-membership estimation in control and perception: Revisiting the
minimum enclosing ellipsoid (2024), PMLR 242:286–298,
https://proceedings.mlr.press/v242/tang24a.html. These calibrate the
ellipsoidal and experiment-design method, not a probabilistic confidence
claim. DASHI's existing ConsumerDescentMinimalObserverExact and
SeaMeInItDifferentialTransportExact own the fibre and exact finite budget
arguments.

Next P0: validate actual camera/pose/noise domains, acquire the chosen
observation, re-open and independently accept the body. If the ideal
observation family cannot resolve a relevant template mode, use appropriate
surface/scan/span evidence rather than force additional skeletal photos.
Provider/reference uniform correspondence, real ROM and physical
manufacturing remain independent open obligations.


## 2026-12-09 — skeletal blindness and addressed surface acquisition

The existing analytic capture reference now analyzes the full admitted
22-joint rest-skeleton response A = C J_reg B (C subtracts the root).
For any exact kernel direction b, every relative rest bone increment is
zero. Under identical arbitrary fixed rotations the ideal posed relative
joint response is therefore zero, by parent-chain accumulation. Additional
skeletal-only observations cannot distinguish this pair. A common body
translation is also in the centred kernel; subtract the root response from
the template vertex modes before classifying relative morphology. Raw
displacement is retained separately. This is not an assertion that the
actual licensed model has a nontrivial exact kernel.

The numerical diagnostic uses the SVD with a threshold relative to the
larger of centred and uncentred response norms, reports residual operator
gain rather than labelling discarded modes exact nulls, and exports the
weak subspace, per-vertex relative and raw gains, a maximal relative
surface witness, and per-joint path bounds. For V spanning the weak
subspace, the fixed-pose joint gain is at most the sum of
|| (A_child - A_parent) V || along its ancestry (A here denotes uncentred
joint modes). Multiply by camera scale and confidence as appropriate.
No independently varying pose is covered by this particular path bound.

The previous acquisition planner additionally supports:

- template_points: vertex_ids (original neutral-template IDs, 1–4096
  entries), axes (one calibrated unit vector per entry, in the same
  fixed template frame), observation_radius (pairwise L2 norm of the
  projected surface point difference). Requires known correspondences
  and frame; not automatic silhouette matching or visibility.
- template_distance: vertices (two original distinct template IDs),
  observation_radius (pairwise Euclidean distance discrepancy).
  Requires actual neutral-template geometry and consistent material
  correspondences; not circumference or a posed-surface claim.

For base span d and differential B_d, two perturbations h,k inside
||h||,||k|| <= r yield exactly
||d+B_d h||^2 - ||d+B_d k||^2 =
2 d^T B_d(h-k) + ||B_d h||^2 - ||B_d k||^2.
Both last squared quantities lie in [0, r^2||B_d||^2], so their
difference has absolute value at most r^2||B_d||^2, not twice that.
A pairwise measured distance discrepancy eps gives squared discrepancy
at most 2(||d||+r||B_d||) eps. Feed this row and remainder into the
existing square-root acquisition scorer. Zero base span has a valid
but uninformative first-order row; no division by span length.

Implementation: [surface observability](../../src/smii/body/multiview/surface_observability.py),
[capture diagnostic](../../scripts/diagnose_capture_geometry.py),
[surface tests](../../tests/body/test_surface_observability.py),
[planner tests](../../tests/scripts/test_capture_acquisition.py).

Executed isolated suite: 12 passed in 0.79 seconds. New tests cover 20
exact-cancellation fixed-pose controls, 20 nonzero near-null path controls,
200 random finite distance pairs, full-rank and invalid-domain cases,
degenerate and orthogonal spans, actual planner point and distance
selection and bad-address/axis rejection. Previous acquisition tests
rerun (100 seeded feasible pairs). Exact source blob
9e10b450147d14822a30996f3aa114f843c3a749, test blob
894299f40e1dac60a46d84137cab03f7c928ea70, prior acquisition and
skeletal-reference blobs 44ee1c6b6bcfe405fd558f1249ed0910765a73b2
and d5bde4314a44a64cad96358a5849b6db3dd0b2c8; extracted planner
5705 characters / FNV-1a 78931efb matched. Imports adapted for
isolated execution. Controlled aligned-distance bound .0064296323
versus .2 for baseline, orthogonal and coincident cases. The plotted
synthetic geometry was inspected; no binary committed.

Prior art: Matthew Loper, Naureen Mahmood, Javier Romero, Gerard Pons-Moll,
Michael J. Black, SMPL: A Skinned Multi-Person Linear Model (2015),
DOI 10.1145/2816795.2818013. The learned joint regressor is the source
construction; the cancellation witness and distance bound are this
integration's mathematical controls. Agda owner
SeaMeInItDifferentialTransportExact extends the existing consumer-descent
proof with exact finite regressor cancellation surviving arbitrary
postcomposition and the squared scalar span expansion.

Next: run against the licensed model and actual captured subject to
determine whether these weak modes exist and where they occur. Bind
surface observations to visible/calibrated material addresses, derive
actual noise and pose domains, and obtain independent morphology
acceptance. No automatic acquisition, real surface fitting, full installed
CLI, Agda kernel, real ROM, manufacturing or ISO certification claimed.


## 2026-12-09 — moving support and addressed surface acquisition

The original video extractor computed "silhouette" bounds from skeletal
landmark extrema while segmentation was disabled. These were not independent
surface measurements. The video owner now uses optional actual MediaPipe
segmentation, rejects absent, invalid, empty or boundary-touching masks and
awards no silhouette bonus otherwise. Segmentation is disabled by default
as before; the mask bbox is an uncalibrated quality diagnostic. Existing
stream is_certified remains a heuristic angular readiness flag (synthetic
rig and random basis), explicitly labelled in serialized metadata, not
personal body acceptance. No actual MediaPipe stream executed this round.

For complete affine template surface roster x_i + B_i h and fixed unit
orthographic direction u, support is max_i (u^T x_i + a_i^T h), a_i=B_i^T u.
Let g_i be the nonnegative base support gap and a_* the mean slope of the
base maximizers. The remainder E(h)=max_i ((a_i-a_*)^T h-g_i) is nonnegative
because the base ties have mean residual zero. Its exact coordinate maximum
on ||h|| <= r is R=max_i(r||a_i-a_*||-g_i), attained by aligning h with
a maximizing slope difference (or h=0 when R=0). Since both candidate
remainders are in [0,R], their absolute difference is at most R, not 2R.
Use the L2 norm of these coordinate maxima as a conservative stacked
remainder; joint attainment across directions is not claimed. At ties
the support row is a subgradient, not a unique classical derivative.
A vertex for which r||a_i-a_*||-g_i<0 cannot support within the domain.
A triangle's linear support is attained at a vertex. The complete support
family determines only the convex hull, not arbitrary interior geometry,
concavities or visibility; a full mask has information not retained by
these support rows. No posed or perspective equivalence is asserted.

For a foreground boolean mask, support of the union of unit pixel cells
is max over cell centres plus half the L1 norm of the direction. For each
occupied row retain left and right extrema; choose one according to the
direction sign. This is exact and avoids enumerating foreground pixels
per direction. A clipped mask is rejected. Fixed orthographic calibration
pixels = scale * plane * x + shift converts support into template units.
An externally justified per-candidate residual radius against the
measured mask produces a pairwise observation radius of twice that value;
the base must pass the declared residual tolerance. This checks the base
and defines a conditional admissible domain; it does not estimate actual
segmentation, pose or calibration errors.

Existing acquisition-plan JSON extends with:
- candidate kind silhouette_support: axes (1–4096 fixed unit 3D directions
  in the calibrated image plane), observation_radius (pairwise L2 support
  difference in template units). Uses the full template roster, reports
  base supports, possible-support counts, and per-coordinate remainder.
- candidate kind template_triangle_points: face_ids, barycentric triples
  (nonnegative, sum to one), axes (one fixed unit 3D direction per entry),
  observation_radius (pairwise L2 projected point difference). Uses actual
  original ordered template face indices. Correspondences and visibility
  must be supplied; no DensePose UV-to-face or scan registration inferred.
- optional acquired_masks mapping of IDs to local file (.npy boolean
  foreground; relative to plan path, <=16 MiB per mask, <=16 masks),
  plane (2x3 orthonormal rows), scale (>0), shift (2 pixels), axes (unit
  2D directions), support_error (per-candidate L2 residual in template
  units including sensor, segmentation and calibration errors).
  Mask bytes are read once, SHA-256 recorded. Actual masks become current
  constraints, not hypothetical candidates. No raw image committed.

Implementation: [support and mask owner](../../src/smii/body/multiview/silhouette_support.py),
[existing diagnostic](../../scripts/diagnose_capture_geometry.py),
[video stream](../../src/smii/body/multiview/video_orbit.py),
[tests](../../tests/body/test_silhouette_support.py),
[planner tests](../../tests/scripts/test_capture_acquisition.py).
Local isolated suite: 20 passed (0.97 s), including prior surface and
acquisition controls, 100 random support domains, 500 attaining coordinate
maxima, 600 mask support direction checks against full enumeration,
acquired-mask file/hash/residual and addressed-triangle selection. Exact
core source blob 4009de1f1da75265235033b2401f8af73b07f9e9 and normalized
test blobs 79b5f52999015610340b578efa1c132743fc45fb and
1d3f8e0d5cbcbd5bf44097607a236fedc56198f9 matched; diagnostic loader
924 chars FNV-1a 30802958 and planner 8095 chars fd96b291 matched.
Synthetic acquired mask reduces outer displacement bound to .00149071;
interior depth remains .2, repeated outline leaves .2, addressed triangle
point yields .00105409, with worst normalized ratio .0745354 across both
target vertices (tolerance .02). Visualization generated and inspected.
No binary committed. No installed CLI, licensed asset, full suite, real
video or Agda kernel execution.

Attribution: Aldo Laurentini, The Visual Hull Concept for Silhouette-Based
Image Understanding (1994), IEEE TPAMI 16(2):150–162,
DOI 10.1109/34.273735. Support restriction is not full visual-hull
reconstruction. DASHI's existing differential owner gains finite max
majorization, common-interval difference, switching and interior collision
proof source. Next P0: real registered scan/DensePose material address
acquisition, calibrated pose/visibility and measured per-consumer domains,
actual loaded-model validation and independent morphology acceptance.


## 2026-12-09 — addressed UV-depth capture and perspective visibility

Recovered owners: [material atlas](../../src/smii/meshing/material_atlas.py)
and [addressed sparse scan fit](../../src/smii/pipelines/addressed_scan.py).
The latter already requires distinct training/held-out capture IDs, held-out
support of moved vertices, measured residual budgets, deformation stretch
and orientation limits. The new route consumes it rather than extending the
legacy sphere ICP diagnostic. Same registered pose/frame is an input
requirement, not automatically inferred.

[Addressed capture](../../src/smii/pipelines/addressed_capture.py) binds
part-indexed UV triangles to the exact reference geometry and ordered
incidence using the existing material carrier SHA-256 convention and
MaterialChart source corner identities. Resolve a UV by inverse affine
triangle coordinates within its part; no nearest-vertex fallback. Multiple
matches are admitted only when their global vertex stencils agree within
the numerical tolerance. A shared edge can glue; coincident geometry with
different material stencils cannot. Chart conditioning, out-of-domain and
bounded-work refusal are explicit. Numerical tolerance is not a bound on
detector correspondence error.

The original DensePose UV_Processed.mat loader reads All_Faces,
All_FaceIndices, All_vertices, All_U_norm and All_V_norm, validates
one-based indices and unit UVs, maps duplicate chart vertices to their
source material vertices, then matches material face corner sets to the
declared original carrier (reordering weights to its actual ordered
corners). It requires supplied reference carrier and file SHA-256, reports
unmapped faces, refuses missing or ambiguous source faces, and never
assumes SMPL-to-SMPL-X correspondence. Local MAT fixtures were exercised,
not the real licensed/official atlas. The loader is for trusted locally
provisioned data; hashes establish identity, not truth of calibration.

For calibrated undistorted pinhole camera and positive camera-axis depth
of the entire reference mesh, project the material point and check image
bounds and observed pixel residual. Reopen the predicted point's ray
against every face (projected AABB broad phase). Given screen barycentric
weights alpha_i and positive z_i, material weights are
(alpha_i/z_i)/sum_j(alpha_j/z_j). Camera z at that ray hit is
1/sum_j(alpha_j/z_j). Reject closer intersections, distinct equal-depth
stencils, relevant grazing ambiguity and near-plane crossings. Camera
orthogonal map may have either handedness as explicitly supplied; no
orientation inference. This is ordinary floating-point reference-pose
visibility at the predicted pixel, not visibility over the admissible
pose/error domain or an assertion that the actual measured pixel and
predicted ray have identical visibility. Distortion must be removed
externally. No rasterized or whole-mesh collision guarantee.

Metric scan point comes from the observed pixel and supplied camera-axis
z depth (not Euclidean ray range). UV alone does not provide metric depth.
UVDepthCapture holds capture ID, calibrated camera, part/UV coordinates,
pixels, depths in metres, supplied per-point error in metres and pixel
tolerance. fit_uv_depth_scan accepts the reference posed vertices and
ordered faces, atlas, training and holdout, explicit max_checks_per_capture
and the existing addressed_scan fit policy. It reuses ScanObservation and
fit_addressed_scan, then rechecks both captures' visibility and reprojection
against the fitted mesh. Reference and fitted full-face checks plus UV
lookup are charged to the per-capture budget. Result retains atlas carrier,
optional MAT hash and unmapped faces, fitted reprojection readback, existing
unobserved vertex roster and promotion=0. IDs distinguish captures but
cannot independently establish acquisition provenance or statistical
independence. No detector inference, image-only fitting or external
occluder estimation is implemented.

```plantuml
@startuml
skinparam monochrome true
rectangle "Supplied DensePose part UV + carrier hash" as U
rectangle "Original MaterialChart face/corner stencil" as M
rectangle "Complete reference mesh / calibrated camera" as V
rectangle "Measured pixel + metric camera z + error" as D
rectangle "Existing ScanObservation" as S
rectangle "Existing addressed scan fit + independent holdout" as F
rectangle "Fitted mesh visibility and reprojection recheck" as R
U --> M : invert chart; glue only equal stencil
M --> V : reopen reference ray
V --> S : visible and reprojection consistent
D --> S : calibrated unprojection
S --> F
F --> R
R ..> F : refuse if new occlusion
@enduml
```

Numerical evidence: eight focused tests passed in .34 s; 20 earlier capture
tests rerun in .89 s. Includes 100 randomized perspective readbacks,
shared-edge and UV seam duplicate gluing, unrelated overlap/occlusion/
equal-depth refusal, near-plane and incidence refusal, source hash and
incompatible MAT table rejection, aggregate budget refusal. The existing
sparse fit recovered controlled displacements 6, 9, 12 mm, left vertex 3
unchanged, held-out maximum error 3.15e-9 mm and fitted reprojection maxima
5.39e-11 and 3.39e-11 pixels, in noiseless synthetic geometry only. An
actual sparse-fit adversarial fixture creating a new occluder is refused
by fitted visibility. Exact local/remote blobs: addressed_capture
ec9229ebca7fc391da8413266595b32f314c6eb6, addressed_scan
d2d2a0fd189bc3772af20f1b9147f885a9cd2097, tests
6906c6577372ef1fbc908e84758c39b22635b351. The isolated package uses the
exact full two implementation blobs, extracted existing MaterialChart
and material_geometry functions; earlier regression harness is the
previous isolated suite. No complete repository checkout, installed
package, actual subject, licensed SMPL-X assets, official MAT file,
full-suite or Agda kernel run. GitHub PRs remain drafts; no CI.
Visual proof generated and inspected locally; no binary committed.

Prior art: Riza Alp Guler, Natalia Neverova, Iasonas Kokkinos, DensePose:
Dense Human Pose Estimation in the Wild, CVPR 2018, DOI
10.1109/CVPR.2018.00762. Original code schema:
https://github.com/facebookresearch/DensePose/blob/main/detectron/utils/densepose_methods.py
(historical nearest-vertex fallback intentionally not adopted).
DASHI's existing SeaMeInItMaterialFibreExact owner now proves shared-edge
homogeneous coordinate gluing, coincident-face non-descent and three-weight
perspective reopening with a common cleared depth denominator. No real
division, visibility or interval theorem claimed by the finite Nat proof.

Next P0: obtain and validate the real atlas and explicit SMPL/SMPL-X
transfer (or model-native correspondence), bound UV correspondence and
visibility uncertainty over the pose/shape domain, and integrate actual
RGB-only surface reprojection with calibrated multi-view/metric evidence.
Run actual captures and retain independent morphology acceptance. Real
personal ROM, physics and manufacture remain independent open gates.


## 2026-12-09 — calibrated RGB-only addressed surface inverse

[RGB inverse](../../src/smii/pipelines/addressed_rgb.py) reuses the existing
PartUVAtlas, PinholeVisibility, ScanObservation and addressed sparse fit.
For a fixed calibrated undistorted pinhole camera, camera coordinates
q=R X+t, positive camera-axis depth z, measured pixel p=(u,v), define
L=[diag(fx,fy), (cx-u,cy-v)]. Exactly Lq=z(project(X)-p).
Given positive pixel L2 radius eps and a declared z upper bound Z,
||Lq|| <= eps Z. Divide each two-row block by eps Z, stack m blocks
as A X-y (implemented relative to first camera centre for conditioning).
Each feasible point has squared residual <=m. Full-rank least squares
centre xhat has orthogonal residual, hence
||A(X-xhat)||^2 <= m-||A xhat-y||^2 <= m.
The implementation retains the looser sqrt(m)/sigma_i principal radii
to avoid subtractive cancellation near the boundary, and the largest
as a conservative Euclidean radius. This is exact real-arithmetic
majorization with an ordinary floating SVD implementation, not a
validated interval certificate or a Gaussian confidence ellipsoid.
Rank-deficient/over-budget estimates are rejected; a centre that fails
the original pixel/depth constraints is also rejected, even if another
feasible point might exist. No optimal triangulator is claimed.

UVRGBView carries capture ID, fixed camera, parts, UV, pixels, positive
per-point pixel L2 error, positive finite per-point camera-z interval,
reference reprojection tolerance. UVRGBGroup carries a group ID and 2–64
views; rows (1–4096) in each view must resolve to identical global
material stencils. Exact equality of the floating weights is a deliberate
conservative restriction; no nearest UV match or free detector error.
An actual resampled common-address observation or an explicitly bounded
correspondence transport is needed for real detections. All views must
observe the same declared pose in a metric frame. Training and holdout
groups and all underlying capture IDs must be distinct; this is not
proof of statistical independence or actual calibrated provenance.
Reference visibility and reprojection are checked, each point is
triangulated, then group metric centres and conservative radii feed the
existing sparse ScanObservation fitter. Every original camera pixel
and depth constraint is rechecked on the fitted surface, along with
fitted-mesh visibility. This is essential because the metric outer
sphere need not be contained in the original intersection of pixel cones.
Reference and fitted full-face checks and UV lookup are charged to
max_checks. The existing deformation/holdout gates and unobserved roster
remain; no promotion. Output retains the per-point ellipsoid and source
atlas/capture IDs. The radius is about addressed points, not a per-vertex
anatomical uncertainty certificate.

Calibration, correspondence and segmentation error must be bounded
externally so the *nominal* camera projection of the actual common
material point satisfies the declared pixel/depth envelopes. Depth bounds
are an input domain, not measured sensor depths. No automatic detector,
camera calibration, cross-pose or SMPL/SMPL-X correspondence, real
visibility over a shape domain, or capture product authorization.

```plantuml
@startuml
skinparam monochrome true
rectangle "Calibrated RGB + common material address" as R
rectangle "Original perspective pixel/depth domain" as P
rectangle "Depth-cleared weighted linear constraints" as A
rectangle "SVD point uncertainty / rank and metric gate" as S
rectangle "Existing addressed sparse scan + holdout" as F
rectangle "Original pixel/depth and fitted visibility gate" as V
R --> P
P --> A
A --> S
S --> F
F --> V
P --> V : retain original constraints
@enduml
```

Local testing: 13 passed in .36 s (5 new RGB + 8 addressed-capture tests),
and prior 20 acquisition tests reran in .90 s. 200 seeded noisy three-view
truths satisfy their computed outer ellipsoids; same-centre rank refusal,
narrow-baseline metric refusal, inconsistent depth/pixels, unequal UV
stencils, duplicate groups, aggregate work refusal and actual fitted
pixel gate exercised. At ridge_weight=1e4 the existing metric fitter
accepts but original pixel gate rejects; an initial 1e5 fixture failed
earlier at metric residual and was corrected to exercise the intended
gate. Synthetic cameras with f=800px, point depth 2m, pixel radius .5px,
depth upper bound 2.2m: 3cm baseline radius 183.7276709mm; 10cm 55.0859240mm;
30cm 18.3621181mm; 60cm 9.2250740mm. In a distinct noiseless four-camera
fixture, recover 6/9/12mm displacement with unobserved fourth vertex
fixed; heldout max residual 4.34108394e-9m; per-point radii 2.21–3.72mm.
No claim of sensor accuracy. Visualization generated and inspected.
Exact local/remote blob hashes: addressed_rgb
7cbd2c0cd0fba3094a1e47ea094e6ae6b9545c18; tests
61ab948225bd3fb8a621708a8967507c236881d1; prior addressed_capture
ec9229ebca7fc391da8413266595b32f314c6eb6; prior addressed_scan
d2d2a0fd189bc3772af20f1b9147f885a9cd2097. Isolated package includes
extracted existing material chart/geometry functions, not full checkout.
No licensed asset, actual detector, full installed suite, Agda kernel,
native morphology, actual ROM or manufacture run; no CI.

Prior art: Richard Hartley and Peter Sturm, Triangulation (1997),
Computer Vision and Image Understanding 68(2):146–157,
DOI 10.1006/cviu.1997.0547. The bounded-error envelope and material
weld here are distinct from optimal reprojection error estimation.
DASHI existing differential transport owner gains finite denominator
clearing, monotone depth-scaled error and squared camera budgets,
stacked finite camera budget, single-ray collision and nonzero baseline
cleared ratio witness. Source written, kernel not checked.

Next: address detector UV jitter via an explicit material-stencil
transport radius over a declared displacement domain rather than
tolerance-based identification. Then consume actual calibrated same-pose
RGB views with the real atlas/cross-carrier map and independent morphology
acceptance. Retain body/ROM/garment separation and all physical gates.


## 2026-12-09 — RTX-conditioned material transport and swept visibility

Recovered current specialist owners (not assumed merged):
- dashi_agda PR #1588, a805e8ae2f1bf50a4ffeb2633017f8e5985083b7,
  DASHI/Programmes/RTXFiniteVisibilityFrontierExact.agda:
  exactFilter, repeatedExact, survivingWinner, newFromOldMiss.
- same head RTXRetainedTransportChartsExact and
  Docs/roadmaps/RTXFiniteVisibilityFrontierP020261208.md: signed retained
  contributions, observer-demand footprint, unresolved not miss.
- dashiRTX PR #6, 156b9c9ef02acdfa47448ab0c112dd848afbef9c,
  native/src/virtual_geometry.rs support/entry: positive-depth conservative
  projected-box rejection, stable identity, unknown vs miss. No dependency
  on Rust renderer runtime or SLR, no claim of native GPU or kernel acceptance.
  Use the merged RTXLightTransportRefinementExact interface in SMII's
  existing Agda owner, not a direct import of the unmerged specialist.

[Material transport](../../src/smii/pipelines/capture_transport.py)
retains the actual signed difference of original vertex stencils b-a.
For x_v=x_v^0+delta_v, ||delta_v||<=D, define d0=sum_v(b_v-a_v)x_v^0.
Then p_b=p_a+d0+eta with ||eta||<=D||b-a||_1, sharp over independent
vertex displacement balls (delta_v=D sign(b_v-a_v) times a fixed unit
direction). Shared-edge equal global stencils give zero offset/residual.
For each view with measured pixel, positive camera-z upper bound Z and
pixel error eps, ||L(R p_b+t)||<=eps Z; after transport,
||L(R(p_a+d0)+t)||<=eps Z+||LR|| D||b-a||_1. The known offset belongs
in the RHS, not in the uncertainty radius. Existing SVD ellipsoid
and original sparse inverse consume the transported constraints.

Existing fit_uv_rgb_scan extends with max_transport_m (None by default
preserves exact material-stencil equality), and inspect_swept_visibility
(default false). First-view address is anchor; no automatic row matching.
All actual observed addresses must have externally supported original
pixel/depth envelopes. max_transport_m caps ||d0||+D||b-a||_1.
D is the existing maximum per-vertex displacement policy, not an inferred
anatomy tolerance. For nonzero transport residual, the LS centre is checked
against the outer numerator and expanded depth interval, not falsely
reported as an original pixel residual (None). This remains an outer
bound; feasible points may be refused if the centre is outside it.
Final fitted geometry checks all ORIGINAL per-view addresses, original
pixel/depth bounds, reference/fitted visibility, deformation and holdout.
Only anchor stencils enter the metric fitter, so nonanchor-only vertices
are not automatically fitted or independently measured. No detector UV
uncertainty distribution, calibration, matching or true anatomical
correspondence is inferred.

Swept visibility: each camera-coordinate vertex is bounded by its
reference coordinate plus/minus D times the respective row norm of R.
An addressed point has a positive-depth swept box, so its normalized
projection lies in the rectangle obtained from the four extrema of x/z,
y/z. For each other face, form its swept box [l,h]. A possible ray hit
at depth z requires positive z no farther than the target upper depth.
For target normalized cone [u,v] on an axis and positive face z interval,
necessary conditions are h_axis >= min(u*l_z,u*h_z) and
l_axis <= max(v*l_z,v*h_z). This is the signed cone condition recovered
from RTX native support. Retain boundary, near-plane crossing and all
unresolved candidates. A distant or behind-face box can be excluded;
old miss alone cannot justify exclusion. No actual hierarchy or retained
frame cache is installed in SMII yet; this is full-face vectorized
candidate filtering, not a speed benchmark or incremental renderer.

To close a sufficient own-face condition, take camera-space target
triangle a,a+e,a+f and d=D||R||. Its signed plane volume is a dot(e cross f).
Under deformation, the cross-product change has norm at most
C=2d(||e||+||f||)+4d^2, and absolute signed-volume change at most
d||e cross f||+(||a||+d)C. A strict positive absolute volume margin
keeps the plane away from the camera (non-grazing). If no other face
candidate remains and the positive-depth swept target projection is
strictly inside the image, the actual addressed point is visible
throughout this domain in real arithmetic for this supplied opaque mesh.
The numerical conditional_clear diagnostic is sufficient, not necessary,
and uses ordinary float64 plus heuristic slack, not directed rounding.
Unresolved is not a rejection of actual visibility; final original
per-pose visibility checks remain mandatory. No external occluders,
self-intersection/manifold or arbitrary pose calibration guarantee.
One additional full-face sweep is charged per inspected observation.

```plantuml
@startuml
skinparam monochrome true
rectangle "Original UV addresses in each camera" as A
rectangle "Exact reference offset + signed stencil residual" as B
rectangle "Transported depth-cleared constraints" as C
rectangle "Existing SVD / addressed sparse fit" as F
rectangle "Original pixel/depth/visibility gates" as G
rectangle "Swept target cone and all face boxes" as S
rectangle "Possible other faces + target-plane margin" as V
A --> B
B --> C
C --> F
F --> G
A --> G : retain original stencils
A --> S
S --> V : no unsupported miss
V ..> G : diagnostic only
@enduml
```

Executed local tests: 19 passed in .64 s (6 new + prior 13 RGB/depth),
20 previous acquisition tests passed in 1.04 s. 200 sharp signed residual
attainments, 200 noisy transported ellipsoids, shared-edge zero and
bad face refusal, jittered RGB fit/cap refusal, 9,300 independent
ray/triangle comparisons in random deformation cohort (no positive
hits in that cohort), a deterministic new occluder plus 100 positive
random perturbations biased toward the newly occluding region, near
plane retention/refusal, 100 admitted non-grazing triangle samples,
large-domain and clipping refusal. The 32-face synthetic fixture retains
one of 31 possible other faces (zero at D=0), not a full-body speed claim.
The jittered four-camera fixture (UV shift .001,-.001) has known
offset .424264 mm and residual radius .100000 mm, fitted displacement
5.997008/8.999997/11.996988 mm, max vertex error .00302223 mm,
holdout max .00127700 mm, triangulation radii 2.652–4.450 mm, fourth
vertex unchanged. These are synthetic noiseless results, not sensor
accuracy. Visualization generated and inspected. Exact matched blobs:
capture_transport 99f201d7cbb8316d1888eaea5462e5ffd75d8b09;
addressed_rgb b9a2af95fa50e71bbdafc12747e45457a5dd6031;
test_capture_transport e3815b284359087ed3f32823a11beb4409159a43.
Previous source blobs verified before modification. Isolated package,
no complete checkout or full installed suite. An initial local edit
shadowed the metric radii list; corrected before commits. Initial
blocker fixture at x=.18 did not reach the cone; moved to x=.12 to
actually exercise the new-occluder case. No native Rust/Agda kernel,
real model, camera or anatomy acceptance.

DASHI differential owner now reuses weightedEnvelopeSound for
coefficient mass, composes sensor/transport numerator budgets, proves
positive nonnegative scalar cone necessity and instantiates merged
RTXLightTransportRefinementExact with an omitted-miss premise and
preservation of the full ordered hit list (material identity ties must
not be lost). Signed real/float interval lowering and the own-face
volume bound still require continuous formal transport; source written,
not kernel checked. See RTX prior-art/source attribution in its original
roadmap, no new claim of renderer or cone-tracing novelty. Next:
real calibration and actual material-address capture with explicit
cross-carrier atlas, independently validated morphology, then
personal ROM and garment acceptance. Further computational work:
candidate hierarchy/retained visibility only under exact support
and old/new edit laws, direct original sparse multi-address fitting
to avoid anchor-outer relaxation, and interval-safe numerical lowering.


## 2026-12-09 — RTX RGB/spectral inverse and illumination-normalized capture

User correction: reuse RTX RGB/spectral processing and reverse observer
transport, not merely visibility acceleration. Actual donor dashiRTX PR #6
head caea98a15453846c001cebe06c3b01a2791e7177: native/src/operator_chart.rs
SpectralMaterial, pull_detector, SpectralObserver, enclosed energy and
CIE/sRGB admission; native/src/wave_chart.rs PullIndex/PulledRow retains
structural support and signed coefficients. Formal specialist PR #1588
head a805e8ae2f1bf50a4ffeb2633017f8e5985083b7
RTXTransportRepresentationExact relightDefect/bakedNotRelightable.
These are donor algebra and data conventions, not a compiled inverse
renderer or measured camera model. CIE human-observer rows must not be
substituted for actual camera spectral sensitivities.

Finite diffuse elastic model: rho in [0,1]^n represents reflectance in
declared bins; calibrated illumination E includes shading, intensity,
exposure and irradiance/pi, and calibrated detector W includes bin
measure. Stack A_i = W diag(E_i). More general already-pulled fixed
linear material rows can be supplied, but the caller must justify that
the unknown enters linearly. Require lower <= A rho <= upper. Canonical
fullbright is a separate declared linear target T rho, not a recovery of
all spectral/BRDF coordinates. For G=[A;-A], h=[upper;-lower] and any
lambda>=0, t^T rho <= lambda^T h + sum_j max(0,t_j-(G^T lambda)_j).
Proof: retain residual t-G^T lambda; maximize each component on [0,1].
Use LP to propose nonnegative dual weights, recompute the residual bound,
and repeat with -t for lower bound. This does not require exact stationarity.
No floating-point interval certificate or guaranteed feasibility detection;
HiGHS failure refuses. In noiseless unconstrained linear algebra, row-span
membership suffices for exact target recovery; spectral nulls need not
be target nulls. Positivity can further restrict feasible fibres. One
mixed detector row [1,1] at value 1 cannot determine target [1,0];
extra row [1,0] measured .2 collapses its width 1 to 0.

Implementation src/smii/pipelines/photometric_capture.py uses existing
SciPy dependency, reflectance_rows, reflectance_bounds, ideal nearest-code
sRGB8 inverse preimages (refuse endpoint codes, unknown RAW response,
tone mapping or automatic exposure not calibrated by this), addressed_reflectance
reuses PartUVAtlas and PinholeVisibility on each supplied posed mesh,
identical global stencil required (geometric transport does NOT bound
reflectance variation). Outputs target intervals, one feasible numerical
witness, rank, material address, carrier and promotion=0. No detector
inference, unknown illumination inversion, BRDF identification, actual
RTX Rust invocation or automatic image matching.

Complementary calibrated one-channel photometric stereo: L rows encode
known light vectors/intensities, unshadowed diffuse model y=L g+error,
g=rho*n. Weighted SVD ball radius sqrt(m)/sigma_min(L/error), refuse
rank loss or origin in ball, albedo interval and angular radius
asin(radius/||g_hat||), refuse infeasible centre. This is a normal
observation, not a metric surface update or integrability proof.
Separate appearance-normalized matching and retained shading geometry;
never destroy original evidence when constructing fullbright view.
Actual direct multi-address perspective conic inverse remains open;
photometric normal constraints to be fused with it, not replace it.

Executed isolated tests: 24 passed in 1.28 s (5 new plus 19 previous
addressed RGB/depth tests); prior 20 acquisition tests passed in .91 s.
50 random spectral systems (200 target rows and up to 500 additional
feasible perturbations), 254 interior sRGB codes, metamer, infeasible,
rank and zero-normal controls, 100 noisy normal truth bounds, addressed
two-camera relight plus mismatched-stencil refusal. Exact local/remote
Git blobs: implementation 77ce5ce09053398f8fe8ebd20ad9c22cfdd4c725,
tests a90c3fbf0c1c94098205c463c8d1e9071dc809a7.
Synthetic visualization actually run and inspected: 185 sphere samples
under two known coloured lights, maximum target interval width
.0085115624 (linear reflectance), max midpoint error 1.11e-16 in
noiseless diagonal fixture; 137 all-four-light-unshadowed samples,
max normal angular radius .844077 degrees under .001 intensity budget.
No real skin, phone, sensor accuracy or morphology improvement claimed.

Attribution: Robert J. Woodham, Photometric Method for Determining
Surface Orientation from Multiple Images (1980), DOI 10.1117/12.7972479;
Paul Debevec, Tim Hawkins, Chris Tchou, Haarm-Pieter Duiker,
Westley Sarokin, Mark Sagar, Acquiring the Reflectance Field of a Human
Face (2000), DOI 10.1145/344779.344855. Actual skin has specular and
subsurface transport; cross-polarization, direct/indirect and calibrated
multi-light capture can help but not imply Lambertian truth.
Next: low-cost fixed-exposure RAW or independently calibrated linear
camera with reference patch, known light sequence/positions and ambient
subtraction, spatial footprint and motion checks, model-error budgets,
fullbright match validation and actual geometry/normal fusion against
held-out capture. Unknown/unresolved material spectra remain fibres;
no new renderer, SLR, CI, Agda kernel, complete installed or physical
acceptance.

```plantuml
@startuml
skinparam monochrome true
rectangle "Original calibrated linear camera evidence" as C
rectangle "RTX pulled detector rows / supplied light model" as R
rectangle "Material-addressed feasible reflectance fibre" as F
rectangle "Canonical fullbright target intervals" as T
rectangle "Retained shading + calibrated lights" as S
rectangle "Photometric normal envelope" as N
rectangle "Existing multiview geometry and held-out acceptance" as G
C --> F
R --> F
F --> T
C --> S
S --> N
T ..> G : correspondence candidate
N ..> G : future normal constraint
@enduml
```


## 2026-12-09 — direct original-stencil RGB and photometric normal inverse

[Direct capture](../../src/smii/pipelines/direct_capture.py) welds
the existing UVRGBView, PartUVAtlas, PinholeVisibility, photometric_normal
and material_geometry owners. Each view has its own part/UV/pixel roster;
there is no matched-row, common-anchor, triangulation or metric-sphere
intermediate. Reference and fitted visibility are checked on the complete
supplied mesh. UVNormalView extends the existing camera view with
world-frame oriented normals, angular radii and constituent lighting
capture IDs. photometric_rgb_view consumes the existing calibrated
one-channel unshadowed Lambertian producer, then adds an explicitly
supplied angular model discrepancy (including flat triangle vs smooth
surface difference). Only strict interior face addresses admit a face
normal. No automatic light, camera, normal or anatomical correspondence
calibration. All data must refer to the same declared registered pose.

For an original material stencil b_i, X_i=sum_v b_iv x_v, camera
q_i=R_i X_i+t_i, and positive depth z_i, the exact fixed-camera
pixel-error condition is ||L_i q_i|| <= eps_i z_i, plus the original
depth interval. This is convex in x_v; squaring with z_i>0 is equivalent.
For the original triangle e=x1-x0, f=x2-x0, c=e cross f and unit measured
n with 0<theta<pi/2, the exact oriented normal condition is
n dot c>0 and ||c cross n||^2 <= sin(theta)^2 ||c||^2, for nondegenerate
faces. This is nonlinear in free vertices, not a joint SOCP.
The solver uses scaled displacement coordinates x=x0+D*u, weighted
depth-cleared numerator and measured-normal tangent centre residuals,
ridge and actual material-edge difference priors. Initial centre is
an augmented least-squares solve with factored regularizer, not normal
equations. SLSQP uses analytic gradients of the squared pixel, displacement
and normal constraints; the latter are normalized by reference area and
sin(theta)^2. A conservative 1e-8 squared-cone interior guard reduces
numerical boundary overshoot; it may refuse boundary-only feasible
problems. Positive depth intervals are retained unchanged. Solver success
is not a global optimum/feasibility or interval certificate. Stretch,
orientation, nondegeneracy, displacement, original pixels/depth,
visibility and original oriented normals are independently rechecked.
Holdout never enters the solver objective or constraints, only its
separate reference and final validation gates. All capture and underlying
lighting IDs distinct; IDs do not prove acquisition independence.
Only training stencil support and normal-face vertices can move, and
holdout must touch all moved support. Coverage is not identifiability.
The existing material_geometry final deformation gates remain; no
whole-mesh self-intersection or BodyCarrier authorization. Dense local
solver defaults max_free_vertices=128 and max_dense_entries=2,000,000
(dimension estimate, not a memory cap), bounded iterations and charged
full-face visibility/UV checks. This is not a whole-body runtime claim.
The original sparse metric and triangulation routes remain available.

Consumer-local finite-domain uncertainty: for every valid face normal
measurement, |n dot e| <= sin(theta)||e|| <= sin(theta)(||e0||+2D),
and similarly for f. Normalize these two linear rows by those upper
bounds. Normalize each 2-row camera numerator block by eps_i Z_i
with upper depth Z_i. For the stacked Q and offset q on scaled
displacements, m camera blocks and j normal measurements imply
||Q u+q||<=sqrt(m+2j). Thus pairwise ||Q(u-u')||<=2sqrt(m+2j).
Retain full right-singular basis, split V_r/V_u by relative numerical
threshold 1e-10, retain discarded directions rather than assert exact
null. For vertex/coordinate projection P, a sufficient bound in metres is
min(2D, D*(2sqrt(m+2j)||P V_r Sigma_r^-1||
          +2sqrt(number_free_vertices)||P V_u||)).
Prior radius is per vertex D, full scaled domain radius sqrt(n).
Outputs training-only vertex and coordinate bounds, with nonfree
physical prior 2D retained rather than claiming unobserved certainty.
This is an exact real-arithmetic outer implication evaluated in f64,
not a directed-rounding or posterior probability result. Rank of these
linear necessary rows is diagnostic, not uniqueness of nonlinear
constraint set. In the fixed centroid/normal triangle fixture, tangent
translations preserving centroid and oriented plane produce identical
observations. The additional normal narrows depth but not free tangent
coordinates. A depth-cleared residual objective may prefer smaller
depth when pixels disagree; the explicit prior and unresolved coordinate
bounds must remain visible rather than interpret one optimum as truth.

```plantuml
@startuml
skinparam monochrome true
rectangle "Original per-camera UV/pixel/depth evidence" as P
rectangle "Calibrated lights + material-addressed normal envelope" as N
rectangle "Direct mesh perspective cones" as C
rectangle "Oriented face normal cones" as M
rectangle "Local constrained inverse + explicit prior" as I
rectangle "Original pixel/depth/normal + holdout + visibility gates" as G
rectangle "Training-domain consumer-local coordinate bounds" as B
P --> C
N --> M
C --> I
M --> I
I --> G
C --> B
M --> B
@enduml
```

Local execution: 31 passed in 1.44 s (7 new + 24 earlier RGB/depth/
photometric), 20 prior acquisition tests passed in .79 s. New tests:
unequal unmatched 3-vs-4 sample training rosters; real normal adapter
and tilt; heldout-only normal rejection (no leakage), reversed normal,
duplicate underlying lighting IDs; dense/visibility and boundary
address gates; active perspective cone with inconsistent data refusal;
100 exact centroid/normal-preserving tangent deformations and coordinate
bound checks; active normal cone with competing prior. The initial
zero-start solver left millimetre-scale arbitrary tangent movement;
stable factored LS initialization corrected the numerical representative,
without claiming tangential measurement. Strict final recheck exposed
boundary overshoot in preliminary cases; normalized cone and small
interior guard now tested. Boundary-only feasible and other solver
refusals remain possible. No general feasibility claim.
Final exact Git blobs matched local executed files: direct_capture
5537a1ff77e624023a1d71298ef2b871209cb71a; test_direct_capture
1561b4b4babcf8c7bbabf7f703af889517c211be. Exact previous owner blobs
addressed_capture ec9229ebca7fc391da8413266595b32f314c6eb6,
addressed_rgb b9a2af95fa50e71bbdafc12747e45457a5dd6031,
addressed_scan d2d2a0fd189bc3772af20f1b9147f885a9cd2097,
photometric_capture 77ce5ce09053398f8fe8ebd20ad9c22cfdd4c725,
capture_transport 99f201d7cbb8316d1888eaea5462e5ffd75d8b09.
Synthetic noiseless unmatched RGB: max vertex error 6.054e-6 mm,
heldout max pixel residual 1.803e-7 px, row rank 9/9. Distinct normal
fixture: actual tilt 2.56064 degrees, angle envelope .0327391 degrees;
RGB-only centroid rank 3/9, fused row rank 5/9, max depth error .0119765
mm and max vertex error .268060 mm, heldout angular residual
2.80e-9 degrees. Worst training pairwise depth coordinate bound
100 -> 16.71146 mm; X/Y remain 100 mm and fourth vertex prior fixed.
These are synthetic fixture values, not real sensor accuracy. Visualization
generated and inspected. Exact full prior package was not installed;
isolated local harness uses extracted existing material chart/geometry.
No licensed body, actual capture, full suite, GPU or Agda kernel run.

Attribution: Fredrik Kahl and Richard Hartley, Multiple-View Geometry
Under the L-infinity Norm (2008), DOI 10.1109/TPAMI.2007.70824;
Jaesik Park, Sudipta N. Sinha, Yasuyuki Matsushita, Yu-Wing Tai,
In So Kweon, Multiview Photometric Stereo Using Planar Mesh
Parameterization (ICCV 2013, pp.1161-1168),
https://www.cv-foundation.org/openaccess/content_iccv_2013/html/Park_Multiview_Photometric_Stereo_2013_ICCV_paper.html .
DASHI differential owner adds finite centroid/slope separation on
restricted fixed-xy nonnegative graph height chart and exact free tangent
collision; real cone, continuous normal, numerical SVD proof remain
analytic, no kernel checked claim.

Next P0: use consumer-directed regional sparse solve rather than dense
whole-body extrapolation; compute unresolved tangent/normal coordinate
demands, add fullbright-derived matched material evidence with explicit
appearance variation and correspondence bounds, actual calibrated RAW
and light protocol including model-discrepancy validation, real atlas
cross-carrier and independent actual morphology. Personal ROM and
manufacturing remain independent gates. No new SLR or CI changes.


## 2026-12-09 — shared regional sparse inverse and canonical appearance matching

Recovered DASHI Geometry/SeaMeInItSeparatorGlueExact.Glue.Reopen, shared
trace and global readback, and Analysis/BlockSchurStructure. Existing
thermal/garment Schur socket is not itself a capture solver. Reuse
dashiRTX PR #6 caea98a1 PullIndex/PulledRow and retained source residual,
and the original direct_capture, photometric_capture, material atlas
and visibility owners. No new renderer, SLR or CI.

[Regional capture](../../src/smii/pipelines/regional_capture.py) extends
fit_direct_capture via face_regions (nonnegative integer label for each
original ordered face); absence preserves original dense local solver.
Each face observation has at most 9 scalar vertex DOFs. Compile the
original depth-cleared perspective residual/depth constraints and the
original two photometric tangent rows/normal cone into constant-width
local factors. Scatter each into a single shared global displacement
vector by original material vertex IDs; no copied separator state,
averaging or seam repair. Each original observation occurs once. Ridge
and unique actual edge differences are sparse factors, not duplicated
per region. All existing binding, support, separate holdout, original
camera, oriented-normal, visibility, displacement, stretch and
orientation checks remain on the complete supplied geometry. The regional
solver receives training only. Region labels are supplied, not optimized.
This is global sparse factor assembly/solve plus regional uncertainty
queries; not Schur elimination, multigrid, independent local solve or
incremental RTX edit cache. No measured whole-body execution.

Use column-scaled LSQR on the augmented sparse residual+regularization
system; if the converged candidate meets guarded cones, avoid nonlinear
iteration. Otherwise use scipy trust-constr with sparse analytic
constraint Jacobians and Hessians assembled from the same face factors.
For c=e cross f / reference_area, c_j=(E_j cross f+e cross F_j)/area,
c_jk=(E_j cross F_k+E_k cross F_j)/area. The squared normal cone is
c^T T c >=0, T=guard I-(I-n n^T)/sin(theta)^2, with orientation dot
n c >=0. Its Hessian is 2 J_c^T T J_c+2 sum_i (T c)_i Hessian(c_i).
Sparse augmented-system factorization; singular-Jacobian warning
refuses instead of accepting dense SVD fallback. Finite explicit
max_factor_entries estimates local factor sizes, not actual byte/RSS
or factorization-fill bounds. max_iterations caps LSQR and optimizer
iterations separately. LSQR or nonlinear failure refuses, not proof
of infeasibility; no general convergence/global optimum claim.

Regional uncertainty replaces dense whole-body SVD with selected
consumer adjoint proposals. Each normalized scalar measurement row
differs by at most 2 between admissible scaled states; each vertex
displacement block differs by Euclidean norm at most 2. For requested
coordinate t and any subset B of observation rows, take ANY w and
r=t-B^T w. Then
|t^T(u-u')| <= 2||w||_1+2 sum_v ||r_v||_2.
Multiply by D, cap by 2D. Select the union of observation region groups
incident to the requested vertex, retain ALL their column support
including separators; solve B^T w approximately by LSQR and recompute
actual residual. No exact stationarity or rank premise required.
Do not use ridge or smooth prior rows as observations. Unqueried,
unobserved and budget-exhausted coordinates retain 2D prior; combine
three coordinate bounds by Euclidean norm capped 2D. bound_vertex_ids
and max_bound_queries (default 96) select demand, in sorted vertex
order; not optimal global acquisition policy. No directed rounding or
interval proof. Rank fields are None on sparse route rather than
manufactured dense ranks. Scoped to existing fixed-reference nonfree
domain, same pose, externally justified measurement and D bounds.

[Appearance matcher](../../src/smii/pipelines/appearance_correspondence.py)
consumes supplied finite CanonicalMaterialRoster with exact reference
carrier hash, canonical observer target ID, original part UV stencils and
per-feature lower/upper canonical channel bounds. Reject exact duplicate
global material stencils. Query inputs are calibrated pixel/depth
envelopes and canonical intervals from the existing photometric inverse
or another admitted producer. No raw feature extraction or camera
calibration. For appearance compatibility intervals must overlap after
the declared channel discrepancy allowance. For candidate reference point
p0 and its barycentric displacement bound d, q0=R p0+t and possible
camera z lies in intersected declared and swept depth interval [low,high].
Necessary pixel condition ||L q0|| <= eps*high + ||LR|| d. Retain boundary
and all uncertain candidates. Base-pose visibility is NOT a swept miss;
only after singleton conditional identity do we perform reference
visibility/refusal. Every true candidate must belong to the complete
finite roster and satisfy the error model. No singleton authorization
when complete_roster=False, multiple/no candidates, duplicate query
claims or unresolved reference visibility; unresolved roster returned,
accepted subset becomes existing UVRGBView. A complete raster or
continuous mesh roster, actual feature detector, visibility of external
occluders and measured calibration are NOT established by the supplied
boolean. Candidate comparisons and UV/visibility counts charged;
quadratic candidate enumeration, no acceleration claim. Original inverse
performs final holdout and visibility. No automatic personal-body
authorization.

```plantuml
@startuml
skinparam monochrome true
rectangle "Calibrated fullbright intervals + complete finite material roster" as A
rectangle "Necessary appearance and swept perspective candidate tests" as C
rectangle "Unique conditional addresses / unresolved candidates retained" as U
rectangle "Original RGB and photometric face factors" as P
rectangle "Shared global sparse displacement / region labels" as S
rectangle "Original independent holdout and geometry gates" as G
rectangle "Requested regional adjoint rows + full residual" as B
A --> C
C --> U
U --> P
P --> S
S --> G
P --> B
@enduml
```

Local testing: final 42 passed in 3.74 s (11 new: 6 regional and 5
appearance, plus 31 prior addressed geometry/photometric), previous
20 acquisition tests passed in .85 s; total 62. Exact local/remote
blobs: regional_capture db7feec57124bdd24b9493a8e6f135564c8c9ff0;
direct_capture 8578a9fe94f3d1e41f488c2891223a45b41b27fc;
regional tests 45eb3e735cc21648b8f52d3912d1b78d044554d2;
appearance_correspondence 94d3f0473e7bdfa72f9ffd213ce7461683321a6f;
appearance tests 3beeb04e87c7999d0473ae36ce3e1f1abcabf989.
Connected 12x12 grid, 144 free vertices, 242 faces, 16 supplied
regions, 63 separator vertices, 484 training camera factors and
484 holdout observations, 432 DOFs, augmented sparse 8550 nonzeros
(2555x432 logical entries). Dense default refused. Unscaled LSQR
initial 1000-iteration budget refused; explicit 3000 cap with column
scaling reduced measured iterations 2025 to 542 in same fixture.
Max vertex error .069177095 mm, max heldout pixel residual
1.39520643e-7 px for noiseless 4–6 mm varying depth displacement.
Two selected vertices queried (6 coordinate solves), third retains
prior by cap. Active pixel/normal cones run sparse constrained route;
inconsistent data, factor budget and heldout-only normal refusal.
Independent finite differences of constraint Jacobian and weighted
Hessian, 40 seeded residual controls with 2-iteration proposals.
Previous normal fixture agrees with dense candidate to 1e-7m;
worst depth coordinate bound 100 ->16.71146 dense ->13.74689mm
regional pull; tangent prior remains 100mm. Visualization generated
and inspected. Appearance: 12 shuffled feature samples across
four cameras with different calibrated colour illumination recover
their supplied original material addresses, sparse inverse recovers
6/9/12 mm synthetic displacement to 1e-7m, unobserved fourth fixed.
Same broad geometry ambiguous without appearance, unique with
canonical interval; 100 randomized deformations/noisy pixel truth
retention controls, ambiguity/incomplete/duplicate/budget/target
mismatch refusal. No actual skin/phone or human reconstruction
accuracy inference.

Attribution: Christopher C. Paige and Michael A. Saunders, LSQR:
An Algorithm for Sparse Linear Equations and Sparse Least Squares
(1982), DOI 10.1145/355984.355989. Classical sparse factor assembly
and domain decomposition are not new DASHI claims. Formal existing
separator owner gains two original consumer-factor readbacks on the
same reopened carrier; differential owner reuses WeightedEnvelope
for both pulled observation and residual budgets, adds separator
non-descent/recovery, finite necessary candidate retention and
conditional singleton identity, uniform appearance collision.
Source-written, not Agda kernel checked; real norms, sparse machine
correspondence and calibrated visibility/appearance remain analytic
premises. Isolated local harness, no full checkout/installed suite,
licensed model, real atlas/captures or actual morphology acceptance.

Remaining P0: hierarchical sparse/block Schur or local preconditioner
and actual whole-body scale/mesh/capture budget; accelerate full-face
UV/visibility and candidate acquisition using exact old/new RTX support
laws; continuous or source-complete real image feature roster and
calibrated appearance intervals, actual camera/light protocol and
independent morphology acceptance, personal ROM and manufacturing.
No body promotion. No claim that sparse factor count proves end-to-end
speedup. Real numerical enclosure, kernel and complete integration
acceptance remain open.


## 2026-12-09 — square-root regional Schur elimination and demand readback

RTX donor inspected at native aa02671df1a7879f8a3fb5cacc4a50531d30bc81
RTX_P0_ROADMAP.md and formal f75d5ec184f33a0aff64a317cab5111f1b169745
Docs/roadmaps/RTXFiniteVisibilityFrontierP020261208.md, including
RTXCoherentTransportExact.PositiveSchurExact. Native pointwise surface
section bounds, same-scene parent meet and local equation probes retain
physical support, but still use a dense <=64-state coupled solve after
cut changes. The proposed recursive coarse/fine physical solve is not
assumed implemented. SMII uses the analogous separator geometry on the
existing sparse augmented least-squares system, not the optical fixed
point equation or its positivity certificate.

[RegionalSchur](../../src/smii/pipelines/regional_schur.py) factors the
column-scaled existing A on a fixed material carrier. Derive interiors
from free vertices incident to exactly one original supplied face-region;
all shared vertices are separators, all three coordinates together.
Verify actual sparse row supports: a row touching two different interior
blocks refuses. Separator-only rows remain. For each interior g on its
disjoint row support J_g, A_g=Q_g R_g is a full-column-rank thin QR.
For separator x_s, conditional interior minimizer
x_g=R_g^{-1} Q_g^T(b_g-A_{s,g} x_s).
By orthogonal decomposition the eliminated residual is
P_g(A_{s,g} x_s-b_g), P_g=I-Q_g Q_g^T. Compose the disjoint row
projections (identity on separator-only rows) into P. The reduced
least squares is min ||P A_s x_s-P b||^2, with operator and transpose
P A_s and A_s^T P. This is the square-root equivalent of the usual
normal-equation Schur complement, without forming A^T A on this route.
Global column scaling is undone after readback. Local QR and rank check
use f64; rank threshold 1e-12 on R singular values. Positive ridge in
the capture objective makes the exact augmented operator full rank
under nonzero scale, but ordinary f64 checks do not certify rank or
forward error. Standalone operator may have nonunique separator states;
no minimum-norm-in-full-space guarantee in that case.

Apply reduced separator operator matrix-free with LSQR; no dense Schur
matrix. Retain per-region Q/R and local separator slices on the fixed
operator object. A new RHS uses the same factors but a new separator
solve and new state. Partial readback of selected global coordinates
opens only requested interior blocks; repeated read within a state
reuses the local triangular solution. Separator-only read opens zero
blocks. This is conditional numerical readback after reduced LSQR
success, not an independent full-system error certificate. Full
readback checks original scaled stationarity
||A^T(Ax-b)|| <= 1e-10 ||A||_F (||Ax||+||b||).
Small residual alone does not certify forward error for ill-conditioned
systems. Treat factor as fixed (no mutation or operator-edit reuse);
new camera rows, weights, support or deformation linearization require
recompilation. No persistent cross-capture cache, local edit propagation,
or recursive separator hierarchy yet.

Existing fit_direct_capture accepts opt-in regional_schur=True with
explicit face_regions, max_block_dofs=384 and max_qr_entries=5,000,000.
QR entry budget charges 2*|J_g|*|i_g|+|i_g|^2 per block before factoring,
not LAPACK workspace or total RSS. Existing factor and visibility caps
remain. All interiors are reopened for final physical candidate and
original heldout/deformation/visibility/normal gates. Guarded-cone
feasible candidate uses reduced solve directly. Active cones fall back
to existing full sparse trust-constr (including its objective Hessian);
the Schur reduction is only initialization in that case. This is a
one-level fixed-linear-operator elimination, not a nonlinear condensed
KKT solver. Existing measurement-only regional adjoint uncertainty
unchanged; regularizer and solved representative do not become evidence.
Default existing sparse/dense paths preserved. No physical promotion.

```plantuml
@startuml
skinparam monochrome true
rectangle "Original sparse capture factors A,b" as A
rectangle "Disjoint interior row supports + shared separator" as I
rectangle "Retained local QR factors" as Q
rectangle "Matrix-free projected separator LSQR" as S
rectangle "Requested interior readback" as L
rectangle "Full original stationarity / candidate gates" as G
A --> I
I --> Q
Q --> S
S --> L
Q --> L
L --> G : complete readback for physical candidate
G ..> A : active cones retain original sparse solve
@enduml
```

Executed local tests: 47 passed in 7.08s (5 new Schur tests plus 42
previous geometry/photometric), 20 earlier capture/acquisition tests
passed in .86s. 30 random full-rank operators, transpose/projector
controls, 150 RHS solves vs independent dense lstsq (1e-10 absolute
test tolerance), separator-only/read-one-block/cached-repeat/full
readbacks, no-separator and no-interior cases, crossing interior row,
rank, QR and iteration refusal. Actual 144- and 324-vertex connected
capture fixtures compare previous sparse vs Schur route to 1e-8m,
with original heldout gates and active-normal fallback. No new
measurement assumptions. All four exact local/remote blobs:
regional_schur e58bcb6a72eefe2bc947c189e688700ca16555b3;
regional_capture 10abe971713aefd54ebbe09ebde30b6d13f41142;
direct_capture 88a84cc437b234232290c40e352ab9a78fff4f6f;
Schur tests e195fe6965f6734883fe0033425df8cd1814cc68.
Connected 144-vertex, 242-face grid, 16 regions, 432 DOFs ->189
separator DOFs, 243 eliminated, 16 QR blocks, 68487 charged QR entries.
LSQR iterations 542->287, max vertex error .069177095mm unchanged,
relative original stationarity 1.12793e-17. Single end-to-end sample
.356s old vs .420s Schur (with coordinate queries).
Connected 324-vertex, 578-face grid, 36 regions, 972 DOFs ->465
separator DOFs, 507 eliminated, 36 blocks, 142407 charged QR entries,
741->412 iterations, max vertex error .063848503mm unchanged,
max heldout pixel residual 1.38760e-7px, relative stationarity
8.70808e-18. Single timing .838s old vs 1.053s Schur (no coordinate
queries). Neither is runtime speedup: QR/projection overhead dominates
these cold synthetic timings. Visualization generated and inspected.
Isolated harness with extracted original material chart/geometry
functions, not whole installed checkout. No CI, Rust/Agda kernel,
licensed model or real capture run.

Prior art: Nikolaus Demmel, Christiane Sommer, Daniel Cremers,
Vladyslav Usenko, Square Root Bundle Adjustment for Large-Scale
Reconstruction (CVPR 2021), DOI 10.1109/CVPR46437.2021.01155.
DASHI existing SeparatorGlueExact and BlockSchurStructure owners
retained; SquareRootSchurExact extends scalar rational orthogonal
mass, cleared separator residual, fixed-operator signed RHS correction
using the same rational ring solver as RTX PositiveSchurExact. Proof
source written, no kernel run, no claim full matrix QR formally checked.

Next P0: recursive/coarser separator or preconditioned reduced solve
and retained old/new support-local operator updates (not assume reuse
on camera/weight edit), constrained KKT condensation with active-set
and original residual gates, actual whole-body performance and
visibility/UV indexing, real calibrated raw image and complete
material evidence, independently accepted personal morphology/ROM
and garment manufacturing. Shared architecture with RTX does not
require a shared physical operator or promote real evidence.


## 2026-12-09 — retained regional operator correction across capture edits

Extend the existing square-root regional Schur owner, following RTX's
retained signed equation correction and old/new support discipline.
No separate renderer or material carrier. The prior fixed-operator
restriction is relaxed only for exact local interior coefficient
agreement. For a revised augmented system A', b', projector P'
from the revised independent interior QR blocks, and retained
separator s0, solve

min_ds ||P' A'_s ds - P'(b' - A'_s s0)||^2,

then s'=s0+ds. This is the new equation residual at the old separator,
not a solve of the change in RHS alone. In particular, for the full
stationary equation Hx=b, the residual identity is
H'(x+dx)-b'=(Hx-b)+(H'-H)x-(b'-b)+H'dx; retain the old residual.
Reopen every requested interior using the NEW RHS and separator slice.
A local edit may change remote displacement through coupled separators;
unchanged factor is not unchanged solution.

RegionalSchur(previous=...) requires identical ordered column
ownership. The new canonical CSR is copied, zero-eliminated and
sorted; recompute actual row incidence and reject rows crossing
independent interior blocks. Reuse old Q/R only when ordered local
interior matrix shape, CSR indptr, indices and values compare
exactly equal. Row locations may shift on insertion/removal, but
ordered local coefficients must agree. Changed separator columns
do not alone invalidate interior QR. Always construct the new
separator slices and row projection. Rank and full QR storage
budget still enforced (including reused factors); changed blocks
get the original QR/rank gate. Arrays protected from accidental
mutation; no arbitrary mutation of exposed Python objects or
concurrent use supported. No stale support inference from labels.

SchurCaptureResident is an opt-in serial caller-owned in-memory
cache for fit_direct_capture(regional_schur=True, face_regions=...,
schur_resident=resident). Key includes reference ordered carrier hash,
D, free vertex IDs; ownership must also agree, otherwise cold stage.
Recompute column scales for the new system and transform retained
separator coordinates old_s/old_scale*new_scale. Stage an independent
factor/state; publish a new resident generation ONLY after all
existing original reference/fitted camera, normal, geometry and
heldout gates and uncertainty outputs succeed. Refusal preserves
the previous snapshot. Exact complete scaled operator, scale and RHS
equality skips separator LSQR (new isolated readback state); still
bind, assemble, inspect support, reopen full candidate and validate.
The resident stores the least-squares initializer, not the constrained
optimum or certified physical geometry. Active cones still run the
original full sparse nonlinear solver even on unchanged replay.
No cross-process persistence, arbitrary topology edit reuse, row
incremental acquisition, or recursive separator solve.

Algorithmic error diagnostic on the unscaled augmented system:
H=A^T A >= D^2 ridge I by the explicit ridge rows. With unscaled
dimensionless initializer u and exact regularized LS optimum u*,
||D(u-u*)|| <= ||A^T(Au-b)||/(D ridge).
Return initializer_error_bound_m (or None for nonfinite result).
This is a real-arithmetic residual-to-regularized-solution bound
evaluated in ordinary f64; not a machine-certified bound, not a
physical uncertainty or a nonlinear constrained optimum bound.
Measurement-only uncertainty and all promotion rules unchanged.

```plantuml
@startuml
skinparam monochrome true
rectangle "Accepted previous initializer / QR factors" as Old
rectangle "Edited original observations / new sparse factors" as Edit
rectangle "Exact interior CSR block comparison" as Eq
rectangle "Reuse unchanged / factor changed blocks" as QR
rectangle "New projected residual at retained separator" as R
rectangle "Coupled separator correction + new interior readback" as S
rectangle "Original geometry / holdout / normal / visibility gates" as G
rectangle "Publish resident generation" as P
Old --> Eq
Edit --> Eq
Eq --> QR
QR --> R
Old --> R : rescale old separator
R --> S
S --> G
G --> P : only on success
G ..> Old : refusal keeps previous
@enduml
```

Executed 51 focused RGB/depth/photometric/regional tests in 9.54s
(4 new + 47 previous) and 20 prior capture/acquisition tests in .83s;
71 total. 20 random full-rank four-region operators, 100 edits
(RHS, separator coefficients, interior coefficients, append/remove
rows), warm vs cold and independent dense least squares, all
agreement within 1e-10 absolute test tolerance. Reused Q object
identity, distant interior changes and old solution exact readback
controls. Cross-region support, rank and ownership refusal, invalid
initial separator. Actual connected 144-vertex fixture edits first
training pixel by .002px, 15/16 QR blocks reused, 1 rebuilt; 274
separator iterations vs 328 cold edited. Initial 287 iterations;
exact unchanged replay 0 separator iterations / 16 reused blocks.
Single end-to-end samples initial .3834s, retained edit .3759s,
cold edited .4122s, repeat .3251s; no robust runtime speedup claim.
Peak displacement difference .16364962mm, far-edge max
6.68535e-6mm, warm/cold max vertex discrepancy 1.23014e-10mm;
heldout max .004000101px. Retained initializer relative stationarity
5.89653e-18, real-arithmetic ridge diagnostic 5.04849e-9m.
Original geometry/holdout gates pass; corrupted holdout and QR budget
refuse with unchanged resident generation and snapshot. Active normal
test retains nonlinear solve even when no new separator iterations.
Visual correction map generated and inspected. Synthetic fixture only.
Exact local/remote blobs regional_schur e24edc6e984ea4309e5218fd5be6bbf8b5c5fdd2,
regional_capture 041a18e8ac3a23b753a20f351120a364ed18e744,
direct_capture 53c1c8dce8cc682d5cb4bccc65dd7f8c0be787bd,
test_retained_schur 517160b59b3ad4dab4a017b1d558e601de79b765.
Isolated local harness, no complete installed suite, licensed assets,
actual capture or Agda kernel. Existing square-root prior art
Demmel et al. 2021 and LSQR Paige/Saunders 1982 retained.

DASHI existing SeparatorGlueExact.SquareRootSchurExact adds scalar
rational edited-equation and projected correction residual identities;
FixedInteriorReuse is equality transport of a factor-validity premise.
No claim matrix QR, positive ridge bound, floating implementation or
kernel verified by these finite identities.

Next: actual recursive separator hierarchy / preconditioning and
demand-limited correction with an explicit full residual bound; avoid
global CSR/UV/visibility acquisition under exact changed-support
laws, not merely local QR counts. Condensed active constrained solve,
whole-body runtime and memory, actual real atlas/calibrated RAW and
lighting, independent personal morphology, ROM and manufacturing.
No real-body promotion, SLR or CI.


## 2026-12-09 — recursive square-root separators and tolerance-limited correction

Extend existing regional_schur and SchurCaptureResident using the RTX
coarse/fine equation-retention principle, not a new optical model.
At each level independent interior thin QR gives the projected system
B=P A_s, c=P b, P=I-Q Q^T on each disjoint actual row support. Form
local projected columns only on their actual separator support; retain
separator-only rows. No global dense normal equations in this route.
Then repeat on the surviving column IDs with nested material ownership.
The exact minimized objective at every retained state equals the
reopened objective, by orthogonal decomposition and full-rank interior
QR. Compose minimization and reverse readback. Recheck stationarity
of each reduced system on reverse readback and the original system at
the final candidate. Real identities do not certify floating QR rank,
conditioning or forward error.

schur_refinement.py: projected_columns charges local projected
row-by-column entries before dense projection; stores sparse result,
retaining even tiny nonzero coefficients (no heuristic dropping).
nested_separator accepts ownership arrays on the original columns,
restricts them to surviving IDs, skips no-op levels without changing
column mapping, verifies actual cross-interior row incidence via
RegionalSchur. Aggregate projected and QR entry budgets, including
reused QR; per-block dimension bound. These are logical entry budgets,
not process RSS/workspace or factorization operation caps.
Root may retain separator LSQR or eliminate its entire small remaining
block by QR. Zero root separator LSQR iterations is NOT zero solve work.
Current projected system retains original row count at every level;
does not yet compress the orthogonal complement into fewer rows.
No guarantee that given partition yields low fill, fast root or
a feasible budget; no general 369 partition optimality claimed.

fit_direct_capture opt-in parent_regions (up to 8 arrays on original
faces, each child region must have exactly one parent), with
regional_schur=True and explicit face_regions. Fine and parent
separator assignments derived from actual incident face labels;
actual projected support rechecked. max_projected_entries default
5,000,000. The caller supplies the hierarchy; synthetic test groups
3x3 cells into 9x9 patches and a root. Shared vertex DOFs never copied.
SchurCaptureResident stages upper factor objects keyed by surviving
original column IDs; reuse only if owner roster agrees and actual
ordered interior CSR matches, via the existing equality check.
Changed separator coefficients or local interior projections can
rebuild ancestors while unaffected siblings retain Q/R. Still form
all reduced projected blocks on each nested solve; not support-local
coefficient acquisition. A bounded-correction stage can discard
retained upper factors; no automatic cross-policy upper reuse guarantee.
All previous original camera, normal, geometry, visibility, holdout,
and atomic resident publication gates unchanged. Active cones still
use full sparse constrained solve; hierarchy is initializer only.

Optional initializer_tolerance_m>0 requires caller's resident and Schur.
For warm separator s0 on revised operator, reopen interiors, compute
full gradient on ORIGINAL unscaled augmented least-squares system
using column scale transport. By positive explicit ridge, physical
initializer distance to exact regularized LS solution is bounded by
||A^T(Au-b)||/(D ridge). First check old separator with new interior
readback. Otherwise rank separator coordinates by absolute projected
gradient, deterministic stable order, grow requested subset sizes
3,9,27,... up to max_local_separator_dofs (default 81). Solve only
selected projected columns, retaining other coordinates at old values.
Each proposed candidate reopens all interiors and checks full original
residual bound, including omitted coordinates. Nonfinite bound refuses;
failure to meet tolerance within local active/iteration/projected-entry
budget falls back to complete coupled (nested if supplied) solve.
Restricted iteration/fill budgets aggregate across local trials;
fallback has its separate original budgets. Failed trial work is not
included in final successful route's iteration count. This is a
heuristic ordering with a full-residual acceptance gate, not optimal
regional scheduling or support-local traversal. The error diagnostic
is evaluated in ordinary f64, not a directed-rounded certificate.
Tolerance pertains to regularized initializer, NOT anatomical
uncertainty, physical accuracy or constrained optimum. Measurement
uncertainty unchanged. Bounded state never replayed as exact, tolerance
must be rechecked or exact solve redone. Original physical gates
may still refuse a bounded initializer.

```plantuml
@startuml
skinparam monochrome true
rectangle "Edited original augmented capture equations" as A
rectangle "Retained fine factors and actual row incidence" as F
rectangle "Projected separator / parent QR" as P
rectangle "Bounded root solve" as R
rectangle "Reverse nested readback" as B
rectangle "Warm restricted correction (3,9,27,...)" as C
rectangle "Full original initializer residual budget" as E
rectangle "Original constraint / visibility / holdout gates" as G
A --> F
F --> P
P --> R
R --> B
F --> C
C --> E
E --> P : unmet tolerance
E --> G : admitted approximation
B --> G
@enduml
```

Executed isolated local tests with OPENBLAS_NUM_THREADS=1: 58 passed
in 15.15s (7 new, 51 previous) and previous 20 acquisition tests
passed in .86s; total 78. Exact matched local/remote blobs:
schur_refinement 20bda63fccf52ec0b8273ea323abd229f38fcd1f;
regional_schur f5f8a4183a9bfeb7585cc5196d07d7a29f62112e;
regional_capture a4a7544da81b9e5170c37aaa5d21061e49e30928;
direct_capture 4fe5547dcfd5dcfda1088be02f16762e988a84ba;
test_schur_refinement 19a4b47c2646d940da10cf573300696ed08037a9.
40 seeded projected-column and three-level independent dense lstsq
comparisons (1e-10 absolute test tolerance), skipped no-op level
control, exact reuse of upper factors after edits, restricted
three-coordinate correction in six-coordinate independent toy,
refusal when another omitted coordinate is edited under same cap,
loose tolerance zero-coordinate admission, actual capture unchanged
bounded replay and tightened exact policy, holdout rollback, active
normal fallback, hierarchy and fill budget refusals. Actual connected
144-vertex fixture 432->189->69->0 remaining separator DOFs with
16 fine, 3 parent interior blocks and 1 root; 164778 projected and
762318 charged QR entries. 324-vertex fixture 972->465->105->0 with
36 fine, 4 parent and 1 root; 429678 projected and 2485134 charged
QR entries. Root QR handles remaining 69/105 DOFs; no root LSQR.
Max coordinate differences vs one-level 1.592e-11m and 1.060e-11m.
Relative original stationarity 9.9515e-18 and 7.5137e-18.
Single end-to-end single-thread samples one-level .41845s vs nested
.38683s, and 1.10434s vs 1.00870s respectively. Not robust timing,
no scaling claim; larger QR storage and root cost explicitly retained.
Local .002px edit: 144 fixture reuse [15,2,0] of [16,3,1];
324 fixture [35,3,0] of [36,4,1], warm agrees with cold edited.
Synthetic visualization generated and inspected (155 shared fine
vertices, 35 coarse in 324 fixture). No edited actual capture
restricted nonzero correction admission demonstrated: the bounded
nonzero example is the independent six-coordinate model; actual
capture bounded replay is unchanged equations. No real camera,
licensed asset, whole-body measurement or installed checkout run.
Prior art inherited from Demmel et al. 2021 square-root bundle
adjustment and Paige/Saunders LSQR. No claim of new QR or nested
dissection mathematics.

DASHI existing SeparatorGlueExact adds NestedMinimum: compose lower
bounds and realizing readback, yielding global minimizing witness
from a coarse minimizer; FullResidualBudget finite additive bound
and omitted residual counterexample. Source written, kernel not
checked. Continuous QR and ridge residual norm theorem, real
measurement soundness and numerical enclosure separate.
Remaining: compact complementary-row factors and nested root
preconditioning, support-local projected block acquisition and actual
real whole-body scale, meaningful bounded corrections under realistic
conditioning, condensed active nonlinear solve, real raw-image
material atlas/camera/light acquisition and independent personal
morphology, personalized ROM and manufacture. No CI, SLR or
physical promotion.


## 2026-12-09 — complementary rows and triangular separator panels

Extend existing RegionalSchur and nested_separator. For disjoint
interior block A_i=Q R, retain original thin Q/R for interior readback.
The local orthogonal complement maps residual to Q_perp^T(A_s s-b);
its squared norm equals that of (I-Q Q^T)(A_s s-b). Re-factor the
existing thin Q using packed Householder reflectors (dgeqrf), apply
the transform to local active separator columns AND RHS (dormqr),
retain trailing rows only. Never materialize full Q_perp. A square
full-rank interior has no residual complement. Rows not touched by an
interior are preserved unchanged. No coefficient thresholding.

Further exact panel compression: for a complementary local tall
matrix C and RHS d, QR C=U T, retain triangular T and the leading
coordinates of U^T d. The squared norm of remaining RHS coordinates
is a constant independent of the separator. Combine the constants
from disjoint panels by Euclidean norm and retain one coefficient-free
row when nonzero. Thus the ENTIRE minimized objective, not merely
its minimizer or stationary equations, is preserved in real arithmetic.
Second QR requires no full-column-rank assumption; original interior
elimination still requires its existing rank gate. A completely
separator-free tall panel contributes its constant residual. No
missing residual is silently zero. Recheck original full stationarity
during reverse readback as before. Ordinary f64 LAPACK, no interval
or rank certification, possible refusal/roundoff/underflow.

New compact_schur.py helper and optional nested_separator(compact_rows,
compress_panels), preserving old projected mode. fit_direct_capture
separator_row_mode='projected' (default), 'complement' or 'panel';
nondefault requires explicit regional Schur and parent_regions.
Existing original binding, nonlinear, holdout, uncertainty and staged
publication code unchanged. Active constraints still use the full
sparse nonlinear optimizer; this is initializer only. Warm
bounded-correction may bypass nested compression as before. Upper
QR retention continues only on actual ordered CSR equality and
matching ownership; compact panels themselves are rebuilt globally.
No support-local panel acquisition or persistent Householder cache.
The constant row may change with RHS; no inferred coefficient reuse
across representations. Aggregate max_projected_entries charges
local reflector/panel storage estimates (including secondary QR);
different accounting from old projection, not direct comparable
operation counts or RSS/LAPACK workspace. Existing QR entry and
block dimension caps remain. Report row_sizes, nonzeros_by_level,
compact_rows, compress_panels in refinement diagnostic.

```plantuml
@startuml
skinparam monochrome true
rectangle "Original regional QR and separator panel" as A
rectangle "Packed orthogonal complement: trailing rows" as C
rectangle "Optional tall-panel QR" as T
rectangle "Triangular separator rows + constant residual" as R
rectangle "Next parent factor / root" as P
rectangle "Original interior readback + stationarity + capture gates" as G
A --> C
C --> T
T --> R
R --> P
P --> G
A --> G
@enduml
```

Executed local exact-source isolated operator tests only:
9 passed in 5.91 s, 40 random full-rank nested systems with 200
objective comparisons and Gram checks, 40 rank-deficient separator
panels with 200 objective comparisons and zero-separator constant
controls, square and empty cases, budget refusal, 144/324/576-vertex
independently assembled two-camera depth-cleared perspective factors
with the same ridge and unique mesh-edge regularizer. Compare against
previous nested projection and one-level matrix-free separator solve,
warm .002px-equivalent coefficient/RHS edits and cold readback.
The new tests use independent sparse factor assembly, NOT PartUVAtlas
binding or actual direct_capture invocation. No full installed
regression, camera/normal/holdout gate execution this round. Added
direct-capture panel/holdout rollback and active normal integration
regression source in test_schur_refinement.py, NOT executed here.
GitHub DNS unavailable in local container, no complete checkout.
Matched locally executed exact blobs:
regional_schur f5f8a4183a9bfeb7585cc5196d07d7a29f62112e (unchanged);
compact_schur c7bb96ca9032c06ae02f62c70eb7da4a1570de08;
schur_refinement 2eca0df3181ad8dbcae1efa94cadec1a4df25bf5;
test_compact_schur a21135f9bdf8344661cdb80134d58e033829ac32.
Remote integration blobs regional_capture af0ab9d5677ca04a9ab6dbe11f4807577b95bd09,
direct_capture 86b3239c6cbcb595281ca0c7cf3015ad6c0b48f6,
integration tests 883705b9dd71fa3beb60f4dcb381886a0cf6ea96
(source-written, not local full pipeline executed). Earlier 78
focused tests are historical, not rerun or added to new count.

Independent operator measurements (OPENBLAS_NUM_THREADS=1,
median of five nested solves and full readbacks, excludes initial
fine factorization, input assembly, atlas/visibility and physical
gates; no end-to-end timing or actual memory claim):
144 vertices 432->189->69->0 remaining DOFs. Root rows original
2555, complement 2192, panel 337; root nnz 114159 ->3450.
QR entries 762318 ->681984 ->230022. Median .062909/.037910/.014628s.
324 vertices 972->465->105->0. Root rows 5987 ->5120 ->493;
root nnz 304095 ->6309. QR entries 2485134 ->2211336 ->644622.
Median .134284/.115937/.037321s. New projected work charge 960302
vs old 429678, includes two transform panels and reflector estimates;
not a claim all work reduced proportionally.
576 vertices 1728->861->276->0. Both old projection and complement
alone refuse existing 5M QR-entry/384-block budget; panel route
10859->4236->1324 rows, QR entries 1597098, projected charge 1835438,
median .079666s. All max metric coordinate differences vs old
one-level solver <1.6e-11m, synthetic numerical agreement only.
Edited factor reuse 144 [15,2,0] of [16,3,1], 324 [35,3,0] of
[36,4,1], 576 [63,8,0] of [64,9,1]. Root properly rebuilds.
Visualization generated from measurements and inspected. Established
orthogonal QR and square-root marginalization prior art retained
(Demmel et al. CVPR 2021; Paige/Saunders LSQR 1982); no novelty claim
for QR or nested dissection.

DASHI original SeparatorGlueExact adds PanelResidualExact.splitTwoRows
cleared rational squared residual identity and ConstantResidualMinimum
finite Nat cost offset equivalence and omitted constant counterexample.
Source-written only, no Agda kernel. No full matrix QR or LAPACK theorem.
Remaining: actual direct-capture installed execution, support-local
retained triangular panels and RHS transforms, bound realistic
connected edited corrections, condensed active nonlinear solve,
whole-body scale, raw image/atlas/calibration and independent
morphology, actual ROM and manufacturing. No SLR, CI or promotion.

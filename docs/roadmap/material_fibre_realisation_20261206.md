# Material-fibre and morphology realization — 2026-12-06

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

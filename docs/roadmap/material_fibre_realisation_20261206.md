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

## Proof -> native implementation -> existing glue

- Agda [PR #1578](https://github.com/chboishabba/dashi_agda/pull/1578),
  head 318d5bfd248c89c6596aa2a6b51aceaecc8f39f0:
  material-address and ordered seam reopening, face/side non-descent,
  oriented tangent/normal residual involution, derivation of triangle
  reopening and shape invariants. Source written, kernel unchecked.
- SLR [PR #87](https://github.com/chboishabba/slr/pull/87),
  head 68c8214c6ff87cf996f08408f9f45acf90d162e0:
  sl-core smii_material_transport, native slr-smii-transport binary;
  six Rust unit tests written, native build/run not executed in this
  environment (no compiler). Barycentric acquisition plus local residual,
  same-frame reopening, explicit same-ordered-connectivity transport,
  shape statistics, paired NN comparison, ordered seam entries and
  unresolved cross-face paths; no inferred anatomical registration.
- SMII scripts/diagnose_material_transport.py: NPZ/JSON adapter only,
  bounded subprocess and exact input hash verification. Result is
  diagnostic-only, not a replacement for CorrespondenceReceipt authority.

Build the SLR branch locally with the existing workspace toolchain, e.g.
`cargo test -p sensiblaw-core smii_material_transport` and
`cargo build --release -p sensiblaw-cli --bin slr-smii-transport`.
Then run existing SMII environment:

```sh
python scripts/diagnose_material_transport.py \
  --native /path/to/slr/target/release/slr-smii-transport \
  --a outputs/afflec_demo/afflec_body.npz \
  --b outputs/suits/afflec_body/base_layer.npz \
  --shape-only --output outputs/material_transport/shape.json
```

For a same-frame comparable pair, omit --shape-only; add --a-seams and
--b-seams only for reports bound to the exact meshes. No registration,
orientation normalization, seam re-solving or cross-face surface path is
fabricated. Use existing render_variant_orbits / render_vertex_map_orbits,
explicit anatomical frame, and independent CAD inspection on each stage.
No production consumer is authorized by this diagnostic.

## Whole-product frontier and next connected tranche

Acceptance specimen is the actual suit, not factory infrastructure.

| Requirement | Existing constructor / implementation | Actual remaining acceptance |
|---|---|---|
| Provider-independent capture | BodyCarrierReceipt v2; SMPL-X bootstrap | Synchronized calibrated body, image residuals and independent morphology on fresh assets; provider adapter must preserve landmarks/atlas/uncertainty |
| Body / ROM correspondence | MeshMorphologySeamProtocol, CoarseFineReopening; native diagnostic above | Same-source neutral and posed checkpoints; explicit units and pose; shared material atlas across remesh; actual A/B native seam paths and transported path comparison |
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
curated P3. Reuse existing transport/ROM constructors and native module;
attach material coordinates at the generating/remeshing operation rather
than pretending nearest surface registration provides identity. Execute
both historical solve directions on calibrated comparable carriers; solve
native physical-domain strategy A remains provisional production default.
Then evaluate fields and panels on that same promoted carrier. No
weakened threshold or extra receipt-only task.

## Local execution evidence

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
- No licensed fresh SMPL-X assets, native Rust/Agda executable, Blender,
  or exact historical run-directory seam artifacts are available in this
  execution environment. Keep all claims diagnostic.

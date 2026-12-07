# SMII: personal carrier, ROM demand, emergent garment realization

2026-12-07. Consolidated product contract; not a new architecture, proof-kernel check or executed acceptance. Read with CONTEXT.md, docs/rom_definition.md, docs/rom_levels_spec.md and the existing material-fibre phase ledger.

## Product intent

An inclusive, repairable, modular scan-to-fabrication platform for personalized soft and rigid wearables, heating/cooling, support and protective systems. Minimal user media instead of manual anthropometry; home fabrication where feasible, industrial and advanced textile alternatives where available. Humanitarian climate adaptation and bulk affordability (under USD 100 as a target for the humanitarian configuration, not specialist PPE), sustainability and independent safety validation remain controlling objectives. User-controlled fit, standoff, appearance and functional modules are design inputs, not presumed normal anatomy.

Three independently inspectable results:
1. faithful personal baseline geometry;
2. reusable personalized ROM/material-demand operator;
3. freely derived garment topology and manufacturing realization.

A change of task or fabric must not change the person's baseline identity. A change in cut must not redefine the ROM corpus. It may change the evaluated material/contact response. No body-fitting defect licenses downstream geometry fabrication; independent controlled carriers may still be used to develop Results 2–3.

## Result 1 — PersonalBodyCarrier

CaptureProvider returns C_i=(M_i,T_i,sigma_i,epsilon_i,R_i): reconstructed surface or intermediate representation, appearance/normal evidence, scale/alignment, uncertainty and provenance. Use existing capture tools (SMPL-X bootstrap, photogrammetry, NeRF/Gaussian reconstruction, scan/LiDAR); no requirement to reinvent a capture model. A splat or radiance field is not itself a calibrated manufacturing surface.

PersonalBodyCarrier contains the accepted baseline M_user, material/anatomical atlas, physical units, available articulation/rig, uncertainty and BodyCarrierReceipt. SMPL-X is an optional anatomical/pose regularizer, not truth. Fusion must preserve observed topology, asymmetry, actual anatomy and local confidence; do not force missing limbs, prostheses, postoperative geometry, unusual proportions or soft tissue into the template. A topology bridge is a partial typed correspondence with coverage, orientation, residual and consumer-specific bounds, not a presumed inverse. Separate body material identity from garment material identity and their possibly many-to-many contact relation.

Existing Gate 0 thresholds are diagnostics under their declared policy, not population-wide definitions of valid anatomy. Historical goblin rejection remains in force despite earlier receipt promotion. Disconnected image gradients and prior-only replay are known RCA; corrected differentiation is necessary, not sufficient. Do not equate a beta magnitude or crown proxy with an anatomical verdict. Independent consumer accuracy and appropriate extra observations resolve uncertainty. Feet, hands and other insufficiently resolved sites may use dedicated subcarriers and explicit overlap/interface maps. Footwear requires foot/plantar geometry, gait/contact, terrain and material evidence, not just a scaled terminal body mesh.

Deliverable: one accepted baseline body and its explicit coordinate/uncertainty interfaces, with real-asset reference comparisons.

## Result 2 — personalized ROM and material-demand object

ROM is the accepted derivation language over ternary scoped edits, with state decoding, PDA stack, anatomical coupling debts (SCAP/CLAV etc.), history and empirical strata. Reuse corpus/operator across personal carriers; specialize rig, joint bounds, contact, anatomy and task measures. Do not average posed embeddings. Corpus observations constrain/prune/weight procedural sampling; absence alone is not impossibility. L0 single joint, L1 coupled pairs, L2 task/trajectory, L3 consumer-relative convergence (not universal completeness). Infer recurrent coupling structure where supported, retain typed bootstrap coordinates until validated.

Let gamma be an admitted motion history, q its decoded state, x a persistent body address, m a candidate fabric/composite parameter vector, h history and environment. Evaluate kinematic metric/deformation and load/clearance requirements, then the coupled material response:
  f(x,gamma,m,h) = B0(x) z_f(gamma,m,h) + r_f(x,gamma,m,h).
K_ROM provides admissible movement features; K_fab material response features; B0 is a carrier-specific surface projection shared across field consumers. The coupled coefficient evaluator need not be separable or linear. Mass-weighted orthonormal basis gives z=B0^T W f; otherwise solve the Gram system with appropriate rank handling. Scalar material pullback preserves labels; tensors and vector directions require the correct tangent transport. Basis/ROM receipts bind actual carrier, sampling and coefficients. A compressed field may be reused only with its consumer-specific residual and applicable physical domain.

Retain the normalized task measure, signed weighted movement contributions, peaks/ties, uncertainty, joint correlations and history. For linear reconstruction the mean commutes with B0; peak, variance, contact and threshold decisions require appropriate sample-wise reduction and residual bounds. The existing FD sensitivity is a kinematic proxy, not pressure in Pa or tension in N/m. Distinguish demands/target limits independent of final garment from predicted pressure, shear, slip and friction conditional on the material, ease, seam and assembly. Thermal load, dynamic standoff, soft tissue motion, support requirements and user-selected silhouette are first-class; only calibrated physical solvers/measurements authorize their physical predictions. No direct inference of musculoskeletal disease or clinical support prescription from shape alone.

Deliverable: pointwise queryable, reusable demand/response operator on the accepted personal carrier, not a fixed garment or a single averaged mesh. It can drive textile support, cooling, padding, orthotics, footwear and hard-shell clearance. Existing three-kernel, typed hyperfabric, weighted reduction and consumer-descent proofs are the owners.

## Result 3 — emergent seam topology and physical manufacturing

Unknowns: garment material domain, seam set S, panels/closures, planar charts U, material/rest metric, grain, thickness, stiffness, pretension, preferred curvature, standoff, allowance and module interfaces. No prescribed panel count, named anatomical seam route, panel shape, symmetry, or required anchor number. Mandatory functional openings/attachments and user-specific risk constraints remain valid. Conventional glove wraps, wetsuit seams, DensePose anatomical charts and legacy measurement-loop layouts are seed competitors, not final topology. DensePose UV charts are correspondence coordinates, not cutting patterns. Separate closure/entry solver from structural seams; route both under coupled constraints.

Cut face adjacency along dual edges of S to obtain candidate components. Materialize actual cut mesh with duplicated oriented boundary incidences (a nonseparating cut can change topology without changing component count). Connected components alone do NOT prove disks. For disk-chart backends require connected orientable 2-manifold with valid vertex links, one boundary cycle, Euler characteristic 1, and verified source coverage/seam incidence; other multiply connected planar pieces require an explicit compatible backend/process. Require injective nonoverlapping planar realization, not just positive triangle orientation or convex-hull outline. Reconcile paired seam curves with length/ease and orientation, notch/allowance geometry, stitch/tool constraints and assembly order. Cut count and location emerge, within transparent fabrication/search budgets.

Derive pressure/chafe/slip exclusion sets from personal fields and user/physical policy, not universal named zones. Require the physical footprint of each seam including stitch reinforcement/allowance under motion to avoid prohibited regions. Distinguish high support demand from prohibited seam pressure. Field discontinuities and low-risk corridors propose cuts; no discontinuity automatically mandates a seam. A material transition can accommodate demand without a cut.

Use joint garment objective over feasible designs: comfort, longevity, motion/support/thermal requirements and material-relative distortion, with fabrication accessibility, complexity (MDL), cost and waste. Hard safety/manufacturing bounds cannot be compensated by a good aggregate score. Optimize whole garment coarsely, then refine. Existing graph shortest-path/mincut/PDA, BT369, materialized operator tree and LSCM/xatlas candidates serve a variable-cardinality search, including additions/removals, rerouting, merge/split and shaping. Recompute fields via seam feedback Pi_S; the historic <=3 round stop is a bounded acceptance policy, not a convergence theorem. Refuse/diagnose unpaid obligations. Do not assert global optimum from bounded beam search.

Shaping: Delta g is a common rest-metric accommodation coordinate, not a universal description of every textile operation. Darts, ease, pleats, gussets, seam movement and variable knit can affect topology, rest metric, constitutive stiffness, curvature, pretension, thickness, heat transport separately. Select from available fabrication processes: home sewing first where feasible, industrial, then specialized weaving/knitting. A machine-inaccessible solution cannot silently substitute for a sewable one. Grain/anisotropy and standoff are fields. Evaluate assembled material deformation F and its metric F^T F relative to intended rest configuration and constitutive law; UV score alone cannot certify pressure/friction. Seam allowance is an ordered boundary field for construction, uncertainty and reinforcement, not an arbitrary offset of vertex order.

Deliverable: editable 3D garment/assembly and real cutter-ready 2D SVG/PDF/DXF with oriented seam interfaces, labels, grain, shaping and cut geometry; rigid/module outputs via appropriate CAD formats such as STL/STEP. Chain existing SeamCost, SolverPromotion, CutTopology, MetricCorrection, PanelUnwrap, Manufacturing and FinishedSeam/Assembly receipts. Independently validate actual wear, ROM, friction/pressure, thermal, fatigue, safety and hardware before specialist deployment. A receipt is evidence only within its stated validated semantics.

## Pointwise and bidirectional closure

Every manufactured material address must reopen source address/interface, movement terms/weights, basis/residual, material evaluation, local objective contributions, selected topology and flattening/shaping/allowance. Inserted material, gaps and modular interfaces get their own typed addresses. Shared body coordinates are not unique garment identity. Exact arithmetic readback is distinct from global design causality: replay materialized feasible alternatives for counterfactual seam/material decisions and retain selected objectives/constraints. Continuous maps require correct differential/adjoint transport; discrete operations require actual alternate evaluations. Coarse/fine residuals remain available to downstream consumers.

## Proof -> implementation -> run

| Payment | Existing owner | Terminal evidence |
|---|---|---|
| Capture | PR #71 multiview, differential hyperfabric, morphology calibration, BodyCarrier v2 | accepted actual baseline and bounded local consumer uncertainty; no goblin |
| ROM | PDA/cocycles, L0-L3, sampler_real, material fibre | body-specific admitted sweeps, actual parent-relative rig, contact and residual coverage; no flailing |
| Coupling | three-kernel formalism, B0, pointwise reduction, textile mechanical fibre | calibrated field/response operators with consumer-specific bounds |
| Topology | AdaptiveWearableCompiler, BT369, existing seam solvers | whole-domain variable-cardinality candidates with hard footprint gates and measured feasible comparison |
| Charts | typed pants interfaces, metric correction, materialized tree | actual cut topology/disk or permitted planar topology, injective charts, oriented matching, P0 distortion/P2 foldover discrimination |
| Manufacture | textile/Jacquard and existing manufacturing/physical closure | actual accessible fabrication package and reconstructed assembly, calibrated physical validation |
| Modules | adaptive deployment and original platform roadmap | cooling/heating, support, footwear, protection, sensor/controller and safety validation |

Source basis: original seameinit archive (Nov 2025, pp. 16–18, 174); Three-kernel coupling for ROM (Jan 2026, pp. 1–5, 9–12, 19–20); Branch · Three-kernel coupling for ROM (pp. 148–178, corpus and L0–L3); seameinit latest (May 2026, pp. 182, 186, 212–218, 225–241); DensePose UV map generation (pp. 1, 23–25); UV unwrapping explanation (pp. 1–6); Auto-rigging cloth simulation (pp. 3–5); Glove seam optimisation papers (pp. 3–7); Next-Generation Adaptive Suit Platform — Vision and Roadmap (pp. 1–5). These archives document intended design and historical reports, not independently verified empirical claims or the present state of SOTA. Current user clarification supersedes early fixed-count/anchor and vertex-disjoint panel assumptions.

This contract does not claim any new implementation, proof checking, asset run or physical certification. Use existing Agda and SMII owners; no SLR dependency. Resolve actual source gaps before asking for production run.

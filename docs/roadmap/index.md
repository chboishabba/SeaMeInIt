# SeaMeInIt Roadmap Index

**Controlling product specification:** [Three-result product contract](three_result_product_contract.md). It reconciles the original design archives with the three independent results. The phase ledger below is implementation/evidence status, not a replacement for the product contract.


Status reconciled: 2026-12-06 (implementation inventory; not a new physical validation run)

This is the canonical roadmap entrypoint. Older roadmap notes remain useful as
lane history, but priority decisions should start here.

## Current State

**2026-12-10 convergence priority:** [First personal capture and native ROM trial](personal_capture_trial_20261210.md). Freeze performance-only expansion until actual provider and physical product runs identify blockers. Existing governed reprojection, selected parameter handoff and native sampler trial are the first run path; no synthetic promotion or historical body authorization.

**2026-12-07 artifact evidence:** the owner rejects the curated refined and
repaired body as goblin morphology, including posterior-skull distortion.
Historical receipt promotion does not override this rejection. See
[checkpoint evidence](https://github.com/chboishabba/SeaMeInIt/blob/main/docs/roadmap/morphology_checkpoint_evidence_20261207.md) and its
hash-bound human calibration. The RCA confirms that the body provider disables gradients during reprojection
fitting; prior-only optimization reproduces the saved shape. Skull-specific
attribution remains open, and downstream body acceptance remains withheld.

**Whole-garment P0:** [Phase, exact remaining lemmas, and executed controls](whole_garment_weld_20261207.md). This is the synchronized proof/implementation ledger for PRs #77 and DASHI #1578. New cut/material route remains diagnostic until the whole personal-body/ROM/garment chain is accepted.

The Gate 0-7 receipt chain exists as a constraint system:

```text
BodyCarrierReceipt
  -> TransformReceipt / CorrespondenceReceipt
  -> BasisReceipt
  -> ROMFieldReceipt
  -> SeamCostReceipt
  -> SolverPromotionReceipt
  -> CutTopologyReceipt
  -> MetricCorrectionReceipt
  -> PanelUnwrapReceipt
  -> ManufacturingReceipt
  -> FinishedSeamReceipt
  -> AssemblyReceipt
  -> WearFitReceipt
  -> PhysicalROMValidationReceipt
  -> AdaptiveModuleReceipt
  -> ControllerSafetyReceipt
  -> SuitDeploymentReceipt
```

Gate 0 image-anchored refinement and BodyCarrierReceipt v2 are implemented in
`smii.pipelines.refinement_authority`, `authorized_image_fit`,
`authorized_mesh_export`, and `smii.meshing.body_carrier_receipt_v2`.
The earlier unanchored Afflec failure is the motivating regression, not a claim
that the authority boundary is still absent. Fresh curated P3 and smoke evidence
under the current policy remains necessary before claiming body-trust closure.

The post-pattern physical and adaptive receipts, emitters, schemas, and DAG
readers also exist. See `docs/physical_rom_to_suit_closure.md` and
`docs/adaptive_suit_deployment_closure.md`. Their existence does not certify a
fabricated suit: assembly, measured wear/ROM residuals, hardware/controller tests,
and a separate external deployment review remain evidence obligations.

## Geometry-first material realization update (2026-12-06)

See [actual morphology discrimination and whole-product frontier](material_fibre_realisation_20261206.md).
The tracked v3240 and v9438 blobs are not equivalent up to scale or rigid
orientation: area-normalized covariance trace ratios .363149 and .620986,
and ~211x stored largest-span difference. The old tracked fit parameters
are implausible. Do not register those as an admitted A/B pair or reuse
the historical v3240 path as a promoted body. DASHI owns the proof source and SMII owns barycentric/residual geometry;
SLR PR #87 is closed unmerged. Independent tracked-byte morphology
measurements ran; Agda checking, actual licensed-body/CAD and physical
acceptance remain distinct obligations.

2026-12-07: the existing PR #71 multiview referee is reconciled with the
actual disconnected production reprojection gradient. Functional provider,
data-gradient probes, neutral reference, pointwise shape/nuisance readback
and movement attribution are committed on PR #77 with proof source on
DASHI #1578. Ten focused numerical controls executed; real asset and full
integration acceptance remain outstanding. See linked phase ledger.

## Priority Order

### P0 - Restore Reproducible Quality Gates

Status: first patch landed. `dev` and `test` extras now exist, `requirements-dev`
points at those extras, and generated `exports/*` are ignored while the tracked
test fixture remains visible. Ruff is available in the sibling venv. `.github/workflows/quality.yml`
defines the local/CI lint and test gate; repository-wide formatting debt must be
reported separately from lint success.

Before deeper production work, keep the documented local gates unambiguous:

- document that the intended local runtime is the sibling ITIR venv
  (`../.venv`) or make `pip install -e .[dev,test]` real,
- declare the test/lint/type dependencies that the repo requires,
- keep `../.venv/bin/python -m pytest --maxfail=1 -q` collecting cleanly,
- make Ruff and mypy invocations reproducible,
- decide whether CI lives in this repo or in an external runner.

Reason: an unrunnable quality gate makes every roadmap claim weaker.

### P0 - Resolve Repository Governance Hazards

The repo policy says not to commit binaries, but tracked generated/binary-like
files already exist under `outputs/`, root Afflec images, `exports/`, and docs.
Do not add more binary artifacts. Replace tracked generated outputs with
regeneration commands and clear fixture policy in a dedicated cleanup change.

The license surface also needs a decision: `LICENSE` and README currently imply
different grants and restrictions.

### P1 - Promote Gate 0 Body Trust

The candidate-authority boundary below is implemented. Validate its current
policy on the curated and smoke lanes; preserve these invariants:

- normalize and hash the effective measurement model actually consumed by the
  solver; remove duplicated authority and honor its configured scale rule,
- constrain measurement refinement around image-derived betas with a declared
  beta domain, prior, anchor, and recomputed residuals,
- emit a hash-linked refinement policy/receipt with `promote`, `abstain`, or
  `reject`; a solver candidate has no authority to replace the canonical body,
- add `BodyCarrierReceipt` v2 lineage: canonical source, selected pre-repair
  checkpoint, repaired export, and refinement-receipt hash,
- separate monotone diagnostic severity from refinement and body authorization:
  warnings remain visible but do not automatically veto every body decision,
- freeze a smoke abstention/non-promotion test and a curated-P3 promotion test
  under the new policy.

Reference policy and P3 handoff: `docs/roadmap/gate0_reference_and_p3_handoff.md`.

### P1 - Strengthen Receipt Consumption

`smii.orchestrator.receipt_verification.verify_receipt_dag` now supplies a
separate schema/provenance/semantic verification surface. Receipt schemas and
physical/adaptive readers also exist. The remaining task is to audit and wire
strict verification at every production consumer, including the post-pattern
chain; availability of this API is not proof that every caller uses it.

### P1 - Freeze Solve-Domain Policy

Strategy A is the provisional production path: solve on the promoted physical
carrier (`A_v3240`). Strategy B remains diagnostic until transfer/correspondence
receipts prove `A_T=+1` with acceptable residuals, retention, collapse, and
lineage metrics.

### P2 - Replace Bootstrap Geometry And Field Implementations

Once Gate 0 and receipt trust are stable:

- validate the implemented cotangent Laplace-Beltrami basis and real-mesh CLI
  on promoted carriers,
- replace synthetic ROM fields with real `sampler_real` corpus aggregation,
- validate the new real LSCM Gate 6 backend on P3/Afflec runs and add real
  ABF/ARAP behavior,
- wire Gate 7 into cutter-ready SVG/PDF/DXF exports with explicit geometry.

### P2 - Panel And Manufacturing Quality

Continue the panel layer work after the upstream gates are trustworthy:

- complete seam reconciliation,
- add panel-specific split strategies,
- finish variable seam allowance and cutter-readiness checks,
- test generated reports and exports for escaping, invalid markup, and path
  safety.

### P2 - BT369 Macroscopic Patternization and Gate-6 Panel Winner (Completed)

The BT369 macroscopic pattern partitioner and surface Dijkstra flow tracing are now fully implemented and measured under the existing Gate-6 backend competition (`bootstrap_projection`, `lscm`, `xatlas`) without loosening any gate rules:
- **P2 Flow-Trace Winner**: `P2_BT369_000_flow_trace_shortened` achieved full Gate-6 geometric promotion (`promotion = 1`, `blockers = []`, score 255.41, distortion 0.6023, foldovers 25) alongside manufacturing admissibility (23 charts, seam ratio 10.00 <= 12.0). Hash-pinned into `outputs/demo/.../frozen_p2_winner.json` via `scripts/freeze_bt369_p2_winner.py`.
- **P0 Local Repair**: Dual-graph BFS bisection and boundary shortening improved P0 score by 88.6% and foldovers by 89.0% (seam ratio 10.08 <= 12.0), while isolating the remaining blocker strictly to the unchanged worst-distortion baseline guard.
- **Physical Boundary**: Software Gate-6 closure does not constitute completed physical fabrication or clinical/ergonomic wear fit authorization (`docs/physical_rom_to_suit_closure.md`).

`smii.operator_basis_search.v1` only composes independently measured deltas
against the original panel. Its depth-two candidates are unordered,
cross-family, and non-materialized. The historical field
`basis_exhausted_at_depth` therefore does not prove sequential operator-basis
exhaustion.

Sequential topology materialization and backend replay already exist in
`scripts/materialize_operator_tree.py` and `scripts/evaluate_operator_tree.py`.
The recorded bounded replay rejects the retained P0/P2 depth-two trees and
accepts a P3 parent-surgery candidate; this is not exhaustive search or physical
promotion. See `docs/operator_tree_backend_evaluation.md`.

Complete a v2 search over materialized `PanelSearchState` transitions: ordered
operators, recomputed residuals and admissible children after each operation,
backend re-runs, deterministic bounded beam selection, topology/hash
deduplication, and full lineage. Its conclusion must be bounded by the
operator generator, backend set, policy hash, depth, beam width, and
deduplication rule. After the search, emit a multi-label diagnosis of operator
expressivity, serialization-backend, panelization, or physical/policy
infeasibility before choosing a BT369-native garment serializer.

## Known Bad Cases To Track

- `scripts/solve_seams.py` records solver modes that do not yet change the
  actual solve path for all advertised modes.
- `scripts/unwrap_panels.py` now has a real NumPy `lscm` backend, but ABF/ARAP
  remain pending and should not be exposed as fake promotion labels.
- `generate_undersuit()` can still emit without a body receipt unless
  `require_body_receipt=True`.
- Loaded promoted receipts can pass consumer checks even when producer-only
  invariants would have rejected them.
- `exports/*` is ignored with a tracked fixture exception; previously tracked
  generated/binary artifacts still need a separate cleanup audit.

## Roadmap Surfaces

- Physical closure: `docs/physical_rom_to_suit_closure.md`
- Adaptive/controller/deployment closure: `docs/adaptive_suit_deployment_closure.md`
- Materialized backend replay: `docs/operator_tree_backend_evaluation.md`
- Production receipt chain: `docs/smii_production_roadmap.md`
- Receipt policy: `docs/receipt_orchestrator.md`
- Body fit and inverse/back-transfer: `docs/body_fit_and_inverse_roadmap_20260311.md`
- Seam-domain observations: `docs/seam_pipeline_intended_vs_observed.md`
- ROM levels and sprint work: `docs/rom_levels_spec.md`, `docs/sprint_rom_l1.md`
- Historical root roadmap: `ROADMAP.md`
- Current implementation backlog: `TODO.md`
- Audit findings: `docs/roadmap/audit_findings_20260604.md`
- Gate 0 reference and P3 handoff:
  `docs/roadmap/gate0_reference_and_p3_handoff.md`

## P3 - Jacquard manufacturing reuse

Use the DASHI source contracts described in `docs/jacquard_manufacturing_reuse.md`
for a future weave-program/material adapter. Keep cutting-pattern authority,
weave execution equivalence, physical material calibration, and deployment
review separate. No loom exporter or physical textile validation is claimed.

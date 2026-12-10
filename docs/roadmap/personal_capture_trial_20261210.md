# First personal scan-to-garment convergence trial — 2026-12-10

Controlling product contract: [three results](three_result_product_contract.md).
Stop adding performance-only solver features until actual capture and
garment execution identifies the next bottleneck. This trial runs real
provider geometry through existing code, not synthetic promotion.

## 1. Local prerequisites and focused acceptance

Use the existing SMII/ITIR Python environment, native GPU configuration
if already qualified, licensed SMPL-X assets, and locally held images.
Do not replace the user's GPU Torch installation to satisfy a CPU
dependency. Run from the SMII repository root, on PR #77's branch.

    export PYTHONPATH=src
    PY=../.venv/bin/python
    "$PY" -m pytest -q tests/scripts/test_run_personal_capture_trial.py tests/rom/test_sampler_real.py
    "$PY" -m pytest -q tests/pipelines/test_compact_schur.py tests/pipelines/test_schur_refinement.py

Check that imports, the actual MediaPipe detector and SMPL-X provider
are available. If a focused test fails, report the first failure rather
than relaxing its gate. The compact inverse suite is an installed
integration check, not proof that the image provider invokes that inverse.

## 2. First real body run

Use the existing seven curated Afflec images as a regression control,
not anthropometric truth; see p3_afflec_gate0_evidence_20260604.md.
Exclude the two known no-pose inputs and the low-resolution images.jpg.
The owner rejected the historical goblin morphology even where the old
software receipt promoted. That rejection remains in force.

    REF=assets/reference_images/afflec
    RUN=outputs/personal_trial/afflec_$(date -u +%Y%m%d_%H%M%S)
    "$PY" scripts/run_personal_capture_trial.py capture \
      --assets-root assets/smplx --output "$RUN" \
      --images "$REF/1365.webp" \
      "$REF/ben-affleck-b-2000-9d49258cbae143eb87d2c81462be1e27.jpg" \
      "$REF/ben-affleck-beach-filming-tattoo.webp" \
      "$REF/gettyimages-1233897170-2048x2048.webp" \
      "$REF/gettyimages-2150568038-2048x2048.webp" \
      "$REF/gettyimages-2211353811-2048x2048.webp" \
      "$REF/gettyimages-2256160830-2048x2048.webp"

Use a new run root for every attempt. For the actual personal specimen,
replace the seven-image roster with explicit local images of one
consenting person, preferably synchronized front/side/back/oblique
coverage and an independently measured scale/reference. Three distinct
files is only a minimal script admission, not sufficient coverage.
The current production provider is the corrected reprojection bootstrap
with governed refinement, not the new calibrated RGB/photometric mesh
inverse. It still cannot certify metric anatomy from uncalibrated photos.

Inspect actual meshes and image-fit diagnostics:
    "$PY" tools/view_mesh.py "$RUN/personal_smplx_body_raw_reprojection.npz"
    "$PY" tools/view_mesh.py "$RUN/personal_smplx_body_refined_pre_repair.npz"
    "$PY" tools/view_mesh.py "$RUN/personal_smplx_body.npz"

Check posterior skull, front/side/back silhouette, hands/feet,
asymmetry and physical scale independently. Inspect selected source
and repair displacement, actual data-gradient/reprojection report
and the final body receipt. A software promotion is not independent
anatomical acceptance. Do not proceed if the body is implausible.

The staged wrapper explicitly calls smii.app fit-from-images with
MediaPipe, strict reprojection (no auto fallback), existing governed
v2 export, fresh root, all original image identities, image source
hash, refinement receipt content hash, raw/candidate/final hashes,
selected source, and actual final topology. Decode the selected
pre-repair model parameters into personal_native_params.json with an
explicit parameter roster (not arbitrary diagnostic JSON fields).
No new receipt or physical promotion. Original legacy Afflec CLI is
unchanged. Exit 0 means software gate pass only; 1 software block;
2 execution/lineage failure.

## 3. Native ROM trial, only after review

After actual geometry review, supply the exact reviewed body hash
printed by the first run. Start with a small declared sweep; the
bundled Afflec sweep is a procedural software control, not a measured
personal motion corpus. For a personal trial supply the person's
admitted pose history instead.

    "$PY" scripts/run_personal_capture_trial.py native-rom \
      --capture "$RUN" --reviewed-body-sha256 REVIEWED_SHA256 \
      --assets-root assets/smplx --poses data/rom/afflec_sweep.json \
      --pose-limit 4 --output "$RUN/native_rom"

The explicit hash acknowledgement does not prove independent review;
it prevents accidental substitution of a different body. The native
sampler runs the actual provider with the selected parameters and same
asset root, no nearest remapping, and writes the existing complete
native history archive. Check exact ordered native neutral geometry
against selected pre-repair and final exported geometry. If either
differs, retain the native evidence, stop with code 1 and use the
existing explicit registered body transport/common atlas. Do not
pretend a repaired mesh is the model's native mesh. Archive promotion
remains zero. Kinematic proxy is not measured pressure/shear/thermal.

Corrected sampler bugs: model root was not passed through CLI;
BodyModel facade exposes native model incidence through .model.faces,
not .faces; pose parameter roster begins at SMPL-X output joint 1,
while output joint 0 is pelvis. Named joints now match the existing
reprojection index mapping. No new ROM model.

## 4. Next product gates (not solved by this run)

After accepting baseline and real movement: actual cross-carrier
registration (if repair changes ordered geometry), real task/physical
demand fields on that carrier, joint material and seam design,
validated whole-garment cut/chart/assembly, cutter-ready exports and
physical specimen. Legacy receipt runner still hardcodes demo ROM
and A_v3240; native seam-cost CLI/receipt/DAG must converge on actual
v2 body identity rather than historical counts. Do not fill missing
pressure/shear/thermal fields with proxy or synthetic data to pass.
Separate controlled garment development can proceed on independently
admitted geometry. Do not use rejected historical Afflec body as
production input. No further solver research required before first
capture run; fix real blockers observed in the run.

## Verification boundary

Eight isolated wrapper tests passed in 0.09s, exact local wrapper
blob 8029fdc05bb1caa6233764a2074183bff1dfd2ce and test blob
e66694a1457ef42c7311a1e6bf0879d2e0ba3a4f. Tests exercise raw/refined
selection, actual file hash verification, tampered image/mesh/refinement,
non-reference pose, changed repair, stale root, reviewed hash and
blocked body refusal, and command handoff with stubbed external
subprocess/receipt validator. They do not execute the actual provider.
Sampler source and its focused regression controls committed; full
installed sampler tests not run. No fresh real images or licensed
assets in execution container, GitHub clone DNS unavailable. No CI,
GPU, Agda or physical acceptance claimed. Existing compact panel
integration tests remain unexecuted here. No fabricated garment or
body acceptance. No changes to downstream physical thresholds.


## 2026-12-10 — reviewed trial to existing whole-garment worker

The first specimen route is now explicit; do not use the legacy Afflec
demo chain to qualify a personal garment. After the capture and native-rom
stages above, prepare a trusted local physical case producer according to
[Native-to-production local acceptance](../native_acceptance.md) and
[material coupon calibration](../material_coupon_calibration.md).
It must supply the actual cloth geometry, anatomical/material map,
task observations, calibrated demand and material/thermal/contact data,
boundary conditions, cut and design candidates, manufacturing policy.
No fabricated personal measurements or proxy-as-pressure substitution.

    "$PY" scripts/run_personal_capture_trial.py garment \
      --capture "$RUN" --reviewed-body-sha256 REVIEWED_SHA256 \
      --native-history "$RUN/native_rom/native_history.npz" \
      --case /absolute/path/to/trusted_personal_case.py \
      --output "$RUN/selected-run" --timeout-s 90

Existing native_acceptance worker performs actual body authorization,
native archive readback, registered transport if required, original
joint cut/material physical solve and selected export. New optional
expected SHA256 triple binds the actual case body, body receipt and
native archive to the reviewed trial, refuses synthetic scope and
substitution, rechecks authorization and archive at export. The case
factory remains trusted local code, not a sandbox. Timeout and existing
failure checkpoint behavior retained. Complete means numerical/serialization
acceptance only, not physical garment fit or safety. No default case is
invented; the real case producer and measurements remain outstanding.

Separately remove historical count restriction from the governed
native seam-cost route. A_v<N> with positive count (bounded to 12
digits) and existing legacy labels are accepted by the typed receipt.
New native labels require a governed v2 body at the producer; use actual
body label by default, verify original final body byte hash and vertex/
face counts. Require promoted basis linked to the exact body receipt,
ROM receipt linked to the same basis receipt, nonempty basis hash and
non-synthetic ROM. Existing native correspondence-free rule now checks
v2 body label/count and cost count; v2 DAG checks actual receipt links,
refuses domain override. The old v1 A_v3240 compatibility exception
remains; historical transfer semantics are not generalized. Basis
generation checks v2 source bytes; ROM aggregation checks basis bytes
when basis receipt supplies a hash. Seam solver checks source-mesh
hash in existing cost metadata; new native labels cannot omit it.
No physical field inference or threshold relaxation. Legacy demo
runner still has synthetic input; not used for personal route.

Focused local execution in isolated namespace: 28 tests pass in
4.24 s, including 8 previous capture wrapper tests, one new garment
handoff and substitution control, 13 native domain controls, six
actual bounded worker preflight/invalid-policy tests. Import-only
stand-ins for unavailable full garment package in worker subprocess
tests refuse if design/readback is attempted; actual source worker
and wrapper executed, not physical design. Exact executed source
blobs: wrapper 2386e714c732801388df4c815175578b2c7b1994,
worker 32eed4de2c5cfb728ee5d4ed4203e5df1546e54a,
domain 882393f2271bff87c290b83fc22486325e8efbf7;
wrapper tests 57724002f0e4132f2310dc2bd846c8ebadd21b33,
domain tests 1af6e007f45b1942e53a68934c57331c547df657,
worker tests eba8a5d6bb40a6af88543459d941d05f09bfad01.
Installed v2 seam-cost/DAG integration regression added but not
executed here. Git clone DNS unavailable, full installed package,
actual assets/images and measured case absent. No CI or physical
promotion. Next action is the local execution sequence, not further
solver research.

    "$PY" -m pytest -q tests/scripts/test_run_personal_capture_trial.py \
      tests/pipelines/test_native_acceptance_trial_binding.py \
      tests/smii/seams/test_native_domain.py \
      tests/scripts/test_compute_seam_costs.py \
      tests/smii/orchestrator/test_receipt_dag.py \
      tests/smii/orchestrator/test_receipt_verification.py

Run the existing full native synthetic acceptance fixture before
the actual personal case, as documented in native_acceptance.md.
It remains a software control only.

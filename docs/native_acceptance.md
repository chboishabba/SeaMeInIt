# Native-to-production local acceptance

This route invokes the original native archive, PDA and body-to-cloth producers,
the whole-domain cut/material search, actual coupled mechanics/thermal/contact
and selected SVG/DXF/assembly export. It does not use the legacy named-region
partitioner or regenerate an allowance at export. Promotion remains zero:
numerical and serialization acceptance is not actual garment fit or safety.

## Local smoke (existing checkout, no CI)

From the PR #77 branch, in the existing local environment:

```sh
python -m pip install -e '.[test,manufacturing]'
timeout 90s python -m pytest -q \
  tests/smii/garment/test_public_native_acceptance.py \
  tests/smii/garment/test_registered_body_transport.py \
  tests/smii/meshing/test_sparse_common_refinement.py
```

To run the same synthetic case via the actual bounded public entry point:

```sh
python -m smii.pipelines.native_acceptance \
  tests/smii/garment/test_public_native_acceptance.py \
  outputs/native_acceptance/synthetic-$(date +%s) --timeout-s 90
```

It must finish with checkpoint phase complete, scope synthetic, native ordinals
0 and 3, one zero-weight admitted history, original native and PDA refusals 1
and 2, and actual pattern.svg, pattern.dxf, assembly.npz and manifest.json.
No existing run directory is overwritten. Timeout exits 124 and records the
last durable phase; refusal exits 2; errors exit nonzero. This is phase
checkpointing, not mid-Newton or mid-candidate resume.

## Original asset acquisition and native archive

Follow docs/body_lineage_protocol.md and docs/rom_real_sampler.md. Use the
actual authorized final body NPZ and corresponding parameter payload, not a
legacy ambiguously named derived layer. The existing sampler supports
--out-native-history. For a same-ordered-geometry native asset, use the
existing sampler command with --vertex-map error and --out-native-history
added, together with the actual sweep/weights and existing local SMPL-X
installation. Example based on the documented afflec paths (paths must resolve
to the actual accepted body, params and sweep):

```sh
export RUN=outputs/native_acceptance/afflec-$(date +%s)
mkdir -p "$RUN"
timeout 90s python -m smii.rom.sampler_real \
  --body "$AUTHORIZED_BODY" --params "$AUTHORIZED_PARAMS" \
  --poses data/rom/afflec_sweep.json --weights data/rom/joint_weights.json \
  --vertex-map error --filter-illegal --mode diagonal \
  --out-native-history "$RUN/native.npz" \
  --out-costs "$RUN/seam_costs.npz" --out-meta "$RUN/rom_run.json"
```

A bounded smoke can explicitly restrict --pose-limit, but it is not the
complete declared personal movement family. Do not weaken vertex-map error to
nearest solely to obtain a pass: the original sampler-native geometry may
differ from the authorized repaired mesh. A nearest-neighbour seam-proxy map
does not establish the registered material trajectory or physical demand
transfer needed here. The direct personal route refuses that discrepancy without an explicit registered transport. For different native geometry, use the same sampler command with --native-history-only; omit legacy --out-costs/--out-meta (no target fields are emitted). The archive now records the actual input body file SHA256, parameter and sweep/weights hashes. Personal acceptance requires the original authorized body file hash. Older archives without this binding must be reacquired. Native archives retain sampler legality only, not downstream demand admission.

## Trusted local case producer

Supply a local Python module defining build_case(work_dir) that returns the
keyword arguments to FullSuitPartitioner.partition_from_native_history, plus:

- scope="personal_asset", authorized_body_path, body_receipt_path: actual
  final-export NPZ and original BodyCarrier V2 receipt. The runner reopens
  original body authorization, compares the file digest and ordered geometry
  to native neutral arrays or the supplied registered target, and refuses unregistered mismatch. A synthetic
  fixture must use scope="synthetic"; do not relabel it.
- archive, projector (KernelProjector on the accepted target body; native reference if identical), cloth_vertices,
  cloth_faces and explicit BodyClothMap correspondence to the accepted body.
- registered_transport (optional): RegisteredBodyTransport.bind for a strict common disk chart, or RegisteredBodyAtlas.bind for a complete face-partitioned multi-chart body. Supply actual corresponding chart coordinates, reference/posed offset bounds, stretch bounds and provenance. The atlas requires exact original ordered patch incidence and compatible shared source coefficient stencils, reopens each movement without averaging chart disagreement, and checks full overlay error. This is a consumer of declared registration, not automatic anatomical chart acquisition. The target body basis, demand provider, PDA observations and cloth correspondence operate on the registered target poses. The native proxy is only a kinematic input.
- required_fields, demand_provider and observations_provider, original RomGate.
  Physical demand must be independently produced and calibrated; seam sensitivity
  proxy is not a pressure, membrane resultant or absolute temperature.
- boundary_conditions: actual integrated loads, constraints, temperatures,
  heat sources and provenance; cuts/forbidden_edges/designs (or explicit
  cut_generation policy), design conductance, history gate, process evaluator.
- reference_tolerance_m; explicit common_refinement when continuous common
  material-chart transfer is claimed; actual source-bound trajectory_segments
  and sweep_policy when a linearly interpolated path is admitted.
- manufacturing_policy with actual sheet width, seam/opening allowances,
  allowed rotations, grain policy and objective scale. Optional config is the
  original FullSuitPartitionConfig. Surface and solver policy must reflect
  actual physical geometry/material, not copied synthetic values.

The executable synthetic fixture above is a complete example of the API
contract. It intentionally does not manufacture personal calibration data.
Run the real case in a fresh directory:

```sh
python -m smii.pipelines.native_acceptance \
  /path/to/trusted_personal_case.py "$RUN/selected-run" --timeout-s 90
```

Read checkpoint.json and run.log, then the retained selected files. The worker
has no ability to validate the provenance of arbitrary trusted Python outside
the existing body and physical gates; supplied producer code executes locally.
File hashes are integrity identifiers, not cryptographic external authorization.
No fabrication, wear, protective/clinical approval follows from completion.

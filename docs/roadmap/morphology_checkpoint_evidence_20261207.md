# Body checkpoint visual rejection — 2026-12-07

Gate 0 remains open. The owner labels the raw posed checkpoint **flailing**,
the refined pre-repair checkpoint **goblin**, and the repaired checkpoint
**goblin**, specifically identifying implausible posterior skull shape.
Exact artifact hashes and labels are in
`morphology_checkpoint_calibration_20261207.json`. These are separate from the
earlier three-body comparison (ogre / provisionally plausible / goblin).

The curated run's historical promotion is not morphology acceptance. This
observation does not by itself evaluate the newer v2 refinement implementation.

## Discriminating evidence

The saved `afflec_fit_diagnostics.json` in
`outputs/demo/afflec_receipted_curated_20260605_143059/body/` records a projection
objective using twelve bilateral shoulder, elbow, wrist, hip, knee and ankle
joints. It includes no skull landmarks. Facial detections in the observations
were not included in that objective. The current `fit_from_images.py` implements
XY joint projection with camera scale/shift and shape/pose regularization.
This does not constrain posterior skull shape directly.

Raw shape coefficients have maximum absolute value 1.956022; measurement
refinement increases that to 6.748317. This is evidence of shape change, not
proof that refinement alone caused the skull defect. The raw checkpoint is
posed and the refined checkpoint neutral: comparing their silhouettes directly
confounds pose and shape. A subsequent neutral-pose replay showed the unusual
posterior-skull profile already present in the raw fitted shape. A zero-beta
render of the same loaded model had a visibly different profile. This locates
the defect before measurement refinement; it does not yet attribute it to a
particular initialization feature or blend-shape component.

## Confirmed fitting failure

`src/avatar_model/providers/smplx.py` decorates `forward`, `vertices`, and
`joints` with `torch.no_grad()`. The reprojection optimizer calls this `joints`
method. A runtime probe with gradient-enabled input betas returned
`joints.requires_grad == False`. Consequently image residuals cannot update
body shape or pose through this path. Camera scale and shift remain trainable,
so decreasing total loss does not establish geometric fitting.

The existing shape prior in `fit_from_images.py` is
`mean(betas**2) + mean((betas - initial_betas)**2)`, with its minimum at half
the initialization. Re-extracting the seven images' heuristic initialization
and running only this prior with Adam (learning rate 0.05, 200 iterations,
prior weight 0.01) reproduced the historical saved coefficients with maximum
absolute difference **2.384185791015625e-07**. The saved aggregate body pose
matched the re-extracted initial aggregate pose exactly (maximum difference
**0.0**). These are observed diagnostic results, not a repaired pipeline run.

The resulting causal chain is: heuristic initialization -> prior-driven shape
shrinkage and retained heuristic pose -> measurement refinement -> repair.
This explains the failed body-fitting mechanism and persistence of the flailing
pose. The precise skull deformation within the initialization/blend shapes is
still unresolved. Missing rear views is not the established root cause.

### Reproduce the coefficient discrimination

Run from the repository root with the existing local reference images, model
assets and curated run. This diagnostic performs no optimization of production
artifacts and writes no body mesh:

```bash
PYTHONPATH=src ../.venv/bin/python - <<'PY'
import json
from pathlib import Path
import numpy as np
import torch
from avatar_model import BodyModel
from smii.pipelines.fit_from_images import (
    _pose_landmarks_from_mediapipe, regress_smplx_from_landmarks,
)

path = Path('outputs/demo/afflec_receipted_curated_20260605_143059/body/afflec_raw_regression.json')
saved = json.loads(path.read_text())
frames = [regress_smplx_from_landmarks(_pose_landmarks_from_mediapipe(Path(p)))
          for p in saved['images_used']]
initial = np.mean([f.betas for f in frames], axis=0)
betas = torch.tensor(initial[None, :], requires_grad=True)
anchor = betas.detach().clone()
optimizer = torch.optim.Adam([betas], lr=0.05)
for _ in range(200):
    optimizer.zero_grad()
    loss = 0.01 * ((betas ** 2).mean() + ((betas - anchor) ** 2).mean())
    loss.backward()
    optimizer.step()
print('coefficient_max_difference', np.max(np.abs(
    betas.detach().numpy()[0] - np.array(saved['betas']))))
print('pose_max_difference', np.max(np.abs(
    np.mean([f.body_pose for f in frames], axis=0) - saved['body_pose'])))
body = BodyModel(model_path=Path('assets/smplx'), model_type='smplx',
                 gender='neutral', batch_size=1, num_betas=10)
body.set_shape(torch.zeros((1, 10), requires_grad=True))
print('joints_requires_grad', body.joints().requires_grad)
PY
```

Exact detector replay can depend on the installed environment. The temporary
probe scripts/logs are not retained; the command above reconstructs the
diagnostic. No binary outputs are committed. No production fix was applied.

The visible defect already exists before mesh repair. Earlier coordinate
comparison found 9,383 of 9,384 final vertices exactly present in the pre-repair
mesh; the remaining point was about 0.00770 coordinate units from it.

The current export's `_crown_eccentricity_residual` measures only the relative
X/Z extent difference of the upper five percent of vertices. It is not a
comparison to a reference skull, a rigidity test, or posterior-shape evidence.
A small value cannot establish anatomical acceptance.

## Remaining discrimination

- Preserve the owner's front-view-only explanation as a hypothesis. Inspect
  actual source views; fitted orientation spread is not calibrated coverage.
- Attribute the remaining skull deformation within heuristic initialization and
  individual blend shapes. Existing neutral-pose renders normalized each body's
  display span; they do not establish metric agreement.
- Test the posterior-skull consumer explicitly. Retain unobserved depth and
  its uncertainty rather than interpreting a low projection loss as uniqueness.
- Reuse `MeshMorphologyCalibration`, `MeshMorphologySeamProtocol` and
  `CoarseFineRelativeFibreExact` owners; do not create a duplicate proof owner.
- A corrected artifact needs independent visual/metric acceptance before
  authorizing seam, clearance or manufacturing consumers. Physical fit remains
  unvalidated.

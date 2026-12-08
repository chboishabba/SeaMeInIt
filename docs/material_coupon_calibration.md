# First physical specimen: material measurement to existing solver

Scope: ordinary passive sewn specimen first. No therapeutic compression, PPE,
active heating/cooling, safety certification or claimed USD<100 production cost.
The numerical route now accepts independent measured material data without
turning normalized fabric preferences into physical coefficients.

## Actual inputs

Use the same identified fabric lot for all coupons and the garment. Record
material lot, orientation, conditioning, specimen dimensions and experimental
setup; retain raw force, displacement, geometry, temperature and heat-channel
observations with instrument uncertainty. Use independent specimens for fitting
and validation, not repeated copies of the same record. The repository cannot
supply these observations without physical testing.

For membrane identification use multiple independent warp/weft/shear and coupled
strain states covering the intended garment envelope, with measured rest
material coordinates (m), deformed geometry (m), oriented triangular incidence,
grain angle (rad) and signed external generalized clamp forces (N). Define each
force channel by the dimensionless linear combination of nodal forces that the
actual instrument measures. For example, a net axial clamp reading has a
direction component on each of that clamp's nodes; it is not necessary to
measure separate nodal forces. Do not pretend that an unmeasured nodal force is
known. Record tare, contact and fixture effects and an absolute error per
channel; account for measurement/model discrepancy or decline the fit.
Data must constrain all four parameters and span three Green-strain coordinates.
A compression state is not a prescribed textile test: buckling or wrinkling
invalidates a flat membrane interpretation unless measured geometry and the
assumed law actually explain the forces.

For in-plane conduction measure steady nodal temperature (K) and signed net
heat transferred through known channels (W), with deformed geometry and
incidence. Remove or independently account for fixture/convection/radiation
losses; an electrical input alone is not a net in-plane heat measurement.
The scalar fit assumes homogeneous isotropic sheet conductance, thickness
already included. It does not fit transient capacity, through-thickness
conductance, or thermal contact. Do not conflate W/K sheet conductance with
bulk W/(m K) conductivity. These are bench measurements, not a protocol for
heating a person.

## Consume actual observations

The measured array values go into the existing trusted local case producer
(see native_acceptance.md). The constructors deliberately require real arrays
and error bounds rather than invent a generic data format or experimental
result. For example, given separately loaded measured observation objects:

```python
from smii.garment.material_calibration import calibrate_membrane, calibrate_sheet

membrane = calibrate_membrane(
    mechanical_training, mechanical_holdout,
    material_lot=lot_id, measurement_provenance=mechanical_provenance,
    scope="measured_coupon", min_stretch=declared_min,
    max_stretch=declared_max, max_abs_cosine=declared_shear_limit,
)
sheet = calibrate_sheet(
    thermal_training, thermal_holdout,
    material_lot=lot_id, measurement_provenance=thermal_provenance,
    scope="measured_coupon",
)
# One candidate; supply actual chart_geometry and the remaining native case inputs.
case["designs"] = [(lot_id, membrane.law_for_chart, chart_geometry)]
case["calibrated_materials"] = {lot_id: membrane}
case["calibrated_sheets"] = {lot_id: sheet}
case["conductance_for_design"] = sheet.conductance_for_design
```

The observation dataclasses are CouponObservation and ThermalCouponObservation.
Read their actual field definitions. For a membrane observation, force_channels
has shape (number of channels, number of nodes, 3); force_n and absolute_error_n
have one entry per channel. Thermal heat_channels has shape (channels,nodes);
heat_w and absolute_error_w have one entry per channel. Independent specimen
IDs must distinguish fitting from holdout; evidence IDs identify observations.
The fit hashes actual geometry/channel/measurement arrays. Material data and
scope labels come from a trusted producer; hashes cannot authenticate a physical
experiment on their own.

Run the existing public bounded native acceptance worker. The actual selected
material coefficients and conductance are checked, and every solved history,
including zero-weight histories, must remain inside the declared observed
strain hull and temperature interval respectively. If both fits supplied,
their material lots must match. Selected manufacturing and checkpoint record
both calibration records. Synthetic calibration cannot be supplied as measured
to the personal route; absence of calibration is still allowed for old
diagnostic cases, not a physical validation claim.

## What the inverse actually establishes

For fixed measured geometry, F=A theta in the existing membrane model. With
D=diag(1/error) A, full column rank and b=diag(1/error) F, the estimate is
theta_hat=D^+ b. If one true constant parameter vector explains all training
measurements with absolute errors at most the supplied values and D is exact,
then |theta_hat-theta| <= |D^+| 1 componentwise. Refuse when the condition
budget, fit/holdout residuals, or positivity of the entire parameter box fail.
The strain hull is only a no-extrapolation guard, not a uniform model-error
guarantee across its interior. In particular parameter bounds are not
propagated through nonlinear garment equilibrium.

For each thermal channel y=k a with a assembled from the original unit
sheet triangle operator, intersect the training intervals
|k a-y|<=error. Zero response channels must be consistent with zero; require
a finite strictly positive interval. Select its midpoint; holdout must be
informative and pass independently. No extrapolation in temperature. Neither
a numerical parameter interval nor a small synthetic holdout establishes a
wearable's actual thermal performance.

## First garment and validation sequence

1. Install and execute the real checkout. Use an actual authorized body,
   registered atlas/identity and admitted personal movement/demand data.
   Do not substitute a synthetic body or flatten anatomy to avoid refusal.
2. Measure fabric as above, and independently characterize seam/stitch,
   loading, contact and boundary conditions applicable to the garment. Use
   actual hardware/instruments, lot provenance and a held-out specimen.
3. Generate one benign conventional sewn garment; compare actual feasible
   topology candidates. Record predicted fit, geometry, objective, solver
   budgets, material quantity and cost. Verify physical print/cut scale
   and assemble using the selected marks/allowances.
4. Compare the actual garment and declared movement slice to predicted
   geometry/strain and other independently measured fields. Stop on
   discomfort, unsafe loading or fit failure. Reopen the existing
   AssemblyReceipt/WearFitReceipt/PhysicalROMValidationReceipt owners in
   docs/physical_rom_to_suit_closure.md; do not synthesize those measurements
   or promote without satisfying their original evidence contracts.

Prior art: H. Wang, R. Ramamoorthi, J. F. O'Brien, *Data-Driven Elastic
Models for Cloth: Modeling and Measurement*, SIGGRAPH 2011,
DOI 10.1145/1964921.1964966. Their measurement and piecewise linear cloth
model motivates experimental identification, not a claim our constant
Green-strain law reproduces their model. JMD/SMII owns the integration and
conditional linear inverse of the existing SeaMeInIt operators.

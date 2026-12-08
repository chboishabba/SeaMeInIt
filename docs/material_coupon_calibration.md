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


## Sewn-line characterization (same material lot)

The existing zero-gap stitch and seam heat operators can now consume measured
line coefficients rather than mesh-dependent per-node constants. Measure a
known sewn reference length L (m), approximately uniform gap g (m) and
signed axial restoring force F (N); independently measure a known uniform
temperature jump dT (K) and net cross-seam heat Q (W). The declared linear
models are F = k_line L g and Q = h_line L dT. Use separate training and
holdout specimens and actual absolute errors, including fixture/heat-loss
effects. Record the actual sewing process and material lot. Do not infer
failure strength, chafe, fatigue, static friction or anisotropic response.

Use SeamCoupon and calibrate_seam_line from smii.garment.seam_calibration.
Supply scope="measured_coupon" only for actual physical observations. Set
case["solver_policy"]["seam_line_law"] to the fit and
case["split_load_policy"] = "reference_area"; do not also supply per-node
stitch stiffness or seam conductance. The selected sewing process must
match FullSuitPartitionConfig.seam_type and any supplied material/thermal
coupon lot. For each paired rest edge, its mean side length is split equally
between its two actual endpoint links. Repeated endpoint links accumulate
tributary lengths. A shared unsplit endpoint has zero gap/temperature jump
and needs no independent spring. The existing stitch and heat operators
receive k_line times length and h_line times length. Constant gap and
temperature jump give identical total energy and heat on subdivision;
nonuniform jumps are lumped endpoint quadrature, not exact continuous
line integration. Independent compliant nodes remain separate.
Every admitted history must satisfy the measured maximum gap and
temperature-jump envelope. The fit is a numerical characterization within
this model, not a guarantee of seam safety.

## Observed body residuals

The legacy fit_from_scan helper is explicitly a sphere diagnostic, not SMPL-X
fitting. Use smii.pipelines.addressed_scan.fit_addressed_scan with the
actual articulated reference geometry in the calibrated scan frame and
independently acquired ScanObservation sets. Each observation is an
explicit original face ID and normalized barycentric address, observed 3D
point (m), and absolute distance error (m). Do not generate anatomical
addresses by unconstrained closest-point matches. The sparse inverse
moves only vertices in the measured interpolation support, uses explicit
ridge and edge-difference penalties, and retains all unobserved vertices
at prior positions. A touched vertex is not necessarily individually
identifiable. Holdout capture must touch the fitted support and fit within
its error; distinct IDs are a trusted-input assertion of independence.
The fit checks displacement, stretches and local orientation relative to
the calibrated reference. It is a candidate, not final body authorization,
rig validation, global injectivity or a posterior uncertainty guarantee.

For actual same ordered material incidence, OrderedBodyTransport.bind
reuses the existing moving-anchor residual at a deterministic incident
native face per vertex, without constructing a global planar atlas.
Use only if the same vertex identity is independently established.
For differing topology use RegisteredBodyTransport/RegisteredBodyAtlas.
The original BodyCarrier V2 gate and actual authorized final-export bytes
remain mandatory for personal acceptance. Unobserved anatomy remains
explicitly unvalidated; the scan fit must not be presented as a complete
personal body or converted to a promoted receipt without the original
evidence. The reference-to-observed geometry output and ordered transport
can be consumed by the existing trusted local case factory after
authorization; automatic acquisition of anatomical addresses is still open.


## Consistent seam, distributed source fields and thermal history

For measured line laws, optionally select solver_policy["seam_quadrature"] =
"consistent". Two Gauss points integrate the squared linear jump on the
actual paired rest edges; the mechanical tangent and thermal operator use
the same signed jump incidence. This preserves the response to a nonuniform
P1 jump under exact subdivision of the same material edge. The existing
"lumped" policy remains the default comparator. No general seam failure or
friction law is implied.

The boundary_conditions producer may additionally return
reference_traction_n_per_m2 (F,3,3) and reference_heat_w_per_m2 (F,3), where
F is the independent cloth source face count, with corners in its actual
ordered face incidence. These are prescribed reference-area dead loads in
world coordinates, not follower pressure. The consistent P1 triangle
operator integrates the supplied density against nodal basis functions and
scatters directly to the actual cut-side assembly nodes. Existing applied_n
and heat_w are added separately; do not count the same observed load twice.
The original reference-area split policy remains controlling for supplied
lumped nodal loads. No inference of density from ROM seam proxies.

For an explicitly ordered physical time slice, solver_policy["thermal_history"]
takes capacity_j_per_k (positive integrated source-node heat capacity),
initial_temperature_k (positive absolute source-node temperatures), and
steps_s (ordered ((ordinal, pose_id), positive duration in seconds) pairs
covering every admitted movement exactly once). These are trusted physical
time inputs; ROM ordinals are not timestamps. A sequence of independent
static task poses must not be relabelled a physical time series. Each
candidate starts at the same declared initial state; split capacity
conserves total via the original reference-area partition; subsequent
steps retain the actual previous split-node temperature, not a source
mean. Backward Euler augments the actual Schur conduction operator by
diag(C/dt); capacity is fixed material storage, not inferred from
conductivity. Existing imposed thermal anchors remain required. The final
mechanical/thermal residual is checked at the same geometry and temperature.
Export reopens durations, capacities, temperatures, storage and actual
assembled loads. The finite initializer now includes the consistent seam Gauss factors
and backward-Euler storage unary factors in its numerical surrogate.
Its exact finite optimum is not a global optimum of the physical design;
the actual coupled solve and swept readmission remain controlling. No time-discretization accuracy, continuous peak bound, heat
capacity calibration, convection, body-contact thermal transfer or
thermophysiology claim.


## Incident contact and difficult allowances

Enable surface_policy["incident_guard"] = True with backend="trust" and
self_contact enabled to check shared-vertex and shared-edge face pairs
(including actual sewn split-node addresses). The moving separating plane
has strictly separated nonshared corners and only nonnegative signed
gaps at distinct sewn endpoints. Bounded Bernstein tests control each
linear sweep. Current plane normals give equal/opposite zero-gap cage
reactions at distinct sewn endpoint pairs; no artificial row at a true
shared node. This is conservative zero-thickness contact, not a complete
finite-thickness, exact-real CCD or stick/slip law. Infeasible witness
search and budget exhaustion refuse; a guard refusal need not be an
actual collision. The finite initializer carries current sparse cage
rows, then independently checks swept readmission before use. If declared
trajectory segments are supplied, their sweep may not weaken this guard.

Strict allowance construction retains base, strips and bevel corner
wedges. If the union has valid single-disk topology but floating coverage
fails, a bounded outward expansion may restore strict covers of every
original part. coverage_padding_mm defaults to 1e-8 mm and is capped at
1e-4 mm; zero disables expansion. Invalid/multiple/holed unions are still
refused, no largest-component selection or discarded sliver. The actual
expanded contour participates in nesting and export; per-chart padding
is retained in the manifest. This is a numerical construction allowance,
not a claim of cutter accuracy or a substitute for process tolerances.

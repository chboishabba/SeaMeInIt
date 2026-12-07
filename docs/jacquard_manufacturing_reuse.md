# Jacquard manufacturing reuse

Source inspected: `chboishabba/dashi_agda` at
`be0fd3e820e5924fa8505ca4a8bdaf7804aeadf9` (2026-12-06).
These are repository formal constructions, not empirical loom or garment results.

## Recoverable source contracts

- [JacquardOperationalSemanticsExact](https://github.com/chboishabba/dashi_agda/blob/be0fd3e820e5924fa8505ca4a8bdaf7804aeadf9/DASHI/Computation/JacquardOperationalSemanticsExact.agda):
  finite lift-mask programs compile to schedules; `compilePreservesExecution`
  and `compiledCrossingWordAgrees` establish equality of crossing rows and
  per-warp observations under the declared interpreter.
- [JacquardPhysicalFibreBridgeExact](https://github.com/chboishabba/dashi_agda/blob/be0fd3e820e5924fa8505ca4a8bdaf7804aeadf9/DASHI/Physics/Textile/JacquardPhysicalFibreBridgeExact.agda):
  assigns warp materials and crossing constraints to the same program.
  `canonicalPhysicalJacquardRealisation` constructs interpreter rows with that
  assignment; its equality witness is not a measured physical realization.
- [TextileMechanicalFibreExact](https://github.com/chboishabba/dashi_agda/blob/be0fd3e820e5924fa8505ca4a8bdaf7804aeadf9/DASHI/Physics/Textile/TextileMechanicalFibreExact.agda):
  dimensioned yarn properties include density, strain, tension, rigidity and
  failure limits; local constraints include force, friction, curvature and slip.
  The records do not supply calibrated values or constitutive evolution laws.

## Proposed implementation boundary

A future adapter should bind a finite warp/weft grid and lift masks to the exact
panel/fabric/grain coordinate mapping, yarn-lot measurements, crossing constraints,
and loom profile. Record hashes of the program, compiled schedule, material
assignment, coordinate transform and machine configuration.

First validate direct versus compiled crossing rows, dimensions, orientation,
repeat boundaries and machine-specific limits. Export a diagnostic weave program
until the selected loom format and constraints are known and checked. Then weave
a coupon and compare measured stiffness, stretch, shear and other declared
fields against the fabric model before using it as physical manufacturing evidence.

This complements the cutting/sewing path; it does not replace Gate 7 geometry,
assembly evidence, wear-fit/ROM validation, controller checks or deployment review.
No Python adapter or loom format is implemented by this documentation change.

## 2026-12-07 implementation tranche

`src/smii/garment/jacquard_material.py` now retains full crossing masks, SI yarn length and linear mass density, and source-face/barycentric crossing addresses. `bind_weave_rectangle`/`verify_bound_chart` bind a rotated finite weave rectangle to a valid cut chart. This is a uniform patch adapter, not a variable-pitch loom compiler or calibrated support law. See [phase and deliverables](roadmap/whole_garment_weld_20261207.md).

# Physical and numerical boundaries

`ncgears` has one tooth-geometry engine: hybrid analytical involute
construction. It evaluates generalized-involute working flanks, rounded
rack-tip fillet envelopes, and addendum/dedendum offsets directly. Shapely/GEOS
arranges those curves into solids, and opposing addendum-vertex trajectories
remove interference from eligible non-working root material. Exact regular
flank spans are protected from those cuts.

No complete rack solid is swept through the gear. This is important for
nonconvex centrodes, where a remote part of a fictitious rack can cross a
concavity and erase valid material.

## What "general purpose" means

The program either returns a pair that passes its solid checks or rejects the
requested motion and design parameters with a specific error. It does not
imply that every scalar function is physically realizable by one pair of
fixed-center external gears.

A closed external pair requires:

- a bounded, strictly positive transmission derivative
- a sufficiently smooth motion law
- rational cycle advance and integral drive/driven tooth counts
- motion history compatible with both rigid gear revolutions
- enough root material for a connected solid
- positive contact without solid interference

Exact dwells, infinite ratios, ratio reversals, discontinuous velocity,
irrational closed ratios, and incompatible driven-cycle histories require an
open segment or a different mechanism topology.

## Analytical geometry and tessellation

The working flanks use the analytical straight-rack envelope equation. GEOS
finds candidate intersections between sampled analytical curves, and SciPy
refines them against the continuous parameterizations. Rounded rack-tip
fillets are analytical envelope branches, not post-processing arcs.

The delivered outline is still a tessellated polygon. Metadata reports:

- `maximum_envelope_residual`
- `maximum_envelope_tangency_residual`
- `maximum_intersection_residual`
- `maximum_fillet_root_residual`
- `maximum_analytic_chord_error`
- `minimum_flank_regular_factor`
- `maximum_protected_flank_boundary_error`
- `maximum_protected_contact_residual`

All dimensional tolerances are factors of module defined in
`ncgears/_policy.py`; there is no hidden unit-sized tolerance floor. Very large
coordinate offsets, modules close to machine precision, or extremely thin
remnants remain unsuitable inputs.

## Cutter-curve root generation and verification

Root undercuts and other eligible non-working interference are generated from
the trajectories of the two vertices on every opposing addendum. A point-only
search identifies trajectory intervals that penetrate the initial stock.
Intervals below the analytic chord-error budget are ignored; the others receive
quarter-pitch padding at both ends, are adaptively tessellated, closed, and
subtracted from the target's analytic root region. This avoids repeated Boolean
intersection and union of complete gear solids.

Before final subtraction, the raw trajectory cut clips each protected flank to
the exposed component connected to its addendum tip. A one-sided material guard
then retains that component up to its cutter intersection. This avoids the
doubled-back root slivers that a symmetric buffered-flank guard would leave.

The analytic rounded rack-tip fillet remains the preferred closure. When it
cannot join a cusp-free flank component, a sacrificial connection closes the
initial stock and an opposing addendum-vertex curve generates the non-working
undercut. Metadata distinguishes these cases with `hybrid_undercut_count`,
`cutter_undercut_curve_count`, and `fillet_closure_mode`.

Finished cutter trajectories use a chord-error target of 0.0000025 module and
are precision-normalized after subtraction. Finite open profiles search one
circular pitch beyond each requested endpoint using the already-required source
padding. Their open-ended cutter curves use a narrow local strip so endpoint
root interference is removed without reconstructing a complete cutter solid.

After the curve cuts, protected contact coverage and whole-solid interference
are checked on four staggered grids. Several off-grid phases additionally
recover the first solid-contact angle on both sides of the requested pose. This
catches grid-aligned errors, but it remains dense sampled verification rather
than formal interval arithmetic over every real-valued phase.

Increase `samples_per_radian` when:

- the tooth scale is very small relative to center distance
- the motion law has high-frequency content
- the reported contact correction is too large
- manufacturing tolerance approaches the reported tessellation error

## Open segments

Open bodies are assembled from the same analytical flank, fillet, addendum, and
dedendum curves as closed gears. Each curve is clipped in rolling-arc parameter
space to the active interval. The body then closes along one quarter of the
centrode. Construction padding supplies enough motion history to solve endpoint
tooth geometry, but does not define or clip the finished body. For expression
input, that padding is synthesized internally: a piecewise-quintic continuation
matches the endpoint value, tangent, and second derivative before settling to
an approximately circular centrode. The user's expression is evaluated only
over the requested interval.

An open output is intended for its finite operating range and must not be
treated as a continuously rotating closed pair. Either member may span one
complete body revolution; spans greater than one revolution remain unsupported
because they cannot form a single non-self-overlapping open body boundary.

## Sampled motion representation

CSV transmission input contains `psi`, `psi1`, `psi2`, and `psi3`. Geometry
uses a single piecewise-quintic Hermite motion interpolant constrained by
`psi`, `psi1`, and `psi2`; all evaluated derivatives through third order come
from that interpolant. Input samples are uniformly spaced, and closed sample
grids are aligned with the reduced tooth ratio.

## Surface sliding

Conjugacy and surface sliding are different quantities. For an external pair,
the relative sliding speed at contact point `Q` is proportional to

```text
(1 + psi1) * distance(Q, P)
```

where `P` is the instantaneous pitch point. An involute pair therefore has zero
sliding only as contact crosses the pitch point. Metadata reports a conservative
sliding-velocity factor and the angular correction at which the tessellated
finished solids establish contact.

## Engineering analysis not included

The geometry report does not replace:

- Hertzian contact-stress analysis
- tooth-root bending and fatigue analysis
- elastic transmission-error analysis
- lubrication and flash-temperature analysis
- three-dimensional lead/crowning design
- shaft, bearing, and housing deflection analysis
- manufacturing-process validation

Those require load, material, face width, speed, lubrication, and tolerance
inputs outside the present two-dimensional geometry contract.

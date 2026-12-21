# ADR-0604: Position gain for hovering near a rotating body

- Status: Accepted
- Date: 2026-12-21

## Context

A spacecraft that hovers over a rotating asteroid is held by feedback. The
gains have to beat the gradient of a gravity field that is poorly known before
arrival. The sources read give conditions on the eigenvalues of that gradient
at the hovering point [REF-BROSCHART-2006] or prove stability for gains that
are large enough [REF-WANG-XU-2015]. They do not say how large a gain is needed
before the field is known.

## Decision

`uncertis.engineering.aerospace.hover_gain` adds two functions.

- `hover_gain_budget` returns the smallest trace of a symmetric position gain
  for which every error can decay at least as fast as `e^(-s t)`:
  `2 w² - 4 π G ρ + 3 s²` ([EQ-AERO-HOVER-002]). Outside the body it needs only the
  spin rate and the wanted decay rate.
- `hover_feedback` returns gains that attain it for a known gradient
  ([EQ-AERO-HOVER-001]).

The proof is in `formal/StatsLabFormal/HoverGain.lean`. It joins the frequency
sum rule of ADR-0600 to the energy argument of Kelvin, Tait and Chetaev.

## Status of the result

The energy argument and the feedback law are standard. The bound is potentially
novel; literature verification is incomplete. The papers of Sawai, Scheeres
and Broschart on hovering control were not read.

## Consequences

- No point outside the body can be held by damping alone, however strong,
  including points that are linearly stable without it.
- The bound is a sum over three axes. A gain matched to a wrong gradient can
  satisfy it and still be unstable, so it rules designs out and does not
  accept them.
- The assumption that the velocity gain only takes energy out is needed. At
  the Earth-Moon triangular point a symmetric velocity gain that adds energy in
  one direction makes every error decay with no position gain at all (test
  `test_energy_adding_velocity_gain_escapes_the_budget`). For any velocity gain
  the product of the modes still requires `det(K - H) >= s^6`, so this cannot
  work at the collinear points without a position gain.
- Delay, thrust limits and errors of the navigation state are left out.

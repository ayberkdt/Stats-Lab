# ADR-0601: Interval of least orbit-correction cost

- Status: Accepted
- Date: 2026-12-21

## Context

A spacecraft on an unstable orbit is corrected at intervals chosen by
simulation campaigns or by custom. Renault and Scheeres showed numerically
that the cost per unit time has a minimum near the characteristic time of
the instability [REF-RENAULT-SCHEERES-2002]. How the best interval depends on
the kinds of noise, and what a wrong choice costs, was not available as a
formula.

## Decision

`uncertis.engineering.aerospace.correction_timing` adds the steady cost for
navigation noise, random forcing and fixed and proportional execution errors
([EQ-AERO-CORR-001]), its minimiser ([EQ-AERO-CORR-002]) and the cost when a
filter combines all fixes ([EQ-AERO-CORR-003]).

Three statements are proved in `formal/StatsLabFormal/StationKeeping.lean`:

- without proportional error the best interval is between 0.79 and 1.11
  e-folding times, whatever the mixture of the other noises;
- one manoeuvre per e-folding time then costs at most 2 % more than the best
  interval;
- a proportional error can only shorten the best interval.

The second one is a rule that needs the growth rate of the orbit and nothing
about the noise.

## Status of the result

That a best interval exists near the characteristic time is prior work. The
closed form, the window over all mixtures and the 2 % bound are potentially
novel; literature verification is incomplete. The searches made and the
papers opened are listed in `docs/research/astrodynamics-theorems/README.md`.

## Not decided here

- **Controllers that target a position.** The interval found by Renault and
  Scheeres for such a controller, 0.54 with exponent 2.508, is 1.35 e-folding
  times. It is outside the window, which holds for cancelling the unstable
  component only.
- **Filters with forcing at discrete fixes.** The filtered formula assumes no
  forcing.
- **Operational limits**, such as the smallest manoeuvre a thruster can make
  or tracking time, which push towards longer intervals.

# ADR-0606: Avoidance timing on real conjunction messages

- Status: Accepted
- Date: 2026-12-21

## Context

ADR-0603 compared avoidance policies on synthetic prediction errors with
normal changes. The conjunction messages published by the European Space Agency
[REF-ESA-CDM-2021] allow a test on recorded predictions.

## Decision

- `benchmarks/real_conjunction_timing.py` reads a local copy of the archive,
  checks its MD5 sum and stores a summary. The archive stays outside the
  repository.
- `avoidance_residual_risk` gives the fraction of the collision probability left
  by one decision for a normal or a Student t error ([EQ-AERO-AVOID-004]).

## Findings

5374 of 13,154 events have messages from 72 to 8.5 hours before closest
approach and a usable geometry.

- The reported deviation grows with a median exponent of 0.50 at 24 hours and
  0.24 at 16 hours, and faster before. The condition of ADR-0603 puts the best
  time of the typical event near 22 hours, close to common practice. Events
  differ widely: a decision at 24 hours costs a median factor of 2.4 more than
  the best of nine times. That best is known only in hindsight and is the least
  of nine noisy values, so the factor is too large.
- Estimating the exponent from the last three messages of the same event does
  not find that time. In the replay this rule was not better than 24 hours.
- More than two thirds of the changes up to the last message are smaller than
  reported, but one in a hundred is 6 to 12 times the reported deviation. A
  Student t law with 1.5 to 1.9 degrees of freedom fits; the normal law does not.
- Of the 45 changes after 24 hours beyond six deviations, 36 % have at least 70 %
  of their path in one step, against 5 % of the others. These may be manoeuvres
  of the satellite or new orbit solutions. The messages do not say which.
- A single decision at 24 hours needs 6.0 reported deviations to leave 2 % of the
  collision probability; the normal law says 3.1 and the fitted Student t law 8.9.
  Without the 84 of 1500 replayed events that contain a step beyond six
  deviations it needs 5.0. For 1 % the values are about 14 and 5.6, so the first of them
  rests on a few events.
- At equal mean residual risk the total cost of the repeated rule relative to 24
  hours is 0.77 (95 % interval 0.35 to 0.92) for 5 % and 0.46 (0.12 to 0.77)
  for 2 %. Without the events with a large step it is 0.78 (0.57 to 1.00) and
  0.57 (0.42 to 1.15).
- For 1 % restoring the full distance at every update was the cheapest rule in total
  (0.10, against 0.13 for the repeated rule), because its last update catches late
  jumps with few deviations. The thresholds of the repeated rule assume normal
  changes and are not the best ones for such data.

## Consequences

The best time follows from the growth of the error and does not need the normal
law. The number of deviations does. That deciding again beats a decision at 24 hours is
likely but not established on these data.

## Limits

The events are those of a few satellites in low orbits, 2015 to 2019. The truth
after the last message is unknown; a normal error of the last reported size
stands in for it. The true miss distance is taken as uniform. The replay assumes that
the tracking would have been the same with a manoeuvre.

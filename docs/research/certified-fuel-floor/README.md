# Certified fuel floor for unstable orbits

A programme that extends ADR-0608 from an unstable point to periodic orbits. It answers
five questions: what is the least mean velocity change for a given orbit and
navigation system, what determines it, which rules attain it, how far are common rules
from it, and how can it be used in design. The state of the art, the proofs and the
failures are recorded stage by stage.

Starting point: commit 779611ef, Python 3.12.1, NumPy 2.2.6, SciPy 1.14.1. Scaled units: the
growth rate and the noise are one. `D` is the Dawson function, `b = 0.924138873004592` the
root of `2 b D(b) = 1`, `V(0) = 0`, `V' = 2 b D` in `[-b, b]` and `V' = sign` outside, and
`V(b) = 0.607625953361768`.

**Where to start.** The newest state is stage 9 (ADR-0612):

| Document | Question |
| --- | --- |
| [JGCD_SUBMISSION_READINESS.md](JGCD_SUBMISSION_READINESS.md) | Which gates are passed, what a paper can claim |
| [FINAL_NOVELTY_AUDIT.md](FINAL_NOVELTY_AUDIT.md) | What is known, what may be new |
| [RIGOROUS_THEOREM_REVIEW.md](RIGOROUS_THEOREM_REVIEW.md) | Do the proofs hold, what is in Lean |
| [VERIFIED_ORBIT_CERTIFICATION.md](VERIFIED_ORBIT_CERTIFICATION.md) | A bound from the equations of motion on |
| [FULL_STATE_FUEL_ACCURACY_FRONTIER.md](FULL_STATE_FUEL_ACCURACY_FRONTIER.md) | Least fuel at a required accuracy |
| [PERIODIC_IMPULSE_CONTROL.md](PERIODIC_IMPULSE_CONTROL.md) | Smallest impulse, fixed cost, given times |
| [FAIR_BASELINE_COMPARISON.md](FAIR_BASELINE_COMPARISON.md) | Nine rules under equal conditions |
| [NRHO_FAMILY_ANALYSIS.md](NRHO_FAMILY_ANALYSIS.md) | The family down to the near-rectilinear orbits |
| [EPHEMERIS_VALIDATION.md](EPHEMERIS_VALIDATION.md) | One orbit in an ephemeris model |
| [INDEPENDENT_REPRODUCIBILITY_AUDIT.md](INDEPENDENT_REPRODUCIBILITY_AUDIT.md) | Attempts to refute the claims |

## Summary by kind of evidence

Machine-checked in Lean (`formal/StatsLabFormal/StationKeeping*.lean`, no `sorry`, no new
axiom):

- existence and uniqueness of `b`, the largest value of `D`, the slope and the gain of `V`,
  and that `V` has a continuous second derivative;
- the periodic normal form: the positive periodic solution `h`, the scaled mode, the
  length of the scaled period;
- the inequality for a moving price, the properties of the envelope, the factor 2.92;
- the inequalities for fuel against accuracy and for the spiral.

The audit of the contract register does not count these proofs yet: a person has to confirm that
each theorem says what the claim says.

Proved on paper, below: the use of Ito's formula, the deferral, the best price, the upper
bound, the limits for fast and slow change.

Certified by numbers: lower and upper bounds for given coefficients, checked in rational arithmetic
(stage 8).

Numerical evidence only: the least fuel from the obstacle problem, all flights.

Open conjecture: the least fuel does not fall if the same shape of `g` is stretched to a longer
period. Seventy-two random shapes gave no counterexample (OPEN_CONJECTURES.md).

Refuted: near the Moon, corrections in the best direction halve the fuel. They lose the ship.

Known: see stage 1.

## Stage 1: literature and novelty

- Alvarez [REF-ALVAREZ-2018], Lemma 2.1 and Section 3.3. Section 3.3 gives the equation of
  the best symmetric barriers for an odd drift. With no running cost and the drift `x` it
  becomes `2 b D(b) = 1`. The relation is therefore known as the condition for the best
  symmetric band. Its theorems on the optimum assume that `c(x) + q m(x)`, with the running cost
  `c` and the drift `m`, has one minimum and grows in both directions
  (Section 2, conditions i and ii). For `c = 0` and `m = x` this function is a straight line, so
  the conditions fail. They must fail: without a condition on the final deviation doing
  nothing costs nothing. The optimum over all rules in ADR-0608 needs its own proof.
- Kurtz and Stockbridge [REF-KURTZ-STOCKBRIDGE-2017] show that singular control with
  constant coefficients is a linear programme over occupation measures. The certified bound
  of stage 4 is a restriction of the dual programme with the phase as a further state.
  The paper treats models that do not depend on time.
- Simo and co-workers [REF-SIMO-ETAL-1987], read in full on 22 December 2026, use Floquet
  modes and gain functions for the place of a correction. Farres and co-workers
  [REF-FARRES-ETAL-2022] compare the direction and the size of corrections along
  halo orbits. Neither states a bound for a random deviation in the parts read.
- Vega, Manchester and Lo (arXiv 2405.20458) and a study of near-rectilinear orbits
  (arXiv 2512.01182) optimise or compare the places of corrections numerically. The second
  reports that the region near the closest approach is avoided because it amplifies errors.
  Stage 6 agrees.
- Weerasinghe (2007) requires a stable drift (setting and assumptions read on 22 December
  2026, FINAL_NOVELTY_AUDIT.md). Stockbridge (2005) was confirmed bibliographically only; no
  open copy was found. Kurtz and Stockbridge (2001) and Saarinen and Lempa (arXiv 1909.05047) were
  not read beyond the title page.
- Three searches for singular control with periodic coefficients and an average cost, and
  for a lower bound of station-keeping fuel under navigation errors, found neither.

Verdict: the constant and the band are close to known results. The deferral extends a
deterministic check in Simó et al. 1987 (FINAL_NOVELTY_AUDIT.md). The normal form, the two bounds
for periodic coefficients and their limits are potentially novel; verification is incomplete.

## Stage 2: the proof of ADR-0608 completed

**Rules.** `K` is adapted, right-continuous, of finite variation `|K|` on finite intervals, with
`E |K|_T` finite, and `dx = x dT + dW + dK`, `x_0` fixed. The rule must satisfy
`E|x_T| / T -> 0` along a sequence of times at which `E|K|_T / T` approaches its lower
limit. Without this condition `K = 0` has the cost zero and `E|x_T|` of order `exp(T)`.

**Lower bound.** `V` is even and has a continuous second derivative: at the edge the inner one
is `2 b (1 - 2 b D(b)) = 0`, the outer one is zero (`hasDerivAt_slope_edge`). An earlier
version of ADR-0608 said that it jumps there; the conclusion was right, the remark was wrong.
Ito's formula for processes with jumps gives

`V(x_T) - V(x_0) = int L V dt + int V'(x) dW + int V'(x-) dK^c + sum (V(x) - V(x-))`

with `L V = V'' / 2 + x V'`. The parts:

- `L V >= b`, with equality in the band (`slope_generator`).
- `|V'| <= 1`, so the second term is a martingale with mean zero.
- The last two terms are at least `-|K|_T`, also for jumps, as `V` changes by at most the
  size of the jump.
- `E sup |x_t|` on `[0, T]` is finite by Gronwall's inequality, as `E |K|_T` is.

So `E V(x_T) - V(x_0) >= b T - E|K|_T`. As `V(x) <= |x|`, division by `T` gives the
cost `>= b`.

**Attained.** Reflection at `±b` exists by Skorokhod's lemma. Its stationary density is
proportional to `exp(x^2)`. The mean of `L f` for `f = x^2 / 2` and the balance at the edges give
the rate of correction `exp(b^2) / int exp(x^2) dx` over the band, `1 / (2 D(b)) = b`. The
process is bounded, so the condition at the end holds. Every other symmetric band costs more
(`band_ge`), and `b` is the only solution (`edge_unique`).

**Partial knowledge.** The estimate of a Kalman filter obeys the same equation with the
innovation as noise. Known corrections do not change its error, so the bound holds for all
rules that use the measurements.

## Stage 3: periodic orbits

`dz = l z dt + s dW + c dU`, coefficients with the period `P`, `A` the integral of `l` over it,
`A > 0`, `s > 0`.

**Normal form.** `h(t)`, the integral from `t` on of `s(u)^2 exp(-2 int_t^u l) du`, is positive, periodic
and solves `h' = 2 l h - s^2`. For `x = z / sqrt(2 h)` the drift is `l - h' / (2 h) = s^2 / (2 h) = k`
and the noise `s / sqrt(2 h) = sqrt(k)`. With the clock `dT = k dt` this is
`dx = x dT + dW + g dU`, `g = c / sqrt(2 h)`. Integrating `h' / h = 2 l - 2 k` over a period
gives `int k = int l = A`. The clock is strictly increasing, so the map can be inverted, and
`U` is the same in both forms. Fuel per unit of time is `A / P` times fuel per unit of the clock.
For constant coefficients `h = s^2 / (2 l)`, `k = l`, `g = c sqrt(l) / s`, and ADR-0608
returns. If `c` is proportional to `sqrt(h)`, then `g` is constant and the least fuel is
exactly `b (A / P) / g`. In what follows `P` is the period of the clock.

**Deferral.** Let `G(T) = sup_{u >= 0} g(T + u) exp(-u)`. As `g` is periodic, the
supremum is attained for some `u <= P` if `g` is continuous. *The least fuel for `g` equals that
for `G`.* As `G >= g`, each rule for `g` can be copied with `G` and smaller corrections, so
the value for `G` is not larger. Conversely take a rule for `G` that is within `e` of the
infimum. Choose a time `S` with a mean cost and a mean final deviation per unit time within
`e` of their limits. Run it to `S`, push the deviation to zero, which costs `O(e S)`, and start
again. The new rule has bounded mean fuel in each window of length `P`. Now replace
each correction `d` at `T` by one of the same size at the best later time `T + u`. Its effect
at any time after that, `g(T + u) d exp(v - u)`, is that of the correction with `G` (`defer`).
The two deviations differ only by the corrections that still wait, which is bounded in the mean.

**Lower bound.** Let `w > 0` have the period `P`, `w <= 1 / G` and `w' >= -w`. For `F = w V` a
correction of size `d` lowers `F` by at most `w G d <= d`. By `dual_ge` the drift of `F` is at least
`b w - V(b) max(-w', 0)`:

- inside the band it is `b w + w' V`, and `0 <= V <= V(b)`;
- outside it is `b w + w' V(b) + (|x| - b)(w + w')`.

As in stage 2, the fuel is at least `b mean(w) - V(b) mean(max(-w', 0))`.

**The best price.** The mean of `w` and its fall over a period are integrals over the levels
`m` of the total length of the set `{w > m}` and of the number of its intervals. An interval
of length `L` contributes `b L - V(b)`. So every peak of `1 / G` that is narrower than
`V(b) / b = 0.6575` should be cut off, and all others kept. The result falls no faster than
`1 / G` does, so it is allowed, and no other price below `1 / G` gives more. This is
the value `floor`.

**Upper bound.** In the clock the reflected process with the constant edge `b` does not depend
on time and its mean rate of correction approaches `b` exponentially fast. Paid at the price
`1 / G` it costs `b mean(1 / G)`. Another way to see it: for a fixed rule the cost is linear in
the price, so the least cost is concave in the price, and the mean over all shifts of the
phase can only raise it.

**Factor.** `w' >= -w` gives `mean(max(-w', 0)) <= mean(w)`, so with `w = 1 / G` the ratio of the
lower to the upper bound is at least `1 - V(b) / b = 0.3425` for every orbit. The numbers that the
function returns approach this only with many cells: a review found a ratio of 86 for random
orbits with the default number.

**Review.** A second reader (a language model without access to the reasoning) rederived the claims
of this stage and of ADR-0610 and compared the code with a separate solution of the obstacle problem.
It found one error, in the code for parts with a negative growth rate; see ADR-0609. The
arguments stood.

Assumptions: linear deviations, one growing mode, white Gaussian errors, exact corrections.
Not verified: nothing in this stage rests on numbers.

## Stage 4: independent solvers

The equation of the least fuel `p` is `min(V_T + L V - p, 1 - G |V_x|) = 0` with `V` periodic
and fixed up to a constant. For the slope `q = V_x` it becomes an obstacle problem: `q(0) = 0`,
`q <= 1 / G` and `q_T + q_xx / 2 + x q_x + q = 0` where `q` is below the obstacle. Then
`p = mean(q_x(0)) / 2`. The best rule is therefore a symmetric band whose width changes with
the phase, and no correction is made where `g < G`.

For `g = 1 + 0.5 cos(2 pi T / P)`, in the order largest-response bound, `floor`, certified
bound, least fuel, `ceiling`:

- `P = 0.25`: 0.616, 0.616, 0.641, 0.653, 0.679
- `P = 0.5`: 0.616, 0.616, 0.677, 0.689, 0.733
- `P = 1`: 0.616, 0.629, 0.745, 0.755, 0.829
- `P = 2`: 0.616, 0.726, 0.864, 0.879, 0.975
- `P = 4`: 0.616, 0.877, 1.001, 1.017, 1.067
- `P = 6`: 0.616, 0.936, 1.035, 1.045, 1.067
- `P = 12`: 0.616, 1.000, 1.060, 1.061, 1.067

The certified bound comes from the dual linear programme over trigonometric sums in the
phase times even polynomials, extended linearly beyond `x = 1.6`, which removes the cut of the
infinite range. The conditions hold on a grid and, by a bound of the second derivatives,
between its points. Rounding errors are not enclosed. With the price `1 / g` and `P = 6` the
bound is 0.9321, as proposed at the start of the programme; cutting the peak gives 0.9359.

## Stage 5: fast and slow change

**Fast.** If the largest value `M` of `g` returns after each period `P`, then
`M exp(-P) <= G <= M`, so the least fuel lies between `b / M` and `exp(P) b / M`. Its limit for
`P -> 0` is `b / M`, with an error of at most the factor `exp(P)`. The proposed route by
sampled reflection is not needed.

**Slow.** With `w = 1 / G` the gap between the bounds is `V(b)` times the total fall of `1 / G`
over a period divided by `P`. The fall does not depend on `P` once `g' <= g`, where `G = g`.
So the least fuel is `b mean(1 / g)` up to an error of at most `V(b) (1/min g - 1/max g) / P`
for one peak per period, and it approaches this value from below.

**Change helps.** For the same mean of `1 / g` a constant response needs the most fuel, as the
least cost is concave in the price.

## Stage 6: orbits of the three-body problem

For `x' = A(t) x` along a periodic orbit with one real growing Floquet multiplier `m`, let
`l = ln|m| / P` and let `p` be the left Floquet vector, `p' = l p - A^T p`. Then `z = p . x`
satisfies `z' = l z` without noise, the effect of an impulse is the length of the velocity part of
`p`, and the noise enters through `p^T Q p`. A negative `m` changes the sign of `p` in each
revolution; the problem is symmetric, so nothing changes. A factor in `p` cancels between `s`
and `c`. The right vector must not be used for the effect.

The response is given for two kinds of corrections: in the best direction, and perpendicular to
the velocity, which keeps the energy. Bounds in m/s per year for a filter with 1 km, 1 cm/s and
one fix per hour, and random accelerations of 1e-7 m/s^2:

- Earth-Moon L1 halo, 11.9 days: 1.104 to 1.108; with constant energy 1.227 to 1.306
- Earth-Moon L1, orbit in the plane, 11.9 days: 1.121 to 1.126; 1.273 to 1.433
- Earth-Moon L2 halo, 14.8 days: 0.748 to 0.751; 0.900 to 1.044
- Earth-Moon L2, 6.6 days, near the Moon: 0.094 to 0.138; 0.257 to 0.296
- Sun-Earth L1 halo, 178 days: 0.125 to 0.126; 0.145 to 0.164
- Sun-Earth L2 halo, 180 days: 0.121 to 0.122; 0.137 to 0.145

They scale with the errors of navigation. Real missions add errors of execution, which these
numbers leave out.

Flights in the full equations, 40 ships, one year, a filter for all six coordinates, the clock
set to the crossing of the plane once per revolution:

- L2 halo: corrections in the best direction with the rule of the upper bound need
  0.757 ± 0.010 (bounds 0.748 and 0.751). With constant energy the rule needs 1.033 ± 0.014
  (0.900 and 1.044), the constant band of ADR-0608 1.147 ± 0.016, and corrections to zero
  after every 0.8 e-folding times 1.847 ± 0.022.
- L1 halo: 1.124 ± 0.013 (1.104 and 1.108). With constant energy 1.323 ± 0.016 (1.227 and
  1.306), constant band 1.320 ± 0.015, corrections to zero 1.961 ± 0.016.
- All ships were kept. The rule makes 1,200 to 1,800 small corrections a year, the schedule
  220 to 310. The many small ones follow from the lack of a smallest impulse in the model.

**Where the theory ends.** The orbit near the Moon passes its centre at 3,250 km. At 3 % of the
errors the rule with constant energy needs 0.292 ± 0.007 between the bounds 0.257 and 0.296. A
constant band needs 0.461, one correction to zero per revolution 0.403 at the best and 0.418 at
the far point. At the full errors the same rule needs 2.3, about eight times the linear value, with
all ships kept; the other rules lose 25 to 40 of 40 ships. The deviations of tens of
kilometres are then no longer small against the distance of the passage.

**A wrong turn.** In the first flights the ships followed a timetable. The random
accelerations and the corrections change the energy, the period drifts, and the distance from the
timetable grows without bound, although the unstable mode is held. In 24 revolutions the
linear model gave 251 km. Setting the clock at the crossing of the plane removes this on the halo
orbits. Missions with a fixed phase, for example to avoid eclipses, need corrections that hold
the energy as well; their bound is not this one.

## Stage 7: navigation, and fuel against accuracy

**Navigation.** For measurements `y = H x + noise` with the spectral density `R` the
estimate has the noise `s^2 = p^T P H^T R^-1 H P p`, where `P` is the covariance of the error. A
fix with the standard deviation `e` after every time `d` has the density `e^2 d`. The
benchmark takes `s^2` from the fall of the variance of `z` at each fix, which has this
limit for short intervals and holds for long ones, too. Only sensors of position and velocity
in all axes were used. Range, range rate, gaps, biases and correlated errors were not studied.

**Accuracy.** Among all rules with a root mean square of `z` of at most `q` the band with this
value needs the least fuel (ADR-0610). In scaled units the edge `a` gives the fuel `1 / (2 D(a))`
and the mean square `a / (2 D(a)) - 1/2`: fuel 2.96, 1.17 and 0.94 for `q` = 0.1, 0.3 and 0.5, and
0.924 from 0.595 on. This is the front of the growing part. The front of the ship, which includes
the centre modes, is open; the flights show that they grow slowly to 7 to 19 km in a year on the
halo orbits.

## Stage 8: operational limits

ADR-0611 replaces the quick bounds by checked certificates, solves the problem with a smallest
impulse or a fixed cost for constant coefficients, and compares the rules with regulators, target
points and a simple predictive controller. The documents:

- [Proofs](PERIODIC_CONTROL_PROOFS.md) and [audit of results and assumptions](THEOREM_ASSUMPTION_AUDIT.md)
- [Literature and novelty](LITERATURE_AND_NOVELTY_AUDIT.md)
- [Certification protocol](CERTIFICATION_PROTOCOL.md)
- [Operational limits](OPERATIONAL_CONTROL_THEORY.md)
- [All six coordinates](FULL_STATE_TRACKING_ANALYSIS.md),
  [comparison with other rules](BASELINE_COMPARISON_REPORT.md) and
  [Monte Carlo runs](MONTE_CARLO_VALIDATION.md)
- [Where the results fail](FAILURE_REGIMES.md) and [open questions](OPEN_CONJECTURES.md)
- [Readiness for a journal paper](JGCD_READINESS_REPORT.md): not ready

A largest thrust, delays and correlated noise are open.

## A growing oscillation

For a growing part that turns, with equal noise and effect in all directions, the least fuel is
`1.567 s sqrt(l) / c`, attained by a disc of radius `1.121 s / sqrt(l)`, for every rate of turn
(ADR-0610). At a triangular point the effect depends on the direction, and the number is a lower
bound.

## Reproduce

`PYTHONPATH=src python benchmarks/station_keeping_bounds.py --output FILE` takes about a
minute on six cores. Seeds are fixed. `station_keeping_certificates.py` takes three minutes on
five processes, `station_keeping_impulses.py` and `station_keeping_baselines.py` have the runs of
stage 8, and `figures/make_figures.py` the figures. Lean: `formal/check.sh`.

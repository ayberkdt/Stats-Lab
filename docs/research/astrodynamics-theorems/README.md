# Theorems for astrodynamics: equilibria, hovering, timing, nonlinear measurements

Date: 2026-12-21. Decision records: ADR-0600 to ADR-0604. Lean sources:
`formal/StatsLabFormal/EquilibriumFrequencySum.lean`, `StationKeeping.lean`,
`NonlinearMeasurement.lean`, `AvoidanceTiming.lean` and `HoverGain.lean`.

## 1. Frequencies at a rotating equilibrium

A point at rest in the frame of a body that spins at the constant rate `w` has
three angular frequencies. Their squares satisfy

`f1² + f2² + f3² = 2 w² + 4 π G ρ`,

with `ρ` the density at the point ([EQ-AERO-RELEQ-002]). The gravity model
does not enter. Outside the body the sum is `2 w²`. With ordinary frequencies
`1 / period` the rule reads `2 / P² + G ρ / π`, with `P` the spin period.

What it is for:

- a test of a computed or published set of frequencies;
- the out-of-plane frequency from the two in-plane ones, or the growth rate
  of an unstable direction from the two oscillations;
- the local density, for a particle that oscillates inside a medium.

### Attempts to refute it

- 400 random fields with a random spin axis, each the field of two to seven
  random point masses: largest relative defect 2e-15. All are vacuum fields; the
  density term was not sampled at random.
- 295 relative equilibria of three to five bodies, where the sum over all
  `3 N` modes is `2 N w²`: largest relative defect 1.4e-16.
- 12 407 stable points among 200 000 random fields: none broke the bounds
  `f² < 2 w²` and `-det H ≤ 8 w⁶ / 27`.
- The stable point of asteroid Bennu. The periods computed from its gravity
  model are 5.8, 8.6 and 3.9 h [REF-SCHEERES-ETAL-2019-BENNU] and the spin period is 4.296056 h
  [REF-LAURETTA-ETAL-2019]. The sum is 1.006 times the rule, and rounding to
  0.1 h allows 0.984 to 1.028. From the two in-plane periods the rule gives
  3.92 h for the third. The source notes that the stability of the point is
  sensitive to the details of the gravity field. The rule holds in either case.

## 2. When to correct an unstable orbit

Let `u` be the interval between manoeuvres in e-folding times of the unstable
direction. With navigation noise, random forcing and a fixed execution error
in any proportion, the interval of least cost per unit time solves
`u = 1 + β e^(-2u)` with `β` between -1 and 1 ([EQ-AERO-CORR-002]). It follows,
with proof, that

- the best interval is between 0.79 and 1.11 e-folding times;
- one manoeuvre per e-folding time costs at most 2 % more than the best;
- an execution error proportional to the manoeuvre can only shorten the best
  interval.

The growth rate of a real orbit varies. Let `u` be its integral between two
manoeuvres. Whatever the schedule, the corrections cannot cost less than one
manoeuvre per optimal `u`, so manoeuvres should be spaced by equal accumulated
growth and not by equal time (`schedule_floor`). This assumes noise that is
constant in the coordinate of the unstable mode; the size of a manoeuvre per
unit of that coordinate also varies along an orbit, which the theorem leaves
out.

If a filter combines all past fixes there is no best interval: the cost rate
is `2 σ sinh(u) / T` and falls towards `2 σ Λ` as manoeuvres become more
frequent ([EQ-AERO-CORR-003]).

### Attempts to refute it

- Monte Carlo of the linear model for navigation noise, forcing, fixed and
  proportional errors: agreement within 2 %.
- The full equations of the restricted three-body problem about a Sun-Earth
  L2 halo orbit with a period of 179.6 days and an e-folding time of 25.3
  days: 1500 spacecraft for three years, 1 km and 1 mm/s errors. The cost at
  eight intervals from 0.5 to 2.5 e-folding times follows the formula within
  0.8 % after one common factor is removed, and within 3.2 % with a 5 %
  execution error. The cheapest interval of the grid is 1.1 (28 days).
- The published interval of Renault and Scheeres, 1.35 e-folding times, is
  outside the window. Their controller also drives the position to the
  target, so the theorem does not cover it. The window is a statement about
  cancelling the unstable component only.

## 3. The two together

At an unstable point the sum rule gives the growth rate `g` from the two
oscillation periods alone: `g² = f1² + f2² - 2 w²`. The second result turns it
into the time between manoeuvres. At the Sun-Earth L1 point the in-plane and
vertical periods are 175.1 and 181.2 days, so an error doubles in 15.9 days
and the best interval for navigation noise is 25.5 days. The operations paper
of the WIND spacecraft states a doubling time of 16 days from experience and
an interval of about three months (Brown and Petersen, NTRS 20140017813).

By the formula, 90 days is 3.9 e-folding times and costs about 4.5 times the
minimum. This is not advice for that mission: the model leaves out the cost of
operating a manoeuvre, the smallest manoeuvre a thruster can make and the
tracking filter.

## 4. When a nonlinear measurement may be used

A linear filter update drops the nonlinear part `r` of a measurement. Let `q`
be the prior variance of the measured quantity and `b` a bound on `E r²`, with
nothing assumed about how `r` depends on the state error. Then

- the measurement can be guaranteed to reduce the error if and only if
  `b < q`; the noise variance does not enter ([EQ-FILT-REM-001]);
- the best guaranteed error is that of a Kalman update with the noise
  variance `R / (1 - √(b/q))²` ([EQ-FILT-REM-002]). This gives a formula for
  the inflation that underweighting rules set by experience.

### Attempts to refute it

- 3000 random cases of the scalar law against a grid of gains: the formula is
  never above the grid minimum beyond rounding.
- States of one to four components: below the threshold a gain with a
  guaranteed improvement was found in 1939 of 1939 cases; above it, 300 random
  gains per case gave none in 2014 cases.
- Range measurement at distance 1000, radial deviation 1, noise variance
  0.01, 400 000 samples. With a cross-range deviation of 20 the ordinary update
  claims 0.0099 and has 0.128; the new bound is 0.130. With 50 the ordinary
  update has 4.6, worse than the prior value 1; the new rule refuses the
  measurement.

## 5. When to make an avoidance manoeuvre

Let `t` be the time left before a predicted close approach and `D(t)` the miss
distance required for a prediction made then. Waiting shrinks `D` and raises
the price of a displacement as `1 / t`. For one decision, with the expected
velocity change as the only cost, the best time is where

`t D'(t) / D(t) = 1 / 2`,

that is, where the required distance grows like the square root of the time
left ([EQ-AERO-AVOID-002]). The proof covers every `D` that lies above its
tangent, and the error model of the code with a margin, for a miss on either
side. Three special cases, without a fixed margin:

- an error `a` that remains and a drift `b t` give `t = a / b`; acting at twice
  or half that time costs 25 % more;
- a further variance `c t^m` gives `b² t² + (m - 1) c t^m = a²`;
- steady tracking, with a variance `r / (T - t)`, gives `t = T / 2`.

The last case is narrow. It needs direct tracking of the miss distance, no
earlier knowledge, no fixed error and no margin. Knowledge worth a tracking time
`q` moves the best time to `min((T + q) / 2, T)`. A margin as large as the
prediction error at `T / 2` moves it to `0.59 T` with `n` of two deviations and
`0.65 T` with one, and a fixed error also moves it earlier. If the miss distance has
to be extrapolated from a tracked velocity, the error grows with `t` as well and
the best time is as late as possible.

Without a margin and for a small body every decision time leaves the same
fraction of the collision probability, 2.9 % at three standard deviations, so
these comparisons are at equal risk.

### Repeated decisions

After each new prediction the cheapest rule has two thresholds: act when the
predicted miss is between them and move to the upper one. Near a predicted
direct hit it waits, because the side on which to pass is still open.

The comparison uses 1000 synthetic close approaches with updates every eight
hours. Every policy is tuned, case by case, to leave 1 % of the collision
probability that the case has without a manoeuvre. That is a relative
reduction, not an absolute probability of 0.01. Ratios of the expected velocity change, as
geometric means with 95 % bootstrap intervals over the close approaches:

- best single time to a decision at 24 hours: 0.477 (0.461 to 0.495);
- repeated rule to a decision at 24 hours: 0.404 (0.393 to 0.416);
- repeated rule to the best single time: 0.847 (0.840 to 0.853), above one in
  5 % of the cases.

The arithmetic means of the same ratios are 0.55, 0.44 and 0.854. They do not
divide to each other, since a mean of ratios is not the ratio of the means; the
geometric means do. An execution error of 5 % of each displacement changes the
arithmetic mean of the third ratio by -0.0041 (95 % interval -0.0042 to
-0.0040), paired over the cases: a real but negligible change.

Two earlier numbers are withdrawn. Three pilot cases compared the rules at the
same number of deviations and not at the same risk, so their savings of 11 to 44 %
do not count. A first version of the comparison used random paths and broke the
equality of risk by up to 154 %; the present one integrates the distribution and
keeps it within 1.3 %. An independent review found that the first numerical rule
behind the thresholds understated their cost, by about 2 % for these updates and by
up to 48 % for a few far-apart ones. The averaging is now exact.

### Real conjunction messages

The synthetic errors change by normal steps. Conjunction messages of the European
Space Agency from 2015 to 2019 [REF-ESA-CDM-2021] test this on 5374 events
(ADR-0606, `benchmarks/real_conjunction_timing.py`).

- The typical growth of the reported deviation puts the best time near 22 hours,
  so the common 24 hours is well placed for a typical event. Single events differ
  widely, but reading the growth off the last three messages of the event does
  not find its best time.
- The normal law fails in the tails. One change in a hundred is 6 to 12 times
  the reported deviation, and a Student t law with fewer than two degrees of
  freedom fits. One decision at 24 hours then needs 6 deviations to leave 2 % of
  the collision probability, where the normal law says 3.1.
- Of the 45 changes after 24 hours beyond six deviations, 36 % consist mostly of one
  step, against 5 % of the others. Such steps may be manoeuvres or new
  orbit solutions. Without the 84 of 1500 events that contain a step beyond six
  deviations the decision needs 5.0 deviations for 2 %.
- The best time does not depend on the law of the error, but the risk left does
  ([EQ-AERO-AVOID-004]).
- The repeated rule costs less than 24 hours in total: 0.77 (0.35 to 0.92) at 5 %
  residual risk and 0.46 (0.12 to 0.77) at 2 %. Without the events with a large step
  the values are 0.78 (0.57 to 1.00) and 0.57 (0.42 to 1.15), so the advantage is likely
  but not established on these data.

## 6. Position gain for hovering

Near a point that rotates with a body, feedback has to beat the gradient of
the field. If every error is to decay at least as fast as `e^(-s t)` and the
velocity gain only takes energy out, the trace of the position gain is at least

`2 w² - 4 π G ρ + 3 s²` ([EQ-AERO-HOVER-002]).

The shape of the body does not enter. For Bennu's spin period of 4.296 h and an
error that decays by `e` in ten minutes the minimum is 8.7e-6 1/s², of which
the body causes 4 % through its spin.

### Attempts to refute it

- 300 stable closed loops with random vacuum fields, random symmetric position
  gains and random dissipative velocity gains: none was below the bound.
- Dropping the condition on the velocity gain refutes the bound. At the
  Earth-Moon triangular point a symmetric velocity gain with one negative
  eigenvalue makes every error decay without any position gain, with a rate of
  0.25 in units of the orbital rate. Ordinary damping there makes the point
  unstable.

### Velocity feedback alone

The counterexample leads to an exact statement. For any real velocity gain the
product of the six modes is `det(K - H)`, and that is the only obstacle
([EQ-AERO-VHOLD-001]):

- with a negative determinant one error grows whatever the velocity gain is;
- with a positive one the fastest possible decay rate is `det(K - H)^(1/6)`, and
  it is attained. Unless `K - H` is a multiple of the identity, all six modes
  can be chosen freely up to their product.

Without any position gain this separates the places near a rotating body.
Triangular libration points can be held, at most at the rate
`(6.75 m (1 - m))^(1/6)`; collinear ones cannot. Over the equator of a sphere all
heights above the synchronous radius can be held and none below.

The velocity gain here is active feedback that can add energy, not friction.
Friction alone holds no point outside the body, L4 included
([EQ-AERO-HOVER-002]).

Where the determinant is negative, a position gain along one axis is enough. Its
norm must exceed the smallest eigenvalue of `H` in size, and no gain with a smaller
norm works ([EQ-AERO-VHOLD-002]); the spectral and the Frobenius norm give the same
bound, since a gain of rank one reaches it. At the Earth-Moon point L1 the bound is 4.15
along the track, against 11.3 along the line to the Moon, and the gain pushes away
from the point. A gain further above the bound raises the fastest rate, and the part above
it is also the margin against errors of the field along that axis.

Checks (`benchmarks/velocity_hold.py` and the tests):

- 600 random vacuum fields: the requested rate was met in all, with a position gain
  above the bound in the 120 cases that need one. 700 random velocity gains, some
  near the best ones, never beat the limit.
- In the full three-body problem velocity feedback alone brought a spacecraft back
  to L4 from 0.01 lunar distances (3844 km), for 26 m/s at 0.4 of the fastest rate.
- An independent review found that the first version could return an unstable gain when
  one eigenvalue of `K - H` was 1e-12 of the others. The gain is now checked in
  exact arithmetic, and cases that are not resolved are refused.

What limits the use at L4:

- At the fastest rate all six modes coincide, errors decay like `t^5 e^(-s t)`, and
  a relative error `d` of the field moves the modes by about `d^(1/6)`. An error
  of 1e-4 costs 31 % of the rate there, 8 % at 0.7 of the fastest rate and
  0.6 % at 0.4 of it.
- The smallest eigenvalue of `K - H` bounds the margin whatever the gain: 0.0273,
  or 0.9 % of the largest one. With random errors of 1 % 21 % of the cases fail.
- The gradient of the Sun's tide, frozen in any direction, moves this eigenvalue
  between 0.0217 and 0.0384. It keeps its sign.
- The tide also pushes. Feedback that does not know the Sun ends in a
  motion up to 2900 km from L4 and spends about 85 m/s a month against it. A
  real design would follow a reference path that contains the Sun.

At L1 with a position gain of 5.2 and at L2 with 4.9 no error of 3 % caused a failure.

### A rule that changes with time

The determinant only limits constant gains. Stop the deviation in velocity,
coast, and the velocity that appears shows the position. One impulse then makes the
next coast end at zero deviation ([EQ-AERO-VTARGET-001], ADR-0607). This works for
short coasts exactly when `det H` is not zero. So L1 and L2 can be held with
velocity measurements alone, and a halo orbit too. The price is the
measurement error: along one axis with growth rate `k` and with two equal coasts the position error at
the stops is at least `3.264 / k` times the velocity error ([EQ-AERO-VTARGET-002]).

In the full Earth-Moon problem (`benchmarks/velocity_targeting.py`) a start 1000 km
from L1 ends 20 km away after one cycle of 3 days and 4 m away after two.
Velocity errors of 1 cm/s leave 5.0 km and cost 21 m/s a year. On a halo orbit with a
period of 6.57 days errors of 1 mm/s leave at most 2.2 km along the orbit, for
12 m/s a year. At L3 and L4 `det H` is small and force gradient errors of 1 %
usually defeat the rule. Section 7 treats a filter that uses all measurements.

## 7. The least fuel with noisy navigation

Section 2 finds the best interval for corrections that cancel the unstable
component. Here the rule is free: impulses or thrust, at any time, of any size.

**What can be known.** In a mode that grows like `exp(l t)` the velocity is `l` times
the position, whatever the forces are, if it is measured in the frame in which the
deviation grows (for a libration point the rotating one). So the best filter for a
velocity sensor with noise `r` (error times the square root of the time between
measurements) leaves the position error `r sqrt(2 / l)` at every such point
([EQ-AERO-SKFLOOR-001], ADR-0608). Position and velocity sensors are worth the same if
their errors differ by the factor `l`: 1 km and 7.8 mm/s at the Earth-Moon point L1.

**What it costs.** The estimate performs a random walk of intensity `s` on top of its
growth. Every rule that keeps it bounded in the mean needs at least

`0.924 s sqrt(l) / c`

of velocity change per unit time, where `c` is the effect of a unit impulse. The number
is the place where the Dawson function is largest. One rule attains the bound: leave the estimate alone
below `0.924 s / sqrt(l)` and push it back to this edge, not to zero
([EQ-AERO-SKFLOOR-002]). Corrections to zero at the best interval, 1.15 doubling times,
cost 52 % more ([EQ-AERO-SKFLOOR-003]).

The rule of section 2 for a filter that combines all fixes corrects to zero at every
fix. Its cost does not fall if fixes become more frequent, while the floor falls with
the square root of the time between them.

### Attempts to refute it

- The full three-body problem of the Earth and the Moon for one year, with velocity
  measured once an hour with 0.15 m/s (`benchmarks/station_keeping_floor.py`): the best
  band needs 21.03 ± 0.15 m/s at L1 (floor 20.82) and 12.30 ± 0.12 at L2 (floor 12.28).
  Bands 0.4 and 2 times as wide need 31 and 74 % more than the floor at L1.
- The floor covers the growing part only. The impulses drive the oscillations about
  the point: the root mean square distance is 111 km. Tilting each impulse by 0.1
  against them lowers this to 61 km for 0.5 % more fuel.
- A dynamic programme over all rules, not only bands, finds the same 0.924.
- Simulated rules that jump to zero, use unequal edges or remove a fixed share per
  step cost at least 10 % more than the floor.

### Orbits, accuracy, spirals

ADR-0609 extends the floor to periodic orbits: all of them reduce to one function on a
scaled clock, corrections wait for the best place within reach, and the least fuel lies
between two numbers that need no optimisation. On the Earth-Moon L2 halo orbit the bounds are
0.748 and 0.751 m/s a year for the assumed sensor, and a flight in the full equations needs
0.757 ± 0.010. ADR-0610 gives the least fuel for a prescribed mean square, and for a deviation
that turns while it grows. Proofs, failures and prior work:
[Certified fuel floor](../certified-fuel-floor/README.md).

## 8. Prior work and novelty

Status of the results on equilibria, correction timing, avoidance timing,
hovering, velocity feedback and the least fuel: **potentially novel, literature verification incomplete**. The result
on nonlinear measurements is **known theory** in a new use.

Sum rule.

- For nearly circular orbits about an axisymmetric body the rule is known:
  `w_r² + w_z² = 2 W² + 4 π G ρ`, with the third frequency zero. It is Eq. (33)
  of [REF-IGATA-2025], which credits Kluzniak and Rosinska (2013), and in vacuum
  Eq. (20) of [REF-BOLLIMPALLI-2022], which credits Shu (1984). Neither
  credited work was read. The result here extends it to a body of any shape.
- The counterpart for a charged particle in a Penning trap is the
  Brown-Gabrielse invariance theorem.
- Searched without a hit in the text: Jiang and co-workers on equilibria of
  irregular bodies (arXiv 1403.5025, 1403.0405, 1507.07746) and
  arXiv 2604.07975. The abstract-level searches for asteroid and libration
  equilibria found no statement of the rule.
- Not read: the textbooks on small-body, celestial and galactic dynamics. The
  proof is a few lines, so one of them may contain the rule.

Correction timing.

- Renault and Scheeres [REF-RENAULT-SCHEERES-2002] minimise the same cost per
  unit time and find numerically a best spacing near the characteristic time.
  That finding is theirs. They ignore execution errors.
- Renault and Scheeres [REF-RENAULT-SCHEERES-2003] give the mean cost of three families of
  rules in closed form. Scheeres [REF-SCHEERES-2003], eq. 115, derives one correction per
  growth time for an error of the state estimate without process noise.
- Gustafson and Scheeres [REF-GUSTAFSON-SCHEERES-2009] choose the update interval of a
  continuous linear feedback for the least mean energy per time.
- Farrés et al. (NTRS 20220005226), Petersen (NTRS 20190028877) and Brown and
  Petersen (NTRS 20140017813) treat station keeping at the libration points;
  a text search found no best interval in closed form.

Nonlinear measurements.

- Zanetti, DeMars and Bishop [REF-ZANETTI-DEMARS-BISHOP-2010] derive the
  second-order terms for a Gaussian prior error and bound them to choose the
  underweighting factor. The dependence between the remainder and the error is
  not part of a worst case there.
- The scalar law is the one-state case of split covariance intersection, whose
  optimality is proved in [REF-CROS-ETAL-2023]. It was derived here first and
  compared afterwards: the two agree to 2e-12 on 2000 random cases. The state
  update therefore uses split covariance intersection itself.

Avoidance timing.

- Ferrara et al. [REF-FERRARA-ETAL-2025] learn a policy for the same trade and
  compare it with a decision at 24 hours. No condition for the best time is
  given.
- Pavanello et al. (arXiv 2606.01169) compute the latest start of a manoeuvre,
  and Gonzalo, Colombo and Di Lizia (arXiv 2012.12651) the displacement for a
  given lead time. A text search found no best decision time.

Velocity feedback.

- The theorem of Kelvin, Tait and Chetaev concerns gyroscopic stabilisation of an
  unstable potential, which needs an even number of unstable directions, and its
  loss when damping is added. Here the velocity term is unrestricted and the question
  is the fastest rate.
- Udwadia [REF-UDWADIA-2020] shows for generic systems with an even number of
  unstable directions that gyroscopic terms and indefinite damping can stabilise
  them. No fastest rate is given in the parts read.
- Hao [REF-HAO-2026] treats positive definite stiffness and a given damping,
  with the skew velocity term as the unknown.
- Searches for pole assignment with velocity feedback only and for hovering without
  position measurement did not find the smallest gain. Correction: the first
  version of this note called the rate new. Freitas and Lancaster
  [REF-FREITAS-LANCASTER-1999] found the best rate for symmetric matrices in
  1999 and showed that it is attained; only their abstract was read. The
  literature on inverse quadratic eigenvalue problems was seen as abstracts only.

Return with velocity measurements.

- That periodic output feedback can place the poles of a linear system is known
  [REF-CHAMMAS-LEONDES-1979]. The explicit rule, the condition on `H` and the least
  error were not found.
- Farquhar (NTRS 19680021946) holds collinear points with range and range rate
  along one axis, so with position data. Searches for station keeping on velocity
  alone found none.
- Christian [REF-CHRISTIAN-2019] proposes a sensor that measures velocity only.

Least fuel.

- Farquhar [REF-FARQUHAR-1968] and Breakwell [REF-BREAKWELL-1973] treat station
  keeping under measurement noise with quadratic costs. Neither gives a bound on the
  mean velocity change in the parts read.
- Reflection at two barriers is the known form of the best control of bounded variation
  with an average cost [REF-ALVAREZ-2018]; the example there is a stable process
  with a running cost. The mathematics here is an instance of that theory or close to it.
- Searches for a floor of station-keeping fuel under navigation errors, and for the
  unstable process without a running cost, found no closed form.
- Not read: the dissertation of Ratner (1973), on which the report of Breakwell rests.

Hovering.

- Broschart [REF-BROSCHART-2006] gives stability conditions with the
  eigenvalues of the Hessian of the potential, and Wang and Xu
  [REF-WANG-XU-2015] prove stability for gains that are large enough. A text
  search found no minimum for the sum of the gains.
- The energy argument is that of Kelvin, Tait and Chetaev.
- Not read: the papers of Sawai, Scheeres and Broschart on hovering control.

## 9. Limits

The least fuel assumes one real growing mode with a constant rate, Gaussian white errors
and exact impulses of any size. Biases and errors that are correlated in time are outside it.

The velocity-only return leaves out errors of the impulses, the Sun and the
eccentricity of the orbit of the Moon. It uses only the last measurement.

The sum rule needs a constant spin rate and spin axis, no damping and forces
that do not change in time in the rotating frame. A tumbling asteroid and an
eccentric binary are outside it.

All results on motion are linear. They say nothing about large excursions, nonlinear
stability or the size of a stable region. The one on correction timing assumes a constant
growth rate, although the Floquet growth of a halo orbit varies along the
orbit, which the experiment above covers for one orbit only.

The avoidance results leave out the delay between decision and manoeuvre, a
smallest impulse, the return to the original orbit and the second axis of the
encounter plane. After `N` revolutions the displacement differs from `3 t dv` by
at most `0.22 / N` of its size, so times below about one revolution are outside
them. The error levels of the synthetic comparison were chosen by hand. The real
messages cover a few satellites in low orbits, and the truth after the last message is
unknown.

The hovering bound is a sum over three axes. It assumes exact knowledge of the
state and no delay.

## 10. Open questions

In the order in which they look promising:

1. **The best rule in closed form along an orbit.** ADR-0609 bounds the least fuel from both
   sides, and [a separate note](../certified-fuel-floor/README.md) has the proofs. Whether the
   least fuel always rises with the period of the change is open.
2. **Bounded oscillations at no cost.** Tilting an impulse by a small angle changes the
   fuel in second order and the oscillation in first order. This suggests that the
   floor can be approached with a bounded distance; the experiment agrees, a proof is
   missing.
3. **Spirals with unequal effects.** For equal effects in all directions the least fuel is
   known (ADR-0610). At L4 beyond the critical mass ratio the effects differ, and neither
   the disc nor an ellipse is known to be best.
4. **Fuel against distance.** The front for the growing part is known (ADR-0610). The one for
   the distance of the ship, with the oscillations, is not.
5. **Smallest impulse and fixed cost.** Thrusters have a smallest impulse. The best rule
   then jumps from an outer to an inner edge; closed forms may exist.
6. **Unequal coasts** for the rule of ADR-0607. A search suggests `sqrt(7) / k` as the
   least largest error. A filter makes the rule less important.

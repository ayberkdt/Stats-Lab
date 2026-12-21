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

Without a margin and for a small body every decision time leaves the same
fraction of the collision probability, 2.9 % at three standard deviations, so
these comparisons are at equal risk.

### Repeated decisions

After each new prediction the cheapest rule has two thresholds: act when the
predicted miss is between them and move to the upper one. Near a predicted
direct hit it waits, because the side on which to pass is still open.

Three pilot cases had suggested a saving of 11 to 44 % against the best single
time. They compared the rules at the same number of standard deviations and
not at the same risk. At that setting the repeated rule left less risk, for
example 0.8 % against 2.9 %. The larger comparison tunes every policy to leave
1 % of the collision probability on 1000 synthetic close approaches with
updates every eight hours. Mean ratios of the expected velocity change, with
95 % bootstrap intervals over the close approaches:

- best single time to a decision at 24 hours: 0.55 (0.54 to 0.57);
- repeated rule to a decision at 24 hours: 0.44 (0.43 to 0.45);
- repeated rule to the best single time: 0.854 (0.847 to 0.860), above one in
  5 % of the cases;
- restoring the full distance at every update to a decision at 24 hours: 2.3
  (2.2 to 2.4).

With an execution error of 5 % of each displacement the third ratio is 0.849
(0.842 to 0.856). The first version of the comparison used random paths and
broke the equality of risk by up to 154 % in single cases; the present one
integrates the distribution and keeps it within 1.3 %. On four cases it agrees
with 1.5 million simulated paths within their noise. An independent review found
that the first numerical rule behind the thresholds understated their cost, by
about 2 % for these updates and by up to 48 % for a few far-apart ones. The
averaging is now exact.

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

## 7. Prior work and novelty

Status of the results on equilibria, correction timing, avoidance timing and
hovering: **potentially novel, literature verification incomplete**. The result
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
- Gustafson and Scheeres (2009) study update times for continuous control.
  Only the abstract was seen.
- Farrés et al. (NTRS 20220005226), Petersen (NTRS 20190028877) and Brown and
  Petersen (NTRS 20140017813) treat station keeping at the libration points;
  a text search found no best interval in closed form.
- Not read: the 2003 journal article of Renault and Scheeres.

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

Hovering.

- Broschart [REF-BROSCHART-2006] gives stability conditions with the
  eigenvalues of the Hessian of the potential, and Wang and Xu
  [REF-WANG-XU-2015] prove stability for gains that are large enough. A text
  search found no minimum for the sum of the gains.
- The energy argument is that of Kelvin, Tait and Chetaev.
- Not read: the papers of Sawai, Scheeres and Broschart on hovering control.

## 8. Limits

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
them. The error levels of the comparison were chosen by hand.

The hovering bound is a sum over three axes. It assumes exact knowledge of the
state and no delay.

# ADR-0300: Triangular and arcsine reading laws and a Student t prior of the location of non-normal readings

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`uq.gum_bayes_nonnormal` gives the posterior of a location from Student t,
Laplace and rectangular readings with a flat or a normal prior of the
location. Readings of an instrument with a known resolution or a known
sinusoidal disturbance have a triangular law (the sum of two rectangular
errors) or an arcsine law (a sine of random phase), and the normal prior is
too light-tailed for a prior that should give way to the data when they
disagree with it. The package did not cover the two laws and offered no
heavy-tailed prior.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. The Student t density, the Taylor
expansions behind the two limits and adaptive Gauss-Legendre bisection are
classical and were not read.

## Decision

1. **New module `uq.gum_bayes_reading_laws` (layer 2)**, standard library
   only, using `uq.gum_bayes_nonnormal.LocationPrior` and the Gauss-Legendre
   rule of `uq.gum_bayes_scale_priors`; the existing module is not changed
   and its public API is unchanged. Exports are added to `uncertis.uq`.
   - `triangular_posterior`, `arcsine_posterior` and the general
     `reading_posterior` with `ReadingLaw` (`triangular_reading_law`,
     `arcsine_reading_law`, `student_t_reading_law`, `laplace_reading_law`,
     `rectangular_reading_law`, and `reading_law` to convert an `ErrorLaw`)
     [EQ-MEAS-GUM-100], [EQ-MEAS-GUM-101], [EQ-MEAS-GUM-102].
   - `StudentTLocationPrior` and `student_t_location_prior`, accepted with
     every reading law besides the flat and normal priors
     [EQ-MEAS-GUM-102].
   - `ReadingPosterior` with `mean`, `standard_deviation`, `pdf`, `cdf`,
     `quantile`, `interval` (shortest credible interval) and the tail
     exponent [EQ-MEAS-GUM-104].
2. **The support is the intersection of the supports.** For the bounded laws
   (half-width `a` known) the posterior lives on `(max x - a, min x + a)`, the
   interval of the rectangular posterior, and `a` must exceed the half-range.
   The triangular posterior is a polynomial of degree `n` between consecutive
   readings; the arcsine posterior has inverse-square-root singularities at
   the two ends, removed by `mu = lo + 2 (a - R) sin^2(theta / 2)`, which
   cancels both singular factors exactly. Two readings tied at the largest
   (or smallest) value give a non-integrable posterior and are rejected.
3. **Quadrature by adaptive Gauss-Legendre panels**, not by a closed form: 8
   nodes, a panel is bisected until the rule on it and on its halves agree to
   1e-13 of the sum of absolute panel integrals; the integrals are the mass,
   the first and the second moment. A free law (Student t, Laplace) is
   integrated in `w = asinh((mu - c) / sigma)` over a window found by a scan
   (at most `|w| <= 300`), with a breakpoint at every reading. The tail
   exponent decides whether the mean and standard deviation exist; they are
   `None` otherwise, and an exponent of one or less is rejected.
4. **The shortest interval is searched, not assumed symmetric.** The arcsine
   posterior of one reading has its shortest 95 % interval at an end of the
   support (width 3.975 against 3.988 for the central one); the search scans
   25 levels with the end levels included and refines by golden section.
5. **The two limits of the t prior are stated with their rates.** As the
   prior scale `s` grows the posterior tends to the flat-prior posterior with
   differences of order `s^-2`; as the degrees of freedom `nu` grow it tends
   to the normal-prior posterior with differences of order `nu^-1`. The first
   coefficient of each is given by a covariance under the limit posterior
   [EQ-MEAS-GUM-103].

## Consequences

- A posterior of five readings costs about 7 ms and a shortest interval about
  40 ms; free laws with several modes cost more.
- The half-width (or scale) is known. An unknown half-width for the triangular
  and arcsine laws, a prior on the scale and several readings of different
  scales are not covered; the existing module handles an unknown scale for
  Student t, Laplace and rectangular readings and is unchanged.
- The triangular and arcsine posteriors do not tend to the rectangular one as
  the half-width grows: the posterior is a function of `mu / a`, so the
  ratio of standard deviations stays at 0.33 to 0.37 (triangular) and 1.55 to
  1.68 (arcsine) between `a = 10` and `a = 1000`. They share the support, and
  for two readings and for readings symmetric about their midrange they share
  the mean, with the rectangular posterior.
- The interval for a law with several modes is the best one found on a grid
  of 25 levels refined around the best, not a proven global minimum.
- A free law whose exponent lies close to 3 has a standard deviation whose
  tail is truncated at `|w| = 300`; `truncated_mass` reports the mass beyond
  the window and does not cover the truncated second moment.
- The Student t prior of the location is a prior of the location only; a t
  prior of the scale, a t prior jointly with a prior on the scale and
  correlated readings are not covered.

## Verification evidence

`tests/test_uq_gum_bayes_reading_laws.py` (no roadmap fixture; every expected
value comes from a route that does not use the module):

- Triangular readings 0.2, 0.9, 1.4, 2.1, 1.7 with `a = 1.5`: exact rational
  integration of the piecewise polynomial gives the mean 1.2056780729132213
  (relative difference 1.8e-16), the standard deviation 0.22314596448116672
  (6.2e-16), the distribution function at 0.8, 1.2, 1.5 (differences 0,
  1.1e-16, 0) and the density at 1.2 (8.6e-16); the shortest 90 % interval is
  (0.84550, 1.57375) with end densities equal to 1.6e-8; one reading gives
  the standard deviation `a / sqrt(6)` (1.1e-16) and the interval
  `x +- a (1 - sqrt(1 - P))` (3e-16).
- Arcsine: an independent double-exponential trapezoid sum gives the mean
  1.0960676724090384 and standard deviation 0.4007333048501893 (differences
  0) for the five readings, 0.5 and 0.2128563260929437 for two readings
  (0), and -0.057789758770751 (4.2e-17) and 0.38482619310675636 (relative
  2.9e-16) for three; the distribution function at three nodes agrees within
  1e-5 (the cumulative sum is first order). One reading: standard deviation
  `a / sqrt(2)` exact, distribution function `1/2 + arcsin(e) / pi`, and the
  end interval of width 3.97538 (closed form `a (1 - cos(pi P))`) shorter than
  the central one 3.98767. Ties at an extreme are rejected.
- Coincidence with the rectangular posterior: common support to 1e-14, the
  mean for two readings (2.2e-16) and for five equally spaced readings (0);
  the rectangular law of this module equals `rectangular_posterior` with a
  flat prior (mean 2.2e-16, standard deviation 1.7e-16, a uniform interval of
  the stated width) and with the prior `N(1.3, 0.25^2)` (6.7e-16 and 3.8e-16);
  the standard-deviation ratios 0.369, 1.550 at `a = 10` and 0.328, 1.683 at
  `a = 1000` show that the other two laws do not tend to it.
- Seeded coverage (seed 5, 160 replicates, three readings, `a = 1`, 95 %
  interval): triangular 153 of 160 (0.95625, +0.36 binomial standard errors
  of 0.0172), arcsine 152 of 160 (0.95, 0.00); asserted within three
  standard errors.
- Student t prior: rectangular readings equal a 20000-cell Simpson sum
  (relative 1.7e-16 and 2.2e-16); triangular readings with a t prior equal a
  Simpson sum with the kinks as cell ends (within 1e-11, asserted); Student
  t readings (`nu = 4`) with a t prior have tail exponent 29, mean
  1.3553897621891307 and standard deviation 0.27263051086321466 equal to an
  independent trapezoid sum in `w` (0 and 2.0e-16); the flat and normal
  priors equal `location_posterior` (t readings: 0, 5.5e-16, 1.4e-15; Laplace
  with a normal prior: -2.4e-14, 2.5e-13, 4.7e-10); one Cauchy reading has
  tail exponent 2 and no mean, and with a Cauchy prior the posterior
  `(1 + mu^2)^-2` has standard deviation 1.
- Limits: with `nu_p = 3` the differences from the flat-prior posterior for
  rectangular readings fall as 2.0142e-4, 2.01664e-6, 2.01667e-8 (mean) at
  `s = 10, 100, 1000`, Laplace readings 3.4802e-4, 3.4873e-6, 3.4874e-8,
  triangular readings 1.2379e-4, 1.23893e-6, 1.23894e-8, slope 2.00 within
  0.02; with `s = 0.3` the differences from the normal-prior posterior at
  `nu = 10, 100, 1000` are 4.147e-3, 4.9466e-4, 5.0417e-5 (rectangular mean)
  and 6.333e-3, 7.3622e-4, 7.4746e-5 (Laplace mean), slope 1.0 within 0.1;
  the first-order coefficients 0.050525 and 0.040237 from the covariance
  formula equal the measured `nu` times difference 0.0505142 and 0.0402265
  at `nu = 10^4` to 1e-3 and the flat coefficient -2.016667e-8 at
  `s = 1000` to 1e-4.
- Test run: 26 tests in about 18 s including the package import.

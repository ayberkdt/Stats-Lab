# ADR-0395: Directional positive cubature for orbit uncertainty propagation

- Status: Accepted (experimental API in `uncertis.measurement` and
  `uncertis.engineering.aerospace`)
- Date: 2026-12-04

## Context

Propagating a Gaussian orbit uncertainty over many revolutions is hard for
cubature rules. The mean anomaly grows as `M_0 + n(a) t`, so a spread in the
semi-major axis turns into along-track drift that is strongly nonlinear in the
initial state. Isotropic rules spend the same resolution in every direction.
In the benchmark, the library's best isotropic rule (fully symmetric degree
nine, 429 points) has a mean error of 6.7e-2 reference standard deviations
after 100 periods with J2, at 3 km and 3 m/s of initial uncertainty. The
positive rules of `positive_gaussian_rule` are no better.

The drift depends to first order on one linear combination of the whitened
initial state: the direction of the semi-major-axis gradient.
`docs/research/orbital-directional-cubature/README.md` (§1, §5) gives the
measurements and the literature register. Choosing that direction as a
quadrature direction for orbits was not found in the sources read. It is
labelled "potentially novel — literature verification incomplete".

## Decision

1. **`directional_gaussian_rule(direction, line_points=15,
   complement_degree=3)` ([EQ-MEAS-FUS-156])** returns a `DirectionalRule` for
   `N(0, I_n)`:
   - `m` probabilists' Gauss–Hermite points along the unit direction `u`;
   - times `positive_gaussian_rule(n - 1, k)` on an orthonormal complement
     basis (Householder);
   - every weight positive.

   It is exact for `p(u'z) q(B'z)` with `deg p <= 2m - 1` and `deg q <= k`.
   The Gauss–Hermite nodes come from Newton's method on the orthonormal
   recurrence (`m <= 100`). The library's eigenvalue-based routine took
   seconds at `m = 61`.
2. **`directional_cubature_transform(f, mean, covariance, gradient, ...)`**
   places the rule along the whitened direction `L' gradient` and returns
   `PositiveCubatureMoments`: mean, PSD covariance, cross-covariance and
   number of points.
3. **`semi_major_axis_gradient(position, velocity, mu)` and
   `orbital_cubature_transform(propagate, mean, covariance, ...)`
   ([EQ-AERO-ORBUQ-001])** compute the direction in closed form and propagate
   a six-dimensional orbit state. The docstring carries the collision
   probability warning of the Consequences.
4. **Benchmark.** `benchmarks/orbital_directional_cubature.py` (NumPy)
   writes `benchmarks/results/orbital_directional_cubature.json`; the note's
   figures and tables are built from it. It is not part of `benchmarks/run.py`.
5. **Not added.** A line-of-variations-style collision probability on the same
   direction. It was prototyped and measured (note §6) and is not in the
   library.

## Consequences

Measured on 2026-12-04, one machine (note §3, §4).

- **Gains.**
  - Once the drift standard deviation is 0.37 rad or more, the directional
    rule's mean error is 3 to 5 orders of magnitude below the best isotropic
    rule's, with fewer points. With J2:
    - 1.7e-8 with 150 points against 7.0e-5 with 429 (1 km, 1 m/s,
      100 periods);
    - 1.6e-7 with 310 points against 6.7e-2 with 429 (3 km, 3 m/s,
      100 periods).
  - The direction costs one gradient evaluation.
  - The weights are positive, so the propagated covariance is positive
    semidefinite.
- **Losses.**
  - At small drift (0.075 rad, 20 periods) the directional rule with 150
    points has 1.1e-8, against 4.3e-9 for the positive degree-7 rule and
    1.9e-11 for degree nine.
  - The complement degree caps the accuracy: about 1e-8 to 1e-6 with
    degree three.
  - The default 15 line points are not enough at 1.12 rad of drift.
  - No rule tried, the reference included, handles drift beyond about one
    revolution.
- **Collision probability.**
  - The linearized-covariance Pc agreed with Monte Carlo within 3.1% in all
    five benchmark cases (up to 0.75 rad of drift, crossing angles 10° to
    175°). There was no gap for the new rule to fill.
  - A Gaussian Pc fed with the exactly propagated moments underestimated Pc by
    factors of 3.4 to 370. The Cartesian mean of the curved distribution lies
    off the orbit. The API documents that these moments must not be used
    that way.
- **Scope.**
  - The direction is specific to secular drift in the semi-major axis.
  - Dynamics with other dominant nonlinearities need another direction: the
    generic transform takes any gradient.
  - The existing rules and transforms are unchanged.

## Verification evidence

- `python -m pytest tests/test_measurement_directional_cubature.py
  tests/test_aerospace_orbit_uncertainty.py`: 21 passed. The tests cover:
  - positivity and point counts;
  - exactness on random product polynomials and on every monomial up to the
    complement degree;
  - non-exactness one degree above along `u`;
  - the linear map;
  - scale invariance of the gradient;
  - validation errors;
  - the gradient against finite differences;
  - the hyperbolic case;
  - a two-body test at 100 periods: 150 directional points give 1.4e-8,
    against 5.6e-4 for the 137-point positive degree-7 rule.
- `python benchmarks/orbital_directional_cubature.py`: the JSON above.
  - Reference checks: `m = 61` against `m = 91`, 1.2e-11 or better.
  - Monte Carlo (2e4 samples) agrees with the reference within 0.8 to 1.6
    standard errors.
  - RK4 step check: 2.8 m over 20 periods.
- Figures: 0 errors in the datawiz audits
  (`docs/research/orbital-directional-cubature/figures/*.denetim.txt`).

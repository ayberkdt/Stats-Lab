# ADR-0319: Fully symmetric cubature rules of degree nine

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`measurement.estimation.cubature_fifth_degree` and `measurement.estimation.cubature_seventh_degree`
provide fully symmetric rules for Gaussian integrals that are exact for every
monomial of total degree at most five and seven, and a filter and smoother on
the degree-seven rule. Rules of degree nine or more were listed as not
provided.

No source was read for this change. The idea of a fully symmetric rule (a
union of orbits of the signed permutations), the moments of the standard
normal and Newton's method are classical and were not read. No published
degree-nine rule was read, none is reproduced and none is compared with. The
moment equations, the choice of orbit structures, the solver and the stored
rules are derived here.

## Decision

1. **New module `measurement.estimation.cubature_ninth_degree` (layer 5)**, standard
   library only, changing no existing module; the public names are exported
   from `uncertis.measurement`:
   - `ninth_degree_rule(n)` and `NinthDegreeRule`: the stored rule for
     `n = 1 .. 6` with its points, weights, orbit structure, the relative
     residual of every moment equation evaluated on the points, whether a
     weight is negative and the negative mass [EQ-MEAS-FUS-130];
   - `solve_ninth_degree_rule(n, seed, restarts, radius_limit, max_iter)`:
     the moment equations of the structure solved by a seeded multistart of
     damped Gauss-Newton iterations with the minimum-norm step; it returns
     the converged solution with the smallest negative mass
     [EQ-MEAS-FUS-130];
   - `cubature9_expectation`, `cubature9_transform` and `Cubature9Moments`:
     the mean, covariance and cross-covariance of a nonlinear image of a
     Gaussian [EQ-MEAS-FUS-131].
2. **Equations.** An invariant rule integrates every odd monomial to zero; the
   remaining conditions are one per partition `h` of `k = 0 .. 4` into at
   most `n` parts, the monomial `prod x_i^(2 h_i)` with Gaussian moment
   `prod (2 h_i - 1)!!`: 5, 9, 11, 12, 12 and 12 equations for `n = 1 .. 6`.
   An orbit with `k` non-zero entries contributes `w 2^k` times the sum over
   the distinct arrangements of the product of the entries raised to the
   exponents. The relative equations (divided by the Gaussian moment) are
   solved.
3. **Structures.** `n = 1`: origin, axis, axis. `n = 2`: axis, axis, pair
   `(r, r)`, mixed `(r, s)`. `n = 3`: origin, axis, axis, pair, triple
   `(r, r, r)`, mixed. `n = 4, 5, 6`: the same with the orbit `(r, ..., r)`.
   Reasons (derived here): orbits with equal non-zero entries only give
   moments that depend on the degree and the support, while `E x^6 y^2 = 15`
   and `E x^4 y^4 = 9` differ, so a mixed orbit is needed; `x^2 y^2 z^2 u^2`
   needs an orbit with at least four non-zero entries. The structures were
   found by trial: a search with an optimiser outside the library over
   candidate structures at `n = 2` found real solutions with 20 points
   (the structure above, positive weights) and 21 points; the structures
   for `n >= 3` are those of the same kinds extended by the triple and
   all-coordinates orbits. No claim is made that they are minimal in the
   number of points.
4. **Stored rules.** Produced by the solver: seed 0 with 10 restarts for
   `n = 1`, seed 0 with 40 restarts for `n = 2`, and for `n = 3 .. 6` seeds
   0, 1, 2 with 80 restarts and radius limit 5 each, keeping the seed with the
   smallest negative mass (seed 1 for `n = 3, 4`, seed 2 for `n = 5`, seed 0
   for `n = 6`). Numbers of points 5, 20, 57, 137, 253, 429. The solver is
   called with the same seeds only for `n = 1, 2` in the tests; the search
   for `n >= 3` takes about one to eight minutes per seed on the development
   machine (measured with other jobs running) and is not repeated by them.
5. **Negative weights are reported, not repaired.** `n = 1, 2`: all weights
   positive (`n = 1` is the five-point Gauss-Hermite rule). `n = 3 .. 6`: at
   least one negative weight (negative mass 2.285e-4, 9.902e-4, 0.05869 and
   0.14473). The covariance `sum w (g - mean)(g - mean)'` of a propagated map
   then need not be positive semidefinite and a filter built on the rule can
   lose positive definiteness of its covariance; callers must check it, and
   `Cubature9Moments.covariance_psd` reports it. From `n = 5` the origin
   weight is negative (-0.0501, -0.0309), so a positive bump `exp(-c |x|^2)`
   of `x ~ N(0, I)` gets a negative variance and for large `c` a negative mean
   (`n = 6`, `c = 1`: mean -0.0025 against 0.0370, variance -0.0296 against
   0.00663 for degree nine, 0.00050 for degree seven; `n = 5`, `c = 0.5`:
   variance -0.00324 against 0.0329). Degree nine is not uniformly more
   accurate than degree seven for non-polynomial maps. At `n = 3` the bump `exp(-2 |x|^2)` has a mean error of 0.126
   against 0.064 for degree seven. No
   rule with all weights positive was found in these structures; this is not a
   proof that none exists.
6. **Refusals.** Dimensions above six (no search was made), non-integer and
   bool dimensions, non-positive restart or iteration limits, and a solver
   run in which no start converged to radii in `[0.05, radius_limit]`.

## Consequences

- The rules are exact to about 1e-15 relative for polynomials up to degree
  nine; the weights of `n >= 3` include negative ones, so use for covariance
  propagation is at the caller's risk, as for the degree-seven rule from
  `n = 6`.
- The stored values are one member of a family of solutions for `n >= 3`
  (one or two free parameters); a different seed or selection rule gives a
  different valid rule.
- The solver is slow (a start costs about 0.4 s at `n = 2` and about 5 s at
  `n = 6`, measured with other jobs running, because the equations are
  evaluated by orbit sums in pure Python); the stored rules are used by the
  API.
- Not provided: dimensions above six, degree eleven or more, a rule with all
  weights positive for `n >= 3`, and a filter or smoother on the rule.

## Verification evidence

`tests/test_measurement_cubature9.py` (no roadmap fixture; the oracles are
named without the `FX-` prefix, `wp11p`):

- Exactness: every monomial of total degree at most nine, 10, 55, 220, 715,
  2002 and 5005 of them for `n = 1 .. 6`, equals the Gaussian moment (a
  product of double factorials written in the test) to `1e-12` relative, on the
  points and weights (the largest relative error is 2.7e-16, 2.7e-16, 4.1e-16,
  3.0e-15, 7.0e-15 and 8.1e-16).
- Degree exactly nine: the worst even monomial of degree ten is off by a
  relative 0.127, 0.294, 0.400, 1.74, 3.54 and 1.20 for `n = 1 .. 6`; the test
  requires more than 1e-3.
- Counts, signs and residuals: 5, 20, 57, 137, 253 and 429 points, negative
  weights present exactly for `n = 3 .. 6`, weights sum to one, the reported
  residuals below `1e-13` and the negative mass equal to the sum of the
  negative weights.
- Symmetry: for `n = 2 .. 6` the weighted point set is mapped to itself (the
  same weight at the image point, rounded to ten digits) by every adjacent
  transposition, the cyclic shift and every single sign change.
- Solver: in one dimension it returns the nodes and weights of the
  five-point Gauss-Hermite rule of `uq.bayesian.correlated.gauss_hermite_rule`
  at `1e-12`; in two dimensions seed 2 with 10 restarts returns a 20-point rule
  with all weights positive and the sorted weights and radii equal to the
  stored ones at `1e-12` and `1e-10` (seeds 1 to 8, 10 restarts: 6 converged
  with the same weights, seeds 1 and 4 did not; this scan was run outside the
  test).
- Linear map (`n = 3`, non-diagonal covariance): mean, covariance and
  cross-covariance equal `A m`, `A P A'`, `P A'` to `1e-12`; `E (x^9 + x^8)`
  of a normal equals its binomial closed form to 5e-11 absolute.
- Nonlinear maps against tensor Gauss-Hermite (24, 14 and 10 nodes per
  dimension for `n = 2, 3, 4`): largest error of the mean and covariance
  0.00885, 0.00169 and 0.00480 for degree nine (for that map only) against 0.0271, 0.0128 and
  0.0314 for degree seven; the quadrature itself changes by at most 3.3e-16,
  1.7e-10 and 4.0e-6 when two nodes are dropped, and the test requires that
  change below a third of the degree-nine error.
- Positive bump at `n = 5` (`c = 0.5`) and `n = 6` (`c = 1`): the origin
  weight is negative, the degree-nine variance is negative, the flag
  `covariance_psd` is false, the degree-seven variance is positive and its
  mean is closer to the closed form; at `n = 6` the degree-nine mean is
  negative. A linear map gives the flag true.
- Negative weights: at `n = 3` the variance of a map peaked at the radius of
  the negative-weight axis orbit is -2.286e-4 (the true variance is positive).
- Refusals: dimensions 0, 7, 12, -1, a bool, a float, a covariance of the wrong
  size, a map returning vectors of unequal length, a dimension-7 transform, a
  solver call for dimension 7, with no restarts, with a float restart or
  iteration count, with an infinite or NaN radius limit and with a float seed, and a solver run with one
  restart and one iteration.

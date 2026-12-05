# ADR-0329: Lot risks with an error shared by every reading of the lot

- Status: Accepted (experimental APIs)
- Date: 2026-12-03

## Context

`engineering.risk.lot.nonnormal` gives the consumer's and producer's risks of a
lot of `k` items whose reading errors are independent with a Student-t,
rectangular, normal or scale-mixture law, and `engineering.risk.lot.correlated` gives them
for normal laws with any correlation between the errors. What was missing is
the case between the two: readings whose errors are correlated because they
share a component (the calibration error of the instrument that read the whole
lot) and are not normal. The ledger listed "lot risks for correlated
non-normal errors or with other correlation structures than an exchangeable
one" as not started.

No source was read for this change. Every formula is derived here and checked
by an independent route in the tests. Classical and not read: the normal law
of a sum of independent normal variables and the exchangeable covariance of
`u + w_i`, and the mean `(c - m) Phi(d) + s phi(d)` of a positive part of a
normal variable.

## Decision

1. **New module `engineering.risk.lot.common_error` (layer 6)**, standard
   library only, using the panel rule of `engineering.risk.lot.nonnormal`
   (`_panels`, the composite Gauss-Legendre panels that end at chosen points)
   and the error laws of `engineering.risk.conformity.nonnormal`. It changes no existing
   module; `lot_risks_common_error` and `CommonErrorLotRisks` are exported from
   `uncertis.engineering.risk`.
2. **Model.** `q_i = mu + s (sqrt(rho) c + sqrt(1 - rho) z_i)` and
   `y_i = q_i + u + w_i`, with `u` of one stated `MeasurementErrorLaw` shared by
   all readings and the `w_i` independent of each other, of `u` and of the true
   values with another. Given `(c, u)` the items are independent, so the lot
   probabilities are the double expectation over `(c, u)` of the `k`-th power of
   the single-item probabilities [EQ-MEAS-CONF-120]. The risks are
   `P(accept) - P(accept and conform)` and `P(conform) - P(accept and
   conform)`; `P(conform)` does not depend on `u` [EQ-MEAS-CONF-121]. The
   acceptance probability of an item depends on `(c, u)` only through
   `m_c + u`; the joint probability depends on both because the tolerance acts
   on `q`.
3. **Quadrature.** For each node `u` the integral over the true value is a
   composite Gauss-Legendre rule with panels that end at the tolerance limits
   and at the points where a kink of a rectangular item error reaches a limit;
   the integral over the factor `c` runs on `[-8.5, 8.5]`; the integral over
   `u` runs over the interval outside which the law has at most 1e-13 of its
   mass (the support of a rectangular law), with panels that end where a kink
   of the item error reaches a tolerance limit, because `b(c, u)` has a jump in
   its second derivative there, and with geometrically growing panels of a lower
   order outside eight standard deviations so that a heavy-tailed common error
   needs few nodes. When the item error has no kink the grid over the true
   value is shared by all `u` and the Gaussian kernel is computed once per
   factor node. The mass of the common error outside its grid bounds the
   truncation error of every probability (the integrand is a probability) and
   is reported [EQ-MEAS-CONF-122]. It bounds only the truncation: for a
   heavy-tailed common error the quadrature error of the geometric tail panels
   on the default grid (about 1e-10 in a review case with 2.5 degrees of
   freedom) is larger, and `halving=True` reports it.
4. **A discretisation estimate.** `halving=True` repeats the computation with
   every panel width halved, returns the finer result and reports the largest
   absolute difference of the five probabilities. It is an estimate, not a
   bound.
5. **Exact reductions kept as tests.** No common error is the lot of
   `lot_risks_nonnormal`; normal `u` and `w` are an exchangeable normal error
   vector (standard deviation `sqrt(s_u^2 + s_w^2)`, correlation
   `s_u^2 / (s_u^2 + s_w^2)`), which is a single normal error at `k = 1`, the
   pair of `pair_global_risks` at `k = 2`, and, at `k = 3`, an assembly that
   integrates `lot_risks_nonnormal` with the acceptance limits moved by `-u`
   over `u`; every probability is linear in the law of `u`.
6. **AR(1) true values are not implemented.** AR(1) true values are not
   exchangeable, so they are not independent given one common factor (nor
   given any fixed number of factors that does not grow with `k`) and the
   reduction does not apply. A reduction exists: given `u` the items form a
   chain, and a forward recursion over a grid of true values with the
   transition kernel gives the probabilities at a cost of the square of the
   grid size per item and per node of `u`. It is not implemented.

## Consequences

- The cost is the product of the numbers of nodes over `u`, `c` and `q`. With
  a normal item error 0.3, `k = 3`, `rho = 0.5` and the default order 12, a
  normal common error 0.3 gives 96 nodes over `u`, 204 over `c` and 516 over
  `q` in 0.77 s; with a rectangular common error 0.4 and `halving=True` the
  finer grid has 60, 408 and 1,032 nodes (2.3 s) and with a normal one 180,
  408 and 1,032 (5.5 s) (measured at hand-back, the machine's load unknown); a Student-t item error costs one distribution function per
  node of `q` and of `u` (seconds); a rectangular item error rebuilds the grid
  over `q` for each `u`. A grid larger than `max_nodes` raises `ValueError`.
- The mass of a heavy-tailed common error beyond its grid is 1e-13 by
  construction, which is above half a unit of the last digit of the stored
  value 0.0001946147747 (5e-14); the observed differences are far smaller (the
  largest stored comparison differs by 2.5e-11 in the last of the stored
  values, which has fewer digits).
- Only an exchangeable correlation of the true values and one common error are
  covered; other structures, errors that depend on the true value and a common
  error with a non-zero mean (which is a shift of the acceptance limits) are
  not.
- `engineering.risk.lot_global_risks` for the equivalent exchangeable normal lot differed
  from this rule by 9.1e-5 in the consumer's risk at `k = 3`, `rho = 0.5`,
  `s_u = 0.15`, `s_w = 0.2` in a comparison made at development time (its
  default consumer's risk 0.00027802 against 0.00036881 here, a 25 % relative
  error that its own error estimate of 7.4e-3 covers); the tests
  therefore compare at `k = 3` with an assembly that uses the existing lot with
  moved limits, and at `k = 2` with the pair rule.

## Verification evidence

`tests/test_risk_conformity_lot_common_error.py` (FX-14-GLOBAL-RISK); every
number below comes from the commands run for this change.

- FX-14-GLOBAL-RISK (process N(10, 1), tolerance [8, 12], total error variance
  0.0625 as a common error 0.15 and an item error 0.2), computed against stored:
  consumer's risk 0.00800608483444798 against 0.008006084834, producer's
  0.014850884211332738 against 0.01485088421, conditional consumer's risk
  0.008448312275036902 against 0.008448312275 and, with acceptance [8.5, 11.5],
  0.00019461477469717714 against 0.0001946147747 and 0.10030444627526913
  against 0.1003044463; each within half a unit of the last stored digit.
- No common error against `lot_risks_nonnormal` (normal 0.25, Student-t 0.3
  with 4.5 degrees of freedom, rectangular 0.4; `k = 3`, `rho = 0.5` and
  `k = 4`, `rho = 0`): largest difference of the consumer's, producer's,
  acceptance and joint probabilities 1.6e-15. A common error of 1e-3 moves the
  consumer's risk 0.0007926506830721047 by 2.6e-8.
- `k = 1`, `rho = 0.5`, common error 0.3 and item error 0.4 against a normal
  error 0.5: the four probabilities differ by at most 2.8e-14.
- `k = 2`, `rho = 0.5` against `pair_global_risks` with error correlation
  0.09 / 0.25: consumer's risk 0.004495749912533653 against
  0.004495749912535096 (1.4e-15), producer's risk 1.1e-14, joint probability
  1.2e-14.
- `k = 3`, `rho = 0.5`, common and item errors 0.5 against the assembly over
  `u` of the existing lot with moved limits (2 panels of 12 nodes on `[0, 3.5]`,
  doubled by symmetry): P(accept) 0.5306512205697419 against 0.53065122056983
  (8.8e-14), P(accept and conform) 0.5199714493633455 against
  0.5199714493636732 (3.3e-13), consumer's risk 0.010679771206396405 (2.4e-13).
- Rectangular item error 0.3 against the closed form, `k = 3`, `rho = 0`: a
  normal common error 0.3 gives P(accept) 0.5783417223228271 (difference
  3.2e-15) and P(accept and conform) 0.5746270408247236 (5.4e-15); a
  rectangular 0.4 gives 0.5524595882312897 (2.3e-15) and 0.5463218190569853
  (1.6e-15); a Student-t common error (3.5 degrees of freedom, 0.25) gives
  0.5912427821571671 (3.5e-13) and 0.5889706897529144 (2.0e-13); at
  `rho = 0.4` with a rectangular common error 0.4 the probabilities are
  0.5925338117115955 (2.3e-15) and 0.5855934605763307 (2.1e-15), the
  consumer's risk 0.006940351135264589 and the producer's 0.29404500001733336.
  The same item error without the common error has P(accept) 0.612135768414327
  against 0.5553455322236225 with a normal common error 0.4.
- Seeded simulation (seed 20261203) of 30,000 lots, `k = 3`, `rho = 0.4`,
  rectangular common error 0.5, Student-t item errors (4 degrees of freedom,
  0.3), grid order 4: z of -0.171, 0.127, 0.010, -0.905 and 0.078 for
  acceptance, conformity, both, the consumer's and the producer's risk (the
  estimates 0.5718667, 0.8794, 0.5618667, 0.01 and 0.3175333 against 0.5713769,
  0.8796385, 0.5618967, 0.00948019 and 0.3177417); independent Student-t errors
  with the same total variance give P(accept) 0.5569460, 5.22 standard errors
  from the simulation.
- A scale-mixture common error (weights 0.7, 0.3, relative deviations 1 and 3,
  standard deviation 0.3) equals the weighted sum of the lots of its two normal
  components to 1e-12.
- Halving the panel widths (normal item error 0.3, rectangular common error
  0.4, `k = 3`, `rho = 0.5`) changes the five probabilities by at most
  2.9e-15; at order 3 the reported difference is 1.2e-6 and the returned
  consumer's risk is 1.8e-9 from the default grid. A Student-t common error
  (3.5 degrees of freedom, 0.25) leaves 1.0e-13 of its mass outside its grid of
  158 nodes (order 6). With an upper tolerance 11.5 and acceptance 11.0 only,
  P(accept) is 0.5977705936048104, P(conform) 0.830489482063782 and
  P(accept and conform) 0.5911383593998394.
- The test file has 17 tests. After the review fixes, `pytest` on Python 3.12
  ran it together with `tests/test_risk_conformity_lot_nonnormal.py` (30
  passed, 89 subtests passed in 39.4 s), and `unittest` ran the same two files
  on Python 3.11.15 (30 tests, 35.3 s) and 3.13.14 (30 tests, 29.0 s), all
  passing; the test file alone took 21.5 s on 3.12 (a machine of unknown
  load). A NaN acceptance limit now raises `ValueError` in both lot modules.
- Review additions: a rectangular item error with a Student-t common error at
  `k = 5`, `rho = 0.6` against a route that integrates over the item error
  (P(accept) differs by 1.9e-12 on the default grid, the other two probabilities
  by at most 3e-14; the test window is 4e-12 because the 1e-12 grid of the
  halved run takes 40 s), a heavy-tailed case at order 6 where the grid error
  (3.2e-7) is covered by the halving difference while the tail mass is 1e-13,
  and the one-sided values quoted above asserted to 1e-12.

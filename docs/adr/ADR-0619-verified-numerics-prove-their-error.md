# ADR-0619: Verified numerics prove their error

- Status: Accepted
- Date: 2026-12-23
- Extends: ADR-0560 (truncated series), which left bounded remainders for later

## Context

Every error of the library was an estimate: a difference of two rules, a sampling
error, a residual. Estimates fail silently where they matter most, at a
singularity between two nodes or near a bifurcation. Some questions also have no
answer by estimate at all: are these *all* the zeros, does this orbit *exist*, is
this matrix *definitely* positive definite.

Interval arithmetic answers them, but two decisions determine whether the
answers are proofs. First, the elementary functions: the C library documents no
error bound for `exp` or `sin`. `uq.pbox.intervals` widens their results by a few
units and says so. Second, the functions of the user must run in the new
arithmetic without being written again.

## Decision

1. **One program, many arithmetics.** `numerics.autodiff.graph` records a
   function once through the operand hook that dual numbers and truncated series
   already use. The record can be differentiated (forward and reverse) into
   another record and is evaluated in any arithmetic. No function has to be
   written twice, and no source is parsed.
2. **Taylor coefficients by recurrence.** `numerics.autodiff.recurrences` extends
   the series of all operations order by order. The same code gives the Taylor
   integrator (doubles), remainder terms (intervals) and flow maps (Taylor
   models).
3. **Elementary functions from integer arithmetic.** `numerics.verified` computes
   them with 128 or more bits in Python integers. Every truncation is counted,
   so the result needs no assumption on the platform. A call takes 3 to 60
   microseconds; the speed is not critical, because a program contains far more
   additions and products than functions.
4. **Rounding without a rounding mode.** Python cannot switch the rounding
   direction. Sums use their exact error (two-sum) and stay points when they are
   exact. Products and quotients are moved outward by one step.
5. **A comparison that is not decided raises.** `Interval(1, 4) < 3` is an
   `UndecidedComparisonError`, not `False`. A program with a branch is therefore
   never evaluated along a branch that holds for some points only.
6. **Four levels of dependence.** Intervals forget it, affine forms keep the
   linear part, Taylor models keep polynomials, and sets of an integrator keep it
   in a moving frame. Each has its own type; the user chooses.
7. **Proofs are the operator of Krawczyk with different suppliers.** Zeros of a
   function, eigenpairs, boundary-value problems and periodic orbits differ only
   in where value and derivative come from (`roots.prove_zero`). The derivative
   is taken on the hull of the box and the centre, which the mean-value form
   needs and which is easily forgotten.
8. **An unbounded box proves nothing.** The fixed-point argument needs a compact
   set. All tests refuse infinite bounds explicitly; `[-inf, inf]` lies in its own
   topological interior.
9. **The integrator is of the type of Lohner**, with a high-order enclosure, a
   mean-value step and orthogonal frames, and has a second form in which the
   polynomial dependence on the initial state is carried along
   (`verified_flow_map`). The first is right for points and thin sets, the second
   for wide sets. A step below `1e-12` of the time that has passed is refused: the
   solutions end there, or their enclosures do.
10. The solver for general eigenvalues moved from `uq.surrogates.reduced_order`
    to `numerics.linalg.nonsymmetric`, because multipliers of periodic orbits are
    needed at layer 0. `eigen_general` keeps its name, place and contract and
    calls it.

## Alternatives

- *Trusting the C library with a margin of a few units.* Rejected: the result
  would be a very good estimate, which the library already has elsewhere.
- *Multiple-precision libraries.* They would add a dependency; `mpmath` stays the
  independent reference of the tests.
- *Ball arithmetic (midpoint and radius).* Faster for long convolutions, but the
  pair of bounds is simpler to reason about and sharper after a function. With
  the present speed (a step of a four-dimensional system with derivatives takes
  about 50 ms) the gain did not justify a second representation.

## Consequences

- `numerics.verified` is experimental: names may change, the statements may not
  become weaker.
- The proofs concern the equations with the stored doubles. The statement for a
  decimal parameter needs `Interval.parse`.
- Wide intervals of strongly nonlinear systems still need subdivision. The error
  names this case.
- `uq.pbox.intervals` stays as it is. Its bounds rest on an assumption about the C
  library that it documents.

## Verification

- `tests/test_verified_interval.py`: four operations against `Fraction` with
  random and extreme operands; every function against `mpmath` with 400 bits (1400
  for large arguments).
- `tests/test_verified_systems.py`: exact rational solutions, 40-digit
  eigenvalues, problems with known numbers of zeros, published minima, closed
  integrals, and problems that must be refused.
- `tests/test_verified_affine_taylor.py`: values with 200 bits at random points and
  corners; solutions with switching disturbances for the reachable sets.
- `tests/test_verified_ode.py`: `mpmath.odefun` with 25 digits; the limit cycle of
  van der Pol against 30 digits computed separately; a published orbit of the
  Lorenz system; a planar orbit about the libration point L1 of the Earth-Moon
  problem.
- `tests/test_ode_taylor_series.py`, `tests/test_autodiff_graph.py`.
- `tools/verified_campaign.py` draws random problems: operands beside the ends of the
  number range, programs, functions of one variable, vector fields with sets,
  durations and sections, and events of random inputs. The references are exact
  fractions, 220 bits of `mpmath`, single solutions and large samples. It was written
  after all tests above had passed, and it found errors in the first version: a set for
  an interval of durations left out the times before the last step, a sum beside the
  largest double could miss the exact value, a product of an affine form below the
  smallest double kept no error, and the quotient of a form by itself ignored that the
  form can be zero. Later a search for a crossing never ended, because the steps shrank
  to nothing where the solutions become infinite. The last run, after all repairs, used
  200,000 pairs of operands, 50,000 programs, 2,000 functions, 1,600 vector fields and
  300 events. It made 9.26 million comparisons without a violation. Problems for which
  no enclosure is found are refused and counted: flows that need more steps than the
  campaign allows, and sections, most of which the solutions do not reach.
  `tests/test_verified_campaign.py` repeats a small part with two negative controls.

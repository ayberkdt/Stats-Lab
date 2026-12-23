# ADR-0628: Results do not depend on units

- Status: Accepted
- Date: 2026-12-23
- Builds on: ADR-0619 to ADR-0627

## Context

The modules of ADR-0619 to ADR-0627 were tested with textbook problems, in which every
number is near one. An engineer has orbits in metres, concentrations in moles per
litre and rates per day. After all tests had passed, every method was given the same
problem in other units, with states, time and cost multiplied by powers of two
between `2^-40` and `2^40`. The change is exact, so the answer must be the same.

It was not, and the wrong answers looked like right ones:

- `find_periodic_orbit` returned an orbit of the oscillator of van der Pol whose period
  was wrong by one per cent for large states and by eight per cent for a fast clock.
- `optimize_trajectory` returned the first guess as the converged solution of a problem
  with a small cost.
- `steer_distribution` returned a plan for a problem that has none.
- `solve_boundary_value_problem` gave a value that was wrong by five per cent for a
  small solution.
- `TaylorFlow` followed a small fast state beside a large slow one with an error of
  0.3 per cent, although both are resolved to sixteen digits alone.
- Others refused a solvable problem: Hopf points of slow systems, Lyapunov functions
  and polynomial minima in small or large units.

The reasons were the usual ones: tolerances such as `1e-9 max(1, |x|)`, a maximum norm
over states with different units, and eigenvalues of matrices with entries of very
different size.

## Decision

1. A tolerance is a pure number. It is compared with a quantity that has been divided
   by a typical size of the same unit. No formula adds one to a number with a unit.
2. The sizes come from the problem: the largest value of a state on an orbit, its
   largest value so far in an integration, the size of the terms of an equation, the
   predicted decrease of a cost. A state that is always zero has no such value; the
   balancing of a matrix that couples it to the others gives its unit
   ([EQ-LINALG-BAL-001]).
3. `eigen_nonsymmetric` balances every matrix, as LAPACK does by default. A new function
   `balance` returns the scaling. The QR iteration works in real arithmetic with two
   shifts, so that a real matrix has real eigenvalues or exact conjugate pairs by
   construction. Before, the iteration was complex and rounding errors gave real
   eigenvalues a small imaginary part. A rule that removed these parts by their size
   once took two different real eigenvalues for a pair and returned their mean.
4. Methods that call a general optimizer are given a problem without units, and their
   result is converted back: optimal control ([EQ-CTL-OCP-002]), covariance steering and
   polynomial optimization ([EQ-OPT-SOS-003]). The factors are powers of two. Therefore
   the conversion is exact, a rational certificate stays a proof, and collocation returns
   the same digits in all units.
5. A plan of `steer_distribution` is checked against its constraints before it is
   returned, from the policy alone and not from the message of the optimizer.
6. Where the user gives a tolerance with a unit it stays as it is: the width of a
   verified integral, the error of a goal value, the length of a step along a branch
   (`scale` says what one step means).

## Alternatives

- Ask the user to give dimensionless problems. Every textbook does this, and it is where
  the errors come from. A library cannot see that it was forgotten.
- A `scale` argument everywhere. It exists where a size cannot be known, for example for
  the parameter of a branch. As the only remedy it would leave the default wrong.
- A type for quantities with units. `core.units` has one for data. In these methods the
  sizes matter, not the names of the units.

## Consequences

- The same problem in SI units, in canonical units and in anything between gives the
  same result, up to rounding. `tests/test_units.py` states every problem in up to
  eight systems of units.
- Results for problems that were well scaled are unchanged except for the last digits.
  Some charts, grids and numbers of steps differ, because their size is chosen by the
  new rules.
- Convergence is judged relative to the size of a problem. A problem whose terms are all
  rounding errors can no longer be called solved because they are below `1e-9`.
- Functions that were stable before ADR-0619 were not examined in this way, apart from
  the eigenvalues in `uq.surrogates`, which share the routine of decision 3.

## Verification

- `tests/test_units.py`. More than two thirds of its tests fail for the version before
  this record.
- Random matrices with known eigenvalues, scaled by factors between `1e-10` and `1e10`:
  relative error below `4e-15`, as with LAPACK.
- 50,000 matrices of ten kinds with up to twelve rows, among them graded, orthogonal,
  cyclic, sparse, companion and Hamiltonian ones: the backward errors are at most 12
  rounding errors of the norm (LAPACK: at most 10). `tests/test_nonsymmetric_eigenvalues.py`
  uses integer matrices whose eigenvalues are known exactly.
- 300 random equilibria against explicit formulas for the coefficients of fold and Hopf
  points, 1,500 Hamiltonian functions whose normal form is hidden by a random symplectic
  polynomial map, and 300 random invariant manifolds against integration with `scipy`.

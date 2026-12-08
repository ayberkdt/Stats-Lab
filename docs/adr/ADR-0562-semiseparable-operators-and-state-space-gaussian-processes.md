# ADR-0562: Semiseparable operators and state-space Gaussian processes

- Status: Accepted
- Date: 2026-12-08

## Context

Gaussian process regression in the library factorizes a dense covariance
matrix: `O(n^3)` operations and `O(n^2)` memory for `n` observations. For a
process on a line whose kernel has a finite-dimensional state-space form the
same likelihood and posterior cost `O(n)` operations. The library had the
pieces of neither route: no structured matrix class beyond sparse and banded
storage, no discretization of a linear stochastic differential equation, and
a Kalman filter in a layer (`inverse.filtering`) that the surrogate layer may
not import.

The covariance on a regular grid and the operators built on transforms
(Toeplitz, circulant) belong to the transform work of ADR-0510 and are not
part of this decision.

## Decision

### Symmetric semiseparable-plus-diagonal matrices

`uncertis.numerics.linalg.SymmetricSemiseparable` stores a diagonal, two
families of generator vectors and optional transition matrices
([EQ-LINALG-SEMISEP-001]) and offers the product with a vector
([EQ-LINALG-SEMISEP-002]), the `L D L'` factorization on the generators
([EQ-LINALG-SEMISEP-003]), the solution of a system, the determinant, its
logarithm and the inertia ([EQ-LINALG-SEMISEP-004]) and a lower bound of the
condition number from the pivots ([EQ-LINALG-SEMISEP-005]), all in `O(n r^2)`
operations without forming the matrix. The recursions use ring and field
operations only; with `exact=True` they run in rational arithmetic, which is
how they are tested.

The factorization takes no pivots and adds nothing to the diagonal.

- A zero pivot is refused.
- A nonpositive pivot is refused unless indefinite matrices are admitted
  explicitly; for those no statement about the growth of rounding errors is
  made.
- In floating point a pivot that is not above the rounding error of its own
  evaluation is refused, whatever its sign. A matrix that is singular to
  working precision produces such a residue, and a positive residue would
  otherwise be divided by. The level is the forward error bound of the
  difference that defines the pivot, with the recursion matrix taken as
  exact; it is a necessary condition for the pivot to be meaningful, not a
  sufficient one. `condition_lower_bound` remains the diagnostic for pivots
  above it.

### Linear time-invariant stochastic systems

`matrix_exponential` (scaling, Taylor polynomial of degree 18, squaring; a
finite sum for nilpotent rational matrices, [EQ-LINALG-LTI-001]),
`discretize_linear_sde` (transition matrix and accumulated noise covariance
from one block exponential, [EQ-LINALG-LTI-002]) and
`solve_continuous_lyapunov`, `stationary_covariance`, `lyapunov_residual`
([EQ-LINALG-LTI-003]) are meant for the state dimension of a model. The
exponential returns no error bound; the squaring can amplify rounding for a
strongly nonnormal matrix, and the measured accuracy on such cases is
recorded in the tests. `stationary_covariance` refuses a solution that is not
positive semidefinite instead of returning it.

### State-space Gaussian processes

`uncertis.uq.surrogates` gains kernels in state-space form
([EQ-SUR-SSGP-001]): the Matern family with half-integer smoothness up to
`13/2`, with closed forms for the transition matrix and the stationary
covariance ([EQ-SUR-SSGP-002], [EQ-SUR-SSGP-003]), and sums and products of
such kernels ([EQ-SUR-SSGP-004]). On them:

- `state_space_gp_log_likelihood` by a Kalman filter with the Joseph form of
  the update and a predicted covariance written without the difference
  `P - A P A'` ([EQ-SUR-SSGP-005]);
- `state_space_gp_log_likelihood_gradient` by forward-mode differentiation
  of the same recursion;
- `state_space_gp_posterior` by a Rauch-Tung-Striebel smoother, at the
  observation times and at query times ([EQ-SUR-SSGP-006]);
- `semiseparable_gp_covariance` and `semiseparable_gp_log_likelihood`, a
  second route through the factorization above, which shares no recursion
  with the filter ([EQ-SUR-SSGP-007]).

The routes are exact reformulations of the dense computation. Their
differences are rounding, and the tests hold them to that.

Times may be unsorted and repeated, and values may be missing. Two
observations at one time with a zero noise variance make the covariance
matrix singular and are refused before any recursion runs. An innovation
variance that is not above the rounding level of the predicted covariance is
refused as well. Before this rule the filter and the matrix route returned a
number of the order of `-1e15` for some such inputs, because the zero of the
singular case came out as a positive residue; the tests found it before any
release.

The filter is written in the surrogate module. The layer rule forbids
importing the one in `inverse.filtering`, and the surrogate needs a filter
on a stationary prior with missing values and merged query times.

### Not decided here

- **Periodic and quasi-periodic kernels, the squared-exponential kernel.**
  They have no exact finite-dimensional state-space form; approximations
  with a stated error are later work.
- **Inputs of dimension above one.**
- **Banded and hierarchical operators** beyond the semiseparable class, and
  a Toeplitz solve through such a representation.
- **Use in sequential design and Fisher information.**
- **A square-root filter.** The Joseph form keeps the covariance symmetric
  and positive semidefinite to rounding; it does not double the working
  precision as a square-root form would.

## Consequences

- Likelihood, gradient and posterior of a Gaussian process on a line cost a
  number of operations proportional to the number of observations.
- The rounding error of the closed-form Matern transition grows with the
  smoothness and the length of the step, because the powers of the nilpotent
  part have entries that cancel. Against a multiprecision exponential the
  tests hold it to `1e-13` of the largest entry up to `nu = 9/2` and to
  `2e-11` for `nu = 11/2` and `13/2`.
- A nearly singular covariance loses digits as its condition number says;
  the measured errors stay below the condition number times the unit
  roundoff. Above the refusal level nothing is hidden and nothing is
  repaired.

## Verification

`tests/test_semiseparable.py` checks every operation of the matrix class
against dense rational arithmetic exactly, the exponential and the
discretization against multiprecision values, the Lyapunov solution by its
residual in rational arithmetic, and the refusals, including 300 seeded
singular matrices that must all be refused. `tests/test_state_space_gp.py`
checks the kernels against the Bessel form of the Matern covariance at 40
digits, the likelihood, the gradient and the posterior against a dense
multiprecision computation and against the dense Gaussian process of the
library, the two routes against each other, and the refusals on a seeded
sweep over every kernel.

`tools/mutation_check.py` registers 21 mutants (`structure_semisep_*`,
`structure_lti_*`, `structure_ssgp_*`), among them a pivot of rounding
size that is divided by, an innovation variance of rounding size that is
accepted, a noiseless repetition that is not refused, an indefinite
stationary covariance that is returned and a nonpositive pivot that is
accepted. All 21 are killed. In the first run the mutant that returns the
reciprocal of the condition bound survived: it was registered with a test
class that asserts the upper side of the bound only. That class now also
asserts that the bound exceeds one, and the mutant is registered with the
class that asserts the value as well.

## References

[EQ-LINALG-SEMISEP-001] to [EQ-LINALG-SEMISEP-005], [EQ-LINALG-LTI-001] to
[EQ-LINALG-LTI-003], [EQ-SUR-SSGP-001] to [EQ-SUR-SSGP-007],
[REF-EIDELMAN-GOHBERG-1999], [REF-FOREMAN-MACKEY-2017],
[REF-VAN-LOAN-1978], [REF-MOLER-VAN-LOAN-2003],
[REF-HARTIKAINEN-SARKKA-2010], [REF-SARKKA-2013], [REF-KALMAN-1960],
[REF-RAUCH-TUNG-STRIEBEL-1965], [REF-RASMUSSEN-WILLIAMS-2006]. ADR-0510,
ADR-0560.

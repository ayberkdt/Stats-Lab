# ADR-0379: The exact score of the extended Kalman filter objective

- Status: Accepted (one new module, meant to be experimental; no existing function changes)
- Date: 2026-12-04

## Context

`inverse.filtering.StateSpaceObservationModel` (ADR-0278, ADR-0356, ADR-0370) gives the
exact score and information of the Kalman innovation likelihood of a *linear*
model whose parameters sit in `F`, `Q`, `H`, `R`, `m_0`, `P_0`, `B`, with the
derivatives of those objects from central differences or from dual numbers
(`inverse.filtering.dual_matrix_derivatives`, EQ-FILT-KF-006). Its docstring lists
"nonlinear filters" as not covered. `inverse.filtering.extended_kalman_filter` returns
`log_likelihood`, the sum of the Gaussian innovation terms of the linearized
recursion, but nothing differentiates it: a user who maximises it must use
finite differences.

A search of `src/` found no derivative of the extended filter
(`git grep -n "extended_kalman_filter" -- src` lists the filter, its smoothers
and ensemble cross-checks only). The dual-number machinery is
`numerics.autodiff.forward` (`Dual`, `admath`) with `inverse.filtering.state_space_dual_derivatives`
reusing it per model object; the existing linear tangent recursion
(`StateSpaceObservationModel.score`) is written for linear maps with a constant
`H` and is not reused: for a nonlinear model the Jacobian is itself a function
of the filtered estimate, so a tangent recursion needs second derivatives of
`f` and `h`, which forward-mode duals through the Jacobian functions supply
without further code.

## Decision

New module `inverse/filtering/extended_score.py`; public names
`ExtendedKalmanObjective` (frozen dataclass) and `ExtendedKalmanScoreResult`
(frozen dataclass), exported from `uncertis.inverse.filtering`, registered as
experimental in `MODULE_STABILITY`. Equation record EQ-FILT-EKF-002.
`extended_kalman_filter`, `StateSpaceObservationModel` and the dual-number
modules are unchanged.

1. **Object differentiated.** The model is `x_t = f(x_(t-1), theta) + w_t`,
   `y_t = h(x_t, theta) + v_t`, `w_t ~ N(0, Q(theta))`, `v_t ~ N(0, R(theta))`,
   `x_0 ~ N(m_0(theta), P_0(theta))`, with Jacobian functions `f_x(x, theta)` and
   `h_x(x, theta)` supplied by the user. The objective is
   `ell(theta) = sum_t log N(nu_t; 0, S_t)` as produced by the recursion of
   EQ-FILT-EKF-001 (the code path of `extended_kalman_filter`: Jacobian of `f`
   at the previous filtered mean, `P^- = F P F' + Q`, Jacobian of `h` at the
   predicted mean, Joseph update). It is the quasi-likelihood of the EKF, **not**
   the log-likelihood of the nonlinear model: `m_t` and `P_t` are Gaussian
   approximations and the Jacobians are evaluated at estimates that depend on
   `theta`. The score is the exact derivative, up to rounding, of that function
   of `theta` *as the program defines it*, with the supplied Jacobians taken as
   the Jacobians (a Jacobian that is not the derivative of its map defines a
   different objective; that objective is what is differentiated). A missing
   reading contributes zero.
2. **Derivation (derived here).** Writing `d` for `d/dtheta_i`, the chain rule
   through the recursion gives `d m^- = f_x d m + f_theta`,
   `d F = f_xx[d m] + f_x,theta` (second derivatives of `f` appear), `d P^- = dF P F'
   + F dP F' + F P dF' + dQ`, `d nu = -(h_x d m^- + h_theta)`, `d S = dH P^- H'
   + H dP^- H' + H P^- dH' + dR`, `d ell_t = -nu' S^-1 d nu - 1/2 tr(S^-1 dS)
   + 1/2 nu' S^-1 dS S^-1 nu`, and the same rule for the gain, the mean update
   and the Joseph form. Instead of coding these, the recursion is written once
   for a scalar that is a `float` or a `Dual` with `p` seed directions
   (generic dense helpers: product, transpose, sandwich, a Cholesky factor
   with `admath.sqrt`, triangular solves, and `admath.log` for the
   determinant term), and one pass with seeded parameters returns the value and
   the gradient. Forward mode costs `p` tangent components per scalar but one
   call of each user function per step. A hand-derived tangent recursion was not
   written; the independent routes below replace it.
3. **Result fields.** `ExtendedKalmanScoreResult`: `log_likelihood`, `score`,
   the objective term and the score of each step (`step_log_likelihoods`,
   `step_scores`; they sum to the totals), the filtered means `m_0..m_T`
   and `method = "dual-forward"`.
4. **API.** `ExtendedKalmanObjective(transition, observation,
   transition_jacobian, observation_jacobian, process_covariance,
   observation_covariance, initial_mean, initial_covariance, n_parameters,
   state_dimension, observation_dimension)` with methods `log_likelihood`
   (floats, the same program), `evaluate`, `score` and `at(theta)`, which
   returns the matching `NonlinearStateSpace` (analytic Jacobians) so that the
   existing `extended_kalman_filter` computes the same objective by its own code.
   The four parameter objects may be functions of `theta` or constants.
5. **Linear models.** With `f = F(theta) x`, `h = H(theta) x` the objective is the
   Kalman innovation likelihood and the score is that of
   `StateSpaceObservationModel.score`; the two code paths order the arithmetic
   differently, so agreement is to rounding, not bit for bit (measured below).
6. **Expected information: not offered.** The model fixes a data law at
   `theta`, so the expected outer product of the scores is well defined, but it
   has no closed form and would have to be estimated by simulation. More
   importantly the EKF objective is not the likelihood of that model, so its
   score need not have mean zero under the model, the information identity
   fails, and an outer product of scores is then neither the Fisher information
   nor the inverse of an asymptotic variance; a sandwich with the Hessian would
   be needed and is not implemented. The score of every step is returned, from
   which an empirical outer product can be formed; no claim is made about it.
7. **Refusals.** The value parts of the covariances are validated by the
   routine that `NonlinearStateSpace` uses (`state_space._covariance`: symmetric
   to `1e-12`, `R` positive definite, `Q` and `P_0` positive semidefinite, the
   same messages), so a model the existing filter refuses is refused here
   instead of returning a finite objective. An innovation covariance whose
   Cholesky pivot is not positive and finite: `ValueError` naming the one-based
   step. With valid `R`, `Q` and `P_0` the innovation covariance is positive
   definite in exact arithmetic, so this refusal is reachable only through a
   rounding breakdown; the test calls the private factorisation with a step
   index instead of constructing one. A model function that uses `math.*` or
   `float()` on a dual number: `AutodiffUnsupportedError` (a `TypeError`)
   naming the function and saying to use arithmetic and `admath` (there is no
   finite-difference fallback here); the float route `log_likelihood` still
   works, which shows the model is valid. Also: wrong `theta` length, an empty
   record, a reading of the wrong length, a non-finite parameter, an image or
   Jacobian of the wrong shape, a non-finite model value, a nested dual, a
   dual whose number of seed directions differs from `n_parameters` (named
   message), non-positive dimensions at construction (`ValueError`) and a
   non-callable map (`TypeError`, as `NonlinearStateSpace`).

## Consequences

- A user can maximise the EKF objective with exact gradients: the score costs
  one recursion with `p` tangent components per scalar (not timed here).
- The Jacobian functions are required (no central-difference Jacobian), because
  a finite-difference Jacobian would mix exact and approximate parts. Every
  model function must be written with arithmetic and `admath`.
- The maximiser of the objective is a quasi-likelihood estimate; bias from the
  linearization is neither measured nor corrected here.
- Not covered: the unscented filter, iterated or ensemble variants, smoothers,
  controls and step-dependent model objects (ADR-0370 covers them for linear
  models), Hessians and any information matrix for the nonlinear case, central-
  difference Jacobians, reverse mode (a long record with many parameters would
  prefer it), and models whose functions cannot take dual numbers.
- Defects in existing code: none found. The new objective agrees with
  `extended_kalman_filter(...).log_likelihood` to rounding (the arithmetic is
  ordered differently); on the two nonlinear models of the tests the observed
  difference is 0.0, an observation of those cases and not a guarantee.

## Verification evidence

Commands run at the repository root (base 88d0ac61), `PYTHONPATH="src;tests"`.

- `python -m unittest test_filtering_extended_score`: 14 tests OK on Python
  3.12.1 and under Python 3.11.15.
- Exact rational oracle (`exact_scalar_score`, written in the test, no code
  shared): a two-state polynomial model with a scalar reading, `Fraction`
  arithmetic with exact derivatives (`ExactDual`), four parameters, six steps
  with one missing reading. Largest relative score difference 1.6e-16, relative
  difference of the value 2.8e-16 (test bounds 1e-10 and 1e-12).
- Central differences of the value of the existing `extended_kalman_filter`
  (fourth-order Richardson, step `1e-3 max(|theta_i|, 1e-2)` halved once; the
  step is relative because the parameters range from 0.003 to 9), pendulum
  model with a missing reading (3 parameters in `f`, `f_x`, `Q`, `R`) and a
  range-bearing model with a two-dimensional reading, a parameter in the prior
  mean and one in the prior covariance (4 parameters). Largest relative
  differences 1.8e-12 and 2.8e-12 (test bound 1e-9); with the rotation rate
  equal to zero, 1.1e-11. A first attempt used the step `1e-3 (1 + |theta_i|)`,
  which is comparable to the parameter 0.01 and gave 3.7e-6; the step was
  changed for that numerical reason.
- Linear special case against `StateSpaceObservationModel` with derivatives from
  `dual_matrix_derivatives` and `dual_vector_derivatives` (seven parameters in
  `F`, `Q`, `H`, `R`, `m_0` and `P_0`, one missing reading): largest relative
  score difference 3.7e-16, value difference 0.0 (test bounds 1e-10 and 1e-12).
- Per-step scores sum to the score (bound 1e-13), a missing reading has zero
  term and zero score, a constant covariance has zero derivative, the filtered
  means equal those of `extended_kalman_filter`.
- Refusals: negative `R`, negative `Q`, negative `P_0` and a covariance with
  asymmetry 1e-11 are refused with the messages of `at` (each also refused by
  `extended_kalman_filter`); the factorisation helper names step 5 and step 2;
  `math.cos` in either Jacobian and `math.exp` in `Q` name the function; a
  nested dual, a wrong tangent length, the shape and value cases of Decision
  item 7, and the constructor cases.
- `python -m ruff check` and `python -m ruff format` on the module, the test and
  `__init__`, `python -m mypy --strict
  src/uncertis/inverse/filtering/extended_score.py`: clean.

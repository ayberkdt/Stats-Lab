# ADR-0561: Polynomial flow maps and Gaussian moments of polynomial maps

- Status: Accepted
- Date: 2026-12-08

## Context

ADR-0560 added truncated power series (`TruncatedSeries`, `TaylorMap`) with
exact rational and floating-point coefficients. Two uses were left open.

1. **Derivatives of a flow.** The library integrates ordinary differential
   equations and differentiates the integrator to first order with dual
   numbers. Derivatives of the final state of order two and above with
   respect to the initial state and to parameters (state transition
   tensors) were not available.
2. **Uncertainty through a nonlinear map.** Linear covariance propagation
   uses the Jacobian only. The mean shift and the covariance correction of
   second and higher order need the moments of a Gaussian under a
   polynomial, which the library could not compute without sampling.

## Decision

### Series through explicit one-step integrators

`uncertis.numerics.differential_algebra.flow_expansion` runs explicit Euler,
Heun's method or the classical Runge-Kutta method on truncated series in the
initial displacement and, optionally, in a parameter displacement, on a
mesh fixed before the expansion (uniform, or supplied; a decreasing mesh
integrates backward). The result, `FlowExpansion`, is the Taylor map of the
discrete flow with the mesh, the method and the count of right-hand side
evaluations ([EQ-DA-FLOW-001]). It returns the state transition matrix, the
parameter sensitivity, the state transition tensor of any order up to the
truncation order ([EQ-DA-STT-001]) and the image of a displacement.

What is expanded is the map the integrator computes, not the flow of the
differential equation. This is stated in the module, in the registry and in
the result's documentation, because the two are easily confused: every
coefficient carries the discretization error of the method, which the
expansion does not bound.

`flow_step_halving` runs the expansion on the mesh and on the mesh with every
step halved and reports, for each total degree, the largest change of the
coefficients and the Richardson estimate that follows from the order of the
method ([EQ-DA-FLOW-002]). The number is labelled an estimate. It is not a
bound, and a mesh that resolves the reference trajectory can be outside the
asymptotic range for the coefficients of high degree.

An arithmetic failure inside a step (a coefficient that is not finite, a
division by zero in the right-hand side) is raised with the step named. The
series layer refuses a non-finite coefficient at once, so no expansion with
such a coefficient is returned.

### Moments of a Gaussian under a polynomial map

`gaussian_monomial_moments` computes `E[dx^alpha]` for a centred Gaussian by
the recursion that Stein's identity gives on monomials ([EQ-DA-MOMENT-001]).
It uses additions and multiplications only, so it is exact in rational
arithmetic, and it does not enumerate pairings. `gaussian_moments_of_map`
returns the mean and the covariance of the image of the Gaussian under a
`TaylorMap` ([EQ-DA-MOMENT-002]), and the same two quantities for every lower
truncation order of the same polynomial.

The moments are exact for the polynomial. They say nothing about the
function the polynomial approximates. The moments by truncation order are
offered as an indication of the effect of the highest orders; they are not
an error estimate and are not called one.

The covariance is validated for symmetry, nonnegative diagonal and the
pairwise Cauchy-Schwarz inequality. A singular covariance is admissible.

### Exports

The vocabulary lives in `uncertis.numerics.differential_algebra`.
`flow_expansion`, `FlowExpansion` and `gaussian_moments_of_map` are also
exported from `uncertis.numerics`, next to the entry points of ADR-0560;
all three carry the experimental label.

### Not decided here

- **Adaptive step control.** The mesh is fixed. An adaptive mesh chosen from
  the reference trajectory can be supplied; a mesh adapted to the
  coefficients of the expansion is not built.
- **Domain of validity and domain splitting.** Nothing estimates the
  distance from the reference trajectory at which the polynomial stops
  being accurate. Splitting the domain when it is not is later work.
- **Rigorous enclosures.** No remainder bound is computed. Taylor models
  with interval remainders are later work.
- **Implicit and symplectic integrators.**

## Consequences

- State transition tensors and nonlinear moment propagation are available
  without sampling and without hand-written variational equations.
- The cost grows with `C(d + p, p)` coefficients per component and with the
  cost of the series products in the right-hand side. In rational arithmetic
  the size of the coefficients grows fast with the number of steps on a
  nonlinear right-hand side, so exact runs are for short meshes and for
  tests.
- A user can mistake the expansion of the integrator for the expansion of the
  flow, and the moments of the polynomial for the moments of the function.
  The interfaces name both distinctions; they cannot prevent the mistake.

## Verification

`tests/test_differential_algebra_flow.py` checks the expansion against a
stepper written in the test file on exact rational polynomial arithmetic that
does not import the code under test (all three methods; uniform, nonuniform
and backward meshes; with and without parameters), against closed forms for
linear systems and for `y' = y^2`, against the dense forward-mode Jacobian
and Hessian of the same integrator, and against differences at 50 digits for
third-order entries. The observed order of the coefficients under step
halving and the Richardson estimate against the true error are measured in
floating point against rational values. The moments are checked against an
independent sum over pairings up to degree six, against closed forms, and
against a seeded sample within five standard errors.

`tools/mutation_check.py` registers nine mutants of the two modules
(`structure_flow_*`, `structure_moments_*`): wrong weights and stage times
of the integrators, a wrong divisor of the Richardson estimate, an
arithmetic failure that does not name its step, a tensor that keeps
parameter indices, a wrong factor of the moment recursion, a covariance
that keeps the mean, and an asymmetric covariance that is accepted. All
nine are killed by the tests named with them.

## References

[EQ-DA-FLOW-001], [EQ-DA-FLOW-002], [EQ-DA-STT-001], [EQ-DA-MOMENT-001],
[EQ-DA-MOMENT-002], [REF-BERZ-1999], [REF-HAIRER-NORSETT-WANNER-1993],
[REF-PARK-SCHEERES-2006], [REF-ISSERLIS-1918], [REF-STEIN-1981]. ADR-0560.

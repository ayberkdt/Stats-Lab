# ADR-0644: The exponential of a large matrix times a vector, with a bound

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0643

## Context

Diffusion, networks and discretized partial differential equations lead to `y' = A y` with thousands of
unknowns. `exp(t A)` is dense and must not be formed. Common programs stop when an estimate of the
error is small. The programme asks for errors that are not only estimated.

## Decision

1. `exponential_action` uses an orthonormal basis of `v, A v, ...`. The error satisfies the same equation
   with a known right-hand side. Its norm is bounded with the growth rate of the equation. The integral
   in the bound is evaluated with bounds of power series, not with samples.
2. The growth rate is computed from the entries, exactly for up to 60 rows and with discs of
   Gershgorin otherwise. An operator without entries needs it from the user. There is no default,
   because a wrong value makes the bound wrong.
3. The result is called bounded: the theorem holds, and rounding errors have an allowance that grows with
   the solution.
4. `phi_action` solves equations with polynomial right-hand sides through a larger matrix.
5. `exponential_rosenbrock` is an integrator of the order four for stiff equations. It estimates its
   errors like other integrators and does not call them bounds.

Not done: rational spaces, which need linear systems, and complex matrices.

## Measurements

- 500 random matrices with 3 to 50 rows and tolerances from `1e-10` to `1e-3`: the error was below the
  bound in every case. In the 191 cases with an error above the rounding level the quotient of bound and
  error was 1.4 in the median and 4.8 at most. The target was 100 in the median.
- Diffusion with 400 unknowns, start with a jump, tolerance `1e-6`: 145 products, 5 steps, 1.2 s.
- Integrator: the observed order with fixed steps is 4.04, 4.01, 4.00. For a stiff relaxation with the
  rate `1e4` it needs fewer than 200 steps where explicit methods need 7,000 for stability.

## Consequences

- The bound is loose if the growth rate is large and the solution decays, as for matrices far from
  normal. The result then says so through `bound`.
- In pure Python a product costs about a microsecond per entry; with `use_backend("numpy")` larger
  problems are possible through operators.

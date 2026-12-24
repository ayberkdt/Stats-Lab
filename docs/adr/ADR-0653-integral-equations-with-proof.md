# ADR-0653: Integral equations with a proved error

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0619, ADR-0634

## Context

The library solves integral equations in several places, each with its own Gauss rule: random fields, ill-posed
test problems, renewal equations. None of them can say how large the error is. For a smooth kernel the pieces
for a proof exist already: `numerics.tensor.train_model` expands a function of two variables with a bound of the
error, and `numerics.verified` solves linear systems with intervals.

## Decision

1. A new package `numerics.integral_equations` in layer 0.
2. `SmoothKernel` takes a kernel written with operators and `admath` and replaces it by a short sum of products
   with a proved rest. Solutions, determinants and eigenvalues then come with proved errors. The error covers
   the expansion, the solution of the linear system and all rounding.
3. If the bound cannot show that there is exactly one solution, an `ArithmeticError` is raised. There is no
   switch to continue without a proof.
4. `MemoryKernel` solves equations whose integral ends at the present. It is a class of its own, because it uses
   the kernel only for `t <= x`: a memory that fades fast explodes on the other side. A polynomial is computed
   and its residual is bounded with intervals. The factor between residual and error follows the kernel along
   the interval. The simple factor `exp(L max |K|)` was tried first; for a kernel that falls from 40 to zero it is
   `2e17`, the new one is `378`.
5. `SampledKernel` covers kernels that are only known at points or have a kink. Its errors are estimates from two
   resolutions, and they are called that.
6. The Gauss rule for a weight `(1 - x)^p` goes into `numerics.quadrature`, next to the other two. It takes a time
   like `n^2`; the existing rule for the uniform law needs one second for 100 nodes.
7. `numerics.tensor.TrainModel.bound` now gives the exact range of functions that are linear in each of at most four
   variables. Before, `x - t` with `t = a + (x - a) r` seemed to change its sign, and the error of a fading memory was
   `100,000` times larger.

## Measurements

- `K = exp(x t)` on the unit square: proved errors between `3e-12` and `6e-11`, determinants with a width between
  `2e-12` and `2e-10`, six eigenvalues with a width of `3e-12`. All contain values with 20 digits.
- A tolerance of `1e-5` for the expansion gives a wider result that is still right.
- `u = 1 + integral (x - t) u` on `[0, 3]`: proved error below `1e-10`. The memory `2 exp(-9 (x - t))` on an interval of
  the length three: proved error `1.5e-10`, real error `3e-15`, 1.5 s.
- Eigenvalues of `min(x, t)` with 36 functions: errors below `1e-13`. Without the split at the kink the error of a
  solution is above `1e-5`, and the estimate shows it.

## Consequences

- A kernel with a kink has no short sum of products with polynomials. There is no proof for it.
- For large factors the determinant of a kernel with a kink loses digits, because only two traces of the rest are
  known: `1e-7` for `|c| = 20`, one part in `100,000` for `|c| = 200`.
- Equations of the first kind stay in `inverse.linear`, because they need regularization.

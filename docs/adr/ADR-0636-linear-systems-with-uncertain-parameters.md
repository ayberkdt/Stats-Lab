# ADR-0636: Linear systems with uncertain parameters, solved with a proof

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0629, ADR-0633, ADR-0634

## Context

A function train finds a function of many inputs from single runs of a model. For a
network of 24 conductors with an uncertainty of 50 % this did not work well: 150,000 runs
gave an error of about 3 % of the standard deviation at random points, and it was an
estimate. The proof for formulas (`certify_response`) follows every elimination step and
did not finish for twelve conductors.

Networks, trusses and finite element models with uncertain stiffnesses have a structure
that single runs do not use: the matrix depends linearly on the parameters, and every
part of it has no negative eigenvalues.

## Decision

1. `solve_parametric_system` solves `(A_0 + sum_m p_m A_m) u = b_0 + sum_m p_m b_m` for all
   parameters at once. The unknown is a train with one index for the components and one
   for the degree in every parameter.
2. The equation is scaled with the matrix for the middle of all ranges. The iteration then
   needs few sweeps, and the error is measured in the energy of this matrix.
3. The error is a bound from the residual. The lower bound of the matrix over all
   parameters comes from one eigenvalue problem, with all rounding errors. If it is not
   positive, the call raises an error.
4. The residual has one part for every parameter that says how much a higher degree would
   help. Degrees are raised where this part is large.
5. `quantity` gives a linear quantity as a function of the parameters, which
   `response_from_coefficients` accepts. Its mean value is corrected with a second equation
   and has a bound that is a product of two errors.
6. The parameters are uniform. Other laws change the mean square and are left out.

## Alternatives

- A bound from `|r| / lambda_min(A)` without scaling. For the network and with ranks of
  about 35 the bound of the mean value was sixty times larger.
- A correction of the quantity at every point, which would also sharpen the standard
  deviation. It needs the product of two trains, whose ranks multiply.
- Interval arithmetic for the residual itself. It would make the last allowance of `2e-14`
  a proof. The ranks of the residual reach a thousand, and exact arithmetic is too slow
  for them.

## Measurements

One computer with two cores, NumPy kernels.

- 460 random systems with one to five unknowns, one to three parameters, matrices with and
  without negative eigenvalues, loads that depend on the parameters, and scales from
  `1e-40` to `1e40`: no bound was broken, for the solution, for a quantity, for the mean value
  or for the lowest eigenvalue. The true error was 0.65 times the bound in the median.
- Network of 24 conductors between 0.5 and 1.5 on a grid with 16 nodes: the mean of the
  resistance is 1.9717717 with an error of at most `4.8e-6`, in 47 s. The standard deviation is
  0.185. A Monte Carlo estimate would need more than `1e9` runs for the same error.
- Twelve conductors: `4.4e-6` in 1.8 s, `4.0e-8` in 9.4 s.
- The error of an output as a product of two errors, and the step from a residual to an
  error, are proved in Lean for exact arithmetic
  (`formal/StatsLabFormal/TensorErrors.lean`).

## Consequences

- The standard deviation and probabilities use the bound in the mean square. It is
  `5.9e-3` for the network above, three percent of the standard deviation; the true error
  was a quarter of it.
- Time grows with the ranks. They depend on the order of the parameters, on their ranges
  and on the number of loops of a network.
- Matrices are stored completely. Some hundred unknowns are the practical limit.

## What was known

Polynomials in the parameters with one large linear system are the method of
[REF-GHANEM-SPANOS-1991], low ranks for it are described in [REF-KHOROMSKIJ-SCHWAB-2011] and
[REF-KRESSNER-TOBLER-2011], and a second equation for a quantity in
[REF-BECKER-RANNACHER-2001]. The combination with a proved lower bound over the whole box is
a decision of this record, not a new method.

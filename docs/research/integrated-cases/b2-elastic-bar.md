# Integrated case B2: constrained design of a serial elastic bar

Study code `benchmarks/case_b2_elastic_bar.py`, stored data
`benchmarks/results/case_b2_elastic_bar.json`, test
`tests/test_case_b2_elastic_bar.py`, decision record ADR-0434. Command:
`python benchmarks/case_b2_elastic_bar.py` (about 80 s; `--smoke` runs a reduced
version without writing a file). The bar is a generic one-dimensional example
with round synthetic numbers; nothing here validates a three-dimensional
finite-element model, a material model or a physical structure.

## Problem

Elements in series with lengths `h_i`, moduli `E_i`, areas `a_i >= a_min`, volume
`sum h_i a_i <= V`, end load `F`; compliance `C(a) = F^2 sum h_i / (E_i a_i)`.
The problem is convex with affine constraints, so an exact KKT point is the unique
global minimizer. Free areas are proportional to `1 / sqrt(E_i)`; lower bounds
become active on the stiffest elements. The derivation, including the proof that
the water-filling rule yields nonnegative multipliers, is in the ADR.

## Deterministic design (exact rational oracle, interior-point solver)

| case | exact design `a` | volume multiplier | active bounds (multiplier) | solver iterations | design error |
|---|---|---|---|---|---|
| uniform (equal moduli) | `(1, 1, 1, 1)` | `1/4` | none | 8 | `1.9e-10` |
| nonuniform, moduli 1, 4, 9, 16 | `(18/13, 9/13, 6/13, 9/26)` | `169/324` | none | 9 | `2.0e-10` |
| bounds active, `a_min = 1/2` | `(6/5, 3/5, 1/2, 1/2)` | `25/36` | elements 3 (`1/2`), 4 (`4/9`) | 10 | `9.4e-10` |
| weakly active, `a_min = 9/26` | as nonuniform | `169/324` | element 4 (`0`) | 19 | `7.8e-6` |
| no slack, `a_min sum h = V` | `a_min` everywhere | not unique | all | 9 | `5.6e-11` |
| infeasible, `a_min sum h > V` | none | none | none | status `infeasible_certified` | none |

All rows of the first four are recomputed in the test by enumerating the active
sets in exact arithmetic, which confirms the closed form. The solver reports
status `converged` with the scaled original KKT residual near `1e-10`
(stationarity, feasibility, dual sign and complementarity reported separately in
the JSON). The weakly active case is flagged by the diagnostics (`lower[3]`) and
is three to four orders less accurate: strict complementarity fails there. In
the no-slack case the diagnostics report that the linear independence condition
fails, so the multipliers are not compared. The quadratic model at the solution,
solved by the active-set QP solver, returns the zero step and the same
multipliers (the sequential-QP subproblem). The compliance is not quadratic, so
no QP form of the design problem itself exists.

## Assembly and derivatives

The compliance from the sparse stiffness matrix (sparse Cholesky, reverse
Cuthill-McKee, no fill-in) matches the direct formula, the adjoint gradient
matches `-F^2 h_i / (E_i a_i^2)` and a Hessian-vector product by one extra solve
matches `2 F^2 h_i / (E_i a_i^3)`:

| `n` | compliance | gradient | Hessian-vector | assemble and factor (s) |
|---|---|---|---|---|
| 10 | `1.2e-14` | `2.7e-14` | `2.7e-14` | 0.001 |
| 100 | `6.8e-14` | `5.2e-13` | `5.5e-13` | 0.04 |
| 1000 | `7.7e-12` | `2.1e-11` | `2.0e-11` | 0.13 |
| 10000 | `1.8e-10` | `5.7e-10` | `5.9e-10` | 1.4 |

(maximum relative errors; the growth with `n` follows the conditioning of the
stiffness matrix, which is measured here, not bounded.) The problem callbacks also
agree with central differences at one random point (a refutation test, not a proof).

## Uncertain modulus

Moduli are multiplied by independent lognormal factors of mean one with spread
`sigma = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)` over six elements of nominal modulus 4,
`V = 6`, `a_min = 0.2`, level `alpha = 0.8`. Designs are built on 40 training
scenarios (20 independent replicates) and evaluated on a test sample of 20000
scenarios from a separate stream that no design used.

| design | test CVaR (mean over replicates, se) | test mean compliance |
|---|---|---|
| deterministic (nominal moduli) | 2.0091 | 1.6524 |
| sample-average mean | 1.9901 (0.0011) | 1.6499 |
| CVaR | 1.9804 (0.0008) | 1.6638 |

Paired differences of the test CVaR: CVaR design minus mean design `-0.0097`
(se 0.0012, lower in 19 of 20 replicates); CVaR design minus deterministic
`-0.0287` (se 0.0008, 20 of 20). The CVaR design pays for it in the mean
(`+0.0139` against the mean design, se 0.0018) and moves area toward the more
uncertain elements. For this distribution family the gain is about one percent of
the CVaR; it is a result for these synthetic settings only. Training CVaR of the
CVaR design is optimistic against its test CVaR by 0.021 on average (se 0.018).

## Research questions answered only as far as the data support

- Does the nonuniform optimum follow `1 / sqrt(E_i)` on the free coordinates?
  Yes in the exact rational cases and in the solver output at the tolerance shown.
- Does a convexity statement give a global certificate? For the deterministic
  design, yes (exact KKT point of a strictly convex problem). For the CVaR design
  the problem is convex too, but only a KKT residual of about `6e-9` is available,
  no dual bound.
- Does the risk-aware design help? Here, slightly and at a cost in the mean; no
  claim beyond this family, level and sample sizes.

## Open items

The sequential quadratic programming route is added after it is merged. A chance
constraint, other distribution families and a two-dimensional structure are not
included.

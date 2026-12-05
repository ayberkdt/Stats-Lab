# Integration contracts for external projects

This document says what a project that uses the library from outside may rely
on, and what it may not. It covers the mathematical infrastructure of the
sparse linear algebra, Krylov, KKT, nonlinear programming, implicit
derivative, reduced functional and campaign report layers. Every API named
in backticks as `uncertis.<package>.<name>` is resolved by
`tests/test_campaign_report.py`, and every behaviour listed under
"Relied on" is checked there by a test; a name that stops resolving, or a
behaviour that changes, fails that test file.

## 1. Ground rules

- The library has no dependency on any domain project, and none is added by
  this document. A domain project depends on the library, never the other way
  round. Integration with another repository is a separate, opt-in piece of
  work; nothing here edits another repository.
- Each named API has the stability label that `uncertis.core.stability`
  (`package_stability`, applied to the module that defines the name) gives it;
  the table in section 3.1 lists the label of every API of section 3 and a test
  compares the table with the registry. An `experimental` name may change
  between releases; a change is recorded in the changelog and in an ADR, and
  the contract test of this document is updated in the same commit. A
  `stable` name follows the project's deprecation policy. Promotion to a more
  stable label follows the project's promotion criteria and is not implied by
  this document.
- Everything here is pure Python on the standard library. A faster backend is
  chosen explicitly by the caller and is not assumed.
- The library reports what it computed. It does not validate a domain model,
  a mesh, a material law or a physical claim; each domain implementation needs
  its own verification, and examples in the library are generic and civilian.
- A status other than a success status is never turned into a result by the
  library. A caller must read `status` (or `converged`) before using a number.
  The status vocabulary is `uncertis.core.solver_status.STATUSES`; an
  unknown string is not a success (`uncertis.core.solver_status.is_success`).

## 2. What a downstream project supplies

| Need | The project supplies | The library accepts |
|---|---|---|
| A residual and its derivative products | callables `R(u, m)`, `R_u v`, `R_u' v`, `R_m' p` | `uncertis.inverse.ResidualModel` |
| A state solver | `state_solve(u, m, rhs, transpose)` returning `R_u^-1 rhs` or `R_u'^-1 rhs` (factorize and reuse inside) | `uncertis.inverse.ResidualModel` |
| An observation model and objective | `Q(u, m)`, `Q_u`, optionally `Q_m` | `uncertis.inverse.StateObjective` |
| An existing sparse matrix or operator | an object with `shape`, `matvec`, `rmatvec` | `uncertis.numerics.linalg.LinearOperator` (structural protocol), `uncertis.numerics.linalg.CSRMatrix` |
| A preconditioner | an object with the operator protocol that applies `M^-1` | the `preconditioner` argument of `uncertis.numerics.linalg.gmres` and `uncertis.numerics.linalg.minres` |
| Derivative callbacks of a scalar model | value, gradient, JVP, VJP, HVP, each optional and declared | `uncertis.numerics.ProductProvider` |
| A route that returns a value and a gradient | `route` and `value_and_grad(x)` | `uncertis.numerics.GradientProvider` (protocol) |
| A constrained problem | objective, gradient, Hessian, constraint blocks | `uncertis.numerics.optimize.NonlinearProblem`, `uncertis.numerics.optimize.ConstraintBlock` |

## 3. Relied on

Each item is a statement a downstream project may build on, with the test
that holds it in place.

1. **Operator protocol.** Any object with `shape` (`(m, n)`), `matvec` and
   `rmatvec` is a `uncertis.numerics.linalg.LinearOperator` and is accepted by the
   Krylov solvers. The adjoint identity `y'(A x) = (A'y)'x` is the supplier's
   obligation; `uncertis.numerics.linalg.adjoint_test` checks it and should be run on
   every new operator. Contract test: `OperatorContractTests`.
2. **Counting.** `uncertis.numerics.linalg.CountingOperator` wraps an operator and
   counts forward and transpose applications separately; the counts are what
   cost reports quote. Contract test: `OperatorContractTests`.
3. **Implicit tangent.** `uncertis.numerics.residual_implicit_tangent` returns
   `du = -F_u^-1 F_theta d` at a converged root, with a certificate
   (`uncertis.numerics.ImplicitCertificate`); a root that fails the primal
   test raises unless `allow_uncertified=True`, and then
   `certificate.certified` is false. Contract test: `ImplicitDerivativeContractTests`.
4. **Adjoint gradient from an external solver.** With a
   `uncertis.inverse.ResidualModel` whose `state_solve` and `state_product`
   come from the external solver, `uncertis.inverse.ReducedFunctional.gradient`
   returns the gradient of `J(m) = Q(u(m), m)` with the adjoint residual
   recomputed from `state_product`, not from the solver's own answer, and a
   `status` of `"converged"` only when that residual is within tolerance. The
   example in section 5 is executed by the contract test.
   Contract test: `ReducedFunctionalContractTests`.
5. **Derivative-product declaration.** `uncertis.numerics.ProductProvider`
   records which callbacks exist and where each came from; a capability that
   was not declared is refused with `uncertis.numerics.CapabilityError`, never
   approximated silently. Contract test:
   `ProviderContractTests`.
6. **Result evidence.** `uncertis.core.ResultEvidence` and
   `uncertis.core.canonical_json` give a plain-data record with a
   stable digest, and `uncertis.core.CampaignReport` (section 4) is the
   common report. Contract test: `ReportContractTests`.
7. **Constrained solves report a status.** `uncertis.numerics.optimize.minimize_interior_point`
   returns a `uncertis.numerics.optimize.NLPResult` whose `status` comes from the
   vocabulary above, whose `converged` is true only for the status
   `"converged"`, and whose `kkt` field holds the original KKT residual at the
   returned point. Contract test: `SolverContractTests`.

### 3.1 Stability labels of the relied-on names

| API | Label |
|---|---|
| `uncertis.numerics.linalg.LinearOperator` | stable |
| `uncertis.numerics.linalg.CountingOperator` | stable |
| `uncertis.numerics.linalg.adjoint_test` | stable |
| `uncertis.numerics.linalg.CSRMatrix` | experimental |
| `uncertis.numerics.linalg.minres` | experimental |
| `uncertis.numerics.linalg.gmres` | experimental |
| `uncertis.numerics.residual_implicit_tangent` | experimental |
| `uncertis.numerics.ImplicitCertificate` | experimental |
| `uncertis.inverse.ResidualModel` | experimental |
| `uncertis.inverse.StateObjective` | experimental |
| `uncertis.inverse.ReducedFunctional` | experimental |
| `uncertis.numerics.ProductProvider` | experimental |
| `uncertis.numerics.CapabilityError` | experimental |
| `uncertis.numerics.GradientProvider` | experimental |
| `uncertis.core.ResultEvidence` | stable |
| `uncertis.core.canonical_json` | stable |
| `uncertis.core.solver_status.is_success` | experimental |
| `uncertis.core.CampaignReport` | experimental |
| `uncertis.numerics.optimize.minimize_interior_point` | experimental |
| `uncertis.numerics.optimize.NLPResult` | experimental |
| `uncertis.numerics.optimize.NonlinearProblem` | experimental |

## 4. Campaign report and preregistration

A study that wants to be audited emits a `uncertis.core.CampaignReport`
(one fixed set of sections: problem, units, assumptions, derivative provider,
backend, optimizer and linear solver settings, model and mesh version, seed
lineage, budgets, failure handling, objective history, residual evidence,
validation plan, unresolved findings, the study data and the timings). The
schema is checked by `uncertis.core.validate_campaign_report`. The
stored results of the four integrated cases convert with
`uncertis.core.load_stored_campaign_report`.

A study with a statistical target (a coverage, an error rate, a power) also
writes a `uncertis.core.Preregistration` before the run: the
hypothesis, the estimator, the sample size rule, the stopping rule and the
decision rule, with the numbers and seed sets they refer to. The report cites
its digest, and `uncertis.core.check_preregistration` refuses a
report whose digest is missing, whose record was not supplied, whose record
has changed, or whose record was registered after the run started. The rule
is exact: a report that cites a digest must carry `run_started_at` (a report
without it cannot be built, and one altered into that state is refused), and
the record's `registered_at` is always compared with it as instants; the
check result says `time_order_checked`. A digest shows that a text is
unchanged. It does not show when the text was written; that rests on the two
time stamps the caller supplies. The record is stored exactly as written (a
whitespace change changes the digest) and must carry in `parameters` the seed
set (`seeds`) and the confidence or miscoverage level (`level`); the sample
size and replication counts are named in the sample size rule and are not
checked numerically.

The report also has a `provenance` section (interpreter and platform from the
stored file where it has them; the commit and the digests of a release
evidence manifest or of dataset manifests are supplied by the caller, and the
adapter does not read them) and an `extra` section that keeps every stored key
outside the schema, so the adapter drops nothing. A stored section that was
text or a list is wrapped as `{"description": text}` or `{"items": list}`, and
`source["wrapped_sections"]` names every wrapped section and its original
shape.

## 5. Example with a dummy abstract model

The model is a two-state linear system `A u = B m` with the objective
`Q = |u|^2 / 2`. The "external solver" is a closed-form `2 x 2` solve that
the library never sees inside. The gradient by hand is
`B' A^-T u`, and for `m = (1, 1/2)` it is `(1/5, 0)`.

```python contract-example
from uncertis.inverse import ReducedFunctional, ResidualModel, StateObjective

A = ((2.0, 1.0), (1.0, 3.0))
B = ((1.0, 0.0), (0.0, 2.0))


def apply(u, m, v, transpose):
    M = tuple(zip(*A)) if transpose else A
    return tuple(sum(M[i][j] * v[j] for j in range(2)) for i in range(2))


def solve(u, m, rhs, transpose):
    a, b = A[0]
    c, d = A[1]
    if transpose:
        b, c = c, b
    det = a * d - b * c
    return ((d * rhs[0] - b * rhs[1]) / det, (-c * rhs[0] + a * rhs[1]) / det)


def residual(u, m):
    Au = apply(u, m, u, False)
    return tuple(Au[i] - sum(B[i][j] * m[j] for j in range(2)) for i in range(2))


def parameter_transpose(u, m, p):
    return tuple(-sum(B[i][j] * p[i] for i in range(2)) for j in range(2))


model = ResidualModel(2, 2, residual, solve, apply, parameter_transpose)
goal = StateObjective(
    lambda u, m: 0.5 * sum(x * x for x in u), lambda u, m: tuple(u), None, 2
)
result = ReducedFunctional(model, goal).gradient((1.0, 0.5))
status = result.status          # "converged"
gradient = result.gradient      # close to (0.2, 0.0)
```

## 6. Not relied on

- Names not listed here, private names (leading underscore) and the fields
  of result classes not listed in section 3.
- Timings, iteration counts and the exact digits of an iterative result; use
  the stop reason and the recomputed residual.
- Any statement about a domain model. A domain project verifies its own model
  and its own convergence order.
- Behaviour on non-`float64` input is that of Python numbers; no dtype
  promotion is promised outside the modules that declare one.
- The wrapped shape of a section is a report convention; read
  `source["wrapped_sections"]` before relying on a key of a section a study
  stored as text.

## 7. How a change reaches a downstream project

A change to a name or behaviour of section 3 needs: an ADR, a changelog entry,
and a change to `tests/test_campaign_report.py` in the same commit. The
release checklist (`release-checklist.md`) lists the commands that regenerate
the API snapshot and compare it with the code.

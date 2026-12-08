# Structure-exploiting computation: programme records

These records track the programme "advanced mathematical infrastructure and
structure-exploiting computation": six infrastructures (differential algebra
and high-order maps, graph coloring and sparse automatic differentiation,
state-space Gaussian processes and semiseparable matrices, tensor trains,
hierarchical matrices and fast multipole methods, factor graphs and
incremental inference) and one research programme that combines them with the
existing uncertainty propagation, cubature, inverse-problem, design and
assurance capabilities.

| Record | Content |
|---|---|
| [repository-audit.md](repository-audit.md) | What the checkout already has for every capability the programme names, with the evidence and one of seven status classes |
| [dependency-graph.md](dependency-graph.md) | Which infrastructure serves which existing consumer, and what each infrastructure needs first |
| [programme-ledger.md](programme-ledger.md) | Objectives, tasks, verification and benchmark requirements, acceptance criteria and open research questions, one row per item |
| [literature-review.md](literature-review.md) | Sources with their identifiers, whether each was read, and which problems are established and which are open |
| [stage-a-report.md](stage-a-report.md) | What stage A implemented, verified, did not run and found, with the file or command behind each statement |
| [stage-b-report.md](stage-b-report.md) | The same for stage B, with benchmarks A to C; the measured values are in [benchmark-stage-b.json](benchmark-stage-b.json), written by [tools/benchmark_stage_b.py](tools/benchmark_stage_b.py) |

## Stages and gates

The programme is delivered in five stages. A stage starts only when the one
before it is verified and has no open defect of severity P0 or P1 (the
severities are those of ADR-0481).

| Stage | Content | Gate to the next stage |
|---|---|---|
| A | Truncated power series algebra; sparsity patterns, detection, coloring, compressed Jacobians and Hessians | Independent references pass, the listed mutants are killed, lint and types are clean |
| B | Series through ODE integrators, higher-order flow maps, polynomial-map uncertainty propagation; state-space Gaussian processes and semiseparable operators; sparse derivatives in the existing solvers | Same, plus agreement with the dense routes on the shared cases |
| C | Tensor trains (format, TT-SVD, rounding, cross approximation); cluster trees, low-rank blocks, foundations of hierarchical formats | Same, plus stated error control for every truncation |
| D | Automatic domain splitting, Taylor models where feasible; factor graphs, sparse graph optimization, incremental inference; selected hierarchical solvers; tensorized inference | Same, plus rigorous-or-labelled error statements |
| E | Combined research programme, fast multipole methods, laboratories, teaching material | Reported against the scientific success criteria |

## Rules these records follow

- A statement about the checkout names the file it was read from. "Located"
  means a definition was found at the stated place and its body was not read;
  "pattern search" means a regular-expression search over `src/uncertis` and
  is evidence of a name, not of a capability.
- Tests of existing modules were not re-run for the audit. A capability is
  called verified there on the strength of the reference kinds its test files
  use, and the count of registered mutants is given next to it.
- A benchmark that was not run is written `NOT_RUN`. No wall-clock number is
  recorded from a loaded machine without saying so.
- Stages A and B are delivered; their reports state what stays open. Stage C
  has not started.
- A source that was not opened is marked as not read, and no claim about its
  content is made beyond its bibliographic record.
- A method is called new only after a literature search; none is so called in
  these records.

## Boundary with the Fourier and spectral infrastructure

Transforms, convolution and correlation, Toeplitz and circulant operators,
structured covariance on regular grids, circulant-embedding sampling,
nonuniform transforms and spectral differentiation belong to the Fourier and
spectral infrastructure (`uncertis.numerics.transforms`) and are not built
here. The items of this programme that need them are listed as dependencies
in [dependency-graph.md](dependency-graph.md): the interoperability items of
phase 7.5 and the grid-covariance benchmark.

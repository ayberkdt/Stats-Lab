# Evidence dossier: where to look before relying on a result

This page is an index for a reader who has to decide whether the library
fits a task and who wants to reproduce a calculation without trusting its
authors. It points to the documents and commands that carry the evidence
and says, part by part, what exists and what does not. It adds no result of
its own, and it is not a certification, a qualification or a statement of
fitness for any mission or product.

What the library may be called at present: ready for independent
scientific evaluation within the scope stated below. What it may not be
called: accurate for all tasks, validated against physical experiments, or
qualified under any standard.

## 1. Scope

| Question | Where it is answered | State |
|---|---|---|
| Which names are public, and how stable is each | `docs/api-reference.md`, the `stability` field in `docs/api-signatures.json` | present, generated from the code |
| Which parts are experimental | the sections marked experimental in `README.md`; names there may change | present |
| What a routine assumes and when it refuses | the docstring of the routine (`Raises`, `Returns`), the decision record that introduced it under `docs/adr/` | present per routine; there is no single table of input regimes |
| What a result object means when it is not a success | `converged`, `status`, warnings and refusal reasons are documented per routine; the outcome vocabulary is in `docs/research/numerical-assurance-progress.md` | present |
| Deprecation of public names | `CONTRIBUTING.md` (at least one minor release) | present |
| Physical models (propulsion, ascent, atmosphere, orbit) | their docstrings state the model and its range; they are numerical models with stated assumptions | present; none is validated against flight or test data in this repository |

Known gaps of this part: no consolidated matrix of algorithm, input
regime, precision and cost; the working precision is binary64 throughout
except where a routine says otherwise.

## 2. Numerical validation

| Evidence | Where | State |
|---|---|---|
| Findings of the external evaluation round and their disposition | `docs/research/numerical-assurance-progress.md`, finding ledger; `docs/research/numerical-assurance-ledger.json` | present; the executable, scorer and raw files of the round are held outside the repository and are not published |
| Certified reference values (NIST StRD: nonlinear, linear, ANOVA, univariate) | same document, certified-reference results; `python tools/nist_strd_check.py <dir>` on the public data files | present, with per-setting counts of pass, declared failure, silent failure and crash; the data files are not redistributed |
| Oracles that do not depend on the library | `docs/oracle-coverage.md`, `docs/oracle-registry.json` (each entry carries an evidence grade A to E) | present; entries without a grade are listed as such |
| Parity with other implementations at stated versions | `docs/research/distribution-tail-parity.md`; `tests/test_optimization_reference_parity.py`, `tests/test_quadrature_reference_parity.py`, `tests/test_distribution_tail_parity.py` | present for those three areas only |
| Defects found by the assurance programme, with the wrong value before and the value after | the decision records ADR-0478 to ADR-0502, each with a verification table | present |
| Mutation checks (a known defect is installed and the matched tests must fail) | `python tools/mutation_check.py`; `tests/oracle_mutations.py` | present for 892 mutants written by hand, each with a stated origin; a campaign over 523 of them killed 521 and left 1 surviving and 1 invalid, and the 369 added since were each killed by their own tests (gate status of the progress document). No generated mutation of the code base has been run |
| Statement and branch coverage | the gate status section of the progress document | measured once by hand: 95.98 % of the lines and 88.58 % of the branches of the package, 98.10 % of the branches of `numerics` and `core`. It is not measured in continuous integration |
| Accuracy against cost across methods | `docs/benchmarks.md`, `benchmarks/results/` | present for the benchmarked cases; not a general accuracy and cost frontier |

The worst cases and the open items are in the same places as the passes:
the "Open observations" section of the progress document and the entries of
status `open`, `partial` and `deferred` in the ledger. A release decision
reads `python tools/assurance_ledger.py --gate`, which fails while a
finding of the two highest severities is open or partial.

## 3. Traceability

| Link | Where | State |
|---|---|---|
| Equation to source | `docs/equation-registry.md`, `docs/references.md`; every function docstring cites keys of these files | present; enforced by `tests/test_documentation_contract.py` |
| Finding to decision record to covering test | `docs/research/numerical-assurance-ledger.json`, checked by `tools/assurance_ledger.py` | present |
| Theorem to code | `docs/research/formal-verification/proof-to-code-matrix.md` (built by `python tools/build_proof_matrix.py --check`) | present; the matrix lists the theorems that have no independent test and those that no code consumes |
| Machine-checked statements | `formal/` (Lean sources, `formal/check.sh`, `formal/AxiomAudit.lean`) | present; the theorems are about real numbers and exact algebra, not about binary64 arithmetic, and a proved identity says nothing about the rounding error of the code that evaluates it |
| Requirements and risks to tests | the coverage map of the progress document | partial; it is a map by area, not a requirement-by-requirement matrix |

## 4. Reproducing a result

A clean environment needs Python 3.11 or later and nothing else at run
time: the package declares no runtime dependency. The tests use `pytest`,
and some oracles use `mpmath` and `matplotlib`.

```
python -m pip install -e ".[dev,visualization]"
python tools/ci_test_report.py                      # the whole suite
python tools/assurance_ledger.py --gate             # findings and the release rule
python tools/assurance_ledger.py --run report.json  # the tests named in the ledger
python tools/generate_oracle_registry.py            # the oracle registry is current
python tools/build_proof_matrix.py --check          # the proof matrix is current
python tools/nist_strd_check.py <dir>               # needs the public NIST files
```

The worked examples are the guides under `docs/foundations/`; their code
blocks are run by `tests/test_documentation_examples.py`. They show the
question, the commands and the numbers, including cases in which a routine
reports that it did not converge. They are computed examples on stated
inputs. None of them is a physical validation, and synthetic data in a
guide is evidence about the algorithm only.

## 5. Release quality

| Item | Where | State |
|---|---|---|
| Continuous integration | `.github/workflows/ci.yml`: lint, types, the suite, quick benchmarks, examples and a package build on Linux with Python 3.11, 3.12 and 3.13 | present; Windows and macOS are not in the push workflow |
| Slow tier | `.github/workflows/assurance.yml`, started by hand: the ledger gate, registry and matrix checks and the ledger's tests on Linux, Windows and macOS; mutation checks | present; it has not been run on the hosting service yet |
| Software bill of materials | `docs/sbom.cdx.json`, `python tools/generate_sbom.py` | present |
| Release manifest (commit, versions, counts, digests of benchmark results) | `python tools/release_evidence.py` | present as a tool; it records what was checked and does not run the suite |
| Licence | `LICENSE` (BSD-3-Clause), `LICENSES/` | present |
| Citation | `CITATION.cff` | present |
| Pinned lock file | none; there is no runtime dependency to pin | absent |
| Security policy, issue triage and response times | none stated | absent |
| Digests of published artefacts of a tagged version | none published | absent |

## Standards

No crosswalk to a standard is claimed. Documents such as NASA-STD-7009,
ECSS-E-ST-40C, the ASME V&V guidance and the JCGM guides describe evidence
a project may ask for; a clause-by-clause mapping with applicability,
tailoring, evidence and gaps has not been written, because it requires
reading the applicable clauses in full and a reviewer who signs it. Where a
guide in this repository cites a JCGM document, it cites the method, not a
conformity claim.

## Independent reproduction

Not yet obtained. The protocol for a second, independent round is
`docs/research/independent-acceptance-protocol.md`; its status table says
what has not been produced. Until a party other than the maintainer has
installed a released artefact in a clean environment, run the tests and an
example, recomputed selected oracles and checked a negative control, the
evidence above is the maintainer's own.

## Residual risks a user should know

- A routine can be wrong where no test looks. The findings so far were
  concentrated at extreme scales, far tails, near-singular systems and
  results reported as converged without a check; the decision records say
  which of these were repaired and which are only reported.
- A result object with `converged=False`, a warning or a refusal is the
  routine saying that it could not meet its own criterion. It is not a
  result to use with a caveat.
- Tolerances in tests were chosen by the maintainer. Where a tolerance was
  set from a measured error, the record says so.
- Performance is not part of any accuracy claim; some repairs made a tail
  or a refusal path slower, and the records give the measured cost.

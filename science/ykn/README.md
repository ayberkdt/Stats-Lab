# YKN integration

This directory connects Uncertis to YKN. It turns the Uncertis registers into
YKN inputs: method contracts, claims, citations, equation roles and an
equation dependency graph. It also records test results as YKN evidence and
runs blind evaluations of the catalog.

YKN is needed only for the development commands below. The library itself
does not import it.

## Setup

- Python 3.12, run from the Uncertis checkout.
- YKN revision `6c53daa7a50185def7aa41f9a5f274db0b68d3cb` with the equation
  catalog, evidence dependency and memory patches.
- `PYTHONPATH` holding the YKN checkout, Uncertis and its `src` directory:

  ```powershell
  $env:PYTHONPATH = "<YKN checkout>/src;src;."
  ```

- For `test_sma_formal.py` only: the Lean toolchain and mathlib, with `lean`
  and `git` on `PATH` and `MATHLIB_PACKAGES` pointing to the built package
  directory.

## Workflow

```powershell
# 1. Render the registers into YKN inputs and build the catalog
python -X utf8 -B science/ykn/prepare.py
python -X utf8 -B -m ykn catalog build --json

# 2. Run the claim tests and record evidence
python -X utf8 -B -m pytest -q tests/test_measurement_directional_cubature.py tests/test_measurement_positive_cubature.py tests/test_aerospace_orbit_uncertainty.py science/ykn/test_orbital_reference.py science/ykn/test_sma_formal.py -p science.ykn.pytest_claims -p ykn.evidence.pytest_plugin --ykn-evidence

# 3. Audit the evidence and query the catalog
python -X utf8 -B -m ykn evidence audit --json
python -X utf8 -B -m ykn method find --operation orbit.state.moments --include-conditional --json
python -X utf8 -B science/ykn/equation_links.py uncertis.orbital_cubature_transform --audit
python -X utf8 -B -m ykn bundle uncertis.orbit.collision_question --store .science/uncertis-pilot/notes --budget 1800 --json
```

Run `prepare.py` again after any change to a register or to the decorators
in `src`. Keep the evidence directory: the audit reads its append-only
history.

## Files

The registers in this directory are the source of truth. Generated files,
the catalog and recorded evidence live under `.science/uncertis-pilot/`,
which is gitignored.

| File | Content |
|---|---|
| `contracts.json` | method contracts, keyed by method ID |
| `cases.json` | the claims the contracts require, with their test cases, scope and oracle |
| `equation_roles.json` | reviewed equation roles of definitions |
| `notes.json` | research notes for the memory query |
| `prepare.py` | renders the registers into the generated files below |
| `pytest_claims.py` | registers the existing tests with YKN's evidence recorder |
| `equation_links.py` | queries attributions, equation roles, call chains and audits |

`prepare.py` writes these files under `.science/uncertis-pilot/`:

| Generated file | Content |
|---|---|
| `contracts/*.method.json`, `claims/*.claims.json` | one sidecar per contract and per claim |
| `notes/*.md` | research notes |
| `equations.json` | equation locations |
| `attributions.json` | citations of every function definition under `src/uncertis` |
| `relationships.json` | equation roles and the call graph |
| `equation_graph.json`, `equation_graph.evidence.json` | the dependency graph and the reasons for each edge |

It also updates the tracked `docs/equation-dependencies.json`. After that
file changes, regenerate the reference pages with
`tools/generate_math_reference.py`.

## Method contracts

A contract states what a method computes, the conditions it checks, and the
claims that tests must support. `@scientific_method(id, operation=...)` in
the source attaches it to its function. The operation names the shared
task, so `ykn method find --operation` returns every method that performs
it.

`contracts.json` holds 1,787 contracts. They come from two sources:

| Source | Count | `x_review` | Status |
|---|---|---|---|
| reviewed pilot | 7 | — | conditions, claims and evidence reviewed by hand |
| model-drafted | 1,780 | `model_drafted` | `lifecycle: experimental`; reviewed only in samples |

### How the drafts were made

The candidates were the 1,841 public module-level functions that compute an
equation in the equation graph and that at least one test calls. A small
model drafted each contract from the function's source and up to eight of
its tests. The first batches saw four tests. A recorder accepted a draft only
if it passed YKN's `validate_method` and three further checks:

- each executable condition quotes a line of the function's source;
- each claim quotes an assertion line of a listed test;
- each limitation is a whole docstring sentence.

Of the 1,841 candidates, 1,780 became contracts:

| Outcome | Count |
|---|---|
| skipped: helper, or no assertion on the function's own output | 35 |
| excluded after a reported or audited defect | 16 |
| left with no claim after stricter checks | 8 |
| already covered by a pilot contract | 2 |
| **applied** | **1,780** |

Within the applied contracts, 70 claims were dropped. 45 of them had a
quoted line that was only a fragment; the other 25 were reported or
audited as overstated. Three claims were changed from
`independent_numerical_test` to `code_test`. Unverified capabilities were
removed, and so were limitations that were not whole sentences.

`contracts.json` keeps each condition's quoted source line in
`x_condition_basis`. `cases.json` keeps each claim's assertion line in
`basis`.

### How far to trust them

A quote shows where a condition or claim comes from, not that its wording is
right. A stronger model compared samples with the source and the tests:

| Sample | Good | Fixable | Wrong |
|---|---|---|---|
| calibration, first brief | 5 | 11 | 0 |
| first wave | 10 | 5 | 1 |
| later waves | 14 | 6 | 0 |

The most common fixable defect is a claim marked independent although its
reference is computed with another Uncertis function, which makes it a
consistency check. Read a drafted contract as an index into the tests. Set
`x_review` to a reviewed state only after a person has checked it.

### Limits of the encoding

The drafts labelled each claim's reference in finer terms than YKN's oracle
kinds. `cases.json` keeps that label in `x_oracle` and maps it as follows:

| `x_oracle` | YKN `oracle.kind` |
|---|---|
| `hand_derivation`, `closed_form` | `hand_derivation` |
| `independent_implementation`, `published_value` | `independent_implementation` |
| `mathematical_property`, `regression_value`, `specification` | `none` |

A claim mapped to `none` is a `code_test`. Ten drafted claims became code
tests: eight convergence studies whose tests record no refinement data, and
two claims whose reference was another Uncertis function.

Executable conditions use the pilot's `summary.constraint` checker. YKN's
main branch does not register that checker. The native `constraints` keep
only integer bounds, because hashed records cannot hold floats. A
non-integer bound such as π/2 appears only in the condition text.

## Source attribution

```powershell
python -X utf8 -B science/ykn/equation_links.py --attributions uncertis.core._checks.confidence_probability
python -X utf8 -B science/ykn/equation_links.py --attributions 'uncertis.core.batch.batch_from_pointwise.<locals>.evaluate'
```

`@source` links a definition to a work in the bibliography. `@equation`
links it to an equation in the Uncertis registry. `where` holds the
chapter, section or equation number. For a project contract, `where` can
point to the matching entry in `docs/references.md`, which links to the
governing ADRs. Local functions and overload signatures can also cite
sources in their docstrings.

`review` records how far the link between definition and source was
checked. No state tests the code:

| `review` | What was checked | What it does not show |
|---|---|---|
| `pending` | nothing yet | that the locator is right |
| `locator_checked` | the locator was found in an archived copy of the work, the passage describes what the definition does, and a quote is kept | that the code computes what the passage states |
| `equation_read` | the equation or algorithm at the locator was compared with the code, which agrees up to the conventions in the docstring | numerical correctness, or that every branch and default follows the equation |
| `mapping_reviewed` | a person reviewed the whole mapping from work to code | numerical correctness |
| `disputed` | code and passage disagree; `note` says how | — |

Numerical correctness rests on the tests, oracles and benchmarks.

Model readers can set `locator_checked` and `equation_read` only through a
checker. The checker must find the reader's quote and equation label on the
cited page of the archived text. An independent reader audits a sample of
each round.

The attribution query reports code declarations, docstring citations and
bibliography locations. Citations that reach the bibliography through an
equation appear in that equation's `source_citations`. `prepare.py` reports
definitions without a citation and IDs without a registry entry. Paired
property accessors share a qualified name, so the native scanner reports
them as `unsupported`.

## Equation roles and call chains

```powershell
python -X utf8 -B science/ykn/equation_links.py --equation EQ-INF-CI-WILSON-001
python -X utf8 -B science/ykn/equation_links.py --calls uncertis.uq.propagation.study.OutputDistribution.exceedance_interval --depth 3
```

The equation query lists the definitions linked to an equation ID with
their roles. A definition can have several roles:

| Role | Meaning |
|---|---|
| `computes` | the definition evaluates the equation |
| `uses` | it relies on the result |
| `displays` | it renders the equation |

Each role carries its basis. Reviewed roles come from `equation_roles.json`.
The others are inferred from four sources: the registry, operations in the
function body, rendering, and delegation.

- `formula_lines` marks the expressions that repeat a documented formula.
  `registry_delegate` marks a registered entry point that returns a
  helper's result.
- A registered entry point often checks inputs and leaves the arithmetic to
  helpers that cite the same equation. The index follows calls and lexical
  nesting from the entry point. A helper that does arithmetic and cites no
  other equation `computes` with basis `registry_call_tree`; its
  `registry_entry` names the entry point. The entry point itself computes
  only if no such helper does arithmetic. If no linked definition does
  arithmetic, the entry point stays unclassified.
- A function that encloses a computing local function `uses` the equation
  with basis `lexical_scope`.
- `classification: context_only` marks overload signatures and docstrings
  that describe the equation only as background, for example "No equation
  is evaluated.".
- A link with no role and no classification is still to be reviewed.

The call query walks callers and callees to the requested depth. Each edge
records the caller, the callee and the call-site lines. `resolution` says
how each call site was resolved:

| Resolution | Basis |
|---|---|
| direct | a named function, an import or a re-export |
| receiver type | an annotation or compatible assignment, followed through fields, return values and iterable items, and narrowed by `isinstance` |
| property | the individual getter, setter or deleter |
| `dataclass_post_init` | constructing a dataclass runs its own or inherited `__post_init__` |
| callback | a forwarded argument or captured parameter, with the binding parameter and the sites that supplied it |
| protocol | operators, comparisons, indexing, iteration and built-ins such as `len` on a known receiver type; reflected operators are listed as candidates |
| dispatch | literal dictionaries and observed `getattr` strings, including methods of known subclasses |

Method calls follow the C3 order of resolvable bases. External and
unresolved calls are counted in `other_call_sites`. The graph lists possible
source paths, so overrides and callbacks supplied at run time can leave gaps.

## Equation dependency graph

`equation_graph.json` follows YKN's
`schemas/revalidation_graph.schema.json`. An edge `from -> to` says that `to`
rests on `from`:

| Relation | From | To | Basis |
|---|---|---|---|
| `source` | `reference:REF-X` | `equation:EQ-Y` | the register's `Source` line names the reference |
| `registry_reference` | `equation:EQ-A` | `equation:EQ-B` | the formula, `Domain` or `Source` of EQ-B names EQ-A |
| `registry_mention` | `equation:EQ-A` | `equation:EQ-B` | only `Meaning`, `Code` or `Status` of EQ-B names EQ-A; always `certain: false` |
| `uses_result` | `equation:EQ-A` | `equation:EQ-B` | code computing EQ-B calls code computing EQ-A |
| `computes` | `equation:EQ-Y` | `implementation:<symbol>` | the definition's `computes` role |
| `calls` | `implementation:<callee>` | `implementation:<caller>` | the caller runs the callee directly or through at most three definitions that compute no equation |

The schema allows one edge per ordered pair. When both the register and the
code link a pair, the edge takes the stronger relation, `uses_result`, and
the evidence file keeps both reasons.

An edge is `certain: false` in these cases:

- it rests only on `lexical_scope` or a documented use;
- it is a `calls` edge with a callback, dispatch or protocol step;
- it is the doubtful half of a two-way pair, which the evidence file records
  as `{"relation": "doubt", "basis": ...}`:
  - `register_states_the_reverse`: a `uses_result` edge runs against the
    register's own `registry_reference`;
  - `register_names_both_ways`: two records name each other in formula,
    `Domain` or `Source`;
  - `code_links_both_ways`: the code links the pair in both directions.

A cycle of `calls` edges is recursion and stays certain. A change to an
equation therefore reaches every implementation that runs code computing it.
No node claims a complete dependency list, because derivations and
assumptions are not encoded. `ykn.experimental.graph.graph_problems`
accepts the graph.

`docs/equation-dependencies.json` summarises the equation-to-equation edges.
The math reference renders them as `Builds on` and `Used by` lines, and a
`registry_mention` as `See also`. `equation_links.py --equation` lists them
as `rests_on` and `supports`.

## Evidence and validity queries

```powershell
python -m ykn method find --operation uq.gaussian.rule --fact degree=5 --fact dimension=32 --include-conditional --include-incompatible --json
python -m ykn method questions uncertis.directional_gaussian_rule --fact line_points=5 --fact complement_degree=7 --json
python -m ykn method show uncertis.orbital_cubature_transform --fact dimension=6 --memory --json
```

Locally recorded evidence is `self_declared`. A passing record limited to a
fixture supports the matching claim only within that fixture. The
collision-validation claim is still open, so the audit reports it.

`method find` reports static suitability with placeholder claim statuses. Use
the live audit for support. In a validity result, read `validity.controls`
together with its condition and method ID. `by` selects the inclusive
integer interval that applies. A summary check can reject an input, but
analytic assumptions still need assessment. The memory query adds the
declared signature, source documentation and pinned research records with
their dependencies and attempts; `memory.missing` lists unresolved pins.

## Blind evaluation

```powershell
python -X utf8 -B science/ykn/blind_contexts.py <frozen-contexts.json>
python -X utf8 -B science/ykn/verify_memory.py <frozen-contexts.json>
python -X utf8 -B science/ykn/blind_replay.py <frozen-contexts.json> <run-directory>
```

Generate both prompt views after recording evidence. Use a fresh output
directory whenever the questions, models, prompt views or protocol change.

The questions and routes are in `blind_questions.py`. Each route retrieves
the same methods, either from the repository's declarations or from the YKN
catalog, and both arms see the relevant registers. The protocol:

1. The scoring key is generated before the candidate runs.
2. The candidate model gets one prompt, with no tools and no access to the
   key.
3. A separate grading session sees only the question, the response, an
   opaque ID and the key.

`results.json` holds paired quality and token summaries. Token counts come
from the provider and cover input, cached input and output. Session time
includes the model request and Codex startup, not repository discovery or
the catalog build.

### Three-way replay

```powershell
python -X utf8 -B science/ykn/three_way.py <previous-contexts.json> <current-contexts.json> <original-run-directory> <output-directory> --workers 8
```

Inputs are the original run directory, its frozen contexts, and a second
snapshot from the updated catalog. Use an empty output directory, or reuse
one to resume an interrupted run.

| Stage | Effect |
|---|---|
| `--stage prepare` | checks the question set, context and rubric digests, repository excerpts, candidate IDs and audits offline |
| default | generates 72 answers, then 72 individual blind reviews |
| `--stage report` | recomputes `results.json` and `paired-breakdown.json` from saved sessions, without calling a model |

Totals count cached input once and report grading separately. The
repository arm uses frozen excerpts. All three arms use the same known
regression questions, so a study of generalisation needs a new holdout
set.

## Tests

The regression tests of the call graph, the role index and the equation
graph build small source trees. They run without YKN or Uncertis on
`PYTHONPATH`. Without YKN, the check against
`ykn.experimental.graph.graph_problems` is skipped:

```powershell
python -X utf8 -B -m pytest -q science/ykn/test_relationships.py science/ykn/test_equation_graph.py
```

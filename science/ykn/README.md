# YKN integration

This directory connects Uncertis to YKN. It turns the Uncertis registers into
YKN inputs: method contracts, claims, citations, equation roles and an
equation dependency graph. It also records test results as YKN evidence and
runs blind evaluations of the catalog.

YKN is needed only for the development commands below. The library itself
does not import it.

## Setup

- Python 3.12, run from the Uncertis checkout.
- YKN revision `b19c44a47b2f1d49196a88f35f77980b3e53ba6d`, without patches. The
  blind evaluation below was run with an older, patched revision and was not
  repeated.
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
python -X utf8 -B -m ykn check --offline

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
| `trust.py` | grades how far an equation is supported, and what it rests on |
| `review_stamps.json` | one review stamp per contract |
| `review_queue.py` | lists what needs a review and records stamps |
| `reading_queue.py` | ranks the cited works by what reading them would settle |

`prepare.py` writes these files under `.science/uncertis-pilot/`:

| Generated file | Content |
|---|---|
| `contracts/*.method.json`, `claims/*.claims.json` | one sidecar per contract and per claim |
| `references.json` | the bibliography as YKN references, from `literature/manifest.json` |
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

`contracts.json` holds 3,955 contracts and `cases.json` the 9,247 claims they
require:

| Source | Contracts | `x_review` | Reviewed by |
|---|---|---|---|
| pilot | 7 | — | a person: conditions, claims and evidence |
| drafted | 3,948 | `model_reviewed` | a second model, against the source and the tests |

Every drafted contract has `lifecycle: experimental`. Of the claims, 4,321
are `independent_numerical_test`, 4,899 `code_test`, 4
`convergence_study` and 23 `formal_proof`. The audit does not count a passing Lean test until
a person has confirmed that the theorem says what the claim says; none of the 23 has that yet.

### How the drafts were made

Each round drafted contracts with a small model and then reviewed every
draft with a stronger one:

| Round | Candidates | Drafted | Confirmed | Corrected | Withdrawn |
|---|---|---|---|---|---|
| 1 | 1,841 | 1,780 | 1,576 | 202 | 2 |
| 2 and 3 | 2,415 | 2,140 | 1,940 | 198 | 2 |

The first round took the public module-level functions that compute an
equation in the equation graph and that a test calls. The later rounds took
the remaining public functions with tests. They put methods that compute an
equation first, and skipped plotting, formatting and file-writing helpers.

The drafting model read a function's source and its direct tests. A draft
entered the register only if it passed YKN's `validate_method` and these
checks:

- each executable condition quotes one line of the function's source;
- each claim quotes an assertion line of a cited test, with the numbers
  copied from that test;
- each limitation is a whole docstring sentence;
- each constraint bound is an integer, because YKN refuses floats in hashed
  records. A decimal bound is scaled to integer coefficients, so `p < 0.5`
  becomes `2p < 1`. An irrational bound such as π/2 stays only in the
  condition text;
- in rounds 2 and 3, an operation name does not repeat the function's own
  name.

`contracts.json` keeps each condition's quoted line in
`x_condition_basis`. `cases.json` keeps each claim's assertion line in
`basis`.

### How they were reviewed

The reviewing model read the function body and every cited test, and in the
last round also the assertion helpers those tests use. A recorder took one
verdict per contract and one per claim, condition and limitation, each with
the line it rests on:

| Verdict | Effect |
|---|---|
| keep | unchanged |
| `to_code_test` | an independent claim becomes a `code_test`; the old label stays in `x_oracle` |
| drop | the claim, condition or limitation is removed |
| wrong | the contract is withdrawn and its `@scientific_method` decorator removed |

Across the three rounds the reviews changed:

| Change | Count | Typical reason |
|---|---|---|
| claims moved to `code_test` | 246 | the reference was computed with another Uncertis function the method also calls, or from the method's own output |
| claims dropped | 121 | the proposition named a wider fixture, a different tolerance or a different function than the assertion checks |
| contracts withdrawn | 4 | the only claim did not hold, or its test called another function |

Two contracts that a reviewer called wrong only because every claim was
worded too broadly were kept instead. Their propositions were rewritten to
match the assertions. Summaries that reviewers found loose were rewritten
from the source.

### How far to trust them

A model-reviewed contract was drafted by one model and read by a second
against the code and the tests. No person has reviewed it. Read it as an
index into the tests:

- a condition shows a line where the function checks its input, not that
  the check is complete;
- a claim shows an assertion that supports it, not that the test is strong;
- a `code_test` claim checks consistency within Uncertis, not correctness
  against an outside reference.

Keep `x_review` at `model_reviewed` until a person has checked the
contract.

### Review queue

```powershell
python -X utf8 -B science/ykn/review_queue.py
python -X utf8 -B science/ykn/review_queue.py --json
python -X utf8 -B science/ykn/review_queue.py --stamp <method-id> ... --round <name>
python -X utf8 -B science/ykn/review_queue.py --accept-unflagged --round <name>
```

A review is never repeated on what it already covered. `review_stamps.json`
records each review as a stamp: the reviewer (`person`, `model` or the risk
rule), the round, the git revision and a fingerprint of what the reviewer
read. The fingerprint has one digest each for the function's source, the
summary with the limitations, the conditions, and every claim's wording and
tests. Each digest is taken over the syntax tree. Layout, comments and
citation decorators such as `@source(review=...)` therefore leave it
unchanged. The digest does not use `ast.dump`, whose text depends on the
Python version; stamps made on 3.12 hold on 3.11 and 3.13 (ADR-0614).

The queue lists a contract only for what is new since its stamp:

| Reason | What the reviewer reads |
|---|---|
| `not_reviewed` | the risky claims |
| `source_changed` | the summary and the risky claims |
| `summary_changed` | the summary |
| `conditions_changed` | nothing; the basis checks cover conditions |
| `claims_changed` | each claim that is new, reworded or whose test changed |

Within a queued contract only risky claims go to a reviewer. The rule
`risk-v1` was measured on the three review rounds above (3,920 contracts,
9,231 claims, 378 claims changed by a reviewer). It flags a claim for one
of three reasons:

| Flag | Claim | Changed when flagged | Changed otherwise |
|---|---|---|---|
| `external_reference` | an independent test against an external implementation or a published value | 12.1% and 8.3% | — |
| `shared_code_reference` | an independent test whose body calls other Uncertis code | 7.3% | 2.6% |
| `quantifier` | the proposition says each, every, all or any | 6.6% | 3.7% |

The flags mark 44% of the claims and held 78% of the changes. Unflagged
claims changed in 1.6% of cases. They are accepted without a model review,
and their stamp names the rule as reviewer. Conditions changed in 0.4% of
cases and are not sent to a reviewer.

The register was seeded from history. Each contract is stamped as of the
commit that applied its review. The pilot is stamped as of `6ddbe96d`, the
last commit before drafting began. On this seed the queue is empty.

A new contract enters the register with a stamp, which
`tests/test_ykn_contracts.py` requires. After a review round, stamp the
reviewed contracts. Then accept the queued contracts that have no risky
claim with `--accept-unflagged`.

### Checks that keep them tied to the code

`tests/test_ykn_contracts.py` fails when the code and a contract drift
apart:

- every contract's symbol exists and declares that method ID;
- every quoted condition line is still in its function;
- every claim's tests exist and one of them contains its quoted assertion;
- every required claim has cases;
- every claim's oracle is one of YKN's kinds, and an independent test has
  one;
- every contract has a review stamp, and every stamp a contract.

`prepare.py` removes method and claim inputs that no register entry
produces, so a withdrawn contract or a dropped claim leaves no stale input.
The catalog build refuses a summary over 200 characters and a float bound.

### Trust query

```powershell
python -X utf8 -B science/ykn/trust.py EQ-INF-CI-WILSON-001 --depth 3 --summary
```

The query grades one equation on two independent scales:

| Scale | Levels, weakest first | Read from |
|---|---|---|
| source | `none`, `pending`, `locator_checked`, `equation_read`, `mapping_reviewed` | the `review` state of the implementations' `@source` declarations |
| tests | `none`, `code_test`, `independent`, `independent_passing` | the contracts of the implementations, their claims and the recorded evidence |

It then follows the equation dependency graph upstream. The report names
the weakest equation that the subject certainly rests on. Uncertain edges
are listed apart and do not lower the grade. Grades are ordinal summaries
of recorded facts, not probabilities, and each grade lists the records
behind it. The `tests` grade reads the evidence recorded locally, so run
the claim tests first.

### Reading queue

```powershell
python -X utf8 -B science/ykn/reading_queue.py --limit 20
python -X utf8 -B science/ykn/reading_queue.py --readable
python -X utf8 -B science/ykn/reading_queue.py --json
```

`trust.py` grades one equation; this query ranks the works that would settle
the most. An equation waits for a work while its best source link is `none` or
`pending`. `reach` counts the waiting equations of a work and every equation
that certainly rests on one of them. `--readable` keeps the works with a known
open or archived copy. On 22 December 2026, 2,627 of 3,499 equations waited,
and 569 of them name no external work.

The rank says where reading pays, not what the reading will find. Only a
checked locator or equation changes `review`.

### Limits of the encoding

The drafts labelled each claim's reference in finer terms than YKN's oracle
kinds. `cases.json` keeps that label in `x_oracle` and maps it as follows:

| `x_oracle` | YKN `oracle.kind` |
|---|---|
| `hand_derivation`, `closed_form` | `hand_derivation` |
| `independent_implementation`, `published_value` | `independent_implementation` |
| `mathematical_property`, `regression_value`, `specification` | `none` |

A claim mapped to `none` is a `code_test`. A convergence study whose test
records no refinement data is also a `code_test`.

Executable conditions use the pilot's `summary.constraint` checker. YKN's
main branch does not register that checker.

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

A docstring is what `help()` shows, so its locator has to agree with the one
that was looked up. `test_attributions.py` fails when a docstring names a part
of a work that no checked `@source` of the same function names (ADR-0614).
Correct whichever of the two is wrong: a checked declaration can carry a wrong
label too.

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

### Bibliography in YKN

`prepare.py` turns every entry of `docs/references.md` into a YKN reference and
every `@source` of a method into a citation of its contract. `ykn check
--offline` then finds a missing work, a repeated DOI and a link without a
locator. An entry without a title of its own, such as a source file, keeps its
description as the title.

```powershell
python -X utf8 -B -m ykn export --format bibtex --all-references --output <new directory>
```

After editing an entry, run `python tools/literature.py resolve --only <key>`.
`tests/test_literature_archive.py` fails while the manifest is out of step.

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

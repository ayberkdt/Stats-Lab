# Uncertis YKN pilot

Run these commands from the Uncertis checkout using Python 3.12. Use YKN
revision `6c53daa7a50185def7aa41f9a5f274db0b68d3cb` with the equation catalog,
evidence dependency and memory patches. Put that checkout, Uncertis and its `src`
directory on `PYTHONPATH`. YKN is needed only for the following development
commands.

```powershell
$env:PYTHONPATH = "<YKN checkout>/src;src;."
python -X utf8 -B science/ykn/prepare.py
python -X utf8 -B -m ykn catalog build --json
python -X utf8 -B -m ykn method find --operation orbit.state.moments --include-conditional --json
python -X utf8 -B science/ykn/equation_links.py uncertis.orbital_cubature_transform
python -X utf8 -B -m pytest -q tests/test_measurement_directional_cubature.py tests/test_measurement_positive_cubature.py tests/test_aerospace_orbit_uncertainty.py science/ykn/test_orbital_reference.py science/ykn/test_sma_formal.py -p science.ykn.pytest_claims -p ykn.evidence.pytest_plugin --ykn-evidence
python -X utf8 -B -m ykn evidence audit --json
python -X utf8 -B science/ykn/equation_links.py uncertis.orbital_cubature_transform --audit
python -X utf8 -B -m ykn bundle uncertis.orbit.collision_question --store .science/uncertis-pilot/notes --budget 1800 --json
```

Use the Lean toolchain and mathlib packages required by
`test_sma_formal.py`, with `lean` and `git` on `PATH` and `MATHLIB_PACKAGES`
pointing to the built package directory. Retain the evidence
directory to audit the append-only history. In the development policy,
locally recorded evidence has self-declared trust. A scope-limited passing
record supports the matching claim within its registered fixture. The
collision-validation claim remains open and causes an audit finding.

`prepare.py` renders the current contracts, claims, notes and equation
locations from existing Uncertis registers. It also indexes citations for
every explicit function definition under `src/uncertis`, including methods,
local functions, overload signatures and property accessors. `pytest_claims.py`
registers the existing tests with YKN's recorder. `equation_links.py` joins an exact
method ID or Python qualified symbol in the native catalog to the canonical
equation registry and reports declarations and docstring mentions
separately. Use `--audit` to join current evidence and condition bounds to
the same catalog revision. Static `method find` reports candidate suitability
and uses placeholder claim statuses. Consult the live audit for support.

## Function attribution

```powershell
python -X utf8 -B science/ykn/prepare.py
python -X utf8 -B science/ykn/equation_links.py --attributions uncertis.core._checks.confidence_probability
python -X utf8 -B science/ykn/equation_links.py --attributions 'uncertis.core.batch.batch_from_pointwise.<locals>.evaluate'
```

Use `@source` for a bibliographic link and `@equation` for an equation in the
Uncertis registry. Copy recorded chapters, sections and equation numbers into
`where`. A copied locator keeps `review="pending"` until it is checked against
the referenced work. For project contracts, `where` can point to the matching
entry in `docs/references.md`, which links to the governing ADRs.

The attribution query reports code declarations, documented citations and
bibliography locations. Citations that reach the bibliography through an equation
appear in that equation's `source_citations`. Local functions and overload
signatures can cite their sources in docstrings. The pilot's native scanner
reports paired property accessors as `unsupported` because they share a
qualified name. The generated attribution index retains each definition's source
line and role. `prepare.py` reports definitions without a citation and IDs
without a registry entry.

## Equation roles and call chains

```powershell
python -X utf8 -B science/ykn/prepare.py
python -X utf8 -B science/ykn/equation_links.py --equation EQ-INF-CI-WILSON-001
python -X utf8 -B science/ykn/equation_links.py --calls uncertis.uq.propagation.study.OutputDistribution.exceedance_interval --depth 3
```

The equation query finds definitions by canonical equation ID and includes their
`computes`, `uses`, or `displays` roles. A definition can have several roles.
`equation_roles.json` holds reviewed assignments. The generated index also records
roles inferred from the equation registry, operations in the function body,
rendering and delegation. Each role includes its basis. A role inferred through
a call can point to the next definition in the chain through `via`.
When a function repeats its documented formula, `formula_lines` identifies the
matching expressions. A registered implementation that returns the result of
a formula in a helper can identify that helper's arithmetic lines and the
delegating definition through `registry_delegate`.
`classification: context_only` identifies overload signatures and docstrings
that explicitly describe the equation as background. A link with an empty role
list and no classification awaits review. The bibliographic review status is
recorded independently.

The call query walks callers and callees to the requested depth. Edges carry
the caller, the callee and the call-site lines. The source scan follows named
functions, imports and re-exports, statically identified receivers and
unambiguous single-base inheritance. The `resolution` field identifies the
call-site lines resolved by name, receiver type, literal `getattr`, callable
alias, callable instance, property access or callback argument. Property edges
identify the individual getter, setter or deleter. Receiver inference follows
annotations and compatible assignments through fields, return values and
iterable items. It can also narrow a local receiver inside a matching
`isinstance` branch.
Callback edges follow forwarded arguments and captured parameters. They
identify the binding parameter and the internal call sites that supplied or
forwarded the callback. External calls and unresolved targets contribute to
`other_call_sites`. The graph describes possible source paths. Runtime
overrides and callbacks supplied at execution time can leave gaps.

Implicit protocol edges cover arithmetic and comparisons, indexing, iteration,
and built-ins such as `len` and `abs` when a concrete receiver type is known.
Reflected operator edges identify candidates when Python can try the
right-hand operand's method.

## Querying validity and research

```powershell
python -m ykn method find --operation uq.gaussian.rule --fact degree=5 --fact dimension=32 --include-conditional --include-incompatible --json
python -m ykn method questions uncertis.directional_gaussian_rule --fact line_points=5 --fact complement_degree=7 --json
python -m ykn method show uncertis.orbital_cubature_transform --fact dimension=6 --memory --json
```

Read `validity.controls` with the corresponding condition and method ID.
The `by` field selects the relevant inclusive integer interval. A summary
check can reject an input. The analytical model assumptions still require
assessment. The memory query includes the declared signature and source
documentation plus the pinned research records, their dependencies and
attempts at the same revisions. Inspect `memory.missing` for unresolved pins.

## Paired blind evaluation

Generate both prompt views after recording evidence. Use separate fresh output
directories when changing the questions, models, prompt views or protocol.

```powershell
python -X utf8 -B science/ykn/blind_contexts.py <frozen-contexts.json>
python -X utf8 -B science/ykn/verify_memory.py <frozen-contexts.json>
python -X utf8 -B science/ykn/blind_replay.py <frozen-contexts.json> <run-directory>
```

The questions and routes are in `blind_questions.py`. Each route retrieves
the same methods from original repository declarations or from the native YKN
catalog. Relevant registers are available in each arm. The candidate model
receives one prompt, can use no tools and cannot access the scoring key. The
key is generated before the candidate runs. A separate grading session sees
only question, response, opaque ID and key. The provider supplies input,
cached input and output token counts. `results.json` contains paired quality
and token summaries. Session time includes the model request and Codex
startup. Repository discovery and catalog build time are outside the session.

### Three-way replay

Keep the original run directory, its frozen contexts and a second snapshot
from the updated catalog. Use an empty output directory for a fresh trial.

```powershell
python -X utf8 -B science/ykn/three_way.py <previous-contexts.json> <current-contexts.json> <original-run-directory> <output-directory> --workers 8
```

Append `--stage prepare` to check the original question set, context and
rubric digests, repository excerpts, candidate IDs and audits offline.
The default run generates 72 answers before starting 72 individual blind
reviews. Reuse the same output directory to resume an interrupted run.
Append `--stage report` to recompute `results.json` and
`paired-breakdown.json` from saved sessions without calling a model.
The totals count cached input once and report grading separately. The
repository arm supplies frozen excerpts. All three arms use the same
known regression questions, so use a new holdout to study generalization.

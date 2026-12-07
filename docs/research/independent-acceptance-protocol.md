# Independent acceptance: protocol for a second evaluation round

This document fixes how an independent evaluation of the library is to be
prepared, run and reported. It is a protocol, not a result. No round has
been run under it; until one has, the library has no evidence of this kind
beyond the first external round recorded in
`numerical-assurance-progress.md`.

## What the existing evidence is, and is not

- The findings of the first round, the certified NIST values and every
  public data set are now regression knowledge. A case that anyone who
  worked on the code could have seen is not an unseen case, and agreement
  with it is not blind evidence. They stay in the regression suite.
- A public data set cannot support a blind claim, whoever runs it. Whether
  the code was shaped by knowledge of a public reference cannot be ruled
  out, so no statement here depends on it.
- A pass on the repository's own tests shows that the code does what its
  authors checked. Independent acceptance asks whether it does what a
  separate party specifies, on cases the authors did not choose.

## Roles

Four roles, held by different parties where the claim is to be strong:

| Role | Does | Must not |
|---|---|---|
| Maintainer | States scope, supported inputs and status semantics; freezes the candidate | See hidden cases or reference outputs before scoring |
| Oracle author | Produces reference outputs by a method independent of the library | Import the library; tune a reference after seeing a candidate output |
| Evaluator | Runs the frozen candidate in the sandbox and scores with the frozen scorer | Change scorer, baseline or tolerance after the first result |
| Reviewer | Signs completeness of the evidence, the mathematics, scope and limitations | Have written the code under review |

If one party holds two roles, the report says so and the claim is weakened
accordingly.

## Before the freeze

The maintainer and the evaluator agree, in writing and before any final
run:

1. the task, the input domain and the input and output schema;
2. the status semantics: `PASS`, `FAIL`, `VALID_REFUSAL`, `UNSUPPORTED`,
   `INCONCLUSIVE`, `INFRA_ERROR`, `NOT_RUN`, `SKIP`, and which of them
   count against a requirement;
3. the baselines, their versions and settings;
4. the metric and the tolerance per output, with the reason for each
   tolerance stated independently of any observed result;
5. the independent unit of the comparison (a problem, a specimen, a run)
   and the number of units, with the planning calculation where an
   inferential claim is intended;
6. the resource budget per case and the rule for a case that exceeds it;
7. the failure rule: what a single silent wrong answer means for the
   round;
8. the split between development and final data, and the replays that are
   admissible.

The input schema is exercised once against the frozen candidate with a
dummy case that is not part of the final set. The scorer and the baseline
code are frozen, with digests, before the final cases are run. A baseline
added or changed after results are known is reported as post hoc and
carries no weight in the outcome.

## Two tracks

**A. Numerical acceptance.** Freshly generated matrices, nonlinear models,
differential equations with manufactured solutions, probability tails and
exact fixtures, inside the documented input domain. Seeds and reference
outputs are hidden from the maintainer; case names give nothing away. The
reference carries a grade (exact, high-precision with a convergence check,
published, parity) and an uncertainty. The candidate is compared at matched
precision and, separately, at matched accuracy and cost. A refusal with a
correct reason is a `VALID_REFUSAL`, not a pass of the solve requirement.

**B. Physical validation.** Only after track A. Independent specimens,
structures or runs with known provenance. Data processing, scaling,
calibration split, model and baseline are frozen first; nothing is
normalised with the held-out units. The outputs scored are the stated
decision quantities and their uncertainty. Cases outside the calibrated
regime are included, and an honest refusal there is scored by a rule fixed
in advance. With one independent unit the result is a case study, and is
reported as one.

Evidence from one track does not transfer to the other: accuracy on known
families says nothing about an unseen family, and a good interval score
does not show a calibrated interval.

## Sandbox and one-shot scoring

- Code and inputs are read-only; only the prediction directory is
  writable; no network; no notes carried in from development; no path from
  final data back to development.
- The image digest, the commands, the environment and the outputs are
  logged.
- The evaluator scores once, with the immutable reference and the rules
  fixed above.
- A replay is permitted only for a mechanical failure of the
  infrastructure of a kind listed in advance, and only before any result
  of that case has been seen. Every replay is reported.

## Reporting

- The round passes only on the outcomes agreed in advance.
- Every failure, refusal, skipped case, invalid reference and deviation
  from this protocol is published.
- Raw predictions and scores are kept; where data are private, a digest
  and the access conditions are published in their place.
- One row per case with: case identifier, requirement, scope, reference
  grade, severity, baseline, candidate, metric, tolerance, status, seed,
  data digest, code digest, environment digest, cost, evidence path,
  reviewer. Every required row ends in a terminal status; `NOT_RUN`,
  `INFRA_ERROR` and `BLOCKED` are never read as a pass.
- The reviewer signs the completeness of the evidence, the mathematics,
  the scope and the limitations.

## Status

| Item | State |
|---|---|
| Protocol | written (this document) |
| Hidden numerical cases and references by a separate oracle author | not produced |
| Frozen scorer and baselines for a second round | not produced |
| Independent evaluator and reviewer | not appointed |
| Second round | not run |

The release gate of the assurance programme asks for independent
acceptance. It is open, and stays open until the rows above are filled by
parties other than the maintainer.

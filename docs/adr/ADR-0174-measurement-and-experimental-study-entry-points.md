# ADR-0174: Measurement-study and experimental-study entry points

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

`ExperimentCampaign` (ADR-0161) is the one orchestration interface of the
measurement workflow: feasibility, protocol, plan, data, quality review,
calibration, inference, validation, conformity, decision and next plan, each
a method, each appending one hash-chained event. Work package 16 names two
workflows that sit on it: a measurement study, where the levels are given and
there is no design stage, and a designed experiment, where a design is
checked and then issued with a randomized run order. ADR-0161 recorded them as
open entry points. A reader who wants only a measurement study should not
have to know that the campaign plan stage randomizes by default, and a reader
who wants a designed experiment should see the design and the randomization as
two steps.

## Decision

1. **New module `workflow.studies` (layer 7)** with `MeasurementStudy`,
   `ExperimentalStudy` and the value type `ExperimentalDesign`. Both studies
   hold one `ExperimentCampaign` (property `campaign`) and delegate every
   stage to it: `assess_feasibility`, `register_protocol`, `ingest`,
   `review_quality`, `calibrate`, `infer`, `validate`, `assess_conformity`,
   `record_decision`, `close`, `to_json`, `to_markdown`, `export_record`,
   `export_report` and `from_json`. They add no formula and no stored state:
   the record of a study is the campaign record, byte for byte, and a study
   resumes from JSON with the integrity checks of the campaign.
2. **`MeasurementStudy.sequence`** issues the given levels in the order
   given (`randomize=False`). It exposes no design or randomization stage.
   The campaign still flags a sequence that follows the level as confounded
   with time, and the flag stays in the record.
3. **`ExperimentalStudy.design`** checks levels, replicate counts, the
   approved range, the run limit and the remaining cost budget and returns an
   `ExperimentalDesign` without appending an event. **`randomize`** issues the
   checked design with the randomized run order of the child seed of the plan
   and writes the design summary into the plan label. The campaign state
   machine is unchanged.
4. Both classes are exported from `probstat.workflow`.

## Consequences

- Two entry points name the two kinds of work without a second state machine.
  The design stage lets a caller compare candidates before one is registered;
  a search over designs (`issue_plan` takes levels given by the caller) is
  still open, as are the Bayesian inference path of the campaign and
  laboratory 5 and the applications of part H.
- A design checked by `design` is not part of the record until `randomize`
  issues it; after `from_json` the design value is gone and the plan, with
  its label, is the record of it.
- A facade method is needed for every stage the campaign adds: `reclassify`,
  `charge`, `propose_next`, `fail`, `retry`, `abort` and `amend_protocol` are
  reachable through `campaign` and are not wrapped.

## Verification evidence

`tests/test_workflow_studies.py` (17 tests, synthetic bench data from the line
`y = 0.25 + 1.5 x`): each study runs from feasibility to a recorded decision
and the OLS slope is within 4 standard errors of 1.5; the measurement study
lists the runs 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 2.5, 2.5, 2.5 in the stated
order and reports "not randomized"; the experimental study counts 12 + 3 = 15
runs at a planned cost of 1.5 against a budget of 10, appends no event in
`design` and one plan in `randomize`, and uses the child seed of the plan; the
JSON of a resumed study equals the saved one and the study can be closed
after resuming; the study record loads as a plain campaign with the same JSON;
a changed seed is refused as an integrity error; repeated levels, an
out-of-range level, too many runs and a cost above the budget are refused;
a stage out of order is refused.

References: [REF-JCGM-100-2008], [REF-MONTGOMERY-2017],
[REF-PROBSTAT-REPORTING].

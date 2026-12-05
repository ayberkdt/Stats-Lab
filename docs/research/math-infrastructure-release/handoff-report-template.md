# Handoff report template

Fill every section. A planned item that was not done is listed under 'Not done', never dropped. Implemented
and verified are separate sections: a document is not a verification. If a test could not be run, say which
and why under 'Implemented, not verified'. Sources are cited only where they were read; a classical result that was not
read is labelled so. Measured data are copied from the output of a command named in section 5, never typed
from memory.

## 1. Commits

| Commit | Subject | Branch or base |
|---|---|---|
| `<hash>` | `<subject>` | `<base>` |

## 2. Files

| Path | Created or changed | Purpose |
|---|---|---|
| `<path>` | `<created|changed>` | `<purpose>` |

## 3. Public APIs

| Name | Module | Stability label | Equation or ADR |
|---|---|---|---|
| `<name>` | `<module>` | `<label>` | `<id>` |

## 4. Equations and ADRs

List each equation record and ADR added or changed, and say for each formula whether it is derived here,
read in a source, or classical and not read.

## 5. Tests and commands

| Command | Exit status | Result | Environment |
|---|---|---|---|
| `<command>` | `<code>` | `<passed/failed/skipped counts>` | `<python version, platform>` |

## 6. Measured data

Wall time, memory, iteration and evaluation counts, including failure cases and resource caps. Name the
command that produced each number.

## 7. Implemented and verified

Items whose tests exist, run in the default run, and check values from an independent route.

## 8. Implemented, not verified

Items that exist in code but whose verification is partial or was not run.

## 9. Not done

Planned items not done, one line each with the reason.

## 10. Limitations and deferred queue

Limits of what was built and the ordered list of what remains.

## 11. Assumptions and decisions

Choices made where the specification was silent or wrong, with the reason.

## 12. Release gates

Copy the lines of `release-checklist.md` and fill the Result column: `exit <status>` with a short summary, or
`not run` with the reason. A gate with a line that was not run is not passed; say so under the table.

## 13. Fixture matrix MI-01 to MI-58

Status is one of `pass`, `fail`, `skip`, `not implemented`, or `partial` (the fixture runs, but at a
smaller size or with a narrower scope than stated; say which in the Test cell). The oracle is the independent route (exact
rational arithmetic, closed form, enumeration, independent algorithm). The ids are those of the fixture table
of `docs/research/math-infrastructure-progress.md`.

| Fixture | Status | Oracle | Test |
|---|---|---|---|
| MI-01 | | | |
| MI-02 | | | |
| MI-03 | | | |
| MI-04 | | | |
| MI-05 | | | |
| MI-06 | | | |
| MI-07 | | | |
| MI-08 | | | |
| MI-09 | | | |
| MI-10 | | | |
| MI-11 | | | |
| MI-12 | | | |
| MI-13 | | | |
| MI-14 | | | |
| MI-15 | | | |
| MI-16 | | | |
| MI-17 | | | |
| MI-18 | | | |
| MI-19 | | | |
| MI-20 | | | |
| MI-21 | | | |
| MI-22 | | | |
| MI-23 | | | |
| MI-24 | | | |
| MI-25 | | | |
| MI-26 | | | |
| MI-27 | | | |
| MI-28 | | | |
| MI-29 | | | |
| MI-30 | | | |
| MI-31 | | | |
| MI-32 | | | |
| MI-33 | | | |
| MI-34 | | | |
| MI-35 | | | |
| MI-36 | | | |
| MI-37 | | | |
| MI-38 | | | |
| MI-39 | | | |
| MI-40 | | | |
| MI-41 | | | |
| MI-42 | | | |
| MI-43 | | | |
| MI-44 | | | |
| MI-45 | | | |
| MI-46 | | | |
| MI-47 | | | |
| MI-48 | | | |
| MI-49 | | | |
| MI-50 | | | |
| MI-51 | | | |
| MI-52 | | | |
| MI-53 | | | |
| MI-54 | | | |
| MI-55 | | | |
| MI-56 | | | |
| MI-57 | | | |
| MI-58 | | | |

# Independent audit

A second reader tried to refute the claims of this folder on 21 December 2026. It wrote its own code for the
orbit, the filter, the recursion and the flights, and did not change the repository. Its notes and scripts are in
[second_reader/](second_reader/): `NOTES.md` is the running record, the `.py.txt` files are its scripts. They read
intermediate files made from the programs of `benchmarks/`, which are not kept, so they are records and not
reproducible programs. The reader was a model, not a specialist in control.

## Findings and what was done

| # | Finding | Weight | Done |
| --- | --- | --- | --- |
| 1 | The floors with a smallest impulse limit the part of the impulse along the growing mode. The engine of the comparison limits the size of the vector. A tilted impulse of the smallest size moves the growing coordinate by any smaller amount, so the floors at 10 and 30 mm/s were no floors for the spacecraft: the reader's own recursion gave 1.1006 and 1.956 m/s per year on the L2 halo, below the published floors 1.104 and 2.046 | Major | Corrected. The recursion and the check now allow tilted impulses (`tilt` in `station_keeping_periodic_impulses.py`); all cases were run again. On the L2 halo with daily chances the program now gives a floor of 1.0998 and 1.9446, the reader's recursion 1.1006 and 1.956. Up to 3 mm/s nothing changes by more than 0.01 %. A test checks that the old floor is above the new cost |
| 2 | FULL_STATE_FUEL_ACCURACY_FRONTIER.md did not match the L2 record, and contained the word PLACEHOLDER | Major | The record was extended by further prices while the reader worked. The document was generated again from the final records |
| 3 | NRHO_FAMILY_ANALYSIS.md called the distance of the linear quadratic rule from the scalar floor the price of accuracy | Major | Rewritten: the price of 1 km on the halo is 0.1 to 0.2 m/s per year; for the near-rectilinear orbits there is no floor with accuracy |
| 4 | EPHEMERIS_VALIDATION.md: "less fuel" rested on one standard error without paired differences, and four settings were flown | Major | Rewritten: lower fuel is not shown; the four settings are a choice among four |
| 5 | FAIR_BASELINE_COMPARISON.md: at 10 mm/s the LQ rule drops commands below the smallest impulse instead of adding them up; several reached errors differed from the wanted ones by up to 12 % without a mark | Major | Both stated. Every reached error more than 5 % off is now in brackets. An LQ rule that adds up small commands was not built |
| 6 | The weak floor on the L1 halo, 95 h and 10 mm/s, had an unknown cause: the check compared the value before a correction with the same function after it, which allows two corrections at one fix | Minor | Corrected in the program and in Lean (`floor_with_cost` with `F` before and `G` after). The floor went from 2.10 to 3.54 against 3.53 flown before the tilted impulses; no other floor fell (compared with both earlier records) |
| 7 | The check trusted the slope of `F` beyond the grid: doubling it went unnoticed | Minor | The check now refuses slopes that its argument beyond the grid does not cover |
| 8 | The verified number 0.746938 is for 355 fixes of 1.0022 h with a fixed velocity change per fix. The other studies use 356 steps of 0.9994 h with the variance scaled by the step | Minor | Stated in VERIFIED_ORBIT_CERTIFICATION.md. The reader found 0.7473, 0.7478 and 0.7474 in floating point for the three variants |
| 9 | INDEPENDENT_REPRODUCIBILITY_AUDIT.md was cited and missing; program and record were out of step; nothing was committed | Minor | This document; all records were made again by the committed programs |
| 10 | "More than a factor of two" for the spread of the trigger near the Moon held at 10 mm/s only | Minor | Now the range over the impulses |
| 11 | Theorem 5 on errors of the engine needs a convex `F`, which a smallest impulse destroys. So no floor is shown for rules with errors of the engine and a smallest impulse | Minor | Stated in PERIODIC_IMPULSE_CONTROL.md |
| 12 | The dual floor is statistical, and the proofs in continuous time have not been read by a specialist | Known | Unchanged; part of Gates A and C |

## What the reader could not refute

- **The L2 halo.** Its own integration gives the multiplier 1194.3635162629 against 1194.36351613069, closure 3e-11. Its filter
  agrees with the repository to 8e-10 in the variances and 2e-10 in the effects.
- **Hourly least fuel.** Its own recursion on 401 to 1201 points gives 0.7477 to 0.7478, inside the verified enclosure 0.7469 to 0.7493.
- **The LQ flight.** 1.2461 ± 0.0010 m/s per year at 0.9928 km against the record's 1.2486 ± 0.0013 at 0.9934 km.
- **The check on the whole line** (L2 halo, 10 mm/s, along the mode): a dense quadrature at 40 fixes never fell below the program's rate, and a
  scan of all pairs of states found no excess above the one the program had subtracted.
- **Flights against the floors.** 20000 ships of its own: L1 1.3303 ± 0.0005 against the floor 1.3283, L2 0.8566 ± 0.0004 against 0.8549. Fifteen
  threshold rules of its own all cost more than the floor. The LQ rule at four weights lies 0.2 to 0.57 above the dual floor.
- **The dual floor.** The velocity part stays below `√0.999` on every path, the conditional mean of the added term is zero, and the indices agree with
  the Lean hypotheses.
- **The verified orbit.** Floating point only proposes, the balls decide. The bound of the derivative of the effect, the cell bound and the tail are
  right; the floor is rounded down and the ceiling up.
- **Numbers against records.** All 204 cells of the fair comparison, all 28 paired differences with their quantile intervals, the impulse
  tables, the epochs of the ephemeris study, the convergence table and the least floor of the family agree with the records.

## Not checked by the reader

The Lean files (checked separately with `formal/check.sh`), the execution of the ball arithmetic (python-flint was not installed for it),
the trained floors and rules, the look ahead and trained rules inside, the L1 and near-Moon cases with code of its own, the ephemeris model,
the proofs in continuous time, and the literature.

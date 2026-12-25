# Readiness for a submission to JGCD

State of 21 December 2026, branch `codex/jgcd-publication`, ADR-0612. This replaces
[JGCD_READINESS_REPORT.md](JGCD_READINESS_REPORT.md).

**The work is not ready for submission.** One reason cannot be removed by more computing: no specialist has read the
proofs. The two closed papers were read on 22 December 2026 and contain no earlier floor.

## Gates

| Gate | Status | What is shown | What is missing |
| --- | --- | --- | --- |
| A Literature and mathematics | **Partially passed** | 14 results classified ([FINAL_NOVELTY_AUDIT.md](FINAL_NOVELTY_AUDIT.md)); proofs reviewed, two wrong signs and one gap corrected ([RIGOROUS_THEOREM_REVIEW.md](RIGOROUS_THEOREM_REVIEW.md)); the stochastic argument for corrections after fixes is in Lean | Weerasinghe 2002 is unread. No specialist in singular control has read the proofs in continuous time |
| B Certification from the equations of motion on | **Passed** for the one orbit asked for, and for seven more of the family | L2 halo, least fuel of the growing mode in [0.746938, 0.749340] m/s per year, all steps in ball arithmetic, no assumption on the platform's `exp` and `log` ([VERIFIED_ORBIT_CERTIFICATION.md](VERIFIED_ORBIT_CERTIFICATION.md)) | Orbits between the eight of the table; a second verified library |
| C Floor for a required accuracy | **Partially passed** | Theorem in Lean; bounds from both sides for L1 and L2 at 0.5 to 10 km ([FULL_STATE_FUEL_ACCURACY_FRONTIER.md](FULL_STATE_FUEL_ACCURACY_FRONTIER.md)) | The floor with accuracy is statistical, not certified. No useful floor near the Moon. Boundedness of the drift along the orbit is not proved |
| D Periodic impulse control | **Partially passed** | Lower bound on the whole line and flown rule for smallest impulse, fixed cost and given times; both limits recovered ([PERIODIC_IMPULSE_CONTROL.md](PERIODIC_IMPULSE_CONTROL.md)) | Double precision, not ball arithmetic. No largest impulse |
| E Fair comparison | **Partially passed** | Nine rules, equal conditions, separate tuning and result seeds, paired differences ([FAIR_BASELINE_COMPARISON.md](FAIR_BASELINE_COMPARISON.md)) | No robust or stochastic predictive controller. Linear model |
| F Near-rectilinear family and high fidelity | **Partially passed** | 36 orbits of the family ([NRHO_FAMILY_ANALYSIS.md](NRHO_FAMILY_ANALYSIS.md)); one halo with a reference of its own in a DE440s model with J2 and sunlight ([EPHEMERIS_VALIDATION.md](EPHEMERIS_VALIDATION.md)) | No near-rectilinear orbit in the ephemeris model; 100 ships only |
| G Readiness | **Failed** | A second reader tried to refute the claims ([INDEPENDENT_REPRODUCIBILITY_AUDIT.md](INDEPENDENT_REPRODUCIBILITY_AUDIT.md)) | Follows from A, C, D, E and F |

## Main paper

**Certified Minimum-Fuel Bounds for Stochastic Station-Keeping of Unstable Periodic Orbits.** What it could rest on, one paragraph each:

1. *A floor over all rules.* For an unstable periodic orbit, a filter with fixes at given times and any rule that uses the past only, the mean velocity change per
   year has a lower bound, and one rule comes within the stated gap. Unlike the dispersion analyses of particular controllers this limits every controller. The proof
   for corrections after fixes is checked by a proof assistant, up to the standard facts on the Kalman filter.
2. *A verified number.* For one Earth-Moon L2 halo orbit the least fuel of the growing mode lies between 0.746938 and 0.749340 m/s per year for the assumed navigation. Every step from the
   equations of motion on is enclosed.
3. *Real impulses.* With one chance per day a smallest impulse of 1 mm/s costs nothing, 3 mm/s about 2 % and 10 mm/s 20 to 28 %. What counts is the ratio of the impulse to the noise that one waiting
   time adds. When this ratio is large the best rule waits and removes the whole deviation with one tilted impulse.
4. *What accuracy costs.* A second bound, for all six coordinates, gives the least fuel at a required position error. From 3 km on accuracy is almost free. At 1 km and less it decides the
   fuel, and near the Moon it decides nearly everything.

**Second paper**, *Minimum-Fuel Accuracy Frontiers for Multimodal Spacecraft Station-Keeping*: not yet strong enough. It would need a deterministic certificate of the dual floor and a
floor for a near-rectilinear orbit. Until then point 4 belongs into the main paper as a statistical result.

## The answer to the central question

*Can the least cost be determined for given navigation, dynamics, engine and mission limits?* For the growing mode of a halo orbit: yes, to about 0.3 %, and with impulse limits to about 1 % up to
rounding. For a required accuracy of all coordinates on the halo orbits: to 2 to 5 % from 3 km on and to 4 to 12 % at 0.5 to 2 km, with statistical confidence. Near the Moon only to a factor of 1.7 to 5. For near-rectilinear orbits with a required accuracy:
no. For the ephemeris model: only as an estimate.

For a designer: on the halo orbits a tuned linear quadratic rule is within 6 % of the best rule found at 2 km and more, if the smallest impulse is far below the needed corrections. A better rule can save little. The
larger levers are navigation, the smallest impulse and the number of chances.

## Before a submission, in this order

1. Read Weerasinghe 2002 (10.1239/aap/1019160953). The other sources, among them the chapter of
   Scheeres 2003, were read on 22 December 2026 (FINAL_NOVELTY_AUDIT.md); the deferral now cites
   Simó et al. 1987 and the rule of one correction per growth time Scheeres 2003.
2. A specialist in singular or impulse control reads PERIODIC_CONTROL_PROOFS.md.
3. A deterministic bound for the dual floor, or its presentation as a statistical bound.
4. A near-rectilinear orbit in the ephemeris model, with the full equations and 1000 ships.
5. A robust or stochastic predictive controller by someone who has not worked on the other rules.
6. Ball arithmetic for the bounds with a smallest impulse. The program for the verified orbit has all parts.

## Reproduction

All commands from the root of the repository with `PYTHONPATH="src;benchmarks"` (Windows) and `OPENBLAS_NUM_THREADS=1`. Python 3.12.1, NumPy 2.2.6, SciPy 1.14.1,
python-flint 0.9.0 with FLINT 3.6.0, PyTorch, Numba. Times are for one desktop computer under other load. Records are in `benchmarks/results/`.

| Program | Record | Seeds | Time |
| --- | --- | --- | --- |
| `station_keeping_verified_orbit.py` | `station_keeping_verified_orbit.json` | none | 2 min for the orbit, 2 to 4 min per grid |
| `station_keeping_verified_family.py` | `station_keeping_verified_family.json` | none | about 47 min, 5 processes |
| `station_keeping_family_existence.py` | `station_keeping_family_existence.json` | none | about 18 min, 4 processes |
| `station_keeping_periodic_impulses.py` | `station_keeping_periodic_impulses.json` | 3 | about 15 min, 5 processes |
| `station_keeping_frontier.py` | joined in `station_keeping_accuracy_*.json` | training 1, result 6 | 10 to 20 min per orbit and side, one GPU |
| `station_keeping_accuracy_table.py` | same | none | seconds |
| `station_keeping_fair.py` | `station_keeping_fair.json` | tuning 1, result 2 | about 30 min, 6 processes; needs the trained rules |
| `station_keeping_family.py` | `station_keeping_family.json` | none | about 10 min, 4 processes |
| `station_keeping_ephemeris.py` | `station_keeping_ephemeris.json`, `..._epochs.json` | in the program | about 5 min; needs `de440s.bsp` of JPL |
| `station_keeping_convergence.py` | `station_keeping_convergence.json` | 1 | about 5 min |

Training on a GPU is not bit-for-bit repeatable. The bounds stay valid for any result of the training; their size can change in the last digits. The Lean file is checked with
`formal/check.sh StatsLabFormal/StationKeepingFixes.lean`, the tests with `pytest tests/test_station_keeping_fixes.py`.

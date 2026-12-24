# Lie groups and operators: verification

What was measured, against the targets of section 4 of the [audit](README.md). The targets were fixed before
the code. A reference shares no code with the method. "Statistical" means that a statement holds for the
random problems that were drawn.

Run it again with `PYTHONPATH=src:. python -m tools.groups_campaign --seed 1` (needs NumPy, SciPy and mpmath).

## Results

| Class of problem | Problems | Checks | Violations | Target |
|---|---|---|---|---|
| Koopman operators | 200 systems | 1,298 | 0 | met |
| Rates of reversible diffusions | 70 | 93 | 0 | met |
| Densities of expanding maps | 40 random maps, 3 smooth ones | 528 | 0 | **width missed with equal cells**, met with pieces |
| Carleman linearization | 300 systems, 28 refusals | 300 | 0 | met |
| Matrix equations | 200 systems, 2 plates with 10,000 states | 2,785 | 0 | met |
| Balanced truncation | 200 systems, 50 of them sparse | 874 | 0 | met |
| Convex, invariant and controllable sets | 150 pairs of polyhedra, 75 + 30 invariant sets, 37 target sets | 5,938 | 0 | none was fixed |
| Proofs of safety, worst forces, tubes | 40 pendulums, 100 linear systems, 20 oscillators | 738 | 0 | none was fixed |
| Barrier certificates | 100 systems that reach unsafe states, 56 others | 258 | 0 | met |
| Bounds under noise, filters for inputs | 30 processes, 210 filters | 270 | 0 | none was fixed |
| Integral equations and laws from them | 120 kernels, 150 with a memory, 120 energies, 120 first passages, 3 laws of Tracy and Widom | 3,171 | 0 | met |

# Audit of results and assumptions

Classes: 1 known in the literature, 2 exact analytical theorem, 3 traditional proof not yet
formal, 4 machine-checked, 5 numerically certified, 6 numerical approximation, 7 empirical
observation, 8 open conjecture, 9 refuted. A Lean lemma covers its own statement only. No theorem
about the random process is in class 4, since Ito's formula is not formalised.

| Result | Source | Class | Assumptions that matter |
| --- | --- | --- | --- |
| `2 b D(b) = 1` as the best symmetric band | ADR-0608 | 1 | Constant coefficients |
| Floor `0.924 s √l / c` over all rules | ADR-0608 | 3; algebra 4 | One real growing mode, white innovations, mean deviation slower than time |
| Periodic normal form | ADR-0609 | 2; algebra 4 for `s > 0` | Positive growth over a period |
| Clock with stretches `s = 0` | proofs, section 1 | 3 | Best response within the stretch |
| Deferral `J*(g) = J*(G)` | proofs, theorem 3 | 3; identity and error bound 4 | No constraint on the deviation; coefficients known in advance |
| Deferral under constraints | proofs, section 4 | 9 | Counterexample with a stretch without response |
| Finite horizon with the envelope up to the end | proofs, section 4 | 3 | - |
| Quick floor and ceiling | ADR-0609 | 3; exact for step functions up to rounding | - |
| Largest ratio 2.92 of the quick bounds | ADR-0609 | 3; algebra 4 | Reached only in a limit |
| Fuel against accuracy | ADR-0610 | 3; algebra 4; method 1 | Accuracy of the estimate of the growing part only |
| Growing oscillation | ADR-0610 | 3; algebra 4; perhaps 1 | Noise and response equal in all directions |
| Certified floor and ceiling | ADR-0611 | 5 | See CERTIFICATION_PROTOCOL.md |
| Least fuel by the obstacle problem | ADR-0609 | 6 | Grid of 250 places |
| Rule with a smallest impulse or a fixed cost | ADR-0611 | 3; inequalities 4; method 1 for the fixed cost | Constant coefficients |
| Smallest impulse along an orbit | benchmark | 6 | Constant coefficients with the same mean price |
| Corrections at regular times | benchmark | 6 | Best rule among cuts to a band only |
| Unbiased errors of execution keep the floor | proofs, theorem 5 | 3; inequality 4 | Convex certificate, which the program does not check; finitely many corrections in a finite time |
| Part across the correction, factor `√(1 + θ²)` | proofs, theorem 8 | 3; algebra 4 | Linear model |
| Two growing modes, floor `√(L₁² + L₂²)` | proofs, theorem 9 | 3; algebra 4 | Two real modes; not computed for an orbit |
| The part across beats the LQR by 6 to 15 % | benchmark | 7 | Halo orbits, a correction at every 1/300 of a revolution, one sensor model |
| Best direction halves the fuel near the Moon | ADR-0609 | 9 | The ship drifts along the orbit by thousands of kilometres |
| Longer period never costs less | OPEN_CONJECTURES.md | 8 | - |

## Domain of the programs

`orbit_correction_bounds` and `enclose_scaled_orbit` were run on the cases below on 21 December
2026.

| Case | Result |
| --- | --- |
| Intensity zero on a part | Accepted; the clock stops and the best response in reach counts |
| Intensity zero everywhere, response zero everywhere | `ValueError` |
| Response zero on a part | Accepted; the price is that of the next chance |
| Negative growth on a part, positive over the period | Accepted |
| Growth over the period zero or negative | `ValueError`; the problem has no floor above zero |
| Very small growth | `orbit_correction_bounds` down to 1e-300 in agreement with the formula; the enclosure refuses the smallest values |
| Growth over a period above 300 e-foldings | `ValueError` |
| Values beyond 1e-100 and 1e100 | The enclosure refuses them; before this audit it raised `OverflowError` |
| Real negative multiplier | Covered: the coordinate changes sign each revolution, cost and rule do not |
| Complex pair | Not covered by these functions; `spiral_correction_rate` for constant isotropic cases |
| Two growing modes | Not covered; each single floor is still a floor. Theorem 9 gives a better one on paper |
| Repeated or defective growing multiplier | Not covered. The Floquet vectors do not separate the modes, and the normal form does not exist |

A review with separate programs on 21 December 2026 found no violation of the enclosure in about 2,000
random orbits, none of the gain bounds in 120 random cells, and floor, least fuel and ceiling in the
right order in 15 cases. It led to three corrections of the text: what a ceiling means for intervals of
coefficients, which rules stay within a band, and the condition of finitely many corrections in
Theorem 5. A comparison with SciPy agreed with the impulse rule to 2e-13 in 60 random cases and found an
error of `limited_correction_rate`: for a smallest impulse far below the resolution of the search, such
as 1e-300, the band was wrong. This is corrected and tested.

The functions receive scalar coefficients, so they cannot see the last three cases. The user
has to check the multipliers first; the benchmark does.

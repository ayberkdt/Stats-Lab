# ADR-0476: Accurate eccentricity of near-circular orbits

- Status: Accepted
- Date: 2026-12-06

## Context

`engineering.aerospace.ascent.orbital_elements` computed the eccentricity of a
planar state as `e = sqrt(1 + 2 E H^2/mu^2)` ([EQ-AERO-ASC-005]). On a
near-circular orbit the radicand is the difference of two numbers close to 1,
so its absolute rounding error is about one ulp of 1 and the error of `e` is
about `sqrt(1e-16) = 1e-8`. Against 60-digit arithmetic the relative error of
`e` was 2.7e-9 at `e = 2e-4`, 5.3e-5 at `e = 2e-6` and 1.0 at `e = 2e-8`
(`formal/scripts/check_orbital_mechanics.py`). Circular parking orbits and
insertion windows are exactly where the eccentricity is small. The cancellation
is known for this formula; the usual remedy is to compute the eccentricity
vector instead (for example arXiv:2404.18141 and Orekit issue 25).

ADR-0475 proved in Lean (`TwoBodyConservation.lean`, `radicand_eq`) that, with
`q = r v^2/mu`,

`1 + 2 E H^2/mu^2 = (1 - q cos^2 gamma)^2 + (q cos gamma sin gamma)^2`,

which is the squared length of the eccentricity vector in the radial and
transverse directions. The two terms carry no cancellation under the square
root: the remaining error of `e` is about one ulp of `q`, a relative error near
`1e-16 / e`.

## Decision

1. `orbital_elements` evaluates `e = hypot(1 - q cos^2 gamma, q cos gamma
   sin gamma)`. The other elements (`p`, `r_p = p/(1+e)`, `r_a = p/(1-e)`,
   `a = -mu/(2E)`, the bound flag `E < 0`) are unchanged.
2. The check for a negative radicand is removed: a `hypot` cannot be negative,
   so the `ValueError` for an "inconsistent state" can no longer occur. The
   other validation (finite real arguments, positive speed, non-radial state)
   is unchanged.
3. The registry entry [EQ-AERO-ASC-005] states both forms and which one the
   code evaluates.
4. Tests (`tests/test_aerospace_ascent.py`) compare the eccentricity at the
   perigee and apogee of orbits with `e = 1e-2 ... 1e-8` and at circular speed
   with the exact eccentricity of the floating-point state (rational arithmetic
   and an integer square root): absolute error below 2e-15. The old formula
   fails these tests (absolute errors 1e-14 to 7e-11 on the same states). A
   second test checks states away from an apse, near the parabola and on a
   hyperbola against the eccentricity they were built from.
5. The near-circular lines of `check_orbital_mechanics.py` become checks: the
   library must be as accurate as the sum-of-squares form (now 5.0e-9 at
   `e = 2e-8`, from 1.0).

## Consequences

- Eccentricities of near-circular states change in the last digits that were
  wrong before; results of `orbital_elements` for clearly elliptic or
  hyperbolic states change by rounding only.
- `r_a = p/(1-e)` and `a = -mu/(2E)` keep their own conditioning near the
  parabola (`e` near 1, `E` near 0); that is a property of the problem, not of
  the formula, and is not addressed here.
- No public name, argument or return type changes.

## Addendum: bound flag and apogee near the escape speed

Checking `r_p`, `r_a` and the bound decision near `e = 1` against 60-digit
arithmetic (inputs taken as the exact floating-point values, speeds
`v_esc (1 +- 1e-2 ... 1e-14)`) showed:

- `e` is accurate (relative error about `1e-16`); `r_p = p/(1+e)` has no
  cancellation. The relative error of `r_a = p/(1-e)` is about `1e-16/(1-e)`,
  the same as that of `a = -mu/(2E)` and of the alternative `r_a = a (1+e)`
  (both limited by the rounding of `E`), so no other formula is more accurate
  and none replaces it.
- The square-root form had the sign of `E` built into `e`, so `e < 1` and
  `E < 0` agreed. The `hypot` form does not: among 200,000 random states
  within `1e-9` of the escape speed, 384 (all within about `1e-15`) had a
  bound state with `e` rounded to 1, so `bound` was true and `r_a` was
  `inf`; the same scan finds no such state with the square-root form.
- Decision: `bound = E < 0` decides, and `r_a` follows it (`inf` unless
  bound). On a bound state with `e >= 1` after rounding, `r_a = a (1 + e)`
  (about `2a`); otherwise `r_a = p/(1-e)` as before. Values for every state
  away from that rounding band are unchanged. The test
  `test_bound_flag_and_apogee_agree_at_escape` fails on the previous code.

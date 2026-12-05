# ADR-0399: Attribution of the J2 excess in directional orbit cubature

- Status: Accepted (research note update and check script; no library API
  change). Amends the J2 consequences of ADR-0398.
- Date: 2026-12-05

## Context

ADR-0398 explained the two-body errors of the directional rule of ADR-0395
([EQ-MEAS-FUS-156], [EQ-AERO-ORBUQ-001]) with a harmonic model and a rigorous
line bound (Theorem 1). With J2 the stored errors were 2 to 17 times the
two-body model, and the bound was below the measured error in two J2 rows at
`m = 7`. The cause was left open. Four candidates were named: J2 short-period
terms, the osculating against the mean semi-major axis as the line direction,
the secular J2 rates, and anything else. The task was to rank them by
measured effect with cheap runs and the stored benchmark as reference.

## Decision

1. Add `docs/research/orbital-cubature-error-bounds/tools/check_j2.py` (NumPy
   and the library, two to four minutes) and its output `check_j2.json`.
   - It evaluates the line part of the rule for the three J2 benchmark cases
     (3 km and 1 km for 100 periods, 10 km for 20 periods) with one change
     at a time: the error normaliser, closed-form secular J2 rates, the
     energy-gradient (mean-`a` proxy) direction, and full J2 dynamics.
   - It measures the harmonic amplitudes of the nominal J2 orbit (windowed
     spectrum, nodal precession removed), puts them into the triangle sum
     and into Theorem 1, and scales J2 and the eccentricity.
2. Record the result in §6.1 of
   `docs/research/orbital-cubature-error-bounds/README.md`, with Tables 7 to
   10 from `tools/build_tables.py`, and update the J2 statements of §1, §2,
   §4, §7 and §9.
3. **Still no library helper.** The J2 amplitudes are measured, not derived,
   and the amplitude scale still depends on the normalisation.

## Consequences

Measured on 2026-12-05, line part only, `e = 0.01`. Details in note §6.1.

- **The ratio splits into two factors.** "Stored J2 error / two-body model"
  of ADR-0398 Table 1 is (two-body agreement) × (normaliser) × (J2
  dynamics):
  - 3 km, `m = 15`: 17.1 = 0.99 × 3.13 × 5.53;
  - 3 km, `m = 7`: 2.16 = 0.99 × 3.61 × 0.60;
  - 1 km, `m = 7`: 4.36 ≈ 0.84 × 1.65 × 3.12;
  - 10 km, `m = 7`: 6.92 ≈ 2.78 × 1.04 × 2.39 (the 2.78 is the shape
    variation of ADR-0398, already present in two-body motion).
- **Normaliser (not a larger error).** ADR-0398 measured J2 errors in the J2
  reference covariance and the model in the two-body covariance. The same
  two-body line error is 1.02 to 3.61 times larger in the J2 covariance.
- **J2 short-period harmonics (the physical part).** In the same covariance
  J2 dynamics multiply the line error by 2.5 to 16 for `m` from 11 to 23,
  growing with `m`. The whitened harmonic amplitudes of the J2 orbit fall
  by 21 to 45 per order, against 66 to 77 (about `exp(rho(e)) = 74`) in
  two-body motion. Harmonics `k >= 3` grow about linearly with J2; at
  `e = 0.001` the `k = 3` amplitude is 0.98 km with J2 and 3.7e-3 km
  without.
  - With the J2 amplitudes the triangle sum reproduces the measured line
    errors within the same factor as in two-body motion: measured / model
    0.58 to 0.80 (1 km and 3 km), against 0.69 to 0.97 for two-body.
  - Theorem 1 with the J2 amplitudes lies above every J2 line error above
    the floating-point floor, including the two `m = 7` rows that ADR-0398
    reported as exceeded (1.26e-6 against 5.42e-7; 1.57e-3 against
    4.00e-4). It is not a proof for J2: the amplitudes are measured.
- **No effect.** Secular J2 rates give 0.44 to 0.99 times the two-body error.
  The energy-gradient direction gives the same errors as the osculating
  direction to within 0.06% for `m <= 23` (3 km). RK4 with 200, 400 and 800
  steps per period gave the same line errors (scratch run).
- **Not explained.**
  - The analytic origin of the slower amplitude decay. A J2 term at twice
    the argument of latitude carried by the orbital motion is consistent
    with the scaling; it was not checked against Brouwer or Kozai and no
    closed form was derived.
  - Why the J2 covariance is narrower along the error vector.
  - At 10 km the triangle sum is 1.3 to 3.8 times low, as in two-body
    motion (2.0 to 15), from the shape variation along the line.
  - `e = 0.1` with J2 was not run.
- **Literature.** No source found that quantifies how J2 changes the
  convergence of quadrature for orbit moments. Brouwer (1959) and Kozai
  (1959) were seen at snippet level only; the secular-rate formulas were not
  checked against a source (note §8).
- The library, its tests and the ADR-0395 benchmark are unchanged.

## Verification evidence

- `python docs/research/orbital-cubature-error-bounds/tools/check_j2.py
  --output docs/research/orbital-cubature-error-bounds/check_j2.json`:
  full-J2 line errors 9.92e-3 and 1.43e-5 (3 km, `m = 7` and 15),
  5.42e-7 (1 km, `m = 7`) and 4.00e-4 (10 km, `m = 7`), against the stored
  9.92e-3, 1.43e-5, 5.47e-7 and 4.01e-4.
- `python docs/research/orbital-cubature-error-bounds/tools/build_tables.py`:
  `datawiz` table audit with no errors (`tables/table_audit.txt`).
- `ruff check` and `ruff format --check` on the scripts: clean.

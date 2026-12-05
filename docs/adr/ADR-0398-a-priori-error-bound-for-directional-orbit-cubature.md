# ADR-0398: A-priori error bound for directional orbit cubature

- Status: Accepted (research note and check script; no library API change)
- Date: 2026-12-05

## Context

ADR-0395 added directional positive cubature for orbit uncertainty
([EQ-MEAS-FUS-156], [EQ-AERO-ORBUQ-001]): `m` Gauss–Hermite points along the
whitened semi-major-axis gradient, times a positive degree-`k` rule on the
complement. Its gains and losses were measured only:
- the error falls by 3 to 5 orders against isotropic rules once the drift
  standard deviation `D` is 0.37 rad or more;
- 15 line points are not enough at 1.12 rad;
- no rule handles drift beyond about one revolution;
- the degree-3 complement caps the accuracy at about 1e-8 to 1e-6.

A literature scan on 2026-12-05 found no a-priori quadrature error bound for
orbit moments. The task was to derive one, to explain these four
observations with it, and to say how many line points are needed.

## Decision

1. Record the result in
   `docs/research/orbital-cubature-error-bounds/README.md`:
   - **Theorem 1 (rigorous).** For `f(s) = sum_k c_k exp(ik(alpha + beta s))`,
     `|Q_m f - E f| <= sum_(k != 0) |c_k| b_m(|k| beta)`.
     - `b_m(x)` is the minimum of three terms: `m! x^(2m)/(2m)!` (Gauss
       remainder and Hermite–Genocchi); `sqrt(2) exp(-x^2/2) sum_(j>=2m)
       x^j / sqrt(j!)` (Hermite series, Indritz's inequality and positivity);
       and `1 + exp(-x^2/2)`.
     - It is built from classical ingredients and is not claimed as new.
   - **Orbit reduction.** Along the line, the two-body integrand is a sum of
     harmonics of the nominal orbit at frequencies `kD`, with amplitudes that
     decay as `exp(-rho(e) k)`.
     - `rho(e) = arccosh(1/e) - sqrt(1 - e^2)` is the distance of the Kepler
       singularity from the real `M` axis.
     - The nonlinearity of `n(a)` is negligible.
   - **Complement floor (estimate).**
     `F_3 = (sqrt 2/8) g(D) |(Q_3 - E)[(y'Hy)^2]| / sigma_a^2`, which scales as
     `(sigma/a)^2` and does not depend on the drift.
   - **Line points.** `m ≈ (K D)^2 / 2` with `K = 2 + ln(A/tol)/rho(e)`, and a
     table of the smallest `m` from the model and from the bound.
2. Add `docs/research/orbital-cubature-error-bounds/tools/check_bound.py`
   (NumPy and the library, about ten seconds) and its output
   `check_bound.json`.
   - The script checks the lemmas numerically.
   - It compares model, bound and floor with the stored ADR-0395 benchmark
     JSON and with direct two-body line quadrature.
   - It tests the predicted eccentricity dependence.
   - `tools/build_tables.py` writes the note's tables through `datawiz`.
3. **No library helper.** A `line_points` suggestion from `D` was considered.
   It was not added: the amplitude scale depends on the error normalisation,
   and the J2 errors are 2 to 17 times the two-body model.

## Consequences

Measured on 2026-12-05, two-body propagation unless stated. Details are in
the note, §6 and §7.

- **The 15-point failure at 1.12 rad.**
  - Model 8.45e-7 against 8.34e-7 stored (two-body, 1 km / 1 m/s,
    300 periods). The cause is harmonics 4 to 6 of the orbit at `kD` = 4.5
    to 6.7, beyond the resolution `sqrt(2m) = 5.5` of 15 points.
  - The rigorous bound gives 8.9e-5 there, 107 times too high.
  - For tolerance 1e-8 the model asks for 23 points and the bound for 35;
    direct quadrature gives 9.2e-10 at 23.
- **Gain against isotropic rules.** A degree-`d` isotropic rule behaves like
  `(d + 1)/2` line points: the model value divided by the measured error is
  0.59 to 2.9 in two-body motion.
- **Beyond one revolution.** The requirement grows like `D^2`: about 900
  points at `D = 2 pi`, `e = 0.01`, tolerance 1e-8. The library limit of 100
  covers about 2 rad.
- **Complement floor.** Estimate 1.09e-8 against 1.40e-8 stored (1 km), and
  1.07e-6 against 1.65e-6 (10 km). The estimate covers only the radial
  component.
- **Eccentricity.** Predicted and then checked at `m = 15`: 2.7e-3 for
  `e = 0.1` (model 2.7e-3); 2.2e-8 for `e = 0.001` (model 3.4e-9, low because
  the orbit shape varies along the line).
- **Limits.**
  - J2 errors are 2 to 17 times the two-body model, and the bound is exceeded
    in two J2 rows at `m = 7` (by 2.7 and 1.3 times).
  - The model is 2 to 10 times low when the eccentricity vector changes by
    about 30% per standard deviation along the line.
  - The floor is an estimate, not a bound.
- **Literature.** An orbit-specific a-priori bound in terms of drift and
  eccentricity, the `line_points` requirement and the complement floor were
  not found in the sources checked. They are labelled "potentially novel —
  literature verification incomplete"; most sources were read at abstract or
  snippet level (note §8).
- The library, its tests and the ADR-0395 benchmark are unchanged.

## Verification evidence

- `python docs/research/orbital-cubature-error-bounds/tools/check_bound.py
  --output docs/research/orbital-cubature-error-bounds/check_bound.json`
  under Python 3.12 and 3.11:
  - Indritz ratio 1.000000 for `j <= 120`;
  - `max_m Q_m[exp(x^2/4)] = 1.41421` (that is, `sqrt 2`) for `m <= 100`;
  - `max |E_m| / b_m = 1` for `m <= 60`.
- `python docs/research/orbital-cubature-error-bounds/tools/build_tables.py`:
  `datawiz` table audit with no errors (`tables/table_audit.txt`).
- `ruff check` and `ruff format --check` on the new scripts: clean.

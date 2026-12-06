# ADR-0475: Lean proofs for orbital mechanics, rocketry and rigid bodies

- Status: Accepted (formal proofs; no library API change)
- Date: 2026-12-06

## Context

The aerospace modules evaluate closed forms whose derivations were stated, not proved:
- the Tsiolkovsky increment and the vertical-burn speed and altitude of `ascent.py`
  ([EQ-AERO-ASC-006]);
- the osculating elements of a planar state (`orbital_elements`, [EQ-AERO-ASC-005]);
- the Cartesian gradient of the semi-major axis (`semi_major_axis_gradient`,
  [EQ-AERO-ORBUQ-001]). ADR-0396 proved only the derivatives along the radius and the
  speed and listed the Cartesian gradient as not covered.

The inertia identification of `inverse/identification/inertia.py` integrates Euler's
equations, and no statement fixed the invariants such a simulation must keep. A Kepler
solver has no error bound in the repository: `OrbitMeanMotion` (ADR-0396) proves only
existence, uniqueness and the bracket `|E - M| ≤ e`.

## Decision

1. Add six Lean files to `formal/StatsLabFormal/` (no `sorry`, no new axiom). Each
   module docstring names the library function it backs and the published source.

   | Theorem (namespace `StatsLab.…`) | Statement | Source | Backs |
   |---|---|---|---|
   | `Rocket.tsiolkovsky`, `deltaV_add`, `massRatio_eq` | `m v' = -v_e m'` gives `Δv = v_e ln(m₀/m_f)`; increments add; the mass ratio for a target `Δv` | Tsiolkovsky 1903; Sutton and Biblarz 2017 ch. 4 | `rocket_equation_delta_v` |
   | `Rocket.burnSpeed_thrust`, `burnSpeed_unique`, `burnAltitude_unique`, `burnSpeed_burnout` | the closed-form `v(t)` and `h(t)` solve `v' = v_e ṁ/(m₀ - ṁt) - g`, `h' = v` from rest and are the only solutions; `v(t_b) = Δv - g t_b` | Sutton and Biblarz 2017 ch. 4 | `vertical_burn_closed_form` |
   | `Rocket.stageDeltaV_le`, `stageLog_convexOn`, `equal_split_optimal`, `equalStaging_mono`, `tendsto_equalStaging` | with structural ratio `ε`, a stage gives at most `-(1 - ε) v_e ln p`; for a fixed overall ratio `P` the equal split is optimal; `n` equal stages increase with `n` to `-(1 - ε) v_e ln P` | Curtis 2014 §11.6 | staging studies |
   | `Rocket.energy_gain`, `oberth` | an impulse along the velocity raises `v²/2 - μ/r` by `v Δv + Δv²/2`, more at higher speed | Oberth 1929 | — |
   | `TwoBody.angMom_conserved`, `energy_conserved`, `lrl_conserved` | for `r̈ = -μ r/|r|³`, `h`, `E` and the Laplace–Runge–Lenz vector are constant | Goldstein, Poole, Safko 2002 §3.9 | propagators |
   | `TwoBody.dot_lrl`, `lrl_sq`, `periapsis_le_radius`, `radius_le_apoapsis` | `r·A = |h|² - μρ`, `|A|² = μ² + 2E|h|²`, so `|h|²/(μ + |A|) ≤ ρ ≤ |h|²/(μ - |A|)` | Battin 1999 ch. 3 | — |
   | `TwoBody.radicand_eq`, `ecc_sq`, `periapsis_root`, `apoapsis_root`, `periapsis_add_apoapsis`, `sma_eq`, `ecc_lt_one_iff`, `escape_iff` | the radicand `1 + 2EH²/μ²` equals `(1 - k cos²γ)² + (k cos γ sin γ)²` with `k = r v²/μ`; `r_p`, `r_a` are the roots of the radial energy equation, `r_p ≤ r ≤ r_a`, `r_p + r_a = 2a`; `e < 1 ⟺ E < 0` | Curtis 2014 ch. 2 | `orbital_elements` |
   | `Orbit.hasDerivAt_sma_position`, `hasDerivAt_sma_velocity` | `∂a/∂s = 2a²s/r³` for a position coordinate and `2a²s/μ` for a velocity coordinate | vis-viva, classical | `semi_major_axis_gradient` |
   | `Kepler.iterate_error`, `iterate_error_from_M`, `kepler_lipschitz`, `kepler_mean_value` | `M + e sin E` contracts by `e`; from `E₀ = M` the error is `≤ e^{k+1}` | Danby 1988 §6.6 | any Kepler solver |
   | `Kepler.newton_error`, `abs_sin_taylor_le`, `newton_error_sharp`, `newton_iterate_error` | one Newton step: `|N(E) - E*| ≤ e/(2(1 - e)) |E - E*|²` from any start; `c |Nᵏ(E₀) - E*| ≤ (c |E₀ - E*|)^{2^k}` | Taylor bound `max|f''|/(2 min|f'|)`, classical | any Kepler solver |
   | `Kepler.newton_error_from_M`, `newton_ratio_lt_one`, `newton_tendsto_from_M` | from `E₀ = M`: `c |Nᵏ(M) - E*| ≤ (e²/(2(1 - e)))^{2^k}`, the ratio is `< 1` for `e < √3 - 1`, and the iterates converge for every `M` | this record (see Consequences) | any Kepler solver |
   | `Virial.virial_deriv`, `virial_integral`, `virial_average_le`, `virial_periodic` | `(r·v)' = |v|² - nV` for `V = cρⁿ`; for Kepler `∫(|v|² - μ/ρ) = G(τ) - G(0)`, its average is `≤ 2B/τ`, and it vanishes over a period | Clausius 1870; Goldstein et al. 2002 §3.4 | — |
   | `RigidBody.energy_conserved`, `momentum_conserved`, `transverse_conserved` | torque-free Euler equations keep `2T`, `|L|²` and `I₂(I₁ - I₂)ω₂² + I₃(I₁ - I₃)ω₃²` | Landau and Lifshitz §§35–37 | `simulate_rates`, `rotational_energy`, `angular_momentum` |
   | `RigidBody.extreme_axis_bound`, `linear_rate_pos_iff` | about the major or minor axis the transverse rates stay bounded by their initial size (Lyapunov stability) | same | — |
   | `RigidBody.separatrix_solution`, `separatrix_constants`, `separatrix_near_spin`, `intermediate_axis_unstable` | for `I₁ > I₂ > I₃ > 0` the separatrix `ω₂ = Ω tanh κt`, `ω₁, ω₃ ∝ sech κt` solves Euler's equations exactly; it passes arbitrarily close to the intermediate-axis spin and leaves it at distance `Ω`, so that spin is not Lyapunov stable | Landau and Lifshitz §37; Ashbaugh, Chicone, Cushman 1991 | — |

   Read status: citation only. Exceptions: Avendaño, Martín-Molina, Ortigas-Galindo,
   arXiv:1401.4681, Theorem 2.4; the 2022 blog post by J. D. Cook on Newton's method
   for Kepler's equation. Section numbers of the books are from memory; the statements
   are checked by Lean.
2. Append the six imports to `formal/StatsLabFormal.lean` and 71 main theorems to
   `formal/AxiomAudit.lean`.
3. Add `formal/scripts/check_orbital_mechanics.py`. It checks the statements against
   `rocket_equation_delta_v`, `vertical_burn_closed_form`, `orbital_elements`,
   `semi_major_axis_gradient`, `simulate_rates`, `rotational_energy` and
   `angular_momentum`. It also checks the Kepler and two-body statements by direct
   computation.
4. Not done:
   - no library code change;
   - the eccentricity finding below is recorded as a follow-up, not fixed here.

## Consequences

- **Verified properties of library code.**
  - `vertical_burn_closed_form` returns the unique solution of the thrust equation.
  - The radicand of `orbital_elements` is a sum of squares, so the "negative eccentricity
    radicand" error can only come from rounding.
  - `semi_major_axis_gradient` is the Cartesian gradient.
  - A torque-free `simulate_rates` run must keep three invariants. The script measures
    their drift: 2.4e-14 relative over 20 s. A run started on the separatrix stays within
    2.7e-15 of the closed form.
- **Library follow-up (found, not fixed).** `orbital_elements` computes
  `e = sqrt(1 + 2EH²/μ²)`, and this cancels near circular orbits. Against 60-digit
  arithmetic the script measures these relative errors:

  | e near | `orbital_elements` | sum-of-squares form of `radicand_eq` |
  |---|---|---|
  | 2e-4 | 2.7e-9 | 6.1e-13 |
  | 2e-6 | 5.3e-5 | 6.1e-11 |
  | 2e-8 | 1.0 | 5.0e-9 |

  The second form is `hypot(1 - k cos²γ, k cos γ sin γ)`, the magnitude of the
  eccentricity vector in the local frame. The cancellation is a known problem: arXiv:2404.18141
  reports failure below about 1e-8, and Orekit issue 25 reports a NaN for an almost
  circular orbit.
- **Literature and earlier formalisations.** Searches ran on 2026-12-06; "not found" is
  weak evidence (a few queries per item, snippets only).
  - Conservation of energy, angular momentum and the Laplace–Runge–Lenz vector are
    already formalised in a Lean project on Kepler's laws (B. Dhanjal), so
    `TwoBodyConservation` is not a first.
  - No Lean, Coq or Isabelle formalisation was found of: the rocket equation, staging,
    Euler's rigid-body equations, the intermediate-axis (tennis-racket) instability or
    Kepler-solver error bounds. PhysLean's listed topics include none of these; its
    source tree was not searched.
  - The infinite-stage limit `(1 - ε) v_e ln(1/π_PL)` is textbook material (for
    example the rocket-propulsion notes by K. Niemeyer).
  - Newton from `E₀ = M`:
    - Charles and Tatum (1997) prove convergence from starts between the root and `π`
      and describe chaotic failures from `E₀ = M` near `e = 1`;
    - Avendaño et al. (2014, Theorem 2.4) show that `M` is a Smale approximate zero
      (error `≤ 2^{1-2^n}` times the initial error) for `e ≤ 1/2` and on further
      regions;
    - Cook (2022) finds `e < 0.55` sufficient by numerical maximisation of a sufficient
      condition;
    - Elipe, Montijano, Rández, Calvo (2017) compute convergence regions of several
      starters with a Kantorovich-type theorem of Wang Xinghua. Their text could not be
      read (HTTP 403), so their region for `E₀ = M` is unknown here.
  - The threshold `e < √3 - 1 ≈ 0.732`, valid for every `M`, was not found in the
    sources read. It is a two-line corollary of the textbook Taylor constant and the
    bracket `|M - E*| ≤ e`, and may be folklore or contained in the 2017 paper. It is
    recorded as a checked statement, not as a new result.
- **Cost.** 1 489 lines of Lean in six files; each compiles in minutes against the
  prebuilt Mathlib, mostly loading Mathlib. The script runs in seconds.

## Verification evidence

- `MATHLIB_PACKAGES=... formal/check.sh StatsLabFormal/<file>.lean` for each of the six
  files: `OK` with no warnings.
- A grep for `sorry`, `admit`, `axiom` and `native_decide` finds none in the six files.
- `formal/check.sh StatsLabFormal.lean AxiomAudit.lean`: both `OK`. All 210
  `#print axioms` lines (71 new) list exactly `[propext, Classical.choice, Quot.sound]`.
- `PYTHONPATH=src python formal/scripts/check_orbital_mechanics.py`: 16 checks pass.
  Among them:
  - one Newton step attains at most 0.953 of the `e/(2(1 - e))` bound on a grid of
    `e ≤ 0.95`, so the constant is nearly sharp;
  - from `E₀ = M` with `e < √3 - 1`, six steps reach 4.4e-16;
  - `|A|² - μ² - 2E|h|²` is 2.2e-16 on an integrated orbit;
  - the virial integral over one period is -1.2e-11 against `∫μ/ρ = 7.931`.

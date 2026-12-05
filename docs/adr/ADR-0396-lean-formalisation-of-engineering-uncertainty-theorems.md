# ADR-0396: Lean formalisation of engineering uncertainty theorems

- Status: Accepted (formal proofs; no library API change)
- Date: 2026-12-05

## Context

Several library modules evaluate formulas whose validity rests on classical theorems:
- the Joseph-form Kalman update ([EQ-FILT-KF-003]);
- the Allen–Eggers entry peaks ([EQ-AERO-ENTRY-004]);
- the semi-major-axis gradient behind ADR-0395.

Other classical results are used informally in uncertainty work: the Nyquist count,
sparse identifiability, Voigt–Reuss and Weibull size scaling, and distribution-free
failure bounds. Before this record the formal project (`formal/`) covered only
cubature, inverse-Wishart, betting and quantile claims.

The aim was to formalise known results with a direct engineering reading. The
proofs were to need no heavy computation, so that formalisation can be practised on
statements whose correctness is not in doubt.

## Decision

1. Add eight Lean files to `formal/StatsLabFormal/`, each with a module docstring that
   states the engineering reading and the hypotheses:
   - `KalmanUpdate`: the Joseph form is PSD; the completed square; the Kalman gain is
     Loewner-optimal and trace-optimal; the short form at the Kalman gain; the update
     never increases the covariance;
   - `KalmanScalarRiccati`: the information form; the unique positive fixed point;
     contraction on `[Q, ∞)`; geometric convergence;
   - `SamplingTrig`: harmonics `-d..d` are fixed by `2d + 1` distinct samples; uniform
     samples; sharpness at `2d`; aliasing and folding;
   - `SparseRecovery`: the coherence uncertainty principle; DFT Parseval;
     Donoho–Stark; sparse uniqueness from the spark and from the coherence;
   - `MaterialsBounds`: Reuss ≤ Voigt; the two-phase gap; interval bounds; Weibull
     weakest-link series law, scale and size-effect ratio;
   - `ReliabilityCantelli`: Cantelli's inequality; `P_f ≤ 1/(1 + β²)`;
   - `OrbitMeanMotion`: the mean-motion derivative, convexity, the tangent bound and
     the Jensen bias; the vis-viva partial derivatives; Kepler's equation (existence
     and uniqueness, bracket, inverse Lipschitz bound);
   - `EntryBallistic`: the Allen–Eggers velocity law; the peak deceleration bound,
     its location and uniqueness; the peak altitude shift; the Sutton–Graves
     heat-flux peak.
2. Add `formal/scripts/check_engineering_theorems.py`, which checks the statements
   numerically. Where the library implements a formula, the check calls the library:
   `linear_gaussian_update` and `AllenEggersEntry`.
3. Record the statements, hypotheses, literature and earlier formalisations in
   `docs/research/formal-engineering-theorems/README.md`.
4. Not done: no library code changes; no claim of new mathematics.

## Consequences

- **Verified properties of library code.**
  - `linear_gaussian_update` returns a PSD covariance for any gain, and its Joseph
    form equals the optimal short form at the Kalman gain (Lean for the algebra; the
    script for the code).
  - `AllenEggersEntry.peak_deceleration` is independent of the ballistic coefficient,
    and its peak altitude moves by `H log(β₁ / β₂)` (Lean for the formula; the script
    for the code).
- **Uncertainty readings now proved.**
  - An uncertain ballistic coefficient changes the peak altitude, not the peak
    deceleration. The peak heat flux scales as `√β`.
  - The ensemble-mean mean motion exceeds the mean motion of the mean orbit. The
    second-order bias is `(15/8)(n/a²) Var a`, checked numerically, not proved.
  - A Kepler solver amplifies a mean-anomaly error by at most `1 / (1 − e)`.
  - Without a distributional assumption, a reliability index of 3 guarantees only
    `P_f ≤ 0.1`.
- **Not covered.**
  - The Whittaker–Shannon theorem on `ℝ`.
  - Tao's prime-order uncertainty principle.
  - Hill's theorem that the effective modulus lies between the Voigt and Reuss
    estimates.
  - The matrix Riccati equation.
  - The full 6-D sma gradient.
- **Novelty.** None claimed for the mathematics. Cantelli's inequality is already in
  the Isabelle AFP. For the other items, no formalisation was found in a limited
  search (note §4).
- **Cost.** About 1 600 lines of Lean; each file compiles in minutes against a
  prebuilt Mathlib. The script runs in seconds.

## Verification evidence

- `MATHLIB_PACKAGES=... formal/check.sh` on the eight files: `OK` for each, with no
  `sorry`, `admit`, `axiom` or `native_decide` (grep).
- `formal/check.sh AxiomAudit.lean`: every new main theorem depends only on
  `propext`, `Classical.choice` and `Quot.sound`.
- `PYTHONPATH=src python formal/scripts/check_engineering_theorems.py`: 20 checks pass
  (note §5).

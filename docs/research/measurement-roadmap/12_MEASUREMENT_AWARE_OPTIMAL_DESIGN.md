# 12 — Measurement-aware optimal experiment design and active learning [P1]

## Motivation

The existing classical and Bayesian design implementations assume restricted observation noise and priors. This package uses the full observation chain of 04, so the experiment is selected for the information it can actually acquire.

Read:

- classical optimal design theory: Pukelsheim (R136); Atkinson, Donev and Tobias (R175); the equivalence theorem of Kiefer and Wolfowitz (R141);
- Bayesian design: Lindley (R138), Chaloner and Verdinelli (R137), and the modern reviews of Huan, Jagalur and Marzouk (R16) and Rainforth et al. (R140);
- goal-oriented design: linear (R30a) and nonlinear (R30b);
- adaptive design: R31.

A candidate decision includes conditions, sensors, sampling schedule, calibration allocation, independent units, controls, cost and feasibility. The objective is experiment selection, not autonomous apparatus actuation.

## A. Information and design criteria

### A1. Fisher information

For Gaussian data `z ~ N(mu(theta, d), R(theta, d))`, the Fisher information is

`I_ij = mu_i^T R^-1 mu_j + 0.5 tr(R^-1 R_i R^-1 R_j)`,

with derivatives indexed by i and j. The second term matters whenever the noise depends on the parameter (FX-12-FISHER-HETERO: for z ~ N(theta, c theta²) at theta = 2 and c = 0.25, the mean term is 1.0, the variance term 0.5 and the total 1.5, checked by the Monte Carlo expectation of the squared score).

- Use stable solves, and trace estimates only with MCSE.
- For a generic normalized likelihood, `I = E[score score^T]` under regularity, with finite-difference and simulation checks.
- Quantization and censoring change both the information and the support (FX-04-ADC).

### A2. Nuisance parameters

For physics parameters theta and nuisance phi, the effective information is the Schur complement `I_tt - I_tp I_pp^-1 I_pt` for an invertible nuisance block.

- Include prior information only with an appropriate Bayesian or local interpretation.
- Handle singular blocks with estimability diagnostics and an explicit prior.
- The determinant of an unscaled physical-unit matrix is not an invariant measure.

### A3. Optimality criteria

- **A-optimal:** minimizes the trace of the covariance, with units, scales and weights declared.
- **D-optimal:** the log-determinant.
- **E-optimal:** the smallest eigenvalue of the information.
- **c-optimal:** the variance of a specified contrast (05 D uses it for calibration).
- **I-optimal:** integrated prediction variance.

For approximate designs, the general equivalence theorem (R141, R136) gives a checkable optimality certificate. A design ξ* is D-optimal if and only if the maximum over the design space of the sensitivity function `f(x)^T M(ξ*)^-1 f(x)` equals the number of parameters p, with equality at the support points. Equivalently, the maximum directional derivative of `log det M` towards a one-point design is 0. For a straight line on [-1, 1] with equal mass at the ends, the maximum sensitivity is 2 = p. For quadratic regression on [-1, 1], the D-optimal design puts mass 1/3 at -1, 0 and 1, with determinant 4/27 and maximum sensitivity 3 (FX-12-DOPT-QUADRATIC: 0.148148, 3). A multiplicative weight algorithm on a grid recovers it, slowly near the support. Use the certificate as a test for the exchange algorithms.

**Goal-oriented criteria** reduce uncertainty in a mission quantity `g(theta)` (R30a, R30b), including nonlinear and tail or event targets. Distinguish information gained on theta from information gained on the nuisance.

### A4. Expected information gain

For a general design, Lindley's expected information gain (R138) is

`EIG = E_{theta,z}[log p(z | theta, d) - log p(z | d)]`.

If the objective is information about theta alone, marginalize the nuisance phi in both likelihoods. A joint EIG can reward learning an irrelevant sensor parameter.

**Estimators to implement:**

- the linear Gaussian exact baseline, which already exists (FX-12-EIG-SCALAR: prior variance 4 and noise variance 1 give 0.804719 nats, checked by Monte Carlo);
- nested Monte Carlo (R178) and MCMC estimators of expected information gain (Ryan, R139), with bias and MCSE;
- the prior contrastive lower bound;
- Laplace approximations with diagnostics (R139);
- goal and model information using discrete or continuous posteriors.

**Nested Monte Carlo** is biased upward for fresh inner evidence estimates under stated conditions. Its convergence rate depends on how the inner and outer budgets are balanced (Rainforth et al., R178). Reused samples change both bias and dependence. Compare independent replications and run an inner-budget study.

**Saturation from a shared offset.** A shared offset caps the information that repetitions can deliver (FX-12-EIG-SHARED-OFFSET: prior variance 4, noise variance 1 and offset variance 0.5 give 0.649641 nats for one reading, 0.952119 for five and 1.05648 for twenty, against a limit of 1.09861 nats for infinitely many readings).

EIG is not EVSI (14). For model discrimination, use information on the model index with proper priors and predictive densities, not simply maximal parameter sensitivity.

## B. Design search and execution constraints

**Candidates and constraints.**

- Discrete, continuous and mixed candidates.
- Sensor cardinality and incompatible equipment.
- Time and sample bandwidth, and calibration resources.
- Setup and changeover cost, block and whole-plot restrictions (07).
- Domain and safety limits supplied by the user.

Reject infeasible actions before scoring.

**Search.**

- Greedy, exchange and exhaustive baselines on tiny cases; multi-start optimization where the objective is differentiable.
- Robust or worst-case, or prior-averaged, utility, and Pareto frontiers.
- Greedy selection has the `(1 - 1/e)` guarantee for a normalized, monotone, submodular objective under a cardinality constraint (Nemhauser, Wolsey and Fisher, R142). Under a matroid constraint, for example incompatible equipment classes, plain greedy guarantees 1/2. Under a cost (knapsack) constraint, plain greedy has no constant-factor guarantee without modification.
- The mutual-information criterion of Krause, Singh and Guestrin (R179) is submodular, and approximately monotone under fine discretization.
- The information about theta carried by a set of observations, `I(theta; y_A)`, is submodular when the observations are conditionally independent given theta. It is not submodular with shared offsets. Take `y1 = theta + b + e` and a calibration `y2 = b + e_cal`: y2 alone carries no information about theta, but after y1 it does. Diminishing returns fails in exactly the calibration-versus-repeats setting of 14.
- Do not claim a greedy guarantee without verifying the assumptions and the constraint type. Compare with exhaustive search on small cases.

**Evaluation hygiene.**

- Use common random numbers for paired comparisons, and an independent evaluation for the selected design.
- Report score uncertainty and ties.
- Report the objective, cost units, resource slack, numerical uncertainty and rejected candidates.
- Evaluate multiple correlated measurements in a batch jointly, not as a sum of marginal EIGs.
- Model repeated calibrations that share references.

## C. Dynamic and sequential design

**Optimal excitation.** Use user-provided admissible input families and constraints, state-space or physical sensitivity, and the dynamic observation response (10). Compare time-domain input profiles or frequency choices under an energy or time budget. No physical control commands.

**Sensor scheduling and placement.** Use operator paths, correlation and bandwidth.

**Adaptive campaigns.**

- The posterior after the accepted data becomes the current belief.
- Choose the next design by expected marginal utility.
- Preserve protocol amendments, selection history and decision reasons.
- Use a one-step baseline, finite-horizon enumeration for tiny models, and a rollout policy only if verified.
- Never leak the true parameter or future data.
- For adaptive inference, record the actual assignment or selection mechanism. Frequentist confirmatory rules need appropriate sequential validity (08 B5).

Amortized design (deep adaptive design, R31) is P2, only after a reliable baseline exists.

## D. Acceptance

- **Information baselines.**
  - Scalar Gaussian prior with variance v and independent noise r: `EIG = 0.5 log(1 + v/r)` (FX-12-EIG-SCALAR).
  - Correlated multi-observation case: compare the exact log-determinant with Monte Carlo.
  - A duplicate, perfectly correlated reading yields no extra information.
  - With a shared offset, repetitions saturate (FX-12-EIG-SHARED-OFFSET). Compare calibration with repetitions under cost (14).
- **Fisher information.**
  - The derivative for parameter-dependent variance is checked against the analytic normal example and simulation (FX-12-FISHER-HETERO).
  - Quantized bin information is compared with direct enumeration and never exceeds the latent analog information under the applicable data-processing conditions (FX-04-ADC).
  - The nuisance Schur complement is tested against the marginal posterior covariance in a linear Gaussian model.
  - On a constructed example, optimizing joint EIG and physics-only EIG selects different candidates.
- **Nonlinear designs.**
  - Compare EIG estimators with low-dimensional quadrature, and show bias and variance against inner budget.
  - Test prior-scale sensitivity, infeasible candidates, greedy versus exhaustive search, candidate order and tie behaviour, and deterministic seeds.
  - The equivalence-theorem certificate holds at computed D-optimal approximate designs.
  - Confirm the selected design independently. Account for simulator cost and posterior computation separately.
- **Adaptive experiments.**
  - Simulate with the true parameters hidden from the planner.
  - Compare fixed, greedy and exhaustive tiny policies on equal physical and computational budgets.
  - Report expected regret or decision loss, final uncertainty, failures and MCSE on held-out seeds.
  - Make no universal superiority claim.

## E. Existing code

Extend rather than duplicate these names, read at `d651331`:

- `measurement.design.optimal.classical`: `d_optimal_design`, `exchange_exact_design`, `efficient_rounding`, `equivalence_check`;
- `measurement.design.optimal.linear_robust`: `robust_linear_design`, `jacobian_scenarios`, `sequential_linear_design`, `greedy_operator_a_design`;
- `measurement.design.bayesian.nonlinear`: `estimate_eig`, `contrastive_lower_bound_eig`, `greedy_nonlinear_design`;
- `measurement.design.optimal.heat_flux_sensors`: `greedy_sensor_selection`, `exhaustive_sensor_selection`, `greedy_gap`.

Generalizability D-studies (06 G) are a design problem over facet sample sizes and use the same search and cost records.

Deliver:

- `MeasurementAwareDesignProblem` and adapters to the existing design API;
- design score, constraint and cost records;
- a sequential proposal interface;
- a case study on calibration budget versus new observations.

Old Gaussian APIs stay unchanged by default.

**Sources:** R16, R30a, R30b, R31, R136, R137, R138, R139, R140, R141, R142, R175, R178, R179.

# Roadmap

Status markers: `[x]` complete, `[~]` in progress, `[ ]` planned.

The [ATHENS 2026 coverage matrix](curriculum/athens-2026-coverage.md)
is the authoritative 110-topic ledger. A checked roadmap phase does not override
the matrix: curriculum completion requires 110/110 `Implemented` rows with
tested evidence.

## Phase 0 — Repository constitution

- [x] Layered acyclic package layout.
- [x] Citation and equation-ID contract.
- [x] Automated architecture and documentation checks.
- [x] Architecture decision records (`docs/adr/`).
- [x] Optional visualization layer separated from mathematics.
- [x] Continuous integration across supported Python versions (3.11-3.13).
- [x] API stability labels and deprecation policy (ADR-0048).

## Phase 1 — Probability foundations

- [x] Exact factorial, permutation, combination, and multiplication rule.
- [x] Probability-space concepts and axioms documented.
- [x] Finite sample spaces, event algebra, and set identities.
- [x] Conditional probability, independence, total probability, and Bayes' rule.
- [x] Finite random variables, transformations, expectation, moments, and CDFs.
- [x] Finite joint, marginal, and conditional PMFs; dependence summaries.
- [x] Finite probability-, moment-, and characteristic-function evaluation.
- [x] Modes of convergence, laws of large numbers, and central limit theorems
  (exact Berry-Esseen/Edgeworth/tail-bound comparisons, ADR-0051).
- [x] Measure/integration bridge on finite spaces: sigma-algebras, measurable
  maps, Lebesgue expectation, Radon-Nikodym derivatives, product measures,
  and conditional expectation (ADR-0071).

## Phase 2 — Distribution system

- [x] Bernoulli and univariate normal baseline objects.
- [x] Dependency-neutral structural protocols for univariate probability laws.
- [x] Parameter constraints, support abstractions, and initial stable
  log-probability APIs.
- [x] Binomial, categorical, and Poisson.
- [x] Geometric and negative binomial with explicit failure-count convention.
- [x] Continuous uniform and rate-parameterized exponential.
- [x] Gamma, beta, chi-square, Student-t, F, and logistic; Cauchy, Laplace,
  Rayleigh, Pareto, PERT, discrete uniform, hypergeometric; affine,
  truncated, mixture, and empirical wrappers (ADR-0059).
- [x] Multivariate normal, Dirichlet, multinomial, Dirichlet-multinomial,
  multivariate Student-t, Wishart, and inverse-Wishart laws (ADR-0067);
  Gaussian, Student-t, Clayton, Gumbel, and Frank copulas (ADR-0064); C- and
  D-vine copulas (ADR-0068).
- [x] Stable log-density, quantile, survival, hazard, and entropy interfaces
  through the common distribution contract (ADR-0059).
- [x] Call-local deterministic sampling streams for implemented families.
- [x] Stream splitting via SplitMix64 `RandomStream`; parametric-bootstrap
  fitted-null calibration of KS/AD for every fitting family and closed-form
  Lilliefors, Cramer-von Mises, and Anderson-Darling calibration for the
  normal family (ADR-0079).

## Phase 3 — Descriptive statistics and data diagnostics

- [x] Mean, variance, standard deviation, z-scores, ECDF.
- [x] Covariance and Pearson correlation.
- [x] Hyndman-Fan quantiles, MAD, skewness, kurtosis, ranks, Spearman
  correlation, contingency summaries (two-by-two effect measures, McNemar,
  adjusted residuals), and missing-data methods (EM, multiple imputation,
  ADR-0047).
- [x] Histograms, Q-Q plots, ECDF bands, violin/box plots with kernel
  density, scatter diagnostics, uncertainty annotations, and accessible
  colour/label standards (CVD-validated light and dark palettes, ADR-0024).

## Phase 4 — Statistical inference

- [x] Estimands, estimators, bias, risk, consistency, sufficiency (ADR-0051),
  and exact completeness checks on finite families (ADR-0071).
- [x] Likelihood, score, Fisher information, MLE/MAP (generic MLE with
  observed-information SEs, Laplace/MAP), EM and Gaussian mixtures
  (ADR-0040).
- [x] Confidence intervals (z, Student-t, Wilson, Clopper-Pearson), bootstrap
  (percentile, basic, normal, studentized, BCa), permutation tests.
- [x] Hypothesis tests, power, effect sizes, multiple testing, equivalence tests.
- [x] Bayesian priors/posteriors, conjugacy, decision theory (EVPI/EVSI),
  model comparison (AIC/BIC, Bayes factors), calibration, posterior
  predictive checks (ADR-0040).
- [x] Frequentist/Bayesian interpretations kept explicit and separate
  (ADR-0071).

## Phase 5 — Modeling and computation

- [x] Linear/nonlinear regression, GLMs, regularization (ADR-0030),
  hierarchical normal and beta-binomial models (ADR-0040).
- [x] Numerical optimization (strong-Wolfe BFGS with bounds, Nelder-Mead,
  Levenberg-Marquardt, Brent, multi-start) and forward-mode automatic
  differentiation (ADR-0059, ADR-0065), and reverse mode (ADR-0069).
- [x] Monte Carlo, importance sampling, adaptive MCMC with diagnostics, Laplace,
  particle filters, HMC/NUTS, Gaussian ADVI (ADR-0032); amortized Gaussian
  neural posterior estimation (ADR-0079); non-Gaussian amortized posteriors
  by flow matching and neural ratio estimation (ADR-0129).
- [x] Markov chains, Poisson processes, SDEs (Euler-Maruyama, Milstein),
  Gaussian-process regression, random fields, ARIMA and exponential smoothing
  (ADR-0031).
- [x] Survival analysis and censored data (ADR-0033), optimal and Bayesian
  experimental design (ADR-0035), missing data under MAR (ADR-0047).

## Phase 6 — Frontier systems

- [x] Probabilistic programming intermediate representation and inference API
  (ADR-0053) with reverse-mode gradients (ADR-0069), structured (simplex,
  ordered, correlation, covariance) latent supports and marginalized finite
  discrete sites (ADR-0082), dynamic site structure, nested plates and
  vector-valued discrete sites (ADR-0084), Markov-chain elimination with
  forward filtering, backward sampling and Viterbi paths, structure inside
  plate iterations, and pilot-tuned pseudo-priors (ADR-0088).
- [x] Causal graphs, interventions, identification, sensitivity analysis
  (ADR-0034).
- [x] Information measures and estimators (ADR-0036), information geometry
  and optimal transport (ADR-0043).
- [x] Normalizing flows and energy-based models with score matching and
  Langevin sampling (ADR-0074); score-based diffusion and neural stochastic
  differential equations (ADR-0075). Small, low-dimensional models in pure
  Python; large-scale training is out of scope.
- [x] Conformal prediction (ADR-0033), distribution-shift tests and forecast
  calibration with proper scoring rules (ADR-0042); adaptive conformal
  inference under distribution shift and a Beta-Bernoulli Thompson-sampling
  bandit for sequential decisions (ADR-0079); contextual bandits with linear
  payoffs, off-policy evaluation, finite Markov decision processes, and
  fixed-budget best-arm identification (ADR-0126). Tabular reinforcement
  learning is not implemented.
- [x] Reproducible benchmark suites that compare correctness, calibration,
  numerical stability, and computational cost—not accuracy alone (ADR-0049).

## ATHENS VV-UQ delivery track

This track cuts across the general library phases while preserving package
dependency direction.

### UQ-0 — Verification, validation, and workflow vocabulary

- [x] Aleatory/epistemic nature and parametric/model-form/numerical/observation
  source classifications as separate axes.
- [x] Named forward-model and quantity-of-interest contracts.
- [x] Conservative numerical-error budgets, observed order, and Richardson
  extrapolation with assumptions and failure modes.
- [x] Validation experiment records, validation metrics, applicability domain,
  and explicit separation of verification, validation, and prediction.

### UQ-1 — Uncertainty modeling and statistical fitting

- [x] Random variables, PMF/PDF/CDF, moments, covariance, correlation, Normal,
  Uniform, Lognormal, and Weibull foundations.
- [x] Positive-definite multivariate Normal density, marginals, correlation,
  Mahalanobis distance, and Cholesky sampling.
- [x] Normal/Lognormal maximum likelihood, generic KS/AD statistics, z and
  Wilson confidence intervals, fitted-CDF visualization, and seeded lab.
- [x] Nataf transformations, correlated joint inputs, multivariate structural
  protocols (ADR-0079), Weibull estimation, bootstrapped and normal-family
  closed-form fitted-null calibration, Student-t intervals, sampling stream
  splitting, and real-data fitting case studies on five historical data sets
  (ADR-0080).

### UQ-2 — Forward propagation

- [x] Output expectation/variance, finite-bound expectation integrals,
  composite trapezoid/Simpson quadrature, and evaluation counts.
- [x] Basic Monte Carlo mean/probability/integral estimators, sample variance,
  standard error, normal/Wilson intervals, convergence traces, and costs.
- [x] Named forward-model sample propagation, immutable raw outputs, QoI
  summaries, strict threshold probabilities, and a seeded teaching lab.
- [x] Correlated-input sampling, vector QoIs, quasi-random designs, quantiles,
  exceedance curves, and design comparison on `ProbabilisticModel`.
- [x] Unbounded-domain quadrature transformations and adaptive error
  estimates (ADR-0050), streaming accumulation (ADR-0055), numerical
  uncertainty carried from solution verification into validation (ADR-0057);
  model-form uncertainty across competing models by stacking and pseudo-BMA
  with a between-model variance component (ADR-0079).

### UQ-3 — Advanced Monte Carlo

- [x] Standard Monte Carlo, pedagogical pi experiment, explicit work counts,
  and root-N convergence visualization.
- [x] Estimator-efficiency and sampling-strategy comparisons.
- [x] Antithetic and control variates, conditional Monte Carlo, stratified
  sampling, importance sampling, and simulation-budget allocation.
- [x] Latin hypercube and randomized quasi-Monte Carlo (scrambled Halton/Sobol).
- [x] Multilevel Monte Carlo and cross-entropy adaptive importance sampling
  (ADR-0029); zero-variance control variates and control functionals
  (ADR-0072).

### UQ-4 — Reliability and rare events

- [x] Reliability definitions, limit-state functions, failure probability,
  direct Monte Carlo, rare events, and binomial confidence intervals.
- [x] Affine standard-normal FORM, reliability index beta, exact constrained
  design-point optimization, most-probable failure points, directional sampling,
  and method comparison.
- [x] Nonlinear/non-normal HL-RF FORM via Nataf, SORM, design-point IS, subset
  simulation, system reliability bounds, inverse FORM.
- [x] Multiple design points, cross-entropy adaptation, line sampling, and
  AK-MCS active learning (ADR-0029, ADR-0041).

### UQ-5 — Sensitivity analysis

- [x] Local and global sensitivity with variance-based functional ANOVA.
- [x] First-, second-, and total-effect Sobol indices with Monte Carlo
  estimators and uncertainty diagnostics.
- [x] Input ranking, dimension reduction, and uncertainty-reduction strategy.
- [x] Bootstrap intervals for Sobol indices on the central model; Morris
  screening.
- [x] Shapley effects (ADR-0029), DGSM and given-data indices (ADR-0065);
  Sobol indices of replicated stochastic simulators with an intrinsic-noise
  index (ADR-0079).

### UQ-6 — Inverse problems and Bayesian calibration

- [x] Observation and measurement-noise models, parameter identification,
  least squares, and linear-regression calibration.
- [x] Priors, likelihoods, posteriors, Gaussian conditioning, posterior
  sampling, posterior predictive checks, and identifiability diagnostics.
- [x] Model discrepancy and the explicit calibration-versus-prediction split.
- [x] Nonlinear calibration, unknown noise, Student-t robust likelihoods,
  adaptive MCMC, Laplace, posterior push-forward prediction.
- [x] Heteroscedastic noise, correlated (Gaussian-process) discrepancy
  processes (ADR-0039), and optimal experiment design (ADR-0035).

### UQ-7 — Filtering and data assimilation

- [x] Discrete-time state-space models, prediction, observation, measurement
  update, process/measurement noise, and covariance propagation.
- [x] Sequential Bayes, filtering versus smoothing, and data assimilation.
- [x] Kalman, extended and unscented Kalman, ensemble Kalman, and particle
  filters.

### LAB-1 through LAB-6 — Reproducible practical work

- [x] Basic Monte Carlo and advanced variance-reduction laboratories.
- [x] Statistical-fitting and uncertainty-visualization laboratories, with
  bootstrap-calibrated goodness of fit and Monte Carlo error reporting
  (ADR-0078).
- [x] Reliability laboratory with FORM and directional sampling.
- [x] Bayesian-calibration laboratory.
- [x] Every lab includes definitions, assumptions, equations, seeded examples,
  plots, diagnostics, cost/error discussion, citations, and regression tests,
  enforced by `tests/test_lab_contract.py` (ADR-0078).

### PRE-1 — Prerequisite bridges

- [x] Probability and statistics learning paths: six ordered tracks, each step
  with prerequisites, laboratory, and decision record, guarded by
  `tests/test_learning_paths.py` (ADR-0086).
- [x] Linear algebra; numerical integration, convergence, and error;
  optimization; multivariable calculus, Jacobians, conditional distributions;
  and an R programming interoperability guide (`docs/prerequisites/`,
  ADR-0028).

## Integration track (0.14)

- [x] Central `ProbabilisticModel` shared by every workflow (ADR-0014).
- [x] Model-based reliability, risk analysis, surrogates, validation, and
  stochastic processes (ADR-0015 to ADR-0023).
- [x] `UQStudy` orchestration with one seed tree and one report (ADR-0025).
- [x] Semantic chart theme for every figure (ADR-0024).
- [x] All 110 ATHENS curriculum rows implemented with evidence.
- [x] Numerical backend boundary for large dense problems, with an optional
  NumPy backend (ADR-0081).

## Systems engineering track (0.16 to 0.18)

- [x] Exact system reliability on binary decision diagrams, importance
  measures, common-cause failures, phased missions (ADR-0060).
- [x] Continuous-time Markov reliability and availability, standby and
  repairable systems, Markov phased missions, absorbing mission-stage models
  (ADR-0061).
- [x] Cost analysis: life-cycle cost, cost-risk S-curves, maintenance,
  spares, cost of unreliability (ADR-0062).
- [x] Risk register, FMECA, MIL-STD-882E matrix, F-N curves, reliability data
  estimation, and reliability allocation (ADR-0063).
- [x] Epistemic/aleatory separation with interval inputs and p-boxes
  (ADR-0064).
- [x] Hierarchical subsystems and `MissionAssessment` (ADR-0066).
- [x] Dynamic fault-tree gates (PAND, SPARE, FDEP, SEQ) and BDD variable
  reordering by sifting (ADR-0070).
- [x] Semi-Markov sojourns and repairable units with general repair laws;
  CCF parameters as epistemic inputs with exact moments and interval bounds
  (ADR-0076).

## Cross-cutting work (maintained by tests)

Each item is a standing rule; the named test fails when a change breaks it.

- [x] Definitions, assumptions, examples, counterexamples, plots, and sources:
  every callable cites a registered source (`tests/test_documentation_contract.py`),
  every laboratory documents definitions, assumptions, equations,
  diagnostics, cost and error (`tests/test_lab_contract.py`, ADR-0078).
- [x] Equation registry and reference integrity: unique, resolvable, and cited
  keys (`tests/test_documentation_contract.py`) and importable code targets for
  every equation (`tests/test_math_reference.py`, ADR-0086).
- [x] Boundary, property, and metamorphic testing: every exported distribution
  checked by the property harness (`tests/_properties.py`, 347 property ×
  family pairs) and 20 metamorphic relations across fitting, inference,
  uncertainty quantification, and systems (ADR-0087).
- [x] Generated API reference (`tools/generate_api_reference.py`) and
  generated mathematical documentation (`tools/generate_math_reference.py`,
  `docs/math-reference/`), both checked for currency by tests (ADR-0086).
- [x] Accessibility (text alternatives in every saved figure, WCAG contrast
  tests, an accessible study report; ADR-0078), localization-ready prose with
  an English and Turkish message catalogue, and offline interactive
  explanations (ADR-0085); every figure passes the figure audit (ADR-0083).
- [x] Performance and data profiles in the benchmark report, and a
  multiple-precision reference backend with enforced ULP budgets (ADR-0077).

## Frontier track (0.27)

Methods published or consolidated in the last decade, each re-derived and
tested against an independent oracle, and the tools for deriving and
certifying new estimators. The survey behind this track, the open questions
it found, and the verified sources not yet implemented are in
[`research/literature-gaps-2026.md`](research/literature-gaps-2026.md).

- [x] Multifidelity estimation: MFMC, approximate control variates, and
  multilevel best linear unbiased estimators with allocation (ADR-0117).
- [x] Anytime-valid inference (e-values, e-BH, betting tests and confidence
  sequences, universal inference) and prediction-powered inference for a
  mean (ADR-0119).
- [x] Conformal prediction under covariate shift and with fixed weights,
  conformal risk control, conformal p-values, Mondrian and CV+ intervals,
  online quantile tracking (ADR-0120).
- [x] Double/debiased machine learning, staggered difference-in-differences,
  omitted-variable-bias sensitivity, synthetic control, two-stage least
  squares (ADR-0121).
- [x] Pareto-smoothed importance sampling and PSIS-LOO, nested R-hat, SVGD,
  slice and elliptical slice sampling, MALA, the stretch move, parallel
  tempering (ADR-0122).
- [x] Rank-based Sobol indices, Chatterjee's coefficient, moment-independent
  and kernel indices, active subspaces (ADR-0123).
- [x] Recursive co-kriging, stochastic kriging, Bayesian quadrature, and
  Bayesian optimization (ADR-0125).
- [x] Median-of-means and Catoni means, Ledoit-Wolf shrinkage, distance
  correlation, sliced and unbalanced optimal transport (ADR-0127).
- [x] Rank-1 lattice rules and median randomized quasi-Monte Carlo
  (ADR-0118); improved cross-entropy, sequential importance sampling, and
  Bayesian updating as a rare event (ADR-0124).
- [x] Competing risks, restricted-mean contrasts, Bayesian online
  change-point detection, forecast reconciliation (ADR-0128).
- [x] Flow matching, flow-matching posterior estimation, and neural ratio
  estimation for small problems (ADR-0129); interacting Langevin sampling,
  unscented Kalman inversion, consensus-based sampling (ADR-0130).
- [x] A method laboratory: estimator combinators with lineage,
  certification checks with scoped verdicts, pre-specified simulation
  studies, candidate selection (ADR-0131).

## System-design track

Uncertainty analysis stated in the terms of a design review: budgets,
margins with a confidence, credibility, and the checks a navigation
covariance has to pass.

- [x] Uncertainty budgets with separate combination rules, the law of
  propagation with correlation, and Monte Carlo propagation of
  distributions with coverage intervals (ADR-0133).
- [x] Normal tolerance factors, margin over uncertainty, contingency as a
  confidence level, and technical performance measures across milestones
  (ADR-0135).
- [x] Expert elicitation from quantiles and three-point judgements, opinion
  pools, and performance-based weights (ADR-0136).
- [x] Credibility assessment scales: NASA-STD-7009B, the predictive
  capability maturity model, target profiles and gaps (ADR-0139).
- [x] Filter consistency tests, covariance realism, Gaussian-mixture
  splitting, and the probability content of a disc or ball (ADR-0140).
- [x] Tornado swings, extended FAST, and random balance design (ADR-0141).
- [x] Chance constraints with scenario guarantees and reliability-based
  design optimisation (ADR-0142).
- [x] Schedule risk on an activity network and joint cost-schedule
  confidence (ADR-0143).
- [x] A batch evaluation contract: procedures that request whole batches of
  points, driven by a batch callable or an ask-tell session (ADR-0132).

## Inverse-problems research track (0.28, experimental)

- [x] Matrix-free linear operators with exact transposes, covariance
  factors, and Krylov solvers (CGLS, LSQR, LSMR, CG) with spectral and trace
  estimators (ADR-0144).
- [x] Weighted affine Tikhonov, constrained least squares (equality, NNLS,
  bounds), total least squares, and the resolution and covariance of the
  linear estimator (ADR-0144).
- [x] Spectral diagnostics with complete nullspaces, a restricted GSVD,
  Landweber, early-stopped Krylov and hybrid LSQR, and one parameter path
  with GCV, UPRE, discrepancy, L-curve, evidence and grouped CV (ADR-0144).
- [x] `l1` and total variation by FISTA, PDHG and ADMM; matrix-free
  Gauss-Newton and IRGNM; exact and low-rank Gaussian posteriors; a 1D PDE
  adjoint prototype; profile likelihood; delayed-acceptance MCMC; linear
  optimal design; benchmark cases L01-L06 (ADR-0144).
- [x] Weighted GCV, factor reuse for many data vectors and a predeclared
  comparison of parameter-choice rules; IRLS, Huber-TV, TGV and
  non-convex penalties; bounded, robust and separable Gauss-Newton
  (ADR-0144).
- [x] Extended observation laws, 2D profiles and bootstrap calibration,
  likelihood-informed subspaces, SPDE priors, tempered SMC, ensemble
  localization and transport, exact ODE adjoints, multilevel MCMC and an
  SBI comparison (ADR-0144).
- [x] Operator-path, sequential and robust linear design; benchmark
  cases N03, S01, M01, F01 and a gravity case; five inverse cases in
  `benchmarks/run.py` (ADR-0144).
- [x] Flexible hybrids, 2D TGV, matrix-free subspaces, a 2D elliptic
  adjoint, warm starts, diffusion sampling with exact scores, Bayes
  factors and a spherical-harmonic gravity case; every task of the
  roadmap is verified, with its limitations recorded in
  [`research/inverse-expansion-progress.md`](research/inverse-expansion-progress.md).
- [x] Laplace, RTO, RML, gpCN and DILI posteriors for nonlinear problems,
  triangular transport maps and SVGD, nonlinear Bayesian design, the
  Aristoff-Bangerth benchmark and the `InverseStudy` report (ADR-0145).

## Aerospace, Gaussian-process and hybrid-model track (0.28, experimental)

- [x] The `engineering.aerospace` package: liquid engines, solid motors, thermoacoustic
  stability, planar ascent with dispersion, engine and vehicle reliability,
  conjunction probability and atmospheric entry with heat-shield sizing,
  with a guide and a lab (ADR-0145).
- [x] The inverse heat conduction problem for thermal-protection systems
  (ADR-0145).
- [x] Regenerative nozzle cooling, debris penetration risk and
  local-approximation MCMC for expensive forward models (ADR-0145).
- [x] Probabilistic shell buckling against the SP-8007 knockdown and
  calibration of field-valued simulators (ADR-0145).
- [x] Engine health monitoring with prognostics and thermocouple placement
  for heat-flux reconstruction (ADR-0145).
- [x] Latent force models and two aerospace laboratories (mission risk,
  hot-fire test campaign) (ADR-0145).
- [x] Turbopump cavitation risk and post-flight entry reconstruction
  (ADR-0145).
- [x] Orbital lifetime and disposal compliance; nonlinear multi-fidelity
  Gaussian processes (ADR-0145).
- [x] Structural model updating from modal data and ascent wind loads
  (ADR-0145).
- [x] Attitude estimation with pointing budgets and spacecraft thermal model
  correlation (ADR-0145).
- [x] Spacecraft power budgets and inertia identification (ADR-0145).
- [x] Reentry casualty risk and GP telemetry anomaly detection (ADR-0145).
- [x] Transitional MCMC with model-class selection, time-variant
  reliability (PHI2, first passage) and reliability sensitivities
  (ADR-0145).
- [x] Advanced and fully Bayesian Gaussian processes, Kennedy-O'Hagan
  calibration with an emulator, reduced-order and physics-informed hybrid
  models (ADR-0145).
- [x] Bit-identical speed-ups of the linear-algebra, GP and sampling hot
  paths with equivalence tests (ADR-0145).

## Applied-mathematics track (experimental)

- [x] Verified numerics: intervals, Taylor models, flows and existence proofs (ADR-0619).
- [x] Taylor integrator and nonlinear dynamics with the restricted three-body problem
  (ADR-0620).
- [x] Geometric integration, backward error analysis and normal forms (ADR-0621).
- [x] Optimal control from collocation to covariance steering (ADR-0622).
- [x] Conic and polynomial optimization with certificates; regions of attraction
  (ADR-0623).
- [x] Tensor trains and a surrogate for many inputs (ADR-0624).
- [x] Stochastic dynamics: systems of equations, rare events, stability (ADR-0625).
- [x] Chebyshev series, boundary value problems, goal-oriented finite elements
  (ADR-0626).
- [x] Certified propagation of uncertainty (ADR-0627).
- [x] Results of the new areas that do not depend on the units (ADR-0628).
- [x] Tensor mathematics: operators, solvers, decompositions, dynamics, densities, equations,
  functions with a proved error, geometric tensors and systems with uncertain parameters
  (ADR-0629 to ADR-0636); reports in
  [research/tensor-mathematics](research/tensor-mathematics/README.md).
- [x] Lie groups, operators, sets and what follows from them: laws and filters for attitudes,
  Koopman operators, large linear systems, reachability, barriers, topology, media and memory
  (ADR-0637 to ADR-0669); reports in
  [research/groups-and-operators](research/groups-and-operators/README.md).
- [ ] An independent review of the new areas, and promotion of the names that proved
  useful from experimental to provisional.
- [ ] Contracts for the new public functions in the YKN registry.

## Beyond the current scope

Extensions recorded in the decision records as possible future work. They
are not commitments of the roadmap above.

- Probabilistic programming: elimination on general discrete graphs,
  higher-order or coupled Markov chains other than through a joint state,
  pseudo-priors adapted during sampling, and reversible-jump moves
  (ADR-0088).
- Tabular reinforcement learning (ADR-0126); the verified sources of
  `research/literature-gaps-2026.md`, Section 4.
- Translation of the text inside Matplotlib figures (ADR-0085).
- Applied mathematics: averaging of stochastic equations with fast parts (ADR-0625),
  time-dependent and three-dimensional finite elements (ADR-0626), exponential and power cones
  (ADR-0623), problems with several phases and impulses in optimal control (ADR-0622), the
  splitting of Wisdom and Holman for planetary systems (ADR-0621).
- Groups and operators: the equation of Hamilton and Jacobi for reachable sets, systems that switch
  between equations, viability of nonlinear systems, elastic media, noise with a memory; see
  [research/groups-and-operators/LIMITATIONS](research/groups-and-operators/LIMITATIONS.md).
- Tensor mathematics: a proved probability from more than moments, ranks chosen for one
  quantity, reachable sets and transfer operators in train form; see
  [research/tensor-mathematics/RESEARCH_OPPORTUNITIES](research/tensor-mathematics/RESEARCH_OPPORTUNITIES.md).

## Measurement and experimental-science track (experimental)

The plan is in [research/measurement-roadmap](research/measurement-roadmap/00_START_HERE.md);
the state of each work package is in the
[progress ledger](research/measurement-expansion-progress.md).

- [x] First vertical slice: units, scale types, scoped measurement sources,
  seeded run order, CSV records, OLS, Deming and York calibration, inverse
  prediction, held-out level, conformity decision, value of a calibration
  against repeats, JSON and Markdown report (ADR-0146).
- [ ] Remaining P0 work packages 01-09.
- [ ] P1 work packages 10-16 and the release package 17.


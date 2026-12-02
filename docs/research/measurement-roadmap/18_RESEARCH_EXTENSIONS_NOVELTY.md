# 18 — Research directions, advanced extensions and novelty protocol [P2]

Implement these only after the P0 and P1 vertical workflows are verified. Each direction combines established ideas, and none is asserted to be novel. The objective is publishable mathematical and computational contributions with honest baselines, not inflated API counts.

## R-A. Joint measurement and calibration design

**Formulation.**

- The action is `d = (sensor configuration, calibration allocation, physical conditions, sampling)`.
- The belief is over the physical theta and the nuisance phi, with an observation chain that includes shared and dynamic errors.
- Optimize goal-oriented information (R30a, R30b) or net EVSI (14) under resource and feasibility constraints.

**Comparisons.** Fixed-sensor design, naive independent-noise OED, the full joint baseline and the proposed method, under equal budgets.

**Research question.** When does marginalizing the nuisance, or explicitly buying better calibration, change the preferred experiment?

- The exact linear-Gaussian case is already visible in the fixtures: repeats saturate (FX-12-EIG-SHARED-OFFSET), and a calibration can dominate (FX-14-CAL-VS-REPEATS).
- Derive the general linear-Gaussian conditions, and characterize information saturation and costs.
- Extend to nonlinear, heteroscedastic, quantized and dynamic measurements only when the baseline is correct.
- Evaluate across multiple families, including cases where the standard design is already optimal.

## R-B. Dynamic measurement-aware observability and experiment design

Design sampling, excitation and sensor bandwidth jointly with physical identifiability and the goal quantity.

- Analyse the Jacobian of the full observation operator, and distinguish plant dynamics from sensor response.
- Derive the Fisher information for linear Gaussian state-space models with shared nuisance. Compare time- and frequency-domain criteria with exact small cases.
- Investigate when finite sensor bandwidth (10 B) creates practically unidentifiable directions even when the ideal state is observable. The profile-likelihood classification of R133 is the diagnostic.
- Benchmark thermal, IMU and modal systems. Compare naive ideal-sensor design with dynamic-aware design using held-out trajectories, decision loss, estimator bias and cost.
- Respect externally specified admissible design constraints.

## R-C. Efficient Bayesian design and sequential policies

**Estimators.**

- Use the multifidelity, QMC, control-variate, importance-sampling and surrogate/posterior diagnostics already in Stats-Lab to reduce EIG and EVSI computation.
- Establish the estimator target, bias and variance, coupling and assumptions. Nested estimators have known rate results (R178), and the review of R140 lists current estimators.
- Derive the cost-normalized error, and confidence in design rankings.
- Independent held-out evaluations prevent the optimizer's curse.

**Comparisons.** Nested Monte Carlo (R178), contrastive bounds, Laplace (R139), an exact tiny reference and the candidate method. Vary inner and outer budgets, posterior modes and model errors.

**Policies.** Deep adaptive design (R31) or policy learning is optional, after a reproducible myopic and finite-horizon baseline. Compare training cost plus inference cost, and out-of-distribution failure. Do not promise asymptotic exactness from empirical convergence alone.

## R-D. Measurement-aware model discrimination

Given competing physical models with discrepancy and uncertain sensors, optimize information on the model index or the reduction of expected decision loss.

- Distinguish fit from identifiability. Use proper priors for evidence, and marginalize calibration uncertainty.
- **Tests:**
  - false model selection and prior sensitivity under known synthetic models;
  - model misspecification, with the truth outside the candidates;
  - held-out independent measurements and different noise regimes.
- A good discriminator is not necessarily a good parameter design.
- Use the current TMCMC/SMC evidence with robust checks, and document instability and inability to distinguish models. Discrepancy confounding (R131, R132) is the main threat.

## R-E. Correlated functional uncertainty at scale

**Structure.**

- Build structured covariance: diagonal plus low rank, block, Toeplitz where stationary, and sparse factors.
- Build measurement-source DAG operators.
- Exploit low-rank goal sensitivity, randomized traces with error estimates, and streaming Monte Carlo.

**Targets.** Correlated satellite radiance (R155), time histories and fields.

**Evaluation.**

- Compare dense exact small cases with the memory and runtime of large cases.
- Evaluate the coverage of functional summaries and joint regions.
- Distinguish covariance approximation bias from Monte Carlo error, and provide residual diagnostics and failure guards.
- Consider optional compiled backends through the existing backend interfaces, not duplicate arbitrary dependencies.

## R-F. Empirical tests of quantitative structure

Representational theory (02 C, R38a, R156) states testable conditions for when an attribute supports interval-scale measurement. One example is double cancellation in two-factor additive conjoint structures.

- Build a diagnostic that tests such conditions on a two-factor table with measurement error, using a stated probabilistic model.
- Report the diagnostic as evidence about the declared scale type, never as proof.
- Michell (R157) and Mari, Wilson and Maul (R158) frame what such a test can and cannot establish.

This direction is relevant to rating scales used as measurement systems (06 F).

## Novelty and publication protocol

1. **Question and literature.**
   - Formulate a precise research question, mathematical target, existing limitations and a falsifiable hypothesis.
   - Search the literature in metrology, inverse problems, OED, information theory and aerospace applications. Log search queries, date, databases, papers, DOI, source read and closely related methods.
   - Avoid "never done" without an extensive search, and recheck the current literature before claiming novelty.
2. **Smallest new element.**
   - Identify it: an estimator, objective, theorem, approximation, design strategy or demonstrable engineering insight. A combination of existing functions may be useful software but is not a new algorithm.
   - Derive it from first principles and cite related work. Use counterexamples and failure conditions.
   - If no proof is available, state an explicit empirical hypothesis.
3. **Study protocol.**
   - Use the MethodLab ADEMP-style protocol (R26): aims, data-generating mechanisms, estimands, methods, performance measures, predeclared seeds and budgets.
   - Separate tuning from evaluation. Use equal cost, an independent oracle, uncertainty in differences and multiple-comparison control.
   - Include adversarial cases and cases where the baseline wins. Report all outcomes, not just improvements.
4. **Deliverables.**
   - Reproducible experiments, a reference implementation, independent tests, figures, machine-readable results, data provenance and limitations.
   - Prepare a paper only when the evidence supports a contribution. Distinguish a software article, a methods paper and an application paper.
   - Do not invent real experiments, institutional endorsements or accreditation.

A research outcome may be negative, and that is acceptable. A verified result showing when extra calibration is more valuable than additional samples could be more useful scientifically than ten new unvalidated functions.

**Sources:** R26, R30a, R30b, R31, R38a, R131, R132, R133, R139, R140, R155, R156, R157, R158, R178.

# 11 — Measurement-aware sensor fusion, inverse problems and identifiability [P1]

## Goal

Use real measurements to infer latent physical states and parameters, while estimating nuisance calibration and environmental effects. Extend the observation adapters; do not build independent filtering or MCMC engines.

Reuse:

- `inverse/observation_laws*`, `inverse/gauss_newton`, the spectral diagnostics, `profile_likelihood` and `InverseStudy`;
- `inverse.filtering` and data assimilation;
- `uq/validation/koh_emulator` and `functional_calibration`.

Background sources: Kaipio and Somersalo (R135) for statistical inverse problems, Bar-Shalom, Li and Kirubarajan (R130) for estimation and filter consistency, Kennedy and O'Hagan (R131) for calibration with model discrepancy.

## Model and inference

The joint posterior is

`p(theta, phi, delta, x | z, d, c) ∝ p(z | theta, phi, delta, x, d) p(c | phi) p(theta, phi, delta, x)`,

where c is the calibration evidence, phi the instrument parameters and delta the model discrepancy.

**Calibration evidence.** If the posterior from c is used as the prior for the experiment, do not include the likelihood of c again. Assume conditional independence only where it is justified.

**Correlated and time-series likelihoods.**

- Latent state transitions and shared calibration or drift make likelihoods correlated. Augment the state or marginalize the covariance.
- For correlated Gaussian measurements, use whitening, the log-determinant and a correctly normalized likelihood.
- A singular covariance requires support-aware treatment.

**Other observation types.**

- For censored or quantized data, use the likelihoods of 04 and 05 E rather than least squares on displayed values.
- Handle missing values by restricting the likelihood, when that is valid. Never introduce artificial independent errors after filtering.
- Model controlled-input errors and timing uncertainty where relevant.

## Algorithms

### Static fusion

- BLUE/GLS for known covariance, and Bayesian fusion of prior and likelihood. Correlated sensors must not be counted twice.
- **Unknown cross-correlation.** For two estimates with unknown cross-correlation, use covariance intersection (Julier and Uhlmann, R129) with its stated consistency assumptions and a weight objective (trace or log-determinant). It is not a general optimal Bayesian result.

  The fixture FX-11-COV-INTERSECTION (P1 = diag(1, 4), P2 = diag(4, 1), trace objective) shows the trade-off:
  - covariance intersection uses weight 0.5 and returns 1.6 I;
  - fusion that wrongly assumes independence claims 0.8 I, half the defensible variance.

- Detect inconsistent sensors through whitened residuals, with the shared error modelled. Use a robust mixture only with a declared model.

### Dynamic fusion

- Existing KF/EKF/UKF, particle and ensemble filters and smoothers.
- Augmented bias, gain and drift states; asynchronous updates and sensor dropout.
- Distinguish smoothing from filtering. Use the correct model for state-dependent noise and nonadditive observations.
- **Consistency.** Use NEES only where truth is available, and NIS under its applicable distributional assumptions (R130). Account for serial dependence and finite-sample uncertainty.
- Never interpret a covariance of quaternion components as a small-angle attitude covariance without the transformation.

### Joint parameter and state inference

- Calibration uncertainty and discrepancy are inferred together. Provide posterior predictive checks, and compare profiled/MAP with posterior results.
- Separate the posterior on a latent quantity from the predictive distribution of new indications.
- **Discrepancy and identifiability.** The Kennedy-O'Hagan discrepancy (R131) is confounded with calibration parameters unless constrained. Brynjarsdóttir and O'Hagan (R132) illustrate with a simple example that ignoring model discrepancy gives biased and over-confident parameter estimates, and argue that physical parameters are learned correctly only when the discrepancy prior encodes real knowledge. Constrain it, use independent evidence, and report sensitivity to the prior.
- **Simulator error.** The approximation-error model (Kaipio and Somersalo, R170) accounts for discretization and model-reduction error of a low-fidelity simulator. It does not replace measurement uncertainty. It also guards against the inverse crime of generating and inverting data with the same discretization.

### Identifiability

- **Kinds.** Structural versus practical, and local versus global.
- **Rank.** Whitened, nondimensionalized Jacobian rank and nullspace. Justify the singular-value threshold by numerical scale, and distinguish rank from detectable signal.
- **Profile likelihood** (Raue et al., R133) for nonlinear ridges and multiple modes. A flat profile signals structural nonidentifiability; a profile that rises without crossing the threshold signals practical nonidentifiability.
- Posterior sensitivity to priors, likelihood-informed subspaces, averaging kernels and resolution.
- **Nuisance elimination.** Use the Schur complement when the nuisance block is invertible; otherwise use estimability and support checks.
- Do not declare global identifiability from local full rank. Distinguish numerical solver failure from physical nonidentifiability.

## Verification

1. **Shared reference** (FX-02-SHARED-REF).
   - Covariance-aware fusion gives variance 4.5 for the mean, while the naive independent calculation gives 2.5. The variance of the difference is 2.
   - Test duplicate-observation detection, singular covariance and conflicting estimates.
   - Covariance intersection under unknown correlation (FX-11-COV-INTERSECTION).
2. **Linear Gaussian inverse.**
   - Exact posterior through an independent dense formula. Compare sample moments with MCSE and the exact predictive covariance.
   - Sequential and batch posteriors are equivalent for conditionally independent data. Correlated observations require a conditional model.
   - Simulation-based calibration (Talts et al., R134) with independent prior draws and correct handling of rank ties.
3. **Offset and intercept confounding.**
   - Without independent calibration, a sensor offset and a physical intercept are identifiable only through their sum: rank deficiency and a flat profile (R133). A calibration anchor resolves one direction (FX-11-OFFSET-CONFOUNDING: singular values 3.16228 and 0 without the anchor, 3.24422 and 0.689248 with it).
   - Include a multimodal squared map, and distinguish a local Laplace fit from global sampling.
   - Show improvement only on stated cases, not as a guarantee.
4. **Kalman baseline.** For a random walk with process variance 0.04 observed in unit-variance white noise, the steady-state gain and posterior variance are both 0.180998. The prior variance is 0.221 (FX-11-KF-STEADY: 0.180998, 0.221). The Riccati iteration and the simulated filter error agree with these values; test the filter against them before any augmented or multi-rate variant.
5. **Multi-rate fusion.**
   - A synthetic trajectory with bias, drift and dropout. Compare the estimated state covariance with empirical errors over independent runs, and document NIS/NEES assumptions.
   - Report failure and divergence.
   - Compare incorrect independent processing with the joint model.
6. **Thermal and structural inverse adapter.**
   - Reuse the existing physical model, and account for dynamic sensor response.
   - Verify derivatives with independent finite differences and adjoint dot tests.
   - Hold out physical runs separate from calibration.
   - Cross-check a published reference forward model and posterior where available, and document it if the posterior is not reproduced.

Deliver:

- a shared observation-aware inverse interface;
- a fusion result;
- an identifiability report;
- a decomposition into calibration and physical discrepancy.

No new method is advertised as exact without a proof, or an explicit reference and its assumptions.

**Sources:** R129, R130, R131, R132, R133, R134, R135, R170.

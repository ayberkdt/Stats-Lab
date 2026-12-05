# 05 — Instrument calibration, errors-in-variables, inverse prediction and detection capability [P0]

## Scope and rationale

Calibration establishes the relationship between reference values and indications under stated conditions (R01). It is not adjustment, and it does not by itself demonstrate that an instrument is fit for purpose. Instrument calibration also differs from simulator calibration and from probabilistic-forecast calibration.

Read these sources:

- NIST measurement process characterization (R11) and force calibration (R12);
- errors-in-variables calibration with dark uncertainty (R13), and the notion of dark uncertainty (R75);
- the York family of straight-line fits (R23, R53, R54);
- the measurement-error monographs (R58, R59);
- Osborne's calibration review (R63) and Scheffé's statistical theory of calibration for many future measurements (R61).

Reuse the `stats.inference` regression, nonlinear least squares, inverse likelihoods, MCMC, covariance and profile methods. Do not create a second MCMC engine.

## A. Calibration data and model

**`CalibrationDataset`** fields:

- reference value and indication;
- reference covariance, including standards shared across runs;
- indication covariance and cross-covariance;
- unit, run direction, time and environment;
- instrument and reference IDs, and original certificate links;
- replicate structure and valid range.

Exact references are a declared limiting case, not the default.

**Calibration result** fields:

- coefficients and their covariance or posterior;
- residual and lack-of-fit diagnostics;
- domain and reference evidence;
- uncertainty propagation method;
- numerical condition, fit status and model version.

Multiple calibration epochs may share a standard. Fit the observation model in the physical direction (indication as a function of the reference). Inversion is a separate operation (section C).

## B. Regression ladder

### 1. OLS, WLS and GLS

- OLS is the baseline: exact x, independent equal-variance y.
- Weighted least squares handles known heteroscedastic y; GLS handles a full y covariance.
- Solve whitened systems with QR or SVD. Avoid forming normal equations for poorly conditioned fits.
- Distinguish absolute known variances from relative weights, which require a residual-scale estimate.
- Report rank, degrees of freedom, leverage and residual structure.

**Choosing the model order.** GUM-5 Example 11 (R09b, read) fits parametric Fourier series of degree 1 to 15 to 38 boundary-pixel midpoints of a tumour section and computes the enclosed area. Three lessons for the library follow.

- **Criteria can disagree with the analyst.** AIC, AICc and BIC all select degree 2, while GUM-5 selects degree 6 from the plateau of the root-mean-square residual, because degree 2 misses a visible feature of the outline. The library reports the criteria, the residual sequence and the chosen order with its stated reason; it does not pick silently.
- **State the criterion convention.** The AIC and BIC printed in Table 11.1 are about half of what the formulas stated in 11.3.9 give with the printed residuals (AIC 76.51 instead of 38 for degree 1, FX-05-GUM5-EX11: 76.51); the AICc ratio rises from 0.50 to 0.67. No single convention reproduces both of the example's tables. The selected order is the same either way, but a library must print the formula it uses.
- **Fix the orientation.** The area formula (11.4) returns minus the area for a counterclockwise boundary (FX-05-GUM5-EX11: -18.8496, 18.8495), so the boundary orientation is part of the model.

The crude alternative, inner and outer pixel areas 47 and 85 taken as rectangle limits, gives 66 with u = 10.97 (FX-05-GUM5-EX11: 66.0, 10.97). The Monte Carlo result over pixel positions gives u = 1.6, which reflects the information that the smooth-curve model adds.

### 2. Deming regression

With a constant variance ratio `lambda = sigma_y² / sigma_x²`, the slope is

`b = (Syy - lambda Sxx + sqrt((Syy - lambda Sxx)² + 4 lambda Sxy²)) / (2 Sxy)`.

When `lambda Sxx` dominates, evaluate the algebraically equal conjugate form `b = 2 lambda Sxy / (lambda Sxx - Syy + sqrt(...))` to avoid cancellation. Handle the vertical-line cases explicitly. The fixture FX-05-DEMING (slope 0.973055 at lambda = 1, 0.967332 as lambda grows, equal to the OLS slope 0.967332) checks three properties:

- lambda = 1 gives the first principal axis;
- exchanging the axes with the reciprocal ratio gives the reciprocal slope;
- the limit lambda → ∞ gives OLS. On this dataset the naive formula retains only about four correct digits at lambda = 1e12, about eight at 1e9 and eleven at 1e6.

If the ratio is unknown, estimate it from independent repeats or a prior, or else report nonidentifiability. Do not assign an arbitrary ratio.

Published case: NIST TN 1900 E16 (R160, read) fits the oxygen triple-isotope relation by Deming regression with equal error variances, on 24 rock samples. The slope is 0.5253, and a pairs bootstrap gives u = 0.0018 and the interval 0.5219 to 0.5289 (FX-05-TN1900-E16: 0.525331, 0.0018, 0.52186, 0.52892). OLS agrees to four digits because the points lie close to a line. The equal-variance assumption is part of the model and is recorded.

### 3. York regression and orthogonal distance regression

York regression handles paired heteroscedastic, correlated reference and indication errors. Implement the unified equations of York et al. (R23), which coincide with Williamson's solution (R54) and extend York (R53). Cross-point correlations require a generalized errors-in-variables model, not a per-point York shortcut.

The classic test case is Pearson's data (R55) with York's weights (FX-05-YORK-PEARSON: slope -0.48053, intercept 5.4799, unscaled standard errors 0.0580 and 0.2950). Cantrell (R56, Table 2, read) prints the same slope and intercept with standard errors 0.0706 and 0.359. Those values are the York standard errors multiplied by `sqrt(S/(n - 2))`, where S is the minimized objective (FX-05-YORK-PEARSON: reduced chi-square 1.48329).

**Convention trap.** Both conventions are in use. The API must return both, or name the one it returns. An implementation tested against only one convention will appear 22 % wrong against the other.

Wehr and Saleska (R57, Sections 3.1 to 4.1, read) show by simulation that the York solution is the least biased of the common straight-line methods. Ordinary least squares and geometric-mean regression can be strongly biased when the x errors are not negligible. The article page announces a corrigendum that has not been read: read it before citing numbers from that paper.

**Orthogonal distance regression** handles a general nonlinear `z = h(x, phi)` with latent reference values:

- Minimize the joint Mahalanobis distance with reference and response covariance.
- Distinguish functional errors-in-variables (fixed latent x) from structural errors-in-variables (a distribution on latent x) (R58, R59).
- Profile the nuisance x, and use a trust region with exact derivatives where possible.

### 4. Official example: least-squares calibration and prediction outside the range

GUM H.3 (R03, read) calibrates a thermometer at eleven points between 21 and 27 °C. Its slope and intercept correlate at -0.93, and it predicts the correction at 30 °C, outside the calibrated range (FX-05-GUM-H3: intercept -0.1712 with u 0.0029, slope 0.00218 with u 0.00067, correlation -0.93, correction at 30 °C -0.1494 with u 0.0041, minimum-variance temperature 24.0085 °C).

This is the minimal acceptance test for the calibration-to-prediction adapter: coefficient covariance, prediction uncertainty with the correlation term, nine degrees of freedom, and an extrapolation flag on the result.

### 5. Official example: two-point calibration and repeated interpolation

GUM-5 Example 1 (R09b, read) is the minimal calibration case:

- a straight line through two certified points, used forward;
- its exact first-order uncertainty, GUM-5 formula 1.17, at the certificate temperature 25 °C (FX-05-GUM5-EX1: pH 7.00023 with u = 0.004083);
- a second interpolation across temperature.

It is the first test of the two-stage model (calibration coefficients with their covariance, then prediction) against the single-stage model; the two must agree exactly. The example also shows how a correlation choice changes the result (02 B). Four printed statements are inconsistent and must not be used as oracles:

- a final pH of 7.0109, where its own steps give 7.00435;
- u = 0.0041 at 23.7 °C, while its stated independence gives 0.0032;
- a sensitivity remark (1.10.2.2) whose 0.0040 arises from zeroing the potential uncertainties on the single-temperature data, not the pH-standard uncertainties as stated (FX-05-GUM5-EX1: 0.00404);
- a resolution argument that only holds if the display unit is mV rather than V.

### 6. Official example: nonlinear calibration used for many predictions

GUM-5 Example 13 (R09b, read) uses one calibration of a platinum resistance thermometer (R0, A and B, with A and B correlated at -0.959) to infer ten temperatures. The outputs are all ten temperatures with their full covariance (FX-05-GUM5-EX13: standard uncertainties from 0.001826 °C at 0 °C to 0.008922 °C at 31 °C). The fixture reproduces the 10 × 10 covariance and every printed correlation. Two properties make it the natural test of the calibration-to-prediction adapter:

- the shared calibration correlates all predictions;
- the uncertainty grows sharply above 25 °C as the quadratic term extrapolates.

### 7. Official example: estimator choice is part of the model

GUM-5 Example 9 (R09b, read) calibrates a torque sensor against a reference with the zero-intercept line `Y = beta x`. Repeat standard deviations differ by an order of magnitude across the eight levels. Four answers are reproduced (FX-05-GUM5-EX9):

- OLS with LPU: 1.01065, u 0.001521, nu_eff 2.72;
- WLS with weights `1/u²(y_i)`: 1.00849, u 0.0007652;
- Bayesian posterior with a vague prior: 1.00921, sd 0.001063;
- Bayesian posterior with an informative prior: 1.00909, sd 0.0008736.

They differ by more than their uncertainties, so the estimator is part of the measurement model and must be recorded with the result. Formula (9.9) gives a WLS effective degrees of freedom of 13.3, but the printed WLS interval [1.0069, 1.0101] was computed with 14: with 13.3 its lower end rounds to 1.0068 (FX-05-GUM5-EX9: 13.3, 1.0069, 1.0101). Test the endpoints with 14 and the degrees of freedom with 13.3, each against its own printed digits. The Bayesian posterior is a product of scaled t densities (GUM-5 eq. 9.17) and needs only one-dimensional quadrature. That makes it a good first Bayesian calibration target before the general errors-in-variables posterior below.

### 8. Official example: errors-in-variables analysis function

NIST TN 1900 E17 (R160, read) reworks the ISO 6143 gas-analysis example: nitrogen amount fractions of a blank and seven standards, each with an uncertainty, against detector responses that also have uncertainties.

- TN 1900 drops the intercept because its uncertainty is three times its estimate. The slope minimizes the weighted sum over both coordinates. Profiling out the true responses reduces this to `S(beta) = sum (x_j - beta r_j)² / (u(x_j)² + beta² u(r_j)²)`, a one-dimensional problem.
- The fixture reproduces beta = 2.428724e-5, S = 6.16515 and all sixteen fitted true values (FX-05-TN1900-E17: 2.428724e-05, 6.16515).
- A parametric Monte Carlo run gives u(beta) within 5 % of the published 2.3389e-8, and predictions of 1.7001 and 8.9863 µmol/mol for two unknown mixtures.

The library offers the profiled criterion as the reference implementation of the ISO-type criterion. The intercept decision is a recorded model choice, not a silent default.

Published case with finite degrees of freedom: NIST TN 1900 E18 (R160, read) assigns SO2 amount fractions with the Guenther-Possolo criterion. In this criterion the ratio uncertainties enter through a Student-t log term with 9 degrees of freedom instead of a squared residual.

- The boxplot rule removes two of the 21 ratios for cylinder C05.
- The result is 49.52 µmol/mol. With the stability term the standard uncertainty is 0.20 and the symmetric 95 % interval runs from 49.13 to 49.91 (FX-05-TN1900-E18: 49.5169, 0.1962).
- The calibration part alone computes to about 0.06, which is consistent with that total (a total that rounds to 0.20 allows 0.044 to 0.077). The printed 0.12 is not: combined with the stability term it would give 0.22 (FX-05-TN1900-E18: 0.0578, 0.2247).
- An outlier rule that removes data is part of the measurement procedure and is recorded with the result.

### 9. Bayesian errors-in-variables

The joint posterior is `p(phi, x_true, noise, shared | x_ref, z) ∝ p(x_ref, z | x_true, phi, noise, shared) p(...)`.

- Define a proper prior when evidence or model comparison is used.
- State the sensitivity to the x prior, to reference uncertainty and to the calibration range.
- Use the existing NUTS, TMCMC or pCN where compatible. Report ESS, R-hat where applicable, MCSE and posterior predictive diagnostics.

**Dark uncertainty** (R13, R75) is extra variance justified when independent calibration evidence disagrees beyond its stated uncertainties.

- Distinguish a shared offset from excess spread between references.
- Fit it with identifiable data and a prior sensitivity study.
- Do not inflate uncertainty merely to force agreement. The consensus estimators of 06 E are the same mathematics.

### 10. Nonlinear and multichannel calibration

- Model families: polynomial, saturating curve, and physically monotone spline with constraints and derivative checks.
- Multichannel terms: matrix gain and offset, cross-axis terms, temperature dependence and hysteresis branches.
- Check parameter rank, curvature, model-selection uncertainty and calibration drift across sessions.
- Hold out reference levels to test interpolation. Extrapolation is flagged even when a number can be computed.
- Provide a traceable correction, not adjustment instructions.

## C. Inverse prediction

### C1. Point estimate and first-order uncertainty

For the linear model `z = a x + b`, the inverse is `x = (z - b) / a`. Its gradient with respect to `(z, b, a)` is `(1/a, -1/a, -(z - b)/a²)`. Include the coefficient covariance and any new-observation or reference cross-covariance.

The fixture FX-05-INVERSE (x = 3, first-order uncertainty 0.136839, Monte Carlo at full size 0.1382) checks two things:

- first order is exact in the small-uncertainty limit;
- first order is low by about 1 % at realistic size because of curvature in `1/a`. The library reports that gap rather than hiding it.

### C2. Classical, inverse and Bayesian estimators

Three estimators exist and none dominates:

- **Classical estimator:** regress z on x and invert, as above (Eisenhart, R64).
- **Inverse estimator:** regress x on z directly (the Krutchkoff controversy, reviewed in R63). It can have smaller mean squared error near the centre of the calibration range, and it is biased at the ends.
- **Bayesian estimator:** posterior for x (Hoadley, R65). It depends on the prior for x, which must be declared.

Offer the classical estimator by default, the Bayesian estimator with a declared prior, and the inverse estimator only as a labelled alternative.

### C3. Confidence sets for a ratio

Use Fieller confidence sets (R27b) under stated normal or t approximations. With leading coefficient `A = den² - t² v22`, the set is one of four shapes (FX-05-FIELLER):

- a bounded interval when A > 0;
- a single ray when A = 0;
- two disjoint rays when A < 0 and the discriminant is positive;
- the whole line when A < 0 and the discriminant is not positive.

It is never empty for a valid covariance, because the point estimate always satisfies the defining inequality. Never truncate a Fieller set to finite display limits.

Gleser and Hwang (R66) prove that for most linear and nonlinear errors-in-variables models and for the inverse regression (calibration) problem no confidence interval for the key parameter has both positive confidence and finite expected length. Unbounded sets are therefore a property of the problem, not of Fieller's method. Document this in the API.

**A real case: the ballistic limit of body armour** (NIST TN 1900 E27, R160, read). Fifteen shots give a logistic regression whose ratio `v50 = -alpha/beta` is the measurand.

- The estimate is 410 m/s, with u = 16 m/s by the delta method and 16.7 m/s from the robust scale of the exact bootstrap (FX-05-TN1900-E27: 410.287, 16.15, 16.74).
- The slope has z = 1.45. The 95 % Fieller set is therefore unbounded, and so is the 95 % profile-likelihood set: the log-likelihood drop never reaches its threshold 1.92, i.e. the likelihood-ratio statistic stays below 3.84 (FX-05-TN1900-E27: 1.454, 1.273, 1.921).
- The parametric bootstrap has only 2^15 outcome patterns, so it can be evaluated exactly. 11 % of its probability lies outside the tested velocities, and its percentile interval is 326 to 484 m/s, not the printed 360 to 460 m/s.

The library reports such a case as "not bounded at the requested level". A finite u computed from the curvature at the estimate is not a confidence statement.

### C4. One calibration, many future predictions

A single calibration used for many future predictions needs multiple-use intervals. Scheffé (R61) states the operating characteristic of his calibration intervals through a law of large numbers. Lieberman, Miller and Hamilton (R62) give unlimited simultaneous discrimination intervals for an arbitrary number of future observations, with the property that at least 100P % of the intervals contain the true values with confidence 1 - alpha. Neither promises that every interval covers, and pointwise intervals applied repeatedly give neither guarantee. Expose `multiple_use=None|(P, alpha)` and state in the result which procedure and guarantee hold.

### C5. Nonlinear and bounded cases

- Use posterior pushforward or an inverse likelihood with an explicit prior. These are not always equivalent, particularly for nonlinear models and bounded x.
- Avoid double counting uncertainty between the calibration posterior and the source graph.
- A non-monotone inverse may have several branches. Return the candidates or the posterior modes, never an arbitrary root.
- **Official example: inverting a cubic** (NIST TN 1900 E7, R160, read). A thermistor is calibrated against a platinum resistance thermometer with a cubic `I = c(T)`. Nested F tests keep degree 3 over degree 2 (p = 0.0024) and do not add degree 4 (p = 0.0868).
  - For the reading 27.68 °C the cubic has three real roots, -135.14, 27.54 and 170.58 °C (170.57 printed, from the rounded coefficients). Only 27.54 °C lies in the calibrated range (FX-05-TN1900-E7: 0.0024, 0.0868, 27.5411).
  - The analysis function selects the root by the calibrated range, and fails explicitly when no root or more than one root lies in it.

## D. Calibration design

Where should the reference levels go? For straight-line calibration, the variance of the inverse prediction at `x0` contains the term `(x0 - x_bar)² / Sxx`.

- **One prediction point.** The c-optimal design makes that term vanish by putting `x_bar = x0`, for example with masses `(1 ± x0)/2` at the two ends of a range scaled to [-1, 1] (R136, R175). At `x0 = 0.6` this gives a variance factor 1.00 against 1.36 for equal-weight ends (FX-12-COPT-CALIBRATION: 1.0, 1.36). At those masses the information matrix stays non-singular (FX-12-COPT-CALIBRATION: 0.64 is its determinant), so both coefficients remain estimable; the one-point design at `x0` is also c-optimal but singular.
- **Equal-weight end points** are D-optimal, and I-optimal over a symmetric prediction range.
- Every design that uses only the end points loses the check of linearity.

Expose the compromise explicitly as a design problem in 12:

- c-optimal or I-optimal over the prediction range;
- plus enough interior points for a lack-of-fit test;
- plus replicates for pure error.

The shared-reference fixture of 02 shows that repeating the same standard cannot reduce its shared error. Buying an independent reference can.

## E. Detection and quantification capability

A calibration result must say what the procedure can detect.

**ISO 11843 (R35).** Follow the series:

- part 1: terms, including the critical value of the response and of the net state variable, and the minimum detectable value;
- part 2: linear calibration with constant or linearly varying standard deviation;
- part 3: the critical value from repeated blank measurements without calibration data;
- part 4: the test that the minimum detectable value is below a given value;
- part 5: linear and non-linear calibration;
- part 6: Poisson-distributed signal and background (2025 edition, normal approximation, with an annex comparing it with the exact Poisson distribution).

**Other sources.**

- Currie (R36) distinguishes the decision level from the detection limit. The IUPAC nomenclature (R68) is the source for the terms.
- Hubaux and Vos (R67) derive decision and detection limits directly from the prediction bands of a calibration line. This is the natural extension once the inverse-prediction machinery of C exists.
- Weise et al. (R171) derive Bayesian characteristic limits (decision threshold, detection limit and coverage interval limits) for ionising-radiation measurements; ISO 11929-1 (R69; the 2025 third edition replaced the 2019 edition, and its text was not read) specifies characteristic limits for counting measurements of ionizing radiation. Implement them from R171 and check each formula against the edition in force before release. Offer them as a labelled alternative, not as the ISO 11843 procedure.

Read the parts before coding their estimators. The paid texts are not bundled. Where only the catalogue is available, derive the known-variance normal case independently and mark clause-level parity pending.

**Independent derivation for the fixture.** Assume a known blank standard deviation `s0`, a constant response standard deviation and slope `b`.

- A one-sided test at level alpha has the response critical value `y_C = z_(1-alpha) s0` above the blank mean.
- The net value detected with probability `1 - beta` is `x_D = (z_(1-alpha) + z_(1-beta)) s0 / b`.

Verify by simulation that the false-positive rate at zero net value equals alpha and the detection rate at `x_D` equals `1 - beta`, both within binomial MCSE over independent seeds (FX-05-LOD-NORMAL: s0 = 1, slope 2, alpha = beta = 0.05 give y_C = 1.64485 and x_D = 1.64485). With estimated `s0` and calibration coefficients, use the noncentral-t form from the source, not the known-variance formula.

**Quantification limit.** Define it by a user-stated target relative standard uncertainty of the net value, solved from the calibration uncertainty function. Do not hard-code a multiple of the blank standard deviation.

**Censored values.** Results below the critical value are reported as "not detected" together with the critical value. Downstream likelihoods treat them as censored, using the existing `inverse.CensoredGaussianLaw`. Never substitute the detection limit, half of it, or zero for a censored value (Helsel, R70, catalogues the bias each substitution causes).

**Exact Poisson posterior.** NIST TN 1900 E25 (R160, read) reworks Student's 400-region yeast count. With the Jeffreys prior the posterior is a gamma distribution: mean 4.68 cells per region, u = 0.11, 95 % interval 4.47 to 4.90 (FX-05-TN1900-E25: 4.6813, 0.1082, 4.472, 4.896). The chi-square goodness of fit does not reject the Poisson model (p = 0.82). This exact case anchors the count-data path without Monte Carlo noise.

**Poisson fixture (part 6 case).** Take the exact critical count from the background Poisson distribution by enumeration and compare it with the normal approximation the standard uses. Report the actual false-positive probability, which differs from alpha because counts are discrete. At background mean 10 the two agree (FX-05-LOD-POISSON: c = 15, actual false-positive 0.0487404). At background mean 4 the exact rule uses c = 8 with actual false-positive 0.0213634, while the normal rule detects above 7 and has actual false-positive 0.0511336, above the nominal level (FX-05-LOD-POISSON).

## F. Verification and deliverables

- **Analytic and linear fits.**
  - Closed-form fit to exact references with known slope and intercept.
  - GLS fixture computed by an independent dense solve.
  - Unit scaling and axis-swap invariance.
  - Deming with noise on both axes: Monte Carlo bias compared with OLS across fresh seeds. Report MCSE; do not require one method to win every seed.
  - York against FX-05-YORK-PEARSON under both standard-error conventions.
- **Nonlinear and limiting cases.**
  - Nonlinear ODR against SciPy ODR as a development-only oracle: compare objective, gradients and convergence, not only coefficients.
  - The errors-in-variables limit where reference variance tends to 0 reproduces the known-x fit.
  - A shared-standard error floor survives repeated references.
  - Inverse-prediction covariance against direct draws of a, b and z (FX-05-INVERSE); a shared reference is tested separately (FX-02-SHARED-REF).
  - A near-zero slope yields an unbounded Fieller set (FX-05-FIELLER).
  - Reject impossible covariance, nonfinite weights, rank-deficient data and ambiguous monotone branches.
- **External examples and coverage.**
  - Reproduce NIST public calibration data with certified values (R22), both stored with SHA-256 digests in `data/external/strd/`:
    - Norris, a straight-line calibration of ozone monitors (FX-05-STRD-NORRIS: 36 observations, certified slope 1.00211681802045 and intercept -0.262323073774029, residual standard deviation 0.884796396144373);
    - Pontius, a quadratic load-cell calibration (FX-05-STRD-PONTIUS: 40 observations, three certified coefficients).

    Require the log relative error threshold stated in the fixture and report the achieved value. Confirm redistribution terms before copying the files into the repository.
  - Run at least one calibration coverage study with a declared true parameter, independent simulated datasets and binomial MCSE.
  - Distinguish a coefficient interval from a calibration prediction interval for a new sample, and single-use from multiple-use intervals.
- **Downstream adapter.** Implement an adapter from the calibration result to `MeasurementChain` and the source graph, so that downstream design uses posterior calibration information rather than the original specification uncertainty plus the posterior.
- **Outputs.**
  - Calibration chart, residuals against reference and environment, uncertainty envelope, validity range, and a table with the correlated terms.
  - Tutorial from reference acquisition to inverse prediction and certificate export.
  - Equations and sources in the registry, with limitations recorded.

**Sources:** R01, R03, R09b, R11, R12, R13, R22, R23, R27b, R35, R36, R53, R54, R55, R56, R57, R58, R59, R61, R62, R63, R64, R65, R66, R67, R68, R69, R70, R75, R136, R160, R171, R175.

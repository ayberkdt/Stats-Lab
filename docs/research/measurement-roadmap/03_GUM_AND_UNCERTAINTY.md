# 03 — Multivariate, implicit and nonlinear measurement uncertainty [P0]

## Reuse and references

Extend `uq/budget.py`; do not build a parallel scalar budget. Inspect the existing Monte Carlo, adaptive stopping, distributions, covariance and regularization modules.

Read these sources:

- the GUM family: R03 (JCGM 100), R05 (JCGM 101), R06 (JCGM 102), R08 (GUM-6), R09 (GUM-1);
- the 2026 nonlinearity amendment R04 and the GUM-5 examples R09b. Both have Crossref records dated 2026-06-30.

Catalogue the exact supported cases and equations.

**What Amendment 1 (R04, read) changes.** It is short:

- It adds NOTE 1 to clause 4.1.4 of the GUM. When the nonlinearity of f is significant, use the Monte Carlo method of JCGM 101, or include higher-order Taylor terms in the estimate. For independent, normally distributed inputs, the next term added to the estimate is `0.5 sum_i (d²f/dx_i²) u²(x_i)`, and equation (H.10) generalizes it to non-independent normal inputs.
- It rewrites the first paragraph of the end-gauge example H.1.7: the estimate is unaffected and two second-order variance terms are added.

The second-order variance terms themselves are those of the NOTE to GUM clause 5.1.2 (R03, read). For independent normal inputs, `sum_i sum_j [0.5 (d²f/dx_i dx_j)² + (df/dx_i)(d³f/dx_i dx_j²)] u²(x_i) u²(x_j)` is added to the first-order variance. This expression contains the linear-cubic term that a plain quadratic Taylor model omits.

Implement and cite these exact expressions, label which one is used, and do not call any other second-order scheme amendment-conformant.

Practical worked examples with full inputs are in NIST TN 1900 (R160); NIST TN 1297 (R169) gives the NIST guidelines for evaluating and expressing uncertainty. Possolo and Iyer (R161) survey the concepts, and Willink (R166) discusses interpretation.

## A. Vector propagation

For `y = f(x)`, `mu_y ≈ f(mu_x)` and `Sigma_y ≈ J Sigma_x J^T`. Return:

- the vector estimate and full covariance;
- marginal standard uncertainties and covariance/correlation diagnostics;
- sensitivities and group contributions.

**Derivatives.** Supply them through existing AD or analytic JVP/VJP. Use finite differences only with scale-aware steps and error checks.

**Singular inputs.** If inputs are singular PSD (for example an exact common reference), accept valid PSD without fictitious noise. GUM-5 Example 4 (R09b, read) is the official case: a gravimetric CO2/N2 mixture built from three structured input blocks.

- **Weighings:** the transferred masses share one weighing.
- **Molar masses:** they share elements; CO and CO2 correlate at 0.9603.
- **Parent-gas compositions:** each sums to one.

The eight output amount fractions also sum to one, so their covariance is singular (FX-03-GUM5-EX4: 0.9603; smallest-to-largest eigenvalue ratio about 1e-16). Five printed values (y(H2O), u(CO2) and three correlations) do not reproduce and are not oracles.

**Large n.** Use factor or operator paths `(J L)(J L)^T`, and diagonal or trace estimates where justified. Report the MCSE of any stochastic trace, and do not form the full matrix when it is not requested.

**Contributions.** Implement source contribution decomposition including cross-terms. A signed cross-term is not a standalone variance. Attribution under correlation is convention-dependent: document the rule chosen, and do not force shares into [0, 1].

**Kragten finite differences** (R165) perturb each input by its own standard uncertainty. They are cheap but carry an O(u) bias from the one-sided step (FX-03-KRAGTEN: for `y = x1 x2 / x3` the analytic 0.03375 versus 0.0337490 from one-sided steps, and 0.0337500 from symmetric steps). Report the step convention and offer symmetric steps.

## B. Nonlinearity and implicit models

For a centered Gaussian perturbation with covariance S, the second-order Taylor results are:

- mean: `E[y_i] ≈ f_i(mu) + 0.5 tr(H_i S)`;
- covariance of the quadratic Taylor approximation: `J_i S J_j^T + 0.5 tr(H_i S H_j S)`.

This is not a complete expansion of the true covariance through order S² for a general nonlinear function: linear-cubic terms may matter. GUM-5 Example 7 (R09b, read) is the official demonstration. In a weight calibration with buoyancy correction, first-order propagation gives u = 0.05385 mg, while the second-order formula and Monte Carlo give 0.07492 mg and 0.07546 mg (FX-03-GUM5-EX7: 0.05385, 0.07492, 0.07546). Almost half of the second-order variance comes from the air-density × weight-density interaction, whose first-order sensitivities are zero. GUM-5 also states that the second-order mean correction and the second-order variance form a consistent pair; using the first-order estimate with the second-order variance is called inconsistent working. The API must apply both or neither. Non-Gaussian inputs need higher moments or Monte Carlo. Provide Taylor diagnostics, curvature measures, a Monte Carlo comparison at a declared tolerance and an explicit validity state. Do not imply that second order is always better (FX-03-SQUARE: for `y = x²` with x ~ N(1, 0.5²) the exact mean is 1.25 and the exact variance 1.125; first order gives 1 and 1; second order is exact because the model is quadratic).

**Where first order fails completely.** GUM-5 Example 16 (R09b, read) is the comparison loss of a microwave power meter, `dY = X1² + X2²`, at the matched point `x1 = x2 = 0`.

- First-order propagation returns estimate 0 and uncertainty 0.
- The exact result is a chi-square with two degrees of freedom: mean and standard deviation both 50e-6, and shortest 95 % interval [0, 149.787e-6] (FX-03-GUM5-EX16: 149.787).
- With input correlation 0.9, the standard deviation at the origin becomes 67e-6.
- The fixture reproduces all six cases of GUM-5 Tables 16.1 and 16.2.

Test the library at the origin, not only away from it: as GUM-5 16.3.5 points out, software checked only at non-zero inputs passes while failing in the most common practical condition.

JCGM 101 (R05, read) treats the same problem in 9.4 and prints the same analytic, first-order and Monte Carlo results. Its second-order (G2) intervals, however, centre the second-order u on the first-order estimate, for example [-98, 98] at the origin, where GUM-5's second-order estimate gives [-48, 148] (FX-03-GUM5-EX16: -98.0, 98.0, -48.0, 148.0). A first-order estimate paired with a second-order variance is the inconsistent combination that GUM-5 7.3.2 warns against. The library pairs an estimate and a variance of the same order.

**When is linearization enough?** GUM-5 Example 14 (R09b, read) gives a practical check: compare the exact and linearized models at the estimate plus or minus up to three standard uncertainties of the nonlinear input.

- For a decay correction with half-life 32.9 ± 1.4 a over 2.73 a, the largest difference is 0.01123 kBq, against u = 0.05411 kBq (FX-03-GUM5-EX14: 0.01123, 0.05411). The linearization is accepted.
- The relative uncertainty of the decay correction, 0.002448 here, is the indicator GUM-5 suggests watching, with about 1 % as the point at which to check.
- The clause text attributes the largest difference to the wrong side of the estimate; its table and the computation agree on the side.

Implement the check as a diagnostic that reports the table, not as a silent pass.

**Zero sensitivities are not zero contributions.** In the JCGM 101 mass calibration (R05, read, 9.3) every first-order sensitivity to the air density and the two weight densities vanishes at the estimates, so the first-order budget reduces to an additive model with u = 0.0539 mg.

- The product of the air-density and weight-density deviations contributes 0.052 mg, and the Monte Carlo u is 0.0755 mg (printed 0.0754), 40 % more (FX-03-JCGM101-MASS: 0.0538516, 0.0749635, 0.075495, 1.4).
- The quadratic terms of the note to GUM 5.1.2 recover 0.0750 mg, and the exact variance of the model gives 0.0755 mg.
- With delta = 0.005 the first-order intervals fail the JCGM 101 validation (distances 0.0451 and 0.0430) and the second-order intervals pass (0.0036 and 0.0015).

A library that flags only large sensitivities would miss this case. It should flag inputs whose first-order sensitivity is zero but whose mixed second derivatives are not.

**Implicit models.** For `F(y, x) = 0` with `F_y` invertible at the solution, `J = -F_y^{-1} F_x`, computed with linear solves, not an explicit inverse.

- Handle multiple roots through an explicit branch or physical constraint, a condition number, a residual tolerance and a failure count (FX-03-IMPLICIT: `y² = x` on `y > 0` at x = 4 with u(x) = 0.1 gives y = 2, dy/dx = 0.25, u(y) = 0.025).
- In Monte Carlo, report root failures and the mass outside the physical domain. Do not silently drop failures and then report the conditional distribution as if it were unconditional.
- Use the existing inverse and optimization protocols. Keep numerical solver tolerance separate from physical uncertainty.
- If there is no locally unique solution, return an unresolved state.
- The official implicit case is GUM-5 Example 13 (R09b, read), a platinum resistance thermometer with the parabolic model `(1 + A t + B t²) R0 - W RS = 0` (FX-05-GUM5-EX13: t = 20.0232 °C, sensitivity 0.3885 Ω/°C).
  - The explicit quadratic root loses about two digits to subtractive cancellation because B is of order 1e-7; GUM-5 therefore keeps the model implicit.
  - The lost digits matter when sensitivities are taken by finite differences of the naive root: the covariance error then reaches about 2e-4 relative and fails the fixture's tolerance. Use the conjugate form `2c / (-a - sqrt(a² - 4bc))`, or analytic or implicit derivatives.

## C. Distribution propagation and joint regions

**Sampling and convergence.**

- Reuse the named-seed adaptive Monte Carlo, and sample joint inputs including source scope.
- Validate the convergence of marginal mean, variance and quantiles with independent replicates and MCSE.
- Expose batch size, budget, stopping rule and stopping reasons.

The adaptive procedure of JCGM 101 clause 7.9.4 (R05, read) works as follows:

1. Set the number of meaningful digits `ndig`, normally 1 or 2.
2. Run batches of `M = max(J, 10^4)` trials, where J is the smallest integer at least `100/(1 - p)`.
3. After each batch h ≥ 2, compute for the estimate, the standard uncertainty and both interval endpoints the standard deviation associated with their average over the h batches: `s_y² = sum_r (y_r - y_bar)² / (h (h - 1))`.
4. Stop when twice each of these four values is at most the tolerance `delta = 0.5 x 10^l`. Here `u(y)` is written as `c x 10^l` with c an `ndig`-digit integer (clause 7.9.2), and `u(y)` uses all `h M` values so far.

The printed examples of 7.9.2 (FX-03-JCGM101-TOL: 0.000005 g, 0.00005 g and 0.5 K) are the unit test of the tolerance rule. Wübbeler et al. (R167) give a two-stage alternative, and Harris and Cox (R168) discuss implementation.

**Validating the GUF interval.** JCGM 101 clause 8, as applied in GUM-5 Example 6 (R09b, read), compares the GUF interval endpoints with Monte Carlo endpoints. The GUF is validated when both endpoint distances are within the numerical tolerance. FX-03-GUM5-EX6 covers three cases for `Y = X1 + X2 + X3 + X4`:

- **Four standard normal inputs:** the interval is ±3.91993.
- **Four unit rectangles:** the exact interval from the cubic B-spline is ±3.87941. The distance to the GUF is 0.04052, just below the tolerance 0.05, which is why GUM-5 reports one validating and one failing Monte Carlo run.
- **Fourth rectangle with standard deviation 10:** the GUF interval is ±19.891 against ±17.016 (distance 2.876, tolerance 0.5).

The library reports the distances and the tolerance, not a bare yes or no (FX-03-GUM5-EX6: 3.91993, 3.87941, 0.04052, 19.891, 17.016, 2.876).

**Intervals.** Use an exact quantile definition. Support equal-tailed and shortest contiguous intervals, and label multimodal highest-density sets separately.

**Same u, different intervals.** NIST TN 1900 E13 (R160, read) computes a thermal expansion coefficient, 1.73e-5 /K with u = 0.18e-5 /K. Replacing Gaussian inputs by t3 inputs with the same standard deviations leaves u unchanged. The 95 % interval shrinks from (1.38, 2.07) to (1.40, 2.05) and the 99 % interval grows from (1.27, 2.18) to (1.15, 2.30), in units of 1e-5 /K (FX-03-TN1900-E13: 1.383e-05, 1.4e-05, 1.275e-05, 1.154e-05). A coverage factor chosen from u alone cannot reproduce this, so the result records the input distributions.

**Linear does not mean Gaussian.** NIST TN 1900 E11 (R160, read) calibrates a microwave step attenuator with a linear model of nine independent inputs. The mismatch term is U-shaped and carries 79 % of the variance.

- The Monte Carlo result is 30.043 dB with u = 0.0224 dB, and the 95 % interval is 30.006 to 30.081 dB.
- The interval ±u covers only 61 % of the distribution, and ±2u covers 98.5 %.
- The shortest 68 % region consists of two disjoint intervals, and it does not contain the mean (FX-03-TN1900-E11: 0.794, 0.613, 2).

The library must not label mean ± u as a 68 % interval without checking the distribution, and it must be able to return a coverage region made of several intervals.

**When the moments do not exist.** GUM-5 Example 2 (R09b, read) measures benzo[a]pyrene by an internal standard, `mE = f AE / AISE mISE`. The two mean peak areas come from three joint injections, so JCGM 102 assigns them a bivariate t with `nu = n - N = 1` degree of freedom. The output then has a median and quantiles but no mean or standard deviation.

- The GUF gives 0.014 ng with u = 0.002 ng and the 95 % interval [0.009, 0.019] ng. The two input covariances raise the variance by 30 %.
- The Monte Carlo run keeps 93 % of the draws after rejecting negative values. Its median is 0.014 ng and its shortest 95 % interval is about [0, 0.032] ng, three times wider than the GUF interval.
- The standard deviations of ten Monte Carlo batches range from 0.41 to 3.36 ng (FX-03-GUM5-EX2: 0.002, 0.9322, 0.01416, 0.03205, 0.41, 3.36).

The library must detect this case (a t input with fewer than three degrees of freedom, JCGM 101 clause 6 note 2), refuse to report the Monte Carlo mean and standard deviation, and report the quantiles. The same example shows that the GUF (2 degrees of freedom for each mean area) and the Monte Carlo run (1 degree of freedom for the pair) do not use the same input knowledge.

**Joint regions.**

- For a joint Gaussian result, use the ellipsoid `(y - mu)^T S^+ (y - mu) <= chi2_{rank, p}`, restricted to the support.
- For non-Gaussian cases, use empirical joint coverage regions with independent calibration and validation, and simultaneous bands based on the maximum standardized deviation where applicable.
- Pointwise 95 % is not joint 95 % (FX-03-JOINT: two independent marginal 95 % intervals cover 0.9025 jointly; the 95 % ellipse uses the chi-square quantile 5.99146; a joint 95 % box needs a half-width of 2.23648 standard deviations).
- Shared inputs change the joint coverage factors. In JCGM 102 example 9.2 (R06, read), two outputs share a common input. The 95 % ellipse factor is 2.45 for Gaussian inputs, 2.38 when the common input is rectangular, and 2.28 when it is rectangular and dominant. The box factor falls from 2.21 to 2.15 and 1.87. The GUF box value 2.24 is a Bonferroni bound that holds for any dependence; the exact Gaussian value at r = 0.5 is 2.21. Correlation alone (Gaussian, r = 0.9) would give 2.11, and the rectangular shape does the rest (FX-03-JCGM102-ADDITIVE: 2.448, 2.2414, 2.2121, 2.108).
- Cover singular covariance, zero-variance coordinates and high dimensions.
- Return the region representation and its observed calibration coverage, not only a vector of marginal intervals.
- GUM H.2 (R03, read) is the classic case of several outputs computed from the same correlated inputs. Resistance, reactance and impedance have output correlations -0.5884, -0.4853 and 0.9925 (FX-03-GUM-H2: -0.5884, -0.4853, 0.9925).
  - The same results come from propagating the input covariance of the means (approach 1) and from the statistics of the per-set results (approach 2). Implement both as a mutual check.
- JCGM 102 example 9.4 (R06, read) reworks H.2 with a sixth set and treats the means as a multivariate t on n - N = 3 degrees of freedom.
  - The standard uncertainties grow by sqrt(5), from 0.058, 0.241 and 0.193 ohm to 0.130, 0.540 and 0.431 ohm (FX-03-JCGM102-RX: 0.05803, 0.1298). Single Monte Carlo runs of this t3-driven output usually agree within a few percent but occasionally differ by a factor of two (infinite fourth moment), so the alternative GUF values are the oracle.
  - The exact output covariance is singular, because Z² = R² + X². With the printed 1 - r(X,Z) the GUF correlation matrix is still positive definite (smallest eigenvalue 3.0e-5), although the text says it is not. The printed MCM row and the three-decimal value 0.993 of GUM Table H.3 give indefinite matrices (FX-03-JCGM102-RX: 2.99e-05, -0.000454). The library therefore checks positive semidefiniteness on the numbers it actually holds and never infers it from how a table was rounded.
- GUM H.4 (R03, read) is the counting version: a radon activity from six cycles of sample, blank and standard counts. The decay-corrected sample and standard rates correlate at 0.646 across cycles.
  - The ratio of the mean rates has relative uncertainty 1.42 % with that correlation and 2.09 % without it (FX-03-GUM-H4: 0.646, 0.0142, 0.02086).
  - The mean of the per-cycle ratios gives 1.44 % with no correlation term. The two activities, 0.4300 (printed; 0.4299 unrounded) and 0.4304 Bq/g, differ by far less than u = 0.0084 Bq/g (FX-03-GUM-H4: 0.0144, 0.4304, 0.0084).
  - The single-cycle scatter is 3.7 and 3.2 times the Poisson counting spread. Counting statistics alone would understate u, and the observed scatter already contains them, so they are not added again.
- The official multivariate case is the Cartesian-to-polar transformation of JCGM 102 example 9.3 (R06, read), reproduced in FX-03-JCGM102-POLAR.
  - With `x2 = 0`, `u(x1) = u(x2) = 0.010` and `x1 = 0.001`, the first-order angle uncertainty is 10 rad, against 1.744 rad from Monte Carlo. The magnitude's mean and standard deviation follow the Rice distribution (FX-03-JCGM102-POLAR: 0.01256 and 0.006568).
  - With input correlation 0.9, the Monte Carlo angle has mean -0.5567, standard deviation 1.599 and correlation with the magnitude -0.07009, against 0.9 from first order (FX-03-JCGM102-POLAR: -0.5567, 1.599, -0.07009). Its marginal density is bimodal.
  - The API must detect that a Gaussian summary or an elliptical region is invalid here and say so (JCGM 102 9.3.4.4).
- A measured case of the same kind is NIST TN 1900 E15 (R160, read), the reflection coefficient of a power splitter computed from four complex S-parameters given in polar form.
  - The Monte Carlo result is Re = 0.0074 with u = 0.0050 and Im = 0.0031 with u = 0.0045. First-order propagation agrees within 2 % (FX-03-TN1900-E15: 0.00499, 0.004485, 0.004989).
  - The magnitude, 0.0081, is less than twice its standard uncertainty (0.0043): the mean magnitude is 0.0096 against the plug-in 0.0081 (FX-03-TN1900-E15: 0.00956, 0.00806). The Cartesian components with their covariance are the result to report.

## D. Type A evaluation, degrees of freedom and coverage

**Type A from repeated readings.**

- The GUM (R03) uses `s / sqrt(n)` with `n - 1` degrees of freedom.
- JCGM 101 (R05) assigns a scaled and shifted t distribution to the same information. Its standard deviation is larger by `sqrt((n - 1) / (n - 3))` and does not exist for n ≤ 3 (FX-03-TYPEA-T: five readings with s = 0.036469 give 0.016310 under the GUM and 0.023065 under the t distribution, a ratio of 1.41421).
- Kacker and Jones (R162) analyse the inconsistency between the frequentist evaluation of Type A components and the Bayesian interpretation of the combined uncertainty. Elster (R163) compares the propagation of distributions in the GUM supplements with an explicit Bayesian analysis. Bich et al. (R164) give the motivation for the GUM revision and its main changes.

The library must name which evaluation it uses and refuse a variance that does not exist.

**Welch-Satterthwaite** (R96, R97) approximates the effective degrees of freedom `nu_eff = u_c^4 / sum(u_i^4 / nu_i)` for independent components (FX-03-WS: components 0.3 with 4 degrees of freedom and 0.4 with infinite degrees of freedom give u_c = 0.5, nu_eff = 30.8642, k = 2.03988 and U = 1.01994). It is not valid for correlated components without modification; label such cases. For nonlinear coverage, `U = k u` is not automatically exact.

**Type B half-widths** (FX-03-TYPEB: half-width 0.5 gives standard uncertainties 0.288675 rectangular, 0.204124 triangular, 0.353553 arcsine, and 0.25 when the half-width is read as two standard uncertainties of a normal). The existing `BudgetEntry` constructors already offer these: test them against the fixture. GUM-5 Example 3 (R09b, read) applies the rectangular rule to the IUPAC standard atomic-weight intervals of H, C and O. It gives the relative molecular mass of glucose as 180.1557 with u = 0.00381 (FX-03-GUM5-EX3: 180.1557, 0.00381). This is the reference for interval-valued reference data, where the rectangle describes a state of knowledge, not a physical distribution.

## E. Time-dependent and hierarchical uncertainty

**Field and time results.**

- Treat them as vectors with explicit ordering or covariance operators.
- Provide pointwise and simultaneous bands, the uncertainty of integrated quantities and derived cross-covariances.
- Compute peak value and time of peak from samples, flagging ties and discontinuities.

**Combining sources without double counting.** Combine repeatability, reference calibration and discrepancy carefully: a posterior from calibration already includes its reference uncertainty.

**Bounds-only knowledge.** Support interval and p-box workflows when only bounds are known. Do not convert epistemic intervals to uniform distributions without a user declaration.

**Numerical error.** Keep discretization uncertainty separate from measurement effects.

## F. Verification cases

- **Exact affine models.** A linear affine multivariate model and the shared-source fixture of 02 (FX-02-SHARED-REF): exact covariance, singular PSD and unit invariance. Compare AD with finite-difference derivatives, check the JVP/VJP dot identity, and check a covariance factor against the dense matrix.
- **Nonlinear moments.**
  - Gaussian square (FX-03-SQUARE): first order fails at mu = 0.
  - Ratio with a denominator near zero: Monte Carlo may lack moments, and there is no falsely finite GUM guarantee.
  - Lognormal transform and a correlated quadratic: compare with analytic moments.
- **Implicit root** (FX-03-IMPLICIT): reject an unspecified branch, account for negative draws, and raise a near-singular diagnostic.
- **Joint coverage** (FX-03-JOINT): predeclared sample sizes, binomial MCSE, independent seeds and a rank-one support case.
- **Official examples.** Reproduce at least one scalar and one multivariate official example with exact source location, published inputs, rounding and oracle values. Candidates:
  - the GUM-5 examples (R09b);
  - JCGM 101 and 102 examples;
  - NIST TN 1900 examples (R160).

  The GUM's own end-gauge example and its Monte Carlo treatment in JCGM 101 are reproduced as the primary official references (read in the BIPM PDFs):
  - FX-03-GUM-H1 (budget terms 25, 9.664, 2.887 and 16.6 nm; combined variance 1002.2 nm², u = 31.66 nm; effective degrees of freedom 16.74, reported as 16; second-order terms 11.73 and 1.667 nm, raising u to 33.8 nm). The GUM prints 32 nm and 34 nm.
  - FX-03-JCGM101-GAUGE (Monte Carlo with the input distributions of JCGM 101 Table 10: mean 837.98 nm, u = 35.8 nm, shortest 99 % interval from 744.86 to 931.81 nm). JCGM 101 Table 11 prints 838, 36 and [745, 932].
  - FX-03-GUM5-EX8 (GUM-5 Example 8, R09b, read: the same gauge block as one model with the scales 5.8, 3.9 and 6.7 nm of Table 8.1). It reproduces Table 8.2 and splits the gap between the two rows: 31.7 nm with the JCGM 100 H.1 inputs, 32.0 nm with the CTrap variances that the Monte Carlo actually samples, 33.6 nm with the t-distribution standard deviations, and 35.7 nm with the bilinear terms, which is the exact variance of model (8.8) (FX-03-GUM5-EX8: 31.699, 32.019, 33.635, 35.669). The GUF and Monte Carlo rows therefore do not use identical input knowledge: u(dtheta) is 0.029 C in the first and 0.0300 C in the second. The increments are sequential and depend on the order in which the effects are added. At 1.3e6 trials the upper 99 % endpoint varies by about 0.5 nm between runs, so the printed 932 and a computed 931.3 agree; test endpoints with a tolerance derived from replicate runs, not from the stopping rule for u.

  The gap between the first-order 32 nm and the Monte Carlo 36 nm is a property of the problem: t-distributed inputs, bilinear terms and an inexactly known rectangular width. It is the canonical test that the library reports both evaluations and does not silently prefer one.

  NIST TN 1900 examples reproduced in this work package (others appear in theirs):
  - FX-03-TN1900-E2 (22 readings: mean 25.5909, u 0.872491, k 2.07961, Student interval from 23.7765 to 27.4054, Wilcoxon interval from 23.625 to 27.625) is the Type A reference for M01.
  - FX-03-TN1900-E3 (falling-ball viscometer: plug-in estimate 5.68741, Monte Carlo mean 5.8249 and standard deviation 1.1147, interval from 4.0499 to 8.3971) is a compact nonlinear Monte Carlo reference.

  In E3 one printed statement was not reproduced and one modelling choice is questionable; the fixture note forbids using either as an oracle:
  - first-order propagation gives 1.0269 (FX-03-TN1900-E3: 1.0269), not the 1.11 the text attributes to it;
  - The gamma surrogate the text proposes for further propagation takes 5.82, the Monte Carlo mean, as its median, while the Monte Carlo median is 5.69. That is a modelling choice to document, not an oracle.

  Further TN 1900 examples show why a fixture must test the estimate as well as the uncertainty, and how exact oracles arise:
  - FX-03-TN1900-E4 (Pitot-tube airspeed). The printed 40.64 m/s and u = 0.25 m/s follow from `v = sqrt(Delta R T / p)`. The stated equation `v = sqrt(2 Delta R T / p)` gives 57.48 m/s with the same inputs (FX-03-TN1900-E4: 40.6448, 0.2461, 57.4804). The relative uncertainty, 0.61 %, is identical in both cases, so a test of relative uncertainty alone would pass either way.
  - FX-03-TN1900-E26 (prism refractive index). n_G = 1.517287 with u = 0.000002 (FX-03-TN1900-E26: 1.5172869). The angle standard deviations are printed with the unit "degrees" but are the values in radians, 8.1e-6 and 2.5e-6. A unit test on the scale of the inputs catches this kind of slip.
  - FX-03-TN1900-E8-E9 (molecular weight of CO2 and a cadmium standard). The sum of two uniform atomic weights is a trapezoid, with the exact shortest 95 % interval [44.0080, 44.0108] (FX-03-TN1900-E8-E9: 44.00804, 44.01076), an exact oracle for the convolution path. The cadmium example states the triangular volume standard deviation as 0.7 mL after giving u(V) = 0.07 mL. Its printed interval, 1001.0 to 1004.4 mg/L, reproduces only with 0.07 mL; 0.7 mL would give about 989 to 1016 mg/L (FX-03-TN1900-E8-E9: 1001.03, 1004.37, 989.49, 1016.3).

  Compare the legacy scalar API with the new vector API on one-dimensional cases.

Acceptance:

- Covariance and semantics survive downstream inference and reporting.
- Every numerical comparison has a reasoned tolerance.
- No Monte Carlo realization is silently dropped.
- No compliance claim is made without clause-level evidence.

## G. Reporting and rounding

Rounding is a display operation and never feeds back into computation. Implement a reporting helper that states:

- the estimate;
- the standard or expanded uncertainty;
- the coverage factor or probability;
- the degrees of freedom when used;
- the unit.

The helper rounds the uncertainty to a declared number of significant digits (default two) and the estimate to the same decimal position. JCGM 100:2008 clause 7.2.6 (R03, read) says:

- it usually suffices to quote uncertainties to at most two significant digits;
- rounding up may sometimes be appropriate, but "common sense should prevail";
- estimates are rounded to be consistent with their uncertainties;
- correlation coefficients near unity are given with three-digit accuracy.

The rounding mode is therefore a parameter, not a hard-coded rule (FX-03-GUM-ROUNDING: 10.47 mΩ may be rounded up to 11 mΩ, 28.05 kHz is rounded down to 28 kHz, and 10.05762 Ω with 27 mΩ is reported as 10.058 Ω). Keep the unrounded values in the JSON record.

Fixtures (FX-03-ROUND):

- An uncertainty of 0.0349 with two significant digits displays as 0.035, and an estimate of 12.34567 is shown as 12.346.
- Round-up mode never displays a value smaller than the computed one: 0.0341 displays as 0.035.
- Rounding never changes the stored result.

**Sources:** R03, R04, R05, R06, R08, R09, R09b, R96, R97, R160, R161, R162, R163, R164, R165, R166, R167, R168, R169.

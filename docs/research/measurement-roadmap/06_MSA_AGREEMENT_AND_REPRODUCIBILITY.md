# 06 — Measurement system analysis, agreement, proficiency testing, reliability and generalizability [P0 for A-D, P1 for E-G]

## Purpose

Estimate how much observed variation comes from the measurement process rather than from the specimens, and decide whether the system is fit for the scientific purpose.

Read these sources:

- NIST measurement process characterization (R11);
- ISO 5725-2 for repeatability and reproducibility (R14; ISO's catalogue lists the 2019 edition as withdrawn, a reseller record names no replacement and a draft revision ISO/DIS 5725-2 was seen, so cite it as withdrawn and check for a successor before release, see 19) and ISO 21748 for using those estimates in uncertainty budgets (R14b);
- the AIAG MSA manual for industrial gauge conventions (R181);
- the confidence-interval monograph of Burdick, Borror and Montgomery (R95).

Licensed texts are required for specific normative claims. Reuse `stats/inference/regression/mixed_models.py`, ANOVA and regression, bootstrap and hierarchical inference.

## A. Experimental design for a measurement system study

**Layouts.** Support:

- crossed part × operator × replicate;
- nested devices and laboratories;
- destructive tests: different specimens within a parent material, with no pretend repeated measurement of a destroyed item. In a destructive test, specimen variability and measurement repeatability are confounded unless the design separates them, and the measurand must say whether specimen variability belongs to it (FX-03-GUM5-EX15, 02 D).

**Conditions and effects.**

- Record the conditions that define repeatability, intermediate precision and reproducibility.
- Treat days, sessions, reference levels, temperature, fixture, operator, device and laboratory as fixed or random effects, according to the design and the target population.
- Distinguish random specimen variability from measurement-system uncertainty.

**Design checks.**

- Provide design rank and estimability, missing cells, balancing and allocation.
- Plan the prospective precision of the variance components (see G and 08).
- Randomize within feasible blocks. No pseudoreplication.

## B. Estimation of variance components

### B1. Method of moments

For balanced crossed random effects `y_ijk = mu + P_i + O_j + PO_ij + e_ijk` with p parts, o operators and r repeats, the ANOVA estimators are:

- `sigma_e² = MS_e`;
- `sigma_PO² = (MS_PO - MS_e) / r`;
- `sigma_O² = (MS_O - MS_PO) / (p r)`;
- `sigma_P² = (MS_P - MS_PO) / (o r)`.

Derive the assumptions and expected mean squares from the source. The fixture FX-06-GRR-BALANCED (5 parts, 3 operators, 2 replicates; mean squares 12.8517, 0.345333, 0.0124167 and 0.014; components: repeatability 0.014, interaction -0.000791667, operator 0.0332917, part 2.13988) is recomputed independently from orthogonal projection matrices of the design. Its interaction estimate is deliberately negative.

Published case (NIST TN 1900 E28, R160, read). The relative errors of three density-functional approximations for the first ionization energy of six alkaline-earth atoms form a two-way layout: elements fixed, approximations random. The spread between approximations is 0.030 and the within-element residual 0.021. A direct REML fit gives the same values as the balanced ANOVA estimators (FX-06-TN1900-E28: 0.03017, 0.02065). The text quotes both in eV, but relative errors have no unit; the library carries units through variance components and would flag this.

### B2. Negative estimates and general models

- Do not silently clamp negative components. Report the unconstrained estimates. Separately, compute constrained REML or apply a declared truncation policy, with its limitations.
- GUM H.5 (R03, read) is the classic balanced nested case: a Zener standard read five times on each of ten days. The between-day F ratio is 2.262, significant at 5 % but not at 2.5 %, against critical values 2.124 and 2.452. Ignoring the between-day effect gives u = 13.32 µV with 49 degrees of freedom; including it gives 18.05 µV with 9 (FX-06-GUM-H5: 2.262, 2.124, 2.452, 13.32, 18.05). Report both and the test; the GUM calls dropping the between-day component imprudent.
- GUM-5 Example 12 (R09b, read) is the official case (FX-06-GUM5-EX12: 10 bottles, 5 replicates, MS_between 3.249e-07 below MS_within 4.904e-07, method-of-moments between-bottle variance -3.311e-08). Its Bayesian hierarchical alternative uses half-Cauchy priors on both standard deviations. A two-dimensional grid with the mean integrated analytically reproduces the printed posterior: between-bottle standard deviation with mean 0.000135, 97.5 % quantile 0.000397 and median 0.000112 cmol/mol; repeatability with mean 0.000688. The repository should offer exactly this route for homogeneity studies, together with the prior-sensitivity analysis that GUM-5 recommends.
- That example also prints a likelihood (its eq. 12.5) that omits the within-bottle correlation, and a posterior mode obtained by tabulating repeats of continuous draws. Implement the hierarchical model of its Stan code, and a proper mode estimator.
- Fit the general unbalanced crossed or nested model with the existing REML/ML.
- Detect singular boundary fits and nonidentifiability.

### B3. Interval estimates for variance components

Boundary inference is not standard Wald normal.

- **Satterthwaite intervals** (R96) treat a linear combination of mean squares as a scaled chi-square.
- **Modified large-sample (MLS) intervals** of Graybill and Wang (R98) improve on Satterthwaite's procedure for nonnegative combinations of variances, and R95 applies them to the gauge ratios (%GRR, signal-to-noise, ndc).
- **Bootstrap** at the correct experimental-unit levels (resampling or parametric).
- **Bayesian** fits with positive-scale priors, plus posterior predictive checks.

Report the method next to every interval. Fixed-effect tests in unbalanced mixed models need Kenward-Roger degrees of freedom (R99) or an explicitly named alternative.

### B4. Gauge ratios

For the stated crossed model, `GRR variance = repeatability + operator + interaction`. Other terms depend on the target conditions. Expose:

- variance contribution in %;
- study variation in %. These are ratios of standard deviations; state explicitly that the multiplier cancels;
- precision-to-tolerance, which requires the tolerance width;
- ndc, with its source and multiplier.

The fixture gives GRR variance 0.0472917 with the negative interaction truncated at zero, contribution 2.16223 % and study variation 14.7045 %. With the 1.41 multiplier of the AIAG convention (R181, to be read), ndc is 9.48464 (FX-06-GRR-BALANCED).

Percent variance and percent study variation are not interchangeable: 2.2 % of the variance is 14.7 % of the standard deviation. There is no universal 10 % / 30 % decision threshold. The user selects a context-specific rule, and the report shows its uncertainty.

**Trueness.** Incorporate trueness (bias) and a non-repeatable common reference in the measurement budget separately from repeatability. Do not count a variance component twice. ISO 21748 (R14b) is the bridge from precision estimates to an uncertainty budget.

## C. Agreement, stability and method comparison

### C1. Bias and stability

- Bias against a reference, with the uncertainty of both, and linearity of bias across the range.
- Run-order drift. Control charts with a known or estimated baseline: baseline uncertainty and serial correlation both affect the limits.
- Phase I / Phase II distinction.
- Shewhart, EWMA (Roberts, R153) and CUSUM (Page, R152) on check standards. Reuse the existing CUSUM after it moves to `uncertis.signal` (01 B0).

### C2. Bland-Altman agreement

Bland and Altman (R27c, R86) use the paired difference `d = a - b`, its mean, and the limits `mean(d) ± 1.96 sd(d)`.

- The limits hold only for approximately normal, independent paired differences.
- Report intervals for the bias and for the limits.
- Provide proportional-bias, heteroscedastic or log-scale, and repeated-measures variants. With several observations per individual, use the variance decomposition of R87 and a unit-level bootstrap.
- Predeclare agreement margins.

Correlation is not agreement (FX-06-CCC-BIAS: a constant bias of 1.0 leaves Pearson correlation at 1 while the concordance correlation falls to 0.73913).

Published case: NIST TN 1900 E31 (R160, read) compares two methods for fat in 45 human-milk samples.

- The correlation is 0.998, the mean difference is -0.0002 cg/mL, and a paired t test finds nothing (p = 0.99). The limits mean ± 2 SD are -0.17 to 0.17 cg/mL.
- The difference nonetheless falls with the mean: the slope is -0.028. Solving the regression of difference on mean gives the conversion Trig = 0.0779 + 0.9721 Gerber, with u = 0.0792 cg/mL (FX-06-TN1900-E31: 0.9981, -0.02827, 0.07794, 0.9721, 0.07921).
- TN 1900 uses 2 SD for the limits; the 1.96 of 06 C2 is the other common choice, and the report states which multiplier it uses.

### C3. Concordance correlation

Lin's concordance correlation coefficient (R49) is `2 s_xy / (s_x² + s_y² + (mean_x - mean_y)²)`.

- Its variance formula was corrected in the follow-up note (R88). Confirm the attribution there and use the corrected form.
- Barnhart, Haber and Lin (R89) survey the agreement indices and their relations.

### C4. Method comparison and reliability

- Repeatability coefficient with its conditions, reproducibility standard deviation and equivalence intervals.
- Name the ICC variant explicitly (section F).
- Distinguish measurement-system reliability from engineering failure probability.

## D. Tests and examples

1. **Balanced fixture** (FX-06-GRR-BALANCED): ANOVA sums of squares, expected mean squares and components, verified by hand matrix projection.
   - Repeated randomized synthetic datasets assess REML component bias and interval coverage (Satterthwaite, MLS, bootstrap) with binomial MCSE.
   - Include a zero operator effect, missing cells, a nested destructive-specimen design, and aliasing of day with device.
   - Test invariance to grouping labels and row permutation (except for run-order charts).
2. **Negative and degenerate cases.**
   - A negative moment estimate appears raw in the report, and the constrained fit is reported separately.
   - A singular design fails with estimability diagnostics.
   - Large part effects alone do not imply a poor gauge.
   - A common bias leaves repeatability unchanged but worsens trueness.
3. **Agreement.**
   - Bland-Altman fixture with perfect correlation but a large constant bias (FX-06-CCC-BIAS).
   - Paired repeated data show that a naive interval is overconfident.
   - En with shared covariance, checked by the direct covariance of the difference. A mismatch in coverage factors is flagged.
4. **External fixtures.**
   - Use public NIST gauge-study examples, recording exact rows and source (R11). The resistivity-probe case study is stored with its digest in `data/external/nist/MPC61.DAT` (FX-06-NIST-NESTED: probe 2362, 5 wafers, 6 days, 2 runs, 6 repetitions). Its printed level-2 standard deviation 0.0362 with 50 degrees of freedom, level-3 standard deviation 0.0197 with 5 degrees of freedom, and the probe biases reproduce from the data.
   - The printed level-1 values (0.0658, 0.0758, pooled 0.0710) do not reproduce under any standard pooling rule: root-mean-square pooling gives 0.0729 (FX-06-NIST-NESTED: 0.0729). Treat them as an open discrepancy, not an oracle.
   - Fit the same data by REML as a three-level nested random-effects model. This is the independent route that converts the level standard deviations of averages into variance components.
   - Compare variance components with R `lme4`/`nlme` as an external fixture, with model formula and version recorded, not as a runtime dependency.
   - Document REML convergence and differences in boundary conventions.

Deliver:

- a `MeasurementSystemStudy` or adapter, with diagnostics and a variance-components report;
- an uncertainty-budget export using source IDs;
- a run chart and an agreement plot;
- a decision based on the application's precision needs rather than an arbitrary industrial threshold.

## E. Proficiency testing and consensus values [P1]

### E1. Performance scores

ISO 13528:2022 (R37, with its 2026 amendment) defines several performance statistics, including the deviation D and the percentage deviation D%, and a z′ score that adds u(x_pt) to the denominator. Confirm the list and the exact definitions in the text. This package implements three of them first:

- `z = (x - x_pt) / sigma_pt`;
- the zeta score `(x - x_pt) / sqrt(u(x)² + u(x_pt)²)`;
- `E_n = (x - x_pt) / sqrt(U(x)² + U(x_pt)²)`.

Implement them with the covariance correction for an assigned value computed from the participants' own results: the denominator then contains a covariance term, as in Cox's procedure for key comparisons (R74).

The three scores answer different questions (FX-06-PT-CONSENSUS: x = 10.48 with u(x) = 0.10 against x_pt = 10.20 with u(x_pt) = 0.04 and sigma_pt = 0.20 gives z = 1.4, zeta = 2.59973 and E_n = 1.29987):

- z judges fitness for the scheme's purpose;
- zeta judges whether the participant's own uncertainty claim covers the deviation;
- E_n does the same at expanded uncertainty and equals zeta / 2 when k = 2 for both.

Here the result is acceptable by z but the claimed uncertainty is too small. The report must show both statements, not a single verdict.

### E2. Robust statistics

The standard's robust Algorithm A (Annex C) gives a robust mean and standard deviation. Take its cutoff and consistency constants from the licensed text, not from memory. Reuse `stats.inference.robust_location` only if it reproduces the iteration exactly. The Analytical Methods Committee note (R79) motivates robust estimates, which keep outlying results but give them less weight, in this setting. Never present a robust consensus as the true value.

### E3. Consensus with dark uncertainty

The random-effects model is `x_i = mu + lambda_i + e_i`, with `lambda_i ~ (0, tau²)` and `e_i` having the reported `u_i`. Implement four estimators:

- the DerSimonian-Laird moment estimator (R40);
- the Paule-Mandel estimator, which solves the generalized Q equation `Q(tau) = n - 1` (R41). Rukhin and Vangel (R71) relate it to maximum likelihood;
- REML through the existing mixed-model code;
- a hierarchical Bayes variant with a declared prior on `tau`.

Report:

- `tau` with any truncation at zero shown;
- the Birge ratio (R73) and I² (R76);
- leave-one-out degrees of equivalence.

Viechtbauer (R77) compares the estimators. Knapp and Hartung (R78) propose tests in random effects meta-regression based on an improved variance estimator, which in their simulation hold the nominal level better than the usual test. The consensus-mean interval used in this roadmap is its intercept-only form with a t quantile on k - 1 degrees of freedom; its coverage for few laboratories must be shown by simulation before release, not assumed from R78. The NIST Consensus Builder (see Koepke et al., R72) is a development-only oracle with a pinned version.

Fixture (FX-06-PT-CONSENSUS: six laboratories; weighted mean 10.1558, Q = 57.5835, Birge ratio 3.39363, tau² = 0.0456883 by DerSimonian-Laird with mean 10.2434, tau² = 0.0619061 by Paule-Mandel with mean 10.2462, tau² = 0.0612155 by REML). The estimators disagree visibly and the report keeps all of them. A homogeneous synthetic case must give tau estimates at zero and recover the weighted mean.

**Published case: the Newtonian constant of gravitation** (NIST TN 1900 E21, R160, read). Fourteen determinations of G disagree far beyond their stated uncertainties: the Birge ratio is 4.96.

- A Gaussian random-effects likelihood with two correlated laboratory pairs gives 6.67381, with u = 0.00031 and tau = 0.0010215, in units of 1e-11 m³ kg⁻¹ s⁻² (FX-06-TN1900-E21: 6.673812, 0.0010215, 0.000307). That tau is 3.8 times the median stated uncertainty.
- The uncorrelated inverse-variance weighted mean rounds to 6.67408, the CODATA 2014 value, but only by 1.5e-6; with the two correlations placed on the measurement errors it rounds to 6.67409, so this is not a reproduction of CODATA's procedure. Its own u, 0.000049, has to be multiplied by about 6.3 to reach CODATA's 0.00031 (FX-06-TN1900-E21: 6.674077, 4.96, 6.27).
- The two routes agree on u but not on the estimate. The library reports which model was used and does not present an expanded weighted mean as a random-effects result.
- The correlation must sit on the right pair. The text names HUST-07, which is not in the data; the printed estimates reproduce only with HUST-09.

**Published case: a key comparison** (NIST TN 1900 E10, R160, read). Six national institutes measured PCB 28 in sediment (CCQM-K25).

- DerSimonian-Laird gives a consensus of 33.6 ng/g with u = 0.75 ng/g. Tau is about three times the median stated uncertainty: dark uncertainty.
- The interval printed next to that u, 32.3 to 34.9 ng/g, matches the REML interval (u = 0.65) and no DerSimonian-Laird variant. DerSimonian-Laird itself gives 32.1 to 35.1 ng/g (FX-06-TN1900-E10: 0.7450, 3.14, 0.6514, 32.312, 34.866).
- The estimator is part of the result. The library names it next to every consensus value and interval, and never mixes the u of one estimator with the interval of another.

**Published case: two results** (NIST TN 1900 E12, R160, read). Gravimetry and ICP-OES give 10.00007 and 10.02239 mg/g for a tin solution, each with u near 0.010 mg/g.

- The average, the weighted average, the GUM with Welch-Satterthwaite and a Monte Carlo run with t inputs all give 10.011 mg/g, with u = 0.007 mg/g and intervals about ±0.015 mg/g.
- DerSimonian-Laird gives the same estimate but u = 0.011 mg/g; with two results the Knapp-Hartung adjustment leaves u unchanged and only replaces the normal quantile by t on one degree of freedom, giving 9.869 to 10.153 mg/g (FX-06-TN1900-E12: 0.0001431618, 0.01116, 9.86921, 10.1527).
- The model choice, not the data, sets the uncertainty here. With two laboratories the library warns that tau is essentially unidentified, and shows the alternatives side by side.

**Published case: the mass of the W boson** (NIST TN 1900 E30, R160, read). Six collaborations give a DerSimonian-Laird consensus of 80.378 GeV/c², with tau = 0.019 and Knapp-Hartung u = 0.018. The interval on five degrees of freedom is 80.333 to 80.424 (FX-06-TN1900-E30: 80.37842, 0.01758, 80.3332, 80.4236). A Monte Carlo run that also redraws tau² and the u_j (effective dof 5.64) gives u = 0.018 and 80.343 to 80.414. It reproduces only when the lognormal is centred on tau-hat² = 0.00036. The text labels tau-hat = 0.019 as tau-hat²; read literally as a variance, u would be 0.061.

**Published case: the half-life of tritium** (NIST TN 1900 E23, R160, read). Thirteen studies show modest heterogeneity.

- DerSimonian-Laird gives 4497 days, tau = 9.7 days and I² = 35 %. The Knapp-Hartung standard uncertainty is 4.851 days and the plain one 4.790 days (FX-06-TN1900-E23: 4497.301, 9.687, 0.3531, 4.851, 4.79).
- The stated u_j are themselves estimates. Their spread implies about 8 degrees of freedom. A Monte Carlo run that redraws them and tau gives u = 4.99 days, and 6.09 days if the degrees of freedom were 1 (FX-06-TN1900-E23: 8.33, 4.99, 6.09).
- The library reports which standard error it uses and offers the finite-degrees-of-freedom Monte Carlo as an option.

## F. Attribute agreement and reliability coefficients [P1]

### F1. Agreement for nominal and ordinal ratings

Attribute (nominal or ordinal) measurement systems need agreement statistics, not variance components. Provide:

- **Cohen's kappa** (R42a), with the large-sample standard error of Fleiss, Cohen and Everitt (R80) and an interval;
- **weighted kappa** (Cohen, R42b), which assigns a degree of disagreement to each cell; linear and quadratic weights are the usual choices for ordinal categories;
- **Fleiss' kappa** for several raters (R43);
- **Krippendorff's alpha**, with the difference function chosen by the scale type of 02 and support for missing ratings (R44a, R44b, R85);
- **agreement with a known standard**: effectiveness, miss rate and false-alarm rate, with binomial intervals;
- **uncertainty of classification counts**: a differential count is multinomial, and the counts sum to a fixed total. NIST TN 1900 E24 (R160, read) adds between-examiner scatter to a 100-cell leukocyte count, truncates at zero and renormalizes.
  - The fixture reproduces the seven published expanded uncertainties, 14.0 for 63 neutrophils down to 2.0 for one myelocyte (FX-06-TN1900-E24: 14.0, 12.5, 2.0).
  - For a single basophil a symmetric Gaussian would put 38 % of the probability below zero.
  - One published endpoint sits on a percentile boundary (P = 0.975) and flips between 29 and 30; the printed row pairs U95 = 12.5, which implies (5, 30), with the interval (5, 29). The test tolerance is one count.

Kappa depends on prevalence and on rater bias: high raw agreement can coexist with low kappa (R83). Always report raw agreement and the prevalence and bias indices (R82) next to kappa. Offer the prevalence-adjusted bias-adjusted kappa (R82) and Gwet's AC1 (R84) only as labelled alternatives, with their assumptions.

Fixtures:

- FX-06-KAPPA (3 × 3 ordinal table: p_o = 0.72, p_e = 0.333156, kappa 0.580112, linear weighted 0.656853, quadratic weighted 0.732814).
  - For any table with equally spaced integer scores, the quadratic weighted kappa equals the concordance correlation of the scores computed with divisor n, exactly (FX-06-KAPPA: 0.732814). The weighted disagreement is `v_A + v_B + Δ² - 2c`, and under independence `v_A + v_B + Δ²`. Their ratio gives `2c / (v_A + v_B + Δ²)`, which is the CCC.
  - The equality with the ANOVA intraclass correlation stated by Fleiss and Cohen (R81) holds only up to terms of order 1/n. Read R81 before naming the ICC form in a docstring.
- FX-06-FLEISS (10 subjects, 14 raters, kappa 0.209931). This is a widely reproduced teaching example used as a regression fixture only.
- FX-06-KRIPPENDORFF (4 observers, 12 units with missing values: nominal 0.743421, ordinal 0.815388, interval 0.849107, ratio 0.797403). These reproduce to three decimals the values recalled from Krippendorff's computing note.

### F2. Continuous reliability

- **Intraclass correlation** forms named as in Shrout and Fleiss (R45) and McGraw and Wong (R46): one-way or two-way, consistency or absolute agreement, single or average measure, each with F-distribution intervals. On the Shrout-Fleiss example the six coefficients agree to two decimals with commonly quoted values, which were recalled and not read in R45 (FX-06-ICC-SF1979: ICC(1,1) = 0.165742, ICC(2,1) = 0.289764, ICC(3,1) = 0.714841, ICC(1,k) = 0.442797, ICC(2,k) = 0.620051, ICC(3,k) = 0.909316).
- **Standard error of measurement** `sigma sqrt(1 - R)`.
- **Spearman-Brown projection** (R90, R91).
- **Cronbach's alpha** (R47). With judges as items it equals ICC(3,k) exactly (FX-06-ICC-SF1979: 0.909316).
- **McDonald's omega** from the existing `stats.inference.factor_analysis` loadings (R48). Alpha is a lower bound to reliability when item errors are uncorrelated. It equals reliability only under essential tau-equivalence, which rarely holds. It can overestimate reliability when errors are correlated (R93, R92); four items on one factor with loadings 0.7 and two error pairs with error covariance 0.3 (error correlation 0.59) give alpha 0.852 against a true reliability of 0.708. Report alpha together with omega, not alone.
- **Lin's CCC** with its corrected interval (R49, R88).

The existing bibliography key `REF-LIN-1991` is a different paper (Shannon divergence); add a new key.

**Sample size.** Walter, Eliasziw and Donner (R94) give an approximation to exact results for the number of subjects in a reliability study measured by the ICC, and show that two or three observations per subject minimise the total number of observations when reliability is about 0.4 or higher. Expose it as a planning function linked to 08.

**Other fixtures.**

- Perfect agreement gives kappa = 1. Independent random ratings give kappa near 0 within MCSE.
- ICC from the two-way ANOVA formulas equals the variance-component ratio from the mixed model on balanced data.
- CCC equals the Pearson correlation when means and variances are equal, and drops with a constant bias.
- R packages `irr` and `psych` are development-only oracles with pinned versions.

## G. Generalizability theory: designing the measurement procedure [P1]

Generalizability theory (R50, R51; introductory treatment R173) turns variance components into design decisions: how many raters, occasions, repeats or fixtures a procedure needs.

**G-study.** Estimate components for the object of measurement and each facet (crossed or nested, random or fixed) with the existing REML code.

**D-study.** For proposed facet sample sizes `n'`, evaluate:

- the relative error variance `sigma_delta²` and the absolute error variance `sigma_Delta²`;
- the generalizability coefficient `E rho² = sigma_p² / (sigma_p² + sigma_delta²)`;
- the dependability index `Phi = sigma_p² / (sigma_p² + sigma_Delta²)`.

Then search facet sizes under a cost model for a target coefficient (linked to 08 precision planning and 12 design search). The symmetry principle of Cardinet, Tourneur and Allal (R172) lets any facet be the object of measurement, for example generalizing over parts to assess operators. Support it by letting the user choose the facet of differentiation.

Fixtures:

- One-facet `p x r` design (FX-06-GTHEORY: components 0.50, 0.05 and 0.20 give E rho² = 0.714286 and Phi = 0.666667 for one rater, and 0.909091 and 0.888889 for four raters; at least 4 raters reach 0.9). `E rho²` for `n'_r` raters equals the average-measure consistency ICC and follows the Spearman-Brown curve.
- A nested `r:p` design has no separate rater component, and the report says so.
- Negative component estimates are shown raw and with the declared truncation, as in B.

**Sources:** R03, R09b, R11, R14, R14b, R27c, R37, R40, R41, R42a, R42b, R43, R44a, R44b, R45, R46, R47, R48, R49, R50, R51, R71, R72, R73, R74, R76, R77, R78, R79, R80, R81, R82, R83, R84, R85, R86, R87, R88, R89, R90, R91, R92, R93, R94, R95, R96, R98, R99, R152, R153, R160, R172, R173, R181.

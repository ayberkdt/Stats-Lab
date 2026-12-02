# 20 — Oracle fixtures [All priorities]

## Purpose

Every acceptance test in 02–16 that needs a number gets it from here. A fixture is a small, fully specified problem with oracle values and an independent check that does not share code with the library under development. `tools/compute_fixtures.py` computes all of them with numpy and scipy (development-only oracle), writes `data/fixtures.json`, and exits with code 1 if any independent check fails. A full run takes about four minutes on a laptop. All random streams are seeded, so rerunning the script reproduces `data/fixtures.json` byte for byte, and a diff of that file after a change is itself evidence of what the change affected.

```bash
python -I tools/compute_fixtures.py .
```

## Rules for using a fixture in a repository test

1. Copy the inputs and oracle values into the test module with the fixture ID in a comment and in the test name. Do not import the roadmap or scipy from library tests.
2. Derive the tolerance from the source of the oracle value, not from what the implementation achieves:
   - analytic values: relative 1e-12 against the formula recomputed in the test, unless the computation is iterative (then the solver tolerance times the condition estimate); when a test uses a value as stored in `fixtures.json`, half a unit in its last stored digit;
   - values printed in a paper: half a unit in the last printed digit;
   - Monte Carlo oracles: never used as test values. They are only the independent check recorded here.
3. Respect the evidence class:
   - `analytic`: closed form, checked against simulation or enumeration;
   - `independent_numeric`: two algebraically different routes agree;
   - `published_value_reproduced`: a number printed in a source was recomputed. Which numbers were read in the source and which were recalled is stated in the fixture note and in `data/source_reads.json`;
   - `secondary_example`: a widely reproduced teaching example, a value recalled rather than read, or a published example whose headline values did not reproduce; a regression fixture only;
   - `convention`: the value depends on a convention (rounding, constants) that must be confirmed in the cited source before the default is fixed.
4. A fixture with a `note` field carries a trap the implementation must handle explicitly (for example scaled versus unscaled York standard errors, a negative variance component, or first-order propagation that is 1 % low).

## Catalogue

<!-- BEGIN GENERATED -->
**Table 20.1. 128 of 128 fixtures pass their independent check.** Evidence classes: 65 published_value_reproduced, 52 analytic, 5 independent_numeric, 4 secondary_example, 2 convention. Full inputs, outputs, method and check text are in `data/fixtures.json`.

| Fixture | WP | What it pins down | Key values | Independent check | Evidence |
|:---|:---|:---|:---|:---|:---|
| FX-02-SHARED-REF | 02 | Shared reference source: covariance, difference and mean | var_difference = 2; var_mean = 4.5; var_mean_if_independent_assumed = 2.5 | passed | analytic |
| FX-02-UNIT-COV | 02 | Covariance under a change of unit (scale only, offset excluded) | corr_unchanged = 0.6; degC_mean_20_to_K = 293.15; degC_variance_0.04_to_K = 0.04 | passed | analytic |
| FX-02-ORDINAL-FLIP | 02 | Mean order flips under a strictly increasing relabelling; median order does not | mean_A = 2.33333; mean_B = 2; mean_A_mapped = 1.66667; mean_B_mapped = 2 | passed | analytic |
| FX-03-SQUARE | 03 | y = x^2 with Gaussian x: exact moments vs first-order GUM | mean_exact = 1.25; var_exact = 1.125; mean_first_order = 1; var_first_order = 1 | passed | analytic |
| FX-03-IMPLICIT | 03 | Implicit model y^2 = x on the branch y > 0 | y = 2; dy_dx = 0.25; u_y = 0.025 | passed | analytic |
| FX-03-JOINT | 03 | Joint coverage of marginal 95 % intervals vs 95 % ellipse (two independent N(0,1)) | rectangle_coverage = 0.9025; chi2_2_095 = 5.99146; box_halfwidth_for_joint_095 = 2.23648 | passed | analytic |
| FX-03-WS | 03 | Welch-Satterthwaite effective degrees of freedom | u_c = 0.5; nu_eff = 30.8642; k_95 = 2.03988; U_95 = 1.01994 | passed | analytic |
| FX-03-TYPEB | 03 | Standard uncertainty from a half-width a for common Type B distributions | rectangular = 0.288675; triangular = 0.204124; arcsine = 0.353553; normal_k2 = 0.25 | passed | analytic |
| FX-03-ROUND | 03 | Display rounding of an uncertainty to two significant digits | u_display = 0.035; decimals = 3; estimate_display = 12.346; u_roundup_display = 0.035 | passed | convention |
| FX-03-TYPEA-T | 03 | Type A standard uncertainty: s/sqrt(n) vs the scaled and shifted t distribution | mean = 10.006; s = 0.0364692; u_GUM = 0.0163095; u_t_state_of_knowledge = 0.0230651 | passed | analytic |
| FX-03-KRAGTEN | 03 | Kragten one-sided finite differences vs analytic sensitivities for y = x1 x2 / x3 | y = 1.5; u_LPU = 0.03375; u_Kragten = 0.033749; relative_gap = -3.07e-05 | passed | analytic |
| FX-03-TN1900-E2 | 03 | NIST TN 1900 Example E2: Type A evaluation of 22 daily maximum temperatures | mean = 25.5909; s = 4.09235; u = 0.872491; k_95 = 2.07961 | passed | published_value_reproduced |
| FX-03-TN1900-E3 | 03 | NIST TN 1900 Example E3: falling-ball viscometer, Monte Carlo versus plug-in | plug_in_estimate = 5.68741; mc_mean = 5.8249; mc_median = 5.6877; mc_sd = 1.1147 | passed | published_value_reproduced |
| FX-03-GUM-H1 | 03 | GUM H.1 end-gauge calibration: first-order budget and the second-order terms | u_lS_nm = 25; u_d_nm = 9.664; c_dalpha_u_nm = 2.887; c_dtheta_u_nm = 16.6 | passed | published_value_reproduced |
| FX-03-JCGM101-GAUGE | 03 | JCGM 101 9.5 gauge block by Monte Carlo: u grows from 32 nm (GUF) to 36 nm (MCM) | mean_nm = 837.98; u_nm = 35.8; shortest_99_nm = [744.86, 931.81]; published_GUF.mean = 838 | passed | published_value_reproduced |
| FX-03-JCGM101-TOL | 03 | JCGM 101 7.9.2 numerical tolerance from the number of meaningful digits | delta_case1 = 5e-06; delta_case2 = 5e-05; delta_case3 = 0.5; initial_M_for_p_0.95 = 10000 | passed | published_value_reproduced |
| FX-03-GUM-ROUNDING | 03 | JCGM 100 7.2.6 rounding examples | uc_round_up_mOhm = 11; u_kHz_rounded_down = 28; y_rounded_Ohm = 10.058 | passed | published_value_reproduced |
| FX-03-GUM5-EX7 | 03 | GUM-5 Example 7: weight calibration where first-order GUF understates u by about 30 % | estimate_mg = 1.234; u_GUF1_mg = 0.05385; u_GUF2_mg = 0.07492; u_GUF2_by_finite_differences = 0.0749182 | passed | published_value_reproduced |
| FX-03-JCGM102-POLAR | 03 | JCGM 102 9.3: Cartesian to polar, where first order fails near the origin |  | passed | published_value_reproduced |
| FX-03-GUM5-EX6 | 03 | GUM-5 Example 6: sum of four inputs, where the GUF interval fails for a dominant rectangle | case1_halfwidth = 3.91993; case2_halfwidth_analytic = 3.87941; case2_halfwidth_convolution = 3.8793; case2_GUF_validation_d = 0.04052 | passed | published_value_reproduced |
| FX-03-GUM5-EX3 | 03 | GUM-5 Example 3: relative molecular mass of glucose from standard atomic-weight intervals | Mr = 180.156; u_Mr = 0.00381; u_A.H = 7.79e-05 | passed | published_value_reproduced |
| FX-03-GUM5-EX14 | 03 | GUM-5 Example 14: decay-corrected activity and a linearization check | E = 0.944106; A1_kBq = 10.81; c_T = 0.0188983; u_A1_kBq = 0.05411 | passed | published_value_reproduced |
| FX-03-GUM5-EX15 | 03 | GUM-5 Example 15: destructive breaking-force test, GUF and MCM using different inputs | F_mean = 10005.7; s = 1.751; s_mean = 0.7149; u_GUF = 9.912 | passed | published_value_reproduced |
| FX-03-GUM-H2 | 03 | GUM H.2: correlated inputs make u(R) 0.071 ohm instead of 0.195 ohm | input_correlations = [-0.3553, 0.8576, -0.6451]; approach1_estimates_ohm = [127.732, 219.846, 254.26]; approach1_u_ohm = [0.0710714, 0.295582, 0.236336]; approach1_corr_RX_RZ_XZ = [-0.5884, -0.4853, 0.9925] | passed | published_value_reproduced |
| FX-03-GUM5-EX4 | 03 | GUM-5 Example 4: gravimetric gas mixture, multivariate LPU with singular composition covariances | y_umol_per_mol.Ar = 3.99826; u_y.Ar = 2.399; corr_Ar_N2 = -0.5516; corr_CO2_N2 = -0.854 | passed | published_value_reproduced |
| FX-03-GUM5-EX16 | 03 | GUM-5 Example 16: comparison loss X1^2 + X2^2, where first order gives zero at the matched point | x1=0,r=0.mean_analytic = 50; x1=0.01,r=0.mean_analytic = 150; x1=0.05,r=0.mean_analytic = 2550; x1=0,r=0.9.mean_analytic = 50 | passed | published_value_reproduced |
| FX-03-GUM5-EX8 | 03 | GUM-5 Example 8: gauge block, and a decomposition of the 32 nm (GUF) to 36 nm (MCM) gap | GUF_H1_inputs.u_nm = 31.699; GUF_CTrap_variances.u_nm = 32.019; GUF_plus_t_standard_deviations_u_nm = 33.635; exact_variance_u_nm = 35.669 | passed | published_value_reproduced |
| FX-03-GUM5-EX2 | 03 | GUM-5 Example 2: benzo[a]pyrene, where the Monte Carlo mean and SD do not exist but the interval does | mE_ng = 0.0140283; u_from_S = [9564.35, 44492.2]; cov_areas_from_S = -2.03437e+08; sensitivities = [0.02277, 0.05714, 1.648e-07, -1.529e-08] | passed | published_value_reproduced |
| FX-03-GUM5-EX5 | 03 | GUM-5 Example 5: greenhouse-gas inventory; repeated activity data are one quantity | u_ind_kt = 835.162; u_cor_kt = 835.162; u_cor_minus_u_ind_kt = 2.07e-05; E_total_table_5_2_kt = 4282.04 | passed | published_value_reproduced |
| FX-05-GUM5-EX11 | 05 | GUM-5 Example 11: Fourier-curve area; the information criteria of Table 11.1 and their convention | stated_formula_criteria_n1 = [76.51, 77.73, 90.5]; argmin_stated_formulas = [2, 2, 2]; argmin_printed = [2, 2, 2]; printed_entries_consistent_with_per_coordinate_convention = 45 | passed | published_value_reproduced |
| FX-03-JCGM101-MASS | 03 | JCGM 101 9.3 mass calibration: first-order u is 0.0539 mg, the exact u 0.0755 mg (printed MCM 0.0754) | u_GUF1_mg = 0.0538516; second_order_terms_mg = [0.05208, 0.002604]; u_GUF2_mg = 0.0749635; u_exact_mg = 0.0754797 | passed | published_value_reproduced |
| FX-03-GUM-H4 | 03 | GUM H.4 radon activity: the ratio of correlated means needs r = 0.646; the mean ratio does not | mean_R_x = 652.601; s_mean_R_x = 6.416; mean_R_S = 206.088; s_mean_R_S = 3.793 | passed | published_value_reproduced |
| FX-02-GUM-H6 | 02 | GUM H.6 Rockwell C hardness: a method-defined quantity whose largest component is the definition itself | variance_terms.repeatability = 0.0405; uc2 = 0.30717; uc = 0.5542; uc_mm = 0.00111 | passed | published_value_reproduced |
| FX-10-TN1900-E20 | 10 | TN 1900 E20 thermal bath: autocorrelation makes u(mean) about three times the naive value | mu = 50.1054; phi = 0.8574; theta1 = -0.5114; theta2 = 0.3369 | passed | published_value_reproduced |
| FX-06-TN1900-E21 | 06 | TN 1900 E21 Newtonian constant: random-effects MLE gives 6.67381 with tau = 3.8 times the median u | MLE_mu = 6.67381; MLE_tau = 0.0010215; MLE_u_mu = 0.000307; tau_over_median_u = 3.78 | passed | published_value_reproduced |
| FX-05-TN1900-E17 | 05 | TN 1900 E17 gas analysis: errors-in-variables slope through the origin and its Monte Carlo uncertainty | beta = 2.42872e-05; S_min = 6.16515; u_beta_MC = 2.331e-08; beta_95_MC = [2.4242e-05, 2.4333e-05] | passed | published_value_reproduced |
| FX-05-TN1900-E7 | 05 | TN 1900 E7 thermistor: cubic calibration function and its inversion by root selection | coefficients = [-0.27851, 0.97218, 0.0027734, -4.4039e-05]; s_residual = 0.01207; sigma_with_cable = 0.01568; p_values = [0.2, 1.13e-10, 0.0117, 0.0024] | passed | published_value_reproduced |
| FX-16-TN1900-E14 | 16 | TN 1900 E14 alumina: Weibull characteristic strength 383 MPa and mean strength 365 MPa | shape = 10.071; scale_MPa = 383.492; u_shape = 1.44; u_scale = 7.08 | passed | published_value_reproduced |
| FX-09-TN1900-E22 | 09 | TN 1900 E22 copper in flour: one value of 28.95 moves the mean to 4.28; Huber gives 3.21 | mean = 4.2804; sd = 5.297; se_mean = 1.081; mad = 0.52632 | passed | published_value_reproduced |
| FX-13-TN1900-E19 | 13 | TN 1900 E19 thrombolysis: a 53 % odds reduction shrinks to 27 % under a sceptical prior | odds_ratio = 0.471; log_or = -0.7529; u_log_or = 0.3675; z = -2.049 | passed | published_value_reproduced |
| FX-06-TN1900-E23 | 06 | TN 1900 E23 tritium half-life: consensus 4497 d; finite-dof Monte Carlo raises u from 4.85 to 4.99 d | DL_mean = 4497.3; tau = 9.687; Q = 18.55; I2 = 0.3531 | passed | published_value_reproduced |
| FX-06-TN1900-E24 | 06 | TN 1900 E24 leukocytes: counts that sum to 100 and cannot go negative, plus examiner scatter | P_lymphocytes_le_29 = 0.9749; rss_neutrophils_printed_inputs = 5.206 | passed | published_value_reproduced |
| FX-05-TN1900-E25 | 05 | TN 1900 E25 yeast cells: Poisson mean 4.68 with a Jeffreys-prior gamma posterior | mean = 4.68; variance_n_denominator = 4.458; posterior_mean = 4.6813; posterior_sd = 0.1082 | passed | published_value_reproduced |
| FX-05-TN1900-E27 | 05 | TN 1900 E27 ballistic limit: v50 = 410 m/s; the 95 % Fieller and profile-likelihood sets are unbounded | alpha = -14.498; beta = 0.035335; v50 = 410.287; u_delta = 16.15 | passed | published_value_reproduced |
| FX-06-TN1900-E12 | 06 | TN 1900 E12 tin solution: two results, six combinations, from u = 0.007 to an interval ten times wider | average = [10.0112, 0.007278]; weighted_average = [10.0106, 0.007267]; nu_star = 51.98; GUM_95 = [9.99663, 10.0258] | passed | published_value_reproduced |
| FX-03-TN1900-E11 | 03 | TN 1900 E11 microwave attenuator: a sum of nine inputs whose shortest 68 % region excludes the mean | L_S = 30.0403; u_L_S = 0.009132; mean = 30.0433; u = 0.02245 | passed | published_value_reproduced |
| FX-06-TN1900-E10 | 06 | TN 1900 E10 PCB 28: consensus 33.6 ng/g; the printed interval belongs to REML, the printed u to DL | DL_mu = 33.6; DL_tau = 1.711; DL_u = 0.745; DL_95 = [32.14, 35.061] | passed | published_value_reproduced |
| FX-03-TN1900-E4 | 03 | TN 1900 E4 Pitot tube: 40.64 m/s with u = 0.25 m/s, from v = sqrt(Delta R T / p) without the factor 2 | v_printed_form = 40.6448; u = 0.2461; relative_u = 0.006054; pm2u = [40.153, 41.137] | passed | published_value_reproduced |
| FX-03-TN1900-E26 | 03 | TN 1900 E26 refractive index: n_G = 1.517287 with u = 0.000002 | n_G = 1.51729; u_first_order = 1.68e-06; u_MC = 1.84e-06; MC_95_literal_t = [1.51728, 1.51729] | passed | published_value_reproduced |
| FX-02-TN1900-E1 | 02 | TN 1900 E1 weighing: 50.284 g with u = 0.0071 g; the repeated reference weighing shares its masses | m_P = 50.284; u_single_weighing = 0.00501498; u_reference_difference = 0.000547723; u_m_P = 0.0071134 | passed | published_value_reproduced |
| FX-03-TN1900-E13 | 03 | TN 1900 E13 thermal expansion: t3 inputs keep u but shorten the 95 % and lengthen the 99 % interval | alpha = 1.7266e-05; u_first_order = 1.755e-06; gaussian_sd = 1.756e-06; t3_sd = 1.774e-06 | passed | published_value_reproduced |
| FX-03-TN1900-E8-E9 | 03 | TN 1900 E8 and E9: exact trapezoid for Mr(CO2), and a cadmium standard whose stated triangular SD is a typo | Mr_CO2 = 44.0094; u_Mr = 0.0007182; shortest_95_Mr = [44.008, 44.0108]; c_Cd = 1002.7 | passed | published_value_reproduced |
| FX-03-TN1900-E15 | 03 | TN 1900 E15 reflection coefficient: complex output, Re 0.0074 and Im 0.0031 with u 0.0050 and 0.0045 | plug_in = [0.0074478, 0.0030803]; MC_mean = [0.0074478, 0.0030866]; MC_u = [0.00499, 0.004485]; MC_corr = 0.0329 | passed | published_value_reproduced |
| FX-05-TN1900-E16 | 05 | TN 1900 E16 oxygen isotopes: Deming slope 0.5253 with bootstrap u = 0.0018 | deming_slope = 0.525331; ols_slope = 0.525311; bootstrap_u = 0.0018; bootstrap_95 = [0.52186, 0.52892] | passed | published_value_reproduced |
| FX-06-TN1900-E30 | 06 | TN 1900 E30 W boson mass: DL consensus 80.378 GeV/c^2 with u = 0.018 | DL_mu = 80.3784; tau = 0.01903; tau2 = 0.000362; u_KH = 0.01758 | passed | published_value_reproduced |
| FX-13-TN1900-E33 | 13 | TN 1900 E33 hydrogen: the atomic weights differ, but by 5.2e-6, not the printed 2.4e-6 | orange_juice = [1.00798, 1.00798, 2.67561e-07]; tap_water = [1.00798, 1.00798, 2.67492e-07]; difference = 5.17e-06; z = 13.7 | passed | secondary_example |
| FX-06-TN1900-E31 | 06 | TN 1900 E31 milk fat: r = 0.998 and no mean difference, yet a proportional bias of 2.8 % | correlation = 0.9981; mean_difference = -0.000222; limits_of_agreement = [-0.1748, 0.1744]; paired_t_p = 0.986 | passed | published_value_reproduced |
| FX-06-TN1900-E28 | 06 | TN 1900 E28 ionization energies: spread between approximations 0.030, within 0.021 (relative errors) | tau_methods = 0.03017; sigma_within = 0.02065; MS_methods = 0.005887; MS_residual = 0.0004266 | passed | published_value_reproduced |
| FX-03-JCGM102-ADDITIVE | 03 | JCGM 102 9.2: a dominant rectangular common input shrinks the joint coverage factors to 2.28/1.87 | case1.r = 0.5; case2.r = 0.5; case3.r = 0.9; kp_GUF = 2.448 | passed | published_value_reproduced |
| FX-03-JCGM102-RX | 03 | JCGM 102 9.4: R, X, Z with a multivariate t on 3 degrees of freedom; u grows by sqrt(5) | y = [127.732, 219.846, 254.26]; u_GUF = [0.05803, 0.2413, 0.193]; r_RX_RZ = [-0.5884, -0.4853]; one_minus_r_XZ = 0.007488 | passed | published_value_reproduced |
| FX-04-QUANT-AVERAGING | 04 | Averaging quantized readings: without noise averaging does not reduce the error; noise of one step removes the bias | sd_0.bias = -0.3; sd_0.1.bias = -0.27725; sd_0.25.bias = -0.0888309; sd_0.5.bias = -0.0021772 | passed | analytic |
| FX-15-SHARED-STANDARD | 15 | Two instruments traced to one reference: the chain cancels in their difference, not in their mean | u_lab_reference = 0.0180278; corr_AB = 0.391609; u_difference = 0.0320156; u_difference_if_independent = 0.0409268 | passed | analytic |
| FX-16-LAB-BASELINES | 16 | Lab baselines: tilt from gravity (roll diverges near 90 degrees) and a 2-DOF chain at the golden ratio | eigenvalues = [0.381966, 2.61803]; omega = [0.618034, 1.61803]; omega_ratio = 2.61803; u_omega_first_order = [0.002394, 0.006267] | passed | analytic |
| FX-16-LAB25-BASELINES | 16 | Lab baselines: sensor lag after a heater step; a pixel average with common and structured errors | T_node_K = [0.951626, 3.93469, 6.32121, 9.50213]; T_sensor_K = [0.355006, 3.26826, 5.9125, 9.44681]; sensor_lag_K = [0.5966, 0.6664, 0.4087, 0.05532]; lag_peak_time_s = 25.58 | passed | analytic |
| FX-05-TN1900-E18 | 05 | TN 1900 E18 SO2 standard: c = 49.52 with u = 0.20 umol/mol; the printed calibration-only u 0.12 does not fit | beta = [0.307933, 49.6165]; outliers_removed = [0.995185, 0.988552]; c_C05 = 49.5169; u_calibration_part = 0.0578 | passed | published_value_reproduced |
| FX-04-ADC | 04 | Saturating 5-code quantizer: code probabilities and information loss | fisher_quantized = 2.17134; fisher_analog = 2.77778; information_ratio = 0.781683; uniform_noise_approx_var = 0.0833333 | passed | analytic |
| FX-05-YORK-PEARSON | 05 | York straight line on Pearson's data with York's weights | intercept = 5.47991; slope = -0.480533; u_intercept = 0.294971; u_slope = 0.057985 | passed | published_value_reproduced |
| FX-05-DEMING | 05 | Deming slope with variance ratio lambda = 1 and its error-free-x limit | slope = 0.973055; intercept = 0.159427; slope_lambda_to_inf = 0.967332; ols_slope = 0.967332 | passed | independent_numeric |
| FX-05-INVERSE | 05 | Linear inverse prediction x = (z - b)/a with correlated coefficients | x = 3; u_x_first_order = 0.136839; gradient_z_b_a = [0.5, -0.5, -1.5]; u_x_monte_carlo_full_size = 0.1382 | passed | analytic |
| FX-05-FIELLER | 05 | Fieller sets for a ratio: bounded, two rays, whole line | case1 = bounded; case2 = two_rays; case3 = whole_line; case4 = single_ray | passed | analytic |
| FX-05-LOD-NORMAL | 05 | Critical value and minimum detectable value, known blank SD | y_C = 1.64485; x_D = 1.64485; net_x_C = 0.822427 | passed | analytic |
| FX-05-LOD-POISSON | 05 | Exact Poisson critical count for a known background mean | c = 15; actual_false_positive = 0.0487404; normal_approx_threshold = 15.2015; actual_false_positive_of_normal_rule = 0.0487404 | passed | analytic |
| FX-05-GUM5-EX9 | 05 | GUM-5 Example 9: torque sensor calibration, OLS and WLS with LPU versus Bayesian posteriors | OLS.beta = 1.01065; WLS.beta = 1.00849; NI_Bayes.mean = 1.00921; Inf_Bayes.mean = 1.00909 | passed | published_value_reproduced |
| FX-05-GUM5-EX1 | 05 | GUM-5 Example 1: pH by bracketing two-point calibration and three-step interpolation | pH_X_25 = 7.00023; u_pH_X_25 = 0.004083; slope_b_per_mV = -0.0169754; q = 0.246923 | passed | published_value_reproduced |
| FX-05-GUM5-EX13 | 05 | GUM-5 Example 13: platinum resistance thermometer, implicit model, ten correlated temperatures | corr_t6_t10 = 0.9176; corr_t2_t9 = -0.3576; sensitivity_Cy_single = 0.3885; JCGM102_single.theta = 20.0232 | passed | published_value_reproduced |
| FX-05-GUM-H3 | 05 | GUM H.3: thermometer calibration by least squares and a correction predicted outside the range | y1 = -0.171204; u_y1 = 0.002878; y2 = 0.0021827; u_y2 = 0.0006679 | passed | published_value_reproduced |
| FX-06-GRR-BALANCED | 06 | Crossed gauge R&R: ANOVA table and method-of-moments components | SS.P = 51.4067; df.P = 4; MS.P = 12.8517; components_unconstrained.repeatability = 0.014 | passed | independent_numeric |
| FX-06-ICC-SF1979 | 06 | Shrout-Fleiss intraclass correlations on their 6 x 4 example | BMS = 11.2417; JMS = 32.4861; EMS = 1.01944; WMS = 6.26389 | passed | secondary_example |
| FX-06-KAPPA | 06 | Cohen kappa, linear and quadratic weighted kappa on a 3 x 3 table | p_o = 0.72; p_e = 0.333156; kappa = 0.580112; kappa_linear = 0.656853 | passed | independent_numeric |
| FX-06-FLEISS | 06 | Fleiss kappa, 10 subjects x 14 raters x 5 categories | P_bar = 0.378022; P_e = 0.212755; kappa = 0.209931 | passed | secondary_example |
| FX-06-KRIPPENDORFF | 06 | Krippendorff alpha on the 4-observer, 12-unit example with missing values | nominal = 0.743421; ordinal = 0.815388; interval = 0.849107; ratio = 0.797403 | passed | secondary_example |
| FX-06-CCC-BIAS | 06 | Perfect correlation, constant bias: Pearson 1, concordance below 1 | pearson = 1; ccc = 0.73913; ccc_identical = 1; bland_altman_mean_difference = 1 | passed | analytic |
| FX-06-PT-CONSENSUS | 06 | Proficiency-testing scores and random-effects consensus values | weighted_mean_tau0 = 10.1558; Q = 57.5835; birge_ratio = 3.39363; tau2_DL = 0.0456883 | passed | independent_numeric |
| FX-06-GTHEORY | 06 | One-facet p x r D-study: generalizability and dependability | E_rho2_n1 = 0.714286; E_rho2_n4 = 0.909091; Phi_n1 = 0.666667; Phi_n4 = 0.888889 | passed | analytic |
| FX-07-FRAC-2-4-1 | 07 | 2^(4-1) design with D = ABC: defining relation and aliases | defining_relation = I = ABCD; resolution = 4 | passed | analytic |
| FX-07-PB12 | 07 | 12-run Plackett-Burman design from its cyclic generator | columns_orthogonal = true; AB_correlation_with_other_main_effects = [-0.333333, 0.333333] | passed | analytic |
| FX-07-DSD-6 | 07 | Six-factor definitive screening design from a conference matrix | runs = 13; conference_CtC = 5 I; main_effects_mutually_orthogonal = true; main_effects_orthogonal_to_quadratic = true | passed | analytic |
| FX-07-CCD-BBD | 07 | Central composite and Box-Behnken point counts for three factors | ccd_factorial = 8; ccd_axial = 6; alpha_rotatable = 1.68179; alpha_face_centred = 1 | passed | analytic |
| FX-07-LENTH | 07 | Lenth pseudo standard error, margin of error and simultaneous margin | s0 = 1.35; PSE = 1.2; df = 5; ME = 3.0847 | passed | convention |
| FX-07-NIST-EDDY | 07 | NIST eddy current probe 2^3 factorial: coefficients, effects and residual SD sequence | coefficients.Mean = 2.65875; effects_high_minus_low.X1 = 3.1025 | passed | published_value_reproduced |
| FX-08-ANOVA-POWER | 08 | One-way ANOVA power from the noncentral F distribution | noncentrality = 5; F_crit = 3.35413; power = 0.457992 | passed | analytic |
| FX-08-SHARED-FLOOR | 08 | Precision floor from a shared calibration bias | n_for_u_0.25 = 45; var_mean_n_infinite = 0.04 | passed | analytic |
| FX-08-DESIGN-EFFECT | 08 | Design effect of equicorrelated clusters | deff = 1.4; effective_n_from_100_obs = 71.4286 | passed | analytic |
| FX-08-GROUP-SEQ | 08 | Pocock and O'Brien-Fleming boundaries, five looks, two-sided 0.05; naive peeking | pocock_constant = 2.41318; obf_final_constant = 2.04007; type_I_naive_1.96_each_look_exact = 0.1417; type_I_naive_simulated = 0.1405 | passed | independent_numeric |
| FX-08-TOST-POWER | 08 | Power of two one-sided tests with known standard error | power = 0.837308 | passed | analytic |
| FX-08-NIST-SAMPLESIZE | 08 | NIST handbook sample-size examples: z, iterated t, and proportion defective | N_z = 8.5638; N_t_one_iteration_df8 = 10.6; t_iteration_history = [9, 11, 11]; power_exact_noncentral_t_at_N = 0.9245 | passed | published_value_reproduced |
| FX-09-INTERP-COV | 09 | Variance of a linearly interpolated value from correlated samples with a shared term | variance_interpolated = 0.158125; shared_part = 0.04; variance_if_independent_and_no_shared = 0.095625 | passed | analytic |
| FX-09-PAIRWISE-NONPSD | 09 | Pairwise deletion produces a correlation matrix that is not positive semidefinite | r12 = 1; r23 = 1; r13 = -1; eigenvalues = [-1, 2, 2] | passed | analytic |
| FX-10-DFT | 10 | DFT convention, Parseval and periodic Hann window constants | X_0 = 64; X_5 = 96; parseval_residual = 0; hann_coherent_gain = 0.5 | passed | analytic |
| FX-10-PSD-WHITE | 10 | One-sided PSD level of white noise and Parseval in physical units | psd_level_expected_units2_per_Hz = 0.0018; variance = 0.09 | passed | analytic |
| FX-10-ALLAN-WHITE | 10 | Overlapping Allan variance of white rate noise equals sigma^2 / m | expected.1 = 1 | passed | analytic |
| FX-10-ZOH-FIRST-ORDER | 10 | Exact zero-order-hold discretisation of a first-order sensor (unit step) | a = 0.818731; z_10 = 0.864665; continuous_at_1s = 0.864665 | passed | analytic |
| FX-10-SP1065-SUITES | 10 | NIST SP 1065 frequency-stability test suites: seven Allan-family deviations | NBS_m1.ADEV = 91.2294; NBS_m2.ADEV = 115.808; 1000_m1.ADEV = 0.292232; 1000_m10.ADEV = 0.0996574 | passed | published_value_reproduced |
| FX-11-COV-INTERSECTION | 11 | Covariance intersection vs independent fusion | omega = 0.5 | passed | analytic |
| FX-11-KF-STEADY | 11 | Steady-state Kalman filter for a random walk in white noise | P_prior = 0.220998; gain = 0.180998; P_posterior = 0.180998; empirical_error_variance = 0.1802 | passed | analytic |
| FX-11-OFFSET-CONFOUNDING | 11 | Sensor offset and physical intercept are identifiable only with an anchor | singular_values_without_anchor = [3.16228, 1.57009e-16]; singular_values_with_anchor = [3.24422, 0.689248]; null_direction = [0.707107, 0.707107] | passed | analytic |
| FX-12-EIG-SCALAR | 12 | Expected information gain of one Gaussian reading | EIG_nats = 0.804719 | passed | analytic |
| FX-12-EIG-SHARED-OFFSET | 12 | Information saturation from a shared offset | EIG_n1 = 0.649641; EIG_n5 = 0.952119; EIG_n20 = 1.05648; EIG_limit = 1.09861 | passed | analytic |
| FX-12-FISHER-HETERO | 12 | Fisher information when the variance depends on the parameter | I_mean_term = 1; I_variance_term = 0.5; I_total = 1.5 | passed | analytic |
| FX-12-DOPT-QUADRATIC | 12 | D-optimal design for quadratic regression on [-1, 1] and its equivalence-theorem certificate | support = [-1, 0, 1]; weights = [0.333333, 0.333333, 0.333333]; det_M = 0.148148; max_sensitivity = 3 | passed | analytic |
| FX-12-COPT-CALIBRATION | 12 | c-optimal straight-line design for one prediction point: masses (1 +- x0)/2 | variance_factor_equal_weights = 1.36; variance_factor_c_optimal = 1; c_optimal_mass_at_plus_1 = 0.8; det_M_c_optimal = 0.64 | passed | analytic |
| FX-13-ATTENUATION | 13 | Regression dilution from error in the regressor and SIMEX extrapolation | reliability_ratio = 0.8; naive_slope_expected = 1.6; simex_quadratic_at_minus_1 = 1.94126; simex_exact_at_minus_1 = 2 | passed | analytic |
| FX-13-NOT-EQUIVALENT | 13 | A large p-value is not evidence of equivalence | p_two_sided = 0.738883; tost_90pct_ci = [-0.393456, 0.593456]; equivalent = false | passed | analytic |
| FX-13-SIMULTANEOUS-BAND | 13 | Pointwise 95 % bands under-cover a whole curve; a max-statistic band does not | pointwise_constant = 1.95996; simultaneous_constant = 2.894; joint_coverage_pointwise = 0.5724; joint_coverage_simultaneous = 0.9485 | passed | analytic |
| FX-09-CLOCK-ALIGN | 09 | Clock offset and drift from synchronization anchors with their covariance | u_offset_s = 0.001048; u_drift = 4.942e-07; corr_offset_drift = -0.8485; interval_coverage_drift = 0.9463 | passed | analytic |
| FX-14-SPECIFIC-RISK | 14 | Specific nonconformity probability for a normal posterior and a lower limit | P_nonconforming = 0.158655 | passed | analytic |
| FX-14-GLOBAL-RISK | 14 | Global consumer and producer risk with and without a guard band | consumer_risk_w0 = 0.00800608; producer_risk_w0 = 0.0148509; consumer_risk_w2u = 0.000194615; producer_risk_w2u = 0.100304 | passed | analytic |
| FX-14-EVPI-EVSI | 14 | EVPI and EVSI for accept/reject with value q, conjugate normal | EVPI = 0.266761; EVSI_one_obs = 0.197478; preposterior_sd = 0.816497 | passed | analytic |
| FX-14-CAL-VS-REPEATS | 14 | One independent calibration plus two repeats beats ten repeats under a shared offset | r_eff_A = 0.6; r_eff_B = 0.545455; EVSI_A = 0.187831; EVSI_B = 0.192972 | passed | analytic |
| FX-14-JCGM106 | 14 | JCGM 106 worked examples: specific conformance probabilities and global risks | p_c_zener = 0.91924; p_c_container = 0.98901; p_c_oil = 0.66263; resistor_p_conform = 0.90442 | passed | published_value_reproduced |
| FX-14-GUM5-EX10 | 14 | GUM-5 Example 10: air-quality conformity with a lognormal population prior | AU_0.17 = [1.982e-05, 0.05793]; AU_0.2 = [0.004993, 0.009108]; AU_0.22 = [0.0169, 0.001148]; AU_for_producer_risk_0.001 = 0.221 | passed | published_value_reproduced |
| FX-15-DRIFT-OOT | 15 | Out-of-tolerance probability under uncertain linear drift | P_oot_by_month.3 = 1.92784e-05; longest_interval_with_P_oot_le_0.05_months = 7 | passed | analytic |
| FX-05-STRD-NORRIS | 05 | NIST StRD Norris: straight-line calibration of ozone monitors | certified_estimates = [-0.262323, 1.00212]; certified_sd = [0.232818, 0.000429797]; certified_residual_sd = 0.884796; min_LRE_QR_scaled = 13.3 | passed | published_value_reproduced |
| FX-05-STRD-PONTIUS | 05 | NIST StRD Pontius: quadratic load-cell calibration | certified_estimates = [0.000673566, 7.32059e-07, -3.16082e-15]; certified_sd = [0.000107939, 1.57817e-10, 4.86653e-17]; certified_residual_sd = 0.000205177; min_LRE_QR_scaled = 13.7 | passed | published_value_reproduced |
| FX-13-STRD-LONGLEY | 13 | NIST StRD Longley: ill-conditioned macroeconomic regression | certified_residual_sd = 304.854; min_LRE_QR_scaled = 10.8; min_LRE_SVD_scaled = 10.9 | passed | published_value_reproduced |
| FX-06-NIST-NESTED | 06 | NIST resistivity gauge study: three-level nested repeatability, reproducibility, stability | level1_run1_computed = 0.06751; level1_run2_computed = 0.07786; level1_pooled_computed = 0.07287; level1_printed_not_reproduced.run1 = 0.0658 | passed | published_value_reproduced |
| FX-06-GUM5-EX12 | 06 | GUM-5 Example 12: between-bottle homogeneity where the ANOVA component is negative | SS_between = 2.924e-06; MS_between = 3.249e-07; SS_within = 1.962e-05; MS_within = 4.904e-07 | passed | published_value_reproduced |
| FX-06-GUM-H5 | 06 | GUM H.5: between-day effect in a Zener standard decides between u = 13 and 18 microvolt | grand_mean_V = 10.0001; s_daily_means_uV = 57.09; s_a_uV = 127.7; s_b_uV = 84.89 | passed | published_value_reproduced |
<!-- END GENERATED -->

## Notes on selected fixtures

- **FX-05-YORK-PEARSON.** Slope, intercept, standard errors and the ordinary least-squares line reproduce Cantrell (2008, R56) Table 2 to every printed digit. The standard errors in that table are multiplied by `sqrt(S/(n-2))`, where S is the York objective at the minimum: York's unscaled values 0.0580 and 0.2950 become 0.0706 and 0.359. The library must say which of the two it returns.
- **Recalled, not read.** The next two fixtures (class `secondary_example`) check values recalled from the literature; read the cited sources before upgrading them. The third (class `independent_numeric`) computes its constants by integration and simulation and uses recalled table values only as a cross-check.
- **FX-06-ICC-SF1979.** All six Shrout and Fleiss intraclass correlations agree to two decimals with the values commonly quoted for their example. Cronbach's alpha with judges treated as items equals ICC(3,k) exactly. The quoted values were recalled, not read: read R45 to upgrade the evidence.
- **FX-06-KRIPPENDORFF.** Nominal, ordinal, interval and ratio alpha agree to three decimals with the values recalled from Krippendorff's computing note.
- **FX-08-GROUP-SEQ.** The Pocock constant and the O'Brien-Fleming final constant for five looks agree to three decimals with the commonly tabulated 2.413 and 2.040. A simulation of the score process confirms the overall level.

## Adding a fixture

Add a function to `tools/compute_fixtures.py` that computes the oracle, performs a check that is independent in method, and records evidence honestly. Run the script and then `tools/build_docs.py` to regenerate this catalogue, then `tools/check_roadmap.py` to confirm that every cited fixture ID exists and every number quoted next to it matches.

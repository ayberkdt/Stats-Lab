# Changes in version 3 of the roadmap

Version 3 turns the roadmap from prose into a checked specification. Every number an acceptance test needs comes from an oracle fixture with an independent check. Every source carries a verification level backed by a machine-readable record. A consistency gate fails the package if a citation, a fixture ID or a quoted number does not match its source.

In numbers (the generated tables below are authoritative):

- All sixteen GUM-5:2026 examples, all six examples of JCGM 100 Annex H, JCGM 101 examples 9.2 to 9.5, JCGM 102 examples 9.2 to 9.5, the JCGM 106 worked examples and 28 NIST TN 1900 examples (GUM-5 Example 11 only in part) are reproduced by independent code, together with the NIST SP 1065 suites, three NIST StRD data sets and three NIST/SEMATECH handbook fixtures. TN 1900 E33 was checked: its printed estimates do not reproduce.
- Where a printed value or statement does not reproduce, the fixture records it in a `source_discrepancy` field, and Table 19.2 lists all of them. None is used as an oracle.
- Every work package from 02 to 16 has fixtures, including analytic baselines for laboratories 2 to 5 of 16.
- `tools/compute_fixtures.py` is deterministic: a rerun reproduces `data/fixtures.json` byte for byte.

## New machinery

| Item | What it does |
|---|---|
| `data/references.json` | One record per source (v2 had 64 rows, many grouped) with type, identifiers and the work packages that cite it |
| `tools/verify_refs.py` | Checks every DOI against its Crossref record (title, year, volume, first page) and caches the responses in `data/crossref_cache/` |
| `data/abstract_checks.json` | Citing sentences compared with the abstract (Crossref, OpenAlex or Semantic Scholar) for the 124 DOI references that have one: result per reference and the corrections made |
| `data/catalogue_verification.json` | Evidence for standards and books without a DOI (catalogue pages, catalogue search snippets, Open Library records, the repository file check for R33) |
| `data/source_reads.json` | Which sections, tables and examples were actually read |
| `tools/compute_fixtures.py` | Computes the oracle fixtures (numpy/scipy, development only). Each has an independent check; the script exits 1 if any fails, and reruns give an identical `fixtures.json` |
| `DISCREPANCY` in `tools/compute_fixtures.py` | Explicit register of printed source values that independent computation does not reproduce. It becomes the `source_discrepancy` field of a fixture and feeds Tables C.1 and 19.2 and the Turkish summary, instead of a keyword search of the notes |
| `data/external/` | NIST StRD Norris, Pontius and Longley, and the NIST gauge-study file MPC61.DAT, each with its SHA-256 |
| `tools/build_docs.py` | Generates the tables of 19, 20, 21 and 22 and the summaries in CHANGES_v3 and README_TR with `datawiz.tablo`, and writes the table audit |
| `tools/check_roadmap.py` | Gate E1 to E13: citations exist and are all used; each Sources line lists the IDs its file cites; the reference-evidence counts of the Turkish summary match Table 19.1 and the abstract-check counts match data/abstract_checks.json; every VIM glossary row carries its UME 2008 term and page; fixture IDs exist and every fixture passes its check; DOI records agree with Crossref; numbers quoted next to a fixture match it; generated-block markers, cross-file names, benchmark IDs, forbidden wording, encoding |
| 20_ORACLE_FIXTURES.md | Fixture catalogue and the rules for turning a fixture into a repository test |
| 22_GLOSSARY_EN_TR.md | VIM and JCGM 106 terms with entry numbers checked against the source text; Turkish VIM terms from the UME 2008 edition (R182), with the earlier working terms that differ in Table 22.2; JCGM 106 terms as working translations |
| 21_TRACEABILITY_MATRIX.md | Sources, fixtures and benchmarks per work package |

## Published results reproduced by independent code

The table is generated from `data/fixtures.json`. Every printed value that did not reproduce is described in the fixture's note, listed in its `source_discrepancy` field, and excluded from its oracle.

<!-- BEGIN GENERATED -->
**Table C.1. 65 of 128 fixtures reproduce published results; 28 of those also record printed values that did not reproduce.** Sources: 195 entries, 159 of 159 DOI records match Crossref, 15 sources read in the sections listed in `data/source_reads.json`.

| Fixture | WP | Published result | Printed values that did not reproduce |
|:---|:---|:---|:---|
| FX-03-TN1900-E2 | 03 | NIST TN 1900 Example E2: Type A evaluation of 22 daily maximum temperatures | none |
| FX-03-TN1900-E3 | 03 | NIST TN 1900 Example E3: falling-ball viscometer, Monte Carlo versus plug-in | yes, see note |
| FX-03-GUM-H1 | 03 | GUM H.1 end-gauge calibration: first-order budget and the second-order terms | none |
| FX-03-JCGM101-GAUGE | 03 | JCGM 101 9.5 gauge block by Monte Carlo: u grows from 32 nm (GUF) to 36 nm (MCM) | none |
| FX-03-JCGM101-TOL | 03 | JCGM 101 7.9.2 numerical tolerance from the number of meaningful digits | none |
| FX-03-GUM-ROUNDING | 03 | JCGM 100 7.2.6 rounding examples | none |
| FX-03-GUM5-EX7 | 03 | GUM-5 Example 7: weight calibration where first-order GUF understates u by about 30 % | yes, see note |
| FX-03-JCGM102-POLAR | 03 | JCGM 102 9.3: Cartesian to polar, where first order fails near the origin | none |
| FX-03-GUM5-EX6 | 03 | GUM-5 Example 6: sum of four inputs, where the GUF interval fails for a dominant rectangle | none |
| FX-03-GUM5-EX3 | 03 | GUM-5 Example 3: relative molecular mass of glucose from standard atomic-weight intervals | none |
| FX-03-GUM5-EX14 | 03 | GUM-5 Example 14: decay-corrected activity and a linearization check | yes, see note |
| FX-03-GUM5-EX15 | 03 | GUM-5 Example 15: destructive breaking-force test, GUF and MCM using different inputs | yes, see note |
| FX-03-GUM-H2 | 03 | GUM H.2: correlated inputs make u(R) 0.071 ohm instead of 0.195 ohm | yes, see note |
| FX-03-GUM5-EX4 | 03 | GUM-5 Example 4: gravimetric gas mixture, multivariate LPU with singular composition covariances | yes, see note |
| FX-03-GUM5-EX16 | 03 | GUM-5 Example 16: comparison loss X1^2 + X2^2, where first order gives zero at the matched point | none |
| FX-03-GUM5-EX8 | 03 | GUM-5 Example 8: gauge block, and a decomposition of the 32 nm (GUF) to 36 nm (MCM) gap | none |
| FX-03-GUM5-EX2 | 03 | GUM-5 Example 2: benzo[a]pyrene, where the Monte Carlo mean and SD do not exist but the interval does | none |
| FX-03-GUM5-EX5 | 03 | GUM-5 Example 5: greenhouse-gas inventory; repeated activity data are one quantity | yes, see note |
| FX-05-GUM5-EX11 | 05 | GUM-5 Example 11: Fourier-curve area; the information criteria of Table 11.1 and their convention | yes, see note |
| FX-03-JCGM101-MASS | 03 | JCGM 101 9.3 mass calibration: first-order u is 0.0539 mg, the exact u 0.0755 mg (printed MCM 0.0754) | none |
| FX-03-GUM-H4 | 03 | GUM H.4 radon activity: the ratio of correlated means needs r = 0.646; the mean ratio does not | yes, see note |
| FX-02-GUM-H6 | 02 | GUM H.6 Rockwell C hardness: a method-defined quantity whose largest component is the definition itself | yes, see note |
| FX-10-TN1900-E20 | 10 | TN 1900 E20 thermal bath: autocorrelation makes u(mean) about three times the naive value | none |
| FX-06-TN1900-E21 | 06 | TN 1900 E21 Newtonian constant: random-effects MLE gives 6.67381 with tau = 3.8 times the median u | yes, see note |
| FX-05-TN1900-E17 | 05 | TN 1900 E17 gas analysis: errors-in-variables slope through the origin and its Monte Carlo uncertainty | none |
| FX-05-TN1900-E7 | 05 | TN 1900 E7 thermistor: cubic calibration function and its inversion by root selection | none |
| FX-16-TN1900-E14 | 16 | TN 1900 E14 alumina: Weibull characteristic strength 383 MPa and mean strength 365 MPa | none |
| FX-09-TN1900-E22 | 09 | TN 1900 E22 copper in flour: one value of 28.95 moves the mean to 4.28; Huber gives 3.21 | none |
| FX-13-TN1900-E19 | 13 | TN 1900 E19 thrombolysis: a 53 % odds reduction shrinks to 27 % under a sceptical prior | yes, see note |
| FX-06-TN1900-E23 | 06 | TN 1900 E23 tritium half-life: consensus 4497 d; finite-dof Monte Carlo raises u from 4.85 to 4.99 d | none |
| FX-06-TN1900-E24 | 06 | TN 1900 E24 leukocytes: counts that sum to 100 and cannot go negative, plus examiner scatter | none |
| FX-05-TN1900-E25 | 05 | TN 1900 E25 yeast cells: Poisson mean 4.68 with a Jeffreys-prior gamma posterior | none |
| FX-05-TN1900-E27 | 05 | TN 1900 E27 ballistic limit: v50 = 410 m/s; the 95 % Fieller and profile-likelihood sets are unbounded | yes, see note |
| FX-06-TN1900-E12 | 06 | TN 1900 E12 tin solution: two results, six combinations, from u = 0.007 to an interval ten times wider | yes, see note |
| FX-03-TN1900-E11 | 03 | TN 1900 E11 microwave attenuator: a sum of nine inputs whose shortest 68 % region excludes the mean | none |
| FX-06-TN1900-E10 | 06 | TN 1900 E10 PCB 28: consensus 33.6 ng/g; the printed interval belongs to REML, the printed u to DL | yes, see note |
| FX-03-TN1900-E4 | 03 | TN 1900 E4 Pitot tube: 40.64 m/s with u = 0.25 m/s, from v = sqrt(Delta R T / p) without the factor 2 | yes, see note |
| FX-03-TN1900-E26 | 03 | TN 1900 E26 refractive index: n_G = 1.517287 with u = 0.000002 | yes, see note |
| FX-02-TN1900-E1 | 02 | TN 1900 E1 weighing: 50.284 g with u = 0.0071 g; the repeated reference weighing shares its masses | none |
| FX-03-TN1900-E13 | 03 | TN 1900 E13 thermal expansion: t3 inputs keep u but shorten the 95 % and lengthen the 99 % interval | none |
| FX-03-TN1900-E8-E9 | 03 | TN 1900 E8 and E9: exact trapezoid for Mr(CO2), and a cadmium standard whose stated triangular SD is a typo | yes, see note |
| FX-03-TN1900-E15 | 03 | TN 1900 E15 reflection coefficient: complex output, Re 0.0074 and Im 0.0031 with u 0.0050 and 0.0045 | none |
| FX-05-TN1900-E16 | 05 | TN 1900 E16 oxygen isotopes: Deming slope 0.5253 with bootstrap u = 0.0018 | none |
| FX-06-TN1900-E30 | 06 | TN 1900 E30 W boson mass: DL consensus 80.378 GeV/c^2 with u = 0.018 | yes, see note |
| FX-06-TN1900-E31 | 06 | TN 1900 E31 milk fat: r = 0.998 and no mean difference, yet a proportional bias of 2.8 % | none |
| FX-06-TN1900-E28 | 06 | TN 1900 E28 ionization energies: spread between approximations 0.030, within 0.021 (relative errors) | yes, see note |
| FX-03-JCGM102-ADDITIVE | 03 | JCGM 102 9.2: a dominant rectangular common input shrinks the joint coverage factors to 2.28/1.87 | none |
| FX-03-JCGM102-RX | 03 | JCGM 102 9.4: R, X, Z with a multivariate t on 3 degrees of freedom; u grows by sqrt(5) | yes, see note |
| FX-05-TN1900-E18 | 05 | TN 1900 E18 SO2 standard: c = 49.52 with u = 0.20 umol/mol; the printed calibration-only u 0.12 does not fit | yes, see note |
| FX-05-YORK-PEARSON | 05 | York straight line on Pearson's data with York's weights | none |
| FX-05-GUM5-EX9 | 05 | GUM-5 Example 9: torque sensor calibration, OLS and WLS with LPU versus Bayesian posteriors | yes, see note |
| FX-05-GUM5-EX1 | 05 | GUM-5 Example 1: pH by bracketing two-point calibration and three-step interpolation | yes, see note |
| FX-05-GUM5-EX13 | 05 | GUM-5 Example 13: platinum resistance thermometer, implicit model, ten correlated temperatures | yes (JCGM 102 9.5.2.6), see note |
| FX-05-GUM-H3 | 05 | GUM H.3: thermometer calibration by least squares and a correction predicted outside the range | none |
| FX-07-NIST-EDDY | 07 | NIST eddy current probe 2^3 factorial: coefficients, effects and residual SD sequence | none |
| FX-08-NIST-SAMPLESIZE | 08 | NIST handbook sample-size examples: z, iterated t, and proportion defective | none |
| FX-10-SP1065-SUITES | 10 | NIST SP 1065 frequency-stability test suites: seven Allan-family deviations | none |
| FX-14-JCGM106 | 14 | JCGM 106 worked examples: specific conformance probabilities and global risks | none |
| FX-14-GUM5-EX10 | 14 | GUM-5 Example 10: air-quality conformity with a lognormal population prior | none |
| FX-05-STRD-NORRIS | 05 | NIST StRD Norris: straight-line calibration of ozone monitors | none |
| FX-05-STRD-PONTIUS | 05 | NIST StRD Pontius: quadratic load-cell calibration | none |
| FX-13-STRD-LONGLEY | 13 | NIST StRD Longley: ill-conditioned macroeconomic regression | none |
| FX-06-NIST-NESTED | 06 | NIST resistivity gauge study: three-level nested repeatability, reproducibility, stability | yes, see note |
| FX-06-GUM5-EX12 | 06 | GUM-5 Example 12: between-bottle homogeneity where the ANOVA component is negative | yes, see note |
| FX-06-GUM-H5 | 06 | GUM H.5: between-day effect in a Zener standard decides between u = 13 and 18 microvolt | yes, see note |
<!-- END GENERATED -->

## Corrections to version 2

| Area | Version 2 said | Version 3 says |
|---|---|---|
| 19, 03 | GUM-5:2026 could not be confirmed | It exists (Crossref record, BIPM PDF read); all sixteen examples were read, fifteen reproduced and Example 11 in part |
| 03 (Reuse and references) | Amendment 1 procedure unknown, read before coding | Its content is stated exactly, together with the GUM 5.1.2 NOTE terms including the linear-cubic term |
| 03 C | Adaptive Monte Carlo rule paraphrased | JCGM 101 7.9.4 stated step by step from the text |
| 05 B | Deming formula only | Conjugate form for large lambda; the naive form keeps about four digits at lambda = 1e12 |
| 05 B | York standard errors | Two conventions (scaled by sqrt(S/(n-2)) or not) shown to differ by 22 % on the classic test |
| 05 C | Fieller sets can be empty | Four shapes including the single ray; never empty for a valid covariance |
| 05 D | (absent) | Calibration design: c-optimal masses (1 ± x0)/2, D- and I-optimal end points |
| 06 E | ISO 13528 defines three scores | It defines several (D, D%, z, z′, zeta, E_n); amendment 2026 listed |
| 06 F | Weighted kappa equals an ICC "on a constructed table" | Quadratic weighted kappa equals the CCC with divisor n for every equally spaced table; equals the ANOVA ICC only to O(1/n) |
| 06 F | Alpha is a lower bound only under rare assumptions | Lower bound with uncorrelated errors, exact only under essential tau-equivalence, can overestimate with correlated errors |
| 07 B | Minimum aberration as "fewest shortest words" | Lexicographic minimization of the word-length pattern |
| 08 B | Naive peeking type I error by simulation | Exact 0.1417 by recursive numerical integration |
| 12 A | Equivalence theorem misstated | Maximum of the sensitivity function equals p; directional derivative maximum is 0 |
| 12 B | Greedy (1 - 1/e) for submodular objectives | Requires a cardinality constraint; 1/2 under matroids; none under knapsack; I(theta; y_A) is not submodular with shared offsets |
| 19 | R108 DOI | Corrected (the v2 DOI resolves to another article) |
| 19 | ISO 11929-1:2019 | Replaced by the 2025 third edition; R69 now cites it |
| 19 | ISO 5725-2:2025 | Not confirmed; ISO's catalogue lists the 2019 edition as withdrawn; a reseller record names no replacement, and a draft revision ISO/DIS 5725-2 was seen |

## Content added per work package

- **02:** representational foundations (representation and uniqueness theorems, conjoint measurement); scale evidence (declared, conventional, tested); quantity kinds of equal dimension.
- **03:** Type A under JCGM 101 versus the GUM; Kragten step bias; official examples.
- **04:** quantizer information loss and the averaging of quantized readings, with fixtures.
- **05:** classical, inverse and Bayesian estimators; Gleser-Hwang; multiple-use calibration intervals; Hubaux-Vos and ISO 11929 detection limits; StRD calibration data; GUM-5 Example 9.
- **06:** MLS and Satterthwaite intervals for gauge ratios; kappa paradoxes and alternatives; consensus estimators compared; PT score interpretation; reliability sample size; G-theory symmetry; NIST nested gauge study; GUM-5 Example 12.
- **07:** word-length pattern; DSD from conference matrices; PB12 partial aliasing; split-plot analysis with REML and Kenward-Roger.
- **08:** post hoc power; alpha spending; anytime-valid inference; reliability sample size.
- **09:** robust scale when the MAD is zero; pairwise-deletion non-PSD fixture; interpolation covariance fixture.
- **10:** window constants, PSD normalization, Allan slopes for inertial sensors; IEEE 1139-2022.
- **11:** covariance intersection fixture; discrepancy identifiability (Brynjarsdóttir-O'Hagan); profile-likelihood classification; approximation-error model.
- **12:** equivalence-theorem certificate; nested Monte Carlo rates; submodularity limits.
- **13:** regression dilution and SIMEX fixture; the non-equivalence counterexample; StRD Longley.
- **14:** JCGM 106 examples; calibration-versus-repeats net-value fixture; regression-based partial EVPI.
- **15:** drift out-of-tolerance oracle and a shared-standard traceability case.
- **16:** numeric acceptance for laboratory 1 tied to fixtures, analytic baselines for laboratories 2 to 5, and a material-strength application.
- **17:** 23 benchmark rows, 22 tied to fixtures; the roadmap gate.
- **18:** empirical tests of quantitative structure as a research direction.

## Process

Seven independent review rounds of the fixtures returned 12, 10, 11, 9, 8, 8 and 9 findings, two consistency audits of the package returned 30 and 10, and separate checks of TN 1900 E18 and of the JCGM 101/102 cross-checks returned 5 each. A later review of the edited text returned 12 findings, a third consistency audit 5, and three further fixture rounds, which recomputed 30 randomly chosen fixtures from their inputs alone, found 29 in agreement and returned 12 wording or specification fixes; the thirtieth (FX-08-GROUP-SEQ) had Pocock and O'Brien-Fleming constants off in the fifth decimal because of the default multivariate-normal tolerance, and now uses recursive integration (2.41318 and 2.04007). Each finding was checked by computation before it was applied; several corrected the package's own claims about errors in sources. For the 124 DOI references with an abstract in Crossref (39), OpenAlex (83) or Semantic Scholar (2), every citing sentence was compared with the abstract: 105 were supported, 17 could not be decided from the abstract, and 2 (R61, R78) did not match their papers and were rewritten; none contradicts its abstract now. The R62 guarantee (at least 100P % of intervals cover with confidence 1 - alpha) replaced a wrong contrast with R61; R139 is no longer cited for nested Monte Carlo; 20 further citations were narrowed to what the abstract states. The 33 DOI references with no abstract in these services and no read record were checked by title only; all are cited for their topic, and the TN 1297 citation (R169) was reworded. The Turkish VIM column was compared with the UME 2008 edition (R182) by a script that locates each entry by its English term: all 65 rows matched, and 26 working terms were replaced by the UME terms. Running the gate before every change is the recommended practice for maintaining the package.

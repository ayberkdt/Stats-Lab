# 07 — Classical design of experiments and execution plan [P0]

## Purpose and reuse

The existing code already covers two kinds of design:

- `measurement/design/optimal/classical.py`: information-matrix criteria, and approximate and exact designs;
- `uq.sampling`: space-filling designs.

This package adds physical experiment designs with factor semantics, run constraints and the analysis that matches each design. Use these sources, reading the relevant chapters where accessible:

- the NIST DOE handbook (R15);
- Montgomery (R24a) and Box, Hunter and Hunter (R24b);
- Atkinson, Donev and Tobias (R175);
- the primary papers cited per design below.

Do not duplicate regression or optimizers.

## A. Data model and protocol

**Types.** `Factor` has:

- name and unit;
- kind: quantitative, categorical, mixture, noise or control;
- allowed levels or range, and coding map;
- a hard-to-change flag and safety constraints.

The other types are `ExperimentalUnit`, `Block`, `WholePlot`, `Subplot`, `RunPlan`, `Response`, `Contrast`, `RandomizationRecord` and `ExperimentProtocol`.

**What the plan records.**

- Target versus actual settings.
- Assignment probabilities if the design is adaptive.
- Order restrictions, and warm-up and washout periods.
- Repeated measures versus true replicates.
- Calibration and check runs.
- Independently randomized units.
- Budget and abort criteria.

**Schedules.** Generate deterministic seeded schedules, and never rerandomize after seeing outcomes. Fingerprint the prospective protocol. Later amendments are versioned and justified. Export a human-readable run sheet and a machine-readable plan.

Randomization, replication and blocking remain the three principles that make the analysis valid. Randomization in particular justifies the permutation analysis of section C.

## B. Design families

### B1. Two-level factorial and fractional factorial designs

**Full factorials** with arbitrary levels: coded orthogonal contrasts, interactions and hierarchy.

**Two-level fractional factorials** (Box and Hunter, R100):

- generators, and the defining relation computed in GF(2);
- alias sets including signs, resolution and confounding;
- report estimable contrasts, never falsely separate aliased terms (FX-07-FRAC-2-4-1: D = ABC gives I = ABCD, resolution 4, AB aliased with CD).

**Choosing among fractions of the same size.** Use the word-length pattern `(A_3, A_4, ...)`, where `A_k` counts defining words of length k. A minimum-aberration design (Fries and Hunter, R104) minimizes `A_3` first, then `A_4` among the designs tied on `A_3`, and so on; the first difference decides. Provide foldover and augmentation plans.

### B2. Plackett-Burman screening (R101)

Support only orders whose construction is verified (FX-07-PB12: the 12-run design from its cyclic generator has orthogonal columns, and every two-factor interaction column correlates with each other main-effect column at -0.333333 or 0.333333). This partial aliasing means that an active interaction biases every main effect slightly instead of one effect completely. The report must explain it.

### B3. Definitive screening designs (R25, R106)

For an even number m of factors, build the design from the rows of a conference matrix C of order m, its negation `-C` and one centre run. A conference matrix has a zero diagonal, ±1 elsewhere, and `C^T C = (m - 1) I`. This construction (R106) gives globally optimal definitive screening designs but works only for even m; the original designs of R25 come from a computer search.

The resulting design has three properties (FX-07-DSD-6: six factors in 13 runs from a Paley conference matrix of order 6, `C^T C = 5 I`):

- main effects are mutually orthogonal;
- main effects are orthogonal to all quadratic effects;
- main effects are orthogonal to all two-factor interactions.

Verify these properties for every supported m. Do not label arbitrary three-level points as a definitive screening design.

### B4. Response surface designs

- **Central composite designs** (Box and Wilson, R102): circumscribed, inscribed or face-centred, with a factorial core and replicated centre points. For rotatability the axial distance is the fourth root of the number of factorial points (FX-07-CCD-BBD: 8 factorial points, 6 axial points, axial distance 1.68179; face-centred uses 1).
- **Box-Behnken designs** (R103) for at least three factors (FX-07-CCD-BBD: 12 edge-midpoint runs for three factors plus centre points).
- Ensure physical limits after decoding.

**Analysis of a second-order model.** Report the stationary point, the eigenstructure of the Hessian, ridge or feasible optimization, and lack of fit. Do not extrapolate a fitted response surface as physical truth.

### B5. Blocking, split-plot, mixture and space-filling designs

- **Blocks:** randomized complete and incomplete blocks (supported balanced cases), Latin squares, and repeated measures.
- **Split-plot designs** (Jones and Nachtsheim, R108) arise whenever a factor is hard to change:
  - Separate the whole-plot and subplot error strata, and randomize at both levels.
  - Analyse with REML (existing mixed models) and Kenward-Roger degrees of freedom (R99).
  - Split-plot optimal design uses the covariance with whole-plot effects, not IID D-optimality.
- **Mixtures:** simplex-lattice and simplex-centroid designs with Scheffé models (R107; monograph R174), and constrained mixtures. Check that components sum to one and use the correct compositional basis.
- **Space filling:** use the existing LHS and Sobol designs, and choose discrepancy and maximin criteria. Distinguish experimental exploration from probabilistic sampling.

### B6. Sequences, failures and resources

- The usual sequence is screening, then augmentation, then optimization.
- Handle missing runs, interrupted blocks, blocked resource schedules and infeasible designs. Repair by prospective redesign, not by pretending that a balanced ANOVA remains valid.
- Provide randomization restrictions and balance diagnostics.
- Track cost, the number of independent units and physical setup constraints separately from the number of recorded rows.

## C. Analysis and diagnostics

**Design matrix.** Build it with explicit column terms and contrast coding. Use QR/SVD rank, the nullspace or alias matrix, and a condition number scaled by physical units.

**What to report.**

- Degrees of freedom, and pure error and lack of fit when replicated settings support them.
- Fixed effects with their covariance, interaction plots, residual and run-order diagnostics, and prediction intervals.
- Estimated effects in both physical units and coded units.

**Modelling choices.**

- Use GLS or a mixed model for correlated errors.
- For randomization tests, permute according to the assignment mechanism (within blocks or whole plots), not across arbitrary rows.
- Handle categorical terms, multiple outcomes and a predeclared family of contrasts.

### C1. Unreplicated two-level factorials

An unreplicated two-level factorial has no pure error. Provide:

- half-normal effect plots (Daniel, R105) and normal effect plots;
- Lenth's pseudo standard error, margin of error and simultaneous margin of error (R52).

Label both as screening tools that assume effect sparsity.

**Lenth's construction** for m contrasts c_j:

1. `s0 = 1.5 median|c_j|`;
2. `PSE = 1.5 median(|c_j| : |c_j| < 2.5 s0)`;
3. reference t distribution with `m/3` degrees of freedom;
4. `ME = t(0.975, m/3) PSE`;
5. `SME = t(gamma, m/3) PSE` with `gamma = (1 + 0.95^(1/m)) / 2`.

These constants are recalled, not read: read R52 before coding them, and record the page. The fixture plants two active effects among 15 contrasts (FX-07-LENTH: s0 = 1.35, PSE = 1.2, 5 degrees of freedom, ME = 3.0847, SME = 6.26238). Only the two planted effects exceed SME.

A second test with half of the effects active must show the method losing power, and the report states it.

## D. Acceptance fixtures

- **Factorials.**
  - Complete 2^3 design: X'X is diagonal for the full coded basis.
  - Fractional 2^(3-1) with C = AB: I = ABC, A = BC, B = AC, C = AB.
  - 2^(4-1) with D = ABC (FX-07-FRAC-2-4-1).
  - Rank and signs verified by enumeration; foldover separates aliases.
  - A known synthetic interaction shows how a main-effects-only interpretation goes wrong.
- **Response surface and screening designs.**
  - CCD point counts and rotatability under documented conditions, and Box-Behnken points with centre replication (FX-07-CCD-BBD).
  - Mixture designs sum to one and include the simplex vertices.
  - PB12 orthogonality and partial aliasing (FX-07-PB12).
  - Definitive screening orthogonality (FX-07-DSD-6).
  - Check the PB generator against R101 before calling it the published table.
- **Blocks and split plots.**
  - A block design in which treatment is confounded with day fails estimability.
  - A split-plot design on simulated mixed-effects data compares correct and naive standard errors over repeated simulation.
  - Randomization preserves blocks and whole plots, and repeated measurements do not inflate the independent n.
- **External parity.**
  - The NIST eddy-current probe case study (R15, read) is reproduced in FX-07-NIST-EDDY: a 2³ full factorial in eight randomized runs, eight least-squares coefficients (X1 1.55125, X2 -0.43375), and the residual standard deviation as terms are added, from 1.74106 down to 0.18031 (FX-07-NIST-EDDY: 1.55125, -0.43375, 1.74106, 0.18031).
  - The handbook table titled "Effect Estimate" lists regression coefficients. The high-minus-low effect is twice as large, 3.1025 Ω for X1 (FX-07-NIST-EDDY: 3.1025). The analysis API must label which quantity it reports.
  - Other NIST full, fractional and RSM examples (R15) reproduce effect estimates and lack of fit, with an input transcription record.
  - Cross-check with independent algebra or an R model formula.
  - Test scale and label invariance, seed determinism and rejection of infeasible candidates.

Deliver:

- a plan-generation API and a DOE analysis adapter;
- plots: alias map, factor and interaction plots, response surface, run order;
- a guide and a runnable example.

No unsupported design is advertised as implemented.

**Sources:** R15, R24a, R24b, R25, R52, R99, R100, R101, R102, R103, R104, R105, R106, R107, R108, R174, R175.

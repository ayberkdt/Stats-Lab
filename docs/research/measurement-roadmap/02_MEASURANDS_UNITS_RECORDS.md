# 02 — Physical quantities, measurands, scale types and the uncertainty-source graph [P0]

## Objective

Represent what is measured, under which conditions, and what a result means before collecting numbers. Use the VIM (R01), the SI Brochure (R02) and GUM-6 (R08).

Define a measurand operationally. For example, "average surface temperature over a defined area, time interval and thermal boundary condition", not simply "temperature". A measurand may be:

- a scalar, vector or tensor;
- a time function or spectrum;
- a derived statistic.

Preserve the spatial frame, reference epoch, orientation and basis where they apply. If the measurand is not defined, stop with an informative diagnostic rather than invent a value.

**Method-defined quantities.** Some quantities exist only through a written procedure: hardness, many test-method results, conventional loss values. GUM H.6 (R03, read) treats Rockwell C hardness, defined as 100 scale units minus the mean depth of five indentations made by a machine traceable to the national standard machine.

- The fixture reproduces u_c = 0.55 Rockwell units for a 64.0 HRC block. The component for the national machine and the incomplete definition of hardness carries 81 % of the variance (FX-02-GUM-H6: 0.5542, 64.0, 0.814).
- That component includes definitional uncertainty in the sense of VIM 2.27 (R01); GUM does not split it from the national machine's own uncertainty. Repetition on the user's machine does not reduce it.
- A `Measurand` for such a quantity names the procedure and its version, and its `UncertaintySource` list keeps the definitional component separate.

## A. Units, quantity kinds and semantics

Propose the following types:

- `Dimension`: rational exponents of the seven SI base dimensions;
- `Unit`: scale, offset, symbol, dimension and kind;
- `QuantityValue`, `Measurand`, `MeasurementContext`, `InfluenceQuantity`, `MeasurementProcedure`.

**Parser.** Implement a restricted, unambiguous parser for supported SI prefixes, products, quotients and powers. Reject ambiguous text and unsupported logarithmic units.

**Conversion.** SI conversion is `x_SI = a x + b`. A covariance transforms by `D Sigma D^T`, where `D` contains the scales but not the offsets (FX-02-UNIT-COV: correlation 0.6 is unchanged by Pa to kPa; 20 °C maps to 293.15 K while a variance of 0.04 stays 0.04).

**Kind is part of a quantity's identity, not decoration.** Quantities of the same dimension can be of different kinds:

- torque (N m) and energy (J);
- frequency (Hz), activity (Bq) and angular velocity (rad/s);
- plane angle (rad) and solid angle (sr), which the SI Brochure (R02) treats as dimensionless derived units with special names.

Rules for kinds:

- Arithmetic across kinds requires an explicit, registered physical operation. Equal dimension is not enough.
- Do not treat radians, strain, percent, probability or decibels as interchangeable just because each is dimensionless. Represent angular and logarithmic-ratio kinds explicitly.
- For logarithmic ratios, distinguish `10 log10` of a power ratio from `20 log10` of an amplitude ratio. The latter assumes matching impedance.
- A temperature interval and an absolute temperature are different kinds (20 °C versus a 20 K difference). Physical laws use absolute temperatures.

**Compatibility.** Define unit compatibility and frame compatibility before any arithmetic. There is no silent conversion between coordinate frames or time scales:

- An aerospace timestamp carries its declared scale (UTC, TAI, GPS or a relative experiment clock) and its epoch.
- Unsupported leap-second conversions fail explicitly.

No general-purpose replacement for established unit packages is built unless the core dependency policy requires it. Optional adapters are explicit.

## B. Source identity and covariance

For a linearized result `y = y0 + A s + e`, with latent sources `s` and independent residual `e`, the covariance is `Sigma_y = A Sigma_s A^T + Sigma_e`. For nonlinear effects, draw each source jointly and push the draw through the full observation chain.

A source's scope determines what it is shared across: per sample, per sensor, per batch, per day, per reference or per campaign. Rules:

- Sensitivities may be signed. Covariance can reduce the variance of a difference.
- The source graph is a directed acyclic graph of transformations and common parents. It is not a tree that duplicates parents.
- Expose source IDs and links, provenance and correction status.
- Use explicit dependence through a covariance or the existing copulas. A correlation alone does not define a non-Gaussian joint law.
- Reject a claim of independence that conflicts with a shared ID.
- If no covariance information is available, require a declared scenario, range or explicit assumption, never an automatic zero.
- **Official illustration: GUM H.2** (R03, read). Voltage, current and phase are observed together in five sets, so their means are correlated (observed correlations -0.3553, 0.8576 and -0.6451).
  - With those correlations the resistance has u = 0.07107 Ω.
  - Dropping them gives 0.1945 Ω (FX-03-GUM-H2: -0.3553, 0.8576, -0.6451, 0.07107, 0.1945).

  Observations taken in sets must keep their set identity in `ObservationBatch` (09), so the covariance can be estimated rather than assumed away.
- **Official illustration: GUM-5 Example 1** (R09b, read). The pH of a test solution is found by interpolating between two certified buffers, then between two temperatures, giving pH 7.00435 (FX-05-GUM5-EX1: 7.00435).
  - If the certified values of the same buffer at 25 °C and 20 °C are treated as independent, as the text states, the standard uncertainty is 0.003222.
  - If the values of each buffer are treated as one shared source across temperature, it is 0.004083 (FX-05-GUM5-EX1: 0.003222, 0.004083).
  - A single common correlation between 0.378 and 0.428 among all four certified values also gives 0.0041. Full correlation of all four gives 0.005133 (FX-05-GUM5-EX1: 0.378, 0.428, 0.005133).
  - The example prints 0.0041 while stating independence. Its other inconsistencies (05 B, item 5) suggest that value was carried over from the single-temperature case.
  - Either way the source-scope declaration decides the reported uncertainty, and the library must ask for it rather than assume independence.
- **Official illustration: GUM-5 Example 13** (R09b, read). Ten temperatures come from one platinum resistance thermometer whose calibration coefficients are shared and correlated. Two of the temperatures, t6 and t10, come from identical resistance ratios with independent errors, yet their estimates correlate at 0.9176 (FX-05-GUM5-EX13: 0.9176) through the shared coefficients alone. GUM-5 Example 13 republishes JCGM 102 9.5 (R06, read), whose single-temperature case gives 20.0232 °C with u = 0.0045 °C. JCGM 102 prints the sensitivity coefficient R0 theta² as 4.01 where GUM-5 13.2.7 prints 4.009e4; with 4.01 the result would be 0.0138 °C (FX-05-GUM5-EX13: 0.004482, 0.01383).
- **Official illustration: NIST TN 1900 E1** (R160, read). A powder is weighed by differences, and a reference container is weighed before and after to correct balance drift. The container and weight masses are the same in both reference weighings, so they cancel. Only the balance terms remain, giving u = 0.0071 g for 50.284 g. Entering the two weighings as unrelated gives 0.0100 g (FX-02-TN1900-E1: 0.0071134, 0.01003).
- **Official illustration: GUM-5 Example 5** (R09b, read). A greenhouse-gas inventory sums six emission terms `s_i A_i F_i`; for each fuel, the activity data of the CH4 and N2O terms are the same number with the same uncertainty, which GUM-5 5.4.8 reads, with expert agreement, as one quantity used twice.
  - The fixture reproduces all six budget entries of Table 5.3 and u = 835.16 kt for independent inputs. Treating the repeated activities as one quantity raises u by only 2.07e-05 kt (FX-03-GUM5-EX5: 835.16169, 2.07e-05), because one term dominates.
  - When no term dominates, merging a pair can at most double its variance. With six equal terms and the pairs of (5.7), the variance ratio is at most 5/3, a factor 1.29 on u (FX-03-GUM5-EX5: 10, 1.291). GUM-5 eq. (5.11) prints the coefficient 18 instead of 10, and so states a factor of sqrt(3).
  - Identical values and uncertainties on different inputs are a signal, not proof, of one shared quantity. The library should flag them and ask for a source ID, and represent a confirmed shared quantity once, by reparametrization, rather than through an assumed correlation coefficient.

`UncertaintySource` fields:

- `source_id` and description;
- evaluation kind: A, B, or combined with provenance;
- distribution or interval, and unit;
- scope key and correlation group;
- degrees of freedom where meaningful;
- evidence ID and applicable time or range;
- correction policy.

Distinguish a known correction from the uncertainty of that correction. Do not add an estimated bias magnitude as if it were a standard deviation.

`MeasurementResult` fields:

- estimate and unit;
- uncertainty kind, covariance or intervals, and coverage semantics;
- method and valid domain;
- source graph reference and calibration IDs;
- warnings, data and algorithm version;
- optional density or samples.

Record types:

- `MeasurementRecord` keeps the raw indication separate from the corrected value.
- `MeasurementSeries` stores ordered IDs, timestamps and cross-record covariance.
- Provide a stable flattening index for vector, time and channel data. The covariance ordering must match it.
- Records are immutable, or copied on write under control. Raw data is never mutated in place.

## C. Scale type and meaningfulness

Units say how a value is expressed. The scale type says which statements about the value are meaningful. The VIM itself (R01, read) separates quantities from ordinal quantities (entry 1.26, with ordinal quantity-value scales in 1.28) and from nominal properties (1.30). The first note to its definition of measurement (2.1) states that measurement does not apply to nominal properties, so the library calls a nominal rating an examination, not a measurement (22).

Add `ScaleType` (`nominal`, `ordinal`, `interval`, `ratio`, `absolute`) to `Measurand` as a required field. Each type carries its group of admissible transformations:

- nominal: one-to-one relabelling;
- ordinal: strictly increasing maps;
- interval: positive affine maps `a x + b` with `a > 0`;
- ratio: similarity maps `a x` with `a > 0`;
- absolute: the identity.

Examples:

- Celsius temperature is interval and kelvin is ratio. A ratio of Celsius values is not meaningful; a ratio of kelvin values is.
- Severity classes, inspection grades and rating scales are ordinal.
- Counts are absolute.

### C1. Where scale types come from

Representational measurement theory (R38a; textbook treatment in R159) has two parts:

1. A **representation theorem** maps an empirical relational structure (objects with an ordering, a concatenation or a conjoint structure) into the real numbers.
2. A **uniqueness theorem** states which transformations of that representation preserve it.

The scale type is the name of that transformation group. Stevens (R39a) introduced the typology. Additive conjoint measurement (Luce and Tukey, R156) shows how a quantity can be established without a physical concatenation operation, from the way two factors trade off. Michell (R157) argues that whether an attribute is quantitative at all is an empirical hypothesis, not a convention. Mari, Wilson and Maul (R158) give a concept system for measurement across the physical and human sciences.

The library consequence is that `ScaleType` carries provenance in a field `scale_evidence` with one of three values:

- `declared`: user assertion;
- `conventional`: an SI quantity defined by the SI;
- `tested`: an explicit empirical test, for example the double-cancellation condition of conjoint measurement on a two-factor table.

P0 implements `declared` and `conventional`. A double-cancellation diagnostic is a P2 research item and must not be presented as a proof of quantitative structure.

### C2. Meaningfulness rule

A statement `S(x_1, ..., x_n)` is meaningful on a scale when `S(f(x_1), ..., f(x_n))` has the same truth value as `S(x_1, ..., x_n)` for every admissible transformation `f` (R38a, R38b).

Provide a registry that maps each summary or comparison to the weakest scale on which it is meaningful:

- mode: nominal;
- median, quantiles and rank tests: ordinal;
- arithmetic mean, standard deviation and differences: interval;
- ratios, coefficient of variation and geometric mean: ratio.

The library attaches a `meaningfulness` diagnostic to the result rather than refusing the computation, because the scale a question needs depends on the question. Velleman and Wilkinson (R39b) criticise mechanical typologies, and Hand (R38b) separates the measurement model from the statistical model. A user can opt into a strict policy that raises an error.

Scale type also selects metrics elsewhere:

- Krippendorff's alpha uses the nominal, ordinal, interval or ratio difference function (06 F, FX-06-KRIPPENDORFF).
- Weighted kappa applies to ordinal categories.
- MSA variance components (06 B) need at least an interval scale.

## D. Acceptance fixtures

1. **Shared reference.** `z1 = x1 + b + e1`, `z2 = x2 + b + e2`, `var(b) = 4`, `var(e_i) = 1` (FX-02-SHARED-REF: covariance [[5, 4], [4, 5]], variance of the difference 2, variance of the mean 4.5, variance of the mean 2.5 if independence is wrongly assumed).
   - Verify graph propagation, and Monte Carlo against the closed form within the declared MCSE.
   - Reuse this fixture in design (12), calibration (05), fusion (11) and conformity (14) tests.
2. **Units.**
   - Convert two correlated pressures from Pa to kPa: the covariance scales by `1e-6` and the correlation is unchanged (FX-02-UNIT-COV).
   - Converting to bar and back preserves the physical result within floating-point tolerance.
   - Celsius to kelvin changes the mean by 273.15 but not the covariance.
   - Reject: addition of absolute temperatures without an explicit physical operation; mismatched dimensions, kinds or frames; duplicate IDs with inconsistent definitions.
3. **Source scope.** A repeatability source is drawn once per observation and a calibration source once per campaign.
   - Draw counts and the empirical covariance confirm the semantics.
   - Restrict a series to noncontiguous records and compare covariance slices.
   - Serialize, round-trip, and verify hash and ordering.
   - Reject cyclic provenance graphs, invalid distributions, nonfinite values and unsupported units.
4. **Definitional uncertainty.** Demonstrate it through two legitimate sampling windows of a varying field. Quantify it only with a stated distribution or interval over the definition (R08). GUM-5 Example 15 (R09b, read) shows the consequence of leaving the definition implicit. Six specimens of one rope are broken.
   - The GUF propagates the uncertainty of their mean (0.7149 kN), giving u = 9.912 kN.
   - The printed Monte Carlo result reproduces only if each draw carries the spread of a single specimen (1.751 kN), giving a standard deviation of 10.14 kN (FX-03-GUM5-EX15: 0.7149, 9.912, 1.751, 10.14).

   The two evaluations answer different questions: the breaking force of the coil's mean piece, or of one piece. The `Measurand` record must make that choice explicit.
5. **Scale type.**
   - Means of two interval samples keep their order under every positive affine map.
   - Ordinal counterexample (FX-02-ORDINAL-FLIP: the mean of A is 2.33333 against 2 for B, and after the relabelling 5 to 3 it is 1.66667 against 2, while the median order 1 against 2 is unchanged). The mean comparison carries the diagnostic.
   - A Celsius ratio is flagged; the same ratio in kelvin is not.
   - A missing scale type on a `Measurand` fails validation.

## Deliverables

- Data-model ADR.
- Unit tests carrying the fixture IDs.
- A guide to the source graph.
- An SI and terminology table that cites the VIM entry for each term (R01).
- A simple runnable example.

**Sources:** R01, R02, R03, R06, R08, R09b, R38a, R38b, R39a, R39b, R156, R157, R158, R159, R160.

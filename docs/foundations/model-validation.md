# Model Validation and Prediction Credibility

## What validation asks

Verification asks whether the equations are solved correctly. **Validation**
asks whether the model, as solved, agrees with reality closely enough *for a
stated use*: one quantity of interest (QoI), one set of operating conditions,
one tolerance. Prediction then asks what uncertainty to assign at the
conditions where the model will actually be used, which may lie outside
everything that was tested.

`uncertis.uq.validation` keeps these questions apart. Its assessment never says a
model is valid in general. The strongest statement it makes is: *the model's
predictions of this QoI are consistent (or inconsistent) with these data at
tolerance X, within validation domain D.*

## Records

- `ValidationExperiment` stores a name, the measured QoI values (one value or
  replicates), the named conditions (load, temperature, ...), the standard
  uncertainty of one measurement `sigma_m`, and a provenance text. The
  experimental value is `D = mean(y)`. Its standard uncertainty `u_D` defaults
  to `sigma_m / sqrt(n)`, which assumes independent random errors and no shared
  systematic error. Pass `data_uncertainty` when that assumption does not
  hold.
- `ValidationDomain.from_experiments` collects the condition vectors.
  `check(condition)` reports bounding-box membership, exact convex-hull
  membership (a phase-one simplex feasibility problem in range-scaled
  coordinates), and the scaled Euclidean distance to the nearest validation
  point [EQ-VAL-DOM-001]. A condition is flagged as extrapolation when it lies
  outside the hull, or farther than `distance_threshold` (default `0.25` in
  scaled units) from every tested condition.

For a triangle of conditions `(0,0), (1,0), (0,1)`, the point `(0.8, 0.8)` is
inside the bounding box but outside the hull, so it is extrapolation. The
point `(0.3, 0.3)` is inside the hull but `0.424` from the nearest vertex, so
it is flagged as sparse coverage at the default threshold.

## Predictions at experimental conditions

`predict_at_conditions(model, quantity, conditions, size, seed=...)` merges
the conditions over `model.fixed` and calls `propagate`. A condition may not
name a random input, because that would silently replace part of the input
law. User-supplied samples, for example a posterior push-forward from
`uncertis.inverse.predict`, go to `assess_predictions` directly.

By default the assessment adds seeded `N(0, sigma_m^2)` noise to the latent
predictive samples before comparing distributions with data. The comparison
then concerns what a *measurement* would look like. The ASME comparison and
the Bayes factor use the latent samples and account for noise analytically.

## Metrics

No metric is a universal score. Each answers a narrower question.

| Metric | Question | Unit | Equation |
|---|---|---|---|
| Area metric | How far apart are the predictive CDF and the data ECDF? | QoI | [EQ-VAL-AREA-001] |
| u-pooling | Are pooled observations distributed like their predictions? | probability | [EQ-VAL-UPOOL-001], [EQ-VAL-UPOOL-002] |
| Mahalanobis | Are residuals plausible under a Gaussian summary? | dimensionless | [EQ-VAL-MAHAL-001] |
| Reliability | How likely is agreement within `epsilon`? | probability | [EQ-VAL-REL-001] |
| ASME V&V 20 | What interval contains the model error? | QoI | [EQ-VAL-ASME-001] |
| Bayes factor | Does the model's predictive density beat a declared alternative? | log odds | [EQ-VAL-BF-001] |

### Area metric (Ferson, Oberkampf, and Ginzburg)

`d = integral |F(y) - S_n(y)| dy`. With both CDFs as step functions, the
integral is a finite sum of rectangles, so `area_metric` is exact. These hand
values are checked in `tests/test_model_validation.py`:

- identical samples: `d = 0`;
- point mass at `0` against data `{1, 3}`: `d = (1 + 3)/2 = 2`;
- prediction `{0, 1, 2, 3}` against data `{1.5, 2.5}`:
  `0.25 + 0.25 + 0 + 0.125 + 0.125 = 0.75`;
- `N(1, 2^2)` against the single observation `y = 2`: the analytic value is
  `E|X - y| = s[z(2 Phi(z) - 1) + 2 phi(z)] = 1.791186` with `z = 0.5`. A
  20 000-point quantile grid gives `1.791171`, and the test tolerance is
  `2e-3`. For `z = 0` the value is `2 s phi(0) = 0.797885 s`. The grid gave
  `0.797877 s`.

The area metric keeps the units of the QoI, so a tolerance can be stated in
engineering terms. It also has a floor: with one observation per experiment,
even a perfect model has an area near `0.8` predictive standard deviations.
Choose the tolerance with that floor in mind.

### u-pooling

Each observation becomes `u = F_i(y)` through the predictive ECDF of its own
experiment. If the predictions are right, the pooled `u` values are close to
`Uniform(0, 1)`, however much the conditions differ between experiments.
`u_pooling` reports the exact area to the uniform CDF (from `0` to `1/2`) and a
one-sample Kolmogorov-Smirnov test [EQ-INF-GOF-KS-001]. A single `u = 1/2`
gives area `0.25`. A single `u = 0` gives the maximum, `0.5`.

The seeded test (`random.Random(2024)`) uses 12 experiments with 800
predictive draws and 4 observations each. Data drawn from
the predictive laws give area `0.0374`, KS `D = 0.117`, and `p = 0.49`. A
one-sigma bias in every experiment gives area `0.298`, `D = 0.5025`, and
`p = 9.7e-12`.

### Gaussian residuals and the reliability metric

`mahalanobis_metric` computes `D^2 = r' C^-1 r` and the chi-square tail. The
covariance `C` must include the predictive, measurement, and any discrepancy
variance. The p-value is exact only for a Gaussian predictive law. For
residuals `(1, 2)` with identity covariance, `D^2 = 5` and
`p = e^-2.5 = 0.0821`.

`reliability_metric` estimates `P(|Y_pred - Y_obs| < epsilon)`. For predictions
`{0, 1, 2, 3}`, the observation `1`, and `epsilon = 1.5`, it gives `3/4`.

### ASME V&V 20 comparison

`E = S - D` and `u_val = sqrt(u_num^2 + u_input^2 + u_D^2)`. The model error
lies in `[E - k u_val, E + k u_val]`. Under V&V 20 this is an *estimate of
model error*, not a pass/fail test. Worked numbers: `S = 10.5`, `D = 10.0`,
`u_num = 0.3`, `u_input = 0.4`, `u_D = 1.2` give `E = 0.5`, `u_val = 1.3`, and,
with `k = 2`, `delta_model in [-2.1, 3.1]`. The error is not resolved. With
`S = 7`, `D = 10`, and `u_val = 0.5`, `|E| = 3 > 1`, so the model error is
resolved and approximately `-3`.

A `NumericalErrorBudget` is a conservative absolute bound, not a standard
uncertainty. `budget_standard_uncertainty` converts it with the explicit GUM
rectangular assumption `u_num = B / sqrt(3)` [EQ-VAL-ASME-002].

### Bayes factor

`validation_bayes_factor` compares the model predictive density
`p_M(y) = (1/S) sum_s N(y; y_s, h^2)` with an alternative `p_A` that the user
declares:

- `ValidationAlternative.uniform(a, b)`: each observation is only known to lie
  in `[a, b]`;
- `ValidationAlternative.normal(m, t)`: a model-independent normal;
- `ValidationAlternative.inflated(c)`: a normal centered at the predictive mean
  with `c` times the predictive standard deviation. The assessment uses this by
  default, with `c = 5`.

With known measurement noise `h = sigma_m`, `p_M` is a Monte Carlo estimate of
the exact predictive density of a noisy observation. Otherwise `h` is
Silverman's bandwidth. The result is read on the Kass-Raftery scale of
`2 log B`. Bayes factors depend strongly on how broad the alternative is: a
very wide alternative favors almost any model (the Jeffreys-Lindley effect).
That is why the alternative is always printed next to `log B`.

## The assessment report

`assess_validation(model, quantity, experiments, tolerance=X, seed=s)` draws
experiment `i` from stream `root.child("validation", "prediction", i)` and its
noise from `root.child("validation", "noise", i)`. One seed therefore
reproduces every number. The verdict is **consistent** only if:

1. every per-experiment area metric is `<= X`, and
2. the u-pooling KS p-value is `>= significance` (default `0.05`).

The ASME, reliability, Mahalanobis, and Bayes-factor results are reported as
evidence. They do not change the verdict.

Worked example (seed `3`, 400 samples per experiment): the spring model
`y = k * load`, `k ~ N(2, 0.1^2)`, against four synthetic experiments at loads
`1, 2, 3, 4`, six replicates each, with `sigma_m = 0.05`.

| Quantity | Unbiased data | Data biased by +1 mm |
|---|---|---|
| maximum area metric (tolerance 0.4 mm) | 0.3005 | 1.295 |
| u-pooling area / KS p-value | 0.0415 / 0.765 | 0.492 / 3.4e-30 |
| Mahalanobis `D^2` on 24 dof (p) | 38.5 (0.031) | 756.5 (3e-144) |
| summed `log B` vs inflated(5) | +20.7 | -1154 |
| ASME error resolved? | no (all four) | yes (all four) |
| verdict | consistent | inconsistent |

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/validation-area-metric-dark.png"><img alt="Two panels each with a predictive CDF, a data ECDF of six measurements, and the shaded area between them" src="../images/guides/validation-area-metric.png"></picture>

*In the experiment with the largest discrepancy (load 4), the area between the predictive CDF and the six measurements is 0.30 mm for unbiased data, inside the 0.4 mm tolerance, and 1.30 mm when every measurement carries a 1 mm bias; the metric keeps the unit of the QoI, so the tolerance reads directly in millimetres.*

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/validation-u-pooling-dark.png"><img alt="Empirical CDFs of 24 pooled u-values for unbiased and biased data with the uniform diagonal" src="../images/guides/validation-u-pooling.png"></picture>

*Mapped through the predictive CDF of their own load, the 24 unbiased observations stay close to the uniform diagonal (area 0.042, KS p = 0.765), while the biased ones all land near u = 1 (area 0.492, p = 3.4e-30): pooling across loads gives one test for the whole campaign.*

The unbiased case shows why the Gaussian residual check does not drive the
verdict on its own. Its p-value of `0.031` comes from one finite data set.
Over 40 independent synthetic campaigns drawn from the model itself
(`random.Random(s)` for `s = 0, ..., 39`, the same assessment seed `3`), the
Mahalanobis and KS checks reject at the 5% level 4 and 1 times, against 2
expected, with mean p-values near `0.5`. That is what a calibrated test should
do when the model is correct.

```python
import random

from uncertis.stats.distributions import Normal
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.uq import NumericalErrorBudget, QuantityOfInterest
from uncertis.uq.validation import ValidationExperiment, assess_validation

spring = ProbabilisticModel(
    JointInput.independent(RandomInput("k", Normal(2.0, 0.1))),
    lambda p: {"y": p["k"] * p["load"]},
    (QuantityOfInterest("y", "deflection", "mm"),),
    name="spring",
)


def campaign(seed):
    rng = random.Random(seed)
    return [
        ValidationExperiment(
            f"test-{i}",
            [rng.gauss(2.0, 0.1) * load + rng.gauss(0.0, 0.05) for _ in range(6)],
            {"load": load},
            measurement_uncertainty=0.05,
        )
        for i, load in enumerate((1.0, 2.0, 3.0, 4.0))
    ]


def assess(seed):
    return assess_validation(
        spring, "y", campaign(seed), tolerance=0.4, sample_size=400, seed=3,
        numerical_uncertainty=NumericalErrorBudget(discretization=0.01),
    )


worked = assess(11)                       # the unbiased column of the table
round(worked.mahalanobis.p_value, 3), round(worked.u_pooling.ks.p_value, 3)   # (0.031, 0.765)
runs = [assess(s) for s in range(40)]
mahalanobis_p = [run.mahalanobis.p_value for run in runs]
ks_p = [run.u_pooling.ks.p_value for run in runs]
sum(p < 0.05 for p in mahalanobis_p), sum(p < 0.05 for p in ks_p)   # (4, 1)
round(sum(mahalanobis_p) / 40, 2), round(sum(ks_p) / 40, 2)          # (0.5, 0.48)
```

The summary also checks the intended-use conditions. `load = 2.5` is inside
the hull and near the tested points. `load = 8` is outside the bounding box
and is reported as extrapolation.

## Verification, validation, and prediction stay separate

`CredibilityRecord` holds three tuples:

- `VerificationEvidence`: a numerical error budget, how it was obtained, and
  an optional observed order of accuracy;
- `ValidationAssessment`: the scoped verdict and its evidence;
- `PredictionStatement`: an interval at an intended-use condition, what it
  includes, and its domain check.

`summary()` prints each section separately, followed by a list of gaps. Gaps
include a missing verification record, a prediction without a validation
record, an unchecked domain, extrapolation, or an inconsistent assessment.
The record computes no single "confidence" scalar on purpose, because
numerical error, model-data agreement, and predictive spread have different
units and different failure modes.

## What validation cannot claim

- **No general validity.** Agreement with these data, for this QoI, at this
  tolerance does not carry over to other QoIs, other regimes, or tighter
  tolerances.
- **No automatic extrapolation.** Outside the convex hull of the validation
  conditions, the evidence does not apply directly. Predictions there need
  explicit model-form uncertainty (for example an
  `AdditiveGaussianDiscrepancy` with a declared applicability scope) and
  expert justification.
- **Few data, weak tests.** With few observations, every metric has low power.
  "Consistent" can simply mean that the data cannot tell.
- **Calibration data are not validation data.** Reusing calibration
  observations for validation makes agreement look better than it is. Keep the
  data sets separate.
- **Assumptions are part of the result.** The independence of the V&V 20 error
  sources, the rectangular conversion of numerical bounds, conditional
  independence across replicates, and the choice of Bayes-factor alternative
  all affect the numbers. They are reported, not hidden.

## Common pitfalls

- **Declare the measurement uncertainty.** `ValidationExperiment` defaults to
  `measurement_uncertainty=0.0`, so the data are treated as exact and no
  measurement noise is added to the predictions.
- **`u_D` assumes independent errors.** The default `sigma_m / sqrt(n)` has no
  shared systematic error; pass `data_uncertainty` when there is one.
- **The area metric has a floor.** With one observation a perfect model has
  an area of about `0.798` predictive standard deviations; a tolerance below
  that cannot be met.
- **ASME V&V 20 is not pass/fail.** `error_resolved` only says whether `|E|`
  exceeds `coverage_factor` times `u_val`.
- **Sparse coverage counts as extrapolation.** `ValidationDomain.check` flags a
  point inside the hull but farther than `distance_threshold` (default `0.25`,
  scaled) from every tested condition.

```python
from uncertis.stats.distributions import Normal
from uncertis.uq.validation import (
    ValidationDomain, ValidationExperiment, area_metric, asme_validation_comparison,
)

exact = ValidationExperiment("load test", (1.0, 1.2, 0.9))
exact.measurement_uncertainty, exact.data_standard_uncertainty   # (0.0, 0.0)
noisy = ValidationExperiment("load test", (1.0, 1.2, 0.9, 1.1), measurement_uncertainty=0.2)
round(noisy.data_standard_uncertainty, 6)                        # 0.1 = 0.2 / sqrt(4)
grid = [Normal(0.0, 1.0).quantile((i + 0.5) / 20000) for i in range(20000)]
round(area_metric(grid, [0.0]), 4)                               # 0.7979, perfect model
asme = asme_validation_comparison(10.5, 10.0, numerical_uncertainty=0.3,
                                  input_uncertainty=0.4, data_uncertainty=1.2)
asme.model_error_interval, asme.error_resolved                   # ((-2.1, 3.1), False)
domain = ValidationDomain.from_experiments(
    [ValidationExperiment(name, (0.0,), {"x": x, "y": y})
     for name, (x, y) in (("a", (0, 0)), ("b", (1, 0)), ("c", (0, 1)))]
)
inside = domain.check({"x": 0.3, "y": 0.3})
inside.inside_hull, round(inside.nearest_distance, 3), inside.extrapolation   # (True, 0.424, True)
```

## Sources

- [REF-FERSON-OBERKAMPF-GINZBURG-2008] — area metric and u-pooling.
- [REF-ASME-VV20-2009] — comparison error and validation uncertainty.
- [REF-ROY-OBERKAMPF-2011] — separating numerical, model-form, and input
  uncertainty in prediction.
- [REF-OBERKAMPF-ROY-2025, Chapter 12 and Part IV] — model accuracy assessment
  and predictive capability.
- [REF-LIU-CHEN-ARENDT-HUANG-2011] — comparison of validation-metric families.
- [REF-REBBA-MAHADEVAN-2008] — model reliability metric and Bayesian
  hypothesis testing for validation.
- [REF-KASS-RAFTERY-1995] — Bayes factors and their interpretation scale.
- [REF-JCGM-100-2008, Section 4.3.7] — rectangular Type B evaluation.
- [REF-SILVERMAN-1986, Section 3.4.2] — kernel bandwidth rule.

## Credibility assessment scales

A `CredibilityRecord` keeps verification, validation, and prediction evidence
apart but scores nothing. Agencies that fund model-based decisions ask for a
structured assessment against a published scale, and
`uncertis.uq.validation` ships three, each carrying its source key:

- `nasa_std_7009b_scale()`: the 5 capability factors and 6 results factors of
  NASA-STD-7009B (2024), levels 0-4. The standard says the factors are largely
  independent and should not be combined, so this scale has no overall score
  and `CredibilityAssessment.overall` raises.
- `pcmm_scale()`: the six elements of the Predictive Capability Maturity
  Model, levels 0-3 with scores in tenths. Validation and uncertainty
  quantification may not exceed the lower verification element by more than
  two levels. When aggregation cannot be avoided the source asks for
  `pcmm_aggregate_triple`: minimum, mean, and maximum together.
- `nasa_cas_2008_scale()`: the historical eight-factor scale, whose overall
  score is the minimum of the factors.

Level descriptors are short paraphrases with section citations; the standards
remain the authority. A scale that was not read can be built from
`CredibilityFactor` and `CredibilityLevel` objects.

An assessment scores every factor or marks it not assessed with a reason
(level 0, "insufficient evidence", is a score; `None` is the absence of one).
Sufficiency is separate: neither source says which level is enough, so a
`TargetProfile` is supplied by the programme, and `level_gaps` and
`improvement_plan` list where the achieved levels fall short. The criticality
matrix of NASA-STD-7009B (decision consequence by model influence) is
`criticality_assessment`. `suggest_record_evidence` points an assessor to the
fields of a `CredibilityRecord` that bear on each factor; it never sets a
level.

```python
from uncertis.uq.validation import (
    CredibilityAssessment, FactorScore, TargetProfile, criticality_assessment,
    improvement_plan, level_gaps, nasa_std_7009b_scale, pcmm_aggregate_triple,
)

criticality_assessment(5, 4).rating                      # 'R'
scale = nasa_std_7009b_scale()
scores = tuple(FactorScore(name, 2, ("V&V report",), "documented")
               for name in scale.factor_names)
assessment = CredibilityAssessment(scale, scores)
profile = TargetProfile("flight decision", {"M&S Verification": 3, "M&S Validation": 4})
gaps = level_gaps(assessment, profile)
len(gaps)                                                # 2
gaps[0].shortfall                                        # 1.0
gaps[1].shortfall                                        # 2.0
improvement_plan(assessment, profile)[0].rank            # 1
flat = [1, 1.5, 1, 0, 0.5, 1,  1.5, 1, 0, 0.5, 1.5, 0,  2, 1.5, 0.5, 1, 1.5, 1,  2, 2, 1, 0.5, 1.5, 1.5]
round(pcmm_aggregate_triple(flat)[1], 1)                 # 1.1
```

### Sources for credibility scales

- [REF-NASA-STD-7009B-2024, Appendices D and E] and [REF-NASA-HDBK-7009B-2026].
- [REF-OBERKAMPF-PILCH-TRUCANO-2007, Sections 4 and 5].
- [REF-BABULA-ETAL-2009] for the historical eight-factor scale.
- Decision record: [ADR-0139](../adr/ADR-0139-credibility-assessment-scales.md).

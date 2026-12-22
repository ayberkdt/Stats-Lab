# Measurement, Calibration and Conformity

## 1. A measurement result is more than a number

A recorded indication is what the instrument showed; a measurement result is
the value attributed to the measurand together with its uncertainty
([REF-JCGM-200-2012], entries 2.9 and 4.1). Between the two sit a unit, a
calibration and a model of where the uncertainty comes from. The
`uncertis.measurement` package keeps these pieces apart: the raw indication is
never overwritten, a missing cell stays missing, and every conversion or
correction is an explicit step.

## 2. Units are metadata with explicit conversion

A unit has a dimension, a kind and an affine map to its coherent SI unit
([EQ-MEAS-UNIT-001]). Two units of one dimension may still be different kinds:
an absolute temperature and a temperature difference, or energy and torque.
Conversion between kinds is refused.

```python
from uncertis.core import convert_covariance, convert_value

convert_value(20.0, "degC", "K")
# 293.15
cov = convert_covariance(((62500.0, 60000.0), (60000.0, 160000.0)), ["Pa", "Pa"], ["kPa", "kPa"])
cov[0][1]
# 0.06
```

A covariance changes with the scales only ([EQ-MEAS-UNIT-002]); an offset
moves every realization by the same constant and leaves the variance alone.
The correlation, `0.06 / sqrt(0.0625 * 0.16) = 0.6`, is the same in both units.

## 3. Shared sources make readings correlated

Two readings taken against the same reference standard share its error. With
a reference of standard uncertainty 2 and a repeatability of 1 per reading,
the covariance is `A Sigma_s A^T` ([EQ-MEAS-SRC-001]):

```python
from uncertis.uq import MeasurementSource, SourceGraph, SourceObservation, SourceScope

graph = SourceGraph(
    [
        MeasurementSource("ref", 2.0, scope=SourceScope.REFERENCE),
        MeasurementSource("rep", 1.0, scope=SourceScope.OBSERVATION),
    ],
    [
        SourceObservation("y1", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
        SourceObservation("y2", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
    ],
)
graph.covariance()
# ((5.0, 4.0), (4.0, 5.0))
graph.combination_variance([1.0, -1.0])
# 2.0
graph.combination_variance([0.5, 0.5])
# 4.5
```

The difference of the two readings cancels the shared reference; their mean
does not. Treating the readings as independent would report a variance of the
mean of 2.5 instead of 4.5.

## 4. Calibration lines

Calibration relates reference values to indications ([REF-JCGM-200-2012],
entry 2.39). The ladder in `uncertis.measurement` goes from exact references
(`ols_line`, [EQ-MEAS-CAL-001]) to errors in both variables with a known
variance ratio (`deming_line`, [EQ-MEAS-CAL-002]) and to point-by-point
uncertainties with optional correlation (`york_line`, [EQ-MEAS-CAL-003]).

The York fit of Pearson's data with York's weights is the standard test case
([REF-CANTRELL-2008]):

```python
import math
from uncertis.measurement import york_line

x = [0.0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4]
z = [5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5]
w_x = [1000, 1000, 500, 800, 200, 80, 60, 20, 1.8, 1]
w_z = [1, 1.8, 4, 8, 20, 20, 70, 70, 100, 500]
fit = york_line(x, z, [1 / math.sqrt(w) for w in w_x], [1 / math.sqrt(w) for w in w_z])
fit.slope
# -0.480533
fit.u_slope
# 0.057985
math.sqrt(fit.scaled_covariance[0][0])
# 0.0706
```

Two standard-error conventions are in use. `fit.covariance` takes the stated
uncertainties as known; `fit.scaled_covariance` multiplies it by the reduced
chi-square `S / (n - 2)`, which is what Cantrell's Table 2 prints. A report
must say which one it uses.

## 5. Inverse prediction

A calibrated instrument is used backwards: a new indication `z` gives the
stimulus `x = (z - b) / a` ([EQ-MEAS-CAL-004]). The coefficients are
correlated, so their covariance enters the budget:

```python
from uncertis.measurement import inverse_prediction

result = inverse_prediction(2.0, 1.0, ((0.01, -0.004), (-0.004, 0.0064)), 7.0, 0.05)
result.x
# 3.0
result.u_first_order
# 0.136839
```

The first-order result is low when `u(a) / a` is not small, because `1 / a`
is curved. Passing `monte_carlo_draws` and a `seed` measures the gap; here it
is about one per cent.

A calibration that reproduces its own data proves little.
`split_holdout` keeps one reference level out of the fit and `holdout_check`
compares its inverse prediction with the known value, scaled by the combined
uncertainty ([EQ-MEAS-HOLD-001]). The acceptance limit is the user's choice.

## 6. Conformity and the value of the next measurement

A specification is the acceptable set of the measurand; a decision rule is a
region for the result ([REF-JCGM-106-2012]). For a normal state of knowledge
with mean 505 and standard deviation 5 and a lower limit of 500, the specific
probability of nonconformity is `Phi(-1)` ([EQ-MEAS-CONF-001]):

```python
from uncertis.engineering.risk import conformance_probability, decide_conformity

1 - conformance_probability(505.0, 5.0, lower=500.0)
# 0.158655
decide_conformity(505.0, 5.0, lower=500.0, accept_threshold=0.95, reject_threshold=0.05).decision
# 'inconclusive'
```

The thresholds are required arguments: no universal acceptance probability is
assumed, and the region between them is reported as inconclusive.

Whether to measure again is a decision too. Repeats cannot reduce an offset
that they share; an independent calibration can ([EQ-MEAS-VOI-002]). With a
repeat variance of 1 and a shared offset of variance 0.5, ten repeats leave
an effective noise variance of 0.6, while two repeats and one calibration of
variance 0.05 leave `0.5 + 1/22`:

```python
from uncertis.engineering.risk import effective_noise_variance, normal_value_of_information

effective_noise_variance(10, 1.0, 0.5)
# 0.6
r_b = effective_noise_variance(2, 1.0, 0.5, calibrations=1, calibration_variance=0.05)
normal_value_of_information(0.3, 1.0, r_b).evsi
# 0.192972
```

The expected value of sample information ([EQ-MEAS-VOI-001]) is the gain of
deciding after the measurement instead of now; subtract the cost of the
measurement to compare options.

## 7. Scales of measurement

Not every number is a measurement on an interval or ratio scale. The order of
two means of ordinal codes can reverse under a strictly increasing recoding,
while the order of their medians cannot ([EQ-MEAS-SCALE-001],
[REF-STEVENS-1946]). `uncertis.core.meaningfulness` returns a warning,
not a prohibition ([REF-VELLEMAN-WILKINSON-1993]):

```python
from uncertis.core import meaningfulness

meaningfulness("mean", "ordinal").meaningful
# False
meaningfulness("median", "ordinal").meaningful
# True
```

## 8. One campaign, one report

`uncertis.measurement.design.randomized_run_order` gives a seeded, replicated run plan;
`uncertis.measurement.read_indications_csv` imports the indications with their
source identifiers; `uncertis.workflow.calibration_report` combines plan,
records, fit, held-out check, conformity decision and value of information
into one report. `to_json` keeps every number at full precision with content
hashes of the inputs; `to_markdown` rounds estimates to the two significant
digits of their uncertainty ([REF-JCGM-100-2008]). Failed checks are listed
first, never dropped.

## 9. Curved calibrations, detection and ratios

`polynomial_calibration` fits a calibration function of any degree in powers
of `x - x_0` by QR on a column-scaled design, optionally with weights `1/u^2`
([EQ-MEAS-CAL-005]). The GUM thermometer example (H.3) fits a straight line
to eleven corrections around `t_0 = 20 degC`; a prediction at 30 degC lies
outside the calibrated range and says so instead of being refused:

```python
from uncertis.measurement import fieller_set, poisson_critical_count, polynomial_calibration
from uncertis.engineering.risk import global_conformity_risks

t = [21.521, 22.012, 22.512, 23.003, 23.507, 23.999, 24.513, 25.002, 25.503, 26.01, 26.511]
b = [-0.171, -0.169, -0.166, -0.159, -0.164, -0.165, -0.156, -0.157, -0.159, -0.161, -0.16]
fit = polynomial_calibration(t, b, 1, center=20.0)
fit.coefficients[1]                       # 0.0021827
fit.correlation(0, 1)                     # -0.9304
at_30 = fit.predict(30.0)
at_30.value                               # -0.149377
at_30.standard_uncertainty                # 0.004139
at_30.extrapolated                        # True

low = poisson_critical_count(4.0, 0.05)
low.critical_count                        # 8
low.false_positive                        # 0.0213634
low.normal_rule_false_positive            # 0.0511336

fieller_set(6.0, 0.15, 0.25, 0.01, 0.0, 1.959964).shape     # 'two_rays'

guarded = global_conformity_risks(
    10.0, 1.0, 0.25, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5
)
guarded.consumer_risk                     # 0.000194615
guarded.producer_risk                     # 0.100304
```

Detection is a decision about a count or a signal near zero
([EQ-MEAS-DET-001], [EQ-MEAS-DET-002], [REF-CURRIE-1968]). With a known
background of 4 counts the exact critical count is 8 and the achieved
false-positive probability is 0.021; the normal rule `mu + 1.645 sqrt(mu)`
would exceed the nominal 0.05.

Every inverse prediction is a ratio. When the denominator is not clearly
away from zero, Fieller's confidence set ([EQ-MEAS-DET-003],
[REF-FIELLER-1954]) is two rays or the whole line, and `fieller_set` reports
that shape rather than an interval that does not exist.

Over a whole production run, the consumer's and producer's risks are joint
probabilities ([EQ-MEAS-CONF-002]). Without a guard band the example above
has a consumer's risk of 0.0080 and a producer's risk of 0.0149; the guard
band of `2 u` lowers the first to 0.00019 and raises the second to 0.100.

### Worked calibration examples: the estimator is part of the model

The published examples of GUM-5 and NIST TN 1900 are used as tests, and each
teaches one rule. For a line through the origin the estimator is part of the
measurement model: `origin_line_fit` takes either ordinary weights
(`weighting="observations"`) or inverse-variance weights
(`weighting="inverse-variance"`), propagates the repeat standard deviations
and returns the Welch-Satterthwaite degrees of freedom ([EQ-MEAS-CAL-006] to [EQ-MEAS-CAL-014]), and
`origin_line_posterior` gives the Bayesian marginal posterior of the slope by
quadrature. The two least-squares answers differ by more than their stated
uncertainties, so the weighting is recorded in the result. When the measurand
is a ratio, such as the velocity at which half the shots penetrate,
`logistic_ratio_fit` returns the delta-method uncertainty beside Fieller's set
and the profile-likelihood decision; an unbounded set is the answer when the
slope is not clearly away from zero, and a finite delta-method value then
describes curvature, not a confidence statement. A calibration polynomial is
inverted by selecting the real root inside the calibrated range, and
`invert_polynomial_in_range` raises `CalibrationInversionError` with all roots
when none or several lie there. Conformity with a population prior and a
measurement standard deviation proportional to the measured value is
`global_conformity_risks_relative_noise`; the joint density is not normalized
in the measured value, and the normalizing constant is returned.

```python
from uncertis.stats.distributions import LogNormal
from uncertis.measurement import (
    chi_square_from_rmsr,
    information_criteria,
    logistic_ratio_fit,
    origin_line_fit,
    origin_line_posterior,
    poisson_jeffreys_posterior,
)
from uncertis.engineering.risk import global_conformity_risks_relative_noise

x = [0.101, 0.201, 0.305, 0.501, 1.001, 3.0, 4.001, 5.007]
ybar = [0.095, 0.1966, 0.3016, 0.4983, 1.0083, 3.0266, 4.0466, 5.0666]
s = [0.0055, 0.0052, 0.0041, 0.0041, 0.0098, 0.0082, 0.0121, 0.0379]
n = [6, 6, 6, 6, 6, 6, 6, 3]
origin_line_fit(x, ybar, s, n, weighting="observations").slope      # 1.01065
wls = origin_line_fit(x, ybar, s, n, weighting="inverse-variance")
wls.slope                                                            # 1.00849
wls.effective_dof                                                    # 13.3148
origin_line_posterior(x, ybar, s, n, prior_mean=0.0, prior_sd=100.0).mean  # 1.00921

v = [374.5, 415.0, 407.0, 387.5, 372.5, 399.5, 391.0, 408.5, 427.0, 446.0,
     441.0, 422.0, 432.0, 451.0, 443.0]
hit = [0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1]
fit = logistic_ratio_fit(v, hit)
fit.ratio                             # 410.287
fit.u_ratio                           # 16.1488
fit.fieller(0.95).shape == "whole_line"  # True

information_criteria(chi_square_from_rmsr(0.96, 76, 6), 76, 6).aic  # 76.512
counts = [0, 20, 43, 53, 86, 70, 54, 37, 18, 10, 5, 2, 2]
poisson_jeffreys_posterior(range(13), counts).posterior_mean        # 4.68125

prior = LogNormal(-2.325, 0.434)
r = global_conformity_risks_relative_noise(prior.pdf, 0.07, 0.2, 0.2, 3.0)
r.consumer_risk                       # 0.00498446
r.producer_risk                       # 0.00909302
```

The global risks agree with the stored values of GUM-5 Example 10 to 0.3 %
([EQ-MEAS-CONF-003]); the stored grid is coarser than the quadrature here.

## 10. How much variation is the measurement system?

A gauge study measures the same parts several times by several operators.
`crossed_gauge_study` returns the ANOVA table and the method-of-moments
variance components ([EQ-MEAS-MSA-001]); a negative component is reported as
computed, and the gauge ratios ([EQ-MEAS-MSA-002]) say which components they
set to zero:

```python
from uncertis.measurement import bland_altman, concordance_correlation, crossed_gauge_study

study = crossed_gauge_study(
    [
        [[10.1, 10.3], [10.4, 10.2], [10.0, 10.1]],
        [[12.2, 12.0], [12.5, 12.6], [12.1, 12.2]],
        [[9.4, 9.6], [9.9, 9.8], [9.5, 9.3]],
        [[11.0, 11.2], [11.4, 11.3], [10.9, 11.1]],
        [[13.1, 12.9], [13.4, 13.3], [13.0, 13.2]],
    ]
)
study.components["interaction"]       # -0.000791667
study.truncation                      # 'negative components set to zero in the ratios: interaction'
study.percent_contribution            # 2.16223
study.percent_study_variation         # 14.7045
study.distinct_categories(1.41)       # 9.48464

x = [10.0, 12.0, 9.5, 11.0, 13.0, 10.5]
y = [v + 1.0 for v in x]
concordance_correlation(x, y)         # 0.73913
bland_altman(y, x).mean_difference    # 1.0
```

The same gauge contributes 2.2 % of the variance and 14.7 % of the standard
deviation: the two percentages are different quantities. Whether either is
acceptable depends on what the measurement is for; no threshold is built in.

For readings nested in days, `one_way_from_summaries` reports the uncertainty
of the mean both without and with the day effect, with the F test between
them ([EQ-MEAS-MSA-003]); in the GUM's Zener example they are 13 and 18
microvolt. `two_way_components` and `nested_levels` cover the two-way layout
without replication and the run / item / day check-standard study.

Two methods that differ by a constant are perfectly correlated, yet they do
not agree. `concordance_correlation` ([EQ-MEAS-AGR-002]) falls below one for
any bias, and `bland_altman` ([EQ-MEAS-AGR-001]) reports the bias, the limits
of agreement with their multiplier, and the trend of the difference with the
level, which reveals a proportional bias that the mean difference hides.

## 11. Propagating uncertainty through the measurement model

`uncertis.uq` evaluates the inputs and propagates them through the model.
Type A and Type B evaluations and the Welch-Satterthwaite degrees of freedom
follow the GUM ([EQ-MEAS-GUM-001], [EQ-MEAS-GUM-002]). `propagate_gum`
returns the full output covariance with the derivative method named
([EQ-MEAS-GUM-003]): exact forward-mode derivatives by default, or steps of
one standard uncertainty.

```python
import math

from uncertis.uq import (
    implicit_propagation,
    propagate_gum,
    type_b_standard_uncertainty,
    welch_satterthwaite,
)

def ratio(x):
    return x[0] * x[1] / x[2]

cov = [[0.02**2, 0.0, 0.0], [0.0, 0.06**2, 0.0], [0.0, 0.0, 0.01**2]]
r = propagate_gum(ratio, [2.0, 3.0, 4.0], cov)
r.standard_uncertainties[0]           # 0.03375
r.contributions                       # (0.015, 0.03, -0.00375)
one_sided = propagate_gum(ratio, [2.0, 3.0, 4.0], cov, derivatives="kragten")
one_sided.standard_uncertainties[0]   # 0.0337490

welch_satterthwaite([0.3, 0.4], [4, math.inf]).effective_dof  # 30.8642
type_b_standard_uncertainty(0.5, "rectangular")               # 0.288675

def loss(x):
    return x[0] ** 2 + x[1] ** 2

c = [[0.005**2, 0.0], [0.0, 0.005**2]]
propagate_gum(loss, [0.0, 0.0], c).standard_uncertainties[0]   # 0.0
second = propagate_gum(loss, [0.0, 0.0], c, order=2)
second.estimate[0] * 1e6                  # 50.0
second.standard_uncertainties[0] * 1e6    # 50.0

root = implicit_propagation(lambda y, x: [y[0] * y[0] - x[0]], [1.5], [4.0], [[0.01]])
root.standard_uncertainties[0]        # 0.025
```

The one-sided step is biased by a term of the order of `u`; the symmetric
step and the exact derivative agree. At a stationary point, such as a
comparison loss at its matched value, first order returns an uncertainty of
zero. The second-order terms of the GUM ([EQ-MEAS-GUM-004]) apply to
uncorrelated normal inputs and report the estimate and the variance of the
same order; with correlated inputs `propagate_gum(..., order=2)` refuses,
and `gaussian_quadratic_moments` gives the exact moments of a quadratic
model ([EQ-MEAS-GUM-006]).

An implicit model `F(y, x) = 0` is solved by Newton's method and propagated
with linear solves ([EQ-MEAS-GUM-005]). The platinum resistance thermometer
of GUM-5 Example 13 gives ten temperatures from shared calibration
coefficients; two of them come from identical, independently measured
ratios, yet correlate at 0.92 through the coefficients.

Marginal 95 % intervals of five independent outputs cover jointly only 77 %
(`joint_box_coverage`); use `joint_box_halfwidth` or `chi_square_radius`
when a statement concerns all outputs together.

### Checking a first-order result

The law of propagation is a first-order statement, and the worked examples of
the GUM, JCGM 101, JCGM 102, GUM-5 and NIST TN 1900 show where it is not
enough. `linearization_table` compares the model with its tangent at
`-3 u ... +3 u` along one input ([EQ-MEAS-GUM-016]); for the decay-corrected
activity of GUM-5 Example 14 the largest difference sits at `-3 u`, at 0.207592
of the standard uncertainty. `monte_carlo_vector` draws the inputs, counts
every rejected or failed draw and reports the output summary
([EQ-MEAS-GUM-007]); when an input t law has two or fewer degrees of freedom
the output has no mean or standard deviation, and the summary says so and
keeps the median and the intervals. Exact oracles are available where they
exist: the distribution of a sum of rectangles ([EQ-MEAS-GUM-010]), the Rice
moments of a modulus ([EQ-MEAS-GUM-012]) and the Walsh-average interval of
the centre of a symmetric sample ([EQ-MEAS-GUM-019]). A covariance or
correlation matrix is classified from its eigenvalues
([EQ-MEAS-GUM-018]); a correlation matrix rounded in print can be indefinite.

```python
import math

from uncertis.stats.distributions import StudentT, Uniform
from uncertis.numerics import admath
from uncertis.uq import (
    linearization_table,
    matrix_definiteness,
    monte_carlo_vector,
    rice_moments,
    signed_rank_interval,
    uniform_sum_quantile,
)

def activity(x):
    return x[0] * admath.exp(-2.73 * math.log(2.0) / x[1])

t = linearization_table(activity, [11.45, 32.9], [0.05, 1.4], 1)
t.largest_difference                      # 0.0112337
t.largest_multiple                        # -3
t.ratio                                   # 0.207592

mean, sd = rice_moments(0.001, 0.01)
mean                                      # 0.0125645
sd                                        # 0.00656768

uniform_sum_quantile([math.sqrt(3.0)] * 4, 0.975)   # 3.87941

readings = [18.75, 28.25, 25.75, 28.0, 28.5, 20.75, 21.0, 22.75, 18.5,
            27.25, 20.75, 26.5, 28.0, 23.25, 28.0, 21.75, 26.0, 26.5,
            28.0, 33.25, 32.0, 29.5]
w = signed_rank_interval(readings)
w.lower                                   # 23.625
w.upper                                   # 27.625
w.achieved_coverage                       # 0.95384

d = matrix_definiteness([[1.0, 0.9, 0.9], [0.9, 1.0, 0.993], [0.9, 0.993, 1.0]])
d.state == "positive definite"           # True

s = monte_carlo_vector(lambda z: z[0] + z[1],
                       [StudentT(2, 0.0, 1.0), Uniform(-1.0, 1.0)],
                       size=4000, seed=1)
s.moments_exist                           # False
s.outputs[0].mean                         # None
s.outputs[0].standard_uncertainty         # None
s.outputs[0].median                       # -0.0450962
```

A simulation is an independent check, not the answer: compare it with the
analytic result within a few Monte Carlo standard errors, and take the error
of an interval endpoint from batch scatter. When the first-order and
simulated intervals differ by more than the numerical tolerance
(`compare_intervals`, [EQ-MEAS-GUM-015]), report the simulated one.

## 12. From the quantity to the recorded code

An indication passes through the instrument response, analog noise,
clipping and quantization before it is recorded. `Quantizer` keeps the raw
integer code with its saturation status and gives the exact probability of
each code, the tails assigned to the end codes ([EQ-MEAS-INST-001]):

```python
from uncertis.measurement import Quantizer, resolution_assessment

adc = Quantizer(1.0, code_min=-2, code_max=2)
adc.quantize(3.4).status                       # 'high_saturated'
adc.code_probabilities(1.2, 0.6)[2]            # 0.308538
adc.fisher_information(1.2, 0.6)               # 2.17134
adc.reading_moments(1.2, 0.6).bias             # -0.0154416

steady = Quantizer(1.0)
steady.reading_moments(0.3, 0.0).bias          # -0.3
resolution_assessment([0.0] * 20, 1.0).u_mean  # None
```

The analog reading carries information `1 / 0.6^2 = 2.78` about its mean;
the five codes keep 2.17 of it. A saturated code says only that the value
was beyond the last edge, so its likelihood is the whole tail mass; treating
it as the end value biases the mean of the codes by `-0.015` here.
`GaussianQuantizedChain` uses the exact likelihood and its maximum is not
biased.

Averaging does not remove quantization error from a constant input without
noise: every reading of an input 0.3 steps above a code is that code, and
the mean of any number of readings is off by `-0.3` with zero spread
([EQ-MEAS-INST-002]). `resolution_assessment` then reports the resolution
bound `step / sqrt(12)` and a possible bias of half a step, not
`s / sqrt(n)`.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/measurement-quantization-bias-dark.png"><img alt="Bias of the mean of rounded readings against the standard deviation of the input noise, for constant inputs 0.3 and 0.1 step above a code" src="../images/guides/measurement-quantization-bias.png"></picture>

*Bias of one rounded reading of a constant input, which the mean of any number of readings keeps. For an input 0.3 step above a code the bias is -0.3 without noise and -0.277 with noise of 0.1 step; noise of half a step leaves -0.0022 and noise of one step about 8e-10 in magnitude.*

`AffineResponse` and `PolynomialResponse` refuse a zero gain or an
ambiguous inverse; `Backlash` needs its initial output, because the output
depends on the path; `rotation_matrix` is the exact rotation of a misaligned
axis ([EQ-MEAS-INST-003]). `FirstOrderSensor` is the exact discretization
of a first-order lag ([EQ-MEAS-INST-004]), and `ExposureOperator` averages a
fine signal over a window or a footprint and applies its adjoint
([EQ-MEAS-INST-005]).

## 13. Quality, robust summaries and lineage

Resampling, clock alignment and cleaning change what a series can claim.
`interpolate_with_covariance` returns the covariance of interpolated values,
including a shared calibration term that no resampling removes
([EQ-MEAS-QC-001]); `fit_clock` gives the offset and drift between two
clocks with their correlation ([EQ-MEAS-QC-002]).

```python
from uncertis.measurement import (
    check_covariance,
    huber_location,
    interpolate_with_covariance,
    robust_scale,
)

cov = [[0.16, 0.06], [0.06, 0.09]]
r = interpolate_with_covariance([0.0, 1.0], [1.0, 2.0], cov, [0.25], shared_variance=0.04)
r.covariance[0][0]                    # 0.158125

copper = [2.9, 3.1, 3.4, 3.4, 3.7, 3.7, 2.8, 2.5, 2.4, 2.4, 2.7, 2.2,
          5.28, 3.37, 3.03, 3.03, 28.95, 3.77, 3.4, 2.2, 3.5, 3.6, 3.7, 3.7]
h = huber_location(copper, k=1.5)
h.estimate                            # 3.20672
h.standard_error                      # 0.141631
h.weights[16]                         # 0.0307

robust_scale([1.0, 1.0, 1.0, 2.0, 3.0]).degenerate                       # True
check_covariance([[1, 1, -1], [1, 1, 1], [-1, 1, 1]]).positive_semidefinite  # False
```

One value of 28.95 among copper determinations near 3 moves the mean to
4.28; the Huber estimate ([EQ-MEAS-QC-004]) is 3.21 and keeps the record
with a weight of 0.03, so no deletion has to be decided. When more than half
of the values are identical, the MAD, Qn and Sn are all zero
([EQ-MEAS-QC-003]); the result says so instead of dividing by zero.
Pairwise deletion can give a correlation matrix that is not a covariance;
`check_covariance` refuses it ([EQ-MEAS-QC-005]).

`quality_flags` attaches evidence (missing, clipped, implausible, outside
the calibrated range, stuck, spike) under a versioned `QualityPolicy` and
never removes a value. `Lineage` records each processing step with its input
and output digests; its canonical JSON and SHA-256 digest change whenever an
input or a configuration changes ([EQ-MEAS-QC-006]).

## 14. Defining the measurand, writing units and stamping time

A value is a measurement result only when the quantity it estimates is
defined. `Measurand` refuses an empty definition and names what is missing:
the quantity, the object, the region, the time interval and the conditions.
A nominal property is examined, not measured, and `is_measurement` says so.
Some quantities exist only through a written procedure, Rockwell hardness
for one; such a measurand needs its `MeasurementProcedure` and version, and
the procedure names the source that carries the incompleteness of the
definition.

```python
from uncertis.core import TimeScale, TimeStamp, elapsed_seconds, parse_unit, power_level_db
from uncertis.measurement import MeasurementProcedure, variance_shares

parse_unit("uV").scale                                         # 1e-06
parse_unit("kN*mm", kind="torque").scale                       # 1.0
power_level_db(2.0)                                            # 3.0103

hardness = MeasurementProcedure("Rockwell C", "GUM H.6", definitional_source="national_standard")
budget = {
    "repeatability": 0.45**2 / 5,
    "resolution": 0.1**2 / 12,
    "standard_machine": 0.1**2 / 6,
    "calibration_machine": 0.11**2 / 6,
    "transfer_block": (0.015 * 36) ** 2 / 24,
    "national_standard": 0.5**2,
}
shares = variance_shares(budget, procedure=hardness)
shares.combined_uncertainty                                    # 0.554226
shares.definitional_share                                      # 0.81389

t0 = TimeStamp(10.5, TimeScale.TAI, "run-17 trigger")
elapsed_seconds(TimeStamp(12.0, TimeScale.TAI, "run-17 trigger"), t0)  # 1.5
```

In the hardness budget of GUM H.6 the national standard machine, together
with the incomplete definition of hardness, carries 81 % of the variance
([EQ-MEAS-MND-001]). Averaging more indentations on the user's machine
shrinks only the repeatability term; `irreducible_by_repetition` lists what
it cannot reduce.

`parse_unit` reads one unambiguous grammar ([EQ-MEAS-UNIT-003]): SI
prefixes, products with `*`, integer powers with `^` and at most one `/`.
`J/kg*K` is refused because it has two readings; write `J/(kg*K)`. A
compound needs a declared kind, since torque and energy share a dimension.
Decibels are not units that multiply: `power_level_db` and
`amplitude_level_db` take the ratio ([EQ-MEAS-UNIT-004]). A `TimeStamp`
carries its scale and epoch; subtraction across scales or epochs and every
conversion between scales fail explicitly, because UTC differs from the
atomic scales by leap seconds ([EQ-MEAS-TIME-001]).

The two reference weighings of NIST TN 1900 Example 1 use the same
container, so its mass enters once and cancels in their difference. Declare
the container as one `SourceScope.REFERENCE` source with the same key on
both weighings: the source graph gives `u = 0.0071 g` for the 50.284 g
powder, against 0.0100 g if the two weighings were entered as unrelated.

## 15. Spectra, Allan-family stability and dynamic uncertainty

A measured series is not a list of independent readings. `uncertis.measurement`
therefore carries a few kernels for uniformly sampled records. The Fourier
transform follows `X_k = sum_n x_n exp(-2 pi i k n / N)` with no forward scale
factor, so bin `k` sits at `k fs / N` hertz and a unit-amplitude DC level gives
`N` ([EQ-MEAS-SIG-001]). A one-sided power spectral density is reported in quantity squared per
hertz and integrates to the mean square; the periodic Hann window keeps half
of a sinusoid's amplitude and widens the noise bandwidth to 1.5 bins ([EQ-MEAS-SIG-002], [EQ-MEAS-SIG-003]).

Frequency stability is measured by the Allan family. The seven deviations of
NIST SP 1065 (non-overlapping, overlapping and modified Allan, time deviation,
non-overlapping and overlapping Hadamard, total deviation) are reproduced from
the printed validation suites ([EQ-MEAS-SIG-005], [EQ-MEAS-SIG-006]). The mean of an autocorrelated record is another
matter: for the 100 thermal-bath readings of TN 1900 example E20 an ARMA(1,2)
fit gives a standard uncertainty of the mean about 3.3 times the naive
`s / sqrt(n)` (`arma_mean_fit`, [EQ-MEAS-SIG-007], [EQ-MEAS-SIG-008]). That value is conditional on the fitted coefficients, and the
order was itself chosen by a criterion, so record `aicc` with the result.

```python
import math

from uncertis.measurement import (
    dft,
    first_order_step_response,
    hann_window,
    parseval_residual,
    stability_suite,
    window_constants,
)

x = [1 + 3 * math.cos(2 * math.pi * 5 * n / 64) for n in range(64)]
spec = dft(x)
spec[0].real                          # 64.0
spec[5].real                          # 96.0
abs(parseval_residual(x)) < 1e-12     # True
wc = window_constants(hann_window(64))
wc.coherent_gain                      # 0.5
wc.enbw_bins                          # 1.5
first_order_step_response(0.5, 0.1, 11)[10]  # 0.864665

n, y = 1234567890, []
for _ in range(1000):
    y.append(n / 2147483647)
    n = 16807 * n % 2147483647
s = stability_suite(y, 1.0, 10)
s["ADEV"]                             # 0.0996574
s["OADEV"]                            # 0.0915995
s["MDEV"]                             # 0.0617238
```

## 16. Reliability of ratings and consensus of laboratories

Two questions recur when several people or laboratories measure the same
thing. How much of the spread between ratings is real difference between the
targets, and which agreement is meant? And when laboratories disagree by more
than their stated uncertainties, what is the consensus value and how large is
its uncertainty? `uncertis.measurement` answers the first with named
reliability coefficients and the second with a random-effects consensus whose
estimator is part of the result.

The six intraclass correlations of Shrout and Fleiss differ in what they call
error: `ICC(2,1)` counts differences between judges as error (absolute
agreement), `ICC(3,1)` does not (consistency), and the `k` forms are for the
mean of `k` judges. Cronbach's alpha with judges as items is `ICC(3,k)` ([EQ-MEAS-REL-001] to [EQ-MEAS-REL-003]).
Kappa, Fleiss' kappa and Krippendorff's alpha cover nominal and ordinal
ratings; the quadratic weighted kappa equals the concordance correlation of
integer scores. A generalizability study turns variance components into the
number of raters a procedure needs ([EQ-MEAS-REL-007]).

For laboratories the consensus fits `x_i = mu + lambda_i + e_i` with the stated
`u_i`. DerSimonian-Laird, Paule-Mandel, maximum likelihood and REML estimate
`tau^2` differently and disagree visibly; every fit and interval is labelled
with its method ([EQ-MEAS-ILC-001], [EQ-MEAS-ILC-002]). The proficiency scores `z` and `zeta` answer different
questions, and a result can pass one and fail the other ([EQ-MEAS-ILC-004]).

```python
from uncertis.measurement import (
    GeneralizabilityStudy,
    consensus_value,
    cronbach_alpha,
    intraclass_correlations,
    proficiency_scores,
)

ratings = [[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8],
           [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]]
icc = intraclass_correlations(ratings)
icc.get("ICC(2,1)").estimate          # 0.289764
icc.get("ICC(3,k)").estimate          # 0.909316
cronbach_alpha(ratings)               # 0.909316

x = [10.12, 10.31, 9.95, 10.48, 10.05, 10.62]
u = [0.05, 0.08, 0.06, 0.1, 0.05, 0.09]
consensus_value(x, u, method="DL").tau2      # 0.0456883
consensus_value(x, u, method="PM").tau2      # 0.0619061
consensus_value(x, u, method="REML").tau2    # 0.0612155
consensus_value(x, u, method="DL").mu        # 10.2434

score = proficiency_scores(10.48, 0.1, 10.2, 0.04, 0.2)
score.z                               # 1.4
score.zeta                            # 2.59973

study = GeneralizabilityStudy("p x r", 0.5, 0.05, 0.2, ())
study.d_study(4).generalizability     # 0.909091
study.minimum_conditions(0.9)         # 4
```

## 17. Fusion, unknown correlation and identifiability

Two estimates of the same quantity are combined by adding information, and
the variance that comes out is only as honest as the assumption that their
errors are independent. `uncertis.measurement` therefore offers both
`fuse_independent` and `covariance_intersection`. For two diagonal
covariances `diag(1, 4)` and `diag(4, 1)` independent fusion claims `0.8 I`;
covariance intersection, which makes no assumption about the
cross-correlation, takes the weight 0.5 that minimizes the trace and returns
`1.6 I`, twice as large and consistent for every correlation. The Kalman
baseline of a random walk in white noise (`q = 0.04`, `r = 1`) settles at a
prior variance 0.2209975 and a gain and posterior variance 0.180998.

Before an inverse problem is solved, ask whether its parameters can be
separated at all. A sensor offset `b` and a physical intercept `c` that enter
every reading as `c + b` give a Jacobian of rank 1 with null direction
`(1, -1)/sqrt 2`; one calibration reading of `b` alone restores rank 2. The
verdict is local and says nothing about signal size.

```python
from uncertis.measurement import (
    covariance_intersection, fuse_independent, identifiability_report,
    offset_intercept_jacobian, random_walk_steady_state,
)

p1 = ((1.0, 0.0), (0.0, 4.0))
p2 = ((4.0, 0.0), (0.0, 1.0))
fit = covariance_intersection((0.0, 0.0), p1, (1.0, 1.0), p2)
fit.weight  # 0.5
fit.covariance[0][0]  # 1.6
fuse_independent(((0.0, 0.0), (1.0, 1.0)), (p1, p2)).covariance[0][0]  # 0.8

ss = random_walk_steady_state(0.04, 1.0)
ss.prior_variance  # 0.220998
ss.gain  # 0.180998

bare = identifiability_report(offset_intercept_jacobian(5))
bare.rank  # 1
bare.singular_values[0]  # 3.16228
anchored = identifiability_report(offset_intercept_jacobian(5, anchor=True))
anchored.rank  # 2
anchored.singular_values[1]  # 0.689248
```

The formulas are recorded as [EQ-MEAS-FUS-001] to [EQ-MEAS-FUS-006].

## 18. Measurement-aware information and optimal designs

A shared offset caps what repeated readings can deliver. For
`y_i = theta + b + e_i` with prior variance 4 for `theta`, noise variance 1
and offset variance 0.5, the expected information gain grows with the number
of readings but never passes `1/2 ln(1 + v / s)`. Calibration readings of the
offset carry no information about `theta` alone, yet raise the ceiling once
a reading exists, so a budget is better split than spent on repeats.

The Fisher information of a Gaussian model with parameter-dependent variance
has a second term, the information in the noise level. Approximate designs
with condition-dependent noise are classical designs for the scaled basis
`f / sqrt(s)`, certified by the Kiefer-Wolfowitz sensitivity maximum `p`;
c-optimal designs for one prediction point put mass `(1 +- x0) / 2` on the
ends of a line.

```python
from uncertis.measurement.design import (
    ApproximateDesign,
    MeasurementAwareDesignProblem,
    calibration_information_gain,
    gaussian_fisher_information,
    line_c_optimal_masses,
    line_prediction_variance,
    polynomial_basis,
    search_calibration_allocation,
    shared_offset_information_gain,
    shared_offset_information_limit,
)

one = shared_offset_information_gain(4.0, 1.0, 0.5, 1)
five = shared_offset_information_gain(4.0, 1.0, 0.5, 5)
limit = shared_offset_information_limit(4.0, 0.5)
one  # 0.649641
five  # 0.952119
limit  # 1.09861
fisher = gaussian_fisher_information([[1.0]], [[1.0]], [[[1.0]]])
fisher.mean_term[0][0]  # 1.0
fisher.variance_term[0][0]  # 0.5
fisher.total[0][0]  # 1.5
quadratic = MeasurementAwareDesignProblem(
    tuple(-1.0 + i / 10 for i in range(21)), polynomial_basis(2)
)
thirds = ApproximateDesign(((-1.0,), (0.0,), (1.0,)), (1 / 3, 1 / 3, 1 / 3))
quadratic.certificate(thirds).max_variance  # 3.0
line_prediction_variance(0.5, 0.6)  # 1.36
line_c_optimal_masses(0.6)  # (0.2, 0.8)
plan = search_calibration_allocation(
    40.0, 1.0, 2.0, prior_variance=4.0, offset_variance=0.5,
    noise_variance=1.0, calibration_variance=1.0,
)
plan.best.readings  # 18
plan.best.calibrations  # 11
calibration_information_gain(4.0, 0.5, 1.0, 40, 1.0, 0)  # 1.07699
plan.best.information_gain  # 1.72011
```

With a budget of 40 units, 40 readings give 1.07699 nats; 18 readings and 11
calibration readings (cost 1 and 2) give 1.72011 nats, above the limit of
1.09861 that no number of readings without calibration can pass.

The formulas are recorded as [EQ-MEAS-DES-001] to [EQ-MEAS-DES-006].

## 19. Scientific interpretation: dilution, equivalence, bands and priors

A noisy regressor attenuates a slope by the reliability ratio
`var(x) / (var(x) + var(u))` ([EQ-MEAS-INT-001]): with a true slope of 2, a
regressor variance of 1 and an error variance of 0.25 the naive slope is 1.6.
SIMEX extrapolates the slope back to zero error, but the extrapolant is a
modelling choice: the exact curve is rational, so a quadratic recovers 1.94126
and a line only 1.80753. Report the extrapolants for several degrees.

A large p-value is not equivalence. A difference of 0.1 with a standard error
of 0.3 has a two-sided p of 0.738883, yet its 90 % interval reaches 0.593456,
beyond a margin of 0.5, so the two one-sided tests do not reject
([EQ-MEAS-INT-002]). A prior can also dominate the data: the thrombolysis
trial of NIST TN 1900 E19 shows a 53 % reduction in the odds of death, but a
prior centred on a 23 % reduction carries about eight times the weight of the
data, and the posterior reduction is 27 % ([EQ-MEAS-INT-004]); the prior,
the likelihood and the posterior belong in one report. For hydrogen in orange
juice and tap water (E33) the atomic weights differ by 5.17e-06 with a
standard uncertainty of 3.78e-07, about 14 standard uncertainties
([EQ-MEAS-INT-005]); the printed estimates of the example are not reproduced.

```python
from uncertis.measurement import (
    attenuated_slope,
    difference_significance,
    equivalence_from_summary,
    isotope_atomic_weight,
    isotope_atomic_weight_uncertainty,
    reliability_ratio,
    sceptical_odds_ratio,
    simex_sensitivity,
)

lams = (0.0, 0.5, 1.0, 1.5, 2.0)
curve = [attenuated_slope(2.0, 1.0, 0.25, lam) for lam in lams]
extrapolants = simex_sensitivity(lams, curve, (1, 2, 3))
reliability_ratio(1.0, 0.25)  # 0.8
curve[0]  # 1.6
extrapolants[1]  # 1.80753
extrapolants[2]  # 1.94126
extrapolants[3]  # 1.98154
attenuated_slope(2.0, 1.0, 0.25, -1.0)  # 2
test = equivalence_from_summary(0.1, 0.3, 0.5)
test.p_two_sided  # 0.738883
test.interval[1]  # 0.593456
test.equivalent  # False
trial = sceptical_odds_ratio((13, 150), (23, 125), (0.0, 0.4))
trial.log_odds_ratio  # -0.752866
trial.update.prior_weight_ratio  # 7.95359
trial.posterior_reduction  # 0.267266
trial.credible_reduction[0]  # 0.0678341
trial.credible_reduction[1]  # 0.42403
args = (0.99984426, 1.0078250322, 2.0141017781)
juice = isotope_atomic_weight(0.0162, *args)
water = isotope_atomic_weight(-0.0168, *args)
u_juice = isotope_atomic_weight_uncertainty(0.0162, 0.0017, args[0], 2.5e-8, *args[1:])
u_water = isotope_atomic_weight_uncertainty(-0.0168, 0.0017, args[0], 2.5e-8, *args[1:])
gap = difference_significance(juice, u_juice, water, u_water)
gap.difference  # 5.17087e-06
gap.z  # 13.6654
```

Two more checks are in the same module. A pointwise 95 % band built on 1.96
covers a whole smooth curve sampled at 50 points only about 57 % of the time;
`simultaneous_constant` calibrates a constant near 2.894 that covers about
95 % ([EQ-MEAS-INT-003]). And `least_squares_fit` reproduces the NIST StRD
Longley regression by column-scaled Householder QR to 11.38 correct digits in
the coefficients, while the normal equations reach 6.98 ([EQ-MEAS-INT-006]).

## 20. Calibration chains, drift risk and laboratory baselines

Traceability is a property of a measurement result, and software can only
record and check the evidence for it. `TraceabilityGraph` holds a tree of
standards and instruments, each traced to at most one parent, plus the
certificate history, and reports `chain incomplete`, `metadata verified` or
`external evidence required`; it never reports confirmed physical
traceability. The same chain exports as a source graph in which a shared
standard is one latent variable. Two instruments calibrated against one
laboratory reference, itself traced to a national standard, are correlated
(0.3916): the chain cancels in their difference (`u = 0.0320` against 0.0409
if treated as independent) and does not cancel in their mean (0.0241 against
0.0205).

A calibration interval is a policy, not an expiry date. For a deviation
`b_0 + d t` with a normal initial bias and drift rate, `LinearDriftModel`
gives the probability of being out of tolerance at time `t`, and
`recalibration_interval` returns the longest candidate whose risk stays
within a limit, never beyond the mandated maximum, for a person to review.

The laboratory baselines are closed forms against which a numerical or Monte
Carlo pipeline is checked. Roll from gravity has `u = sigma / (g cos pitch)`,
5.8 times its level value at 80 degrees and undefined at 90; a fixed-free
two-mass chain has frequencies in the golden ratio squared; a sensor with a
10 s time constant lags a heated node by up to 0.77 K; and the mean of ten
pixels with a common error is far less certain than independent errors
suggest. The alumina strength of NIST TN 1900 E14 names two measurands, the
Weibull scale (characteristic strength) and the mean strength, 18 MPa apart.

```python
import math
from datetime import date
from uncertis.measurement import (
    LinearDriftModel, TraceabilityGraph, TraceabilityNode, TwoDofChain,
    heater_step_response, lag_peak, pixel_mean_uncertainty,
    recalibration_interval, tilt_uncertainty, weibull_strength_summary,
)

graph = TraceabilityGraph([
    TraceabilityNode("national", 0.01, "mm"),
    TraceabilityNode("lab_ref", 0.015, "mm", "national"),
    TraceabilityNode("A", 0.02, "mm", "lab_ref"),
    TraceabilityNode("B", 0.025, "mm", "lab_ref"),
])
sources = graph.source_graph(["A", "B"])
cov = sources.covariance()
cov[0][1] / math.sqrt(cov[0][0] * cov[1][1])            # 0.391609
math.sqrt(sources.combination_variance([1, -1]))        # 0.0320156
math.sqrt(sources.combination_variance([0.5, 0.5]))     # 0.0241091
graph.assess("A", date(2026, 1, 1)).state.value         # chain incomplete

drift = LinearDriftModel(0.05, 0.02, 0.01, 0.3)
drift.out_of_tolerance_probability(12)                  # 0.322223
rec = recalibration_interval(
    drift, risk_limit=0.05, candidates=range(1, 25), policy_maximum=24
)
rec.interval                                            # 7.0

tilt_uncertainty(math.radians(80), 0.01).u_roll         # 0.00587231
TwoDofChain().modes().omega[1]                          # 1.61803
heater_step_response(10, 50, 5, 500, 10).lag            # 0.59662
lag_peak(50, 5, 500, 10)[1]                             # 0.774264
pixel_mean_uncertainty(10, 0.1, 0.2, 2, 0.3).u_mean     # 0.179496

E14 = [
    265, 272, 283, 309, 311, 320, 323, 324, 326, 334, 337, 351, 361, 366,
    375, 380, 384, 389, 390, 390, 391, 392, 396, 396, 396, 396, 398, 403,
    404, 429, 430, 435,
]
strength = weibull_strength_summary(E14)
strength.scale                                          # 383.492
strength.mean_strength                                  # 364.944
strength.profile_scale[0]                               # 369.037
```

(The graph has no certificates, so `assess` reports `chain incomplete`.)

The formulas are recorded as [EQ-MEAS-TRC-001] to [EQ-MEAS-TRC-003] and [EQ-MEAS-LAB-001] to [EQ-MEAS-LAB-005].

## 21. Covariance and observation contracts

Observation chains, source graphs and covariance factors were written
separately, so a routine that needs "a covariance" or "an observation model"
used to import a concrete class. `uncertis.core` now names the shared
capabilities as structural protocols: `CovarianceOperator` (`dimension`,
`apply`), `CovarianceLike` (plus `diagonal`, `to_dense`),
`SolvableCovariance` (`solve`, `log_det`), `SubsettableCovariance`
(`subset`), and for observations `ObservationLikelihood`,
`ObservationSimulator`, `ObservationModel`, `ScoredObservationModel`,
`RestrictableObservation`, `ObservationIdentifiers` and
`CapabilityDeclaring`. A protocol check confirms that the member names exist,
not their argument lists; `covariance_capabilities` and
`observation_capabilities` list what an object has, so that a caller can
refuse explicitly.

A shared reference standard makes the error covariance positive
semidefinite and often singular. `source_graph_covariance` keeps its
structure, `D + F W F^T`: errors of observation scope enter the diagonal `D`,
every shared source is a column of `F`. The product costs `O(n r)`, the solve
uses the Woodbury identity and the log-determinant the matrix determinant
lemma; a singular covariance raises instead of being regularized, and
subsetting by observation identifier is the exact marginal covariance. The
formulas are recorded as [EQ-MEAS-OBS-001] to [EQ-MEAS-OBS-004].

```python
from uncertis.core import (
    CovarianceLike,
    covariance_capabilities,
    observation_capabilities,
)
from uncertis.numerics.linalg import DiagonalCovariance, LowRankPlusDiagonalCovariance
from uncertis.uq import (
    MeasurementSource,
    SourceGraph,
    SourceObservation,
    SourceScope,
    source_graph_covariance,
)

graph = SourceGraph(
    [
        MeasurementSource("ref", 2.0, scope=SourceScope.REFERENCE, unit="K"),
        MeasurementSource("rep", 1.0, scope=SourceScope.OBSERVATION, unit="K"),
    ],
    [
        SourceObservation("y1", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
        SourceObservation("y2", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
    ],
)
cov = source_graph_covariance(graph)
cov.to_dense()  # ((5.0, 4.0), (4.0, 5.0))
cov.rank  # 1
cov.apply((1.0, -1.0))  # (1.0, -1.0)
cov.solve((1.0, 2.0))  # (-0.333333, 0.666667)
cov.log_det()  # 2.19722
cov.subset_by_ids(["y2"]).to_dense()  # ((5.0,),)
isinstance(cov, CovarianceLike)  # True
isinstance(DiagonalCovariance([1.0, 2.0]), CovarianceLike)  # False
covariance_capabilities(DiagonalCovariance([1.0, 2.0]))["solve"]  # True
observation_capabilities(graph)["identifiers"]  # True
LowRankPlusDiagonalCovariance(
    (0.0, 0.0), ((1.0,), (1.0,)), (4.0,)
).is_positive_definite  # False
```

The capabilities of every package of the measurement work are listed in the
generated `docs/research/measurement-feature-matrix.md`
(`tools/build_measurement_feature_matrix.py`).

## 22. Instrument noise, dither and the observation chain

An instrument adds noise that is rarely white. `GaussMarkov` is the
first-order autoregressive process with stationary standard deviation
`sigma` and correlation time `tau`; `RandomWalk` has a variance that grows as
`q t`; `FlickerApproximation` builds `A / f` noise from a sum of
Gauss-Markov terms and reports its own accuracy in the stated band. Noise
PSDs are one-sided, in units squared per hertz, as in `welch_psd`; a variance
has units squared. Timing jitter of the sampling instant adds an error of
variance `(dx/dt)^2 sigma_t^2` to first order, and the exact phase-averaged
mean-square error of a sinusoid is `A^2 (1 - exp(-omega^2 sigma_t^2 / 2))`.

Averaging does not remove quantization error of an undithered constant.
Dither does, under conditions the `Dither` record declares: rectangular
non-subtractive dither is unbiased but its error variance depends on the
signal, triangular dither makes it `h^2 / 4`, and subtractive dither gives
the uniform `h^2 / 12`. A quantizer that clips is refused by
`dither_moments`.

`MeasurementChain` composes `ResponseStage`, `DriftStage`, `NoiseStage`,
`ClipStage` and a last `QuantizeStage` in the order the hardware applies
them. Its likelihood is exact only for deterministic stages, one white
Gaussian noise stage and a quantizer directly after it; any other chain
refuses to return one. A stated accuracy becomes a standard uncertainty only
through an `AccuracyStatement` with a distribution and a provenance. The
formulas are recorded as [EQ-MEAS-NOISE-001] to [EQ-MEAS-NOISE-006].

```python
from uncertis.measurement import (
    AffineResponse,
    Dither,
    DriftStage,
    FlickerApproximation,
    GaussMarkov,
    InstrumentSpec,
    LinearDrift,
    MeasurementChain,
    NoiseStage,
    QuantizeStage,
    Quantizer,
    RandomWalk,
    ResponseStage,
    WhiteNoise,
    dither_moments,
    sinusoid_jitter_mse,
)

gm = GaussMarkov(sigma=2.0, tau=8.0)
gm.autocovariance(5, 1.0)  # 2.14105
gm.psd(0.1, 1.0)  # 5.04315
RandomWalk(0.5).variance(40.0)  # 20
flicker = FlickerApproximation(1.0, 1e-3, 1e-1)
flicker.max_relative_error()  # 0.0100684
sinusoid_jitter_mse(1.5, 2.0, 0.4)  # 0.616165
quantizer = Quantizer(1.0)
dither_moments(quantizer, 2.5, Dither("rectangular")).variance  # 0.25
dither_moments(quantizer, 2.5, Dither("triangular")).variance  # 0.25
subtractive = Dither("rectangular", subtractive=True)
dither_moments(quantizer, 2.5, subtractive).variance  # 0.0833333

chain = MeasurementChain([
    ResponseStage(AffineResponse(2.0, 0.5)),
    DriftStage(LinearDrift(0.1)),
    NoiseStage(WhiteNoise(0.4)),
    QuantizeStage(Quantizer(1.0, code_min=-3, code_max=3)),
])
chain.predict_latent([1.0, 1.0, 1.0], dt=2.0)  # (2.5, 2.7, 2.9)
chain.capabilities["exact_likelihood"]  # True
chain.log_likelihood([3, 3, 3], [1.0, 1.0, 1.0], dt=2.0)  # -1.23485
chain.linearize([0.0, 1.0]).derivative  # (2.0, 2.0)
adc = InstrumentSpec("ADC-1", (-3.0, 3.0), resolution=1.0)
adc.resolution_standard_uncertainty  # 0.288675
```

## 23. Datasets, covariance sidecars, untrusted files, imputation and monitors

A measurement file is more than a table of numbers. `MeasurementDataset`
keeps one column per `ChannelSpec`, which declares the registered unit, the
scale type, the time scale and epoch of the timestamps and the identifiers of
the uncertainty sources; nothing is guessed, a missing value is `None` and
never zero, and timestamps of different scales or epochs cannot be
subtracted. The JSON form is canonical (sorted keys, no whitespace), carries a
schema version and a SHA-256 digest, and a version the code does not know is
refused instead of migrated. A `CovarianceSidecar` stores the covariance of
the channels, dense or as `F F^T + diag(d)`, validated for symmetry and
positive semidefiniteness.

Files from outside the laboratory are read with `ResourceLimits` (bytes, rows,
columns, field length, nesting depth); the first violation raises
`ResourceLimitError` and the rest of the file is not read. Multiple
imputations are combined with Rubin's rules: the total variance is
`T = U + (1 + 1/m) B` and the Barnard-Rubin degrees of freedom never exceed
those of the complete data. CUSUM and EWMA monitors watch standardized
telemetry; their average run length comes from the Brook-Evans Markov chain,
which converges as the number of cells grows and assumes independent
observations, so check the false-alarm rate on a held-out baseline. The
formulas are recorded as [EQ-MEAS-QC-007] to [EQ-MEAS-QC-012].

```python
from uncertis.core import ScaleType
from uncertis.core.timescales import TimeScale
from uncertis.measurement import (
    ChannelSpec,
    CovarianceSidecar,
    MeasurementDataset,
    ResourceLimits,
    cusum_arl,
    ewma_arl,
    rubin_pool,
)

temp = ChannelSpec(
    "temp", "K", ScaleType.INTERVAL, TimeScale.UTC, "run-1", ("cal-7",)
)
side = CovarianceSidecar.low_rank_diagonal(("temp",), ((0.3,),), (0.04,))
ds = MeasurementDataset(
    "ds-1", (temp,), ("r1", "r2"), {"temp": (293.15, None)},
    {"temp": (0.0, 1.5)}, side,
)
back = MeasurementDataset.from_json(ds.to_json())
back == ds  # True
back.values["temp"][1]  # None
side.variance("temp")  # 0.13
ResourceLimits().max_depth  # 32
estimates = [1.0, 1.2, 0.9, 1.1, 1.3]
variances = [0.04, 0.05, 0.045, 0.05, 0.04]
pooled = rubin_pool(estimates, variances)
pooled.estimate  # 1.1
pooled.total  # 0.075
pooled.missing_information  # 0.4
rubin_pool(estimates, variances, complete_data_df=20.0).df_adjusted  # 7.6179
cusum_arl(0.5, 4.0, n_states=200)  # 335.346
ewma_arl(1.0, 3.0)  # 370.398
ewma_arl(0.2, 2.8, shift=1.0, n_states=201)  # 9.39716
```

## 24. Proficiency scores, Algorithm A, concordance interval, AC1, omega and repeated readings

A proficiency result is judged against an assigned value in several ways, and the
module `measurement.comparison.proficiency` keeps them apart. Algorithm A of ISO 13528 gives a
robust mean and standard deviation by repeatedly pulling results beyond
`x* +- 1.5 s*` back to the limit; the outlier stays in the data with less weight
([EQ-MEAS-PT-001]). Its constants (1.5, 1.134, the initial 1.483) are recalled from the
standard, which was not read here, so they are arguments and are recorded in the
result. The scores `z`, `z'` and `zeta` come with the bands 2 and 3 (also recalled)
and the same result can be satisfactory by `z` and questionable by `zeta`
([EQ-MEAS-PT-002]).

Lin's concordance correlation gets a Fisher-z interval whose variance was checked
against the delta method ([EQ-MEAS-PT-003]); a constant bias leaves Pearson at 1 and
pulls the concordance down. Gwet's `AC1` for two raters stays stable when one
category dominates ([EQ-MEAS-PT-004]), McDonald's omega is the reliability of a sum
score from one-factor loadings and exceeds alpha when the loadings differ
([EQ-MEAS-PT-005]), and the repeated-measures limits of agreement separate the
method-by-individual variance from the within-individual noise when the true value is
constant within an individual ([EQ-MEAS-PT-006]); the case of a true value that
varies within an individual is not implemented.

```python
from uncertis.measurement import (
    classify_score,
    concordance_interval,
    gwet_ac1,
    mcdonald_omega,
    repeated_bland_altman,
    robust_algorithm_a,
    z_prime_score,
    z_score,
    zeta_score,
)

results = [10.1, 10.2, 9.9, 10.0, 10.3, 9.8, 15.0]
fit = robust_algorithm_a(results)
fit.mean                                  # 10.1232
fit.sd                                    # 0.292833
fit.winsorized                            # 1
fit.u_assigned                            # 0.138351

z_score(10.48, 10.20, 0.20).value         # 1.4
z_prime_score(10.48, 10.20, 0.20, 0.04).value   # 1.37281
zeta_score(10.48, 0.10, 10.20, 0.04).value      # 2.59973
zeta_score(10.48, 0.10, 10.20, 0.04).decision   # questionable

x = [10.0, 12.0, 9.5, 11.0, 13.0, 10.5]
y = [v + 1.0 for v in x]
ci = concordance_interval(x, y)
ci.ccc                                    # 0.73913
ci.interval[0]                            # 0.344818
ci.interval[1]                            # 0.911711

a = [0] * 45 + [1] * 55
b = [0] * 40 + [1] * 5 + [0] * 10 + [1] * 45
ac = gwet_ac1(a, b)
ac.ac1                                    # 0.700748
ac.se                                     # 0.0717113

errors = [[0.0] * 4 for _ in range(4)]
errors[0][1] = errors[1][0] = errors[2][3] = errors[3][2] = 0.3
mcdonald_omega([0.7] * 4).omega           # 0.793522
mcdonald_omega([0.7] * 4, error_covariances=errors).omega   # 0.707581

subjects = [([1.0, 3.0], [0.0, 2.0]), ([6.0, 8.0], [2.0, 4.0]), ([9.0, 9.0], [0.0, 2.0])]
rb = repeated_bland_altman(subjects)
rb.bias                                   # 4.33333
rb.interaction_variance_raw               # 10.6667
rb.limits[1]                              # 11.667
```

## 25. Uneven sampling, coherence, STFT, Allan intervals and second-order sensors

`uncertis.measurement.signal.spectral` adds to the kernels of section 15. For
unevenly sampled data `lomb_scargle` fits one sinusoid (with a floating mean by
default, or the classical zero-mean form) at each trial frequency; `power` is a
squared amplitude that equals `|X_k|^2 / N` on even sampling, and it is not a
density. `cross_spectrum` averages `conj(X) Y` over segments and returns the
cross-PSD, the magnitude-squared coherence and the phase `arg(Y / X)`; the
coherence of independent noise has mean `1 / K` for `K` segments, so a small
number of segments overstates it. `stft` stores its window and hop and
reconstructs by overlap-add, and `multitaper_psd` averages orthonormal sine
tapers (not the Slepian tapers).

`allan_deviation_interval` attaches a chi-square interval to the overlapping
Allan deviation, using the equivalent degrees of freedom of NIST SP 1065
Table 5 for the noise type that the lag-1 autocorrelation method identifies
(or one you give). Those degrees of freedom are the handbook's simple
approximation, and the interval excludes drift, outliers and gaps.
`SecondOrderSensor` gives the exact step and frequency response, the
steady-state dynamic error of a sinusoid and the exact zero-order-hold
discretization. The formulas are recorded as [EQ-MEAS-SIG-009] to
[EQ-MEAS-SIG-017].

```python
import math
from uncertis.measurement import (
    SecondOrderSensor,
    allan_deviation_interval,
    cross_spectrum,
    lomb_scargle,
    stft,
)

n_gen, suite = 1234567890, []
for _ in range(1000):
    suite.append(n_gen / 2147483647)
    n_gen = 16807 * n_gen % 2147483647
tone = [1 + 3 * math.cos(2 * math.pi * 5 * k / 64) for k in range(64)]
times = [float(k) for k in range(64)]

ls = lomb_scargle(times, tone, [5 / 64])
ls.power[0]  # 144
ls.fraction[0]  # 1
shifted = [math.cos(2 * math.pi * 5 * (k - 3) / 64) for k in range(512)]
carrier = [math.cos(2 * math.pi * 5 * k / 64) for k in range(512)]
cs = cross_spectrum(carrier, shifted, 1.0, segment_length=64)
cs.phase[5]  # -1.47262
cs.coherence[5]  # 1
frames = stft(tone * 2, 64.0, 64, hop=64, window=[1.0] * 64)
frames.frames[1][5].real  # 96
interval = allan_deviation_interval(suite, 1.0, 10)
interval.deviation  # 0.0915995
interval.edf  # 146.177
interval.lower  # 0.086681
interval.upper  # 0.0974630
SecondOrderSensor(10.0, 0.3).overshoot()  # 0.372326
sensor = SecondOrderSensor(2 * math.pi * 4, 0.5)
sensor.sinusoid_error(1.0).relative_error  # 0.265593
```

## 26. Correlated fusion, consistency checks and nuisance elimination

Two readings of one reference share its error, so their errors are
correlated and averaging them removes only the independent part.
`gls_fusion` returns the best linear unbiased estimate for a full
covariance (a dense matrix or any `CovarianceLike`, or the covariance of a
source graph through `gls_fusion_from_source_graph`) together with the
chi-square statistic of the residuals, its degrees of freedom and the Birge
ratio. The covariance of the estimate is the one the model claims; the
covariance an estimator that only uses the diagonal would claim is returned
beside it, which is how a shared error shows up as an overclaim of `2.5`
against `4.5`. `screen_inconsistent` flags a measurement whose
leave-one-out statistic exceeds an explicit threshold (by default the
Bonferroni normal quantile for the stated level); a shift common to all
readings is part of the estimate and cannot be flagged. `nis_test` and
`nees_test` compare the average normalized innovation or error squared of a
Kalman filter with chi-square bounds, and `eliminate_nuisance` removes
nuisance parameters from an information matrix by the Schur complement and
reports its discrepancy from the corresponding block of the inverse. The
formulas are recorded as [EQ-MEAS-FUS-007] to [EQ-MEAS-FUS-010].

```python
from uncertis.measurement import (
    eliminate_nuisance,
    fisher_information,
    gls_fusion,
    offset_intercept_jacobian,
    screen_inconsistent,
)

cov = ((5.0, 4.0), (4.0, 5.0))
fit = gls_fusion((10.0, 12.0), cov)
fit.estimate[0]  # 11.0000
fit.covariance[0][0]  # 4.50000
fit.diagonal_claimed_covariance[0][0]  # 2.50000
fit.chi_square  # 2.00000
identity = tuple(
    tuple(1.0 if i == j else 0.0 for j in range(6)) for i in range(6)
)
screen = screen_inconsistent((0.1, -0.2, 0.0, 0.15, -0.05, 6.0), identity)
screen.threshold  # 2.63826
screen.flagged[0]  # 5
information = fisher_information(offset_intercept_jacobian(5, anchor=True))
nuisance = eliminate_nuisance(information, (0,))
nuisance.marginal_covariance[0][0]  # 1.20000
nuisance.relative_discrepancy < 1e-12  # True
```

## 27. Nonlinear calibration, correlated standards and multiple-use intervals

A calibration curve that is not a polynomial is fitted in the physical
direction (indication as a function of the reference value) by
Levenberg-Marquardt, and inverted as a separate step. `four_parameter_logistic`
and `exponential_response` carry their exact inverses; any other
`ResponseModel` supplies value, gradient and slope and a bracket for a root that
must be unique. `nonlinear_inverse_prediction` propagates the coefficient
covariance and the uncertainty of the new indication by the implicit-function
delta method and, on request, checks it against a Monte Carlo and reports the
relative gap; an inverse outside the calibrated range is flagged.

When the reference values share error (one standard used at several levels),
`gls_line` takes a full covariance of the standards and minimises the profiled
joint Mahalanobis distance. A shared error is absorbed by the intercept and
enters the inverse prediction in full, so `correlated_standards_study`
reports how much the independence assumption understates it.

A single-use interval covers ONE future indication with the stated confidence.
For many future indications from one calibration, `multiple_use=(P, alpha)`
gives a conservative Scheffe-type interval (Working-Hotelling band plus a
chi-square bound on sigma): with confidence at least `1 - alpha` over the
calibration, at least a proportion `P` of the future intervals contain their
reference values; nothing is promised for every interval. Unbounded sets are
reported as unbounded. `line_calibration_design` places the end-point runs for a
target level: masses `(1 +- u0)/2` make the prediction variance factor 1. The formulas are
recorded as [EQ-MEAS-CAL-015] to [EQ-MEAS-CAL-018].

```python
import random
from uncertis.measurement import (
    calibration_inverse_interval,
    correlated_standards_study,
    four_parameter_logistic,
    line_calibration_design,
    nonlinear_calibration_fit,
    nonlinear_inverse_prediction,
)

model = four_parameter_logistic()
levels = [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0]
rng = random.Random(5)
truth = (0.05, 1.3, 12.0, 2.1)
resp = [
    truth[3] + (truth[0] - truth[3]) / (1.0 + (x / truth[2]) ** truth[1])
    + rng.gauss(0.0, 0.01)
    for x in levels
]
fit = nonlinear_calibration_fit(model, levels, resp)
inv = nonlinear_inverse_prediction(fit, 1.0, 0.01, monte_carlo_draws=20000, seed=3)
x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
z = [2.1, 3.9, 6.2, 7.8, 10.1, 12.2]
shared = [[0.01] * 6 for _ in range(6)]
study = correlated_standards_study(x, z, shared, [0.04] * 6, 7.0, 0.2)
single = calibration_inverse_interval(x, z, 7.0)
multi = calibration_inverse_interval(x, z, 7.0, multiple_use=(0.9, 0.05))
design = line_calibration_design(0.6, -1.0, 1.0, 10)
fit.theta[2]  # 12.1622
fit.converged  # True
inv.x  # 10.8834
inv.u_first_order  # 0.214086
inv.u_monte_carlo  # 0.214594
inv.relative_gap  # 0.00237051
study.correlated.line.slope  # 2.02000
study.uncertainty_ratio  # 1.28004
single.lower  # 3.20912
single.upper  # 3.74120
multi.lower  # 2.87914
multi.upper  # 4.06971
multi.half_width_factors[0]  # 4.61500
design.equal_split_factor  # 1.36000
design.optimal_mass_upper  # 0.800000
design.runs_at_upper  # 8
design.inverse_factor  # 1.10000
```

## 28. Quantization, nuisance parameters, budgets and sequential choice

A reading stored as a code of a quantizer carries less information than the
analog reading. For `x ~ N(mu, s^2)` and a uniform step `h` the Fisher
information about `mu` is the exact sum over codes of `(dP_k / dmu)^2 / P_k`;
it never exceeds `1 / s^2`, approaches it like `1 - h^2 / (12 s^2)` for a
fine step and falls for a coarse one, and a saturated end code owns its whole
tail. Five codes of unit step at `mu = 1.2`, `s = 0.6` keep 78 percent of the
analog information.

Parameters that are not of interest cost information. The Schur complement
`I_tt - I_tp I_pp^-1 I_pt` is the information about the parameters of
interest when the nuisance parameters are estimated too, and its inverse is
the marginal covariance block. For a linear-Gaussian model with a nuisance
offset the joint expected information gain also credits information about
the offset, so it keeps growing with repeated readings while the gain about
the physical parameter saturates; score a design with the physics-only gain.

Real experiments have budgets. The budgeted exchange keeps `n` runs within a
total cost, reports a cost line per support point and the D-efficiency
against the unconstrained approximate optimum, which ignores both the budget
and integer runs. The sequential rule picks the next reading that maximizes
`1/2 ln(1 + a' S a / s)` on the current posterior and updates it exactly; in
a linear-Gaussian model the chosen points do not depend on the readings. The
formulas are recorded as [EQ-MEAS-DES-007] to [EQ-MEAS-DES-011].

```python
from uncertis.measurement.design import (
    MeasurementAwareDesignProblem,
    budgeted_exchange_design,
    next_measurement_choice,
    nuisance_information_gain,
    polynomial_basis,
    quantized_gaussian_fisher_information,
    schur_complement_information,
    simulate_sequential_design,
)

adc = quantized_gaussian_fisher_information(1.2, 0.6, 1.0, code_min=-2, code_max=2)
adc.information  # 2.17134
adc.analog_information  # 2.77778
adc.ratio  # 0.781683
fine = quantized_gaussian_fisher_information(1.2, 1.0, 0.01)
fine.ratio  # 0.999992
slope = schur_complement_information(((3.0, 3.0), (3.0, 5.0)), (1,))
slope.known_nuisance_information[0][0]  # 5.0
slope.effective_information[0][0]  # 2.0
offset = nuisance_information_gain([[1.0]], [[1.0]], [[4.0]], [[0.5]], [1.0])
offset.physics_only  # 0.649641
offset.joint  # 0.852374
problem = MeasurementAwareDesignProblem(
    tuple(-1.0 + i / 10 for i in range(21)), polynomial_basis(2)
)
costs = [1.0 + 2.0 * abs(x[0]) for x in problem.candidates]
plan = budgeted_exchange_design(problem, costs, 12.0, 6)
plan.design.counts  # (2, 3, 1)
plan.total_cost  # 12.0
plan.d_efficiency  # 0.908561
line = MeasurementAwareDesignProblem(
    tuple(-1.0 + i / 4 for i in range(9)), polynomial_basis(1), lambda x: 0.5 + x[0] ** 2
)
next_measurement_choice(line, ((4.0, 0.0), (0.0, 1.0))).gain  # 1.09861
run = simulate_sequential_design(
    line, (0.0, 0.0), ((4.0, 0.0), (0.0, 2.0)), (1.0, 2.0), 5, seed=11
)
run.total_gain  # 2.39973
run.steps[-1].posterior_mean[0]  # 0.585958
```

## 29. Experiment campaigns: staged measurement work as a record

A calibration is rarely one function call: a target is checked against the
precision floor, a protocol is approved, a plan is issued, data arrive, are
reviewed, fitted, validated on runs that were held out, turned into a decision
and into a recommendation for the next measurement. `ExperimentCampaign` keeps
that sequence as an append-only record. Each stage is one method; each call
appends an event that carries the previous event's SHA-256, and everything the
campaign knows (plans, raw data, run roles, fits, counts, seeds) is replayed
from those events. A stage is refused only for invalid inputs (an undeclared
column, a run no plan issued, a plan above the budget); an unfavourable result
(an infeasible target, a confounded run order, an expired certificate, a failed
held-out check, an inconclusive decision) is stored and the campaign goes on,
with the report listing it first. The campaign evaluates no new formula;
its fit, inverse prediction and decision stages call the functions behind
[EQ-MEAS-CAL-001], [EQ-MEAS-CAL-003] and [EQ-MEAS-CAL-004].

Runs planned as held-out are never used by `calibrate`. Asking for them is
refused until `reclassify` moves them, which keeps the raw records and the old
events, discards the fit and validation from the current view and requests a
new validation on independent runs. A plan counts as performed only for the
runs whose data were ingested. The record saves as deterministic JSON (sorted
keys, schema version, SHA-256 of the configuration, the evidence and the event
chain) and resumes with those hashes checked; a model is stored as an
identifier and version, never as code. Approvals, amendments, the decision and
an abort take a named person as an argument and the campaign controls no
hardware.

```python
import math
from uncertis.workflow import CampaignBudget, ExperimentCampaign, QCPolicy

def bench_csv(plan):
    rows = ["record_id,run_id,reference,indication,unit,session"]
    for run in plan["runs"]:
        z = 1.01 * run["level"] + 0.3 + 0.4 * math.sin(7.0 * run["position"])
        rows.append(
            f"R{run['position']:03d},{run['run_id']},{run['level']:g},{z:.5f},degC,S1"
        )
    return "\n".join(rows) + "\n"

campaign = ExperimentCampaign(
    "bench", objective={"target_u": 0.25}, seed=2026,
    budget=CampaignBudget(cost=0.1), unit="degC", reference_unit="degC",
    synthetic=True,
)
feasibility = campaign.assess_feasibility(
    sigma=1.0, shared_u=0.2, targets=(0.25, 0.20)
)
feasibility["targets"][0]["n"]  # 45
campaign.register_protocol(approved_by="supervisor", description="bench calibration")
plan = campaign.issue_plan(
    (10, 20, 30, 40, 50), 3, validation_levels=(35,), validation_replicates=2,
    cost_per_run=0.002,
)
len(plan["runs"])                                       # 17
campaign.ledger().runs_performed                        # 0
schema = ("record_id", "run_id", "reference", "indication", "unit", "session")
ingested = campaign.ingest(bench_csv(plan), plan_id="P1", schema=schema)
ingested["n_complete"]  # 17
campaign.plan_status("P1") == "performed"               # True
campaign.review_quality(QCPolicy())["passed"]           # True
campaign.calibrate()["fit"]["slope"]                    # 1.01118
campaign.infer(indication=30.6, u_indication=0.3)["x"]  # 30.0363
validation = campaign.validate(limit=2.0, u_indication=0.4)
validation["checks"][0]["passed"]  # True
campaign.state.name                                     # 'VALIDATION_EVALUATED'
held = [r["run_id"] for r in plan["runs"] if r["role"] == "validation"]
moved = campaign.reclassify(held, to="calibration", reason="too few levels")
moved["new_validation_requested"]  # True
campaign.state.name                                     # 'QC_REVIEWED'
resumed = ExperimentCampaign.from_json(campaign.to_json())
resumed.head_sha256 == campaign.head_sha256             # True
```

The reference calibration laboratory (`examples/measurement_reference_calibration_lab.py`)
runs one synthetic thermistor calibration through every stage, with a
randomized plan, held-out levels (one outside the calibrated range, which
carries an extrapolation warning), a saturated indication, an expired
reference certificate, and the ranking of ten repeats against one independent
calibration plus two repeats (net value 0.167831 against 0.178972: repeats
cannot reduce the reference offset they share).

## 30. Thermal correlation and IMU attitude laboratories

Two laboratories (`examples/thermal_correlation_measurement_lab.py` and
`examples/imu_attitude_measurement_lab.py`) follow a measurement from the
sensor to a prediction and ask at each step whether the numbers can be
trusted. Both are synthetic.

In the thermal laboratory a two-node network (box and panel, a sink at a known
temperature) is heated by a power step and read by two thermocouples with a
first-order lag, an offset per channel, a cold-junction reference error shared
by every channel of a session, white noise and an irregular schedule. The
source graph keeps the shared reference as one latent error. Ignoring the lag
biases the box-to-panel conductance by 11 percent (1.78 W/K against 2.00),
and the bias is far outside its claimed band; treating the shared reference,
offsets and heater error as independent errors of each reading claims a
standard uncertainty three times too small for the panel conductance. Steady
box readings alone cannot separate two conductances in series (the
information matrix is singular); readings of both nodes in a transient, or an
independent calibration of the panel link, can. A held-out pulse is predicted
inside its bands at the stated rate, the flight temperature carries the
delta-method uncertainty of the correlated parameters, and the integration
error of the library backward Euler transient is reported apart from it.

In the IMU laboratory a quantized gyro record (turn-on bias, white rate noise,
a rate random walk) is characterized by its overlapping Allan deviation with
chi-square intervals and the lag-1 noise identification, after the estimators
have been checked on the SP 1065 test suites. The tilt of an accelerometer has
the first-order uncertainty `sigma / g` for pitch and `sigma / (g cos pitch)`
for roll; a scale error common to the three axes cancels from the tilt, while
independent scale errors do not. A two-state filter with the fitted noise
densities passes the NEES check on independent held-out trajectories; a model
with white rate noise only, calibrated at the shortest averaging time,
underestimates the angle drift after 600 s by a factor of 28 and fails it.
The formulas are recorded as [EQ-MEAS-LAB-101] to [EQ-MEAS-LAB-105]. The
two thermocouples below share one reference, so their mean is no better
than 0.31 K; treated as independent they would claim 0.23 K. The last four
lines are the Allan deviation of the two-noise model at 102.4 s, the
white-only value at the same time, the 600 s angle standard deviation and
the steady-state attitude knowledge of the filter.

```python
import math
from uncertis.engineering.aerospace import (
    GyroStarTrackerModel,
    allan_model_variance,
    steady_state_attitude_closed_form,
)
from uncertis.measurement import (
    gls_fusion_from_source_graph,
    heater_step_response,
    stability_suite,
    tilt_uncertainty,
)
from uncertis.uq import (
    EvaluationType,
    MeasurementSource,
    SourceGraph,
    SourceObservation,
    SourceScope,
)

lag = heater_step_response(10.0, 50.0, 5.0, 500.0, 10.0)
lag.lag  # 0.59662
nbs = [892.0, 809.0, 823.0, 798.0, 671.0, 644.0, 883.0, 903.0, 677.0]
stability_suite(nbs, 1.0, 2)["OADEV"]  # 85.9529
sources = (
    MeasurementSource("noise", 0.05, EvaluationType.TYPE_A, SourceScope.OBSERVATION),
    MeasurementSource("offset", 0.10, EvaluationType.TYPE_B, SourceScope.CHANNEL),
    MeasurementSource("reference", 0.30, EvaluationType.TYPE_B, SourceScope.REFERENCE),
)
readings = [
    SourceObservation(
        f"T{k}",
        {"noise": 1.0, "offset": 1.0, "reference": 1.0},
        {"channel": f"T{k}", "reference": "block"},
    )
    for k in (1, 2)
]
graph = SourceGraph(sources, readings)
fused = gls_fusion_from_source_graph(graph, [20.1, 19.9])
math.sqrt(fused.covariance[0][0])  # 0.310242
math.sqrt(fused.diagonal_claimed_covariance[0][0])  # 0.226385
tilt_uncertainty(math.radians(80.0), 0.01).u_roll  # 0.00587231
math.sqrt(allan_model_variance(1e-4, 8e-6, 0.1, 1024))  # 4.77723e-05
1e-4 / math.sqrt(102.4)  # 9.88212e-06
math.sqrt(1e-8 * 600.0 + 8e-6**2 * 600.0**3 / 3.0)  # 0.0679264
model = GyroStarTrackerModel(1e-4, 8e-6, 0.01 / 9.80665, 1.0)
steady_state_attitude_closed_form(model).attitude_std_filtered  # 0.000391015
```

## 31. Bayesian Type A evaluation and the value of information

The GUM evaluates the mean of `n` readings with `s / sqrt(n)`. JCGM 101
clause 6.4.9 treats the same readings as a scaled and shifted `t` law with
`n - 1` degrees of freedom, whose standard deviation is larger by
`sqrt((n - 1) / (n - 3))` and does not exist for `n <= 3`.
`uncertis.uq.bayesian_type_a` names the evaluation (the reference prior
`p(mu, sigma) ~ 1 / sigma`), returns both numbers and their ratio, and holds
`None` where the variance does not exist. The credible interval of the
reference posterior is the GUM interval `mean +- t u`; only the number called
standard uncertainty differs. `normal_inverse_gamma_prior` and
`bayesian_type_a(readings, prior)` bring in prior knowledge by a conjugate
update, which can give a finite variance for three readings.
`type_a_comparison_table` lists the ratio for small `n`. The formulas are
recorded as [EQ-MEAS-GUM-020] to [EQ-MEAS-GUM-022].

The same package family also values the next measurement beyond the normal
closed form. For a choice between accepting (worth `u(theta)`) and rejecting
(worth zero), EVPI is the gain from knowing `theta` exactly and EVSI the gain
from a proposed observation. `normal_prior_value_of_information` takes any
accept value under a normal prior; `lognormal_value_of_information` is a
positive measurand measured on the log scale; `beta_binomial_value_of_information`
is a defect rate with a binomial sample, by exact enumeration of the outcomes.
`beta_binomial_optimal_sample_size` and `lognormal_optimal_sample_size`
maximize EVSI minus cost over the sample size and flag a best size at the
search limit. The result holds only under the stated prior, value and cost.
The formulas are recorded as [EQ-MEAS-VOI-003] to [EQ-MEAS-VOI-006].

```python
from uncertis.engineering.risk import (
    beta_binomial_optimal_sample_size,
    beta_binomial_value_of_information,
    lognormal_value_of_information,
    normal_prior_value_of_information,
)
from uncertis.uq import (
    bayesian_type_a,
    credible_interval,
    normal_inverse_gamma_prior,
    type_a_comparison_table,
)

readings = [10.03, 9.98, 10.05, 10.01, 9.96]
typea = bayesian_type_a(readings)
typea.u_gum  # 0.0163095
typea.u_bayes  # 0.0230651
typea.ratio  # 1.41421
credible_interval(typea.posterior, 0.95)[1]  # 10.0513
bayesian_type_a(readings[:3]).u_bayes  # None
prior = normal_inverse_gamma_prior(10.0, 2.0, 0.05, 4.0)
bayesian_type_a(readings[:3], prior).u_bayes  # 0.0228736
rows = {row.n: row for row in type_a_comparison_table()}
rows[4].ratio  # 1.73205
rows[10].ratio  # 1.13389
rows[5].coverage_factor  # 1.96324
voi = normal_prior_value_of_information(0.3, 1.0, 0.5, lambda q: q)
voi.evpi  # 0.266761
voi.evsi  # 0.197478
lognormal = lognormal_value_of_information(0.0, 0.25, 0.1, 1.2)
lognormal.evpi  # 0.198351
lognormal.evsi  # 0.163552
defects = beta_binomial_value_of_information(2.0, 18.0, 20, break_even=0.15)
defects.evpi  # 0.0107159
defects.evsi  # 0.00504901
search = beta_binomial_optimal_sample_size(
    2.0, 18.0, max_n=100, cost_per_unit=0.00005, break_even=0.15
)
search.best_n  # 44
search.best_net_value  # 0.00519477
```

## 32. Model discrimination and tests of quantitative structure (experimental)

Two research directions are implemented as experimental, with no novelty
claim: the criteria are the textbook T-optimality and expected
Kullback-Leibler (KL) criteria, evaluated on the predictive law of the
readings, and the structure checks are direct counts of conditions from the
representational theory of measurement.

To discriminate two linear-Gaussian models the readings are described by
their predictive laws `N(F m, F S F' + R + tau^2 1 1')`, where `tau` is an
offset shared by every reading and by both models. The expected KL
divergence between the two laws is the expected log-likelihood ratio when
one model is true. For known parameters the T criterion, the weighted
least-squares distance from the true mean function to the best rival, is
known in closed form: a line against `x^2` on `{-1, 0, 1}` fits `(2/3, 0)`
and has `T = 2/9`. A shared offset caps what repeats can do: two models that
differ by a constant `delta` have the divergence
`n delta^2 / (2 (s^2 + n tau^2))`, which saturates at `delta^2 / (2 tau^2)`,
and the preferred design changes with `tau`. A uniform quantizer never adds
information and a single wide code discriminates nothing. With equal
covariances the probability of selecting the true model under equal priors is
`Phi(d / 2)`; otherwise `simulate_correct_selection` estimates it with its
Monte Carlo standard error. The criterion scores discrimination only, not the
precision of either model's parameters. The formulas are recorded as
[EQ-MEAS-DISC-001] to [EQ-MEAS-DISC-005].

A two-factor table of ordinal responses is compatible with an additive
representation only if the order of the rows does not depend on the column
(independence), and double cancellation holds: `y[a][q] >= y[b][p]` and
`y[b][r] >= y[c][q]` imply `y[a][r] >= y[c][p]`, with the Thomsen condition
as its equality form. The counts are exhaustive over distinct level triples.
Real tables carry noise, so `assess_additivity` compares the observed counts
with those produced by an additive table under a declared Gaussian noise
model. A pass is evidence, not proof, of interval structure, and the result
depends on the declared noise. The formulas are recorded as [EQ-MEAS-QS-001]
to [EQ-MEAS-QS-004].

```python
from uncertis.measurement.design import (
    DiscriminationModel,
    best_discriminating_design,
    constant_shift_divergence,
    discrimination_score,
    gaussian_selection_probability,
    quantized_discrimination,
    simulate_correct_selection,
    t_criterion,
)
from uncertis.measurement import (
    assess_additivity,
    conjoint_report,
    independence_count,
    simulate_additive_violations,
)

quadratic = DiscriminationModel("quadratic", lambda x: (x * x,), (1.0,), ((0.0,),))
slope = DiscriminationModel("slope", lambda x: (x,), (1.0,), ((0.0,),))
t = t_criterion(lambda x: x * x, lambda x: (1.0, x), [-1, 0, 1], 1.0)
t.value  # 0.222222
t.parameters[0]  # 0.666667
gap = discrimination_score(quadratic, slope, [-1.0, 0.5], 1.0)
gap.kl_ab  # 2.03125
grid = [-1.0, -0.5, 0.0, 0.5, 1.0]
plain = best_discriminating_design(quadratic, slope, grid, 2, 1.0, criterion="ab")
plain.points  # (-1.0, -1.0)
offset = best_discriminating_design(
    quadratic, slope, grid, 2, 1.0, shared_offset_sd=3.0, criterion="ab"
)
offset.points  # (-1.0, 0.5)
constant_shift_divergence(1.0, 4, 1.0, 0.0)  # 2.0
constant_shift_divergence(1.0, 4, 1.0, 1.0)  # 0.4
constant_shift_divergence(1.0, 10**6, 1.0, 1.0)  # 0.5
gaussian_selection_probability((0.0,), (1.0,), ((1.0,),))  # 0.691462
shifted = DiscriminationModel("shifted", lambda x: (1.0,), (1.0,), ((0.0,),))
origin = DiscriminationModel("origin", lambda x: (1.0,), (0.0,), ((0.0,),))
selection = simulate_correct_selection(
    origin, shifted, [0.0] * 4, 1.0, shared_offset_sd=1.0, seed=7
)
selection.probability  # 0.6745
quantized_discrimination(0.0, 1.0, 1.0, 2.0).retained_fraction  # 0.750917
quantized_discrimination(0.0, 1.0, 1.0, 1.0).quantized_correct_selection  # 0.691462
table = [[0, 2, 3], [2, 4, 6], [4, 6, 8]]
conjoint_report(table).double_cancellation.n_violations  # 1
conjoint_report(table).thomsen.n_violations  # 2
independence_count([[1, 1, 5], [2, 2, 2]]).row_reversals  # 2
noise_only = simulate_additive_violations(
    (0.0, 0.5), (0.0, 1.0), 1.0, n_replications=4000, seed=1
)
noise_only.mean_reversals  # 0.81725
assess_additivity(table, 0.3, n_replications=300, seed=1).p_double_cancellation  # 0.119601
```

## 34. Errors in both variables, several channels and a calibrated chain

When the reference values carry uncertainty too, `orthogonal_distance_regression`
fits any model `y = f(x, beta)` (`polynomial_model(d)` or a `RegressionModel`
with optional exact derivatives) by minimising the joint Mahalanobis distance
over the coefficients and the latent reference values. Give `u_x`, `u_y` and a
correlation per point, or a 2 by 2 covariance per point; a point with `u_x = 0`
keeps its reference value, so exact references are the limiting case. The
coefficient covariance comes from the reduced normal equations (the latent
values are eliminated), in two named conventions: `covariance` takes the stated
uncertainties as known (the York convention) and `scaled_covariance` multiplies
it by `S / (n - p)` (the convention printed by Cantrell). For a straight line
the fit is the York line. The formulas are recorded as
[EQ-MEAS-CAL-019] to [EQ-MEAS-CAL-023].

Several instruments calibrated against the same standards belong in one fit:
`multichannel_line_fit` takes one reference covariance (diagonal, dense, or
singular for a shared offset), per-channel readings with `None` for a missing
one, and returns every channel's slope and intercept with the joint covariance.
The shared standards correlate the channels' coefficients even when the readings
are independent. `multichannel_inverse_prediction` inverts one channel;
`joint_inverse_prediction` inverts several at once and keeps the covariance of
the predictions that the standards create. Below, `joint.block("ch1", "ch2")`
is the cross-covariance block of the two channels' coefficients.

`calibrate_chain_response` fits the response stage of a `MeasurementChain` from
reference data and returns a new chain whose response uses the fitted
coefficients; the coefficient covariance is recorded on the stage, so downstream
design does not add the specification uncertainty to it a second time. The
original chain is not changed. The exact simultaneous interval of Lieberman,
Miller and Hamilton is not implemented (the roadmap states its property, not its
formula); use `calibration_inverse_interval` with `multiple_use`.

```python
from uncertis.measurement import (
    AffineResponse,
    MeasurementChain,
    NoiseStage,
    ResponseStage,
    WhiteNoise,
    calibrate_chain_response,
    joint_inverse_prediction,
    multichannel_line_fit,
    orthogonal_distance_regression,
    polynomial_model,
    york_line,
)

x = [0.0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4]
y = [5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5]
u_x = [
    1000.0**-0.5,
    1000.0**-0.5,
    500.0**-0.5,
    800.0**-0.5,
    200.0**-0.5,
    80.0**-0.5,
    60.0**-0.5,
    20.0**-0.5,
    1.8**-0.5,
    1.0,
]
u_y = [
    1.0,
    1.8**-0.5,
    0.5,
    8.0**-0.5,
    20.0**-0.5,
    20.0**-0.5,
    70.0**-0.5,
    70.0**-0.5,
    0.1,
    500.0**-0.5,
]
fit = orthogonal_distance_regression(
    polynomial_model(1), x, y, [0.0, 0.0], u_x=u_x, u_y=u_y
)
ref = york_line(x, y, u_x, u_y)
fit.beta[1]  # -0.480533
ref.slope  # -0.480533
fit.u_beta[1]  # 0.057985
fit.objective  # 11.8664
fit.reduced_chi_square  # 1.48329
fit.scaled_covariance[1][1] ** 0.5  # 0.0706203

ref_x = [float(v) for v in range(8)]
ch1 = [1.02 + 2.0 * v + 0.03 * (-1) ** v for v in range(8)]
ch2 = [-0.5 + 0.7 * v + 0.02 * (-1) ** (v // 2) for v in range(8)]
joint = multichannel_line_fit(
    ref_x, [ch1, ch2], [0.05, 0.04], reference_covariance=[[0.09] * 8] * 8
)
joint.slopes[0]  # 1.99714
joint.block("ch1", "ch2")[1][1]  # 0.125135
pred = joint_inverse_prediction(joint, {"ch1": (7.0, 0.05), "ch2": (3.0, 0.04)})
pred.x[0]  # 2.98927
pred.covariance[0][1]  # 0.09

chain = MeasurementChain(
    [ResponseStage(AffineResponse(1.0)), NoiseStage(WhiteNoise(0.01))]
)
cal = calibrate_chain_response(chain, ref_x, ch1, [0.1] * 8, [0.05] * 8)
cal.coefficients[1]  # 1.99722
cal.chain.predict_latent([2.5])[0]  # 6.02278
```

## 35. Unbalanced gauge studies, control charts, varying-truth agreement and noninferiority

`uncertis.measurement.quality_control.unbalanced_studies` extends the gauge study, the agreement
analysis and the interpretation checks. `unbalanced_gauge_study` fits the
crossed part x operator model with unequal replicates or missing cells by
REML, through the library's mixed-model code. A component that the moment
estimator would make negative is set to zero by REML and listed in
`boundary`; the study with a missing reading below still has its interaction
at zero. Each component has a Satterthwaite-type interval: the degrees of
freedom `2 e^2 / Var(e)` come from the inverse REML information, then a
scaled chi-square gives the limits. A component at the boundary has no upper
limit, and the interval of the gauge variance is optimistic in a simulation
(see the pitfalls). In a balanced study without a negative moment estimate
the REML components equal the ANOVA components of `crossed_gauge_study`, and
the result says so. The formulas are recorded as [EQ-MEAS-MSA-006] to
[EQ-MEAS-MSA-010].

`chart_constants` computes `c4` from the gamma function and `d2` and `d3` by
numerical integration of the range of normal values; no table is stored.
`xbar_r_chart`, `xbar_s_chart` and `individuals_chart` return the plotted
points, centers, limits and the indices outside them, with limits estimated
from the same data (Phase I). `western_electric_signals` applies four run
rules in units of the standard error; the run length of the last rule is a
parameter because conventions differ.

`repeated_agreement_varying_truth` is the sibling of `repeated_bland_altman`
for pairs whose true value changes from pair to pair within an individual:
the variance of one paired difference is the between-individual plus the
within-individual variance of the differences, and the bias interval is built
on individual means. `noninferiority_test` is the lower half of TOST with a
predeclared margin, a one-sided bound and the two-sided p-value kept only for
contrast; `random_effects_meta` reports `tau^2`, `I^2` and the prediction
interval beside the pooled value, with the estimator named. These two are
recorded as [EQ-MEAS-INT-007] and [EQ-MEAS-INT-008].

```python
from uncertis.measurement import (
    chart_constants,
    individuals_chart,
    noninferiority_test,
    random_effects_meta,
    repeated_agreement_varying_truth,
    unbalanced_gauge_study,
    western_electric_signals,
    xbar_r_chart,
)

grr = [
    [[10.1, 10.3], [10.4, 10.2], [10.0, 10.1]],
    [[12.2, 12.0], [12.5, 12.6], [12.1, 12.2]],
    [[9.4, 9.6], [9.9, 9.8], [9.5, 9.3]],
    [[11.0, 11.2], [11.4, 11.3], [10.9, 11.1]],
    [[13.1, 12.9], [13.4, 13.3], [13.0, 13.2]],
]
parts = [i for i in range(5) for _ in range(6)]
operators = [j for _ in range(5) for j in range(3) for _ in range(2)]
readings = [v for part in grr for cell in part for v in cell]
study = unbalanced_gauge_study(parts[:-1], operators[:-1], readings[:-1])
study.components["part"]  # 2.10469
study.components["interaction"]  # 0.0
study.boundary  # ('interaction',)
study.intervals["repeatability"].dof  # 22.0
study.intervals["part"].lower  # 0.754927
study.intervals["part"].upper  # 17.4344
c = chart_constants(5)
c.c4  # 0.939986
c.d2  # 2.32593
c.d3  # 0.864082
c.a2  # 0.576819
c.range_upper  # 2.1145
subgroups = [[10.0 + 0.1 * ((i * j) % 5) for j in range(1, 6)] for i in range(1, 11)]
chart = xbar_r_chart(subgroups)
chart.sigma_hat  # 0.137579
chart.location.ucl  # 10.3446
chart.dispersion.ucl  # 0.67664
individuals_chart([5.1, 4.9, 5.0, 5.3, 4.8, 5.0, 5.2, 4.9]).location.ucl  # 5.70866
western_electric_signals([0.5, 1.2, 2.4, 0.1, 2.6], 0.0, 1.0, rules=(2,))[0].index  # 4
pairs = [
    [(10.2, 10.0), (12.5, 12.0)],
    [(20.9, 20.0), (21.5, 20.2), (19.8, 19.0)],
    [(15.1, 15.0), (14.4, 14.0)],
    [(18.3, 17.5), (18.7, 17.8), (22.0, 21.1), (20.4, 19.6)],
]
agreement = repeated_agreement_varying_truth(pairs)
agreement.bias  # 0.6125
agreement.difference_variance  # 0.147565
agreement.limits[1]  # 1.36542
test = noninferiority_test(0.1, 0.3, 0.5)
test.bound  # -0.393456
test.p_value  # 0.0227501
test.noninferior  # True
test.p_two_sided  # 0.738883
meta = random_effects_meta(
    [10.12, 10.31, 9.95, 10.48, 10.05, 10.62], [0.05, 0.08, 0.06, 0.10, 0.05, 0.09]
)
meta.tau2  # 0.0456883
meta.i2  # 0.91317
meta.prediction_interval[1]  # 10.8898
```

## 36. Futility, confidence sequences, dropout and the value of a retest

A group-sequential plan that can only stop for efficacy wastes the information
of a study that is going nowhere. `futility_boundaries` adds a futility
boundary whose type II error is spent by a beta-spending function, next to the
alpha-spending efficacy boundary, for one- or two-sided designs. A
**non-binding** design computes the efficacy boundary as if futility did not
exist, so the type I error is the nominal one whether or not the futility
boundary is obeyed; a **binding** design lets the futility stop enter the null
integral, which gives a smaller final efficacy boundary and a type I error that
is exact only if the futility boundary is obeyed (the example below reaches
0.0280 when it is ignored). The power, the type I error and the expected
information come from the same recursive integration as
`alpha_spending_boundaries`, and with `sides=2` and no futility look the
efficacy boundaries are exactly those. The drift needed for the requested power
is solved; its square over the fixed-sample value is the information inflation.

`normal_mixture_confidence_sequence` gives intervals for a mean with known
standard deviation that cover at every sample size at once, so they may be read
after every observation and the study stopped when they look good; the mixing
count is declared before the data, either directly or through the sample size
at which the interval should be tightest (`tune_prior_count`). The exact
probability that the sequence ever misses up to a horizon is
`confidence_sequence_horizon_miscoverage`; for a horizon of 30 it is 0.0122
at level 0.05, where reading a fixed 1.96 interval at every look misses 0.28 of
the time. `anova_power_with_dropout` and `cluster_power_with_dropout` average
the power of the balanced designs over the binomial number of retained units
and report the expected information; losing 20 % of the units at random takes
the example ANOVA from 0.458 to 0.363. The plug-in power at the expected
retained count is a little higher, which is why the average is the quantity to
plan with. Dropout is assumed unrelated to the outcome. The formulas are recorded as
[EQ-MEAS-PLAN-012] to [EQ-MEAS-PLAN-014].

On the decision side, `regression_partial_evpi` estimates the value of
learning one parameter exactly from a single sample of parameters and net
benefits, by regressing each decision's net benefit on that parameter; it
reports the polynomial degree chosen by leave-one-out cross-validation and a
bootstrap standard error, which does not include the bias of a degree that is
too low. Nested Monte Carlo EVSI is biased upward because the maximum is taken
of a noisy inner mean; `nested_evsi_expectation` gives the expected value of
that estimator and of a policy-evaluation estimator (biased downward) for a
normal prior, and `nested_evsi_bias_study` shows both biases shrink like one
over the inner sample size. `three_action_regions` adds a retest at a cost to
accept and reject against a specification limit: it gives the expected loss of
each action and the interval of the posterior mean in which retesting is
optimal, which disappears when the retest costs more than it can save. The formulas are
recorded as [EQ-MEAS-VOI-007] to [EQ-MEAS-VOI-009]. In the example below
the exact partial EVPI is 0.266761, and the regression estimate is within
its standard error of it.

```python
import random

from uncertis.measurement.design import (
    anova_power_with_dropout,
    confidence_sequence_horizon_miscoverage,
    futility_boundaries,
    normal_mixture_confidence_sequence,
    tune_prior_count,
)
from uncertis.engineering.risk import (
    ThreeActionSpec,
    nested_evsi_expectation,
    regression_partial_evpi,
    three_action_decision,
    three_action_regions,
)

looks = [0.2, 0.4, 0.6, 0.8, 1.0]
soft = futility_boundaries(looks, alpha=0.025, power=0.9, sides=1)
hard = futility_boundaries(looks, alpha=0.025, power=0.9, sides=1, binding=True)
soft.drift  # 3.39875
soft.efficacy_boundaries[0]  # 4.87688
soft.futility_boundaries[0]  # -1.97725
soft.type_i_error  # 0.022422
soft.type_i_error_ignoring_futility  # 0.025
soft.alternative.expected_information_fraction  # 0.703124
hard.type_i_error_ignoring_futility  # 0.0280387
hard.inflation_factor  # 1.06335

m = tune_prior_count(30, 0.05)
m  # 3.6532
confidence_sequence_horizon_miscoverage(30, alpha=0.05, prior_count=m)  # 0.0121771
cs = normal_mixture_confidence_sequence(
    [0.2, -0.1, 0.4, 0.0, 0.3, 0.1], 1.0, target_n=30
)
cs.upper[-1] - cs.lower[-1]  # 2.73286

lost = anova_power_with_dropout([0.0, 0.5, 1.0], 10, 1.0, 0.2)
lost.planned_power  # 0.457992
lost.expected_power  # 0.362764
lost.expected_information_fraction  # 0.793103

rng = random.Random(1)
phi = [rng.gauss(0.3, 1.0) for _ in range(1500)]
psi = [rng.gauss(0.0, 1.0) for _ in range(1500)]
net = [[a + b for a, b in zip(phi, psi, strict=True)], [0.0] * 1500]
partial = regression_partial_evpi(phi, net, bootstrap=100, seed=3)
partial.evpi  # 0.289398
partial.standard_error  # 0.0185324

nested = nested_evsi_expectation(0.3, 1.0, 0.5, 4)
nested.evsi  # 0.197478
nested.expected_upper  # 0.216019
nested.expected_policy  # 0.179866

spec = ThreeActionSpec(10.0, 10.0, 2.0, 0.05, 0.1)
band = three_action_regions(0.3, spec)
band.regions[1].lower  # 9.4158
band.regions[1].upper  # 10.1116
three_action_decision(10.0, 0.3, spec).retest_information_value  # 0.147439
```

## 37. Slepian tapers, deviation intervals and smoothing

Two gaps of the earlier spectral and fusion work are closed. The multitaper
density of section 24 used sine tapers; `slepian_tapers` now returns the
discrete prolate spheroidal (Slepian) sequences of a record length `N` and a
time-half-bandwidth product `NW`, with half bandwidth `W = NW / N` cycles per
sample. They are the eigenvectors of a symmetric tridiagonal matrix that
commutes with the band-limiting matrix, found by bisection and inverse
iteration, and each carries its concentration `lambda`, the fraction of its
energy inside `|f| <= W`. The first `floor(2 NW) - 1` tapers have
concentrations close to one; the last of them is visibly lower, which is why
that count is the default. `slepian_multitaper_psd` averages the tapered
periodograms with equal or eigenvalue weights, in quantity squared per hertz,
with resolution `2 W fs` and a degrees-of-freedom label that is not a proof
(tapered spectra are only approximately independent). The formulas are recorded
as [EQ-MEAS-SIG-018] to [EQ-MEAS-SIG-020].

`deviation_interval` gives the modified, Hadamard and total deviations a
chi-square interval. The variance of each estimator is an exact quadratic form
`y' Q y` of the frequency data, so the degrees of freedom are matched to its
mean and variance for Gaussian data with a stated covariance (white frequency
noise unless a covariance is passed). These are not the formulae of NIST
SP 1065 for these estimators and not Greenhall's algorithm; neither is in the
repository. The cost is `O(n^2)` evaluations, limited to 250 data; a degrees of
freedom value from another source can be supplied with `edf=`.

`rts_smoother` runs the Rauch-Tung-Striebel backward pass on the output of
`linear_kalman_filter` and also smooths the initial state; `batch_gls_smoother`
solves the same Gaussian problem in one dense information matrix and agrees to
rounding. `async_fusion` fuses sensors that report at their own irregular
times: between two arrival times the state is propagated with the exact
discretization (`constant_velocity_discretization`,
`first_order_discretization`), each measurement updates in turn with its own
`H` and `R`, and the smoother then uses the same time-varying transitions. A
sensor that is silent at a time simply does not update. The formulas are recorded
as [EQ-MEAS-FUS-011] to [EQ-MEAS-FUS-014].

```python
from uncertis.measurement import (
    SensorMeasurement,
    async_fusion,
    constant_velocity_discretization,
    deviation_edf,
    deviation_interval,
    linear_kalman_filter,
    rts_smoother,
    slepian_multitaper_psd,
    slepian_tapers,
)

basis = slepian_tapers(64, 4.0)
len(basis.tapers)  # 7
basis.eigenvalues[0]  # 0.999999999746
basis.eigenvalues[6]  # 0.937469
record = [0.3 * (i % 7 - 3) for i in range(128)]
psd = slepian_multitaper_psd(record, 100.0, nw=4.0)
psd.resolution_hz  # 6.25
psd.dof  # 14.0

nbs = (892.0, 809.0, 823.0, 798.0, 671.0, 644.0, 883.0, 903.0, 677.0)
band = deviation_interval(nbs, 1.0, 2, "mvar")
band.deviation  # 74.7885
band.edf  # 3.16456
band.lower  # 57.1273
band.upper  # 138.359
deviation_edf(3, 1, "avar")  # 1.6

one = ((1.0,),)
run = linear_kalman_filter(one, one, one, one, (0.0,), one, [(2.0,)])
smooth = rts_smoother(one, run, (0.0,), one)
smooth.means[0][0]  # 0.666667
smooth.covariances[0][0][0]  # 0.666667

pos = SensorMeasurement(1.0, "pos", (1.2,), ((1.0, 0.0),), ((0.04,),))
vel = SensorMeasurement(1.7, "vel", (0.9,), ((0.0, 1.0),), ((0.01,),))
late = SensorMeasurement(2.5, "pos", (2.6,), ((1.0, 0.0),), ((0.04,),))
fused = async_fusion(
    [late, pos, vel],
    lambda dt: constant_velocity_discretization(dt, 0.1),
    0.0,
    (0.0, 1.0),
    ((1.0, 0.0), (0.0, 1.0)),
)
fused.times  # (0.0, 1.0, 1.7, 2.5)
fused.filtered_means[-1][0]  # 2.58523
fused.smoothed_means[0][1]  # 0.955742
```

## 38. MNAR sensitivity and multi-parent calibration chains

Whether missing values are missing at random cannot be decided from the data,
so a mean computed from incomplete data should come with a statement of how
far the assumption can be wrong before the conclusion changes.
`delta_analysis` imputes the missing values (here with the reference normal
imputer, which is a MAR model), shifts every imputed value by `delta` in the
unit of the data, re-estimates the mean in each completed data set and pools
with Rubin's rules. The pooled mean moves by exactly `delta k / n` for `k`
missing values of `n`, while the pooled variance also reflects the changed
spread. `tipping_point` searches outward from zero for the `delta` at which a
declared conclusion (one- or two-sided, with a stated null value and level)
stops holding. A tipping point of -0.38 for a mean near 10.15 says the claim
`mu > 9.9` survives only if the missing values are on average less than 0.38
below what the MAR model gives; whether that is plausible is a judgement about
the measurement process, not a result of the data. The formulas are recorded as
[EQ-MEAS-QC-013] and [EQ-MEAS-QC-014].

A calibration can derive from several parents that themselves share ancestors.
`TraceabilityDag` propagates the uncertainty through the total sensitivity of
a node to every ancestor, summed over all paths, so a shared standard counts
once with the coherent sum of its path sensitivities. In the example the
standard `S` is shared by `P1` and `P2` (correlation 0.14), and `X` takes half
of each; ignoring the sharing gives 0.0218 instead of 0.0229. Cycles, missing
parents and unit changes are refused. The DAG propagation and the
censored drift likelihood are recorded as [EQ-MEAS-TRC-004] and
[EQ-MEAS-TRC-005].

A drift rate estimated from an inspection history must keep the entries that
were only found to be out of tolerance. `fit_linear_drift` takes each entry as
an exact deviation or an interval (`[L, inf)` for an out-of-tolerance entry)
and maximizes the likelihood of a linear drift with normal errors; dropping
the interval entries biases the rate down. Check `converged`, and refuse to
interpret a fit from a history with two or fewer exact entries.

```python
from uncertis.measurement import (
    DagNode,
    DriftObservation,
    MeanConclusion,
    ParentLink,
    TraceabilityDag,
    delta_analysis,
    fit_linear_drift,
    normal_imputations,
    tipping_point,
)

observed = [10.2, 9.8, 10.5, 10.1, 9.9, 10.4, 10.0, 10.3, 9.7, 10.6, 10.2, 10.1]
imputations = normal_imputations(observed, 4, 40, 7)
claim = MeanConclusion(9.9, 0.05, "greater")
mar = delta_analysis(observed, imputations, 0.0, claim)
tip = tipping_point(observed, imputations, claim)
shifted = delta_analysis(observed, imputations, -0.5, claim)
mar.pooled.estimate  # 10.1517
mar.lower  # 10.0118
mar.pooled.missing_information  # 0.226122
mar.concludes  # True
tip.delta  # -0.376574
shifted.pooled.estimate  # 10.0267
shifted.concludes  # False

dag = TraceabilityDag(
    [
        DagNode("S", 0.01, "K"),
        DagNode("P1", 0.02, "K", (ParentLink("S"),)),
        DagNode("P2", 0.03, "K", (ParentLink("S"),)),
        DagNode("X", 0.01, "K", (ParentLink("P1", 0.5), ParentLink("P2", 0.5))),
    ]
)
dag.correlation("P1", "P2")  # 0.141421
dag.standard_uncertainty("X")  # 0.0229129
dag.independent_parents_variance("X") ** 0.5  # 0.0217945

history = [
    DriftObservation.exact(t, d)
    for t, d in [
        (1.0, 0.05),
        (2.0, 0.08),
        (3.0, 0.07),
        (4.0, 0.15),
        (5.0, 0.16),
        (6.0, 0.19),
        (7.0, 0.24),
        (8.0, 0.25),
    ]
]
history += [
    DriftObservation.out_of_tolerance(9.0, 0.3),
    DriftObservation.out_of_tolerance(10.0, 0.3),
]
fit = fit_linear_drift(history)
kept_only = fit_linear_drift([o for o in history if not o.censored])
fit.slope  # 0.0323483
kept_only.slope  # 0.0305952
fit.n_censored  # 2
fit.out_of_tolerance_probability(9.0, 0.3, parameter_uncertainty=False)  # 0.40717
```

## 39. Gain estimators, goal-oriented design and changeover costs

A measurement-aware design can be scored with the sampling estimators of the
expected information gain, not only with the closed form of the linear
Gaussian case. `estimate_design_information_gain` turns the runs, their
condition-dependent noise and the shared offset into a model for the nested
Monte Carlo, contrastive or Laplace estimator. The joint gain treats the
offset as one more unknown and credits what is learned about it; the
physics-only gain marginalizes the offset by whitening the data with the
Cholesky factor of `R + s 1 1'`, which leaves the gain about the physical
parameters unchanged. Every estimate comes with its Monte Carlo standard
error, the declared direction of its bias (nested upward, contrastive
downward) and the closed form of the same objective, so a disagreement is
visible. The nested estimator is biased upward by an amount of order `1 / M`
in the inner size; `inner_budget_study` repeats it with common random numbers
and reports the bias against the closed form for each `M`. The formulas are recorded
as [EQ-MEAS-DES-012] to [EQ-MEAS-DES-017].

A design can also be chosen for what it says about one quantity. For a goal
`c' theta`, for example the prediction at an untested condition, the posterior
variance is `c' (S^-1 + F' C^-1 F)^-1 c`, with the offset marginalized, and
`goal_oriented_exchange_design` minimizes it over the candidate grid and
compares the result with the D-optimal exchange design. On a straight line
with ten runs and a prediction at 0.6 the D design splits the runs evenly and
the goal-oriented design puts nine of the ten runs at the prediction point
and the upper end; the variance of the goal falls by the factor 1.36 while the
D-efficiency falls to 0.57.

Changing a hard-to-change factor costs time. `ChangeoverCosts` adds a setup
cost, a cost per run and a cost per factor whose level changes between
consecutive runs; `best_run_order` finds the cheapest order of a set of runs
exactly, and `changeover_exchange_design` makes the run order part of the
design, maximizing `log det` minus a trade-off times the total cost under an
optional budget. The result states the order, the changes of each factor and
the total cost, and `enumerate_changeover_design` checks the exchange by
scoring every design on a small grid.

```python
from uncertis.measurement.design import (
    ChangeoverCosts,
    MeasurementAwareDesignProblem,
    changeover_exchange_design,
    enumerate_changeover_design,
    estimate_design_information_gain,
    exact_design_information_gain,
    goal_oriented_exchange_design,
    inner_budget_study,
)

constant = MeasurementAwareDesignProblem(((0.0,),), lambda x: (1.0,))
five = [(0.0,)] * 5
exact = exact_design_information_gain(constant, five, ((4.0,),), offset_variance=0.5)
exact.physics_only  # 0.952119
exact.joint  # 1.5785
exact.nuisance_credit  # 0.626381
nested = estimate_design_information_gain(
    constant, five, ((4.0,),), offset_variance=0.5, samples=300, inner=80, seed=11
)
nested.bias  # 'upward'
nested.value  # 1.07178
nested.standard_error  # 0.0677358
study = inner_budget_study(
    constant,
    five,
    ((4.0,),),
    [1, 4, 16, 64],
    offset_variance=0.5,
    outer=100,
    replications=12,
    seed=7,
)
[round(row.bias, 3) for row in study.rows]  # [4.836, 0.87, 0.184, 0.056]
grid = tuple((round(-1.0 + 0.2 * i, 10),) for i in range(11))
line = MeasurementAwareDesignProblem(grid, lambda x: (1.0, x[0]))
goal = goal_oriented_exchange_design(line, (1.0, 0.6), 10)
goal.d_design.counts  # (5, 5)
goal.d_variance * 10  # 1.36
goal.variance * 10  # 1
goal.variance_ratio  # 1.36
goal.same_design  # False
levels = tuple((a, b) for a in (-1.0, 0.0, 1.0) for b in (-1.0, 1.0))
factors = MeasurementAwareDesignProblem(levels, lambda x: (1.0, x[0], x[0] ** 2, x[1]))
costs = ChangeoverCosts((6.0, 1.0))
free = changeover_exchange_design(factors, 6, costs)
free.cost.total_cost  # 15
free.cost.changes  # (2, 3)
tight = changeover_exchange_design(factors, 6, costs, budget=14.0)
tight.cost.total_cost  # 14
tight.log_det - free.log_det  # -0.405465
tight.cost.changes  # (2, 2)
enumerate_changeover_design(factors, 6, costs, budget=14.0).score - tight.score  # 0
```

The first block reproduces the closed forms of FX-12-EIG-SHARED-OFFSET; the
nested estimate sits above the closed form, and the study shows the bias
falling roughly in proportion to the inverse inner size.

## 41. Observation records, provenance and run-level checks

Three plain records carry what an inverse problem, a design and a result
report must share. An `ObservationBatch` holds aligned identifiers, values
(`None` for a missing value, never zero), units, source identifiers, a
censoring mask, a dense covariance and provenance identifiers; restricting or
reordering it subsets every field and takes the principal submatrix of the
covariance, the marginal of the kept observations. `DesignCandidate` keeps
proposed factors apart from executed settings, and `ResultEvidence` stores the
method, assumptions, scope, status, evaluation counts, data hash and seed
lineage. Each has canonical JSON with a schema version and a SHA-256 digest,
and `from_json` refuses an unknown version. The record digest and the seed of a named
task are recorded as [EQ-MEAS-OBS-005] and [EQ-MEAS-OBS-006].

`SeedLineage` gives each named parallel task the seed
`derive_seed(root, stage, name)`, so a task's stream does not depend on
worker order, and `run_named_tasks` returns results in the order of the names.
`ProvenanceGraph` links data, transformation and result nodes; the digest of
a node includes the digests of its parents, so changing an input changes every
node downstream of it and no other. `check_run_leakage` reports a run that
appears in both the calibration and the validation set, and records without a
run identifier. `rubin_pool_vector` pools a vector estimand with the full
between and within covariance; the multivariate degrees of freedom of Li,
Raghunathan and Rubin are not implemented. `read_indications_csv` refuses
files above its `ResourceLimits`. The monitors' average run length assumes
independent data; `false_alarm_study` simulates AR(1) in-control data and
shows how much sooner a CUSUM signals when the data are autocorrelated. The
provenance digest, the leakage check, the vector pooling and the false-alarm
rate are recorded as [EQ-MEAS-QC-015] to [EQ-MEAS-QC-018].

```python
from uncertis.core import ObservationBatch, SeedLineage
from uncertis.measurement import (
    CusumMonitor,
    ExperimentRun,
    ProvenanceGraph,
    ProvenanceNode,
    check_run_leakage,
    cusum_arl,
    false_alarm_study,
    rubin_pool_vector,
)

batch = ObservationBatch(
    "b1",
    ("y1", "y2", "y3"),
    (1.0, None, 2.0),
    ("K", "K", "K"),
    covariance=((5.0, 4.0, 1.0), (4.0, 5.0, 2.0), (1.0, 2.0, 3.0)),
)
sub = batch.restrict(["y3", "y1"])
sub.covariance  # ((3.0, 1.0), (1.0, 5.0))
batch.restrict(["y2"]).values  # (None,)
ObservationBatch.from_json(batch.canonical_json()) == batch  # True
seeds = SeedLineage(2024, "bootstrap")
a = seeds.seed("chain-a")
a == SeedLineage(2024, "bootstrap").seed("chain-a")  # True
a == SeedLineage(2024, "bootstrap").seed("chain-b")  # False
run = ExperimentRun("r1", "c1", "u1", {"T": 300.0}, {"T": 300.4}, ("a", "b"))
graph = ProvenanceGraph().add(run.as_node("raw"))
graph = graph.add(ProvenanceNode("clean", "transformation", "", "drop", {}, ("raw",)))
graph = graph.add(ProvenanceNode("fit", "result", "sha256:fit", "", {}, ("clean",)))
graph.descendants("raw")  # ('clean', 'fit')
pooled = rubin_pool_vector([(1.0, 2.0), (3.0, 6.0)], [((1.0, 0.0), (0.0, 1.0))] * 2)
pooled.estimate  # (2.0, 4.0)
pooled.total  # ((4.0, 6.0), (6.0, 13.0))
pooled.average_relative_increase  # 7.5
report = check_run_leakage([("c1", "run1"), ("c2", "run2")], [("v1", "run2")])
report.shared_runs  # ('run2',)
report.clean  # False
arl = cusum_arl(0.5, 3.0, n_states=120)
arl  # 117.59
study = false_alarm_study(
    lambda: CusumMonitor(0.5, 3.0, two_sided=False),
    phi=0.5,
    horizon=1500,
    replications=1500,
    seed=7,
    independent_arl=arl,
)
study.restricted_mean_run_length  # 44.7073
study.restricted_mean_mcse  # 1.08221
study.arl_ratio  # 0.380198
```

The last three lines show the cost of ignoring dependence: with a lag-one
correlation of 0.5 the one-sided CUSUM signals after 44.7 observations on
average (Monte Carlo standard error 1.08), 38 % of the independent value 117.59.

## 42. Extended instrument chains and calibration through InverseStudy

The chain of section 22 gains five stages that plug into the same protocol.
`HeteroscedasticNoiseStage` has a standard deviation `a + b |x|` (or a
function) evaluated at the noise-free value, `OutlierMixtureNoiseStage` is
the contaminated normal `(1 - p) N(0, s^2) + p N(0, (k s)^2)` with closed
moments and a stable log density, and `CrossChannelNoiseStage` draws and
scores vector readings from a declared covariance through its Cholesky factor.
`TemperatureResponseStage` has a gain and an offset that are linear in a
declared temperature, and its `linearize` returns the derivative in the
quantity and in the temperature, so a temperature uncertainty enters the
budget. `HysteresisStage` is the play operator from a declared initial memory:
the same input reached upward and downward gives outputs one width apart. The
noise stages are recorded as [EQ-MEAS-NOISE-007] to [EQ-MEAS-NOISE-009] and the
temperature, hysteresis and likelihood status as [EQ-MEAS-INST-007] to
[EQ-MEAS-INST-009].

`ExtendedMeasurementChain` reports the new capabilities and refuses a
likelihood without a closed form. Noise before a hysteresis is refused; noise
after it is refused unless `path_known=True` states that the input path is the
actual one. `chain_inverse_problem` in `uncertis.workflow` turns a chain
whose response depends on parameters into the forward model, the Gaussian
noise covariance and the prior that `InverseStudy` expects; the chain that
simulates the data is the one the study consumes. For a response affine in
the parameters the MAP and the Laplace variances equal the linear-Gaussian
posterior. The adapter is recorded as [EQ-WF-CHAININV-001].

```python
import random
from uncertis.measurement import (
    AffineResponse,
    CrossChannelNoiseStage,
    ExtendedMeasurementChain,
    HeteroscedasticNoiseStage,
    HysteresisStage,
    MeasurementChain,
    NoiseStage,
    OutlierMixtureNoiseStage,
    ResponseStage,
    TemperatureResponseStage,
    WhiteNoise,
)
from uncertis.workflow import chain_inverse_problem

HeteroscedasticNoiseStage(0.2, 0.1).sd(-2.0)  # 0.4
OutlierMixtureNoiseStage(1.0, 0.1, 5.0).variance  # 3.4
OutlierMixtureNoiseStage(1.0, 0.1, 5.0).excess_kurtosis  # 13.4533
OutlierMixtureNoiseStage(1.0, 0.1, 5.0).outlier_probability(6.0)  # 0.999999
cross = CrossChannelNoiseStage(((5.0, 4.0), (4.0, 5.0)))
cross.log_det  # 2.19722
cross.log_likelihood([1.0, 0.5], [0.0, 0.0])  # -3.06149
temp = TemperatureResponseStage(2.0, 0.5, 0.01, -0.02, 20.0, 35.0)
temp.apply_latent([3.0], 1.0)[0]  # 6.65
temp.linearize([3.0]).d_temperature[0]  # 0.01
loop = HysteresisStage(2.0, 0.0).apply_latent(
    [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0], 1.0
)
loop[7] - loop[3]  # 2
noisy = ExtendedMeasurementChain(
    [HysteresisStage(2.0, 0.0), NoiseStage(WhiteNoise(0.5))]
)
noisy.capabilities["exact_likelihood"]  # False
noisy.log_likelihood([0.1, -0.2, 1.2], [0.0, 1.0, 2.0], path_known=True)  # -0.857374


def build(theta):
    return MeasurementChain(
        [ResponseStage(AffineResponse(theta[0], theta[1])), NoiseStage(WhiteNoise(0.5))]
    )


q = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
data = list(build((2.0, 0.5)).simulate(q, 1.0, random.Random(17)).output)
problem = chain_inverse_problem(
    build, q, data, prior_mean=(1.8, 0.2), prior_sd=(0.5, 0.3), step=1e-3
)
study = problem.study(seed=1)
study.map()
study.latest("map").result.physical[0]  # 1.96798
study.latest("map").result.physical[1]  # 0.612579
```

## 43. Curves, predictive laws, profiles, robust fusion and calibration of a posterior

A measurand that is a curve has one covariance, not one uncertainty per point.
`propagate_functional_gum` evaluates `y(t; x)` on a grid, differentiates with
respect to the inputs and returns the full covariance `J S J^T`; the same
curve by Monte Carlo (`propagate_functional_mc`) gives the sample covariance
with Monte Carlo standard errors. A band that covers the whole curve at once
uses the largest standardized deviation over the grid (`gaussian_band`,
`simultaneous_band`): its factor is above the pointwise 1.95996 whenever the
points are not perfectly correlated. For a linear model with normal inputs
the first-order covariance is exact, which is how the Monte Carlo is
checked. For Type A inputs with normal-inverse-gamma posteriors that share
one variance parameter, `linear_output_posterior` returns the predictive
Student-t law of `Y = c'X`; independent inputs with their own variances give a
combination that is not a t law, whose variance exists only if every active
input has more than two degrees of freedom (`linear_output_independent`). The curve
covariance, the band and the two output laws are recorded as
[EQ-MEAS-GUM-023] to [EQ-MEAS-GUM-026].
`profile_adapter` profiles one parameter with the others re-optimized,
reads the likelihood-ratio interval, returns the Wald interval beside it and
labels the profile `identified`, `practically_nonidentifiable` or
`flat_profile`. `robust_fusion` fuses laboratory estimates with a declared
Student-t or two-component mixture error model, so that an outlying
laboratory loses weight and the generalized-least-squares result is returned
for comparison. `conjugate_normal_sbc` and `simulation_based_calibration`
rank prior draws among posterior draws and test the ranks for uniformity. The
profile, the robust fusion and the rank test are recorded as [EQ-MEAS-FUS-015]
to [EQ-MEAS-FUS-017].

```python
from uncertis.measurement import conjugate_normal_sbc, profile_adapter, robust_fusion
from uncertis.uq import (
    common_variance_inputs,
    gaussian_band,
    linear_output_posterior,
    normal_inverse_gamma_update,
    propagate_functional_gum,
    reference_prior,
)

curve = propagate_functional_gum(
    lambda x, t: x[0] + x[1] * t, (1.0, 2.0), ((1.0, 0.5), (0.5, 2.0)), (0.0, 1.0, 2.0)
)
curve.standard_uncertainties[2]  # 3.31662
curve.covariance[1][2]  # 6.50000
band = gaussian_band(curve, 0.95, 20000, 11)
band.pointwise_factor  # 1.95996
band.simultaneous_factor > band.pointwise_factor  # True
posterior = normal_inverse_gamma_update(
    reference_prior(), (10.03, 9.98, 10.05, 10.01, 9.96)
)
law = linear_output_posterior((1.0,), common_variance_inputs([posterior]))
law.scale  # 0.0163095
law.standard_deviation  # 0.0230651
fit = profile_adapter(
    lambda th: (th[0] - 1.0) ** 2 / 2.0 + (th[1] - th[0]) ** 2 / 2.0,
    (1.0, 1.0),
    0,
    [0.05 * k for k in range(-60, 61)],
)
fit.classification  # identified
fit.lower  # -0.959863
fit.wald_lower  # -0.959964
robust = robust_fusion(
    (10.02, 9.98, 10.05, 10.01, 10.6, 10.03), (0.03, 0.04, 0.05, 0.03, 0.04, 0.05)
)
robust.gls_estimate  # 10.1001
robust.estimate  # 10.0171
robust.weights[4]  # 0.0231108
ok = conjugate_normal_sbc(
    prior_mean=0.0,
    prior_sd=2.0,
    noise_sd=1.0,
    observations=5,
    replications=2000,
    draws=63,
    bins=16,
    seed=20261202,
)
bad = conjugate_normal_sbc(
    prior_mean=0.0,
    prior_sd=2.0,
    noise_sd=1.0,
    observations=5,
    replications=2000,
    draws=63,
    bins=16,
    seed=20261202,
    posterior_sd_factor=0.7,
)
ok.flagged  # False
bad.flagged  # True
bad.patterns  # ('overconfident',)
```

## 44. Filters, dynamic calibration and deconvolution with their covariance

A digital filter turns a signal with a full covariance into an output with a
full covariance. For an FIR filter `y = B x` the covariance is `B S_x B'`;
`fir_filter_covariance` forms it exactly from the Toeplitz matrix of the taps
and, when the taps are uncertain, adds `J S_b J'` with the signal as Jacobian
(first order, the signal and the taps taken independent). `iir_filter_covariance`
does the same for a first- or second-order recursive filter written as a
state-space recursion: each state carries its row of dependence on the whole
input, so no impulse response is needed, and the same pass gives the
derivative with respect to every coefficient and the effect of an uncertain
initial state. The signal before the first sample is zero, so the first outputs
are a transient (`mode="valid"` drops them for an FIR filter); the poles and a
`stable` flag are returned and an unstable filter is flagged, never altered.
The dense matrix needs memory of order `N^2`, and `max_samples` refuses larger
records. The two filter covariances are recorded as
[EQ-MEAS-SIG-021] and [EQ-MEAS-SIG-022].

`calibrate_second_order_step` and `calibrate_second_order_frequency` fit the
natural frequency, the damping ratio and the static gain of a second-order
sensor to a step response or to measured gain and phase, by
Levenberg-Marquardt on `(ln omega_n, ln zeta, K)`, and return the covariance
of the three parameters. The covariance is the Gauss-Newton one near the
solution; read `converged`, and give a start when the default guess is far off.
The input level, sample times and frequencies are taken exact. The fit is
recorded as [EQ-MEAS-SIG-023].

`tikhonov_deconvolution` estimates the input of a known sensor from its
sampled output. The sampled output is taken at the end of each held-input
interval, so the operator is square and lower triangular. The estimate is the
Tikhonov solution in whitened units, with the parameter chosen by the
discrepancy principle or generalized cross-validation. Three things are kept
apart: the sampling covariance `G S G'`, the regularization bias `(R - I) x`
through the resolution matrix `R` (`bias_at` for a reference input; the
`bias_estimate` field uses the estimate itself and understates it), and the
model error, which is not included. For the first-order sensor the
unregularized inverse is the difference equation `x_n = (y_n - a y_(n-1)) / b`,
available as `first_order_exact_inverse`, and its noise gain grows as the
sampling gets faster than the time constant. The deconvolution and the exact
inverse are recorded as [EQ-MEAS-SIG-024] and [EQ-MEAS-SIG-025].

```python
import math

from uncertis.measurement import (
    SecondOrderSensor,
    calibrate_second_order_step,
    fir_filter_covariance,
    first_order_exact_inverse,
    iir_filter_covariance,
    tikhonov_deconvolution,
)

taps = (0.25, 0.5, 0.25)
signal = (1.0, 2.0, 3.0, 2.0, 1.0)
cov = tuple(tuple(0.01 * 0.5 ** abs(i - j) for j in range(5)) for i in range(5))
fir = fir_filter_covariance(taps, signal, cov, mode="valid")
fir.output  # (2.0, 2.5, 2.0)
fir.covariance[0][0]  # 0.0065625
white = tuple(tuple(1e-4 if i == j else 0.0 for j in range(10)) for i in range(10))
a = math.exp(-0.1 / 0.5)
iir = iir_filter_covariance((1.0 - a,), (1.0, -a), (1.0,) * 10, white)
iir.output[9]  # 0.864665
iir.standard_uncertainties[9]  # 0.00312798
iir.stable  # True
sensor = SecondOrderSensor(2.0 * math.pi * 5.0, 0.35, 2.0)
times = tuple(0.005 * i for i in range(1, 121))
record = tuple(sensor.step_response(t, 0.5) for t in times)
fit = calibrate_second_order_step(times, record, level=0.5, sigma=0.01)
fit.omega_n  # 31.4159
fit.zeta  # 0.35
fit.standard_uncertainties[1]  # 0.00216775
operator = tuple(
    tuple((1.0 - a) * a ** (i - j) if i >= j else 0.0 for j in range(12))
    for i in range(12)
)
truth = tuple(1.0 if 4 <= i < 8 else 0.0 for i in range(12))
output = tuple(sum(r * x for r, x in zip(row, truth, strict=True)) for row in operator)
exact = tikhonov_deconvolution(operator, output, sigma=0.01, regularization=0.0)
exact.estimate[5]  # 1.0
inverse, spread = first_order_exact_inverse(output, 0.5, 0.1, sigma=0.01)
inverse[5]  # 1.0
spread[5]  # 0.0712977
smooth = tikhonov_deconvolution(operator, output, sigma=0.01, regularization=3.0)
smooth.effective_dof  # 11.5018
smooth.bias_at(truth)[5]  # -0.00135905
```

## 45. Structural vibration: from accelerometer records to updated stiffness, and the study entry points

A two-mass chain read by accelerometers shows what a measurement chain has to
get right before a stiffness can be quoted. The laboratory
`examples/structural_modal_measurement_lab.py` excites a synthetic chain with
periodic random force at the second mass, estimates the force-to-acceleration
response `H1 = S_fa / S_ff` by Welch and cross spectra (one-sided density
`2 sigma^2 / fs` for white noise), fits a two-mode modal sum to it with the
random error of `H1` as the weight, and separates the within-record error from
the run effect of five repeated mountings by a one-way analysis. The updating
of the two stiffness scalings uses `inverse.identification.modal`: frequencies alone
recover both scalings, and adding the mode shapes at both masses tightens
them. The model must contain the accelerometer mass. A model without it still
fits the frequencies, with stiffness 4 % low and 20 standard errors from the
truth, and only a held-out condition (a known added mass) shows a symptom. The
shape scale is the one quantity that a force-transducer gain error moves, by
the factor `(1 + e)^(-1/2)`. A symmetric chain has two solutions with
identical frequencies; one measured shape selects the true one. The modal sum, the H1
error, the mass loading, the gain scaling of the shapes and the mirror
symmetry are recorded as [EQ-MEAS-LAB-106] to [EQ-MEAS-LAB-110].

`MeasurementStudy` and `ExperimentalStudy` are facades over
`ExperimentCampaign`: the measurement study issues the given levels in the
given order, the experimental study checks a design and then issues it with a
randomized order. Both keep the campaign record and resume from its JSON.

```python
from uncertis.measurement import TwoDofChain
from uncertis.inverse import (
    ModalStructure,
    ModalData,
    ModalUpdatingProblem,
    modal_laplace,
)
from uncertis.workflow import ExperimentalStudy, MeasurementStudy

chain = TwoDofChain()
chain.modes().omega[0]  # 0.618034
chain.modes().omega[1]  # 1.61803
chain.omega_uncertainty(0.01, 0.01)[0]  # 0.00239364
chain.omega_uncertainty(0.01, 0.01)[1]  # 0.00626662
structure = ModalStructure.spring_mass_chain((1.04, 1.04), (4000.0, 4000.0))
frequencies = structure.modes((0.93, 1.07)).frequencies_hz
frequencies[0]  # 5.99033
frequencies[1]  # 16.2237
data = ModalData(frequencies, (0, 1), 1e-3)
with_mass = modal_laplace(ModalUpdatingProblem(structure, data, prior_log_std=0.2))
with_mass.theta_map[0]  # 0.930024
with_mass.theta_map[1]  # 1.06997
bare = ModalStructure.spring_mass_chain((1.0, 1.0), (4000.0, 4000.0))
without_mass = modal_laplace(ModalUpdatingProblem(bare, data, prior_log_std=0.2))
without_mass.theta_map[0]  # 0.894258
without_mass.theta_map[1]  # 1.02882
study = ExperimentalStudy("bench", objective={"measurand": "displacement"}, seed=1)
design = study.design(
    (1.0, 2.0, 3.0),
    4,
    validation_levels=(2.5,),
    validation_replicates=2,
    cost_per_run=0.1,
)
design.runs  # 14
design.planned_cost  # 1.4
MeasurementStudy(
    "bench", objective={"measurand": "displacement"}, seed=1
).state.value  # draft
```

## 46. Structural errors in variables, the classical and the inverse estimator, Bayesian inversion and dark uncertainty

`structural_line_fit` is the structural errors-in-variables line: the true
reference values are random with a normal law, so the observed pairs are
bivariate normal and the maximum-likelihood line follows from the sample
moments. Give a `variance_ratio` (the scale of the errors is then estimated) or
both `u_x` and `u_z` (the error variances are known). Its relation to the
functional (Deming) fit is explicit in the result: the slope is the Deming slope
of the same ratio, `functional_slope`; the error variance is exactly twice the
functional maximum-likelihood one, `functional_variance_x_error`; and the OLS
slope is the structural slope times the `engineering.reliability` ratio.

`compare_inverse_estimators` returns the classical estimate (invert the
regression of the indication on the reference, the default) and the inverse
estimate (regress the reference on the indication, a labelled alternative); the
second is the first shrunk towards the mean reference by `r^2`, exactly.
`estimator_error_study` compares their bias and mean squared error by a seeded
paired simulation with Monte Carlo standard errors. `bayesian_inverse_prediction`
gives the posterior of the unknown reference value for a declared proper prior
(`InversePrior.uniform` or `.normal`) on a grid, with mean, standard deviation
and an equal-tailed interval; with a diffuse prior its mean is the classical
estimate. The prior is stored with the result.

`dark_uncertainty_fit` adds one extra variance between standards to the stated
indication uncertainties and estimates it jointly with the line (maximum
likelihood, or `method="reml"`). The stated-only slope uncertainty is kept
beside the one with the dark term, so the two are reported separately; a shared
offset goes into the intercept and is not dark uncertainty.
`dark_uncertainty_posterior` gives the posterior of the dark standard deviation
for a declared bound, and `dark_uncertainty_prior_sensitivity` repeats it for
several bounds. `calibration_coverage_study` simulates the coverage of the
inverse-prediction interval for declared true parameters and reports it with its
binomial Monte Carlo standard error; unbounded sets are counted, not truncated. The formulas are recorded as
[EQ-MEAS-CAL-024] to [EQ-MEAS-CAL-029].
The exact Lieberman-Miller-Hamilton interval and the Bayesian
errors-in-variables posterior with latent reference values are not implemented.

```python
from uncertis.measurement import (
    InversePrior,
    bayesian_inverse_prediction,
    calibration_coverage_study,
    compare_inverse_estimators,
    dark_uncertainty_fit,
    dark_uncertainty_posterior,
    deming_line,
    estimator_error_study,
    structural_line_fit,
)

x = [1.0, 2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 7.9]
z = [1.3, 2.0, 3.2, 3.9, 5.3, 5.9, 6.8, 8.1]
fit = structural_line_fit(x, z, variance_ratio=1.0)
fit.slope  # 0.973055
fit.intercept  # 0.159427
deming_line(x, z, 1.0).slope  # 0.973055
fit.variance_x_error  # 0.0305473
fit.functional_variance_x_error  # 0.0152736
fit.reliability  # 0.994119
known = structural_line_fit(x, z, u_x=0.3, u_z=0.3)
known.slope  # 0.973055
known.variance_true  # 5.13329

cmp = compare_inverse_estimators(x, z, 4.0)
cmp.x_classical  # 3.9435
cmp.x_inverse  # 3.95051
cmp.shrinkage  # 0.987947
post = bayesian_inverse_prediction(x, z, 4.0, InversePrior.uniform(0.0, 10.0))
post.mean  # 3.93996
post.sd  # 0.384771
post.lower  # 3.16674
post.upper  # 4.7
study = estimator_error_study(
    [float(v) for v in range(8)], 2.0, 1.0, 3.0, [0.0, 3.5], replications=1000, seed=11
)
study.rows[0].bias_inverse  # 0.791321
study.rows[1].mse_inverse < study.rows[1].mse_classical  # True

t = [
    21.521,
    22.012,
    22.512,
    23.003,
    23.507,
    23.999,
    24.513,
    25.002,
    25.503,
    26.01,
    26.511,
]
b = [
    -0.171,
    -0.169,
    -0.166,
    -0.159,
    -0.164,
    -0.165,
    -0.156,
    -0.157,
    -0.159,
    -0.161,
    -0.16,
]
dark = dark_uncertainty_fit(t, b, 0.002, method="reml")
dark.tau  # 0.00286931
dark.u_slope_stated  # 0.000381945
dark.u_slope  # 0.000667939
dark.lr_statistic  # 8.46359
dtau = dark_uncertainty_posterior(t, b, 0.002, 0.05)
dtau.mean  # 0.00338126
dtau.upper  # 0.00663152
cov = calibration_coverage_study(
    [float(v) for v in range(8)], 2.0, 1.0, 0.5, 3.0, replications=1000, seed=7
)
cov.coverage  # 0.961
cov.mcse  # 0.00612201
```

## 47. Intervals for gauge variances and consensus dark uncertainty, nested layouts, Phase II charts

A point estimate of a variance component or of the between-laboratory
variance `tau^2` says little without an interval, and the interval depends on
the construction, so every result here names its method. For the consensus
of laboratories, `tau2_q_profile_interval` inverts the generalized Cochran
statistic `Q(tau^2)`, which falls with `tau^2` and is chi-square with `n - 1`
degrees of freedom at the true value; an end that would be negative is set to
zero and noted. `hierarchical_consensus` takes a declared prior on `tau`
(half-Cauchy, half-normal, or uniform on a stated range), integrates the mean
out analytically and `tau` on a grid, and returns the posterior of the
consensus value as a mixture of normals; with two or three results the prior
sets the width. The interval and the posterior are
recorded as [EQ-MEAS-ILC-007] and [EQ-MEAS-ILC-008].

For the balanced crossed gauge study, `crossed_mls_intervals` gives
modified large-sample (Graybill-Wang type) intervals for the repeatability,
the gauge variance and the total variance, which are non-negative
combinations of mean squares; single components such as the operator variance
are differences of mean squares and are refused. `crossed_parametric_bootstrap`
covers every component and the gauge ratios by a percentile bootstrap that
draws the four mean squares of the fitted model. The percentile intervals
under-cover (about 0.82 to 0.87 at the 95 % level in the simulations of the
tests), so they are reported with their method. `nested_gauge_study` handles
parts nested in operators with the same raw reporting of negative components.
A check-standard chart is built in two phases: `phase_one_check_standard`
fixes the center and limits, and `phase_two_shewhart` and
`check_standard_monitor` (EWMA or CUSUM) apply them, without re-estimating, to
new readings. The gauge intervals, the nested
layout and the charts are recorded as [EQ-MEAS-MSA-011] to [EQ-MEAS-MSA-014].

```python
from uncertis.measurement import (
    check_standard_monitor,
    crossed_mls_intervals,
    crossed_parametric_bootstrap,
    hierarchical_consensus,
    nested_gauge_study,
    phase_one_check_standard,
    phase_two_shewhart,
    tau2_q_profile_interval,
)

x = [10.12, 10.31, 9.95, 10.48, 10.05, 10.62]
u = [0.05, 0.08, 0.06, 0.10, 0.05, 0.09]
q = tau2_q_profile_interval(x, u)
q.q_at_zero  # 57.5835
q.tau2_lower  # 0.0204157
q.tau2_upper  # 0.40308
hb = hierarchical_consensus(x, u, prior="half-cauchy", prior_scale=0.1)
hb.mu_mean  # 10.2443
hb.mu_lower  # 10.0127
hb.mu_upper  # 10.4849
hb.tau_median  # 0.238521

grr = [
    [[10.1, 10.3], [10.4, 10.2], [10.0, 10.1]],
    [[12.2, 12.0], [12.5, 12.6], [12.1, 12.2]],
    [[9.4, 9.6], [9.9, 9.8], [9.5, 9.3]],
    [[11.0, 11.2], [11.4, 11.3], [10.9, 11.1]],
    [[13.1, 12.9], [13.4, 13.3], [13.0, 13.2]],
]
mls = crossed_mls_intervals(grr)
mls.repeatability.lower  # 0.00763959
mls.repeatability.upper  # 0.0335349
mls.grr_variance.estimate  # 0.0465
mls.grr_variance.lower  # 0.0209847
mls.grr_variance.upper  # 1.37606
boot = crossed_parametric_bootstrap(grr, replicates=999, seed=1)
boot.intervals["percent_study_variation"].estimate  # 14.7045
boot.intervals["percent_study_variation"].lower  # 6.05388
boot.intervals["percent_study_variation"].upper  # 40.1712

nested = [
    [[10.1, 10.3], [12.2, 12.0], [9.4, 9.6]],
    [[10.4, 10.2], [12.5, 12.6], [9.9, 9.8]],
]
nst = nested_gauge_study(nested)
nst.components["repeatability"]  # 0.015
nst.components["part"]  # 1.94375
nst.components["operator"]  # -0.605417

check = [10.02, 9.97, 10.05, 9.99, 10.01, 9.96, 10.04, 10.00, 9.98, 10.03]
limits = phase_one_check_standard(check)
limits.center  # 10.005
limits.sigma_hat  # 0.0443113
limits.ucl  # 10.1379
later = [10.03, 10.06, 10.05, 10.08, 10.07, 10.09, 10.06, 10.10]
phase_two_shewhart(limits, later).first_signal  # None
ewma = check_standard_monitor(limits, later, chart="ewma", smoothing=0.2, width=3.0)
ewma.first_signal  # 5
cusum = check_standard_monitor(limits, later, chart="cusum", k=0.5, h=5.0)
cusum.first_signal  # 6
```

The gauge variance interval of the fixture runs from 0.021 to 1.38 because
the operator mean square has only two degrees of freedom; the nested example
shows a negative operator component, reported as computed. The later readings
sit about 1.5 standard deviations above the Phase I center: no point crosses
the 3-sigma limit, while the EWMA and the CUSUM signal at the sixth and
seventh reading.

## 48. E-process, non-normal assurance and a sequential plan in the protocol

A confidence sequence is read at any stopping time; its running e-value form
for a normal mean with known variance is the mixture martingale
`E_n = sqrt(m / (n + m)) exp(S_n^2 / (2 sigma^2 (n + m)))`. Stopping at the
first `E_n >= 1/alpha` controls the type I error by Ville's inequality, and the
stop is the first exclusion of the null mean by the confidence sequence of
section 36. Assurance averages the power of the one-sided z test over a design
prior; for a prior that is not normal (a normal mixture, a Student t) it is
estimated by Monte Carlo with its standard error, and a single normal component
or a very large number of degrees of freedom returns the closed form. A
sequential plan (looks, rule, boundaries) is written into the analysis text of
an `ExperimentProtocol`, so the protocol fingerprint changes with the plan and
the plan is fixed before the first run. The formulas are recorded as
[EQ-MEAS-PLAN-015] to [EQ-MEAS-PLAN-017]. Confidence sequences for bounded means
(empirical-Bernstein, betting) and the unknown-variance e-process are not
implemented.

```python
from uncertis.measurement.design import (
    ExperimentProtocol,
    MixtureDesignPrior,
    ProtocolFactor,
    StudentTDesignPrior,
    attach_sequential_plan,
    mixture_assurance,
    monte_carlo_assurance,
    normal_assurance,
    normal_mean_e_process,
    sequential_plan,
    sequential_plan_of,
)

data = [0.9, 1.4, 0.2, 1.1, 1.8, 0.7, 1.5, 1.2, 0.6, 1.9]
proc = normal_mean_e_process(
    data, null_mean=0.0, sigma=1.0, alpha=0.05, prior_count=4.0
)
mix = MixtureDesignPrior((0.7, 0.3), (0.3, 1.0), (0.2, 0.5))
mc_mix = monte_carlo_assurance(mix, 1.0, 50, replications=20000, seed=1)
mc_t = monte_carlo_assurance(
    StudentTDesignPrior(0.4, 0.2, 5.0), 1.0, 50, replications=20000, seed=1
)
plan = sequential_plan([0.2, 0.4, 0.6, 0.8, 1.0], rule="pocock-constant")
base = ExperimentProtocol(
    "drift trial",
    (ProtocolFactor("arm", ("control", "treated")),),
    "offset / mV",
    "two-sample z test",
)
fixed = attach_sequential_plan(base, plan)

proc.stop_index  # 10
proc.anytime_p_value  # 0.0195657
mixture_assurance(mix, 1.0, 50)  # 0.704905
mc_mix.assurance  # 0.705792
mc_mix.mcse  # 0.00236371
mc_t.assurance  # 0.737597
normal_assurance(0.4, 0.2, 1.0, 50)  # 0.752803
plan.boundaries[0]  # 2.41318
sequential_plan_of(fixed) == plan  # True
fixed.fingerprint() == base.fingerprint()  # False
```

## 49. Interpretation records: a claim with its estimand, interval and decision rule

A number is not yet a scientific statement. `ScientificObjective` fixes what the claim is about before the analysis: the estimand and population, the response and contrast with units, the design (a randomized design names its experimental unit, an observational design states its causal assumptions), the minimum meaningful effect, the hypothesis family, the endpoint role, the margin and the prospective plan. `InterpretationRecord` holds the effect, the interval with its semantics (kind, level, one- or two-sided, single, pointwise, joint or simultaneous), the decision rule, the decision and the assumptions, valid scope, warnings, data identifiers and alternative analyses, the last group in a `ResultEvidence`. `interpretation_from_equivalence` and `interpretation_from_noninferiority` derive the decision from an existing TOST or noninferiority result instead of taking it as text. In the example the large two-sided p-value of the difference `0.1` with standard error `0.3` and margin `0.5` is stored, and the decision is `inconclusive`: the 90 % interval reaches `0.593456`, beyond the margin. The noninferiority bound `-0.393456` lies inside `-0.5`, so that claim is `supported`; neither says anything about superiority.

The record has a canonical JSON form and a SHA-256 digest, and `interpretation_report` writes a Markdown report from it. A post-hoc or exploratory objective cannot be labelled confirmatory, and the label `validated` is refused unless a run-level leakage report (`check_run_leakage`) shows no shared run, no shared record and no missing run identifier. The report contains no confirmation phrase. The decision rule is recorded as [EQ-MEAS-INT-009].

```python
from uncertis.measurement import (
    InterpretationRecord,
    ScientificObjective,
    check_run_leakage,
    equivalence_from_summary,
    interpretation_from_equivalence,
    interpretation_from_noninferiority,
    interpretation_report,
    noninferiority_test,
)

objective = ScientificObjective(
    "mean difference, test minus reference",
    "units of lot A",
    "reading in mV",
    "test minus reference",
    units="mV",
    experimental_unit="unit",
    hypothesis_family="equivalence",
    decision_margin=0.5,
)
common = dict(
    protocol_id="protocol-3",
    analysis_model="normal difference, known standard error",
    assumptions=["normal sampling distribution of the difference"],
    valid_scope="lot A at 20 degC",
    data_ids=["run-1", "run-2"],
)
summary = equivalence_from_summary(0.1, 0.3, 0.5, alpha=0.05)
record = interpretation_from_equivalence("claim-1", objective, summary, **common)
margin_result = noninferiority_test(0.1, 0.3, 0.5, alpha=0.05)
one_sided = interpretation_from_noninferiority(
    "claim-2", objective, margin_result, **common
)
report = interpretation_report(record)
rebuilt = InterpretationRecord.from_json(record.canonical_json())
leak = check_run_leakage([("a", "r1")], [("b", "r1")])

record.decision  # 'inconclusive'
record.p_value  # 0.738883
record.interval[0]  # -0.393456
record.interval[1]  # 0.593456
record.level  # 0.9
one_sided.decision  # 'supported'
one_sided.interval[0]  # -0.393456
one_sided.level  # 0.95
rebuilt.digest() == record.digest()  # True
len(record.digest())  # 71
report.splitlines()[0]  # '# Interpretation record claim-1'
"not evidence of equivalence" in record.evidence.warnings[0]  # True
leak.clean  # False
leak.shared_runs  # ('r1',)
```

## 50. Several uncertain inputs, regression EVSI and intervals from a fitted drift

A partial EVPI answers which uncertain inputs are worth learning before
deciding. `multi_parameter_partial_evpi` takes joint draws of the inputs of
interest and the net benefit of every decision, regresses each net benefit on
the monomials of the standardized inputs, and reports
`mean max_d g_d - max_d mean g_d` for the fitted conditional means `g_d`.
`degree=2` is the full quadratic basis (constant, inputs, squares and all
pairwise products); left to itself the function picks the smallest degree
within a tolerance of the best leave-one-out residual sum, and the bootstrap
standard error holds that basis fixed. The error it reports is therefore the
sampling error: a basis that is too poor (an additive basis for a product of
two inputs, say) is biased by more than the printed error. For a linear net
benefit of independent normal inputs the exact value is available
(`linear_gaussian_partial_evpi`), and the estimates below lie within their
errors of it.

`regression_evsi` is the same regression with a summary of simulated data in
place of the input: draw the parameter from the prior, the data from its
likelihood, keep a summary statistic (a mean, several statistics) and the
net benefit at the sampled parameter. The fitted values estimate the
conditional expectation of the net benefit given the summary, so the estimate
is the EVSI of that summary, and a summary that is not sufficient for the
decision is worth less than the data. For the fixture of one reading with
noise variance 0.5 against a prior of mean 0.3 and variance 1 the exact EVSI
is 0.197478.

`conformity_decision_problem` states an accept-or-reject conformity decision
as a `engineering.risk.DecisionProblem` with the states conforming and nonconforming and
the loss matrix of the false-accept and false-reject losses, so the finite
machinery (expected values, EVPI, preposterior analysis) applies unchanged.
`conformity_retest_value` values a retest whose reading is recorded in
classes between given cuts: the class likelihoods come from the bivariate
normal distribution function, and the value rises with finer classes towards
the continuous retest and never exceeds it. The retest cost is subtracted
for the net value; none of this certifies a requirement. The
value-of-information formulas are recorded as [EQ-MEAS-VOI-010] to
[EQ-MEAS-VOI-013].

The fitted drift of section 38 now feeds the interval rule. A linear drift
fitted to a history with out-of-tolerance entries gives the predictive law
`N(a + b t, sigma^2 + Var(a + b t))` with the covariance of the fit, cross
term included, and `recalibration_interval_from_fit` returns the longest
candidate whose risk stays within the limit, never beyond the policy maximum,
beside the plug-in risks that ignore the parameter uncertainty. A fit that
did not converge, or has no covariance when the covariance is requested, is
refused. `holdout_drift_check` fits the early inspections and compares the
later ones with the prediction (standardized residuals of exact entries,
predicted probabilities of interval entries) without any pass or fail
threshold. These two are recorded as [EQ-MEAS-TRC-006] and
[EQ-MEAS-TRC-007].

```python
import math
import random

from uncertis.measurement import (
    DriftObservation,
    fit_linear_drift,
    fitted_drift_risks,
    holdout_drift_check,
    recalibration_interval_from_fit,
)
from uncertis.engineering.risk import (
    ThreeActionSpec,
    conformity_decision_problem,
    conformity_retest_value,
    linear_gaussian_evsi,
    linear_gaussian_partial_evpi,
    multi_parameter_partial_evpi,
    regression_evsi,
)

means, variances, coefficients = (0.3, 0.1, -0.2), (1.0, 1.0, 1.0), (1.0, 0.5, 0.7)
linear_gaussian_partial_evpi(means, variances, coefficients, [0])  # 0.302707
linear_gaussian_partial_evpi(means, variances, coefficients, [0, 1])  # 0.348876
linear_gaussian_partial_evpi(means, variances, coefficients, [0, 1, 2])  # 0.427896
rng = random.Random(1)
n = 1500
theta = [[rng.gauss(m, 1.0) for _ in range(n)] for m in means]
noise = [rng.gauss(0.0, 1.0) for _ in range(n)]
accept = [a + 0.5 * b + 0.7 * c + e for a, b, c, e in zip(*theta, noise, strict=True)]
benefit = [accept, [0.0] * n]
pair = multi_parameter_partial_evpi(theta[:2], benefit, degree=2, bootstrap=30, seed=2)
pair.value  # 0.352541
pair.standard_error  # 0.0276534
pair.n_terms  # 6
alone = multi_parameter_partial_evpi(theta[:1], benefit, degree=1, bootstrap=0)
alone.value  # 0.311599
linear_gaussian_evsi((0.3,), (1.0,), (1.0,), (1.0,), 0.5)  # 0.197478
prior = [rng.gauss(0.3, 1.0) for _ in range(n)]
reading = [t + rng.gauss(0.0, math.sqrt(0.5)) for t in prior]
sample = regression_evsi([reading], [prior, [0.0] * n], bootstrap=30, seed=3)
sample.value  # 0.21272
sample.standard_error  # 0.0109554
sample.degree  # 1
spec = ThreeActionSpec(10.0, 5.0, 1.0, 0.05, 0.5)
problem = conformity_decision_problem(9.6, 0.8, spec)
problem.optimal_decision()  # reject
problem.expected_value_of_perfect_information()  # 0.691462
coarse = conformity_retest_value(9.6, 0.8, spec, [9.8])
coarse.evsi  # 0.218521
fine = conformity_retest_value(9.6, 0.8, spec, [9.0, 9.4, 9.8, 10.2, 10.6])
fine.evsi  # 0.272139
fine.continuous_evsi  # 0.272139
fine.net_value  # 0.222139
rng = random.Random(7)
history = []
for _ in range(36):
    t = rng.uniform(0.0, 12.0)
    d = 0.02 + 0.03 * t + rng.gauss(0.0, 0.05)
    history.append(
        DriftObservation.exact(t, d)
        if d < 0.3
        else DriftObservation.out_of_tolerance(t, 0.3)
    )
fit = fit_linear_drift(history)
fit.slope  # 0.0304395
fit.slope_standard_error  # 0.0031075
fit.n_censored  # 8
risks = fitted_drift_risks(fit, 0.3, [3.0, 6.0, 9.0, 12.0])
risks[1]  # 0.0255425
risks[3]  # 0.944861
plan = recalibration_interval_from_fit(
    fit,
    tolerance=0.3,
    risk_limit=0.05,
    candidates=[float(k) for k in range(1, 25)],
    policy_maximum=18.0,
)
plan.recommendation.interval  # 6.0
plan.recommendation.risk_at_interval  # 0.0255425
plan.plug_in_risks[5]  # 0.0235547
check = holdout_drift_check(history, cutoff_time=6.0)
check.n_train  # 19
check.n_heldout  # 17
check.mean_z  # 0.00570613
check.rms_z  # 0.737548
```

## 52. Remote sensing: an area average of correlated radiances

The mean of many pixels is only as good as the errors are independent. The laboratory `examples/remote_sensing_measurement_lab.py` reads a synthetic two-channel radiance grid (4 rows by 5 columns, 900 and 830 cm^-1) whose errors have three sources: a calibration error common to every pixel, a structured error that decays with pixel distance (correlation length 2), and independent detector noise, with the calibration and structured errors correlated between the channels [EQ-MEAS-LAB-111]. Each radiance becomes a brightness temperature by the inverse Planck law and the derived quantity is the area mean of the split-window combination `T_1 + A (T_1 - T_2)` [EQ-MEAS-LAB-112]. The vector GUM with the full covariance and a Monte Carlo of correlated draws agree (0.3762 K and 0.3750 +/- 0.0019 K); an analysis that treats the pixels as independent reports 0.2089 K, which is 6.2 effective pixels of 20, and its 95 % interval covers 0.73 of simulated error realizations against 0.96 for the covariance answer [EQ-MEAS-LAB-113].

The common term does not average away. For the baseline of ten pixels with common 0.10, structured 0.20 (length 2) and independent 0.30 errors the mean has `u = 0.1795`, against 0.11832 if the pixels were independent (fixture FX-16-LAB25-BASELINES, [EQ-MEAS-LAB-004]). Missing and saturated pixels are not random: dropping the warmest pixel moves the true valid-pixel mean by -0.228 K, 0.6 standard uncertainties, and the uncertainty of the valid-pixel mean uses the sub-covariance [EQ-MEAS-LAB-114]. Filling a gap or resampling to half-pixel centres is a linear map `P`, so the processed pixels have covariance `P Sigma P^T`, are dependent, and keep the common term unchanged; the variance of an interpolated value from correlated samples with a shared term is 0.158125, of which 0.04 is shared (fixture FX-09-INTERP-COV, [EQ-MEAS-QC-001], [EQ-MEAS-LAB-115]). The data are synthetic; no satellite observation is used.

```python
import math
from uncertis.measurement import (
    interpolate_with_covariance,
    pixel_covariance,
    pixel_mean_uncertainty,
)
from uncertis.numerics import admath
from uncertis.uq import propagate_gum

baseline = pixel_mean_uncertainty(10, 0.1, 0.2, 2.0, 0.3)
cov = pixel_covariance(6, 0.1, 0.2, 2.0, 0.3)
c1, c2, nu = 1.19104e-5, 1.43878, 900.0
radiance = [100.0 + 0.5 * k for k in range(6)]


def mean_temperature(x):
    return sum(c2 * nu / admath.log(1.0 + c1 * nu**3 / v) for v in x) / len(x)


right = propagate_gum(mean_temperature, radiance, cov)
diagonal = tuple(
    tuple(cov[i][j] if i == j else 0.0 for j in range(6)) for i in range(6)
)
wrong = propagate_gum(mean_temperature, radiance, diagonal)
n_eff = 6 * (wrong.standard_uncertainties[0] / right.standard_uncertainties[0]) ** 2
pair = ((0.16, 0.06), (0.06, 0.09))
shared = interpolate_with_covariance(
    (0.0, 1.0), (0.0, 0.0), pair, (0.25,), shared_variance=0.04
)
plain = interpolate_with_covariance(
    (0.0, 1.0), (0.0, 0.0), ((0.16, 0.0), (0.0, 0.09)), (0.25,)
)

baseline.u_mean  # 0.179496
baseline.u_mean_if_independent  # 0.118322
right.estimate[0]  # 290.135
right.standard_uncertainties[0]  # 0.133051
wrong.standard_uncertainties[0]  # 0.0969493
n_eff  # 3.18567
shared.covariance[0][0]  # 0.158125
shared.shared_variance  # 0.04
plain.covariance[0][0]  # 0.095625
```

## 53. Degrees of freedom of stability deviations from NIST SP 1065

A chi-square interval of a stability deviation needs the equivalent degrees of
freedom of the variance estimate. The library offers two sources and the
caller chooses: the moment-matched value of `deviation_edf`, derived from the
estimator for a stated noise covariance, and the formulae printed in NIST
SP 1065, in `measurement.allan_edf`. The printed rules implemented exactly are
Table 5 for the overlapping Allan variance, Table 7 (or the three-decimal
coefficients of Section 5.2.11) for the total variance, Table 8 for the
modified total variance, and, for white and flicker PM noise, the Allan value
plus 2 for the total variance. The noise type and the ratio `T / tau` of record
length to averaging time are the caller's input; nothing is guessed, and a
record so short that `b T/tau - c` is not positive is refused. Greenhall's full
algorithm for the modified Allan, time and Hadamard variances is not printed in
the handbook text and is not implemented; asking for `"mvar"` or `"hvar"`
raises `ValueError`. The two printed rules are recorded as
[EQ-MEAS-SIG-026] and [EQ-MEAS-SIG-027].

The 1000-point set of FX-10-SP1065-SUITES is white frequency noise with
variance 1/12, so the Allan deviation at `m = 10` is 0.0912871. The total
deviation 0.091347433 of that set on the 150 degrees of freedom of Table 7
(`T / tau = 100`) has a 95 % interval that contains it.

```python
from uncertis.measurement import (
    allan_confidence_interval,
    deviation_edf,
    modified_total_variance_edf,
    sp1065_edf,
    total_variance_edf,
)

tot = sp1065_edf("totvar", 0, record_over_tau=100.0)
lo, hi = allan_confidence_interval(0.091347433, tot.edf, 0.95)

tot.edf  # 150
tot.formula  # 'b (T / tau) - c, Table 7, p. 41'
total_variance_edf(-1, record_over_tau=100.0)  # 116.78
total_variance_edf(-1, coefficients="text", record_over_tau=100.0)  # 116.578
total_variance_edf(1, n_phase=101, m=4)  # 42.3905
modified_total_variance_edf(0, 50.0)  # 53.8
sp1065_edf("oavar", 0, n_phase=1001, m=10).edf  # 146.177
deviation_edf(60, 4, "oavar")  # 19.1251
sp1065_edf("oavar", 0, n_phase=61, m=4).edf  # 19.0753
lo  # 0.0820765
hi  # 0.102998
```

The two sources agree to a few percent for white frequency noise and differ
for other noise types, where the moment-matched value is only as good as the
covariance supplied. Pass the chosen number as `edf=` to `deviation_interval`;
the result labels it as supplied.

## 54. Time scales, reference frames and a versioned source record

A timestamp is a number with a scale and an epoch. TAI, GPS and TT differ by
constants, so `convert_scale` moves a stamp between them exactly: with the
defaults `GPS = TAI - 19 s` and `TT = TAI + 32.184 s` a GPS reading of 100 s
is TAI 119 s and TT 151.184 s. The two offsets are parameters
(`ScaleOffsets`) and were not re-read from a source in this repository, so
state them if they matter. The epoch label is kept: it names the same
calendar reading on whichever scale the stamp carries.

UTC is not a constant away from TAI. The library ships no leap-second table;
you pass a `LeapSecondTable` (thresholds, `TAI - UTC` after each, the last
reading it covers, and its epoch). Without a table, with another epoch,
outside the stated validity, for a TAI reading inside an inserted second, or
for a relative experiment clock the call raises `ValueError`; subtraction of
mixed scales is refused too and `elapsed_converted` first converts both stamps
to the scale you name. The table below is synthetic.

A `FramedVector` carries a frame label, a unit and an optional covariance.
`add_framed` and `subtract_framed` refuse a different frame or unit and add
the covariances (independent errors); a change of frame goes only through a
`FrameRotation`, whose matrix is checked for `R R^T = I` and `det R = 1`, and
the covariance becomes `R S R^T`, so a rotation moves variance between axes
and keeps the trace. `MeasurementSource` has a canonical JSON record with a
schema version and a SHA-256 digest; `from_json` refuses an unknown version. The conversions, the frame change and
the record are recorded as [EQ-MEAS-TIME-002] to [EQ-MEAS-TIME-004] and
[EQ-MEAS-SRC-002].

```python
import math
from uncertis.core.timescales import TimeScale, TimeStamp
from uncertis.measurement import (
    FrameRotation,
    FramedVector,
    LeapSecondTable,
    add_framed,
    convert_scale,
    elapsed_converted,
)
from uncertis.uq import MeasurementSource, SourceScope

gps = TimeStamp(100.0, TimeScale.GPS, "run-1 start")
convert_scale(gps, TimeScale.TAI).seconds  # 119.0
convert_scale(gps, TimeScale.TT).seconds  # 151.184
table = LeapSecondTable("run-1 start", ((0.0, 10.0), (1000.0, 11.0)), 9000.0)
utc = TimeStamp(1000.0, TimeScale.UTC, "run-1 start")
convert_scale(utc, TimeScale.TAI, table=table).seconds  # 1011.0
convert_scale(utc, TimeScale.GPS, table=table).seconds  # 992.0
later = TimeStamp(150.0, TimeScale.TAI, "run-1 start")
elapsed_converted(later, gps, TimeScale.GPS)  # 31.0

cov = ((1.0, 0.0, 0.0), (0.0, 4.0, 0.0), (0.0, 0.0, 9.0))
body = FramedVector((1.0, 2.0, 3.0), "body", "m", cov)
c, s = math.cos(0.3), math.sin(0.3)
rot = FrameRotation("body", "nav", ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))
nav = rot.apply(body)
nav.values[0]  # 0.364296
nav.covariance[0][0]  # 1.262
sum(nav.covariance[i][i] for i in range(3))  # 14.0

ref = MeasurementSource("ref-thermometer", 0.05, scope=SourceScope.REFERENCE, unit="K")
ref.digest()[:15]  # sha256:5290e9a2
MeasurementSource.from_json(ref.canonical_json()) == ref  # True
```

## 55. Joint calibration design and sensor-lag identifiability

When every reading shares one nuisance, such as a sensor offset or a gain
error read at a known nominal signal, repeated readings cannot average it
away. With `n` repeats and `k` calibration readings the calibration-corrected
mean has variance `r / n + s_k`, where `s_k` is the variance of the shared
error left after the calibration. The expected information gain, the
posterior variance of the quantity and the expected value of sample
information are all monotone in this effective variance, so repeats saturate
at the floor `s_k` and the same split of a budget is best for each of them.
`design_information` gives the three, `repeats_for_information_fraction` the
repeats needed for a fraction of the limit, and `compare_marginal_purchase`
the closed-form crossover beyond which one more calibration lowers the
effective variance by more, per unit cost, than one more repeat.
`optimal_budget_split` returns the continuous optimum under a linear cost, the
critical budget below which the standard design with no calibration is
optimal, and the best integer purchase. These are textbook linear-Gaussian
results derived and checked here (a stacked covariance, an exhaustive search
and a fine scan of the budget line); no novelty is claimed. The formulas are recorded as
[EQ-MEAS-DES-018] to [EQ-MEAS-DES-023].

For a linear Gaussian state-space model with an unknown initial state and a
shared offset, the stacked readings are Gaussian with a mean linear in the
unknowns, so the Fisher information is exact: `state_space_fisher_information`
stacks the readings, with the offset an unknown constant (a Schur complement)
or marginalized. A first-order sensor lag is one more state
(`with_first_order_sensor`), so the same function applies. A system can be
observable for the ideal sensor and for the lagged one and still have a
direction that the lag makes practically unidentifiable: the eigenvalues, the
Cramer-Rao variance and the profile-likelihood classification show it while
the rank does not. The infinite-horizon information of a decaying mode through
the lag has a closed form that equals the frequency-domain (Parseval) integral
of the squared transfer function; a time-domain criterion ranks sampling
schedules exactly on a small candidate set (`best_sampling_times`).

```python
from uncertis.measurement.design import (
    LinearStateSpaceModel,
    SharedNuisanceModel,
    compare_marginal_purchase,
    design_information,
    evaluate_design_value,
    lagged_modal_information,
    lagged_modal_information_spectral,
    optimal_budget_split,
    repeats_for_information_fraction,
    response_matrix,
    state_space_fisher_information,
    state_space_negative_log_likelihood,
    with_first_order_sensor,
)
from uncertis.measurement.inference.profile_likelihood_sbc import profile_adapter

# R-A: repeats saturate under a shared offset (FX-12-EIG-SHARED-OFFSET).
fx12 = SharedNuisanceModel(4.0, 1.0, 0.5)
design_information(fx12, 5).information_gain  # 0.952119
design_information(fx12, 5).information_limit  # 1.09861

# A calibration (noise variance 0.05) lowers the floor (FX-14-CAL-VS-REPEATS).
fx14 = SharedNuisanceModel(1.0, 1.0, 0.5, 0.05)
repeats_for_information_fraction(fx14, 0, 0.9).repeats  # 11
compare_marginal_purchase(fx14, 2, 0).preferred  # 'calibration'
compare_marginal_purchase(fx14, 1, 0).crossover_repeats  # 1.06525
evaluate_design_value(
    fx14, 0.3, 10, 0, cost_per_repeat=0.002, cost_per_calibration=0.01
).net_value  # 0.167831
evaluate_design_value(
    fx14, 0.3, 2, 1, cost_per_repeat=0.002, cost_per_calibration=0.01
).net_value  # 0.178972

# Optimal split under a linear cost; a small offset keeps the standard design.
small = SharedNuisanceModel(1.0, 1.0, 0.02, 0.5)
optimal_budget_split(
    small, 40.0, cost_per_repeat=1.0, cost_per_calibration=5.0
).critical_budget  # 79.0569
optimal_budget_split(
    small, 40.0, cost_per_repeat=1.0, cost_per_calibration=5.0
).calibrations  # 0
optimal_budget_split(
    small, 158.0, cost_per_repeat=1.0, cost_per_calibration=5.0
).calibrations  # 10

# R-B: two decaying modes seen through a first-order sensor lag of 0.8.
ideal = LinearStateSpaceModel(((0.9, 0.0), (0.0, -0.9)), (1.0, 1.0), 0.25)
lagged = with_first_order_sensor(ideal, 0.8)
state_space_fisher_information(ideal, 40).covariance_bound[1][1]  # 0.0481539
state_space_fisher_information(lagged, 40).covariance_bound[1][1]  # 2.94983
state_space_fisher_information(lagged, 40).observability_rank  # 2
lagged_modal_information(-0.9, -0.9, 0.8, 0.25) / lagged_modal_information(
    -0.9, -0.9, 0.0, 0.25
)  # 0.0180879
lagged_modal_information_spectral(-0.9, -0.9, 0.8, 0.25)  # 0.380797

# Profile likelihood of the fast-mode amplitude on a bounded grid.
truth = (2.0, 1.0, 0.3)
jac = response_matrix(lagged, 40)
data = tuple(jac[t][0] * 2.0 + jac[t][1] * 1.0 + 0.3 for t in range(40))
nll = state_space_negative_log_likelihood(lagged, data)
profile_adapter(
    nll, truth, 1, tuple(-1.0 + 0.5 * i for i in range(9))
).classification  # 'practically_nonidentifiable'
```

Frequency-domain criteria for a finite horizon, colored noise or a stationary
input, parameters that enter the transition or the covariance, nonlinear,
heteroscedastic and quantized extensions of the split, and benchmarks of
thermal, IMU and modal systems are not provided.

## 56. One likelihood for the inverse study and the design

A chain that simulates the data, an inverse study that fits it and a design
that plans the next readings should read the same observation model. The
`LikelihoodAdapter` is built once from a chain builder, the quantities, and a
Gaussian prior; it hands over the pieces both sides use. `inverse_problem`
is the problem `InverseStudy` consumes. `design_problem` is a
`MeasurementAwareDesignProblem` whose candidates are the samples of the
record, whose basis rows are the rows of the Jacobian at a chosen point and
whose noise variances are the diagonal of the chain's noise covariance. The
expected information gain of the design, the same gain with the full
covariance (which also covers a cross-channel stage) and the gain read from
the Laplace posterior of a study are one number for a response affine in the
parameters, because the posterior covariance then does not depend on the data;
for a nonlinear chain the design gain is local at the chosen point. The
adapter, the noise likelihood and the coverage study are recorded as
[EQ-WF-CHAININV-002] to [EQ-WF-CHAININV-004].

Noise parameters are inference variables when the builder lets the noise stage
depend on `theta`. `InverseStudy` keeps the covariance fixed, so
`NoiseInferenceProblem` has its own normalized Gaussian likelihood with the
log-determinant of `Gamma(theta)`, a damped Newton MAP and the Laplace
covariance; without the log-determinant the likelihood would prefer an
infinite noise. With a flat prior and an affine response the MAP is the
least-squares fit with `s^2 = RSS / m` and the Laplace standard deviation of
`log s` is `1 / sqrt(2 m)`. Use `exp` of a log standard deviation in the
builder; a point where the chain is invalid counts as impossible in the line
search.

`coverage_study` repeats simulation, MAP and Laplace on seeded records and
reports how often the interval `MAP +- z sd` holds the true parameter, with
the binomial standard error. Drawing the truth from the prior gives a Bayesian
check, whose nominal level holds on average over the prior; a fixed truth
measures the frequentist coverage, which a prior centred elsewhere lowers. A
departure of a few standard errors is Monte Carlo noise for 60 replications.
A hysteresis or a heteroscedastic stage is refused: the heteroscedastic
likelihood is exact, but its covariance depends on the latent value, and
neither the study nor the design problem takes that as a fixed covariance.

```python
import math
import random

from uncertis.measurement import (
    AffineResponse,
    MeasurementChain,
    NoiseStage,
    ResponseStage,
    WhiteNoise,
)
from uncertis.workflow import (
    LikelihoodAdapter,
    NoiseInferenceProblem,
    coverage_study,
)


def calibration_chain(theta):
    return MeasurementChain(
        [
            ResponseStage(AffineResponse(theta[0], theta[1])),
            NoiseStage(WhiteNoise(0.5)),
        ]
    )


q = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0]
adapter = LikelihoodAdapter(
    calibration_chain, q, prior_mean=(1.8, 0.2), prior_sd=(0.5, 0.3), step=1e-3
)
data = adapter.simulate((2.0, 0.5), random.Random(17))
study = adapter.inverse_problem(data).study(seed=1)
_ = study.map()
_ = study.laplace(threshold=1e-10)
design = adapter.design_problem((1.7, 0.1))
design.basis((5.0,))  # (3.00000, 1.00000)
design.variance_at((5.0,))  # 0.25
adapter.design_information_gain((1.7, 0.1))  # 2.04684
adapter.laplace_information_gain(study)  # 2.04684
abs(
    adapter.laplace_information_gain(study) / adapter.design_information_gain() - 1
) < 1e-10  # True


def noisy_chain(theta):
    return MeasurementChain(
        [
            ResponseStage(AffineResponse(theta[0], theta[1])),
            NoiseStage(WhiteNoise(math.exp(theta[2]))),
        ]
    )


q10 = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, -1.5, 0.5, 2.5, 1.5]
record = (
    noisy_chain((2.0, 0.5, math.log(0.4))).simulate(q10, 1.0, random.Random(3)).output
)
problem = NoiseInferenceProblem(
    noisy_chain,
    q10,
    record,
    prior_mean=(1.0, 0.0, -0.7),
    prior_sd=(1e6, 1e6, 1e6),
    step=1e-3,
)
fit = problem.map()
fit.theta  # (2.03412, 0.442573, -1.11513)
math.exp(fit.theta[2])  # 0.327873
fit.standard_deviations()  # (0.0638121, 0.110526, 0.223607)
1.0 / math.sqrt(2 * len(q10))  # 0.223607
cover = coverage_study(adapter, replications=60, level=0.9, seed=5)
cover.coverage  # (0.883333, 0.916667)
cover.nominal_mcse  # 0.0387298
cover.z_scores  # (-0.430331, 0.430331)
cover.mean_width  # (0.377607, 0.569984)
```

## 58. Integrals and peaks of a measured curve

A curve measured at `t_1 < .. < t_m` is a vector of correlated values, and
two numbers are read from it most often: its integral and its peak. The
integral by the trapezoid or Simpson rule is a linear functional `w^T y` of
the samples, so with the full sample covariance `S` its variance is exactly
`w^T S w`, two such integrals have covariance `w_1^T S w_2`, and an integral
has covariance `S w` with the samples. Treating correlated samples as
independent understates the result: the shared term of a common reference
does not average out. The error of the quadrature rule itself (the trapezoid
rule is exact for lines, Simpson for cubics) is a separate deterministic term
and is not in the variance.

The peak is the sample maximum, refined by the parabola through the maximum
and its two neighbours. The vertex time and value are nonlinear in three
samples; their first-order sensitivities are derived here and give a 2 x 2
covariance of time and value from the 3 x 3 block of `S`. The result is
conditional on the selected sample: when the noise is large enough to move the
maximum to a neighbour, only the Monte Carlo check (`peak_monte_carlo`, which
re-selects the maximum in every draw) shows it. The interpolation is refused,
and the reason stated, for a tie of the maximum, a maximum at the end of the
record and a triplet that is not concave; the sample maximum and its
uncertainty are still returned.

```python
from uncertis.uq import (
    functional_cross_covariance,
    integral_of_curve,
    peak_of_curve,
    simpson_weights,
    trapezoid_weights,
)

t = [0.0, 0.5, 1.0, 1.5, 2.0]
y = [1.0, 2.7, 3.1, 2.2, 0.4]
S = [[0.04 * 0.5 ** abs(i - j) for j in range(5)] for i in range(5)]
trap = integral_of_curve(t, y, S)
simp = integral_of_curve(t, y, S, rule="simpson")
cross = functional_cross_covariance(trapezoid_weights(t), simpson_weights(t), S)
pk = peak_of_curve(t, y, S)
tie = peak_of_curve([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 3.0, 1.0])
edge = peak_of_curve([0.0, 1.0, 2.0], [1.0, 2.0, 3.0])
trap.value  # 4.35
trap.standard_uncertainty  # 0.278949
simp.value  # 4.53333
simp.standard_uncertainty  # 0.286986
cross  # 0.079375
pk.time  # 0.903846
pk.value  # 3.12404
pk.time_uncertainty  # 0.0525929
pk.value_uncertainty  # 0.197762
pk.covariance[0][1]  # 0.00171234
tie.interpolated  # False
edge.flags  # ('boundary',)
```

The integral weights, the cross-covariances and the parabolic peak are
recorded as [EQ-MEAS-GUM-027] to [EQ-MEAS-GUM-029].

## 59. Theo1 deviation and ARX identification

Theo1 is a two-sample stability estimator that uses every phase triple of a
record up to an averaging factor close to the record length; its effective
averaging time is `0.75 m tau0`. `theo1_estimate` takes phase data,
`theo1_from_frequency` takes fractional frequency data. The normalization is
the one that gives white frequency noise the Allan variance as its expected
value, which NIST SP 1065 (Section 5.2.15) prints as a property; the printed
equation itself is not legible in the text read. An even `m` below 10 is
computed but flagged. Theo1 is biased for every noise type except white FM;
`theo1_bias(alpha, m)` is the handbook's empirical factor
`AVAR / Theo1 = a + b / m^c` (Table 12, `alpha` = 2 W PM, 1 F PM, 0 W FM, -1 F
FM, -2 RW FM) and `theo1_bias_corrected` applies it, which needs the noise
type. `theo1_edf(alpha, N, m)` gives the handbook's empirical degrees of
freedom (Table 3, `r = 0.75 m`); the caller may pass it as `edf` to the
interval functions.

`arx_fit` identifies `y_t + a_1 y_(t-1) + ... = b_1 u_(t-k) + ... + e_t` by
linear least squares with a Householder QR, returns the parameter covariance
`s^2 (Phi^T Phi)^-1`, Student-t intervals, and refuses a regression matrix of
deficient rank with the names of the dependent columns. The verdict
`fit.stable` is a Schur-Cohn test of the estimated denominator and concerns
the point estimate only. The estimate is consistent only for a white
equation error.

```python
import random
from uncertis.measurement import (
    arx_fit,
    theo1_bias,
    theo1_bias_corrected,
    theo1_edf,
    theo1_estimate,
    theo1_from_frequency,
)

phase = [0.0, 1.0, 3.0, 2.0, 5.0]
rng = random.Random(1)
u = [rng.gauss(0.0, 1.0) for _ in range(200)]
y = []
for t in range(200):
    prev = y[t - 1] if t else 0.0
    drive = u[t - 1] if t else 0.0
    y.append(0.7 * prev + 0.5 * drive + rng.gauss(0.0, 0.1))
fit = arx_fit(y, u, 1, 1, 1)
freq = [rng.gauss(0.0, 1.0) for _ in range(400)]
est = theo1_from_frequency(freq, 1.0, 20)

theo1_estimate(phase, 1.0, 2).variance  # 2.88889
theo1_estimate(phase, 1.0, 4).variance  # 0.375
theo1_estimate(phase, 1.0, 4).tau  # 3
est.variance  # 0.0749172
theo1_bias(0, 20)  # 1
theo1_bias(2, 20)  # 0.313265
theo1_edf(0, 401, 20)  # 97.7907
theo1_bias_corrected(est, 0)  # 0.0749172
fit.a[0]  # -0.695347
fit.b[0]  # 0.500486
fit.standard_errors[0]  # 0.0100059
fit.residual_variance  # 0.00862052
fit.stable  # True
fit.intervals(0.95)[1][0]  # 0.48707
```

The Theo1 statistic, its bias factor and degrees of freedom and the ARX
fit are recorded as [EQ-MEAS-SIG-028] to [EQ-MEAS-SIG-033].

## 60. Calibrating a vector posterior and measuring its dependence on the prior

A posterior for several parameters can have correct marginals and a wrong
joint law, for instance when a sampler ignores the correlation between two
parameters. Simulation-based calibration for a vector parameter ranks every
component of a prior draw among the posterior draws of that component and
tests each rank sequence for uniformity; it also ranks a scalar test quantity
such as the joint log density, which depends on the whole vector. The tests
form one family, `d` components plus the quantity, and the family is
corrected by Bonferroni: a test is flagged when `m p < alpha`, with `m` the
family size stored in the result. `conjugate_mvn_sbc` runs this on a
multivariate normal model whose exact posterior is known and can distort it
on purpose (a scale on the standard deviations, a mean shift, the posterior
correlation removed). Below, the correlation is removed: both marginal tests
pass and the joint log density fails.

Prior sensitivity is measured by power scaling: the posterior of
`p(theta)^a p(y | theta)` for `a = 1` is the ordinary posterior, `a = 0` the
likelihood alone. For a normal prior and normal readings it is normal in
closed form, so its mean and standard deviation and their derivatives in `a`
are exact (`power_scaled_normal_posterior`). From draws of the `a = 1`
posterior, `power_scaling_importance` estimates the same derivatives through
`d E[f] / d a = Cov(f, log p(theta))` and the moments at another power by
importance weights `p(theta)^(a - 1)`, with Monte Carlo standard errors; the
two agree within those errors. The identity is derived here, not taken from a
published diagnostic.

```python
import random

from uncertis.measurement import (
    conjugate_mvn_sbc,
    power_scaled_normal_posterior,
    power_scaling_importance,
)

sbc = conjugate_mvn_sbc(
    prior_mean=(0.0, 0.0),
    prior_cov=((4.0, 3.6), (3.6, 4.0)),
    noise_cov=((4.0, 0.0), (0.0, 4.0)),
    observations=1,
    replications=800,
    draws=31,
    bins=16,
    seed=20261202,
)
diag = conjugate_mvn_sbc(
    prior_mean=(0.0, 0.0),
    prior_cov=((4.0, 3.6), (3.6, 4.0)),
    noise_cov=((4.0, 0.0), (0.0, 4.0)),
    observations=1,
    replications=800,
    draws=31,
    bins=16,
    seed=20261202,
    posterior_diagonal=True,
)
post = power_scaled_normal_posterior(
    prior_mean=0.0, prior_sd=1.5, noise_sd=1.0, observations=3, data_mean=0.8
)
rng = random.Random(20261202)
draws = [rng.gauss(post.mean, post.sd) for _ in range(40000)]
est = power_scaling_importance(draws, lambda t: -0.5 * (t / 1.5) ** 2, power=1.0)
sbc.family_size  # 3
sbc.flagged  # False
diag.flagged_tests  # (2,)
diag.components[0].p_value  # 0.809557
diag.quantity.p_value  # 2.20345e-35
post.dmean  # -0.0899063
est.dmean  # -0.088616
est.dmean_mcse  # 0.000831471
post.dsd  # -0.0347623
est.dsd  # -0.0338968
```

The vector rank test and the power-scaled posterior are recorded as
[EQ-MEAS-FUS-018] and [EQ-MEAS-FUS-019].

## 61. Bayesian calibration and the next calibration level in the campaign

Two stages of `ExperimentCampaign` read the straight-line calibration it
already fits in a Bayesian way. `infer_bayesian` takes the calibration-role
records (never the held-out ones), an explicit prior on
`(intercept, slope)` with a noise variance, and stores the
normal-inverse-gamma posterior with the prior in the event
([EQ-WF-CAMPAIGN-001]). The posterior covariance is `b_n / (a_n - 1) V_n`; as
the prior scale grows and the shape and rate shrink, the posterior mean tends to
the least-squares line and the covariance to its residual-scale covariance, so
the agreement with the frequentist fit is a number in the record (here the
slope ratio of the covariances is 1 to the digits shown). An informative prior
that disagrees with the data is stored with its weight (the trace of its
precision relative to the data's) and is not refused.

`search_design` ranks a finite set of candidate next levels on top of a stored
posterior ([EQ-WF-CAMPAIGN-002]), by the information gain
`1/2 log(1 + phi' V_n phi)` of one more run or by the posterior variance of a
stated goal, with a plug-in noise variance that is recorded. An unaffordable
candidate set gives "stop" and is recorded, as is a small gain; only invalid
inputs (a candidate outside the approved range, a repeated candidate, a
negative cost) are refused. Both stages are recomputed from their stored inputs
when the record is resumed ([EQ-WF-CAMPAIGN-003]), so a posterior edited after
the fact fails even with repaired hashes.

```python
import math
from uncertis.workflow import CampaignBudget, ExperimentCampaign, QCPolicy


def bench_csv(plan):
    rows = ["record_id,run_id,reference,indication,unit,session"]
    for run in plan["runs"]:
        z = 1.01 * run["level"] + 0.3 + 0.4 * math.sin(7.0 * run["position"])
        rows.append(
            f"R{run['position']:03d},{run['run_id']},{run['level']:g},{z:.5f},degC,S1"
        )
    return "\n".join(rows) + "\n"


campaign = ExperimentCampaign(
    "bench",
    objective={"target_u": 0.25},
    seed=2026,
    budget=CampaignBudget(cost=0.1),
    unit="degC",
    reference_unit="degC",
    synthetic=True,
)
campaign.assess_feasibility(sigma=1.0, shared_u=0.2, targets=(0.25, 0.20))
campaign.register_protocol(approved_by="supervisor", description="bench calibration")
plan = campaign.issue_plan(
    (10, 20, 30, 40, 50),
    3,
    validation_levels=(35,),
    validation_replicates=2,
    cost_per_run=0.002,
)
schema = ("record_id", "run_id", "reference", "indication", "unit", "session")
campaign.ingest(bench_csv(plan), plan_id="P1", schema=schema)
campaign.review_quality(QCPolicy())
ols = campaign.calibrate()["fit"]
flat = campaign.infer_bayesian(
    prior_mean=(0.0, 0.0),
    prior_scale=((1e8, 0.0), (0.0, 1e8)),
    prior_shape=1e-8,
    prior_rate=1e-8,
    label="flat",
)
informative = campaign.infer_bayesian(
    prior_mean=(0.0, 1.0),
    prior_scale=((1.0, 0.0), (0.0, 0.01)),
    prior_shape=3.0,
    prior_rate=0.4,
    label="informative",
)
ols["slope"]  # 1.01118
flat["slope"]  # 1.01118
flat["frequentist"]["covariance_ratio"][1][1]  # 1.00000
informative["slope"]  # 1.01252
informative["prior_weight"]  # 0.00611565
search = campaign.search_design(candidates=(0.0, 30.0, 50.0, 80.0))
search["chosen"]  # 80
search["ranking"][0]["information_gain"]  # 0.278334
goal = campaign.search_design(
    candidates=(0.0, 30.0, 50.0, 80.0),
    criterion="goal_variance",
    goal=(1.0, 35.0),
    cost_per_run=0.05,
)
goal["chosen"]  # 80
goal["baseline_goal_variance"]  # 0.00776799
goal["ranking"][0]["goal_variance"]  # 0.00637009
resumed = ExperimentCampaign.from_json(campaign.to_json())
resumed.head_sha256 == campaign.head_sha256  # True
```

The flat prior reproduces the least-squares slope and covariance; the tight
prior pulls the slope to its centre at 6 per mille of the data's precision. The
largest level is the most informative next run for the line and for the
prediction at 35 degC, and the same record resumes to the same head hash.

## 62. Gain-estimator studies and structured covariance

Two experimental research directions, with no novelty claim. The first
measures how well a Monte Carlo estimate of the expected information gain of a
design behaves when the exact value is known. The model is linear-Gaussian
with a shared offset. `eig_budget_study` runs the nested estimator, or the
Laplace value, over seeded replications at each `(outer, inner)` budget. It
reports the bias with its Monte Carlo standard error, the sample variance, the
mean squared error about the closed form and that error times the forward-model
evaluations of one run, the cost-normalized error. `log_log_slope` describes
how a measured error changes with a budget, and `design_ranking_probability`
estimates how often the estimate orders two designs as the closed forms do,
with independent or common random numbers. The slopes and probabilities are
measurements at the stated budgets and seed. They are not rate theorems. The
nested-estimator paper (Rainforth et al. 2018, read from a text extraction of
its main text) states a mean squared error of order `1 / N + 1 / M` for a
Lipschitz function (Theorem 1, PDF page 3) and a bound with a `1 / M^2` term
for twice continuously differentiable functions (Theorem 3, PDF page 4; its
constants are garbled in the extraction and are not quoted). The `1 / M^2`
term corresponds to a bias of order `1 / M`, a slope of -1; that reading is an
inference, and the logarithm of the gain does not satisfy the theorem's
assumptions on `(0, inf)`. The measured slope of the bias below, -1.178 with
standard error 0.109 from three budgets, is 1.6 standard errors from -1: it
does not contradict the stated order and does not confirm it. The Laplace value of a linear model is exact, so it is a
useful comparator only for a nonlinear model.

The second wraps three covariance structures behind one interface, with
`apply`, `solve`, `log_det`, `diagonal` and `to_dense`. A diagonal plus low rank
uses the Woodbury solve and the matrix determinant lemma. A block-diagonal
matrix uses one Cholesky factor per block. A symmetric Toeplitz matrix uses the
Levinson recursion, whose prediction-error variances also give the
log-determinant. Each is checked against a dense Cholesky to 1e-10 on small
cases. `goal_variance` gives `g' Sigma g` of a linear goal through the
structure, and `covariance_trace_estimate` estimates `tr(Sigma)` or
`tr(Sigma^-1)` with Rademacher probes and a sample standard error that covers
the probe sampling only. A matrix that is not positive definite is refused, not
regularized.

```python
from uncertis.measurement.design import (
    MeasurementAwareDesignProblem,
    design_ranking_probability,
    eig_budget_study,
    log_log_slope,
)
from uncertis.measurement import (
    SymmetricToeplitz,
    covariance_trace_estimate,
    diagonal_plus_low_rank,
    exact_trace,
    goal_variance,
)

problem = MeasurementAwareDesignProblem(((0.0,),), lambda x: (1.0,))
five = [(0.0,)] * 5
study = eig_budget_study(
    problem,
    five,
    ((4.0,),),
    [(40, 1), (40, 4), (40, 16)],
    offset_variance=0.5,
    replications=16,
    seed=7,
)
slope = log_log_slope([1.0, 4.0, 16.0], [row.bias for row in study.rows])
ranking = design_ranking_probability(
    problem,
    [(0.0,)],
    five,
    ((4.0,),),
    outer=40,
    inner=6,
    offset_variance=0.5,
    replications=60,
    seed=11,
    coupled=True,
)
ar1 = SymmetricToeplitz([0.8 * 0.7**k / (1.0 - 0.49) for k in range(12)])
shared = diagonal_plus_low_rank([1.0, 2.0, 3.0], [(1.0,), (1.0,), (1.0,)], [4.0])
trace = covariance_trace_estimate(ar1, kind="precision", probes=300, seed=5)

study.exact  # 0.952119
study.rows[0].bias  # 5.07211
study.rows[2].bias  # 0.193663
study.rows[2].cost_normalized_mse  # 358.181
slope.slope  # -1.17774
ranking.probability  # 0.983333
ar1.log_det()  # -2.00438
goal_variance(ar1, [1.0 / 12.0] * 12)  # 0.573636
goal_variance(shared, [1.0 / 3.0] * 3)  # 4.66667
exact_trace(ar1, kind="precision")  # 21.125
trace.estimate  # 21.0083
```

The estimator study is recorded as [EQ-MEAS-DES-024] to [EQ-MEAS-DES-026]
and the structured covariances as [EQ-MEAS-COV-001] to [EQ-MEAS-COV-004].

## 63. Assurance for posterior-probability, width and decision-loss criteria

Assurance is the prior expectation of the probability of success. The z-test rejection is one success criterion; `measurement.design.power.assurance` adds three more for the mean of normal readings with known standard deviation, with the design prior (what the planner believes) kept apart from the analysis prior (what the analysis will use; an infinite standard deviation is the flat prior). Under the design prior the posterior mean is normal, so "the posterior probability of `theta > theta_0` exceeds `gamma`" is one normal probability. The width of a credible interval does not depend on the data when the standard deviation is known, so its assurance is zero or one and the sample size is a threshold; for an unknown standard deviation the width of the t interval is random through the sample variance, whose scaled law is chi-square, and the probability is evaluated at a planning value. For a two-action linear loss the expected loss of the action the analyst would choose is increasing then decreasing in the posterior mean, so success is two tails found by bisection. `NormalMeanPriors` carries both priors; each criterion has a seeded simulation of whole studies with a binomial standard error, and a sample-size search scans every size and reports whether the curve was monotone. The assurance is a probability averaged over the design prior; it is not the power at any one effect.

```python
from uncertis.measurement.design import (
    NormalMeanPriors,
    decision_loss_assurance,
    decision_loss_sample_size,
    posterior_probability_assurance,
    posterior_probability_sample_size,
    unknown_variance_width_assurance,
    unknown_variance_width_sample_size,
    width_assurance,
    width_sample_size,
)

priors = NormalMeanPriors(0.5, 0.3, 1.0, 0.0, 2.0)
flat = NormalMeanPriors(0.0, 0.0, 2.0)
posterior_probability_assurance(priors, 20, gamma=0.9)  # 0.714188
decision_loss_assurance(priors, 20, max_loss=0.02, cost_false_go=2.0)  # 0.737145
width_assurance(flat, 62, 1.0)  # 1
width_assurance(flat, 61, 1.0)  # 0
unknown_variance_width_assurance(1.0, 30, 0.8)  # 0.733325
posterior_probability_sample_size(priors, 0.8, gamma=0.9).n  # 37
decision_loss_sample_size(priors, 0.85, max_loss=0.02, cost_false_go=2.0).n  # 38
width_sample_size(flat, 1.0, 0.8).n  # 62
unknown_variance_width_sample_size(1.0, 0.8, 0.9, n_max=200).n  # 35
unknown_variance_width_sample_size(1.0, 0.8, 0.9, n_max=200).monotone  # False
```

The three criteria and the sample-size scan are recorded as
[EQ-MEAS-PLAN-018] to [EQ-MEAS-PLAN-021].

## 64. Betting and empirical-Bernstein confidence sequences, and a t e-process

A confidence sequence is an interval after every observation that covers the
parameter at all sample sizes at once, so it may be read after each new
reading and at any stopping rule. For readings in `[0, 1]`
(`uncertis.measurement.design.sequential.betting`) three constructions are available, all
from Waudby-Smith and Ramdas. The predictable plug-in Hoeffding sequence
needs only the range. The predictable plug-in empirical-Bernstein sequence
adapts to the spread of the data and has a closed form: the centre is the
bet-weighted mean and the half-width is `(ln(2/alpha) + sum of penalties) /
sum of bets`. The hedged capital sequence turns the question into a game: for
each candidate mean `m` a bettor wins capital by wagering that the mean is
above or below `m`, and `m` stays in the set while the capital is below
`1/alpha`. That set has no closed form, so it is found on a grid of
candidate means (default 1001 points, cost proportional to `n` times the grid
size) and widened by one grid cell at each end, which keeps the coverage
guarantee and costs at most `2/g` of width. All bets at step `t` use only the
earlier readings. With `horizon = n` the same functions give the fixed-time
interval, valid at the planned `n` only.

For a Gaussian mean with unknown variance, `gaussian_t_log_e_process` is the
scale-invariant t-test martingale of Wang and Ramdas (Theorem 4.9): it is a
test martingale for every variance, on the filtration of the readings divided
by the first reading, and `gaussian_t_confidence_sequence` is the set where it
stays below `1/alpha`, in closed form. The sequence is the whole line at
`n = 1` and for the first few readings when `c` is small. For a planned sample
size, `gaussian_t_tuning_scale(n, alpha)` gives the closed-form scale `c` of the
paper's equation (38), which approximately (not exactly) minimises the radius.

```python
from uncertis.measurement.design import (
    empirical_bernstein_confidence_sequence,
    gaussian_t_confidence_sequence,
    gaussian_t_log_e_process,
    hedged_capital_confidence_sequence,
    hoeffding_confidence_sequence,
)

x = [0.15 + 0.3 * ((37 * i) % 101) / 100 for i in range(200)]
hoeff = hoeffding_confidence_sequence(x, 0.05)
bernstein = empirical_bernstein_confidence_sequence(x, 0.05)
hedged = hedged_capital_confidence_sequence(x, 0.05, grid_size=1000)
y = [1.8, 2.6, 1.1, 3.4, 2.2, 0.9, 2.9, 1.7]
tcs = gaussian_t_confidence_sequence(y, 0.05, c=1.0)
hoeff.interval()  # (0.18345, 0.41296)
bernstein.interval()  # (0.260013, 0.339812)
hedged.interval()  # (0.28, 0.328)
hoeff.widths[-1]  # 0.229509
bernstein.widths[-1]  # 0.0797996
hedged.widths[-1]  # 0.048
sum(x) / len(x)  # 0.300135
tcs.interval(1)  # (-inf, inf)
tcs.interval()  # (0.77034, 3.37966)
gaussian_t_log_e_process(y, 0.0, c=1.0)[-1]  # 4.79473
gaussian_t_log_e_process(y, 2.0, c=1.0)[-1]  # -1.06842
```

The last two lines read the e-process at two null values: the first is above
`ln(1/0.05) = 2.99573`, so the null mean 0 is rejected, the second is below
it, so the mean 2 is kept; this is the same statement as the interval.
(Block run in this session: every value above was printed by the harness that
evaluates the bare expressions, `PYTHONPATH=src`.)

The bets, the three confidence sequences, the t e-process and its tuning
are recorded as [EQ-MEAS-PLAN-030] to [EQ-MEAS-PLAN-035].

## 65. Joint tests on multiply imputed data

`rubin_pool_vector` pools a vector estimand, but a block of coefficients (the
dummy variables of one categorical predictor, say) needs a joint test.
`multivariate_wald_d1` is the pooled multivariate Wald test of van Buuren
(2018, section 5.3.1). Because the between-imputation covariance `B` is
unstable for small `m` (and rank deficient for `m <= k`), it uses the
proportional total variance of Li, Raghunathan and Rubin, `(1 + r_1) U_bar`
with `r_1 = (1 + 1/m) trace(B U_bar^-1) / k`, so only `U_bar` is inverted. The
statistic `D_1` is referred to an `F` law with `k` and `nu_1` degrees of
freedom (equation 5.4). `components` tests a subset of the parameters. When
only chi-square statistics from the repeated analyses are available,
`pool_chi_square_d2` combines them (equations 5.6 to 5.9); it needs `m > 20`
to have reasonable power. `nu_1` is the large-sample value: the small-sample
correction of Reiter (2007), recommended for `n < 100`, is not implemented.

```python
from uncertis.measurement import (
    multivariate_wald_d1,
    pool_chi_square_d2,
    rubin_pool_vector,
)

estimates = [(1.2, 0.4), (0.8, 0.9), (1.6, 0.2), (1.0, 0.7), (1.4, 0.5)]
identity = ((0.25, 0.05), (0.05, 0.16))
pooled = rubin_pool_vector(estimates, [identity] * 5)
wald = multivariate_wald_d1(pooled)
pooled.estimate[0]  # 1.2
wald.relative_increase  # 0.676
wald.statistic  # 1.89737
wald.df_denominator  # 21.7994
wald.p_value  # 0.173913
only_first = multivariate_wald_d1(pooled, components=(0,))
only_first.statistic  # 3.89189
only_first.p_value  # 0.055822
chi_square = [7.1, 4.2, 9.8, 5.5, 6.9, 8.3, 3.9, 7.7, 6.1, 5.0]
combined = pool_chi_square_d2(chi_square, 2)
combined.statistic  # 2.64281
combined.relative_increase  # 0.150629
combined.df_denominator  # 426.567
combined.p_value  # 0.0723258
```

The two pooled tests are recorded as [EQ-MEAS-QC-030] to
[EQ-MEAS-QC-032].

## 66. Greenhall degrees of freedom for stability variances

The chi-square interval of an Allan-type deviation needs the equivalent degrees
of freedom `edf = 2 (E V)^2 / var V` of its estimator `V`. SP 1065 prints
approximations only for the overlapping Allan variance (Table 5), and the
moment-matched value of an earlier section depends on the estimator's quadratic
form. `greenhall_riley_edf` implements the algorithm of Greenhall and Riley
(2004) for the first-difference, Allan, Hadamard, modified Allan (and, with the
same edf, time) and modified Hadamard variances, for the overlapped and the
nonoverlapped estimator, for the seven power-law noises (`alpha` = 2 white PM
down to -4 random-walk FM). The caller chooses the noise type, as in the paper.

The edf is computed from the autocovariance `s_z` of the d-th difference through
`1 / edf = (1 / M) [1 + 2 sum (1 - j / M) s_z^2(j / S) / s_z^2(0)]`, where
`M` is the number of summands (`M = 1 + floor(S (N - L) / m)`, `L = m / F + m d`),
`F = 1` for a modified and `F = m` for an unmodified variance, and `S = m` for
the overlapped estimator. `version="simplified"` truncates this sum at
`(d + 1) S` terms; the default `version="full"` follows the paper's four cases:
the sum when it has at most `j_max = 100` terms, otherwise the limiting forms
`(1 / r)(a0 - a1 / r)` with the coefficient tables of the paper (`r = M / S`),
and for unmodified white PM an exact closed form. The paper puts the accuracy
of the table forms at a few percent; the tests find at most 2 % against the
truncated sum. The result records `M`, `J` and the branch used.

The new edf differs from the older ones at small averaging factors because the
paper models the phase as a first difference of a power-law process: for
overlapped Allan, white FM, `N = 1025` the algorithm gives 800.8 at `m = 1`
against 681.8 from SP 1065 Table 5, and they agree to a few percent from
`m = 64`. For white PM the two routes (the covariance of the filtered phase
samples and the algorithm) agree to 1e-9, and the modified-Allan values of NIST
1436 Table 4 (45 rows) are reproduced to the printed digits. Use the edf with
`allan_confidence_interval(deviation, edf)`.

```python
from uncertis.measurement import (
    allan_confidence_interval,
    allan_edf,
    greenhall_riley_edf,
    stability_variance_edf,
)

oavar = greenhall_riley_edf(0, 2, 8, 1025)
oavar.edf  # 170.016
oavar.n_terms  # 1009
oavar.branch  # case 2: sum
allan_edf(1025, 8, 0)  # 186.364
greenhall_riley_edf(0, 2, 1, 1025).edf  # 800.813
greenhall_riley_edf(0, 2, 64, 1025).branch  # case 2: table
greenhall_riley_edf(0, 2, 8, 1025, version="simplified").edf  # 170.016
greenhall_riley_edf(0, 2, 8, 1025, overlapped=False).edf  # 86.1307
stability_variance_edf("mvar", 2, 1, 1025).edf  # 526.379
stability_variance_edf("tvar", 2, 16, 1025).edf  # 78.9603
stability_variance_edf("hvar", 0, 8, 1025).edf  # 143.123
allan_confidence_interval(0.0912871, oavar.edf)  # (0.0867143, 0.0966689)
```

The algorithm and its special cases are recorded as [EQ-MEAS-SIG-040]
to [EQ-MEAS-SIG-044].

## 67. Noninferiority for proportions and meta-regression

A noninferiority claim for a response rate compares a test and a control
group against a margin fixed before the data: with higher better, the null
is that the test proportion is lower than the control proportion by at
least the margin. `score_difference_test` is the Farrington-Manning score
test: the variance of the difference is evaluated at the maximum-likelihood
proportions that satisfy the null (the root of a cubic, chosen by the
likelihood; the tables with all responders or none have closed forms), and
the interval inverts the same statistic, so the test and the interval
always agree about the margin. `difference_interval` adds the Wald,
Agresti-Caffo, Hauck-Anderson and Newcombe intervals, and
`exact_likelihood_score_test` replaces the normal law of the score by exact
binomial probabilities over all tables. A failed test is inconclusive, not
evidence of inferiority. The exact test visits every table in pure Python,
so it takes seconds for a few hundred patients per group. A ratio of
proportions is not covered.

`meta_regression` fits the mixed-effects model for study effects with known
variances and moderators: the residual heterogeneity `tau^2` by a moment,
maximum-likelihood or restricted maximum-likelihood estimate, the
coefficients by weighted least squares, the residual-heterogeneity statistic
`QE`, the omnibus test `QM` of the moderators and the Knapp-Hartung
adjustment with `t` and `F` reference laws. The BCG vaccine trials show the
use: latitude explains most of the heterogeneity of the log relative risk,
and the `tau^2` that remains is still not zero.

```python
from uncertis.measurement import (
    difference_interval,
    exact_likelihood_score_test,
    log_risk_ratio_effects,
    meta_regression,
    restricted_proportions,
    score_difference_test,
)

ni = score_difference_test(264, 328, 268, 317, 0.10)
ni.z  # 1.98151
ni.p_value  # 0.0237668
ni.lower  # -0.0993471
ni.upper  # 0.0183146
ni.noninferior  # True
wald = difference_interval(264, 328, 268, 317, method="wald")
wald.lower  # -0.0990537
els = exact_likelihood_score_test(264, 328, 268, 317, 0.10)
els.p_value  # 0.0239269
els.lower  # -0.0994374
restricted_proportions(0, 10, 20, 20, 0.5)[0]  # 0.833333

y, v = log_risk_ratio_effects(
    [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
    [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
    [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
    [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
)
latitude = [44, 55, 42, 52, 13, 44, 19, 13, 27, 42, 18, 33, 33]
year = [1948, 1949, 1960, 1977, 1973, 1953, 1973, 1980, 1968, 1961, 1974, 1969, 1976]
pooled = meta_regression(y, v)
pooled.tau2  # 0.313243
pooled.coefficients[0]  # -0.714532
mixed = meta_regression(y, v, [latitude, year])
mixed.tau2  # 0.110785
mixed.coefficients[1]  # -0.0280113
mixed.qe  # 28.3251
mixed.qm_p_value  # 0.00223784
adjusted = meta_regression(y, v, [latitude], knapp_hartung=True)
adjusted.p_values[1]  # 0.00456505
```

The tests and the meta-regression are recorded as [EQ-MEAS-INT-019] to
[EQ-MEAS-INT-021].

## 68. Kenward-Roger tests for small mixed-model studies

Satterthwaite degrees of freedom (section on mixed models) treat one
contrast at a time and use the unadjusted covariance
`Phi = (X' Sigma^-1 X)^-1`. In a small unbalanced study `Phi`, evaluated at
estimated variance components, is biased and too small. The Kenward-Roger
adjustment (Halekoh and Hojsgaard 2014) replaces it by `Phi_A = Phi + 2
Lambda`, scales the Wald F statistic by a factor `lambda` and takes the
denominator degrees of freedom `m` from matching the approximate mean and
variance of the statistic to an `F(d, m)` law. `kenward_roger_test` accepts
one contrast row or a restriction matrix `L` (dependent rows are dropped) and
an optional hypothesized coefficient vector. It needs a REML fit with every
variance component in the interior and refuses ML and boundary fits. On
balanced layouts it reproduces the classical exact test: the denominator
degrees of freedom of a balanced split plot are the ANOVA ones, and a joint
test in a balanced random-coefficient design is Hotelling's `T^2`. The cost
is dense in the number of observations, so use it for the small studies it
is meant for. The example below has five batches of unequal size.

```python
from uncertis.stats.inference import (
    fit_linear_mixed_model,
    kenward_roger_covariance,
    kenward_roger_test,
    random_effect,
)

batch = [0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4]
dose = [
    1.0,
    2.0,
    3.0,
    1.0,
    2.0,
    3.0,
    4.0,
    1.0,
    3.0,
    1.0,
    2.0,
    3.0,
    4.0,
    5.0,
    2.0,
    3.0,
    5.0,
]
y = [
    5.1,
    5.9,
    6.4,
    4.2,
    5.3,
    5.8,
    6.9,
    5.6,
    6.8,
    4.8,
    5.1,
    6.2,
    6.6,
    7.7,
    5.0,
    5.9,
    7.4,
]
rows = [[1.0, d] for d in dose]
fit = fit_linear_mixed_model(
    rows, y, random_effect(batch, name="batch"), column_names=["(Intercept)", "dose"]
)
kr = kenward_roger_test(fit, [0.0, 1.0])
adjusted = kenward_roger_covariance(fit)
fit.coefficients[1]  # 0.745265
fit.degrees_of_freedom[1]  # 11.0816
kr.denominator_df  # 11.2332
kr.scaling  # 1
kr.statistic  # 348.668
kr.p_value  # 8.24299e-10
adjusted[1][1] / fit.covariance[1][1]  # 1.01418
fit.test_contrast([0.0, 1.0]).p_value  # 9.29623e-10
```

The adjusted covariance and the scaled F test are recorded as
[EQ-LMM-009].

## 69. Reading a digital calibration certificate and reviewing a calibration interval

A digital calibration certificate is an XML file. `measurement.traceability.dcc_io` reads the numerical results of one (the `si:real` quantities under `dcc:measurementResults`: name or reference type, value, unit text, expanded uncertainty, coverage factor and coverage probability) and writes the same subset. It refuses any DOCTYPE or entity declaration, limits the size, keeps the unit as text and counts the quantities it does not read. The writer has no administrative data, so its output is a test input and not a certificate. The element names come from one public example certificate (schema version 3.2.1) read as text; the schema was not read.

`measurement.traceability.calibration_intervals` implements the rules of ILAC-G24:2007 / OIML D 10:2007 section 3 that state a decision: the staircase of Method 1 (extend the interval when the as-found error is within about 80 % of the maximum permissible error, shorten it when it is outside), the same rule in hours of use and the return at a specified indicator value (Method 3), and a full calibration after an in-service check outside the error (Method 4). The guide gives no extension or reduction factor, so you supply them together with a minimum and a maximum interval; between 80 % and 100 % of the error the interval is kept, which is a reading of the text. The control-chart method (Method 2) and the statistical approaches (Method 5) are described without a formula and are not implemented; `OIML_D10_METHODS` says so. Only the 2007 English text was read. Every result is a recommendation for a person to review.

```python
from uncertis.measurement import (
    DccQuantity,
    check_trigger,
    read_dcc,
    staircase_history,
    usage_status,
    write_dcc,
)

quantities = [
    DccQuantity(
        5.0004,
        r"\gram",
        ref_type="basic_measuredValue",
        group_name="Conventional mass",
        subject="item1",
        expanded_uncertainty=0.0006,
        coverage_factor=2.0,
        coverage_probability=0.95,
    )
]
text = write_dcc(quantities)
doc = read_dcc(text)
measured = doc.select(ref_type="basic_measuredValue")[0]
measured.value  # 5.0004
measured.expanded_uncertainty  # 0.0006
measured.standard_uncertainty()  # 0.0003
doc.quantities == tuple(quantities)  # True
steps = staircase_history(
    [0.3, 0.5, 0.7, 1.3, 0.9],
    1.0,
    12.0,
    extend_factor=1.5,
    shorten_factor=0.5,
    minimum=3.0,
    maximum=24.0,
)
[s.interval_after for s in steps]  # [18.0, 24.0, 24.0, 12.0, 12.0]
[s.action.value for s in steps]  # ['extend', 'extend', 'extend', 'shorten', 'keep']
usage_status(450.0, 500.0).remaining  # 50.0
trigger = check_trigger([0.2, -0.5, 1.1, 0.4], 1.0, times=[0, 10, 30, 40])
trigger.first_index  # 2
trigger.largest_ratio  # 1.1
```

The certificate subset and the interval rules are recorded as
[EQ-MEAS-TRC-008] to [EQ-MEAS-TRC-010].

## 70. Leap seconds, calendar strings and rotations

`measurement.frames.leap_seconds` ships the IANA copy of the IERS leap-second list as
Python data: 28 rows from 10 s on 1972-01-01 to 37 s on 2017-01-01, the
expiry 2027-06-28 and the hash line as printed. A date before 1972 or on or
after the expiry is refused; nothing is extrapolated. `parse_iso8601_utc`
reads `YYYY-MM-DDThh:mm:ss[.f]Z` and accepts `23:59:60` only on the 27 days
that end with an inserted second; a local time without an offset and a
non-zero offset are errors with the reason. A synthetic table built with
`allow_negative=True` shows how a negative leap second is handled (the removed
UTC second is refused); none has occurred.

`measurement.frames.rotations` adds unit quaternions (product, conjugate, rotation of
a vector, matrix in both directions, Z-Y-X Euler angles that refuse gimbal
lock), a `FrameGraph` that composes labelled links along a path and refuses a
loop that does not close or a missing link, and the first-order covariance of
a rotated vector when the rotation has a small-angle error.

```python
import math
from datetime import date

from uncertis.measurement import (
    FramedVector,
    FrameGraph,
    Quaternion,
    rotate_with_attitude_uncertainty,
    tai_minus_utc,
    utc_text_to_tai,
)

tai_minus_utc(date(2017, 1, 1))  # 37
tai_minus_utc(date(1972, 7, 1))  # 11
leap = utc_text_to_tai("2016-12-31T23:59:60Z").seconds
leap - utc_text_to_tai("2016-12-31T23:59:59Z").seconds  # 1
utc_text_to_tai("2017-01-01T00:00:00Z").seconds - leap  # 1
q = Quaternion.from_euler_zyx(math.pi / 2, 0.0, 0.0)
round(q.rotate((1.0, 0.0, 0.0))[1], 6)  # 1
round(q.to_euler_zyx()[0], 6)  # 1.57080
g = FrameGraph()
links = (
    g.add(q.to_frame_rotation("body", "nav")),
    g.add(
        Quaternion.from_axis_angle((1.0, 0.0, 0.0), 0.1).to_frame_rotation("nav", "map")
    ),
)
round(g.transform("body", "map").matrix[0][1], 6)  # -1
s_theta = ((1e-4, 0.0, 0.0), (0.0, 1e-4, 0.0), (0.0, 0.0, 4e-4))
out = rotate_with_attitude_uncertainty(
    q, FramedVector((10.0, 0.0, 0.0), "body", "m"), s_theta, "nav"
)
round(math.sqrt(out.covariance[0][0]), 6)  # 0.2
round(math.sqrt(out.covariance[2][2]), 6)  # 0.1
```

The leap-second table, the calendar strings, the quaternions, the frame
graph and the attitude covariance are recorded as [EQ-MEAS-TIME-010] to
[EQ-MEAS-TIME-016].

## 71. Standard errors of the structural line and a Bayesian errors-in-variables line

The structural line of section 46 (`structural_line_fit`) gives the slope and
the intercept without an uncertainty. `structural_standard_errors` supplies it:
the maximum-likelihood estimates are a closed-form function of the five sample
moments (the two means and the centred second moments divided by `n`), the
moments of normal pairs have a known asymptotic covariance, and the delta
method turns the two into a covariance of `(a, b, mu, s, vx, vz)`. For a known
variance ratio this is exactly the inverse Fisher information of the bivariate
normal law, which the tests compute separately from analytic derivatives and
match to 6e-9. The covariance is asymptotic. `structural_bootstrap` resamples
the pairs and refits, counting the resamples that cannot be fitted instead of
replacing them, and `structural_se_study` simulates both on data drawn from the
model. In the checks behind this section the delta interval covers 0.948 of
3000 simulated data sets at `n = 300` (Monte Carlo standard error 0.004), and
at `n = 20` with a known ratio it covers 0.935 (standard error 0.0045, 3.8
standard errors below 0.95) because its standard error is 7 percent too small;
the bootstrap standard error is not.

`bayesian_eiv_line` is the same structural model with the error variances
stated and the latent reference values `xi_i` sampled: a Gibbs sampler whose
five blocks (every `xi_i`, the pair `(a, b)`, `mu`, `s`) are conjugate normal or
inverse-gamma, so no tuning is needed. The prior is a declared input
(`EivPrior`, stored with the result) and a flat prior on the latent values is
not offered. The summary reports the effective sample size and the Monte Carlo
standard error of each posterior mean. The credible interval is a credible
interval: `bayesian_eiv_coverage_study` measures how often it contains the
true slope at a fixed truth, with its binomial standard error and the prior
it used (0.9425 of 400 data sets of 20 points, standard error 0.0116).

```python
from uncertis.measurement import (
    EivPrior,
    bayesian_eiv_line,
    structural_bootstrap,
    structural_standard_errors,
)

x = [1.0, 2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 7.9]
z = [1.3, 2.0, 3.2, 3.9, 5.3, 5.9, 6.8, 8.1]
se = structural_standard_errors(x, z, u_x=0.3, u_z=0.3)
boot = structural_bootstrap(x, z, u_x=0.3, u_z=0.3, replications=400, seed=4)
prior = EivPrior(10.0, 10.0, 0.0, 10.0, 1.0, 1.0)
post = bayesian_eiv_line(x, z, 0.3, 0.3, prior, iterations=5000, burn_in=500, seed=3)
summary = post.summary("slope")
se.estimates[0]  # 0.973055
se.std_errors[0]  # 0.0656130
se.wald_interval("slope")[0]  # 0.844456
se.wald_interval("slope")[1]  # 1.10165
boot.std_errors[0]  # 0.0438886
boot.failed  # 0
boot.percentile_interval("slope")[0]  # 0.888881
boot.percentile_interval("slope")[1]  # 1.05589
summary.mean  # 0.984946
summary.sd  # 0.0671975
summary.lower  # 0.860498
summary.upper  # 1.12159
summary.ess  # 1655.53
```

The three intervals all contain the maximum-likelihood slope 0.973055; with
eight points none of them is a calibrated statement, and the simulations above
are the check at larger `n`.

The delta-method covariance, the bootstrap and the Gibbs sampler are
recorded as [EQ-MEAS-CAL-030] to [EQ-MEAS-CAL-033].

## 72. Crossover designs, orthogonal Latin squares and resolvability

A crossover trial gives each subject the treatments in sequence, so a
treatment effect is confounded with the carryover of the previous treatment
unless the sequences are chosen with care. A Williams design uses `t`
sequences for an even number of treatments and `2 t` for an odd one, and every
treatment is followed by every other treatment equally often, so direct and
first-order carryover effects can both be estimated. `analyze_crossover`
fits the additive model with fixed subject and period effects and returns
effects that sum to zero, with exact variance factors (`Var = sigma^2 * factor`);
the estimates are exact for noise-free data. The same module builds complete
sets of mutually orthogonal Latin squares over GF(q) for the orders 3, 4, 5, 7,
8 and 9 (order 6 is refused, order 10 is not constructed by a finite field;
section 180 finds one by a search), turns them into
affine planes, and decides exactly whether a block design splits into
parallel classes.

```python
from uncertis.measurement.design import (
    affine_plane_from_mols,
    analyze_crossover,
    carryover_balance,
    check_mols,
    mols,
    resolvability,
    williams_design,
)

design = williams_design(4)
balance = carryover_balance(design)
tau = [0.5, -0.2, 0.1, -0.4]
lam = [0.3, 0.0, -0.1, -0.2]
y = [
    [5 + i + 0.5 * j + tau[a] + (lam[s[j - 1]] if j else 0) for j, a in enumerate(s)]
    for i, s in enumerate(design.sequences)
]
fit = analyze_crossover(design, y)
plane = affine_plane_from_mols(8)
resolution = resolvability(plane.blocks, plane.v)

design.sequences[1]  # (1, 2, 0, 3)
balance.pair_count  # 1
fit.df  # 3
fit.direct_difference(0, 1)[0]  # 0.700000
float(fit.direct_difference(0, 1)[1])  # 0.550000
float(fit.carryover_difference(0, 1)[1])  # 0.800000
len(mols(9))  # 8
check_mols(mols(9)).complete  # True
plane.parameters.b  # 72
resolution.parallel_classes  # 9
```

The Williams designs, the carryover model, the finite fields, the
orthogonal squares and the resolvability search are recorded as
[EQ-MEAS-DOE-030] to [EQ-MEAS-DOE-034].

## 73. ARMAX, output-error identification and IIR cascades

The ARX fit of section 59 is consistent only when the equation error is white.
Two structures remove that restriction. ARMAX adds a moving-average
polynomial `C` for the disturbance, `A(q) y = q^-k B(q) u + C(q) e`, and is
fitted by extended least squares: the unobservable innovations in the
regressor are replaced by the prediction errors of the current estimate and
the linear problem is solved again until the largest parameter change is
below a tolerance. The covariance is a sandwich built from the final
regressors and the Jacobian of the prediction error, because the regressors
contain estimated innovations. `armax_fit` refuses a run that does not
converge, an iterate whose `C` polynomial is not minimum phase, noise-free
data (the innovations carry no information, so `c` is not identifiable) and a
rank-deficient regressor. The output-error model `y = q^-k B / F u + e` has a
white measurement error instead; `output_error_fit` minimizes the simulation
error by Gauss-Newton from the ARX estimate and reports `s^2 (J^T J)^-1` from
the final sensitivity matrix. It simulates from rest, so a record that does not
start at rest needs a `discard` long enough to remove the transient.

A filter above second order is better kept as a cascade of second-order
sections than as one long polynomial. `sections_from_zpk` builds the sections
from zeros, poles and a gain; `cascade_frequency_response` returns the
response, its magnitude and phase and, given the covariance of the section
coefficients, their first-order standard uncertainties at the requested
frequencies. No filter is stabilized: the poles and a `stable` flag are
reported.

```python
import math
import random
from uncertis.measurement import (
    arx_fit,
    armax_fit,
    cascade_frequency_response,
    output_error_fit,
    sections_from_zpk,
)

rng = random.Random(2)
n = 4000
u = [rng.gauss(0.0, 1.0) for _ in range(n)]
e = [rng.gauss(0.0, 0.3) for _ in range(n)]
y = []
for t in range(n):
    previous = y[t - 1] if t >= 1 else 0.0
    y.append(
        0.7 * previous
        + 0.5 * (u[t - 1] if t else 0.0)
        + e[t]
        + 0.5 * (e[t - 1] if t else 0.0)
    )
arx = arx_fit(y, u, 1, 1, 1)
armax = armax_fit(y, u, 1, 1, 1, 1)
w = []
for t in range(n):
    previous = w[t - 1] if t >= 1 else 0.0
    w.append(0.8 * previous + 0.5 * (u[t - 1] if t else 0.0))
y_oe = [wt + rng.gauss(0.0, 0.5) for wt in w]
oe = output_error_fit(y_oe, u, 1, 1, 1)
poles = [0.6 + 0.5j, 0.6 - 0.5j, 0.7 + 0.2j, 0.7 - 0.2j]
gain = math.prod(abs(1 - p) ** 2 for p in (poles[0], poles[2])) / 16
secs = sections_from_zpk([-1.0] * 4, poles, gain)
sigma = [[1e-12 if i == j else 0.0 for j in range(10)] for i in range(10)]
resp = cascade_frequency_response(secs, (50.0, 150.0), 1000.0, sigma)

arx.a[0]  # -0.7633
armax.a[0]  # -0.709034
armax.b[0]  # 0.493911
armax.c[0]  # 0.505476
armax.minimum_phase  # True
armax.iterations  # 17
armax.intervals(0.95)[2][0] < 0.5 < armax.intervals(0.95)[2][1]  # True
oe.f[0]  # -0.799302
oe.standard_errors[1]  # 0.00328563
len(secs)  # 2
resp.magnitude[0]  # 0.926442
resp.magnitude_se[0]  # 0.000119514
resp.phase_se[1]  # 0.000108177
resp.stable  # True
```

The ARX estimate of the denominator coefficient is biased (about -0.763
against the true -0.7) because the disturbance is coloured, while ARMAX
recovers it and covers the true `c`. The sections are never repaired: an
unstable cascade is reported as unstable and its response is still computed.

The two identification methods and the cascade propagation are recorded
as [EQ-MEAS-SIG-050] to [EQ-MEAS-SIG-055].

## 74. Nonlinear smoothing and robust fusion with estimated tails

Two additions to the fusion chapter. `unscented_rts_smoother` runs the
additive-noise unscented Kalman filter and then the unscented
Rauch-Tung-Striebel smoother for a nonlinear model `x_k = f(x_(k-1)) + q_k`,
`y_k = h(x_k) + r_k`: the backward pass pushes the sigma points of each
filtered distribution through `f` again and forms the gain from their
cross-covariance. On a linear model it equals the ordinary smoother; on a
nonlinear one it keeps the Gaussian approximation of the filter and, over
60 seeded runs of a pendulum, cut the RMSE from 0.148 to 0.056 with a 95 per
cent coverage of 0.94 (filter) and 0.96 (smoother).

`student_t_fusion` fuses independent blocks of correlated readings whose
error is a multivariate Student-t vector with a known correlation structure.
The weights of the scale mixture, the generalized least squares step and a
one-dimensional root for the degrees of freedom are iterated to the maximum
likelihood; a block that sits far from the others gets a small weight. One
block carries one weight, so a single block gives the generalized least
squares answer whatever the tails are; robustness comes from comparing
blocks. With a handful of blocks the degrees of freedom are weakly
determined and may run to the Gaussian limit.

```python
from uncertis.measurement import (
    independent_blocks,
    student_t_fusion,
    unscented_rts_smoother,
)
import math


def pendulum(x):
    return (x[0] + 0.1 * x[1], x[1] - 0.981 * math.sin(x[0]))


def sine(x):
    return (math.sin(x[0]),)


y = [(0.85,), (0.77,), (0.70,), (0.46,), (0.21,), (-0.12,)]
run = unscented_rts_smoother(
    pendulum,
    sine,
    ((1e-5, 0.0), (0.0, 4e-4)),
    ((0.01,),),
    (1.0, 0.0),
    ((0.01, 0.0), (0.0, 0.01)),
    y,
)
labs, covs = independent_blocks(
    [10.00, 10.03, 9.98, 10.01, 10.6, 10.02, 9.97, 10.04],
    [0.04, 0.03, 0.05, 0.04, 0.04, 0.03, 0.05, 0.04],
)
fit = student_t_fusion(labs, covs, tolerance=1e-14)

run.filtered_means[6][0]  # -0.150508
run.smoothed_means[6][0]  # -0.150508
run.smoothed_means[0][0]  # 0.99688
run.smoothed_covariances[0][0][0] < run.filtered_covariances[0][0][0]  # True
fit.estimate[0]  # 10.0153
fit.gls_estimate[0]  # 10.08
fit.dof  # 1.13976
fit.weights[4]  # 0.00996131
fit.covariance[0][0] ** 0.5  # 0.0187175
```

The smoother and the Student-t fusion are recorded as [EQ-MEAS-FUS-030]
to [EQ-MEAS-FUS-033].

## 75. Two-sided conformity, a second reading and two correlated items

A resistor line inspects every item with a guard band: tolerance
`[1499.8, 1500.2]`, acceptance `[1499.82, 1500.18]`, process
`N(1500, 0.12^2)`, measurement `u_m = 0.04` (JCGM 106, clause 9.5.3).
`inspection_outcomes` returns the four joint outcomes of
[EQ-MEAS-CONF-011]; the global producer's risk is a joint probability, so
6.9 % of all items are rejected although they conform, but among the
rejected items 44.6 % conform. The capability index of clause 7.6,
`C_m = T / (4 u_m)`, fixes the conformance probability through the position
`y = (m - T_L) / T` alone [EQ-MEAS-CONF-010]; with `C_m = 1` a result must
lie in the central tenth of the tolerance interval to reach 95 %.

For a tolerance `[8, 12]` with a false accept ten times as costly as a false
reject, a prior `N(10, 1)` and a first reading of standard deviation 0.5,
`two_sided_retest_value` prices an optional second reading of cost 0.05
[EQ-MEAS-CONF-013]. The retest pays only where the first posterior mean sits
near an accept or reject boundary, here the two intervals around 8.6 and
11.4, which together have probability 0.20.

For two items whose errors share a calibration (error correlation 0.9),
`pair_posterior` conditions both true values on both readings and
`pair_conformance_probabilities` gives the probability that both conform
with the bivariate normal distribution [EQ-MEAS-CONF-014]. `pair_global_risks`
returns the risks of a lot accepted only when both readings are acceptable;
the risk of one item taken alone does not depend on the correlation, the lot
risks do.

```python
from uncertis.engineering.risk import (
    PairModel,
    TwoSidedSpec,
    central_fraction_for_conformance,
    inspection_outcomes,
    pair_conformance_probabilities,
    pair_global_risks,
    pair_posterior,
    two_sided_retest_value,
)

out = inspection_outcomes(
    1500.0,
    0.12,
    0.04,
    lower=1499.8,
    upper=1500.2,
    accept_lower=1499.82,
    accept_upper=1500.18,
)
band = central_fraction_for_conformance(1.0, 0.95)
spec = TwoSidedSpec(8.0, 12.0, 10.0, 1.0, 0.05)
retest = two_sided_retest_value(10.0, 1.0, 0.5, 0.5, spec)
model = PairModel((10.0, 10.0), (1.0, 1.0), 0.0, (0.25, 0.25), 0.9)
post = pair_posterior(model, (11.8, 11.8))
cp = pair_conformance_probabilities(post, lower=8.0, upper=12.0)
lot = pair_global_risks(
    model, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5
)
indep = pair_global_risks(
    PairModel((10.0, 10.0), (1.0, 1.0), 0.0, (0.25, 0.25), 0.0),
    lower=8.0,
    upper=12.0,
    accept_lower=8.5,
    accept_upper=11.5,
)

out.conforming_among_rejected  # 0.446113
band[0]  # 0.449053
retest.value_of_option  # 0.0356714
retest.probability_retest  # 0.201845
retest.retest_intervals[0][0]  # 8.07071
retest.expected_cost_optional_retest  # 0.109487
cp.both  # 0.931645
cp.independent_both  # 0.903488
lot.consumer_risk  # 0.000308963
indep.consumer_risk  # 0.000332516
lot.producer_risk  # 0.181169
indep.producer_risk  # 0.18142
```

## 76. Quantized chains with mixed noise, play scans and influence quantities

A quantizer that follows noisy electronics sees a level `mu` plus an error that
is rarely one fixed normal. `measurement.signal.instrument_chain_influence` gives the
exact law of the reading when the standard deviation grows with the level,
`s(mu) = a + b |mu|`, and when the error is a mixture of normal components with
weights, shifts and their own `a`, `b` [EQ-MEAS-INST-010]. The probability of a
code is the weighted sum of the normal-cdf differences over its bin, so one
component and zero slope reproduce `measurement.Quantizer.code_probabilities`
exactly; the
mean and variance of the reading follow by summing over the codes, and the
noise does not remove the quantization bias when it is a fraction of a step.
`chain_quantized_log_likelihood` scores codes recorded through a chain that ends
in a heteroscedastic or contaminated-normal stage and a quantizer, a case the
base chain refuses; it equals the base chain at zero slope.

Hysteresis enters as the play operator of half-width `h`: the output stays while
the input moves inside the band and follows it at distance `h` otherwise
[EQ-MEAS-INST-011]. `PlayScan` carries the state and the time of the last
reading from one reading to the next and refuses a time that does not increase,
because reordering a path changes the answer. On an ascending sweep the output
is `x - h`, on the descending sweep `x + h`, so the gap is exactly `2 h` except
in the last `2 h` below the top, where it is the remaining distance.
`KnownPathPlayStage` states the path and the half-width inside a chain, which is
what lets the inverse adapters accept it: for a fixed path the latent map is
smooth in the gain and offset after the play.

`InfluenceResponseStage` is `y = g (1 + a (T - T0)) (1 + r t) x + c z + b`, a
temperature coefficient, a linear aging of the gain and a cross-sensitivity to a
second input, with the sensitivities to all eight inputs and the first-order
variance and record covariance [EQ-MEAS-INST-012]. The gain, the coefficients
and the offset are one unknown for the whole record and so correlate the
samples. Finally `chain_holdout` fits a chain on one run through the adapter and
reports, for a second run, the standardized prediction errors with the
predictive covariance `Gamma + J C J'` and the Mahalanobis statistic of the run
[EQ-MEAS-INST-013]; `noise_parameter_coverage` reports how often the Laplace
intervals of the noise parameters hold the truth [EQ-MEAS-INST-014].

```python
import random
from uncertis.measurement import (
    AffineResponse,
    HeteroscedasticNoiseStage,
    InfluenceResponseStage,
    KnownPathPlayStage,
    MeasurementChain,
    NoiseComponent,
    NoiseStage,
    PlayScan,
    Quantizer,
    QuantizeStage,
    ResponseStage,
    WhiteNoise,
    chain_quantized_log_likelihood,
    hysteresis_loop,
    quantized_code_law,
    quantized_law_moments,
)
from uncertis.workflow import chain_holdout

quant = Quantizer(1.0, 0.0, -5, 5)
comps = [NoiseComponent(0.7, 0.3, 0.1), NoiseComponent(0.3, 1.2, 0.0, 0.4)]
law = quantized_code_law(quant, 2.2, comps)
mom = quantized_law_moments(quant, 2.2, comps)
hetero = quantized_law_moments(quant, 2.3, [NoiseComponent(1.0, 0.2, 0.15)])
chain = MeasurementChain(
    [
        ResponseStage(AffineResponse(1.0, 0.0)),
        HeteroscedasticNoiseStage(0.2, 0.15),
        QuantizeStage(quant),
    ]
)
loop = hysteresis_loop(0.25, [0.5 * k for k in range(21)])
scan = PlayScan(0.25, 0.0)
stage = InfluenceResponseStage(
    2.0,
    0.0,
    temperature_coefficient=0.004,
    reference_temperature=20.0,
    temperature=25.0,
)
prop = stage.propagate(
    [1.0, 3.0], 1.0, {"T": 0.8, "gain": 0.05}, shared_temperature=True
)


def build(theta):
    return MeasurementChain(
        [
            KnownPathPlayStage(0.2, -1.0),
            ResponseStage(AffineResponse(theta[0], theta[1])),
            NoiseStage(WhiteNoise(0.5)),
        ]
    )


q_fit = [-1.0, 0.0, 1.0, 2.0, 3.0, 2.0, 1.0, 0.0, -1.0, -2.0] * 2
q_new = [-1.5, -0.5, 0.5, 1.5, 2.5, 1.5, 0.5, -0.5]
rng = random.Random(5)
y_fit = list(build((2.0, 0.5)).simulate(q_fit, 1.0, rng).output)
y_new = list(build((2.0, 0.5)).simulate(q_new, 1.0, rng).output)
hold = chain_holdout(
    build, q_fit, y_fit, q_new, y_new, prior_mean=(1.8, 0.2), prior_sd=(0.5, 0.3)
)

law[2]  # 0.526355
mom.mean  # 2.31645
mom.bias  # 0.116452
mom.variance  # 0.720754
hetero.variance  # 0.381490
chain_quantized_log_likelihood(chain, [0, 2, 2], [0.3, 2.2, 2.3])  # -1.26762
loop.gap[0]  # 0.5
loop.gap[18]  # 0.5
loop.gap[20]  # 0.0
scan.run([0.0, 1.0, 2.0, 3.0], [1.0, 2.0, 1.0, 0.0])  # (0.75, 1.75, 1.25, 0.25)
prop.variance[0]  # 0.00264196
prop.covariance[0][1]  # 0.00792588
hold.theta[0]  # 1.97028
hold.mahalanobis  # 6.52705
hold.p_value  # 0.588409
```

## 77. Reading a printed fraction, folding it over and recovering inter-block information

The NIST/SEMATECH handbook analyses sonoluminescent light intensity with a
16-run `2^(7-3)` fraction (generators `5 = 234`, `6 = 134`, `7 = 123`).
`alias_effect_table` returns one effect per alias set, ranked by absolute
size, with the effect of every member word and the cumulative residual
standard deviation [EQ-MEAS-DOE-041]; `nist_label("BG")` is the handbook's
`27` [EQ-MEAS-DOE-040]. On the handbook's data the mean is 110.60625, the
largest effect is `X2` at -78.6125 (the page prints -78.6126), the third is
the set `X1*X3 = X2*X7 = X4*X6` at 70.0125, and the residual standard
deviation falls from 94.9 for the mean alone to 16.8 after seven sets. Two
printed items do not follow from the data: the prediction equation's `X1 X5`
coefficient -31.7313 is half the effect of `X2*X3 = X4*X5 = X1*X7` (the
effect of `X1*X5` is -0.5625), and `X3` is printed as 63.5 where the data
give 63.8125.

`foldover_aliasing` derives what a fold-over does and checks it by comparing
the columns of the combined runs [EQ-MEAS-DOE-042]. A defining word with an
odd number of reversed letters becomes confounded with the block indicator of
the two halves; one with an even number stays defining. All seven defining
words of this fraction have four letters, so a full fold-over repeats the
same 16 settings and adds nothing; folding on `X2` alone keeps three words
and frees the interactions of `X2`.

For a balanced incomplete block design with random block effects,
`interblock_analysis` gives the within-block estimate of the treatment
effects, the estimate from the block totals, and their combination with
weights proportional to the inverse variances [EQ-MEAS-DOE-043],
[EQ-MEAS-DOE-044]. The variances are estimated from the data unless they are
supplied; the combined variance then treats the weights as known and is
optimistic. With `sigma = 1` and `sigma_b = 0.5` on 5 treatments in 10 blocks
of 3, a difference has variance 0.4 within blocks, 3.5 from block totals and
0.358974 combined.

```python
from uncertis.measurement.design import (
    all_subsets_bibd,
    alias_effect_table,
    foldover_aliasing,
    fractional_factorial,
    interblock_analysis,
    nist_label,
)

design = fractional_factorial(4, {"E": "BCD", "F": "ACD", "G": "ABC"})
y = [
    80.6,
    66.1,
    59.1,
    68.9,
    75.1,
    373.8,
    66.8,
    79.6,
    114.3,
    84.1,
    68.4,
    88.1,
    78.1,
    327.2,
    77.6,
    61.9,
]
table = alias_effect_table(design, y)
every = foldover_aliasing(design, None, max_order=4)
on_x2 = foldover_aliasing(design, "B", max_order=4)

blocks = [[str(t) for t in b] for b in all_subsets_bibd(5, 3).blocks]
tau = [2.0, -1.0, 0.5, -0.5, -1.0]
beta = [0.4, -0.3, 0.8, -0.6, 0.1, 0.5, -0.9, 0.2, 0.7, -0.4]
data = [
    [
        10.0 + tau[int(t)] + beta[j] + ((3 * j + 7 * i) % 5 - 2) / 5.0
        for i, t in enumerate(block)
    ]
    for j, block in enumerate(blocks)
]
fit = interblock_analysis(blocks, data)
known = interblock_analysis(blocks, data, 1.0, 0.25)

nist_label("BG")  # 27
table.mean  # 110.606
table.effects[0].effect  # -78.6125
table.effects[2].effect  # 70.0125
table.residual_sd[0]  # 94.9108
table.residual_sd[7]  # 16.8176
every.repeats_original_runs  # True
len(on_x2.surviving_words)  # 3
fit.intra_effects[0]  # 1.92
fit.inter_effects[0]  # 2.6
fit.combined_effects[0]  # 1.95092
fit.sigma2  # 0.122222
fit.sigma_b2  # 0.130333
fit.intra_variance  # 0.0488889
fit.combined_variance  # 0.0466662
known.combined_variance  # 0.358974
```

## 78. Regularized deconvolution, the Wiener filter and an uncertain operator

A sensor with a known impulse response `h` turns a signal `x` into `y = H x + e`, with the causal Toeplitz matrix `H[i][j] = h[i - j]`. `regularized_deconvolution` builds that matrix from the impulse response and calls the Tikhonov routine `tikhonov_deconvolution` of `measurement.dynamics.dynamic_calibration`, with the parameter fixed, chosen by the discrepancy principle or by generalized cross-validation. When the true signal is known it adds the regularization bias `(R - I) x` and the exact decomposition `E ||x_hat - x||^2 = trace(G S G') + ||(R - I) x||^2` (EQ-MEAS-SIG-060). The sampling covariance and the bias stay separate quantities, as before; the model error is not in either.

`wiener_deconvolution` is the frequency-domain filter for a circular (periodic) convolution with a stated signal spectrum and noise spectrum, `W_k = conj(H_k) S_x(k) / (|H_k|^2 S_x(k) + S_n(k))` (derived here, EQ-MEAS-SIG-061). A spectrum is the eigenvalues of a circulant covariance, so white noise of variance `s^2` has the flat spectrum `s^2`. With white priors the Wiener estimate is the Tikhonov estimate with `L = I` and `lambda = 1 / sigma_x` in whitened units for `circulant_matrix(h, n)`; the two agree to rounding. The causal zero-boundary matrix is not circulant, so that identity does not hold for it.

`uncertain_operator_deconvolution` takes the covariance `U` of the impulse-response coefficients. It differentiates the estimate with respect to each coefficient at fixed data and fixed regularization parameter, `J = d x_hat / d h` (EQ-MEAS-SIG-062), and returns the noise part `G S G'`, the operator part `J U J'`, their sum, and the cross-covariance `Cov(x_hat, h_hat) = J U` (EQ-MEAS-SIG-063, derived here, first order, noise independent of the coefficients). A parameter chosen from the data is held fixed in this propagation and the result says so in its flags. In the example the coefficient uncertainty adds 5.8 % to the total variance (2.248 of 39.084) of the generalized cross-validation estimate, whose variance is dominated by the noise because that parameter is small.

```python
import random

from uncertis.measurement import (
    circulant_matrix,
    regularized_deconvolution,
    tikhonov_deconvolution,
    uncertain_operator_deconvolution,
    wiener_deconvolution,
)

n = 20
h = tuple(0.1 * 0.9**k for k in range(n))
truth = tuple(1.0 if 5 <= i < 12 else 0.0 for i in range(n))
rng = random.Random(7)
clean = tuple(sum(h[i - j] * truth[j] for j in range(i + 1)) for i in range(n))
data = tuple(c + rng.gauss(0.0, 0.2) for c in clean)
fit = regularized_deconvolution(h, data, true_signal=truth, sigma=0.2)
gcv = regularized_deconvolution(
    h, data, true_signal=truth, sigma=0.2, method="generalized_cross_validation"
)
fit.deconvolution.regularization  # 2.25224
fit.deconvolution.residual_norm  # 4.47214
fit.sampling_variance  # 0.248883
fit.squared_bias  # 2.56852
fit.mean_squared_error  # 2.81740
gcv.deconvolution.regularization  # 0.321214
gcv.mean_squared_error  # 36.9794
coefficient_cov = tuple(
    tuple(1e-4 if i == j else 0.0 for j in range(n)) for i in range(n)
)
unc = uncertain_operator_deconvolution(
    h,
    coefficient_cov,
    data,
    sigma=0.2,
    regularization=gcv.deconvolution.regularization,
)
sum(unc.noise_covariance[i][i] for i in range(n))  # 36.8363
sum(unc.operator_covariance[i][i] for i in range(n))  # 2.24766
unc.cross_covariance[10][3]  # 0.00186730
unc.flags  # ()
wien = wiener_deconvolution(h, data, 1.0, 0.04)
wien.sampling_variance  # 0.109504
wien.posterior_variance  # 0.780359
tik = tikhonov_deconvolution(
    circulant_matrix(h, n), data, sigma=0.2, regularization=1.0
)
gap = max(abs(a - b) for a, b in zip(wien.estimate, tik.estimate, strict=True))
gap < 1e-12  # True
```

The regularized estimate, the Wiener filter and the uncertain operator
are recorded as [EQ-MEAS-SIG-060] to [EQ-MEAS-SIG-063].

## 79. Sequential sampling plans, Wald tests and a futility rule

A lot is inspected item by item and the cumulative number of defectives `d`
is compared with two parallel lines in `(n, d)`: accept on or below
`x_a = -h1 + s n`, reject on or above `x_r = h2 + s n`. The handbook's
section 6.2.6 prints the constants `k`, `h1`, `h2` and `s` from the two rates
`p1` and `p2` and the two risks; with `p1 = 0.01`, `p2 = 0.10`, `alpha = 0.05`
and `beta = 0.10` they give the printed lines `-0.939 + 0.04 n` and
`1.205 + 0.04 n` (the exact slope is 0.0397474, printed rounded), and the
table of acceptance and rejection numbers for `n = 1` to `26` is reproduced
(`sequential_plan_table`) [EQ-MEAS-PLAN-040]. Acceptance is impossible before
`n = 24`, where the acceptance number is 0 and the rejection number 3.

The lines are Wald's sequential probability ratio test for a binomial
proportion; `normal_sequential_plan` is the same test for a normal mean with
known standard deviation. Wald's approximate operating characteristic and
average sample number [EQ-MEAS-PLAN-042] come from the root of
`E[exp(h Z)] = 1` and ignore how far the walk overshoots a limit. The exact
curves of the test truncated at a stated size are computed by enumeration of
all item sequences for the binomial [EQ-MEAS-PLAN-041] and by recursive
integration of the log-likelihood walk for the normal mean
[EQ-MEAS-PLAN-043]; a test still running at the truncation size is decided by
the midline of the two limits, a choice of this library. For the printed
example truncated at three times the single-plan size 52, the exact errors
are 0.0220557 at `p1` and 0.0996376 at `p2`, below the nominal 0.05 and 0.10,
and the exact average sample number at `p2` is 22.3665 where Wald's formula
gives 16.4467: the approximation understates it because it ignores the
overshoot. For a normal mean with a shift of one standard deviation, at the
midpoint of the two hypotheses the exact value is 10.0909 against 6.50707.

A one-sided group-sequential plan can stop early for futility when the
conditional power of the final look, taken under the design drift, falls to
a threshold `gamma` [EQ-MEAS-PLAN-044]. With four equally spaced looks, a
one-sided level of 0.025 and power 0.9, a threshold of 0.2 puts the first
futility boundary at `Z = -2.33606`, lowers the type I error from 0.025 to
0.0245737 and the expected information under the null to 0.695584 of the
maximum; the exact stopping probabilities come from the recursive integral of
`group_sequential_operating_characteristics`.

```python
from uncertis.measurement.design import (
    binomial_sequential_exact,
    binomial_sequential_plan,
    binomial_wald_approximation,
    futility_boundaries,
    normal_sequential_exact,
    normal_sequential_plan,
    normal_wald_approximation,
    one_sided_futility_plan,
    sequential_plan_table,
)

plan = binomial_sequential_plan(0.01, 0.10, 0.05, 0.10)
rows = sequential_plan_table(plan, 26)
at_p1 = binomial_sequential_exact(plan, 0.01, 156)
at_p2 = binomial_sequential_exact(plan, 0.10, 156)
wald_p2 = binomial_wald_approximation(plan, 0.10)
test = normal_sequential_plan(0.0, 1.0, 1.0, 0.05, 0.10)
exact_mid = normal_sequential_exact(test, 0.5, 120)
wald_mid = normal_wald_approximation(test, 0.5)
base = futility_boundaries(
    [0.25, 0.5, 0.75, 1.0], alpha=0.025, power=0.9, sides=1, futility_looks=[]
)
fut = one_sided_futility_plan(
    base.efficacy_boundaries,
    [0.25, 0.5, 0.75, 1.0],
    drift=base.drift,
    threshold=0.2,
)

plan.h1  # 0.938862
plan.h2  # 1.20538
plan.s  # 0.0397474
rows[23].reject  # 3
at_p1.p_reject  # 0.0220557
at_p2.p_accept  # 0.0996376
at_p2.expected_sample_size  # 22.3665
wald_p2.expected_sample_size  # 16.4467
exact_mid.expected_sample_size  # 10.0909
wald_mid.expected_sample_size  # 6.50707
fut.futility_boundaries[0]  # -2.33606
fut.type_i_error  # 0.0245737
fut.null.expected_information_fraction  # 0.695584
```

## 80. Cubature smoothing, thinned calibration draws and correlated sensors

`cubature_rts_smoother` is the cubature counterpart of the unscented
smoother of section 74. The third-order spherical rule replaces a Gaussian
expectation by the mean over the `2n` points `m +- sqrt(n) sqrt(P) e_i`; it
is exact up to degree three, has no centre point and equal positive weights,
and it is the unscented transform with `alpha = 1`, `beta = 0`, `kappa = 0`.
The filter (`cubature_kalman_filter`) and the backward pass follow the
booklet of Sarkka (2012), Algorithms 3.27 and 4.8, for the additive model
`x_k = f(x_(k-1)) + q_k`, `y_k = h(x_k) + r_k`. On a linear model it equals
the Rauch-Tung-Striebel smoother; over 60 seeded runs of the pendulum of
section 74 it cut the RMSE from 0.148 to 0.056, with coverage 0.94 and 0.96.

Simulation-based calibration needs nearly independent posterior draws. A
correct but autocorrelated chain makes the rank histogram look
over-dispersed, so `thinned_posterior_sampler` follows Section 5.1 of Talts
et al. (2018): estimate the effective sample size from the 19 equispaced
quantile indicators, rerun the chain for `L` times the thinning step and keep
every step-th state. On a stationary AR(1) chain with coefficient 0.9 that
targets a known normal posterior (400 replicates, 64 draws) the rank test
gave `p = 1.3e-12` without thinning and `p = 0.25` with it, and a chain aimed
at a shifted mean was still rejected afterwards. The step is an estimate and
some autocorrelation remains.

Sensors that share a reference or an environment have errors that are
correlated across blocks. `common_mode_covariance` builds the joint
covariance of a model with a correlated systematic part per sensor,
`assemble_block_covariance` takes any cross-covariance blocks, and
`correlated_gls_fusion` returns the generalized-least-squares estimate with
the covariance `(A' Sigma^-1 A)^-1`. Two sensors with standard uncertainty
0.2 and correlation 0.7 average to a variance of `0.04 (1 + 0.7) / 2 =
0.034`, not `0.02`. Inside a correlated block `cholesky_t_fusion` gives
every whitened reading its own Student-t weight, so one bad reading can be
down-weighted where the whole-block weights of `student_t_fusion` cannot. The
weights belong to the decorrelated residuals, and a different order of the
readings is a different Cholesky factor and a different model.

```python
from uncertis.measurement import (
    cholesky_t_fusion,
    common_mode_covariance,
    correlated_gls_fusion,
    cubature_rts_smoother,
    thinning_rule,
    unscented_rts_smoother,
)
import math
import random


def pendulum(x):
    return (x[0] + 0.1 * x[1], x[1] - 0.981 * math.sin(x[0]))


def sine(x):
    return (math.sin(x[0]),)


y = [(0.85,), (0.77,), (0.70,), (0.46,), (0.21,), (-0.12,)]
args = (
    pendulum,
    sine,
    ((1e-5, 0.0), (0.0, 4e-4)),
    ((0.01,),),
    (1.0, 0.0),
    ((0.01, 0.0), (0.0, 0.01)),
    y,
)
cub = cubature_rts_smoother(*args)
uns = unscented_rts_smoother(*args, alpha=1.0, beta=0.0, kappa=0.0)
gen = random.Random(3)
x, chain = 0.0, []
for _ in range(5000):
    chain.append(x)
    x = 0.9 * x + math.sqrt(1.0 - 0.81) * gen.gauss(0.0, 1.0)
rule = thinning_rule(chain)
sigma = common_mode_covariance(
    [((1e-12,),), ((1e-12,),)], (0.2, 0.2), ((1.0, 0.7), (0.7, 1.0))
)
two = correlated_gls_fusion([[1.2], [1.6]], sigma)
blocks = [
    [2.01, 2.12, 2.20],
    [1.95, 2.02, 2.11],
    [2.30, 8.40, 2.38],
    [2.05, 2.10, 2.19],
]
cov = ((0.04, 0.02, 0.01), (0.02, 0.05, 0.02), (0.01, 0.02, 0.06))
robust = cholesky_t_fusion(blocks, cov, dof=3.0, tolerance=1e-14)
gaussian = cholesky_t_fusion(blocks, cov, dof=1e9, tolerance=1e-14)

cub.smoothed_means[0][0]  # 0.996889
cub.smoothed_means[6][0]  # -0.150525
cub.smoothed_means[6][0] - uns.smoothed_means[6][0]  # 0.0
cub.smoothed_covariances[0][0][0] < cub.filtered_covariances[0][0][0]  # True
rule.stride  # 13
rule.effective_size  # 372.538
two.estimate[0]  # 1.4
two.covariance[0][0]  # 0.034
robust.estimate[0]  # 2.10239
gaussian.estimate[0]  # 2.47621
robust.weights[2][1]  # 0.00415097
robust.weights[2][0]  # 1.00596
```

The smoother, the thinning and the correlated fusion are recorded as
[EQ-MEAS-FUS-040] to [EQ-MEAS-FUS-045].

## 81. Heterogeneity estimators, permutation tests and a boundary likelihood ratio

The between-study variance `tau^2` of a random-effects meta-analysis has many
estimators and they disagree: on the 13 BCG trials the Hedges, DerSimonian-Laird,
Sidik-Jonkman, Paule-Mandel, maximum-likelihood and restricted maximum-likelihood
values run from 0.280 to 0.346. `tau2_estimates` puts the six side by side, each
with its pooled mean, `Q`, `I^2` and `H^2`; only the REML result is printed in
the source paper and all of it reproduces (`tau^2 = 0.3132` with standard error
0.1664, `I^2 = 92.2214 %`, `H^2 = 12.8558`, the thirteen leave-one-out rows). The
other five are checked by independent routes: closed forms for equal variances,
trace identities for the unbiasedness of the moment estimators, a brute-force
maximization of the likelihood and the other fitters of the library. The
Sidik-Jonkman estimator follows the metafor 5.2-1 R source (`rma.uni.R`, lines
1654-1672), which also confirms the HE, DL, PM, ML and REML definitions. `heterogeneity_interval` links the Q-profile interval of
`tau^2` to the model with the matching limits of `I^2` and `H^2`; two of the
printed lower limits (81.9177 and 5.5303) differ from the exact root in the
fourth digit, which the tests state instead of hiding.

A permutation test replaces the normal reference law. `sign_permutation_test`
refits the model for every sign vector (8192 for 13 trials, half of them fitted
because reversing all signs only negates `z`) and gives the printed exact
`p = 0.0015`; `moderator_permutation_test` permutes the rows of the moderators
and uses `QM`, exactly for a handful of studies and by seeded sampling otherwise.

A variance component on the boundary changes the likelihood-ratio law. The
dark variance `tau^2` of interlaboratory results is tested against zero, which
is the edge of the parameter space, so the statistic is `(1/2) chi^2_0 + (1/2)
chi^2_1` and the 5 % critical value is 2.7055, not 3.8415; using the ordinary
law doubles every p-value. The law is asymptotic: for equal uncertainties the
exact size of the 5 % test is 4.2 % at 30 results and 4.95 % at 10000, and the
restricted likelihood (the default) is much closer to the limit than the
ordinary one. `boundary_lr_null_study` simulates the null for your own stated
uncertainties. When the results are differences from reference values that are
themselves uncertain, the reference variance is added to each laboratory's
variance, and the dark variance is what remains; with zero reference
uncertainty the fit is the existing one.

```python
from uncertis.measurement import (
    boundary_lr_critical_value,
    boundary_lr_p_value,
    consensus_with_reference_uncertainty,
    dark_uncertainty_lr_test,
    heterogeneity_interval,
    log_risk_ratio_effects,
    sign_permutation_test,
    tau2_estimates,
)

y, v = log_risk_ratio_effects(
    [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
    [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
    [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
    [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
)
fits = {e.method: e for e in tau2_estimates(y, v)}
fits["HE"].tau2  # 0.328564
fits["DL"].tau2  # 0.30876
fits["SJ"].tau2  # 0.345516
fits["PM"].tau2  # 0.318068
fits["ML"].tau2  # 0.280028
fits["REML"].tau2  # 0.313243
fits["REML"].tau2_se  # 0.166426
fits["REML"].mean  # -0.714532
fits["REML"].h2  # 12.8558
interval = heterogeneity_interval(y, v)
interval.interval.tau2_lower  # 0.119718
interval.interval.tau2_upper  # 1.11148
interval.h2_upper  # 43.0677
exact = sign_permutation_test(y, v)
exact.permutations  # 8192
exact.p_value  # 0.00146484
boundary_lr_critical_value(0.05)  # 2.70554
boundary_lr_p_value(2.0)  # 0.0786496
x = [10.2, 9.1, 11.4, 10.0, 12.3, 8.7, 10.9]
u = [0.3, 0.5, 0.4, 0.6, 0.45, 0.35, 0.5]
test = dark_uncertainty_lr_test(x, u)
test.statistic  # 36.8952
test.tau  # 1.19995
test.p_value  # 6.23273e-10
test.p_value_chi2_1  # 1.24655e-09
with_ref = dark_uncertainty_lr_test(x, u, reference_uncertainty=0.3)
with_ref.statistic  # 19.6491
with_ref.tau  # 1.16185
consensus_with_reference_uncertainty(x, u, 0.3, method="DL").tau  # 1.17508
```

The estimators, the interval and the permutation tests are recorded as
[EQ-MEAS-INT-030] to [EQ-MEAS-INT-032], the boundary law and the reference
uncertainty as [EQ-MEAS-CAL-040] and [EQ-MEAS-CAL-041].

## 82. TDB, UT1, the Earth rotation angle and sidereal time

`measurement.frames.earth_time` supplies the time arguments of Earth-orientation
formulas, on top of the shipped leap-second list
(`measurement.frames.leap_seconds`). `TDB - TT` is the seven-term series of eq. (2.6)
of USNO Circular 179 (Kaplan 2005, read from the page image of PDF page 29);
it is added to TT as a plain number of seconds, because the library's
time-scale enumeration has no TDB. UT1 comes from UTC and a `Ut1UtcTable` that
the caller fills with daily `UT1 - UTC` values (here the combined rows of IERS
Bulletin A of 26 November 2026, MJD 61364 to 61370): linear interpolation
between neighbouring days, a stored value returned exactly at its own
midnight, and a refusal outside the table, between rows more than
`max_gap_days` apart, across a leap second (and at 23:59:60) and on dates
the leap-second list does not cover. The instant is kept as whole days and a
fraction since J2000.0 UT1 (`Ut1Epoch`), so the Earth rotation angle of eqs.
(2.10) and (2.11) keeps double precision, and Greenwich mean sidereal time
follows eq. (2.12) with the angle from UT1 and the precession polynomial from
TT. The circular prints constants (the rotation period 86164.0989036903511 s,
the nominal angular velocity 7.292115e-5 rad/s) and bounds, and the tests
reproduce them; it prints no worked angle or sidereal time, so those two
formulas are checked against exact rational arithmetic instead.

The standard uncertainty of `UT1 - UTC` reaches the angle to first order,
`u(theta) = omega u(UT1 - UTC)` with `omega = 2 pi 1.00273781191135448 / 86400`
rad/s (derived here from the printed rate; the map is linear). The printed
errors of the bulletin are used as standard uncertainties of the rows, with
zero correlation between neighbouring days by default: the text does not
define the column or state a correlation, so both are the caller's
assumptions. The bulletin also prints a prediction formula for `UT1 - UTC`
(`bulletin_a_ut1_minus_utc`); the bulletin itself says the formula does not
reproduce its predictions, and at six printed rows it misses by 0.012 to
0.031 s, so it is an extension rule, not a model of the table. The equation of
the equinoxes, apparent and local sidereal time and the longer `TDB - TT`
series are not implemented.

```python
from datetime import date

from uncertis.measurement import (
    Ut1Epoch,
    Ut1UtcTable,
    UtcCalendar,
    bulletin_a_ut1_minus_utc,
    earth_angular_velocity,
    earth_rotation_angle,
    earth_rotation_period_seconds,
    greenwich_mean_sidereal_time,
    tdb_minus_tt,
    utc_to_earth_time,
)

rows = (  # IERS Bulletin A, 26 November 2026, MJD 61364 to 61370
    (61364, -0.076561, 0.000010),
    (61365, -0.078384, 0.000009),
    (61366, -0.080119, 0.000010),
    (61367, -0.081676, 0.000013),
    (61368, -0.082975, 0.000012),
    (61369, -0.084020, 0.000011),
    (61370, -0.084960, 0.000017),
)
table = Ut1UtcTable(
    tuple(r[0] for r in rows), tuple(r[1] for r in rows), tuple(r[2] for r in rows)
)
noon = UtcCalendar(date(2026, 11, 25), 12, 0, 0)
chain = utc_to_earth_time(noon, table)
j2000 = Ut1Epoch(0, 0.0)

chain.ut1_minus_utc  # -0.0844900
chain.tdb_minus_tt  # -0.00103553
chain.delta_t  # 69.2685
chain.era_rotations  # 0.678058
chain.u_era_radians  # 7.38270e-10
tdb_minus_tt(0.0)  # -9.57574e-05
earth_rotation_angle(j2000)  # 0.779057
greenwich_mean_sidereal_time(j2000, 0.0)  # 67310.5
earth_rotation_period_seconds()  # 86164.1
earth_angular_velocity()  # 7.29212e-05
bulletin_a_ut1_minus_utc(61371.0)  # -0.116888
```

The time-scale differences, the interpolation, the rotation angle, the
sidereal time and the propagated uncertainty are recorded as
[EQ-MEAS-TIME-020] to [EQ-MEAS-TIME-026].

## 83. Small-sample degrees of freedom and the likelihood-ratio test for multiple imputations

Section 65 pooled a block of coefficients with `multivariate_wald_d1`, whose `F`
reference law uses the large-sample denominator degrees of freedom `nu_1` of
equation (5.4). When the complete data are small (the book advises a
correction for `n < 100`) `nu_1` ignores the complete-data degrees of freedom
`nu_com` and the test is liberal. `reiter_df` is the small-sample value of
Reiter (2007) as the R package `mitml` evaluates it; it needs `nu_com`, is
below `nu_1` for finite `nu_com` and tends to it as `nu_com` grows.
`multivariate_wald_d1_reiter` applies it to a pooled vector estimate. For a
scalar estimand `barnard_rubin_df` gives the Barnard-Rubin value in the form
`1 / (1 / nu_m + 1 / nu_obs)` with `nu_obs = nu_com (nu_com + 1) / (nu_com + 3)
/ (1 + r)`.

`likelihood_ratio_d3` is the Meng-Rubin statistic of equations (5.10) to
(5.14). The caller supplies the complete-data log-likelihood of the full and of
the restricted model as functions of the imputation index and the parameter,
and the per-imputation estimates; the function averages the likelihood-ratio
statistics at the individual estimates (`d_hat`) and at the pooled estimates
(`d_bar`), forms `r_3 = (m + 1) (d_hat - d_bar) / (k (m - 1))` and `D_3 = d_bar
/ (k (1 + r_3))`, and refers it to `F`. It warns when `r_3 > 10` and when `D_3`
is negative, the two signals the source gives for unreliable values. For a
normal linear model with known variance the log-likelihood is quadratic and
`D_3` equals `D_1` exactly (derived in the registry, EQ-MEAS-QC-043); the tests
use this as a check. The book's printed `D1()` output for `nhanes2` (`k = 2`,
`m = 10`, `nu_com = 21`, `r_1 = 0.63`) shows `df2 = 14.4`; the expression gives
11.84 for those inputs and the difference is not explained.

```python
from uncertis.measurement import (
    barnard_rubin_df,
    d1_degrees_of_freedom,
    likelihood_ratio_d3,
    multivariate_wald_d1,
    multivariate_wald_d1_reiter,
    reiter_df,
    rubin_pool_vector,
)

reiter_df(2, 10, 0.63, 21)  # 11.8381
d1_degrees_of_freedom(2, 10, 0.63)  # 85.3765
reiter_df(2, 10, 0.63, 1.0e6)  # 85.3679
barnard_rubin_df(10, 0.63, 21)  # 9.87424
estimates = [(1.2, 0.4), (0.8, 0.9), (1.6, 0.2), (1.0, 0.7), (1.4, 0.5)] * 2
covariance = ((0.25, 0.05), (0.05, 0.16))
pooled = rubin_pool_vector(estimates, [covariance] * 10)
large = multivariate_wald_d1(pooled)
small = multivariate_wald_d1_reiter(pooled, 30.0)
large.df_denominator  # 99.6452
small.df_denominator  # 18.26
large.p_value  # 0.134061
small.p_value  # 0.157266
a = (1.0, 2.0, 6.0)
b = (0.0, 1.0, 2.0)
full = lambda index, theta: -((theta[0] - a[index]) ** 2) / 2.0
null = lambda index, theta: -((theta[0] - b[index]) ** 2) / 2.0
unstable = likelihood_ratio_d3(full, null, [(v,) for v in a], [(v,) for v in b], 1)
unstable.d_bar  # -4
unstable.relative_increase  # 8
unstable.statistic  # -0.444444
unstable.p_value  # 1
```

The degrees of freedom and the likelihood-ratio statistic are recorded as
[EQ-MEAS-QC-040] to [EQ-MEAS-QC-043].

## 84. Laboratories 2 to 5 as recorded workflows

Laboratory 1 runs through the experiment campaign: fixed stages, an
append-only record, refusal of a stage out of order. Laboratories 2 to 5
(thermal sensor lag, IMU tilt, a two-mass chain, a pixel row with common
error) use the same contract through `LaboratoryWorkflow`: feasibility,
protocol (a named person approves), plan, data, quality review, inference,
validation, decision (a named person), next step and close. Each stage calls a
function that already exists, so a workflow result equals the direct call. The
record is a hash chain started from the hash of the laboratory, its version
and its inputs; the fingerprint is the hash of that start and of the chain
head, so two runs of the same inputs have one fingerprint and any change of an
input, an approver or a result changes it. An invalid input is a blocked
event and an error with the state unchanged; a failed quality or validation
check is stored and the run goes on. Resuming from JSON replays every stage and
refuses a record whose replay differs. The data are model values and the report
says so.

```python
from uncertis.workflow import LaboratoryWorkflow

run = LaboratoryWorkflow(
    "thermal",
    {
        "heat": 50.0,
        "conductance": 5.0,
        "capacitance": 500.0,
        "tau_sensor": 10.0,
        "times": [10.0, 50.0, 100.0, 300.0],
        "energy_tolerance": 1e-12,
        "ode_steps": [10.0, 5.0, 2.5],
    },
)
feasibility = run.assess_feasibility()
approval = run.register_protocol(approved_by="P. Approver")
plan = run.issue_plan()
data = run.ingest()
quality = run.review_quality()
inference = run.infer()
validation = run.validate()
decision = run.record_decision(decided_by="P. Approver", text="accept")
proposal = run.propose_next()
run.close("finished")
resumed = LaboratoryWorkflow.from_json(run.to_json())
tilt = LaboratoryWorkflow(
    "imu",
    {
        "sigma": 0.01,
        "g": 9.80665,
        "roll_deg": 20.0,
        "pitch_deg": [0.0, 60.0, 80.0, 90.0],
        "norm_tolerance": 1e-12,
        "angle_tolerance_deg": 1e-9,
    },
)
tilt.assess_feasibility()
tilt.register_protocol(approved_by="P. Approver")
tilt.issue_plan()
tilt.ingest()
tilt.review_quality()
tilt_inference = tilt.infer()
pixels = LaboratoryWorkflow(
    "remote_sensing",
    {
        "n": 10,
        "sd_common": 0.1,
        "sd_structured": 0.2,
        "corr_length": 2.0,
        "sd_independent": 0.3,
        "masked": [],
        "target_u": 0.15,
    },
)
pixels.assess_feasibility()
pixels.register_protocol(approved_by="P. Approver")
pixels.issue_plan()
pixels.ingest()
pixels.review_quality()
pixel_inference = pixels.infer()
str(run.state)  # closed
len(run.events)  # 10
feasibility["lag_peak_time"]  # 25.5843
feasibility["lag_peak"]  # 0.774264
data["rows"][0][3]  # 0.596620
data["rows"][1][3]  # 0.666436
data["rows"][2][3]  # 0.408704
quality["passed"]  # True
validation["error_falls_with_step"]  # True
proposal["reason"]  # the schedule brackets the lag peak
resumed.fingerprint == run.fingerprint  # True
tilt_inference["attitudes"][2]["u_roll"]  # 0.00587231
tilt_inference["attitudes"][2]["roll_growth"]  # 5.75877
tilt_inference["attitudes"][3]["first_order_valid"]  # False
pixel_inference["u_mean"]  # 0.179496
pixel_inference["u_mean_if_independent"]  # 0.118322
pixel_inference["understatement_factor"]  # 1.51702
```

The recorded laboratory runs are recorded as [EQ-WF-LAB-010] to
[EQ-WF-LAB-014].

## 85. A likelihood from a source graph, a registry of transformations and hashed graph records

A source graph states which latent errors each observation shares: a
reference, a run, a campaign. Its covariance `Sigma = A Sigma_s A^T` is the
covariance of the data, so the Gaussian log-likelihood of the measured vector
uses that matrix and not a diagonal one: two readings of one reference are not
two independent pieces of evidence. `SourceLikelihood` evaluates `log L`, its
gradient `J^T Sigma^-1 r` and the information `J^T Sigma^-1 J` from one
Cholesky factor. The mean model and an optional change of variables of the
data (for a lognormal reading, `log`) are `Transformation` objects with their
Jacobians, named `name@version` in a `TransformationRegistry`; the registry
refuses a duplicate and an unknown identifier and never replaces a version. A
`SourceGraphRecord` writes the graph as canonical JSON with one SHA-256 digest
per node and one for the graph, and refuses a document whose digests do not
match its content. A graph whose covariance is singular (two readings of one
shared reference and nothing else) has no Gaussian density and is refused, and
a rectangular source is refused unless the moment-matched Gaussian is asked
for. The formulas are derived here (EQ-MEAS-SRC-012 to EQ-MEAS-SRC-014) and
checked in the tests against a dense normal density, central differences and
seeded simulation.

```python
import math
from uncertis.uq import (
    MeasurementSource,
    SourceGraph,
    SourceObservation,
    SourceScope,
    SourceGraphRecord,
    SourceLikelihood,
    Transformation,
    default_transformations,
)

sources = [
    MeasurementSource("ref", 0.3, scope=SourceScope.REFERENCE),
    MeasurementSource("rep", 0.1, scope=SourceScope.OBSERVATION),
]
observations = [
    SourceObservation("y1", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
    SourceObservation("y2", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
    SourceObservation("y3", {"ref": 1.0, "rep": 1.0}, {"reference": "R2"}),
]
graph = SourceGraph(sources, observations)
times = (1.0, 2.0, 3.0)
level = Transformation(
    "level",
    1,
    lambda t: tuple(t[0] * math.exp(-t[1] * x) for x in times),
    lambda t: tuple(
        (math.exp(-t[1] * x), -t[0] * x * math.exp(-t[1] * x)) for x in times
    ),
    input_dim=2,
    output_dim=3,
)
like = SourceLikelihood(graph, level)
data = (1.6, 1.1, 0.7)
theta = (2.0, 0.4)
like.noise_matrix()[0][1]  # 0.09
like.log_likelihood(theta, data)  # 1.11636
like.gradient(theta, data)[0]  # 2.29250
like.gradient(theta, data)[1]  # -4.24361
like.information(theta)[0][0]  # 6.64802
registry = default_transformations()
registry.get("polar_to_cartesian@1").jacobian_at((2.0, 0.5))[0][0]  # 0.877583
len(registry)  # 8
record = SourceGraphRecord.from_graph(graph)
SourceGraphRecord.from_json(
    record.canonical_json()
).to_graph().covariance() == graph.covariance()  # True
changed = SourceGraphRecord.from_graph(SourceGraph(sources, observations[:2]))
changed.graph_digest == record.graph_digest  # False
```

The source likelihood, the transformations and the records are recorded
as [EQ-MEAS-SRC-012] to [EQ-MEAS-SRC-014].

## 86. Conformity with non-normal errors, several items and a vector retest

The conformity results of the earlier sections assume a normal measurement
error. `engineering.risk.conformity.nonnormal` keeps the normal prior and replaces the
error by a Student-t, a rectangular or a scale-mixture law, each fixed by
its standard deviation, so laws of the same `u` are comparable. The specific
risks are the posterior mass of the tolerance interval, a ratio of two
one-dimensional integrals [EQ-MEAS-CONF-020]; the global risks integrate the
acceptance probability `F_e(A_U - q) - F_e(A_L - q)` over the conforming and
nonconforming sets [EQ-MEAS-CONF-021]. With a normal error these are the
existing results, and a Student-t error with many degrees of freedom
approaches them like `1 / nu`. A rectangular error has bounded support: a
guard band wider than its half-width `u sqrt(3)` leaves no consumer's risk
at all, while a Student-t error with the same standard deviation gives a
smaller consumer's risk than the normal one for this tolerance (0.00731
against 0.00801).

For `k` items whose posterior is jointly normal, `items_posterior`
conditions on all readings and `all_conform_probability` returns the
probability that every item conforms [EQ-MEAS-CONF-022]. An exchangeable
positive correlation, as from one shared calibration, makes the items
independent given a common factor, so the probability is one integral for
any `k`; every other correlation uses a seeded simulation with its standard
error. At `k = 2` it is the bivariate result of the pair functions. Here five
items share an offset of variance 0.2: the probability that all conform is
0.757, against 0.711 for the product of the single-item probabilities.

For a vector specification, a box of tolerance intervals with independent
components, `vector_best_retest` values every second reading of one or two
components by its exact expected loss plus its cost and returns the
cheapest, or none [EQ-MEAS-CONF-023]. The component near a limit is the one
worth reading again; one at the centre of its interval is not.
`vector_retest_value` averages this policy over the first readings. The
rule of thumb that one reading may not pay while several would is the
reason for `sequential_conformity_plan`: the one-step look-ahead rule
continues while one more reading lowers the expected total cost, and
backward induction on a grid of posterior means gives the optimum for the
same chain, so the regret of the look-ahead rule is computed, not assumed
[EQ-MEAS-CONF-024].

```python
from uncertis.engineering.risk import (
    TwoSidedSpec,
    VectorSpec,
    all_conform_probability,
    global_risks_nonnormal,
    items_posterior,
    normal_error,
    sequential_conformity_plan,
    specific_risks_nonnormal,
    student_t_error,
    uniform_error,
    vector_best_retest,
    vector_retest_value,
)

normal = global_risks_nonnormal(10.0, 1.0, normal_error(0.25), lower=8.0, upper=12.0)
heavy = global_risks_nonnormal(
    10.0, 1.0, student_t_error(0.25, 5.0), lower=8.0, upper=12.0
)
limit = global_risks_nonnormal(
    10.0, 1.0, student_t_error(0.25, 30000.0), lower=8.0, upper=12.0
)
box = global_risks_nonnormal(
    10.0,
    1.0,
    uniform_error(0.25),
    lower=8.0,
    upper=12.0,
    accept_lower=8.5,
    accept_upper=11.5,
)
spec_t = specific_risks_nonnormal(
    505.0, 500.0, 20.0, student_t_error(5.0, 4.0), lower=500.0, upper=530.0
)
spec_u = specific_risks_nonnormal(
    505.0, 500.0, 20.0, uniform_error(5.0), lower=500.0, upper=530.0
)
prior = [[1.0 if i == j else 0.0 for j in range(5)] for i in range(5)]
shared = [[0.04 if i == j else 0.0 for j in range(5)] for i in range(5)]
shared = [[shared[i][j] + 0.2 for j in range(5)] for i in range(5)]
post = items_posterior([0.0] * 5, prior, shared, [0.4, 0.9, -0.2, 0.5, 0.7])
joint = all_conform_probability(post, lower=-1.0, upper=1.0)
vspec = VectorSpec((0.0, 0.0), (2.0, 2.0), 10.0, 4.0, 0.05)
choice = vector_best_retest([1.0, 0.05], [0.35, 0.35], [0.25, 0.25], vspec)
value = vector_retest_value(
    [1.0, 1.1], [0.6, 0.6], [0.5, 0.5], [0.3, 0.3], vspec, order=8
)
plan = sequential_conformity_plan(
    1.0, 0.8, 0.6, TwoSidedSpec(0.0, 2.0, 10.0, 4.0, 0.02), 4
)

normal.consumer_risk  # 0.00800608
heavy.consumer_risk  # 0.00730917
limit.consumer_risk - normal.consumer_risk  # -7.73348e-08
box.consumer_risk  # 0
box.producer_risk  # 0.10017
spec_t.conformance_probability  # 0.881398
spec_u.conformance_probability  # 0.776808
joint.probability  # 0.756952
joint.independent_product  # 0.710777
choice.components  # (1,)
value.value_of_option  # 0.443736
plan.optimal_cost  # 0.746422
plan.lookahead_cost - plan.optimal_cost  # 0.0121974
```

## 87. Non-normal inputs, interval propagation and probability boxes

The curve Monte Carlo of an earlier section draws normal inputs. Type B
information is often a rectangle, a triangle or an arcsine law (JCGM 101
clause 6.4), and Type A information with few readings is a scaled Student-t
law. `rectangular_law`, `triangular_law` and `student_t_law` build these with
the half-width or the standard deviation as the parameter (the arcsine law is
`ArcsineLaw`), and `propagate_functional_laws` draws every input from its own
stream and returns the same `FunctionalPropagation` record as the normal
Monte Carlo. A curve that is linear in independent inputs has a closed-form
mean and covariance, `linear_curve_moments`, which is the reference the draws
are checked against with `check_against_moments`: the difference is expressed
in Monte Carlo standard errors.

When an input is known only to lie in an interval, an interval is the honest
model, not a uniform law. `Interval` rounds every operation outward, so a
function written with its operators and the `interval_*` functions has a
natural extension, `natural_extension`, that encloses the range over a box. It
can be wide when an input occurs twice (`x - x * x` on `[0, 1]` gives
`[-1, 1]` for the true `[0, 0.25]`); `refine_range` bisects the box and prunes
sub-boxes against the best point values, so the enclosure stays valid
whenever it stops and `converged` says whether the tolerance was reached. A
function that is monotone in every input needs only two evaluations,
`monotone_range`, but the monotonicity is your claim; `monotonicity_violations`
searches for a counterexample and cannot prove it. The `exp`, `log`, `sin` and
`cos` enclosures widen by four units in the last place, a margin, not a
proof.

A probability box keeps distribution-function bounds instead of one law.
`PBox` has `n` cells of equal probability built from the quantile functions of
the smaller and larger bounding laws (`pbox_from_law`, `pbox_envelope` for a
finite family of laws, `pbox_from_interval` when only bounds are known).
`pbox_sum` and `pbox_product` bound the sum and the product of independent
inputs by pairing the cells; `frechet_cdf_bounds` bounds them for any
dependence and always contains the independence bounds. For two uniform laws
on `[0, 1]` with 50 cells the sum bounds at `s = 0.51` are 0.12 and 0.1404
around the exact 0.13005, and the product bounds at 0.5 are 0.8372 and 0.8568
around the exact 0.846574.

```python
from uncertis.stats.distributions import Uniform
from uncertis.uq import (
    frechet_cdf_bounds,
    law_moments,
    linear_curve_moments,
    natural_extension,
    pbox_from_interval,
    pbox_from_law,
    pbox_product,
    pbox_sum,
    propagate_functional_laws,
    rectangular_law,
    refine_range,
    triangular_law,
)

rect = rectangular_law(1.0, 0.5)
tri = triangular_law(2.0, 1.0)
law_moments(rect)[1] ** 0.5  # 0.288675
exact = linear_curve_moments([[1.0, 0.0], [1.0, 2.0]], [rect, tri])
exact.mean  # (1.0, 5.0)
exact.standard_uncertainties[1]  # 0.866025
run = propagate_functional_laws(
    lambda x, t: x[0] + x[1] * t, [rect, tri], (0.0, 2.0), 40000, 7
)
run.standard_uncertainties[1]  # 0.865933
natural = natural_extension(lambda b: b[0] - b[0] * b[0], [(0.0, 1.0)])
natural.upper  # 1
refined = refine_range(lambda b: b[0] - b[0] * b[0], [(0.0, 1.0)], tolerance=1e-6)
refined.upper  # 0.250001
refined.converged  # True
u = pbox_from_law(Uniform(0.0, 1.0), 50)
both = pbox_sum(u, u)
both.cdf_bounds(0.51)  # (0.12, 0.1404)
pbox_product(u, u).cdf_bounds(0.5)  # (0.8372, 0.8568)
frechet_cdf_bounds(u, u, [0.5, 1.5]).upper  # (0.52, 1.0)
frechet_cdf_bounds(u, u, [0.5, 1.5]).lower  # (0.0, 0.5)
vacuous = pbox_from_interval(0.0, 1.0, 10)
pbox_sum(vacuous, vacuous).cdf_bounds(1.0)  # (0.0, 1.0)
```

The laws, the interval enclosures and the probability boxes are recorded
as [EQ-MEAS-GUM-040] to [EQ-MEAS-GUM-045].

## 88. Hunter-Schmidt and empirical-Bayes heterogeneity and a profile-likelihood interval

The random-effects estimators of `tau^2` in `tau2_estimate` leave out two that
the metafor paper lists. The Hunter-Schmidt estimator is a closed form of
Cochran's `Q` at the weights `1 / v_i`: `HS = (Q - k) / sum(1/v)`, and `HSk`
multiplies `Q` by `k / (k - 1)`. Both ignore `tau^2` in the weights and are
negatively biased when `tau^2` is small (`E HS = (tau^2 tr P - 1) / S1`,
derived here); they are truncated at zero and `tau2_unconstrained` keeps the
raw value. The empirical-Bayes estimator `EB` is found by the scoring step
`tau^2 <- tau^2 + (k Q(tau^2) / (k - 1) - k) / sum w`, whose fixed point solves
`Q(tau^2) = k - 1`: it is the Paule-Mandel root, reached by another route, and
the two agree to 1e-10 on the 13 BCG trials. The formulas follow lines 1467-1485,
1787-1830 and 1922-1944 of the metafor 5.2-1 R source for an intercept-only
model; the paper prints no value for them.

`tau2_profile_likelihood_interval` inverts the likelihood-ratio test: the
interval is the set of `tau^2 >= 0` whose twice log-likelihood drop from the
maximum is at most the chi-square(1) quantile, under ML or REML. When
`tau^2 = 0` is inside the set the lower limit is zero (`lower_at_boundary`).
The cut is the plain chi-square(1) quantile, so a true value of zero is
covered with probability near `(1 + level) / 2` and the interval is
conservative there. On the BCG data the REML interval is 0.1153 to 0.9647 (the
Q-profile interval is 0.1197 to 1.1115), and with seeded replications at
`tau^2 = 0.3` the REML interval covers 0.9500 (MCSE 0.0082) and the ML interval
0.9271 (MCSE 0.0098) of 700 sets.

```python
from uncertis.measurement import (
    log_risk_ratio_effects,
    tau2_estimate,
    tau2_hs_eb,
    tau2_profile_likelihood_interval,
)

y, v = log_risk_ratio_effects(
    [4, 6, 3, 62, 33, 180, 8, 505, 29, 17, 186, 5, 27],
    [119, 300, 228, 13536, 5036, 1361, 2537, 87886, 7470, 1699, 50448, 2493, 16886],
    [11, 29, 11, 248, 47, 372, 10, 499, 45, 65, 141, 3, 29],
    [128, 274, 209, 12619, 5761, 1079, 619, 87892, 7232, 1600, 27197, 2338, 17825],
)
hs = tau2_hs_eb(y, v, method="HS")
hsk = tau2_hs_eb(y, v, method="HSk")
eb = tau2_hs_eb(y, v, method="EB")
hs.tau2  # 0.228363
hsk.tau2  # 0.24917
eb.tau2  # 0.318068
eb.tau2_se  # 0.173663
tau2_estimate(y, v, method="PM").tau2  # 0.318068
reml = tau2_profile_likelihood_interval(y, v)
ml = tau2_profile_likelihood_interval(y, v, restricted=False)
reml.tau2_hat  # 0.313243
reml.lower  # 0.115266
reml.upper  # 0.964695
ml.lower  # 0.105077
ml.upper  # 0.833912
flat = tau2_profile_likelihood_interval([0.10, 0.11, 0.09, 0.10], [0.5, 0.4, 0.6, 0.5])
flat.lower  # 0
flat.upper  # 1.28823
flat.lower_at_boundary  # True
```

The estimators are recorded as [EQ-MEAS-INT-040] and the interval as
[EQ-MEAS-INT-041].

## 89. Bayesian gauge intervals, parts as resampling units and run lengths with an estimated baseline

The moment and chi-square intervals of the gauge study give no usable
interval when a component is negative, and the percentile bootstrap of the
fitted model leaves the parts out of the resampling. `gibbs_variance_components`
puts an inverse-gamma prior on each variance and a flat or normal prior on the
mean and keeps the random effects in the state, so every full conditional is a
normal or an inverse-gamma law (`full_conditional_laws` states them, and each
is checked here against brute-force normalisation of `log_joint_density` on a
grid). The variances are drawn without truncation: the gauge variance, the
percent contribution and the distinct-category count are posterior functionals
and the interval is equal-tailed. The default prior `IG(1, 0.01)` carries the
squared units of the readings; set it. The intervals are credible intervals of
that prior. Parameters drawn from the prior are covered at the nominal share,
but at a fixed truth the between-variance interval of ten groups of three
readings covered 0.8625 (MCSE 0.039, 80 sets).

`crossed_cluster_bootstrap` moves whole parts (all operators and replicates)
as the unit. With the operators fixed, the estimators are smooth functions of
part-level averages and the resampling reproduces the sampling variability of
the parts (derived here); operator sampling variability is not in the interval.
Resampling the readings inside the cells (`resample="readings"`) leaves the
part-to-part variability out and is the comparison: on a known model of 20
parts the intervals of the part variance covered 0.8833 with parts as units
and 0.0833 with readings as units (60 simulated studies, MCSE about 0.04).

A chart limit made from `m` reference samples is itself random. The run length
given the estimates is `1 / p` for a Shewhart chart and the solution of an
integral equation for an EWMA chart; `shewhart_arl_estimated` and
`ewma_arl_estimated` average it over the sampling law of the centre and of the
standard deviation by numerical integration. For ten reference subgroups of five, the average is longer than the
known-parameter value at `L = 3` and shorter at `L = 2`, and it is
infinite when the degrees of freedom are too few (`finite_expectation` flags
the tail condition, a Laplace argument, not a theorem for the EWMA chart).

```python
from uncertis.measurement import (
    InverseGammaPrior,
    crossed_cluster_bootstrap,
    crossed_layout,
    ewma_arl_estimated,
    gibbs_variance_components,
    shewhart_arl_estimated,
)

y = [
    [[10.1, 10.3], [10.4, 10.2], [10.0, 10.1]],
    [[12.2, 12.0], [12.5, 12.6], [12.1, 12.2]],
    [[9.4, 9.6], [9.9, 9.8], [9.5, 9.3]],
    [[11.0, 11.2], [11.4, 11.3], [10.9, 11.1]],
    [[13.1, 12.9], [13.4, 13.3], [13.0, 13.2]],
]
post = gibbs_variance_components(
    crossed_layout(y), priors=InverseGammaPrior(2.0, 0.05), draws=4000, seed=1
)
parts = crossed_cluster_bootstrap(y, replicates=499, seed=1)
naive = crossed_cluster_bootstrap(y, resample="readings", replicates=499, seed=1)
shew = shewhart_arl_estimated(10, n=5, width=3.0)
ewma = ewma_arl_estimated(25, smoothing=0.2, width=2.5)
post.intervals["repeatability"].estimate  # 0.0162388
post.intervals["repeatability"].lower  # 0.00882967
post.intervals["repeatability"].upper  # 0.0297011
post.intervals["percent_contribution"].lower  # 1.57958
post.intervals["percent_contribution"].upper  # 18.5933
parts.intervals["percent_contribution"].lower  # 1.34088
parts.intervals["percent_contribution"].upper  # 13.9213
naive.intervals["percent_contribution"].lower  # 1.51517
naive.intervals["percent_contribution"].upper  # 2.66479
shew.value  # 532.896
shew.known_parameter_arl  # 370.398
ewma.value  # 143.493
ewma.known_parameter_arl  # 141.098
```

The sampler is recorded as [EQ-MEAS-MSA-024], the bootstrap as
[EQ-MEAS-MSA-025] and the run lengths as [EQ-MEAS-MSA-026].

## 90. Unbalanced split-plot layouts and carryover of second order

A split-plot layout with unequal numbers of whole plots per level of the
whole-plot factor A, or with missing sub-plot runs, has no classical
analysis of variance. `analyze_split_plot_kr` fits the cell-means model by REML
with a random intercept for every whole plot and tests A, the sub-plot factor
B and A:B with the Kenward-Roger F of `stats.inference.kenward_roger_test`
[EQ-MEAS-DOE-050]. The hypotheses are equalities of unweighted means over the
other factor, so they do not change with the cell counts. Beside every test
the result carries the naive F, the same contrast with the unadjusted
covariance referred to `F(d, n - cells)`: it treats the observations as
independent and is anti-conservative for A when the whole-plot variance is
positive. In a balanced layout with a positive whole-plot variance estimate
the Kenward-Roger test is the classical split-plot F test, A against the
whole-plot error and B and A:B against the split-plot error, to about `1e-10`
[EQ-MEAS-DOE-051]. In a seeded simulation of the A test (whole plots 2, 3 and
2, four levels of B, eight of 28 runs removed, whole-plot standard deviation 3,
error 1, no effect, 120 replications) the Kenward-Roger test rejects at 5 % in
6 of 120 (share 0.0500, MCSE 0.0199) and the naive test in 14 of 120 (0.1167).
That is one configuration, not a guarantee: the Kenward-Roger test is an
approximation in an unbalanced layout. When the REML whole-plot variance is
zero it does not exist and the call is refused.

`analyze_crossover_carryover` extends the least-squares crossover model with
a second-order carryover `nu` from the treatment two periods earlier, in exact
rational arithmetic [EQ-MEAS-DOE-052]. `extra_period_design` repeats the last
period of every sequence, and `lag_balance` counts the ordered pairs of
treatments at distance 1 or 2 [EQ-MEAS-DOE-053]. A Williams design alone is
saturated for the second-order model (four treatments: 16 runs, 16
parameters); the example below repeats the last period of the Williams design
of three treatments, which leaves 9 residual degrees of freedom and the exact
variance factors `17/57`, `8/19` and `15/19` for the difference of two
treatments in the direct, first-order and second-order effects. Its lag-1 pairs
are balanced (2 each) with each treatment following itself twice, and its lag-2
pairs are balanced too.

```python
from uncertis.measurement.design import (
    analyze_crossover_carryover,
    analyze_split_plot_kr,
    classical_split_plot_anova,
    extra_period_design,
    lag_balance,
    williams_design,
)

counts = [2, 3, 2]
shift = [1.2, -0.8, 0.5, 1.6, -1.1, 0.3, -0.4]
skip = {(0, 1), (3, 0), (5, 2)}
plot, a_level, b_level, y = [], [], [], []
k = 0
for i, c in enumerate(counts):
    for _ in range(c):
        for j in range(3):
            if (k, j) in skip:
                continue
            plot.append(k)
            a_level.append(i)
            b_level.append(j)
            y.append(10 + 0.8 * i + 0.5 * j + shift[k] + ((3 * k + 7 * j) % 5 - 2) / 4)
        k += 1
fit = analyze_split_plot_kr(plot, a_level, b_level, y)
test_a = fit.effect("A")

bp, ba, bb, by = [], [], [], []
for k in range(6):
    for j in range(3):
        bp.append(k)
        ba.append(k % 2)
        bb.append(j)
        by.append(
            5 + 0.7 * (k % 2) + 0.4 * j + shift[k] + ((2 * k + 5 * j) % 7 - 3) / 5
        )
balanced = analyze_split_plot_kr(bp, ba, bb, by)
classical = classical_split_plot_anova(bp, ba, bb, by)

design = extra_period_design(williams_design(3))
tau, lam, nu = [0.5, 0.0, -0.5], [0.4, -0.1, -0.3], [0.2, 0.0, -0.2]
resp = []
for i, seq in enumerate(design.sequences):
    row = []
    for j, t in enumerate(seq):
        v = 3 + 0.2 * i + 0.7 * j + tau[t]
        v += lam[seq[j - 1]] if j >= 1 else 0.0
        v += nu[seq[j - 2]] if j >= 2 else 0.0
        row.append(v + ((i * 3 + j * 5) % 7 - 3) / 10)
    resp.append(row)
co = analyze_crossover_carryover(design, resp)

fit.n_observations  # 18
test_a.denominator_df  # 4.0158
test_a.p_value  # 0.509718
test_a.naive_df  # 9
test_a.naive_p_value  # 0.477939
fit.effect("B").denominator_df  # 5.10076
balanced.effect("A").scaled_statistic  # 0.916935
classical[0].statistic  # 0.916935
balanced.effect("A").denominator_df  # 4
classical[0].denominator_df  # 4
co.df  # 9
co.difference("direct", 0, 1)[0]  # 0.665789
co.difference("carryover1", 0, 1)[0]  # 0.426316
co.difference("carryover2", 0, 1)[0]  # -0.0210526
co.difference("direct", 0, 1)[1]  # Fraction(17, 57)
co.difference("carryover1", 0, 1)[1]  # Fraction(8, 19)
co.difference("carryover2", 0, 1)[1]  # Fraction(15, 19)
lag_balance(design, 1).off_diagonal_count  # 2
lag_balance(design, 1).diagonal_counts  # (2, 2, 2)
lag_balance(design, 2).off_diagonal_count  # 2
```

## 91. Unknown error variances, uncertain reference values and a shared reference

The Bayesian errors-in-variables line of section 71 takes the standard
uncertainties of the reference values and of the indications as stated.
`bayesian_eiv_line_replicates` learns them: each point carries several
readings of the reference and of the indication, the variance of a single
reading gets an inverse-gamma prior (`EivVariancePrior`), and the within-point
sums of squares update it. Every block of the Gibbs sweep stays conjugate; with
a prior concentrated at a value the sampler is the known-variance one on the
point means, which is how a stated variance is kept. At least one point needs
two readings of each quantity, otherwise only the prior identifies the
variances and the function refuses. A credible interval is not a confidence
interval, so `eiv_replicate_coverage_study` reports the shares of the slope and
of both variances with their binomial standard errors.

A reference value that is known only as a stated number with an uncertainty
`r_i` adds `b^2 r_i^2` to the variance of the indication, where `b` is the
slope: the weights depend on the parameter that is estimated.
`uncertain_reference_line` maximises the likelihood with the logarithm of the
determinant included, which a plain effective-variance least squares leaves
out. One reference value shared by all standards or all laboratories adds the
rank-one term `b^2 s^2` (line) or `s^2` (consensus) times the matrix of ones.
A constant added to every indication is absorbed by the intercept, so the
restricted slope, the consensus value and the estimate of the between-laboratory
variance do not change, and `s^2` is only added to the variance of the
intercept or of the consensus value. The shared reference is therefore not dark
uncertainty. At zero reference uncertainty the results are the weighted line
and `consensus_with_reference_uncertainty`.

```python
from uncertis.measurement import (
    EivPrior,
    EivVariancePrior,
    bayesian_eiv_line_replicates,
    consensus_with_shared_reference,
    uncertain_reference_line,
)

x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
z = [3.1, 4.8, 7.3, 8.9, 11.2, 12.8, 15.3, 16.9]
fit = uncertain_reference_line(x, z, 0.3, 0.25)
fit_shared = uncertain_reference_line(
    x, z, 0.3, 0.25, shared_uncertainty=1.0, restricted=True
)
fit.slope  # 1.97822
fit.u_slope  # 0.0880384
fit.u_slope_baseline  # 0.046291
fit.u_intercept  # 0.445843
fit_shared.u_intercept  # 2.03096

labs = [10.2, 9.1, 11.4, 10.0, 12.3, 8.7, 10.9]
u = [0.3, 0.5, 0.4, 0.6, 0.45, 0.35, 0.5]
cons = consensus_with_shared_reference(labs, u, shared_uncertainty=0.8, method="REML")
cons.mu  # 10.3689
cons.tau2  # 1.43989
cons.fit.u_mu  # 0.484121
cons.u_mu  # 0.935079

xr = [
    [0.8, 1.2],
    [1.7, 2.0, 2.3],
    [2.8, 3.2],
    [3.6, 3.9, 4.1, 4.4],
    [4.9, 5.1],
    [5.6, 6.0, 6.4],
]
zr = [
    [2.5, 3.1],
    [4.5, 4.9, 5.3],
    [6.9, 7.1],
    [8.4, 8.8, 9.2, 9.6],
    [10.6, 11.0],
    [12.0, 12.4, 12.8],
]
prior = EivVariancePrior(EivPrior(10.0, 10.0, 3.5, 10.0, 2.0, 2.0), 3.0, 0.4, 3.0, 0.4)
post = bayesian_eiv_line_replicates(xr, zr, prior, iterations=3000, burn_in=500, seed=1)
post.summary("slope").mean  # 1.96218
post.summary("slope").sd  # 0.124888
post.summary("variance_x").mean  # 0.111978
post.summary("variance_z").mean  # 0.167899
```

Values were produced by running exactly this block.

The line with unknown error variances, the reference variance that depends
on the slope and the shared reference are recorded as [EQ-MEAS-CAL-050] to
[EQ-MEAS-CAL-054].

## 92. Curved and hierarchical drift, time to out-of-tolerance and a cost-based interval

The straight drift of section 38 (`fit_linear_drift`) is a first approximation. Many instruments
settle after an adjustment: the deviation starts at `a` and approaches
`a + b` with the time constant `1 / k`. `fit_exponential_drift` fits
`a + b (1 - exp(-k t))` by Gauss-Newton from the best fixed-rate straight
fit on a grid, and `ExponentialDriftFit.predict` gives the delta-method
interval of the curve or of a new reading from `s^2 (J' J)^-1`
[EQ-MEAS-TRC-020]. Without noise the curve is recovered to rounding
(1e-15 relative on `(a, b, k) = (0.02, 0.35, 0.25)`); with 24 readings and
`sigma = 0.02` the 95 % interval of a new reading at 12 months covered 0.957
of 1000 seeded histories (standard error 0.006). A history that is still
straight or already flat does not identify `k` and is refused, because the
normal matrix is singular.

For several instruments of one type, `fit_hierarchical_drift` takes a line
per instrument with the intercept and slope drawn from a common law
`N(beta, G)`. The within-instrument variance is pooled, `G` is the sample
covariance of the own lines minus the mean sampling covariance (unbiased,
then projected onto the positive semidefinite matrices; `truncated` says
when that changed it), the type line is the generalized least-squares
combination, and each instrument gets a shrunk line between its own fit and
the type line [EQ-MEAS-TRC-021]. A new reading of a fitted instrument has
the standard deviation `own.sd_line` of its line plus `sigma`; a reading of
a new instrument adds the spread `G` of the type. Everything equals the dense
mixed-model solution to 1e-10. The predictive intervals take the variance
components as known, so they are optimistic for few instruments: with ten
instruments the 95 % interval covered 0.935.

A calibration record is an event (found out of tolerance at `t`) or a right
censored time (still in tolerance when recalibrated). `fit_weibull_oot`
fits `S(t) = exp(-(t / eta)^beta)` by maximum likelihood [EQ-MEAS-TRC-022]
and `weibull_interval` solves `S(T) = target` for the longest interval that
keeps the in-tolerance probability at or above the target, optionally
with a lower confidence limit from the delta method and never beyond the
policy maximum [EQ-MEAS-TRC-023]. The check times are taken as exact: an
instrument found out of tolerance has crossed some time before, so the fitted
law is shifted to later times. Dropping the censored records is worse (on
the test data the scale falls from 2.15 to 1.46).

`cost_optimal_interval` states its cost model: calibrations are renewal
points `T` apart, each costs `c_cal`, and an instrument that crossed before
`T` is used out of tolerance until the next calibration at `c_oot` per unit
time, so `C(T) = (c_cal + c_oot E[(T - X)^+]) / T` [EQ-MEAS-TRC-024]. The
minimizer solves `E[X; X <= T] = c_cal / c_oot` and is a gamma quantile; at
the minimum `C = c_oot F(T*)`. If a calibration costs more than `c_oot`
times the mean time to out-of-tolerance there is no finite minimizer and the
result says so. The costs are inputs that a person sets; the interval is a
recommendation for review.

```python
import math
import random

from uncertis.measurement import (
    CostModel,
    DriftHistory,
    OotRecord,
    cost_optimal_interval,
    fit_exponential_drift,
    fit_exponential_oot,
    fit_hierarchical_drift,
    fit_weibull_oot,
    weibull_interval,
)

rng = random.Random(15)
times = [0.5 * k for k in range(1, 25)]
readings = [
    0.02 + 0.35 * (1.0 - math.exp(-0.25 * t)) + rng.gauss(0.0, 0.01) for t in times
]
curve = fit_exponential_drift(times, readings)
band = curve.predict(15.0)

grid = [0.0, 3.0, 6.0, 9.0, 12.0]
intercepts = [0.10, -0.05, 0.02, 0.15, -0.10, 0.05]
slopes = [0.030, 0.045, 0.020, 0.050, 0.025, 0.040]
histories = [
    DriftHistory(
        tuple(grid),
        tuple(
            a + b * t + ((3 * j + 7 * i) % 5 - 2) / 100.0 for i, t in enumerate(grid)
        ),
    )
    for j, (a, b) in enumerate(zip(intercepts, slopes))
]
type_fit = fit_hierarchical_drift(histories)
own = type_fit.predict(0, 12.0)
new = type_fit.predict_new_instrument(12.0)

records = []
for i in range(60):
    crossing = 2.0 * (-math.log(1.0 - (i + 0.5) / 60.0)) ** (1.0 / 1.8)
    check = (1.0, 1.8, 2.6, 3.4)[i % 4]
    records.append(OotRecord(min(crossing, check), crossing <= check))
weibull = fit_weibull_oot(records)
rate = fit_exponential_oot(records)
plan = weibull_interval(weibull, 0.9, confidence=0.95, max_interval=3.0)
costs = CostModel(calibration_cost=1.0, oot_cost_rate=3.0)
best = cost_optimal_interval(weibull.eta, weibull.beta, costs, max_interval=3.0)

curve.intercept  # 0.0222235
curve.amplitude  # 0.351411
curve.rate  # 0.242406
curve.asymptote  # 0.373635
band.mean  # 0.364373
band.lower  # 0.336255
band.upper  # 0.392491
type_fit.fixed_effects[0]  # 0.0266667
type_fit.fixed_effects[1]  # 0.0352778
type_fit.sigma2  # 0.000263889
type_fit.g[1][1]  # 0.00012642
type_fit.truncated  # False
type_fit.ols[0][1]  # 0.0316667
type_fit.shrunk[0][1]  # 0.0320926
own.mean  # 0.471925
own.sd_line  # 0.012429
new.sd_line  # 0.212497
weibull.n_events  # 39
weibull.eta  # 2.00153
weibull.beta  # 1.81802
weibull.loglik  # -61.4051
rate.eta  # 2.19755
plan.point_interval  # 0.580481
plan.interval  # 0.434161
best.unconstrained  # 1.37636
best.interval  # 1.37636
best.cost_rate  # 1.19168
best.oot_probability  # 0.397227
```

## 93. Betting while sampling without replacement, GRAPA bets and the protocol link

The betting sequences of an earlier section assume independent draws. An
audit or a lot inspection samples a finite population of `N` values in
`[0, 1]` without replacement, and then the population mean `m` is the only
unknown: what is random is the order. Section 5 of Waudby-Smith and Ramdas
replaces the fixed null mean by the mean of the elements not yet seen,
`m_t = (N m - sum of the earlier draws) / (N - t + 1)`, and bets against it:
`K_t(m) = prod (1 + lambda_i (X_i - m_i))` is a nonnegative martingale at the
true mean for every predictable bet in `(-1/(1 - m_i), 1/m_i)`
(Proposition 4). `wor_log_capital` and `wor_log_capital_from_bets` compute
it, and `wor_confidence_sequence` keeps the grid values of `m` whose capital
stays below `1 / alpha`. A candidate whose `m_t` leaves `[0, 1]` cannot be
the mean of any list in `[0, 1]` that gave the data; its capital is infinite.
The martingale property is not taken on trust: the tests enumerate all
orders of a five-point population and check that the average of the next
capital over the unseen elements equals the current capital to 1e-12, and
that the sequence covers the true mean in all 720 orders of a six-point
population at `alpha = 0.1` (it misses 102 of the 720 at `alpha = 0.5`,
below the allowed 360).

Two bets of Appendix B are added. GRAPA solves the estimating equation (42),
`mean((X_i - m_t) / (1 + lambda (X_i - m_t))) = 0`, by bisection (the score
is strictly decreasing in the bet), and aGRAPA replaces `1 / (1 + y)` by
`1 - y`, which gives `(mu_hat - m_t) / (sigma2_hat + (mu_hat - m_t)^2)`. With
the empirical mean and variance this is exactly one Newton step of the GRAPA
equation from zero, so the two agree to second order when the sample mean is
near `m_t`. Both are truncated to `[-c/(1 - m_t), c/m_t]`. The paper does not
print the without-replacement versions; here `m_t` replaces `m`, as its Remark
4 describes. The hedged Theorem 4 sequence is `wor_hedged_confidence_sequence`;
for a huge `N` it reproduces the with-replacement process, and at `t = N` it
is confined to an interval of width `1 / N` around the mean, not to the single
point, because the process only learns that `m_N` must lie in `[0, 1]`.

`BettingPlan` writes the settings of such a sequence, the looks, efficacy and
conditional-power futility boundaries of a one-sided plan from
`one_sided_futility_plan`, and the seed of the random order into the analysis
text of an `ExperimentProtocol`, so the fingerprint is stable across runs and
changes with every setting. The boundaries are recorded, not enforced: the
betting sequence is valid at every sample size on its own.

```python
from uncertis.measurement.design import (
    ExperimentProtocol,
    ProtocolFactor,
    agrapa_bet,
    attach_betting_plan,
    betting_plan,
    betting_plan_of,
    grapa_bet,
    one_sided_futility_plan,
    run_betting_plan,
    wor_conditional_mean,
    wor_confidence_sequence,
    wor_hedged_confidence_sequence,
    wor_log_capital,
)

population = (0.05, 0.2, 0.35, 0.6, 0.85, 1.0)
order = (0.6, 0.05, 1.0, 0.35, 0.2, 0.85)
mean = sum(population) / 6
wor_conditional_mean(mean, 0.65, 3, 6)  # 0.6
wor_log_capital(order, 6, mean)[-1]  # -0.94654
wor_log_capital(order, 6, 0.3)[-1]  # inf
grapa_bet(order[:3], 0.5)  # 0.324732
agrapa_bet(order[:3], 0.5, regularised=False)  # 0.324324
agrapa_bet(order[:3], 0.5)  # 0.257227
hedged = wor_hedged_confidence_sequence(order, 6, 0.1, grid_size=300)
hedged.lower[-1]  # 0.366667
hedged.upper[-1]  # 0.533333
wor_confidence_sequence(order, 6, 0.1, grid_size=300).widths[-1]  # 0.166667
futility = one_sided_futility_plan(
    [4.0, 3.0, 2.5, 2.0], [0.25, 0.5, 0.75, 1.0], drift=3.0, threshold=0.2
)
plan = betting_plan(6, 0.1, seed=7, grid_size=300, futility=futility)
protocol = ExperimentProtocol(
    "lot audit", (ProtocolFactor("lot", ("a", "b")),), "defect share", "betting"
)
attached = attach_betting_plan(protocol, plan)
plan.sampling_order()  # (4, 0, 5, 3, 1, 2)
plan.futility_boundaries[0]  # -1.95773
betting_plan_of(attached) == plan  # True
attached.fingerprint() == attach_betting_plan(protocol, plan).fingerprint()  # True
run_betting_plan(plan, population).widths[-1]  # 0.166667
```

The capital process, the bets, the hedged sequence and the plan record are
[EQ-MEAS-PLAN-050] to [EQ-MEAS-PLAN-053].

## 94. Pure error, peak memory and the full run of the newer benchmark rows

Row M06 of the measurement benchmark scored aliases, coefficients against
effects and Lenth's screening test, all on designs without replicated
settings. A replicated design allows a split that an unreplicated one does
not: the residual sum of squares separates into pure error (responses about
the mean of their own setting, `n - s` degrees of freedom for `n` runs at `s`
distinct settings) and lack of fit (the remainder). The new M06 cases score
three situations. A replicated eddy-current 2^3 (the handbook responses plus
and minus constructed offsets, so the coefficients stay those of the handbook
and the pure error is `2 sum d^2` on 8 degrees of freedom); for the
main-effects model the lack of fit is `16` times the sum of squares of the
four dropped coefficients on 4 degrees of freedom. A central composite design
with four centre runs, whose 15 distinct settings give 3 degrees of freedom.
And a seeded simulation in which the pooled pure-error mean square averages
`sigma^2` and its sum of squares over `sigma^2` falls below the 0.95 quantile
of chi-square(3) with probability 0.95. The negative case is the unreplicated
2^3: it has no pure error, and reading the residual of the main-effects model
as one gives 0.0932 against 0.0021, because that residual is interaction.

```python
from uncertis.measurement.design import full_factorial, two_level_effects

y1 = [1.7, 4.57, 0.55, 3.39, 1.51, 4.59, 0.67, 4.29]
d = [0.02, -0.03, 0.05, -0.01, 0.04, -0.02, 0.03, -0.04]
rows = full_factorial(3) * 2
y = [a + b for a, b in zip(y1, d, strict=True)]
y += [a - b for a, b in zip(y1, d, strict=True)]
fit = two_level_effects(rows, y, "ABC")
pairs = list(zip(y[:8], y[8:], strict=True))
ss_pure = sum((a - b) ** 2 / 2 for a, b in pairs)
main = two_level_effects(rows, y, "ABC", ["A", "B", "C"])
fitted = [
    main.coefficients["I"]
    + sum(main.coefficients[t] * r[j] for j, t in enumerate("ABC"))
    for r in rows
]
rss = sum((obs - fit_) ** 2 for obs, fit_ in zip(y, fitted, strict=True))

fit.coefficients["A"]  # 1.55125
ss_pure  # 0.0168
ss_pure / 8  # 0.0021
rss - ss_pure  # 0.7453
((rss - ss_pure) / 4) / (ss_pure / 8)  # 88.7262
```

The benchmark now records the peak Python allocation of each row with
`tracemalloc`. The measurement is one extra, untimed call of each case after
the timed runs (tracing slows execution several-fold and would distort the wall
times), the row value is the largest peak over its cases, and it is printed
beside the row's wall time and written to the JSON file (`rows`). Memory held
by extension modules outside the Python allocator is not seen, and objects
cached by earlier cases are not counted again. `python benchmarks/measurement.py --newer`
runs, at full size, the rows that the first full run did not hold (all except
M01, M04, M08, M10, M14 and M18) and writes
`benchmarks/results/measurement-full-newer.json`; the test suite runs one
such row at full size and the whole set only with `UNCERTIS_SLOW=1`.

## 95. The equation of the equinoxes, apparent and local sidereal time, and polar motion in longitude

`measurement.frames.sidereal_time` completes section 2.6.2 of USNO Circular 179
(Kaplan 2005) on top of the Greenwich mean sidereal time of
`measurement.frames.earth_time`. Apparent sidereal time adds the equation of the
equinoxes, eq. (2.13): `GAST = GMST + E / 15` seconds. `E` is eq. (2.14), the
nutation in longitude times the cosine of the mean obliquity plus nine printed
complementary sine terms; the circular ends that series in "..." and the terms
it does not print are not included. The nutation in longitude `Delta psi` is
the sum of eq. (5.15) over the printed IAU 2000A series, of which the module
carries terms 1 to 30 of 1365 (the table was read from the rendered page and
the circular's own worked term 6 is reproduced to 1e-14 arcsecond). A 30-term
sum is not the full series, and the circular gives no truncation error for it,
so a caller who has the complete `Delta psi` passes it as `dpsi_arcsec`. Local
mean and apparent sidereal time add `240 lambda` seconds for a longitude of
`lambda` degrees east, eq. (2.15). For LAST the longitude must be the one
corrected for polar motion, eq. (2.16): `lambda = lambda_G + (xp sin lambda_G
+ yp cos lambda_G) tan phi_G / 3600`, with the pole coordinates `xp`, `yp` in
arcseconds; the formula is first order in them and the module refuses the
poles. `wobble_matrix` gives the full matrix of eq. (6.15) and its first-order
form, and `tio_locator_arcsec` the term `s' = -47 microarcseconds T`.

The circular prints no value of `E`, GAST or LAST, so the checks are
identities and an independent route: `Eo = theta - GAST` in arcseconds equals
the equation of the origins of eq. (6.2), which carries the same coefficients
with opposite signs (agreement 1.4e-10 arcsecond), `GAST - GMST = E / 15`,
`LAST - GAST = 240 lambda`, and the polar-motion correction against the
longitude of the unit vector rotated by the full wobble matrix, whose
difference is second order and falls by a factor 4 when `xp` and `yp` are
halved. The pole coordinates below are illustrative values of the right size,
not a published pair.

```python
from datetime import date

from uncertis.measurement import (
    Ut1UtcTable,
    UtcCalendar,
    equation_of_equinoxes_arcsec,
    julian_centuries_tt,
    nutation_in_longitude_arcsec,
    polar_motion_longitude_correction_arcsec,
    sidereal_times,
    utc_to_earth_time,
    wobble_matrix,
)

rows = (  # IERS Bulletin A, 26 November 2026, MJD 61364 to 61370
    (61364, -0.076561, 0.000010),
    (61365, -0.078384, 0.000009),
    (61366, -0.080119, 0.000010),
    (61367, -0.081676, 0.000013),
    (61368, -0.082975, 0.000012),
    (61369, -0.084020, 0.000011),
    (61370, -0.084960, 0.000017),
)
table = Ut1UtcTable(
    tuple(r[0] for r in rows), tuple(r[1] for r in rows), tuple(r[2] for r in rows)
)
chain = utc_to_earth_time(UtcCalendar(date(2026, 11, 25), 12, 0, 0), table)
t = julian_centuries_tt(chain.tt)
st = sidereal_times(
    chain.ut1, t, 10.0, 52.5, xp_arcsec=0.12, yp_arcsec=0.43
)  # xp, yp illustrative

t  # 0.268994
nutation_in_longitude_arcsec(0.0)  # -13.9325
equation_of_equinoxes_arcsec(0.0)  # -12.7807
equation_of_equinoxes_arcsec(t)  # 7.72844
st.gmst  # 58667.0
st.equation_of_equinoxes  # 0.515229
st.gast  # 58667.5
st.longitude_degrees  # 10.0002
st.lmst  # 61067.0
st.last  # 61067.5
polar_motion_longitude_correction_arcsec(10.0, 52.5, 0.12, 0.43)  # 0.579030
wobble_matrix(0.12, 0.43)[0][2]  # -5.81776e-07
```

The arguments, the nutation terms, the equation of the equinoxes, the
sidereal times and the polar-motion corrections are recorded as
[EQ-MEAS-TIME-030] to [EQ-MEAS-TIME-035].

## 96. Total-variation reconstruction and order selection of ARX and ARMAX models

A sampled signal that is flat between a few jumps is poorly served by a
quadratic smoothness penalty, which rounds the jumps. `tv_reconstruction`
minimizes `(1/2) ||y - H x||^2 + lambda ||D x||_1`, with `D` the forward
difference, `H` the identity (denoising), the causal convolution matrix of an
impulse response (`impulse_response=`) or any matrix of `N` columns
(`operator=`), and `lambda` a weight on an unsquared penalty. The solver is an
alternating-direction iteration derived for this problem: one Cholesky factor
of `H'H + rho D'D`, a soft threshold of the differences, and stopping when the
primal and dual residuals are small; the support found is then polished by an
exact solve on its sign pattern. What the result carries is a certificate of
optimality that does not depend on the solver: the problem is convex, so `x`
is a solution exactly when `H'(y - H x) = lambda D' w` for a vector `w` equal
to the sign of each jump and at most one in size on each flat step. `D'` is
invertible on the zero-sum vectors, so `w` is the negative cumulative sum of
`H'(y - H x) / lambda`, and `tv_certificate` reports the three violations
(total sum, sign at the jumps, bound at the flat steps) in units of `w`. The
estimate was compared with the exhaustive optimum over all `3^(N-1)` sign
patterns in exact rational arithmetic (agreement to `2e-16`) and with the
total-variation routine of `uncertis.inverse` (agreement to `8e-9`, the
tolerance of that routine).

For noiseless data that are constant on segments and `H = I`, a weight small
enough to keep every jump has the closed form `x_k = c_k - lambda (s_left -
s_right) / L_k` on a segment of length `L_k` and level `c_k` (`s` the sign of
the jump at a boundary, zero at the ends of the record): the jumps are
recovered exactly and the levels lose contrast by `lambda / L_k`, which is the
bias of total variation and is not corrected (`tv_piecewise_constant_solution`).
With a blur the error is exactly linear in `lambda` while the sign pattern is
the truth's, and it vanishes at `lambda = 0`, where `tv_reconstruction`
returns the least-squares solution `H^-1 y`. That limit is the only point at
which total variation and the Tikhonov estimate of `tikhonov_deconvolution`
coincide: the penalties differ in kind (`|.|` against a square), so no weight
makes one equal to the other, and at a positive weight only the
total-variation estimate has exactly flat steps. An operator that sends the
constant signal to zero is refused (the problem is not determined), and so is
a run that does not converge.

`select_arx_order` and `select_armax_order` choose `(na, nb)` or `(na, nb, nc)`
from a box of candidates by three classical criteria of the residual sum of
squares `RSS` of `n` residuals with `p` estimated coefficients:
`AIC = n ln(RSS/n) + 2p`, `BIC = n ln(RSS/n) + p ln n` and
`FPE = (RSS/n)(n + p)/(n - p)`, for Gaussian errors with a constant that is
the same for every candidate dropped (`order_criteria`). Models of different
size would otherwise be scored on different numbers of rows, so every
candidate is fitted to the same last `N - max(first row)` rows. A fit that is
refused (rank deficiency, an iteration that does not converge) is listed in
`failures` with its message. AIC and FPE overfit with a probability that does
not vanish: between the true order and one more coefficient the larger model
wins when a one-degree-of-freedom likelihood-ratio statistic exceeds 2, which
asymptotically has probability `erfc(1) = 0.157` (BIC: `erfc(sqrt(ln n / 2))`,
0.019 at 248 rows), and seeded simulations of 400 ARX records gave 0.1425 and
0.0200. The criteria rank structures; they do not test the residuals of the
chosen model.

```python
import random

from uncertis.measurement import (
    order_criteria,
    select_arx_order,
    tv_certificate,
    tv_piecewise_constant_solution,
    tv_reconstruction,
)

y = [0.0] * 6 + [2.0] * 5 + [-1.0] * 4 + [0.5] * 5
exact = tv_reconstruction(y, 0.06)
exact.x[0]  # 0.01
exact.jumps  # (5, 10, 14)
tv_piecewise_constant_solution(y, 0.06)[0]  # 0.01
exact.certificate.max_violation < 1e-12  # True

rng = random.Random(4)
noisy = [v + rng.gauss(0.0, 0.3) for v in y]
fit = tv_reconstruction(noisy, 1.2)
fit.jumps  # (5, 10, 14)
fit.total_variation  # 3.64423
fit.objective  # 6.56593
fit.certificate.max_violation < 1e-12  # True
shifted = [v + 0.05 if i >= 6 else v for i, v in enumerate(fit.x)]
tv_certificate(shifted, noisy, 1.2).max_violation  # 0.583333

blur = (1.0, 0.6, 0.3)
observed = [
    sum(blur[k] * y[i - k] for k in range(3) if i - k >= 0) for i in range(len(y))
]
rec = tv_reconstruction(observed, 0.01, impulse_response=blur)
max(abs(a - b) for a, b in zip(rec.x, y, strict=True))  # 0.00200012
rec.jumps  # (4, 5, 10, 14)

c = order_criteria(12.5, 100, 4)
c.aic  # -199.944
c.bic  # -189.523
c.fpe  # 0.135417

rng = random.Random(9)
u = [rng.gauss(0.0, 1.0) for _ in range(200)]
out = [rng.gauss(0.0, 1.0) for _ in range(200)]
for t in range(1, 200):
    out[t] += 1.2 * out[t - 1] + u[t - 1]
    if t >= 2:
        out[t] -= 0.6 * out[t - 2]
sel = select_arx_order(out, u, 3, 2)
sel.n_rows  # 197
sel.selected("aic")  # (2, 2)
sel.selected("bic")  # (2, 1)
sel.selected("fpe")  # (2, 2)
sel.best_bic.criteria.bic  # 20.8815
```

The example record has the order `(2, 1)`; AIC and FPE take one numerator
coefficient too many and BIC does not, which is the overfit probability above
at work on one record, not a statement about every record. The blurred record
is recovered to the `O(lambda)` bias of 0.002, and the extra jump at index 4 is
part of that bias: only for `H = I` does the jump set come back exactly.

The reconstruction, its certificate and the order criteria are recorded as
[EQ-MEAS-SIG-070] to [EQ-MEAS-SIG-074].

## 97. Geyer's initial sequence estimators and a fifth-degree cubature rule

The effective sample size of a Markov chain needs the asymptotic variance
`sigma^2 = gamma_0 + 2 sum gamma_k`, and the empirical autocovariances at high
lags are pure noise. For a reversible chain the pair sums
`Gamma_k = gamma_(2k) + gamma_(2k+1)` are positive, decreasing and convex, and
Geyer (Handbook of Markov Chain Monte Carlo, chapter 1, Section 1.10.2) stops
the sum at the first non-positive empirical pair sum. `initial_sequence_estimates`
returns three versions: the initial positive sequence estimator keeps the pair
sums, the monotone one replaces them by their running minimum, and the convex
one by their greatest convex minorant, which is the estimator printed in
Equation 1.19. The chapter prints only the convex one; the other two are
defined here by the same recipe. They are ordered convex <= monotone <= positive
on every chain, because the minorant is non-increasing and lies below the pair
sums. All three overestimate in finite samples: over 100 AR(1) chains of length
3000 with coefficient 0.9 the exact value 100 was estimated as 107.9, 104.5 and
101.9. `initial_sequence_thinning_rule` takes the effective size of the 19
quantile indicators of the thinning rule of section 80 from one of them, and
`initial_sequence_thinned_sampler` is the wrapper for simulation-based
calibration.

`fifth_degree_rule(n)` is a symmetric cubature rule for Gaussian integrals,
derived by moment matching with `2 n^2 + 1` points: the centre, `+-sqrt(n + 2) e_i`
and `+-sqrt((n + 2) / 2) (e_i +- e_j)`. It integrates every monomial of total
degree up to five exactly and fails at degree six (`E z^6` is 15, the rule gives
10 for `n = 3`). For `n >= 5` the weight of the axis points is negative.
`cubature5_kalman_filter` and `cubature5_rts_smoother` are the filter and the
smoother of section 80 with this rule; on a linear model they equal the
third-degree ones and the linear smoother.

```python
import math
import random

from uncertis.measurement import (
    cubature5_expectation,
    cubature_expectation,
    fifth_degree_rule,
    initial_sequence_estimates,
    initial_sequence_thinning_rule,
)


def ar1(phi, n, seed):
    gen = random.Random(seed)
    x = gen.gauss(0.0, 1.0 / math.sqrt(1.0 - phi * phi))
    out = []
    for _ in range(n):
        x = phi * x + gen.gauss(0.0, 1.0)
        out.append(x)
    return out


def growth(x):
    return (math.exp(0.8 * x[0] - 0.6 * x[1]),)


chain = ar1(0.9, 3000, 3)
est = initial_sequence_estimates(chain)
rule = initial_sequence_thinning_rule(chain)
rule5 = fifth_degree_rule(3)
mean, cov = (0.2, -0.1), ((0.5, 0.2), (0.2, 0.4))

1.0 / (1.0 - 0.9) ** 2  # 100.000
est.variance_positive  # 116.513
est.variance_monotone  # 116.513
est.variance_convex  # 115.507
len(est.pair_sums)  # 18
rule.effective_size  # 204.294
rule.stride  # 15
len(rule5.points)  # 19
rule5.weights[0]  # 0.400000
sum(w * p[0] ** 4 for p, w in zip(rule5.points, rule5.weights))  # 3.00000
sum(w * p[0] ** 6 for p, w in zip(rule5.points, rule5.weights))  # 10.0000
math.exp(
    0.8 * 0.2 + 0.6 * 0.1 + 0.5 * (0.64 * 0.5 + 0.36 * 0.4 - 0.96 * 0.2)
)  # 1.42761
cubature5_expectation(growth, mean, cov)[0]  # 1.42742
cubature_expectation(growth, mean, cov)[0]  # 1.41951
```

The initial sequence estimators and the fifth-degree rule are recorded as
[EQ-MEAS-FUS-050] to [EQ-MEAS-FUS-053].

## 98. Three-level and multivariate meta-analysis

Two common designs break the one-effect-per-study model. When a study reports
several estimates (outcomes at different times, subgroups), the estimates of
one study share a study effect, and the model `y_ij = mu + u_i + w_ij + e_ij`
has two variance components: `tau_b^2` between studies and `tau_w^2` between
the estimates of one study. The covariance of a study is
`diag(v_i + tau_w^2) + tau_b^2 1 1'`; its determinant and inverse are closed
forms, so `three_level_log_likelihood` costs `O(n)` and agrees with the dense
`n x n` Gaussian likelihood to 1e-14. `three_level_fit` maximizes the ML or
REML likelihood with analytic scores (`three_level_score`) and reports the
pooled mean, its standard error, a normal interval and `within_share =
tau_w^2 / (tau_w^2 + tau_b^2)`. With `fix_within2=0.0` it fits the model in
which the estimates of a study differ only by sampling error, which is the
two-level model of the study summaries. A data set with one estimate per study
cannot separate the components (the likelihood depends on their sum) and is
refused. A component is often estimated at the boundary zero with few studies,
and the other absorbs the heterogeneity: below, REML puts all of it into
`tau_w^2` and none into `tau_b^2`, while forcing `tau_w^2 = 0` gives
`tau_b^2 = 0.00768`.

When a study reports `p` effects with a known within-study covariance matrix
`S_i`, `y_i ~ N(mu, S_i + T)` with a between-study matrix `T`.
`multivariate_gls` and `multivariate_log_likelihood` take `T` as given and
agree with the dense `kp x kp` solution to 1e-14. `multivariate_between_moment`
solves the linear moment equation `sum_ij P_ij T P_ij' = sum r_i r_i' -
sum_ij P_ij S_j P_ij'` (derived here, exactly unbiased before the negative
eigenvalues are set to zero), and `multivariate_meta` fits `T` by that moment
equation (`"MM"`), ML or REML, unstructured or diagonal. With a diagonal
structure and diagonal `S_i` the analysis separates into `p` univariate
analyses. The numbers below are for illustration; in simulations (12 studies)
the Wald interval with REML-estimated components covered less than the nominal
level (0.883 in 60 replications), as is usual with few studies. The models are
recorded as [EQ-MEAS-INT-050], [EQ-MEAS-INT-051] and [EQ-MEAS-INT-052].

```python
from uncertis.measurement import (
    multivariate_between_moment,
    multivariate_meta,
    three_level_fit,
    three_level_gls,
)

y = [0.10, 0.90, 0.50, 0.20, 1.10, -0.30, 0.60, 0.00, 0.80, 0.20]
v = [0.04, 0.06, 0.05, 0.03, 0.08, 0.05, 0.04, 0.06, 0.07, 0.05]
study = [1, 1, 1, 2, 2, 3, 3, 3, 4, 4]
fit = three_level_fit(y, v, study, method="REML")
fit.mean  # 0.392181
fit.standard_error  # 0.134372
fit.tau_within2  # 0.128648
fit.tau_between2  # 0
fit.within_share  # 1
ml = three_level_fit(y, v, study, method="ML")
ml.tau_between2  # 0
flat = three_level_fit(y, v, study, fix_within2=0.0)
flat.tau_between2  # 0.00768194
three_level_gls(y, v, study, 0.0, 0.0)[0]  # 0.355588
effects = [
    (0.10, 0.90),
    (0.85, 0.20),
    (-0.30, 0.50),
    (0.70, -0.10),
    (1.00, 1.20),
    (0.20, 0.30),
]
within = [
    ((0.04, 0.01), (0.01, 0.05)),
    ((0.06, 0.02), (0.02, 0.04)),
    ((0.05, 0.00), (0.00, 0.06)),
    ((0.03, 0.01), (0.01, 0.03)),
    ((0.07, 0.02), (0.02, 0.05)),
    ((0.04, 0.01), (0.01, 0.04)),
]
mv = multivariate_meta(effects, within, method="REML")
mv.mean[0]  # 0.411277
mv.mean[1]  # 0.476322
mv.between[0][0]  # 0.189437
mv.between[0][1]  # -0.0211177
mv.between[1][1]  # 0.18327
mv.standard_errors[0]  # 0.19867
mm = multivariate_between_moment(effects, within)
mm[0][0]  # 0.201049
mm[0][1]  # -0.00438379
diag = multivariate_meta(effects, within, structure="diagonal")
diag.between[1][1]  # 0.186363
```

## 99. Stopping with a budget of readings, an unknown noise variance and a skewed error

Conformity decisions in the guide so far assumed that the noise standard
deviation is known and the error is symmetric, and the one-step look-ahead rule
of the conformity sections stops whenever one more reading does not pay, even when two
together would. Three additions close part of that gap. First, a finite
formulation of the cost-based stopping problem: the true value takes finitely
many values, each reading falls into one of finitely many classes (a go/no-go
gauge has two), a reading costs `c`, a false accept `c_A` and a false reject
`c_R`, and at most `N` readings may be taken. Backward induction over reading
histories returns the optimal policy as a table together with its expected cost
and expected number of readings; the cost equals that of the cheapest of all
policies, which the tests confirm by listing every action table of a small
problem. Second, an unknown noise variance. With a normal-inverse-gamma state
the measurand and the next reading are Student-t laws with `2a` degrees of
freedom, each reading adds half a degree, and the stopping problem lives on the
two-dimensional state of the mean and the scale; the rule integrates the
predictive of the next reading numerically, so its cost grows like the number
of nodes to the power of the horizon, and the error of that integral (3.7e-4 at
the default for one reading) is stated in the ADR. As the prior on the variance
concentrates, the results approach the known-variance ones at a rate of one over
the shape. Third, a skew-normal reading error with mean zero and a stated
standard deviation: for a normal prior the posterior is again skew-normal, so
the specific risks need two bivariate normal probabilities, and the global
risks are one-dimensional integrals. A positive shape lengthens the upper
tail; a reading close to the upper limit then carries a smaller conformance
probability than the normal error with the same standard deviation gives.

```python
from uncertis.engineering.risk import (
    DiscreteConformityProblem,
    NormalInverseGamma,
    SkewNormalError,
    TwoSidedSpec,
    global_risks_skew_normal,
    normal_error,
    optimal_stopping_discrete,
    specific_risks_nonnormal,
    specific_risks_skew_normal,
    unknown_variance_stopping,
)

gauge = DiscreteConformityProblem(
    (0.3, 0.4, 0.3),
    (False, True, False),
    ((0.85, 0.15), (0.5, 0.5), (0.15, 0.85)),
    0.04,
    1.0,
    1.5,
    3,
)
plan = optimal_stopping_discrete(gauge)
spec = TwoSidedSpec(9.0, 11.0, 10.0, 5.0, 0.05)
state = NormalInverseGamma(10.6, 1.0, 2.5, 0.4)
after = state.update_batch([10.4, 10.9])
one = unknown_variance_stopping(state, spec, 1)
two = unknown_variance_stopping(state, spec, 2)
skew = SkewNormalError(0.5, 6.0)
risk_skew = specific_risks_skew_normal(10.45, 10.0, 0.5, skew, lower=9.5, upper=10.5)
risk_norm = specific_risks_nonnormal(
    10.45, 10.0, 0.5, normal_error(0.5), lower=9.5, upper=10.5
)
lot = global_risks_skew_normal(
    10.0,
    0.4,
    SkewNormalError(0.25, 3.0),
    lower=9.5,
    upper=10.5,
    accept_lower=9.6,
    accept_upper=10.4,
)

plan.no_reading_cost  # 0.6
plan.optimal_cost  # 0.48538
plan.expected_readings  # 2.647
plan.action(())  # continue
state.conformance_probability(9.0, 11.0)  # 0.813230
after.conformance_probability(9.0, 11.0)  # 0.937742
one.stop_loss  # 1.86770
one.optimal_cost  # 1.25447
two.optimal_cost  # 1.03747
two.expected_readings  # 1.61730
skew.omega  # 0.810482
risk_skew.conformance_probability  # 0.677099
risk_norm.conformance_probability  # 0.761509
lot.consumer_risk  # 0.0338725
lot.producer_risk  # 0.217561
```

Three readings of a go/no-go gauge are worth 0.115 in expected cost against
deciding at once (0.485 against 0.6), and the optimal policy takes 2.65 of them
on average. With the noise variance unknown, one reading lowers the expected
cost from 1.868 to 1.254 and a second to 1.037; the conformity probability of
0.813 rises to 0.938 after two readings of 10.4 and 10.9. For a reading of 10.45
against the upper limit 10.5 the skewed error (shape 6) gives 0.677 and the
normal error 0.762 at the same standard deviation. The numerical stopping rule
and the sampling of the skew-normal error are checked in
`tests/test_risk_conformity_stopping.py`.

The finite stopping rule, the normal-inverse-gamma state and the
skew-normal risks are recorded as [EQ-MEAS-CONF-030] to [EQ-MEAS-CONF-035].

## 100. Nested and destructive gauge layouts and laboratories that share an error

Two gauge layouts cannot cross every operator with every part. In a nested
layout each operator measures parts of their own, `y_ijk = mu + O_i + P(O)_ij
+ e_ijk`, and the operator variance is separated from the part variation only
through the nesting. The ANOVA of `nested_gauge_study` gives the three mean
squares, and every component or sum of components is a linear combination of
their expectations (`sigma_e^2 = E_E`, `sigma_P(O)^2 = (E_P - E_E) / r`,
`sigma_O^2 = (E_O - E_P) / (b r)`). `satterthwaite_interval` matches the first
two moments of such a combination to a scaled chi-square: exact for the
repeatability, which is one mean square, approximate for the rest. The shares of
the total variance (gauge, part, operator) come from `share_interval`, which
inverts a Wald statistic with Satterthwaite-type degrees of freedom; it is a
heuristic derived here. In 250 simulated studies with four operators the
repeatability interval covered 0.948, the others 0.92 to 0.97, the gauge and
part shares 0.99 (too wide) and the operator share 0.83 (too narrow, it rests on
three degrees of freedom): read the shares of a nested study with few operators
as a rough range, not as a 95 % statement.

In a destructive layout each part is read once, so only batches can be
sampled: `y_ij = mu + B_i + w_ij`, with `w_ij` the part-to-part variation
inside a batch plus the repeatability. The within-batch mean square estimates
their sum, `sigma_w^2`, and nothing in the data separates the two: the
covariance of the readings, and the Fisher information of the three variances,
see only the sum (the information matrix has two equal rows). The result
therefore states `identifiable = False` and bounds the repeatability by
`[0, sigma_w^2]`; a separate repeated study of a stable reference, entered as a
mean square with its degrees of freedom, identifies it. The within-batch
variance and the batch share `sigma_B^2 / (sigma_B^2 + sigma_w^2)` have exact
intervals (chi-square and `F` pivots); the batch and total variances use the
Satterthwaite construction.

Laboratories that share a reference, an apparatus or a team break the
independence of the consensus model. `correlated_consensus` states the
covariance `Sigma = tau^2 C + diag(u^2)` with `C` given by groups and a
within-group correlation (or by pairs), returns the generalized-least-squares
value `1' Sigma^-1 x / 1' Sigma^-1 1` with variance `1 / 1' Sigma^-1 1`, and
puts beside it the independent-weights answer: the uncertainty such an
analyst states, the one the estimator really has and the coverage of the
interval built on the stated value. At `rho = 0` it is the existing consensus.
With `rho = 0.7` in groups of 3, 3 and 2 the stated uncertainty was 0.69 of the
true one and the nominal 95 % interval covered 0.82 (simulated 0.835, standard
error 0.006); modelling the correlation restored 0.954 with `tau^2` known and
0.876 with `tau^2` estimated by DerSimonian-Laird from the 8 results. Weights
can turn negative. The formulas are derived here (EQ-MEAS-MSA-030 to
EQ-MEAS-MSA-034) and checked in the tests against dense projection matrices,
exact rational algebra and seeded simulation.

```python
from uncertis.measurement import (
    correlated_consensus,
    destructive_gauge_intervals,
    nested_gauge_intervals,
)

nested = [
    [[9.7, 9.8], [10.3, 9.9], [9.0, 9.3], [8.8, 8.9]],
    [[10.2, 10.2], [10.2, 10.3], [11.9, 11.9], [10.3, 10.3]],
    [[10.5, 10.3], [9.4, 9.2], [10.9, 11.4], [9.6, 9.7]],
    [[9.3, 9.1], [10.0, 9.7], [9.7, 9.3], [9.8, 9.7]],
    [[10.1, 10.0], [10.9, 11.1], [10.4, 10.6], [11.1, 11.2]],
    [[10.2, 10.3], [10.4, 10.6], [10.5, 10.5], [10.0, 9.9]],
]
destructive = [
    [5.1, 5.4, 4.9, 5.2],
    [6.0, 5.7, 6.2, 5.9],
    [4.6, 4.9, 4.4, 4.8],
    [5.5, 5.3, 5.8, 5.6],
    [5.9, 5.6, 6.1, 5.7],
]
x = [10.12, 10.31, 9.95, 10.48, 10.05, 10.62]
u = [0.05, 0.08, 0.06, 0.1, 0.05, 0.09]
groups = [0, 0, 0, 1, 1, 1]

ni = nested_gauge_intervals(nested)
di = destructive_gauge_intervals(destructive)
plain = correlated_consensus(x, u, tau2=0.05)
shared = correlated_consensus(x, u, tau2=0.05, groups=groups, rho=0.6)

ni.components["repeatability"].estimate  # 0.0225
ni.components["repeatability"].lower  # 0.0137181
ni.components["repeatability"].upper  # 0.0435443
ni.components["operator"].estimate  # 0.185781
ni.components["operator"].lower  # 0.05304
ni.components["operator"].upper  # 5.11753
ni.shares["gauge"].estimate  # 0.382643
ni.shares["gauge"].lower  # 0
ni.shares["gauge"].upper  # 0.778236
di.identifiable  # False
di.within.estimate  # 0.0456667
di.repeatability_bound[1]  # 0.109388
di.batch_share.estimate  # 0.851036
di.batch_share.lower  # 0.568493
di.batch_share.upper  # 0.980905
plain.mu  # 10.2443
plain.u_mu  # 0.0960647
shared.mu  # 10.2364
shared.u_mu  # 0.138593
shared.coverage_ignoring  # 0.825532
shared.design_effect  # 2.0814
```

The nested and destructive layouts and the correlated consensus are
recorded as [EQ-MEAS-MSA-030] to [EQ-MEAS-MSA-034].

## 101. Quasi-Monte Carlo, control variates and importance sampling for the gain study

The nested estimator of the expected information gain is only one way to
estimate the integral behind a design's value. When the inner expectation is
known exactly, as for a linear-Gaussian design with a shared offset, the gain
is the mean of an outer-loop integrand `g(z)` over a standard normal vector
`z`, and any estimator of a normal expectation can be measured against the
closed form. `gain_integrand` builds that integrand: `E g` is the physics-only
gain with the offset marginalized, and two centred quadratic forms of known
mean zero come with it as control variates.

Three estimators are offered, each with its own standard error.
`randomized_qmc_normal_mean` maps randomly shifted lattice points or Halton
points with random digit permutations through the normal inverse distribution
function; each replicate mean is unbiased, the replicates are independent, and
`s / sqrt(R)` is the error estimate, so no rate of convergence is assumed.
`control_variate_normal_mean` fits the coefficients on the same draws; the
estimate is then biased by order `1 / N` and the reported standard error is
slightly small, and `optimal_control_variate` gives the closed-form residual
variance `sigma^2 - c' H^-1 c` for planning. `importance_sampling_normal_mean`
draws from a diagonal normal proposal and returns the unbiased plain estimate,
the self-normalised one and the effective sample size `(sum w)^2 / sum w^2`;
under the nominal proposal every weight is one and both equal plain Monte
Carlo. `reduction_error_study` repeats named estimators over seeds and reports
the bias, the root-mean-square error and the ratio of two errors. A ratio is a
measurement at one integrand, dimension, budget and seed.

In the scalar design `y = theta + e` with prior variance 4 and noise variance
0.5 the exact gain is `0.5 ln(1 + 4 / 0.5)`. At 512 evaluations the control
variates cut the variance to 0.107 of the plain value, against the closed form
`r / (s + r) = 0.111`.

```python
import math
from uncertis.measurement.design import (
    control_variate_normal_mean,
    gain_integrand,
    importance_sampling_normal_mean,
    optimal_control_variate,
    plain_normal_mean,
    randomized_qmc_normal_mean,
)

gain = gain_integrand([[1.0]], [0.5], [[4.0]])
plain = plain_normal_mean(gain.function, gain.dimension, 512, seed=5)
qmc = randomized_qmc_normal_mean(
    gain.function, gain.dimension, 64, replicates=8, seed=5
)
cv = control_variate_normal_mean(
    gain.function, gain.controls, gain.control_means, gain.dimension, 512, seed=5
)
closed = optimal_control_variate(4 / 4.5, (2 / 4.5, -2 / 4.5), ((0.5, 0.0), (0.0, 0.5)))
tilted = importance_sampling_normal_mean(
    lambda z: z[0] ** 2, 1, 2000, shift=0.5, seed=5
)

gain.exact  # 1.09861
plain.value  # 1.10276
plain.standard_error  # 0.0412412
qmc.value  # 1.10241
qmc.standard_error  # 0.00962653
cv.value  # 1.09725
cv.standard_error  # 0.0135051
cv.variance_ratio  # 0.107234
closed.variance_ratio  # 0.111111
tilted.plain_value  # 0.938212
tilted.value  # 0.937171
tilted.effective_sample_size  # 1583.92
```

The study estimators are recorded as [EQ-MEAS-DES-036] to
[EQ-MEAS-DES-040].

## 102. Bounded mixtures, a Graeco-Latin square of order 12 and crossover trials with random subjects

Three gaps of the classical designs are closed in `measurement.design.blocking.mixture_crossover`.

A mixture region with lower bounds `L_i` and upper bounds `U_i` is fitted in
the lower pseudo-components `x'_i = (x_i - L_i) / (1 - L)`, `L = sum L_i`,
which map the region onto a region with the lower bounds at zero
(`to_pseudo_components`, `from_pseudo_components`). A Scheffe polynomial of
any of the four models in `x'` is a Scheffe polynomial of the same model in
`x`: the coefficients are related by an exact rational matrix `M`
(`pseudo_coefficient_map`), so `fit_scheffe_bounded` fits in the better
conditioned pseudo-components and returns both the fit in the original
components and the mapped coefficients, with their largest difference. The
candidate set (extreme vertices, facet centroids, overall centroid) comes with
a check against `enumerate_vertices_bruteforce`, which solves every choice of
`q - 1` active bound constraints exactly and does not use the construction it
checks, and with a test that the set supports the model
(`bounded_mixture_candidates`). The map is exact for up to six components, the
enumeration for up to eight.

`graeco_latin_square(12)` is the direct product of the orthogonal pair of order 3
and the pair of order 4 (`graeco_latin_direct_product`); the cell holds the
symbol `4 a + b` for the order-3 symbol `a` and the order-4 symbol `b`, and
`count_graeco_latin_pairs` counts every one of the 144 pairs once. Any order
whose prime-power factors are all built by `mols` and at least 3 works the same
way (15, 20, 21, 24, 28, 35). An order that is 2 modulo 4 has the factor 2,
which has no orthogonal pair, so orders 6, 10 and 14 are refused; no
construction for them is implemented (for order 6 no square exists).

A crossover trial with random subjects is fitted by REML with one random
intercept per subject (`analyze_crossover_random_subjects`). When every subject
has the same mean of every coded effect column, the estimates of the period and
direct effects equal the fixed-subject least squares for every variance ratio,
because the between-subject part of the normal equations vanishes; this holds
for a Williams design without carryover and is read from the exact
`subject_mean_spread`. With first-order carryover the subject mean of the
carryover columns depends on the last treatment of the sequence (spread `2 / t`),
so the two analyses differ and the fit says so (`subject_balanced`).
`compare_with_fixed_subject_ls` reports the differences from the exact rational
fit. The records are [EQ-MEAS-DOE-060] to [EQ-MEAS-DOE-064].

```python
import random

from uncertis.measurement.design import (
    analyze_crossover_random_subjects,
    bounded_mixture_candidates,
    compare_with_fixed_subject_ls,
    count_graeco_latin_pairs,
    fit_scheffe_bounded,
    graeco_latin_square,
    subject_mean_spread,
    to_pseudo_components,
    williams_design,
)

lower = (0.1, 0.2, 0.1)
upper = (0.6, 0.7, 0.5)
cand = bounded_mixture_candidates(lower, upper)
rows = list(cand.candidate_points)
truth = (3.0, -2.0, 4.5, 6.0, -5.0, 1.5)
pseudo = to_pseudo_components(rows, lower)
response = [
    sum(b * f for b, f in zip(truth, (*p, p[0] * p[1], p[0] * p[2], p[1] * p[2])))
    for p in pseudo
]
fit = fit_scheffe_bounded(rows, response, lower, upper)

latin, greek = graeco_latin_square(12)
count = count_graeco_latin_pairs(latin, greek)

rng = random.Random(4)
design = williams_design(3, replicates=2)
subject = [rng.gauss(0.0, 1.5) for _ in range(design.subjects)]
y = [
    [
        10.0 + 0.5 * design.sequences[i][j] + subject[i] + rng.gauss(0.0, 1.0)
        for j in range(design.periods)
    ]
    for i in range(design.subjects)
]
mixed = analyze_crossover_random_subjects(design, y)
check = compare_with_fixed_subject_ls(design, y, mixed)
carry = analyze_crossover_random_subjects(design, y, carryover=True)

len(cand.vertices)  # 6
cand.vertices_agree  # True
cand.supports_model  # True
fit.pseudo_fit.coefficients[3]  # 6.00000
fit.mapped_coefficients[3]  # 16.6667
fit.coefficient_discrepancy < 1e-9  # True
count.distinct_pairs  # 144
count.max_multiplicity  # 1
mixed.subject_balanced  # True
mixed.direct_difference(0, 1).estimate  # -0.67981
mixed.direct_difference(0, 1).standard_error  # 0.400431
check.max_direct_difference < 1e-9  # True
float(subject_mean_spread(design, carryover=True))  # 0.666667
carry.subject_balanced  # False
```

## 103. Probability boxes for quotients, minima and maxima, and what is known about the dependence

`uq.pbox.intervals` bounds a sum or a product of two inputs. A measurement
function also divides, takes minima and maxima, and is often monotone in each
input without being one of these. `uq.pbox.operations` supplies two things. For
independent inputs, `pbox_monotone` pairs the cells of the two boxes and
maps each pair to the interval between the values of the function at the two
corners given by the direction of each argument (`pbox_quotient`,
`pbox_minimum` and `pbox_maximum` are the named cases; the direction is the
caller's claim, and a reversed cell image is refused). When nothing is known
about the dependence, `dependency_bounds` applies the Frechet inequalities to
the events `{X <= t, Y <= u}` and `{X > t, Y > u}` and needs only evaluations
of the function, so any function that is monotone in each argument and
continuous works (derived here; for the sum and the product it reproduces
`frechet_cdf_bounds`).

The result without dependence information is wide, and it is the right answer
when nothing is known. If the pair is known to be positively quadrant
dependent, `P(X <= t, Y <= u) >= F(t) G(u)`, the bounds of a product (and of
any function that increases in both inputs) narrow; for a quotient the helping
sign is negative quadrant dependence, and the opposite sign returns the
dependence-free bounds. This is stronger than a known sign of a rank
correlation, which is not enough by itself: the declared property is quadrant
dependence, and the Farlie-Gumbel-Morgenstern copula with `theta >= 0` and any
mixture of the comonotone and independent couplings have it. The tests check
the bounds against every permutation and every joint table of a grid on three
and four equal atoms, where they are attained, and against ten seeded
copulas, whose empirical distribution functions stay inside. The cell
ends must be finite (clip an unbounded law to a quantile range first).

```python
from uncertis.stats.distributions import Triangular, Uniform
from uncertis.uq import (
    minmax_cdf_bounds,
    pbox_from_law,
    pbox_quotient,
    product_dependency_bounds,
    quotient_dependency_bounds,
)

x = pbox_from_law(Uniform(1.0, 2.0), 40)
y = pbox_from_law(Triangular(0.5, 1.0, 1.5), 40)
ratio = pbox_quotient(x, y, cells=400)
ratio.cdf_bounds(1.5)[0]  # 0.4775
ratio.cdf_bounds(1.5)[1]  # 0.525
free = quotient_dependency_bounds(x, y, [1.5])
free.lower[0]  # 0.05
free.upper[0]  # 0.95
neg = quotient_dependency_bounds(x, y, [1.5], dependence="nqd")
neg.lower[0]  # 0.25
neg.upper[0]  # 0.750625
u = pbox_from_law(Uniform(0.0, 1.0), 60)
product_dependency_bounds(u, u, [0.5]).upper[0]  # 1
product_dependency_bounds(u, u, [0.5], dependence="pqd").upper[0]  # 0.915
minmax_cdf_bounds(u, u, [0.5], operation="max").lower[0]  # 0.25
minmax_cdf_bounds(u, u, [0.5], operation="max", dependence="any").upper[0]  # 0.516667
```

The quotient of the two laws has `P(X / Y <= 1.5)` between 0.4775 and 0.525
for independent inputs, between 0.05 and 0.95 with no dependence information
and between 0.25 and 0.7506 when the inputs are negatively quadrant dependent.
The block above was run in this form (every comment is the printed value to
six significant digits; 1.0 prints as 1).

The operations, the dependence-free bounds, the minimum and maximum bounds
and the quadrant-dependence bounds are recorded as [EQ-MEAS-GUM-050] to
[EQ-MEAS-GUM-053].

## 104. Interval-censored calibration records and a Brownian drift of the error

An out-of-tolerance state is only found at a check. An instrument that was in
tolerance at 1.0 and out of tolerance at 1.5 crossed the limit somewhere in
`(1.0, 1.5]`; one that was still in tolerance at its last check has a crossing
time beyond it. Treating the check time as the crossing time makes the fitted
law too long. `interval_record_from_checks` turns the outcomes of the checks of
one instrument into an `IntervalOotRecord` `(lower, upper]` (the upper bound is
infinite when every check passed, and the lower bound is zero when the first
check already failed), and `fit_interval_weibull` maximizes the Weibull
likelihood with the term `S(L) - S(R)` per interval, `f(t)` per exact time and
`S(L)` per right-censored record. With exact and right-censored records only it
returns the fit of `fit_weibull_oot`, and intervals that shrink to points tend
to the same fit in proportion to their width. `IntervalWeibullFit.to_oot_fit()`
passes the law to `weibull_interval` and `cost_optimal_interval`.

The error of an instrument can also be modelled as a Brownian motion with
drift, `e(t) = e(0) + mu t + sigma W(t)`, read at calibrations without noise.
`fit_brownian_drift` returns the maximum-likelihood drift (total change over
total time) and diffusion from the increments of one or several histories, and
`brownian_stay_probability` gives the probability that the error has stayed
inside two limits at every moment up to a time (not only at the checks), from
the first-passage law of a Brownian motion with drift through two barriers (a
classical result, evaluated here by two series that are checked against each
other and against simulation). `brownian_interval` finds the longest interval
that keeps this probability at or above a target, with an optional lower
confidence limit from the delta method. The confidence limits are asymptotic
and slightly anti-conservative for small samples, and every interval is a
recommendation for a person to review, never an expiry date.

```python
from uncertis.measurement import (
    DriftHistory,
    brownian_interval,
    brownian_stay_probability,
    fit_brownian_drift,
    fit_interval_weibull,
    interval_record_from_checks,
    weibull_interval,
)

checks = [0.5, 1.0, 1.5, 2.0, 2.5]
records = [
    interval_record_from_checks(checks, [False, True, True, True, True]),
    interval_record_from_checks(checks, [False, False, True, True, True]),
    interval_record_from_checks(checks, [False, False, True, True, True]),
    interval_record_from_checks(checks, [False, False, False, True, True]),
    interval_record_from_checks(checks, [True, True, True, True, True]),
    interval_record_from_checks(checks, [False, False, False, False, True]),
    interval_record_from_checks(checks, [False, False, False, False, False]),
    interval_record_from_checks(checks, [False, False, False, False, False]),
    interval_record_from_checks(checks, [False, False, False, True, True]),
    interval_record_from_checks(checks, [False, True, True, True, True]),
]
fit = fit_interval_weibull(records)
records[2].upper  # 1.5
fit.eta  # 1.85738
fit.beta  # 1.67425
fit.loglik  # -17.5386
weibull_interval(fit.to_oot_fit(), 0.9).point_interval  # 0.484353
histories = [
    DriftHistory((0.0, 0.5, 1.0, 1.5, 2.0), (0.0, 0.05, 0.12, 0.11, 0.2)),
    DriftHistory((0.0, 0.5, 1.0, 2.0), (0.0, 0.02, 0.1, 0.15)),
]
drift = fit_brownian_drift(histories)
drift.drift  # 0.0875
drift.sigma  # 0.0488072
brownian_stay_probability(1.0, drift.drift, drift.sigma, -0.2, 0.2)  # 0.984789
brownian_stay_probability(4.0, drift.drift, drift.sigma, -0.2, 0.2)  # 0.0410743
brownian_interval(drift, 0.9, -0.2, 0.2).point_interval  # 1.35339
brownian_interval(drift, 0.9, -0.2, 0.2, confidence=0.95).interval  # 0.896725
```

The interval-censored likelihood, the Brownian fit, the stay probability
and the interval are recorded as [EQ-MEAS-TRC-030] to [EQ-MEAS-TRC-033].

## 105. Run length and detection delay of a chart when the readings are autocorrelated

The average run length of `ewma_arl` and `cusum_arl` is exact for independent
readings. Telemetry is rarely independent: with a lag-one autocorrelation `phi`
the readings are a stationary AR(1) process, and the chart signals sooner (for
`phi > 0`) or later (for `phi < 0`) than the independent theory says.
`false_alarm_study` simulates that effect; `ewma_arl_ar1` and `cusum_arl_ar1`
compute it. The statistic alone is not a Markov chain, but the pair of the
statistic and the last noise value is, so the mean remaining run length
`u(y, z)` solves an integral equation. The library solves it by a Nystroem
method (derived here): Chebyshev nodes and Lagrange interpolation in both
coordinates, Gauss-Legendre quadrature of the integral over the next noise
value, and one dense linear solve. At `phi = 0` it reproduces the Brook-Evans
chain, and the number of nodes `n_states` and `n_z` should be raised until the
value stops changing (long run lengths and `|phi|` near one need more).

`ewma_delay_ar1` and `cusum_delay_ar1` give the conditional expected delay
`E[T - tau | T > tau]` of a sustained mean shift that starts after `tau`
in-control readings, given that no signal came earlier; `tau = 0` is the
zero-state run length of the shifted process. The residual charts
`ewma_residual_delay` and `cusum_residual_delay` monitor the one-step
prediction errors `(z_t - phi z_(t-1)) / sqrt(1 - phi^2)` for a known `phi`.
They are independent in control, so the in-control run length is the
independent value for every `phi`, but a persistent shift `delta` appears in
them only as `delta (1 - phi) / sqrt(1 - phi^2)` after the first changed
reading. The residual chart is therefore the slower detector of a persistent
shift for `phi > 0` and the faster one for `phi < 0`. The two-sided CUSUM of
autocorrelated readings is not implemented; for independent readings it is in
section 140, and the estimated `phi` and the steady-state delay are in the
sections that follow.

```python
from uncertis.measurement import (
    cusum_arl,
    cusum_arl_ar1,
    cusum_delay_ar1,
    ewma_arl,
    ewma_arl_ar1,
    ewma_delay_ar1,
    ewma_residual_delay,
)

grid = {"n_states": 16, "n_z": 14}
independent = ewma_arl(0.2, 2.0)
positive = ewma_arl_ar1(0.2, 2.0, phi=0.5, **grid)
negative = ewma_arl_ar1(0.2, 2.0, phi=-0.5, n_states=18, n_z=16)
reading = ewma_delay_ar1(0.2, 2.0, phi=0.5, shift=1.0, change_time=5, **grid)
residual = ewma_residual_delay(0.2, 2.0, phi=0.5, shift=1.0, change_time=5)
cusum_pos = cusum_arl_ar1(0.5, 2.5, phi=0.5, **grid)
cusum_delay = cusum_delay_ar1(0.5, 2.5, phi=0.5, shift=1.0, change_time=5, **grid)

independent  # 44.5245
positive  # 17.7411
negative  # 522.125
positive / independent  # 0.398457
reading  # 6.02581
residual  # 9.66919
cusum_arl(0.5, 2.5)  # 68.1843
cusum_pos  # 34.2516
cusum_delay  # 5.98261
```

The equations are recorded as [EQ-MEAS-QC-050] to [EQ-MEAS-QC-053].

## 106. Noise parameters fitted from repeated readings and a stochastic aging rate

The noise of a reading often grows with its level, and a variance of the form
`v(x) = a + b x^2` (a floor plus a part that grows with the square of the
level) is the simplest law that says so. `level_statistics` reduces repeated
readings at several levels to their counts and mean squares (about the group
mean, or about known means), and `fit_variance_function` maximizes the normal
likelihood with `a, b >= 0`: the interior point by Fisher scoring, and the two
boundary maxima (`b = 0`, `a = 0`) in closed form, the best of the three being
the estimate. The fit reports which boundary it sits on, because a boundary
estimate has no Wald interval. `wald_interval` gives `b_hat +- z sd` from the
expected information, and `profile_slope_interval` the set of slopes whose
likelihood ratio against the maximum stays under `z^2`, with the offset
maximized out for each slope; the profile interval is not symmetric and is
clipped at zero. `slope_interval_coverage` simulates records at a known truth
with a fixed seed and reports the share of intervals that cover it with its
Monte Carlo standard error: a diagnostic, not a guarantee. The readings are
treated as real numbers, so the rounding of codes is not part of the
likelihood, and with a free mean per level the maximum-likelihood variances
are biased downward by `(n_i - 1) / n_i`.

A sensitivity that ages is rarely a straight line in time. `AgingModel` takes
the state `(s, r)`, the sensitivity and its aging rate, and lets each be a
random walk or a mean-reverting process (`StateProcess`); readings are
`y_k = x_k s_k + e_k` of a known reference `x_k`. `aging_filter` runs a Kalman
filter and returns the sensitivity after each reading with its covariance and
the log-likelihood of the innovations; `predict_aging` carries the last state
to the date of the next use, where the uncertainty has grown with the process
variance. With zero process variance the filter is the Bayesian linear
regression of the readings on `(s_0, r)`, the deterministic linear aging of the
response, and the tests check that to 1e-12; with process noise it equals the
dense Gaussian conditioning of all states to 1e-10. The process variances and
the noise standard deviation are inputs, not estimates, and a filter run with
too small a process variance is too confident.

```python
import random

from uncertis.measurement import (
    AgingModel,
    StateProcess,
    aging_filter,
    fit_variance_function,
    level_statistics,
    predict_aging,
    profile_slope_interval,
    simulate_level_readings,
    wald_interval,
)

levels = (1.0, 2.0, 3.0, 4.0, 5.0)
readings = simulate_level_readings(levels, [20] * 5, 0.3, 0.05, random.Random(5))
fit = fit_variance_function(level_statistics(levels, readings))
wald = wald_interval(fit, "slope", 0.9)
profile = profile_slope_interval(fit, 0.9)
fit.offset  # 0.343796
fit.slope  # 0.0653113
fit.log_likelihood  # -137.321
wald.lower  # 0.0336613
wald.upper  # 0.0969612
profile.lower  # 0.0394466
profile.upper  # 0.100253

model = AgingModel(StateProcess(0.002), StateProcess(0.0005), 0.05)
times = (0.0, 0.7, 1.5, 2.0, 3.2, 4.1, 5.0)
inputs = (1.0, 0.5, 2.0, 1.5, 0.8, 1.2, 1.0)
codes = (1.02, 0.55, 2.1, 1.49, 0.9, 1.31, 1.18)
state = aging_filter(times, inputs, codes, model, (1.0, 0.02), (0.04, 0.003, 0.01))
now = predict_aging(state, 8.0)
state.sensitivity  # 1.1579
state.sensitivity_sd  # 0.04131
now.sensitivity  # 1.26497
now.sensitivity_sd  # 0.158778
```

The variance-function fit, its intervals and the aging filter are recorded
as [EQ-MEAS-INST-020] to [EQ-MEAS-INST-023].

## 107. Lot-level risks of several items and the requirement report

A lot of `k` items is accepted when every reading falls in its acceptance
interval and is conforming when every true value falls in its tolerance
interval. With correlated true values and correlated errors (for example a
shared calibration) the lot risks are not products of the single-item risks:
`R_C = P(accept) - P(accept, conform)` and `R_P = P(conform) - P(accept,
conform)`, where the three probabilities are rectangle probabilities of normal
vectors, `y` over the acceptance box, `q` over the tolerance box and `(q, y)`
over the product of the two. `LotModel` holds the means, standard deviations
and correlation matrices of the true values and of the errors,
`normal_box_probability` evaluates a rectangle probability by separation of
variables along the Cholesky factor, and `lot_global_risks` assembles the risks.
Items with no process and no error correlation to the others form independent
blocks whose probabilities multiply, so independent items cost `k`
two-dimensional problems and give the product of the single-item results. At
`k = 2` the results equal `pair_global_risks`.

Two deterministic rules integrate the outer levels. A tensor Gauss-Legendre rule
on the Gaussian-weighted integrand converges geometrically and reports its
difference to a rule with three quarters of the nodes; it is used while the node
count stays within a budget (up to `k = 3`). Beyond that a fixed Korobov lattice
with eight fixed shifts is used and the error estimate is the standard error of
its copies, a heuristic and not a bound: about `1e-4` for `k = 5` at the default
size. The lattice results are reproducible, since the points and shifts are
fixed. For exchangeable non-negative correlations the lot probabilities also
equal a two-factor integral of products of bivariate normal rectangles, which
the tests use as an independent reference.

A `RequirementReport` is the record of one decision: the specification, the
decision rule and its guard band, the measured value and standard uncertainty,
the decision, the specific risks (the conformance probability under a flat
prior, `1 - P` for accepting and `P` for rejecting), the global risks for a
normal process, the lot risks and the names of the methods. Its `render` is a
fixed text and its `digest` the SHA-256 of that text, so two reports have the
same digest exactly when every recorded field has the same printed form.

```python
from uncertis.engineering.risk import LotModel, lot_global_risks, requirement_report

single = LotModel((10.0,), (1.0,), ((1.0,),), (0.25,), ((1.0,),))
one = lot_global_risks(
    single, lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5
)
limits = {"lower": -1.5, "upper": 1.5, "accept_lower": -1.2, "accept_upper": 1.2}
shared = {
    "process_mean": 0.0,
    "process_sd": 1.0,
    "process_correlation": 0.5,
    "error_sd": 0.4,
    "error_correlation": 0.3,
}
lot3 = LotModel.exchangeable(3, **shared)
lot5 = LotModel.exchangeable(5, **shared)
apart3 = LotModel.exchangeable(
    3, **{**shared, "process_correlation": 0.0, "error_correlation": 0.0}
)
risks3 = lot_global_risks(lot3, **limits)
risks5 = lot_global_risks(lot5, **limits)
apart = lot_global_risks(apart3, **limits)
report = requirement_report(
    "lot-3",
    "resistance",
    "ohm",
    measured_value=11.0,
    standard_uncertainty=0.25,
    lower=8.0,
    upper=12.0,
    guard_band=0.5,
    process=(10.0, 1.0),
    lot=risks3,
)

one.consumer_risk  # 0.000194615
one.producer_risk  # 0.100304
risks3.consumer_risk  # 0.0152969
risks3.producer_risk  # 0.260158
apart.consumer_risk  # 0.0163093
risks3.methods  # ('tensor',)
risks5.consumer_risk  # 0.0150175
risks5.methods  # ('lattice',)
risks5.error_estimate  # 0.000115877
apart.blocks  # ((0,), (1,), (2,))
report.decision  # accept
report.lot_items  # 3
len(report.digest())  # 64
report.digest()[:12]  # 37c2eab2727f
```

With the correlations set to zero the consumer's risk of the three items is 0.0163
instead of 0.0153: the correlation changes the lot risk although it changes
neither the single-item risks nor the marginal probabilities.

The rectangle probability, the lot risks and the report are recorded as
[EQ-MEAS-CONF-040] to [EQ-MEAS-CONF-042].

## 108. Designs for a covariance that depends on the parameters, and a source likelihood as an inverse study

When the noise of a reading grows with the signal, the covariance of the data
depends on the parameters being estimated, and the information of a design is
no longer `J' R^-1 J`. For `y ~ N(mu(theta), R(theta))` it is
`I_ij = mu_i' R^-1 mu_j + 1/2 tr(R^-1 R_i R^-1 R_j)`: the information in the
mean plus the information in the noise level. `ParameterGaussianModel` holds
`mu(theta)` and `R(theta)` as functions (exact derivatives when given, central
differences otherwise) and returns the two terms, the log-likelihood and the
score `mu_i' R^-1 r + 1/2 (r' R^-1 R_i R^-1 r - tr(R^-1 R_i))`. The score is
derived here; the tests check it against central differences of a dense normal
density, check the information against the negative Hessian of the closed-form
expected log-likelihood, and check by seeded simulation that the score has mean
zero and covariance `I` within Monte Carlo standard errors. `rank_designs`
orders candidate designs by the D criterion `ln det I` or the A criterion
`tr(I^-1)` at one parameter value, and a design whose information is
numerically singular never wins. The ranking is local: the information of a
design depends on the parameter. `fixed_covariance_model` turns a
`SourceLikelihood` into the same kind of model; its covariance term is zero
and its information is the `J' Sigma^-1 J` of the likelihood.

`source_inverse_problem` turns the same likelihood into the problem that
`InverseStudy` runs: the mean model with its registered Jacobian is the
forward map, the shared-reference covariance is the noise covariance (so
readings of one reference stay correlated in the study), and the prior is
independent Gaussian. The study's likelihood has no normalizing constant, so
the wrapper adds it, and the log-Jacobian of a registered change of variables
of the data, and its `log_likelihood` equals `SourceLikelihood.log_likelihood`
at every parameter value. `run` performs the MAP stage and returns a
`SourceInverseRun` that states the SHA-256 digest of the source graph record,
the digest of the data, the prior, the seed and the MAP, with its own digest;
reading it back refuses a document whose digest does not match. The graph is
passed next to the likelihood because the likelihood does not expose it, and
the wrapper refuses a pair with different covariances.

```python
import math
from uncertis.measurement.design import ParameterGaussianModel, fixed_covariance_model, rank_designs
from uncertis.uq import (
    MeasurementSource,
    SourceGraph,
    SourceLikelihood,
    SourceObservation,
    SourceScope,
    Transformation,
)
from uncertis.workflow import SourceInverseRun, source_inverse_problem


# Readings y_i ~ N(beta x_i, s^2 + 0.8 beta^2 x_i^2): the noise grows with the signal.
def readings(points):
    n = len(points)
    return ParameterGaussianModel(
        lambda th: tuple(th[0] * x for x in points),
        lambda th: [
            [
                th[1] ** 2 + 0.8 * th[0] ** 2 * points[i] ** 2 if i == j else 0.0
                for j in range(n)
            ]
            for i in range(n)
        ],
        2,
    )


theta = (1.2, 0.5)
model = readings((0.2, 1.5, 2.2))
parts = model.fisher(theta)
candidates = {
    "A": readings((0.2, 1.5, 2.2)),
    "B": readings((0.6, 1.0, 1.5)),
    "C": readings((1.0, 1.5, 2.2)),
}
ranked = rank_designs(candidates, theta, criterion="D")

parts.mean_term[0][0]  # 1.75760
parts.variance_term[0][0]  # 2.46117
parts.total[0][0]  # 4.21877
parts.total[1][1]  # 5.78027
ranked[0].name  # A
ranked[0].d_value  # 3.16446
ranked[1].name  # B
ranked[2].d_value  # 0.0862996
rank_designs(candidates, theta, criterion="A")[0].a_value  # 0.422327

# The same information from a source-graph likelihood with a fixed covariance.
sources = [
    MeasurementSource("ref", 0.3, scope=SourceScope.REFERENCE),
    MeasurementSource("rep", 0.1, scope=SourceScope.OBSERVATION),
]
observations = [
    SourceObservation("y1", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
    SourceObservation("y2", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
    SourceObservation("y3", {"ref": 1.0, "rep": 1.0}, {"reference": "R2"}),
]
graph = SourceGraph(sources, observations)
times = (1.0, 2.0, 3.0)
level = Transformation(
    "level",
    1,
    lambda t: tuple(t[0] * math.exp(-t[1] * x) for x in times),
    lambda t: tuple(
        (math.exp(-t[1] * x), -t[0] * x * math.exp(-t[1] * x)) for x in times
    ),
    input_dim=2,
    output_dim=3,
)
like = SourceLikelihood(graph, level)
data = (1.6, 1.1, 0.7)
fixed = fixed_covariance_model(like, 2)
fixed.depends_on_parameters((2.0, 0.4))  # False
abs(
    fixed.information((2.0, 0.4))[0][0] - like.information((2.0, 0.4))[0][0]
) < 1e-12  # True

# The same likelihood as an inverse study, with a recorded run.
wrapped = source_inverse_problem(
    like,
    graph,
    data,
    prior_mean=[1.5, 0.5],
    prior_sd=[2.0, 1.0],
    mean_model_id="level@1",
)
abs(
    wrapped.log_likelihood((2.0, 0.4)) - like.log_likelihood((2.0, 0.4), data)
) < 1e-12  # True
run = wrapped.run(seed=3)
run.converged  # True
run.map_point[0]  # 2.28733
run.map_point[1]  # 0.383187
SourceInverseRun.from_json(run.canonical_json()) == run  # True
run.matches(graph, data)  # True
run.matches(graph, (1.6, 1.1, 0.71))  # False
```

The information, the score, the design ranking and the wrapper are
recorded as [EQ-MEAS-SRC-020] to [EQ-MEAS-SRC-023].

## 109. The other bets of Appendix B: LBOW, ONS-m, diversified and grid Kelly, and confidence-boundary bets

The capital process `K_t(m) = prod (1 + lambda_i (X_i - m))` of a mean `m` of
readings in `[0, 1]` is a test martingale for every bet `lambda_i` that is
decided before the reading and lies in `(-1/(1 - m), 1/m)`; the bets of
Appendix B of Waudby-Smith and Ramdas differ only in how they choose it.
`BetSpec` names the strategy. LBOW maximises a quadratic lower bound of the
log capital; with the empirical mean and variance of the previous readings
its bet equals the hindsight bet of those readings (derived here) and is the
aGRAPA bet divided by `1 + omega |g| / (sigma2 + g^2)`, so it is more cautious.
ONS-m is the online Newton step of Algorithm 1. As printed, its update moves
the bet against the readings (a descent step on `-log(1 - y lambda)`), so on
the example below the printed capital loses while the ascent form, which
changes the sign of the step and of `y` in the denominator (derived here),
wins; both are valid martingales, and `convention="printed"` stays the default
because it is the text of the paper. `dkelly_log_capital` averages the capitals
of several strategies, `gkelly_log_capital` averages constant bets on a grid of
`[-1/(1 - m), 1/m]`, and `hgkelly_log_capital` hedges a grid on each side of
zero; the last is convex in `m`, so its confidence set is an interval.
`conbo_confidence_sequence` bets against the ends of the previous confidence set
(Algorithm 2), also giving an interval. Passing `population_size` replaces `m`
by the conditional mean of the unseen elements, for sampling without
replacement. Sets are found on a grid of candidate means and widened by one
cell. The paper's remark that the number of strategies should grow with `t` and
the portfolio of Appendix B.8 are not implemented.

```python
from uncertis.measurement.design import (
    BetSpec,
    appendix_b_bets,
    appendix_b_confidence_sequence,
    appendix_b_log_capital,
    conbo_confidence_sequence,
    dkelly_log_capital,
    hgkelly_log_capital,
    lbow_bet,
    lbow_hindsight_bet,
)

draws = [0.62, 0.71, 0.55, 0.68, 0.74, 0.59, 0.66, 0.70, 0.63, 0.77, 0.58, 0.69]
lbow = BetSpec("lbow", regularised=False)
printed = BetSpec("ons")
ascent = BetSpec("ons", convention="ascent")
lbow_bet(draws[:6], 0.5, regularised=False)  # 1.47327
lbow_hindsight_bet(draws[:6], 0.5)  # 1.47327
appendix_b_bets(draws[:4], 0.5, ascent)[1]  # 1.23503
appendix_b_bets(draws[:4], 0.5, printed)[1]  # 0.702960
appendix_b_log_capital(draws, 0.5, lbow)[-1]  # 2.35089
appendix_b_log_capital(draws, 0.5, ascent)[-1]  # 2.44913
appendix_b_log_capital(draws, 0.5, printed)[-1]  # -1.44348
dkelly_log_capital(draws, 0.5, [lbow, ascent])[-1]  # 2.40122
hgkelly_log_capital(draws, 0.5, 10)[-1]  # 1.59391
single = appendix_b_confidence_sequence(draws, 0.05, "single", spec=lbow, grid_size=100)
hedged = appendix_b_confidence_sequence(
    draws, 0.05, "hgkelly", kelly_points=10, grid_size=100
)
boundary = conbo_confidence_sequence(draws, 0.05, lbow, grid_size=100)
single.interval()  # (0.45, 0.79)
hedged.interval()  # (0.43, 0.78)
boundary.interval()  # (0.4, 0.82)
```

The bound, the bets, the Kelly capitals and the confidence-boundary bets
are recorded as [EQ-MEAS-PLAN-060] to [EQ-MEAS-PLAN-064].

## 110. Time-domain covariance of an uncertain IIR cascade, and timing error in a dynamic calibration

A filter above second order runs as a cascade of second-order sections, and
the coefficients of every section carry an uncertainty. The output record of a
known input from rest is a smooth function of the coefficients, so the
first-order law of propagation of uncertainty gives its covariance in the time
domain. `cascade_sensitivity` computes the Jacobian `J = d y / d theta` by a
recursion over the sections, derived here: the derivative with respect to the
coefficients of section `s` is the tangent recursion of that section on its
input, and the derivative with respect to the coefficients of an earlier
section is the section filter applied to the derivative of the previous
output. `cascade_covariance` then returns `J U J'` for a coefficient
covariance `U`, the cross-covariance `Cov(y, theta) = J U` (so a later fit can
use the correlation between the filtered signal and the filter), the
joint covariance of the pair, and, for an input covariance `S_x` independent
of the coefficients, `H S_x H'` as well, computed by filtering the columns and
rows of `S_x` without forming the cascade matrix. The tests check the
Jacobian against central differences of a direct-form recursion, the single
section against `iir_filter_covariance`, the input part against a dense product
of the section matrices, the steady state of a sinusoid against the response
covariance of `cascade_frequency_response`, and the variances and
cross-covariances against a seeded simulation of the coefficients. The result
is first order: the output is not linear in the coefficients, and nothing is
stabilized; with no coefficient covariance the covariance is exactly zero.

A dynamic calibration also depends on the time base. If the sample recorded at
`t` is `x(t + e)` with a timing error `e` of mean zero and standard deviation
`s`, the first-order effect is `e x'(t)`: a delay common to all samples gives
the rank-one covariance `s^2 x' x'^T`, independent jitter gives its diagonal,
and the bias is zero. At second order (derived here, Gaussian moments) the
bias is `s^2 x'' / 2` and the covariance gains terms in `s^4`.
`timing_error_moments` takes the derivatives of the signal (from
`sinusoid_samples` or from `spectral_derivative` for a periodic band-limited
record) and returns them. For a sum of sinusoids the moments of a Gaussian
error are exact: every component is attenuated by `exp(-omega^2 s^2 / 2)`,
which is also the bias of an amplitude fitted by least squares to jittered
samples, and `sinusoid_timing_moments` gives the exact covariance without
losing digits at small `s`; a delay moves the phase of a component by
`omega s`. `periodic_shift` shifts a periodic band-limited record exactly by
a fraction of a sample through its Fourier transform, which is how the tests
check the formulas against simulation; a record with content at the Nyquist
bin is refused.

```python
import math
from uncertis.measurement import (
    SecondOrderSection,
    Sinusoid,
    cascade_covariance,
    delay_phase_uncertainty,
    jitter_amplitude_factor,
    periodic_shift,
    sinusoid_samples,
    sinusoid_timing_moments,
    spectral_derivative,
    timing_error_moments,
)

sections = (
    SecondOrderSection(b=(0.3, 0.5, 0.2), a=(-0.9, 0.5)),
    SecondOrderSection(b=(1.0, 0.4, -0.3), a=(-0.5, 0.3)),
)
step = [1.0] * 30
sd = [0.002 * (1.0 + abs(v)) for s in sections for v in (*s.b, *s.a)]
u = [[sd[i] * sd[j] * (1.0 if i == j else 0.0) for j in range(10)] for i in range(10)]
study = cascade_covariance(sections, step, u)
study.output[29]  # 2.29151
study.standard_uncertainties[29]  # 0.0267729
study.cross_covariance[29][0]  # 1.54917e-05
study.stable  # True
zero = cascade_covariance(sections, step)
zero.standard_uncertainties[29]  # 0
waves = [Sinusoid(1.0, 2.0, 0.3), Sinusoid(0.5, 5.0, -1.1)]
times = [0.0, 0.4, 1.1]
slope = sinusoid_samples(waves, times, 1)
delay = timing_error_moments([slope], 0.01, correlation="common")
delay.covariance[1][2]  # -0.000583461
exact = sinusoid_timing_moments(waves, times, 0.01, correlation="common")
exact.covariance[1][2]  # -0.000583276
jitter = sinusoid_timing_moments(waves, times, 0.1)
jitter.bias[1]  # -0.0636688
jitter.variance[1]  # 0.0587301
jitter_amplitude_factor(5.0, 0.1)  # 0.882497
delay_phase_uncertainty(5.0, 0.01)  # 0.05
n = 32
tone = Sinusoid(1.0, 2.0 * math.pi * 3 / 3.2, 0.4)
record = list(sinusoid_samples([tone], [0.1 * k for k in range(n)]))
periodic_shift(record, 0.5)[0]  # 0.64002
spectral_derivative(record, 0.1)[0]  # 5.4255
```

The sensitivity recursion, the output covariance and the timing moments
are recorded as [EQ-MEAS-SIG-080] to [EQ-MEAS-SIG-084].

## 111. Non-additive noise in the cubature and unscented smoothers, and correlation across readings

The cubature, fifth-degree cubature and unscented smoothers of this library
treat noise that enters additively. When the noise
sits inside the map, `x_k = f(x_(k-1), q)` and `y_k = h(x_k, r)` with
`q ~ N(0, Q)` and `r ~ N(0, R)`, the Gaussian moments needed by the filter are
those of the augmented vector `(x, q)` pushed through `f`, and the noise
covariance is not added afterwards. `non_additive_kalman_filter` and
`non_additive_rts_smoother` do this for any of the three rules (`rule`
`"cubature"`, `"unscented"` or `"cubature5"`) and return the same result
classes as the additive smoothers. The booklet of Sarkka prints the augmented
forms with one rule of dimension `n + n_q` on `diag(P, Q)` (`scheme="joint"`);
that form does not give back the additive filter when the noise happens to be
additive, because its points spread the state differently. The default
`scheme="product"` is derived here: the state and the noise have a rule each
and all pairs are used, with the covariance weight
`Wc_i V_j + W_i Vc_j - s W_i V_j`. For `f(x, q) = f0(x) + q` every sum then
splits into the additive state part plus `Q`, so the additive smoothers are
reproduced for every nonlinear `f0` (differences below 1e-13), and a linear
model gives the Kalman filter and the Rauch-Tung-Striebel smoother (below
1e-14, also against a dense Gaussian conditioning). On a scalar model whose
noise scales grow with the state the smoothed means and variances stay within
0.07 and 30 % of an exact grid reference, whereas an additive smoother with the
noise scale frozen at a typical state misstates the variances by 59 % or more.
The Gaussian approximation is not exact for a strongly nonlinear model, and the
unscented rule with `beta != 0` biases the variance of interaction terms such
as `x q`.

Correlation across readings other than the common-mode model comes from two
builders. `exponential_decay_covariance` gives
`sigma_i sigma_k exp(-d_ik / ell)` for readings at positions with Euclidean
distance `d_ik`, and `ar1_index_covariance` gives `sigma_i sigma_k phi^|i - k|`
in the reading index (gaps allowed through `indices`); both add an optional
independent variance on the diagonal, check positive definiteness by a Cholesky
factorization and refuse a matrix that fails (repeated positions need a
nugget). The matrices are checked against a Markov recursion that evaluates no
pairwise formula, and a seeded simulation of eight readings gives 95 %
intervals of the generalized-least-squares fusion that cover in 0.954 and
0.952 of 3000 replications (standard error 0.004), against about 0.65 when the
correlation is ignored.

```python
import math
from uncertis.measurement import (
    ar1_index_covariance,
    correlated_gls_fusion,
    exponential_decay_covariance,
    non_additive_rts_smoother,
)


def drift(x, q):
    return (0.8 * x[0] + 0.5 * math.sin(x[0]) + (0.25 + 0.1 * x[0] ** 2) * q[0],)


def reading(x, r):
    return (x[0] + 0.15 * x[0] ** 2 + (0.2 + 0.1 * x[0] ** 2) * r[0],)


ys = [(0.694818,), (0.61362,), (1.324807,), (1.845043,), (2.116245,)]
smooth = non_additive_rts_smoother(
    drift, reading, ((1.0,),), ((1.0,),), (0.5,), ((0.09,),), ys
)
smooth.smoothed_means[5][0]  # 1.64765
smooth.smoothed_covariances[5][0][0]  # 0.0811710
smooth.log_likelihood  # -3.00753
decay = exponential_decay_covariance(
    [0.5] * 4, [0.0, 0.5, 1.0, 1.5], 3.0, independent_variances=[0.05] * 4
)
decay[0][1]  # 0.211620
decay[0][3]  # 0.151633
ar1 = ar1_index_covariance([0.5] * 4, 0.8, independent_variances=[0.05] * 4)
ar1[0][2]  # 0.160000
fit = correlated_gls_fusion([(2.1, 1.9, 2.3, 2.0)], ar1)
fit.estimate[0]  # 2.06635
fit.covariance[0][0]  # 0.202885
```

The augmented transforms and the two correlation builders are recorded as
[EQ-MEAS-FUS-060] to [EQ-MEAS-FUS-063].

## 112. Nonlinear models and correlated noise in the information gain, and level-dependent changeovers

The expected information gain of a design for a model that is linear in the
parameters with independent noise is the closed form already in the library.
`gaussian_information_gain_general_noise` drops the independence: for
`y = F theta + e` with `e ~ N(0, C)` for any symmetric positive-definite `C`
the gain is `1/2 ln det(I + S F' C^-1 F)`, which equals the entropy of the
marginal covariance of the data minus the entropy of the noise,
`1/2 [ln det(F S F' + C) - ln det C]`. The two forms are the same number; the
tests check the first against a dense determinant of the second at 1e-12, the
shared-offset covariance `r I + s 1 1'` against the stored values of
FX-12-EIG-SHARED-OFFSET, and two readings of one parameter against the hand
formula `1/2 ln(1 + 2 v / (r (1 + rho)))`. Positive correlation between runs
lowers the gain, negative correlation raises it, and a second reading with
correlation near one adds almost nothing. `correlated_noise_covariance` builds
`C = D P D + s 1 1'` from standard deviations, a correlation matrix and an
offset variance, and `exact_correlated_design_gain` applies it to a
`MeasurementAwareDesignProblem` (with the identity correlation it equals the
physics-only gain of `exact_design_information_gain`).

For a forward model `g(theta; x)` that is not linear there are three
estimates with the same general `C`, all derived here. `linearized_correlated_gain`
replaces `g` by its tangent at the prior mean and returns the closed form of
that linear model; it is deterministic and exact for a linear `g`, but it is
evaluated at one point. `laplace_correlated_gain` averages the same local gain
over prior draws, the Gauss-Newton Laplace approximation, and reports the
standard error of the average; it is exact for a linear model and an
approximation otherwise. `nested_correlated_gain` is the nested Monte Carlo
estimator of the definition, with the correlated noise handled by the
Cholesky factor of `C`; it is biased upward by an amount of order one over the
inner size, and its standard error omits that bias. With independent noise the
Laplace and nested estimates equal those of `measurement.design.bayesian.nonlinear` at the
same seed. For a model with one parameter and two correlated readings the test
computes the exact gain by Gauss-Hermite quadrature (1.56526, with the
evidence of each data set integrated around its posterior mode): the
linearized gain is 1.62216, the Laplace gain 1.56111 as an expectation, and the
nested estimate lies within three standard errors of the exact value.

`LevelChangeoverCosts` replaces the fixed cost per changed factor by a
function `c_k(a, b)` of the level left and the level entered, for example
`RampCost(up, down, fixed)`. It need not be symmetric, zero on the diagonal or
metric. Identical runs then need not be adjacent, so `best_level_run_order`
searches the orders of the multiset of runs by dynamic programming over the
counts of each distinct point already run and the point run last; the tests
compare it with enumeration of every distinct order on thirty random cost
tables and with the weighted Hamming model of `best_run_order`.

```python
from uncertis.measurement.design import (
    LevelChangeoverCosts,
    RampCost,
    best_level_run_order,
    correlated_noise_covariance,
    gaussian_information_gain_general_noise,
    laplace_correlated_gain,
    level_run_order_cost,
    linearized_correlated_gain,
    nested_correlated_gain,
)

# Two readings of one parameter (prior variance 4, noise variance 1).
rows = ((1.0,), (1.0,))
prior = ((4.0,),)
independent = gaussian_information_gain_general_noise(
    rows, prior, ((1.0, 0.0), (0.0, 1.0))
)
positive = correlated_noise_covariance((1.0, 1.0), ((1.0, 0.8), (0.8, 1.0)))
negative = correlated_noise_covariance((1.0, 1.0), ((1.0, -0.8), (-0.8, 1.0)))
independent  # 1.09861
gaussian_information_gain_general_noise(rows, prior, positive)  # 0.847298
gaussian_information_gain_general_noise(rows, prior, negative)  # 1.85679


# A model that curves: y_i = t x_i + 0.4 (t x_i)^2 at x = 1, 2, correlated noise.
def curve(theta, run):
    u = theta[0] * run[0]
    return u + 0.4 * u * u


runs = [(1.0,), (2.0,)]
noise = correlated_noise_covariance((0.3, 0.3), ((1.0, 0.6), (0.6, 1.0)))
args = (curve, runs, (0.5,), ((0.16,),), noise)
linearized_correlated_gain(*args).value  # 1.62216
laplace_correlated_gain(*args, samples=2000, seed=3).value  # 1.56277
nested_correlated_gain(*args, samples=600, inner=150, seed=5).value  # 1.58046

# Level-dependent changeovers: raising a level costs 5 per unit, lowering it 1.
costs = LevelChangeoverCosts((RampCost(5.0, 1.0),))
levels = [(0.0,), (1.0,), (2.0,)]
level_run_order_cost(levels, costs).total_cost  # 10
best = best_level_run_order(levels, costs)
best.run_order  # ((2.0,), (1.0,), (0.0,))
best.total_cost  # 2

# A re-zeroing cost of 5 for staying at a level splits identical runs.
table = {(0.0, 0.0): 5.0, (1.0, 1.0): 5.0, (0.0, 1.0): 1.0, (1.0, 0.0): 1.0}
rezero = LevelChangeoverCosts((lambda a, b: table[(a, b)],))
split = best_level_run_order([(0.0,), (0.0,), (1.0,)], rezero)
split.run_order  # ((0.0,), (1.0,), (0.0,))
split.total_cost  # 2
level_run_order_cost([(0.0,), (0.0,), (1.0,)], rezero).total_cost  # 6
```

The first block shows the effect of the correlation between runs on the gain.
In the second the nested estimate at this size has a standard error near 0.04
and a bias that falls with the inner size, so it agrees with the Laplace value
only within that error. The third shows that with unequal costs of raising
and lowering the cheapest order descends, and that a cost for repeating a
level separates identical runs.

The general-noise gain, the nonlinear estimators and the changeover
programme are recorded as [EQ-MEAS-DES-050] to [EQ-MEAS-DES-055].

## 113. Noninferiority for a ratio of proportions and a permutation test for leakage between folds

A noninferiority claim on a response ratio, `H0: p_T / p_C <= theta0` with
`0 < theta0 <= 1` (higher is better) or `H0: p_T / p_C >= theta0` with
`theta0 >= 1` (lower is better, for adverse events), is tested by a score
statistic. Under `p_T = theta0 p_C` the likelihood has one free proportion, and
setting its derivative to zero gives the quadratic
`theta0 N p^2 - (x_T + n_C + theta0 (x_C + n_T)) p + X = 0` with
`X = x_T + x_C` and `N = n_T + n_C` (derived here, and checked against
bisection on the derivative and a likelihood search); `restricted_ratio_proportions`
returns the root with the largest likelihood, the two end points of the
admissible interval being tried as well. The statistic is
`z = (p_T_hat - theta0 p_C_hat) / sqrt(v0)` with
`v0 = p_T~ q_T~ / n_T + theta0^2 p_C~ q_C~ / n_C`, and `z^2` is the Rao score
statistic of the two-binomial model (checked from the likelihood derivatives
and from central differences). At `theta0 = 1` it is the pooled two-sample
statistic and `z^2` is Pearson's chi-square. `ratio_noninferiority_test`
carries the test; a failed test is inconclusive, not evidence of inferiority.
No source read prints a ratio test, so every formula is derived here.

The score test is asymptotic and `ratio_test_size` reports what it does in
small samples: it enumerates the rejection region and sums the binomial
probabilities over a grid of null proportions. At 12 patients per arm and
`theta0 = 0.8` the nominal one-sided level is 0.025 and the largest size found
is 0.0290; it is always on the boundary `p_T = theta0 p_C`, and the grid
maximum is a lower bound of the supremum.

A validation set can profit from the training data even when no run identifier
is shared: a common reagent lot, a shared operator or a drifting condition
makes records of the same group alike. `leakage_permutation_test` looks for the
symptom. Each test group is reduced to the mean error of its records, groups
with a record in the training folds are the seen side (within-group errors) and
the others the unseen side (across-group errors), and the statistic is the mean
seen error minus the mean unseen error; leakage makes it negative. The label is
permuted over groups, not records, so the correlation within a group is kept;
all `C(G, k)` assignments are enumerated up to `max_exact` (the p-value is then
exact) and a seeded sample is used above it. The null hypothesis is
exchangeability of the group errors with respect to the label, which is weaker
than "the folds are independent": groups that differ in difficulty reject it
without any leakage, and a large p-value is not a proof of independence. The
statistic and the test are derived here; the tests check the exact p-value
against enumeration and a subset-sum program, the exact size and power of a
small discrete design by full enumeration, and seeded power on a leaky and a
clean design within Monte Carlo standard errors.

```python
from uncertis.measurement import (
    leakage_permutation_test,
    ratio_noninferiority_test,
    ratio_test_size,
    restricted_ratio_proportions,
)

# 41 of 50 responders on the test arm, 45 of 50 on the control, margin ratio 0.8.
test = ratio_noninferiority_test(41, 50, 45, 50, 0.8)
size = ratio_test_size(12, 12, 0.8, boundary_points=200, interior_grid=10)

# Eight test groups (two records each); groups g1 to g4 also occur in training.
errors = [
    0.9,
    1.1,
    1.0,
    1.4,
    0.8,
    1.0,
    1.2,
    1.0,
    2.1,
    2.4,
    1.8,
    2.2,
    2.5,
    1.9,
    2.0,
    2.6,
]
groups = ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"] + [
    "g5",
    "g5",
    "g6",
    "g6",
    "g7",
    "g7",
    "g8",
    "g8",
]
leak = leakage_permutation_test(errors, groups, ["g1", "g2", "g3", "g4"])

restricted_ratio_proportions(41, 50, 45, 50, 0.8)[1]  # 0.923691
test.z  # 1.44939
test.p_value  # 0.0736143
test.noninferior  # False
size.size  # 0.0290394
size.n_reject  # 52
leak.statistic  # -1.13750
leak.p_value  # 0.0142857
leak.n_permutations  # 70
```

The constrained estimate, the score test and the leakage permutation test
are recorded as [EQ-MEAS-INT-060] to [EQ-MEAS-INT-064].

## 114. Week dates, the basic format, offsets and a clock model

A time stamp is more than the extended UTC string of `parse_iso8601_utc`. `iso_week_date`
gives the week-numbering year, week and weekday of a date, `date_from_week`
inverts it and `weeks_in_iso_year` says whether the year has 52 or 53 weeks.
The rules (weeks begin on Monday, week 1 is the week of 4 January) are the
classical ones and were not read from the standard; the tests compare them
with `date.isocalendar` over every day from 1900 to 2100. `parse_iso8601` reads
`<date>T<time><offset>` in the extended layout (`2016-W52-7T05:29:59+05:30`)
or the basic layout without separators (`2016W527T052959+0530`), never mixed,
and refuses a time without an offset, an offset `-00:00`, hour 24 and every
layout the library does not document. An `OffsetReading` converts to UTC by
shifting the minute only, so the inserted second keeps the label `60` in every
zone and is accepted exactly when the shifted minute is 23:59 of a leap-second
day of the table; `offset_text_to_tai` and `tai_to_offset_text` go through the
TAI stamp of `leap_seconds`, and the offsets are whole minutes of a fixed
offset (no named zones, no daylight saving).

A logger counts seconds from its start and drifts against the absolute
scale. `fit_clock_model` fits `T - r = a + rho x + (c / 2) x^2` with
`x = r - r_0` to comparison pairs by weighted least squares, or by
generalised least squares when the comparisons have a covariance matrix (the
tests compare it with an exact rational solution at 1e-12). `to_absolute`
converts a reading with the uncertainty of the fitted parameters and of the
reading itself, flags a reading outside the span of the comparisons, and
`to_relative` and `elapsed_absolute` invert it and give the time between two
readings, whose uncertainty uses the shared parameters. The uncertainty
covers the fitted parameters only; it does not include a model error.

```python
from datetime import date

from uncertis.core.timescales import TimeScale, TimeStamp
from uncertis.measurement import (
    fit_clock_model,
    iso_week_date,
    offset_text_to_tai,
    parse_iso8601,
    tai_to_offset_text,
    weeks_in_iso_year,
)

week = iso_week_date(date(2021, 1, 3))
local = parse_iso8601("2016W527T052960+0530")
tai = offset_text_to_tai("2016-12-31T23:59:60Z")
week.year  # 2020
week.week  # 53
weeks_in_iso_year(2021)  # 52
local.to_utc().isoformat()  # 2016-12-31T23:59:60Z
tai_to_offset_text(tai, 330)  # 2017-01-01T05:29:60+05:30
tai_to_offset_text(tai, -300, basic=True, week=True)  # 2016W526T185960-0500

readings = [0.0, 7200.0, 21600.0, 36000.0, 57600.0, 72000.0, 86400.0]
noise = [0.0011, -0.0007, 0.0004, -0.0012, 0.0009, 0.0002, -0.0005]
absolute = [
    r + 0.35 + 3e-6 * (r - 43200.0) + e for r, e in zip(readings, noise, strict=True)
]
model = fit_clock_model(
    readings,
    absolute,
    [0.001] * 7,
    degree=1,
    reference_reading=43200.0,
    relative_epoch="logger",
    absolute_scale=TimeScale.TAI,
    absolute_epoch="run start on TAI",
)
model.parameters[0]  # 0.350017
model.parameters[1]  # 2.99623e-06
model.covariance[1][1] ** 0.5  # 1.23873e-08
model.chi_squared  # 4.30156
model.degrees_of_freedom  # 5
reading = TimeStamp(50000.0, TimeScale.RELATIVE, "logger")
converted = model.to_absolute(reading, 0.0005)
converted.stamp.seconds - 50000.0  # 0.370391
converted.standard_uncertainty  # 0.000638635
converted.extrapolated  # False
back, back_sd = model.to_relative(converted.stamp, converted.standard_uncertainty)
back.seconds  # 50000.0
back_sd  # 0.000752133
```

The week dates, the layouts, the offsets with the second 60 and the clock
model are recorded as [EQ-MEAS-TIME-040] to [EQ-MEAS-TIME-045].

## 115. A smoother and estimated variances of the aging model, and a variance fit from rounded readings

The filter of section 106 gives the sensitivity as it is known after each
reading. `aging_smoother` runs the Rauch-Tung-Striebel recursion backwards from
that output and gives the state at every reading time given all the readings,
so the sensitivity on the day of an early reading profits from the later ones:
its standard deviation falls and the last state is unchanged. A predicted
covariance that is singular (a rate that is known and has no noise) is handled
by a pseudo-inverse, and the tests check the smoothed means and covariances
against the dense Gaussian conditioning of all states to 1e-10 (the observed
differences are below 1e-14).

The process variances and the noise variance were inputs in section 106.
`fit_aging_variances` estimates any subset of them by maximum likelihood: the
objective is the sum of the log densities of the filter innovations, which is
the log marginal likelihood of the readings, searched over the log variances
by a simplex. A process variance whose estimate is zero is reported in
`boundary` after a refit at zero shows that nothing is lost, and
`aging_variance_intervals` gives Wald intervals of the others on the log scale
from a finite-difference Hessian. A record of tens of readings separates the
variance of the sensitivity from that of the rate only weakly: in a seeded
study of 30 records of 60 readings the sensitivity variance was a zero estimate
in 7 records and the rate variance in 2, and the intervals of a short record span orders of magnitude.

Readings that are rounded to a code step are not real numbers. When the step
is not small against the standard deviation, fitting the rounded values as if
they were readings adds about `h^2 / 12` to every variance. `quantize_readings`
maps readings to integer codes, `code_log_likelihood` is the likelihood of the
codes under a normal error (the probability of each code's interval, with a
free mean per level), and `fit_variance_from_codes` maximizes it over
`(a, b)` of the variance function `a + b x^2`; as the step goes to zero it
tends to the continuous fit of section 106. `quantization_bias_study` fits the
unrounded readings, the codes and the rounded values on the same simulated
records.

```python
import random

from uncertis.measurement import (
    AgingModel,
    StateProcess,
    aging_filter,
    aging_smoother,
    aging_variance_intervals,
    fit_aging_variances,
    fit_variance_from_codes,
    fit_variance_function,
    level_statistics,
    quantize_readings,
    simulate_aging_record,
    simulate_level_readings,
)

model = AgingModel(StateProcess(0.002), StateProcess(0.0005), 0.05)
times = (0.0, 0.7, 1.5, 2.0, 3.2, 4.1, 5.0)
inputs = (1.0, 0.5, 2.0, 1.5, 0.8, 1.2, 1.0)
codes = (1.02, 0.55, 2.1, 1.49, 0.9, 1.31, 1.18)
state = aging_filter(times, inputs, codes, model, (1.0, 0.02), (0.04, 0.003, 0.01))
smooth = aging_smoother(state)
state.means[2][0]  # 1.05183
smooth.means[2][0]  # 1.03986
state.covariances[2][0] ** 0.5  # 0.0245545
smooth.sensitivity(2)[1]  # 0.0208491
smooth.means[-1][0] == state.means[-1][0]  # True

n_read = 40
days = tuple(float(k) for k in range(n_read))
refs = tuple(1.0 + 0.25 * (k % 4) for k in range(n_read))
truth = AgingModel(StateProcess(4e-4), StateProcess(3e-5), 0.05)
prior = ((1.0, 0.0), (0.01, 0.0, 1e-4))
_, record = simulate_aging_record(
    days, refs, truth, prior[0], prior[1], random.Random(3)
)
start = AgingModel(StateProcess(1e-3), StateProcess(1e-4), 0.1)
fit = fit_aging_variances(days, refs, record, start, prior[0], prior[1])
fit.sensitivity_variance  # 0.000540031
fit.rate_variance  # 6.71269e-05
fit.noise_variance  # 0.00332902
fit.log_likelihood  # 40.6434
fit.boundary  # ()
intervals = aging_variance_intervals(fit, 0.9)
intervals[0].lower  # 4.4563e-05
intervals[0].upper  # 0.00654423
intervals[2].lower  # 0.00173936
intervals[2].upper  # 0.00637152

levels = (0.5, 1.0, 1.5, 2.0, 2.5)
raw = simulate_level_readings(levels, [12] * 5, 0.04, 0.02, random.Random(12))
step = 0.4
rounded = quantize_readings(raw, step)
exact = fit_variance_from_codes(levels, rounded, step)
naive = fit_variance_function(
    level_statistics(levels, [[step * c for c in g] for g in rounded])
)
exact.offset  # 0.0244231
exact.slope  # 0.0214392
exact.log_likelihood  # -66.0597
naive.offset  # 0.0350831
naive.slope  # 0.0222093
```

The values above come from one record each, so they show the mechanism and not
the size of an effect: the offset of the rounded values is larger than that of
the code likelihood here by 0.0107, against the classical `h^2 / 12 = 0.0133`
allowance, and the seeded study in the tests puts the same comparison over 24
records. The smoother, the variance estimates and their intervals, and the
likelihood of codes are recorded as [EQ-MEAS-INST-030] to [EQ-MEAS-INST-034].

## 116. Priors other than normal-inverse-gamma and nonlinear Bayesian propagation

The conjugate normal-inverse-gamma family fixes the shape of the prior of the
standard deviation. `scale_prior_posterior` keeps a flat prior on the mean of
normal readings and accepts a prior `pi(sigma)` of another shape:
`half_normal_prior(scale)`, `half_cauchy_prior(scale)`, `uniform_prior()` and
`log_uniform_prior()`, each optionally truncated to `[lower, upper]`. The mean
is integrated out of the likelihood, which leaves
`p(sigma | x) ~ pi(sigma) sigma^-(n-1) exp(-S / (2 sigma^2))`, and given
`sigma` the mean is `N(xbar, sigma^2 / n)`; the posterior of the mean is a scale
mixture of normal laws, integrated numerically over `log sigma`. The result
has `cdf`, `pdf`, `quantile`, the equal-tail `interval`, `sample`, the
standard deviation and the expectation. A moment that does not exist is
`None`: with a prior that falls like `sigma^-k` the mean exists for
`n + k > 3` and the standard deviation for `n + k > 4` (uniform `k = 0`,
log-uniform `k = 1`, half-Cauchy `k = 2`, half-normal and any bounded prior
have every moment), and an improper posterior (`n + k <= 2`) is refused.

The log-uniform prior `1 / sigma` is the reference prior of the Type A
evaluation: the mixture is then exactly the `t` law with `n - 1` degrees of
freedom, and the five readings below give the standard deviation 0.0230651 of
`mean_posterior`. A uniform prior on `sigma` costs one degree of freedom
(`t` with `n - 2`, closed form `power_prior_posterior(readings, 0.0)`), and the
half laws pull the deviation toward the stated scale.

`propagate_quadrature` gives the posterior of `Y = f(X_1, X_2)` for one or two
independent inputs, each with such a posterior. The mean and the standard
deviation are Gauss-Legendre sums on the grid `x = xbar + s sinh(w)` (for a
linear `f` they equal the linear propagation of the posterior moments), and
the distribution function is built from cells of exact posterior mass, giving
the shortest coverage interval. They are `None` unless every input has a finite
variance; a nonlinear `f` can still have infinite moments, which the
quadrature does not detect. `propagate_sampling` draws from the input
posteriors for any number of inputs and returns batch standard errors, and
`coverage_study` repeats the whole procedure on simulated readings of a fixed
truth to report how often the interval contains `f(truth)`.

```python
from uncertis.uq import (
    half_cauchy_prior,
    half_normal_prior,
    log_uniform_prior,
    propagate_quadrature,
    propagate_sampling,
    scale_prior_posterior,
    uniform_prior,
)

readings = [10.03, 9.98, 10.05, 10.01, 9.96]
reference = scale_prior_posterior(readings, log_uniform_prior())
flat = scale_prior_posterior(readings, uniform_prior())
normal = scale_prior_posterior(readings, half_normal_prior(0.05))
cauchy = scale_prior_posterior(readings, half_cauchy_prior(0.05))
other = scale_prior_posterior([2.1, 1.9, 2.05, 2.2, 1.95], half_normal_prior(0.2))
product = propagate_quadrature(lambda a, b: a * b, [normal, other])
drawn = propagate_sampling(lambda a, b: a * b, [normal, other], 20000, 3)

reference.standard_deviation  # 0.0230651
flat.standard_deviation  # 0.032619
normal.standard_deviation  # 0.0208023
cauchy.standard_deviation  # 0.0222421
normal.interval(0.95)[0]  # 9.96386
normal.interval(0.95)[1]  # 10.0481
product.mean  # 20.4122
product.standard_deviation  # 0.722557
product.interval[0]  # 18.9453
product.interval[1]  # 21.8802
drawn.mean  # 20.4085
drawn.standard_deviation  # 0.724129
```

The scale priors, the posterior of the mean and the propagation of an
output posterior are recorded as [EQ-MEAS-GUM-060] to [EQ-MEAS-GUM-065].

## 117. Unbalanced nested layouts by REML and operators in a destructive layout

The ANOVA estimators of a nested study need the same number of readings in
every cell. When parts are lost, operators read different numbers of parts or a
batch yields fewer readings, `fit_nested_reml` estimates the variance
components by restricted maximum likelihood instead. It accepts a two-stage
array `y[i][k]` (group `i`, reading `k`; the groups can be operators, batches or
days) or a three-stage array `y[i][j][k]` (cell `j` of group `i`, for example the
parts of an operator), with any number of readings per cell and cells per
group. The restricted likelihood is the likelihood integrated over the general
mean; it is evaluated group by group without forming the covariance matrix
(`nested_restricted_loglik`), and the variances are found by Fisher scoring on
their logarithms with the expected REML information (`nested_score_information`).
A variance whose maximum lies at zero is reported in `boundary` and has no
interval, and the intervals of the others are conditional on it. The intervals
are Wald intervals on the log scale, `v * exp(+- z se)`, with `se` from the
inverse information; they are large-sample statements. For a balanced layout
whose ANOVA estimates are positive the fit equals the ANOVA estimators
(relative difference about 1e-15) and its standard errors equal the exact
standard deviations of those estimators, which is how the code was checked
besides a dense exact evaluation of the likelihood.

The intervals depend on the number of groups. In 200 simulated two-stage
studies with 12 groups the 95 % intervals covered 0.97 and 0.96, but with
three stages and 8 groups the interval of the cell variance covered every time
and the group variance, resting on few groups, sometimes sat on the boundary;
in the example below the group variance interval runs from 2.5e-8 to
about 13 000, which says that five groups cannot bound it. The total variance has
a better-behaved interval (0.19 to 0.87). A destructive layout with one
operator is the two-stage case with batches as groups: the group variance is
the batch variance and the repeatability is the part and repeatability sum, as
before.

`destructive_operator_study` handles operators crossed with batches in a
destructive layout: each of `o` operators reads `n` different parts of each of
`b` batches, each part once. The mean squares of the two-way layout estimate
`sigma_O^2 = (MS_O - MS_OB) / (n b)`, `sigma_B^2 = (MS_B - MS_OB) / (n o)`,
`sigma_OB^2 = (MS_OB - MS_W) / n` and the within sum `sigma_w^2 = MS_W` (negative
values are reported as computed). The part-to-part variation inside a batch and
the repeatability enter only through `sigma_w^2`, so they cannot be separated:
without a repeated study of the same gauge `identifiable` is false and the
repeatability is bounded by `[0, MS_W]`; with a repeated mean square and its
degrees of freedom the repeatability is that mean square and the part variance
is `MS_W` minus it. The formulas are derived here (EQ-MEAS-MSA-040 to
EQ-MEAS-MSA-044) and checked against exact rational algebra, dense projection
matrices and seeded simulation.

```python
from uncertis.measurement import destructive_operator_study, fit_nested_reml

readings = [
    [[9.7, 9.8], [10.3, 9.9, 10.1], [9.0]],
    [[10.2, 10.2], [10.2, 10.3]],
    [[10.5, 10.3, 10.6], [9.4, 9.2], [10.9, 11.4], [9.6, 9.7]],
    [[9.3, 9.1], [10.0, 9.7]],
    [[10.1, 10.0], [10.9, 11.1], [10.4]],
]
layout = [
    [[5.1, 5.4, 5.0], [6.0, 5.7, 6.2], [4.6, 4.9, 4.4]],
    [[5.3, 5.6, 5.2], [6.4, 6.1, 6.3], [4.8, 5.1, 4.7]],
    [[4.9, 5.2, 5.1], [5.9, 6.2, 5.8], [4.5, 4.7, 4.6]],
]

fit = fit_nested_reml(readings)
destructive = destructive_operator_study(
    layout, repeated_mean_square=0.03, repeated_dof=12
)

fit.estimates[0]  # 0.0181163
fit.estimates[1]  # 0.362591
fit.estimates[2]  # 0.0269947
fit.lower[0]  # 2.54901e-08
fit.upper[0]  # 12875.6
fit.lower[2]  # 0.01287
fit.upper[2]  # 0.0566211
fit.total  # 0.407702
fit.total_interval[0]  # 0.190978
fit.total_interval[1]  # 0.870367
fit.mean  # 10.025
destructive.components["operator"]  # 0.0238889
destructive.components["batch"]  # 0.47784
destructive.components["interaction"]  # -0.012284
destructive.components["within"]  # 0.0396296
destructive.part  # 0.00962963
destructive.repeatability  # 0.03
destructive.identifiable  # True
```

The restricted likelihood, its score and information and the destructive
layout with operators are recorded as [EQ-MEAS-MSA-040] to [EQ-MEAS-MSA-044].

## 118. Partially balanced incomplete blocks and inter-block recovery

When a balanced incomplete block design needs more blocks than the experiment
can afford, a group divisible design with two associate classes is the next
step: `m n` treatments in `m` groups of `n`, two treatments of one group
together in `lambda_1` blocks and two of different groups in `lambda_2`
blocks. `check_group_divisible` verifies this by counting every pair and
lists each failed condition; `transversal_group_divisible(n, m)` builds the
design from the lines `a + g c` of a plane of prime order `n` (`lambda_1 = 0`,
`lambda_2 = 1`, `b = n^2`), and `cyclic_group_divisible(m, n, base_blocks)`
develops base blocks modulo `m n` and keeps the result only if the counting
check passes. The information matrix has two nonzero eigenvalues, so there are
two efficiency factors, one for contrasts within groups and one for contrasts
between groups; the harmonic mean over all contrasts is the `average` field of the
`measurement.design.GroupDivisibleEfficiency` returned by the `efficiency` property of a
`GroupDivisibleDesign`.
With `lambda_1 = lambda_2` both equal `lambda v / (r k)` and the results are
those of a balanced design [EQ-MEAS-DOE-070] to [EQ-MEAS-DOE-072].

`analyze_ibd_intrablock` analyses any connected incomplete block design, with
blocks of unequal size, by the reduced normal equations `C tau = Q`
[EQ-MEAS-DOE-073]. It uses only the differences within blocks. The block
totals carry further information on the treatments when the block effects are
random. `analyze_ibd_combined` writes the model as a within-block part plus the
block means weighted by `k_j / (1 + k_j rho)` with `rho` the ratio of the block
variance to the error variance [EQ-MEAS-DOE-074], and estimates `rho` by
restricted maximum likelihood [EQ-MEAS-DOE-075] or takes it as given. A large
`rho` gives the intra-block estimate (the difference falls like `1 / rho`), and
`rho = 0` the pooled fit. The ratio is estimable only if the block means leave
a residual (`b` above the rank of the block-mean matrix; more blocks than
treatments for a connected equal-block design). The standard errors are
conditional on the estimated ratio, and the combined estimate also works when
the treatments are not connected through the blocks. `ibd_recovery_study` runs
a seeded comparison of the two estimators against the exact variances
[EQ-MEAS-DOE-076]; a combined estimate with an estimated ratio is not always
better than the intra-block one in a single data set, and its gain is larger
the smaller the block variance.

```python
import random

from uncertis.measurement.design import (
    analyze_ibd_combined,
    analyze_ibd_intrablock,
    cyclic_group_divisible,
    ibd_recovery_study,
    transversal_group_divisible,
)

design = cyclic_group_divisible(3, 2, [(0, 1, 3), (0, 1, 4)])
params = design.parameters
eff = design.efficiency
plane = transversal_group_divisible(5, 3)

rng = random.Random(2)
tau = (0.0, 0.5, 1.0, -0.3, 0.2, 0.1)
shift = [rng.gauss(0.0, 1.0) for _ in design.blocks]
y = [
    [tau[t] + shift[j] + rng.gauss(0.0, 1.0) for t in block]
    for j, block in enumerate(design.blocks)
]
intra = analyze_ibd_intrablock(design.blocks, y, range(6))
combined = analyze_ibd_combined(design.blocks, y, treatments=range(6))
study = ibd_recovery_study(
    design.blocks,
    tau,
    sigma=1.0,
    block_sigma=1.0,
    contrast=[1, -1, 0, 0, 0, 0],
    replications=60,
    seed=5,
    treatments=range(6),
)

params.lambda1  # 4
params.lambda2  # 2
eff.within_group  # 0.888889
eff.between_groups  # 0.666667
eff.average  # 0.784314
plane.parameters.b  # 25
plane.efficiency.average  # 0.7
intra.effects[1] - intra.effects[0]  # -0.373126
intra.se_difference(0, 1)  # 0.949833
combined.block_variance_ratio  # 0.315159
combined.effects[1] - combined.effects[0]  # -0.363888
combined.se_difference(0, 1)  # 0.868886
study.theory_intra  # 0.4375
study.theory_known_ratio  # 0.40404
```

## 119. Steady-state delay and limits designed with an estimated autocorrelation

Section 105 gave the delay of a chart after `tau` in-control readings when the
readings are AR(1). Two questions were left. The first is the delay when the
change comes after a very long in-control run, which is the number a
long-running monitor needs. Given no signal so far, the pair of the chart
statistic and the last noise value follows the quasi-stationary law of the
in-control chain, the left Perron eigenvector of the Nystroem matrix of section
105, and the steady-state delay is the mean delay from that law
(`ewma_steady_delay_ar1`, `cusum_steady_delay_ar1`, and the versions for a chart of
prediction errors, `ewma_residual_steady_delay` and `cusum_residual_steady_delay`).
For the design below it agrees with the delay after five in-control
readings to within 0.002 readings; the residual chart at `phi = 0` gives the steady-state delay
of independent readings, a number the library did not offer before.

The second question is that `phi` is not known. A limit designed with a
`phi_hat` from a Phase I record of `n` readings gives an in-control run length
`A(phi_hat)` that is a random number: the sample lag-one autocorrelation is
taken as normal with variance `(1 - phi^2) / n` (`lag_one_estimate_law`), and
`ewma_estimated_phi_study` and `cusum_estimated_phi_study` average the run length
obtained at the true `phi` over that law by Gauss-Hermite quadrature. The mean
exceeds the target and the spread is wide; the estimator of a short record is
biased downward, and the bias is an argument of the law, not computed.
`ewma_limit_correction` and `cusum_limit_correction` return the constant added to
the designed limit so that the mean run length, or the mean false-alarm rate,
equals the target; it depends on a planning `phi` and on `n`, and it does not
guarantee one chart.

```python
from uncertis.measurement import (
    ewma_delay_ar1,
    ewma_estimated_phi_study,
    ewma_limit_correction,
    ewma_limit_for_arl_ar1,
    ewma_residual_steady_delay,
    ewma_steady_delay_ar1,
    lag_one_estimate_law,
)

grid = {"n_states": 10, "n_z": 8, "quad": 24, "z_span": 4.0}
steady = ewma_steady_delay_ar1(0.2, 2.0, phi=0.5, shift=1.0, n_states=16, n_z=14)
after_five = ewma_delay_ar1(
    0.2, 2.0, phi=0.5, shift=1.0, change_time=5, n_states=16, n_z=14
)
independent = ewma_residual_steady_delay(0.2, 2.0, phi=0.0, shift=1.0)
residual = ewma_residual_steady_delay(0.2, 2.0, phi=0.5, shift=1.0)
law = lag_one_estimate_law(0.4, 100)
width_independent = ewma_limit_for_arl_ar1(0.2, 100.0, phi=0.0, **grid)
width_design = ewma_limit_for_arl_ar1(0.2, 100.0, phi=0.4, **grid)
study = ewma_estimated_phi_study(0.2, target_arl=100.0, phi=0.4, n_readings=100, **grid)
shift = ewma_limit_correction(
    0.2, target_arl=100.0, phi=0.4, n_readings=100, n_law=5, **grid
)

steady  # 6.02717
after_five  # 6.02581
independent  # 5.33830
residual  # 9.66130
law  # (0.4, 0.0916515)
width_independent  # 2.36054
width_design  # 3.10531
study.mean_arl  # 108.487
study.std_arl  # 40.6465
study.quantile_arls[0]  # 61.6597
study.quantile_arls[2]  # 183.451
study.mean_rate  # 0.0103084
shift  # -0.0492142
```

The equations are recorded as [EQ-MEAS-QC-060] to [EQ-MEAS-QC-063].

## 120. Conformity of a bivariate measurand with an elliptical or polygonal region

A tolerance on a point in the plane is often not a box: a positional tolerance
is a circle or an ellipse about the nominal point, and a bound on a sum or a
difference of two quantities cuts a polygon. With a normal process
`q ~ N(mu, Sigma_q)` and a reading `y = q + e`, `e ~ N(0, Sigma_e)`, the item
conforms when `q` is in a region `T` and is accepted when `y` is in a region
`A`; `ConvexPolygon` and `Ellipse` describe such regions, and
`region_probability` gives the probability that a bivariate normal vector is in
one, as a one-dimensional integral over the first coordinate of the marginal
density times the conditional probability of the section of the region (for an
ellipse after the substitution `x = c + a sin(theta)`). For a rectangle every
result equals the box code of section 107 to rounding.

`region_specific_risk` gives, for one reading, the posterior of the true value,
the probability that it is in `T` and the specific risks of accepting
(`1 - P(q in T | y)`) and of rejecting (`P(q in T | y)`). `region_global_risks`
gives the global consumer's and producer's risks of the rule "accept when the
reading is in `A`": `P(accept and conform)` is the integral over `A` of the
density of the reading times the specific conformance probability, so the cost
grows with the area of `A` in standard deviations and falls with the
posterior spread.

`guard_banded_region` shrinks `T` about its centre (centroid for a polygon) by
one factor until the largest specific consumer's risk on the boundary of the
shrunk region equals a target. The block below uses an ellipse tolerance with
semi-axes 1.0 and 0.6 tilted by 0.4 radians, a correlated process and error,
and a target of 0.01 for the specific consumer's risk. Without a guard band the
global consumer's risk is 1.36 % and the producer's 2.72 %; with the band
(scale 0.7645) the consumer's risk falls to 0.027 % and the producer's rises
to 17.2 %.

```python
from uncertis.engineering.risk import (
    ConvexPolygon,
    Ellipse,
    guard_banded_region,
    region_global_risks,
    region_probability,
    region_specific_risk,
)

mean = (0.1, 0.05)
process = ((0.16, 0.03), (0.03, 0.09))
error = ((0.01, 0.002), (0.002, 0.0064))
tolerance = Ellipse((0.0, 0.0), 1.0, 0.6, 0.4)
window = ConvexPolygon(((-0.9, -0.5), (0.8, -0.6), (1.0, 0.3), (0.0, 0.7)))
region_probability(tolerance, mean, process)  # 0.91612
region_probability(window, mean, process)  # 0.843635
reading = region_specific_risk(
    (0.8, 0.3), tolerance, error, prior_mean=mean, prior_covariance=process
)
reading.conform_probability  # 0.962703
reading.consumer_risk  # 0.0372966
plain = region_global_risks(tolerance, tolerance, mean, process, error)
plain.consumer_risk  # 0.0135577
plain.producer_risk  # 0.0272127
band = guard_banded_region(tolerance, mean, process, error, 0.01)
band.scale  # 0.764543
band.boundary_risk  # 0.01
banded = region_global_risks(tolerance, band.region, mean, process, error)
banded.consumer_risk  # 0.00027477
banded.producer_risk  # 0.172278
banded.conditional_consumer_risk  # 0.000369257
```

The region probability, the specific and global risks and the guard band
are recorded as [EQ-MEAS-CONF-050] to [EQ-MEAS-CONF-053].

## 121. A Brownian drift read with noise and replacement at an age

The Brownian model of the error of an instrument read without noise
(`fit_brownian_drift`) overstates the diffusion when the calibration readings
carry noise: the increments of noisy readings are negatively correlated and
their variance contains `2 r`. `fit_noisy_brownian` fits the drift `mu`, the
variance rate `sigma^2` and the noise variance `r` by maximum likelihood from
the innovations of a Kalman filter started at the first reading of every
history. Given the ratio `r / sigma^2` the drift is a weighted least-squares
solution and `sigma^2` a weighted mean square, so only the ratio is searched.
With `noise_variance=0.0` the result is the noise-free fit. The ratio is weakly
identified by a few increments: a zero estimate of `r` is reported as
`boundary == "noise_zero"` and equals the noise-free fit, and data without a
random-walk component are labelled `"search_limit"`. The fit also returns the
filtered state (mean and variance of the error at the last reading of every
history), and `filtered_stay_probability` averages the two-barrier stay
probability of `brownian_stay_probability` over that state, counting the part
of the state that is already outside the limits as zero.

When an instrument is adjusted at an age `T` or when it is found out of
tolerance, whichever comes first, the adjustments are renewal points and the
long-run cost per unit time is the expected cost of a cycle over its expected
length (a classical renewal-reward result, checked here by simulation).
`AgeReplacementCosts` holds the replacement cost, the extra cost of a failure,
the downtimes after a preventive and a failure replacement and a downtime cost
rate; `age_replacement_cost_rate` evaluates the rate for a Weibull time to
out-of-tolerance and `optimal_replacement_age` finds the age that minimizes
it, or reports run to failure (`finite_minimum` false and an infinite age) when
no finite age is better, as for a non-increasing hazard or without a failure
cost. The age is a recommendation for a person to review.

```python
from uncertis.measurement import (
    AgeReplacementCosts,
    DriftHistory,
    age_replacement_cost_rate,
    filtered_stay_probability,
    fit_brownian_drift,
    fit_noisy_brownian,
    optimal_replacement_age,
    simulate_age_replacement,
)

histories = [
    DriftHistory(
        (0.0, 0.4, 1.1, 1.5, 2.4, 3.0, 3.6, 4.1, 4.9),
        (0.235, -0.271, -0.333, -0.284, -0.926, -0.746, -1.453, -1.013, -0.697),
    ),
    DriftHistory((0.0, 0.9, 2.0, 2.6), (0.01, 0.005, 0.115, 0.566)),
    DriftHistory(
        (0.0, 0.5, 1.0, 1.7, 2.2, 3.1, 3.5, 4.4),
        (-0.039, -0.14, 0.373, 0.27, 0.514, 0.833, 1.281, 1.385),
    ),
    DriftHistory(
        (0.0, 0.6, 1.3, 2.1, 2.5, 3.3),
        (0.039, -0.454, -0.343, -0.105, -0.101, -0.152),
    ),
]
free = fit_brownian_drift(histories)
fit = fit_noisy_brownian(histories)
free.sigma2  # 0.20065
fit.sigma2  # 0.124831
fit.noise_variance  # 0.0217663
fit.drift  # 0.0636099
state = fit.states[2]
state.mean  # 1.362
state.variance  # 0.0186212
filtered_stay_probability(
    1.0, fit.drift, fit.sigma, -2.0, 2.0, state.mean, state.variance
)  # 0.880074
filtered_stay_probability(
    1.0, free.drift, free.sigma, -2.0, 2.0, 1.385, 0.0
)  # 0.799211
costs = AgeReplacementCosts(2.0, 10.0, 0.2, 0.8, 1.5)
best = optimal_replacement_age(5.0, 3.0, costs)
best.age  # 2.33596
best.cost_rate  # 1.32348
best.run_to_failure_rate  # 2.50717
age_replacement_cost_rate(3.0, 5.0, 3.0, costs)  # 1.39614
simulate_age_replacement(
    best.age, 5.0, 3.0, costs, n_cycles=100000, seed=3
).cost_rate  # 1.3287
```

The noisy Brownian likelihood and fit, the averaged stay probability and
the age-replacement cost rate are recorded as [EQ-MEAS-TRC-040] to
[EQ-MEAS-TRC-044].

## 122. Information about the dynamics and noise of a state-space model

The stacked information of an initial state or an offset treats the transition
and the noise covariances as known. When the unknowns are in the dynamics
themselves (a decay factor in `F`, a process variance in `Q`, a noise
variance in `R`), the readings are not linear in them and the information has
a trace term as well as a mean term. `StateSpaceParameterModel` holds `F`,
`Q` and `R` as functions of the parameter vector, with a known observation
matrix `H` and a known Gaussian prior on the first state, and
`information(theta, steps, observed)` returns the exact Gaussian information
`I_ij = sum_t E[dnu_i' S^-1 dnu_j] + 1/2 tr(S^-1 dS_i S^-1 dS_j)` over the
steps that have a reading. It differentiates the Kalman covariance recursion
and propagates the second moment of the derivative of the filter mean, so it
never forms the stacked covariance of all readings; the result equals the
dense Gaussian information of the stacked readings to rounding error. A step
without a reading only predicts, so the same call scores any set of reading
times.

`score` and `log_likelihood` give the gradient and the value of the
likelihood of one record; at the true parameter the score has mean zero and
covariance equal to the information. `rank_state_space_designs` then orders
candidate reading schedules (from `sampling_schedules`), or candidate sensors
each with its own `H`, by the D criterion (larger `ln det I`) or the A
criterion (smaller `tr(I^-1)`). The information is local: it is evaluated at
one parameter value, and the two criteria can choose different schedules.

```python
from uncertis.inverse.filtering import (
    StateSpaceDesign,
    StateSpaceParameterModel,
    rank_state_space_designs,
    sampling_schedules,
)

model = StateSpaceParameterModel(
    lambda t: ((t[0],),),
    lambda t: ((t[1],),),
    lambda t: ((t[2],),),
    ((1.0,),),
    (0.5,),
    ((1.0,),),
    3,
)
theta = (0.8, 0.5, 0.3)
info = model.information(theta, 6, (1, 2, 4, 5))
info[0][0]  # 8.74789
info[1][2]  # 2.24325
record = model.simulate(theta, 6, (1, 2, 4, 5), seed=3)
record[2]  # None
score = model.score(theta, record)
score[0]  # -0.806283
candidates = {
    "-".join(map(str, s)): StateSpaceDesign(model, s) for s in sampling_schedules(6, 3)
}
by_d = rank_state_space_designs(candidates, theta, 6, criterion="D")
by_a = rank_state_space_designs(candidates, theta, 6, criterion="A")
by_d[0].name  # '4-5-6'
by_d[0].d_value  # 2.01407
by_a[0].name  # '1-5-6'
by_a[0].a_value  # 5.38913
len(candidates)  # 20
```

The differentiated recursion, the information, the score and the design
ranking are recorded as [EQ-MEAS-DES-060] to [EQ-MEAS-DES-064].

## 123. Rotations with uncertain angles beyond first order, and chains of uncertain links

The first-order covariance of a rotated vector, `[y]x S [y]x^T`, treats the
angle error as small enough that the rotation is linear in it. It leaves the
mean at the nominal vector and gives no measure of its own error.
`rotate_with_attitude_uncertainty_second_order` keeps the next terms of the
expansion `exp([t]x) y = y + t x y + (1/2) t x (t x y) + (1/6) t x (t x (t x y))`
for a Gaussian error `t` with covariance `S`: the mean moves to
`y + (S - tr(S) I) y / 2` [EQ-MEAS-TIME-050], so the rotated vector is
shorter on average, and the covariance gains the terms of degree four in
the angles, from the Gaussian fourth moments, as the quadratic term's
covariance and the cross covariance of the linear and the cubic term
[EQ-MEAS-TIME-051]. The result is a `PropagatedPoint` that also carries the
first-order covariance, the nominal value, the mean shift and the covariance
correction with its relative size, so the error of the first-order result
is reported with every call. The angle may be expressed in the target or in
the source frame, with an optional covariance of the vector itself.

A frame link is a rotation followed by a translation, and both can be
uncertain. `UncertainLink` holds the nominal `FrameRotation`, the nominal
translation and the covariance of `(theta, tau)`; `propagate_through_links`
carries a point through a chain, with the link covariances independent or
with one joint covariance for correlated links [EQ-MEAS-TIME-052]. The
output is expanded as a polynomial of degree three in all errors and the
Gaussian moments are evaluated exactly [EQ-MEAS-TIME-053]; `order=1` returns
`J S J^T` and the nominal mean. A chain of one link equals the single
rotation. The order is counted in all small errors together, the mean to
degree two and the covariance to degree four, so the truncation error is of
degree six: the result is accurate for angle standard deviations up to about
0.2 rad and degrades beyond that, where a simulation or quadrature should be
used.

```python
from uncertis.measurement import (
    FramedVector,
    Quaternion,
    UncertainLink,
    propagate_through_links,
    rotate_with_attitude_uncertainty_second_order,
)

q = Quaternion.from_axis_angle((0.0, 0.0, 1.0), 0.5)
point = FramedVector((1.0, 0.0, 0.0), "sensor", "m")
angles = ((0.04, 0.0, 0.0), (0.0, 0.04, 0.0), (0.0, 0.0, 0.04))
one = rotate_with_attitude_uncertainty_second_order(q, point, angles, "body")
one.mean[0]  # 0.842479
one.mean_shift[0]  # -0.0351033
one.covariance[0][0]  # 0.00990521
one.first_order_covariance[0][0]  # 0.00919395
one.relative_covariance_correction  # 0.0633333
link_cov = tuple(
    tuple(angles[i][j] if i < 3 and j < 3 else 0.0 for j in range(6)) for i in range(6)
)
link = UncertainLink(q.to_frame_rotation("sensor", "body"), (0.0, 0.0, 0.0), link_cov)
chain = propagate_through_links(point, [link])
chain.mean[1]  # 0.460249
chain.covariance[0][0]  # 0.00990521
chain.order  # 2
```

## 124. A gain matrix for several channels and a smooth deviation from the calibration line

A multichannel instrument whose channels each respond to several quantities is
`y = G x + b + e` with a gain matrix `G`, offsets `b` and error covariance
`Sigma_e`. `matrix_gain_fit` estimates `G` and `b` from reference vectors and
readings by least squares, with `cov(vec [G b]) = Sigma_e kron (X'X)^-1`
[EQ-MEAS-CAL-060]; `Sigma_e` is stated or estimated from the residuals.
`matrix_gain_inverse_prediction` then recovers an unknown `x` from a new reading
by weighted least squares and returns a covariance that includes the uncertainty
of `G` and `b` and of the reading, through the Jacobian of `(G'WG)^-1 G'W (y0 - b)`
[EQ-MEAS-CAL-061]. With as many channels as quantities the weights drop out; with
more channels the residual of the reading enters the Jacobian. The ellipsoid
`(x - x_hat)' C^-1 (x - x_hat) <= c` is a joint region whose coverage
`matrix_gain_coverage_study` simulates [EQ-MEAS-CAL-062]; for one channel the
result equals the scalar calibration [EQ-MEAS-CAL-063]. The inversion is first
order: it is low when the relative uncertainty of `G` is not small.

When the straight line is only an approximation, `functional_calibration_posterior`
adds a Gaussian-process deviation with a squared-exponential covariance of
known variance and length scale and integrates it out [EQ-MEAS-CAL-064]. The
posterior of the curve has mean `h' beta + k' Sigma^-1 (z - H beta)` and
a variance with an extra term for the line coefficients, and the inverse
prediction solves the posterior mean curve for the new indication with
`u^2 = (var f + u_z^2) / m'^2` [EQ-MEAS-CAL-065]. A zero deviation variance gives
the Bayesian line with known error scale and the scalar result
[EQ-MEAS-CAL-066]. The deviation scales are inputs here (section 138 estimates them), and the
uncertainty of the inverse prediction grows with the variance of the deviation
(0.188 for the line, 0.226 for the curve below).

```python
from math import sin

from uncertis.measurement import (
    functional_calibration_posterior,
    matrix_gain_fit,
    matrix_gain_inverse_prediction,
)

x = [
    (-1.0, -2.0),
    (0.0, 1.0),
    (1.0, -1.0),
    (2.0, 0.0),
    (-0.5, 2.0),
    (1.5, 1.5),
    (0.5, -2.0),
    (-1.5, 0.5),
]
g = ((2.0, 0.5), (-0.4, 1.5), (0.7, 0.9))
b = (0.3, -0.2, 0.1)
bump = (
    (0.05, -0.03, 0.02),
    (-0.04, 0.06, -0.02),
    (0.03, 0.01, -0.05),
    (-0.02, -0.04, 0.04),
    (0.06, 0.02, -0.03),
    (-0.05, 0.03, 0.01),
    (0.02, -0.06, 0.05),
    (0.04, 0.05, -0.04),
)
y = [
    tuple(sum(g[j][k] * xi[k] for k in range(2)) + b[j] + bump[i][j] for j in range(3))
    for i, xi in enumerate(x)
]
fit = matrix_gain_fit(x, y)
fit.gain[0][0]  # 1.97777
fit.offset[1]  # -0.191893
fit.covariance[0][0]  # 0.000115036
reading_cov = ((0.01, 0.0, 0.0), (0.0, 0.01, 0.0), (0.0, 0.0, 0.01))
inv = matrix_gain_inverse_prediction(fit, (1.1, 0.4, 1.3), reading_cov)
inv.x[0]  # 0.342623
inv.u_x[0]  # 0.0487843
inv.u_x[1]  # 0.056656
inv.region_radius_squared(0.95)  # 11.5723
xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
zs = [1.0 + 1.5 * t + 0.6 * sin(0.9 * t) + 0.05 * (-1) ** i for i, t in enumerate(xs)]
line = functional_calibration_posterior(xs, zs, 0.2, 0.0, 1.8)
curved = functional_calibration_posterior(xs, zs, 0.2, 0.5, 1.8)
line.inverse_prediction(7.5, 0.25).u  # 0.187636
curved.inverse_prediction(7.5, 0.25).u  # 0.225519
curved.inverse_prediction(7.5, 0.25).x  # 4.65668
curved.variance(3.5)  # 0.0197971
```

## 125. Split-plot optimal design and the aberration of nonregular designs

A split-plot experiment keeps the hard-to-change factors fixed within a whole
plot and varies the easy-to-change factors from run to run, so the runs of one
whole plot share a random effect. With the variance ratio
`eta = sigma_w^2 / sigma^2` of whole plots to runs taken as known, the
information of the model coefficients is `X' V^-1 X` with
`V = I + eta Z Z'`; the inverse of `V` is block diagonal and
`split_plot_information` evaluates `X'X - sum_j eta / (1 + k_j eta) s_j s_j'`
from the column sums `s_j` of each whole plot, without forming an `n x n`
matrix [EQ-MEAS-DOE-080]. The D criterion is its log-determinant. It never
increases with `eta`, and at `eta = 0` it is the criterion of a completely
randomized design [EQ-MEAS-DOE-081]. `split_plot_coordinate_exchange` searches
a design by changing one hard setting of a whole plot or one easy setting of a
run at a time over candidate levels, from several random starts
[EQ-MEAS-DOE-082]. It is a local search: on the small cases enumerated in the
tests every design on the grid was compared and the exchange reached the
optimum, but a start can end singular when there are few runs, and no proof of
optimality is given for larger layouts. The optimum depends on `eta`, so the
ratio must come from earlier data or a stated range.

For two-level designs that are not regular fractions, the J-characteristic
`J_S` of a set of columns is the sum over runs of the product of those
columns, `j_characteristic`. The generalized word-length pattern
`A_s = sum_{|S| = s} (J_S / n)^2` replaces the count of defining words, the
generalized resolution is `r + 1 - max |J_S| / n` at the smallest length `r`
with a nonzero `J_S`, and a design has less aberration when its pattern is
lexicographically smaller [EQ-MEAS-DOE-083], [EQ-MEAS-DOE-084]. For a regular
fraction the pattern is the ordinary word-length vector. The 12-run
Plackett-Burman design has generalized resolution 11/3, strength 2, and every
triple of columns has `|J| = 4`, which is the `+-1/3` correlation of an
interaction with a third main effect. `projection_aberration_ranking` ranks
the projections onto some columns; all 330 projections onto four columns have
the same pattern, while those onto five columns fall into two classes
[EQ-MEAS-DOE-085].

```python
from uncertis.measurement.design import (
    generalized_word_length_pattern,
    projection_aberration_ranking,
    split_plot_coordinate_exchange,
    split_plot_d_criterion,
    split_plot_information,
)
from uncertis.measurement.design.factorial.two_level import plackett_burman_12

pb = plackett_burman_12()
gwlp = generalized_word_length_pattern(pb)
best4 = projection_aberration_ranking(pb, 4)[0]

found = split_plot_coordinate_exchange([2, 2, 2], 1, 1, 0.5, starts=12, seed=20261203)
pooled = split_plot_coordinate_exchange([2, 2, 2], 1, 1, 0.0, starts=12, seed=11)
info = split_plot_information(found.plots, 0.5)
crd = split_plot_d_criterion(found.plots, 0.0)
at_two = split_plot_d_criterion(found.plots, 2.0)

gwlp.resolution  # 3.66667
gwlp.strength  # 2
gwlp.pattern[2]  # 18.3333
best4.pattern.pattern  # (0.0, 0.0, 0.444444, 0.111111)
found.log_det  # 5.54518
pooled.log_det  # 6.93147
info[0][0]  # 3.0
crd  # 6.93147
at_two  # 3.71260
```

## 126. Adaptive multitaper weights and the effect of a timing error on a fitted calibration

The multitaper density of an earlier section averages the eigenspectra of the Slepian tapers with fixed weights. The higher tapers leak, so where the spectrum sits far below the level of the rest of the record their eigenspectra are biased upward. `adaptive_combine` and `adaptive_multitaper_psd` let the weights follow the local level: `d_k^2 = lambda_k S^2 / (lambda_k S + (1 - lambda_k) sigma^2)^2`, the estimate is `S = sum d_k^2 y_k / sum d_k^2`, and the two are iterated to a fixed point, with effective degrees of freedom `2 (sum d^2)^2 / sum d^4` [EQ-MEAS-SIG-090], [EQ-MEAS-SIG-091]. These are the classical formulas, stated here and not read from the paper. For white noise the weights are the eigenvalues exactly, so the converged estimate is the eigenvalue-weighted average. The estimate is a data-dependent average and is not unbiased, and it does not repair the resolution bias at a narrow peak. `eigenspectrum_expectation`, `ar_autocovariance` and `ar_spectrum` give the exact expected eigenspectra of an autoregression [EQ-MEAS-SIG-092], so the fixed point of the population can be compared with the true spectrum without simulation; for an AR(2) with a spectral range of 4e4 the adaptive estimate is 1.5 % above the true spectrum at bin 48 of 128 where the eigenvalue-weighted average is 52 % above it.

A timing error moves the parameters of a fit through the linear map `theta = L y`. `sine_fit_timing_effect` carries the bias and covariance of the samples of [EQ-MEAS-SIG-082] to the coefficients, amplitudes and phases of a sine fit with known frequencies [EQ-MEAS-SIG-093]. A delay common to all samples leaves the amplitude unchanged and moves the phase by `omega d` (standard deviation `omega s`), with no bias; independent jitter attenuates the amplitude by about `exp(-omega^2 s^2 / 2)` and adds a variance. `dynamic_calibration_timing_effect` then reads gain, phase and the parameters of `g / (1 + j omega tau)` from an input and an output record and gives their covariance and, at order two, their bias for a delay or jitter in either record [EQ-MEAS-SIG-094]. The delta method fails when the phase approaches `-pi / 2`, because `tan` is steep there, so check `omega tau` before using the covariance.

```python
import math
from uncertis.measurement import (
    Sinusoid,
    adaptive_combine,
    ar_autocovariance,
    ar_spectrum,
    dynamic_calibration_timing_effect,
    eigenspectrum_expectation,
    sine_fit_timing_effect,
    slepian_tapers,
)

basis = slepian_tapers(128, 4.0)
gamma = ar_autocovariance((1.8, -0.95), 1.0, 128)
freq = 48 / 128
truth = ar_spectrum((1.8, -0.95), 1.0, freq)
y = [eigenspectrum_expectation(gamma, v, freq) for v in basis.tapers]
adaptive = adaptive_combine(y, basis.eigenvalues, gamma[0])
fixed = sum(a * b for a, b in zip(basis.eigenvalues, y, strict=True)) / sum(
    basis.eigenvalues
)
adaptive.estimate / truth  # 1.01504
fixed / truth  # 1.52186
adaptive.dof  # 9.66781
adaptive.iterations  # 6
times = [0.01 * n for n in range(40)]
omega = 2 * math.pi * 4 / 0.4
tone = Sinusoid(1.0, omega, 0.3)
delay = sine_fit_timing_effect(times, [tone], 2e-3, correlation="common")
delay.covariance_polar[1][1] ** 0.5  # 0.125664
jitter = sine_fit_timing_effect(times, [tone], 2e-3, correlation="independent", order=2)
jitter.bias_polar[0]  # -0.0075996
effect = dynamic_calibration_timing_effect(times, [omega], 2.0, 0.01, sd_output=1e-3)
effect.standard_deviation[1]  # 0.0628319
effect.standard_deviation[2]  # 0.0789568
effect.standard_deviation[3]  # 0.00139478
```

## 127. Which directions the data inform, and a fast sensor with a drifting bias

A linear-Gaussian problem `y = G x + e` with a prior `x ~ N(m_0, Gamma)` has the
posterior covariance `(G' Sigma^-1 G + Gamma^-1)^-1`. The directions in which the
data add to the prior are those of the generalized eigenproblem
`H v = lambda Gamma^-1 v` of the data-misfit Hessian `H` against the prior, and
`likelihood_informed_subspace_linear` solves it through the symmetric
eigenproblem of the prior-preconditioned Hessian (a Jacobi eigensolver in pure
Python, at most 200 parameters) [EQ-MEAS-FUS-070]. An eigenvalue `lambda_i`
multiplies the prior precision along `v_i` by `1 + lambda_i`, and the posterior
covariance is the prior covariance minus
`lambda_i / (1 + lambda_i) v_i v_i'` summed over the directions, so keeping the
`r` leading directions gives a low-rank covariance that equals the full one when
all `n` are kept (to 4.4e-16 against a direct inverse in the example).
`truncation_error(r)` gives the size of what is dropped from the discarded
eigenvalues alone: the trace, the largest relative eigenvalue and the
Foerstner-Moonen distance [EQ-MEAS-FUS-071], and `rank_for_forstner` picks the
smallest rank under a tolerance. `averaging_kernel` is `I - Gamma_r Gamma^-1`:
row `j` shows how the posterior mean of parameter `j` responds to the true
parameter vector and its diagonal entry is the resolution of the parameter
[EQ-MEAS-FUS-072]. The example has a 3 x 4 forward map, so the fourth
eigenvalue is a rounding zero (the null direction), and two directions are
enough for a Foerstner distance under 0.01. This is the linear case in the
layer of `measurement`; for a nonlinear map use the averaged Gauss-Newton
subspace of `inverse`. The mean computed with a truncated covariance is the
optimal low-rank update of the prior covariance applied to the data term
(section 200); it is not the best rank-`r` map, which `posterior_mean_low_rank`
gives.

The second scenario is a fast sensor `y = x + b + e` whose bias `b` drifts as a
random walk, read together with a reference `z = x + r` that is read every few
fast ticks. The sensor alone cannot separate the quantity from its bias; with the
bias in the state, `BiasDriftModel.fuse` is the Kalman filter and smoother of
`async_fusion` on `(x, b)`, equal to the dense Gaussian conditioning of all states
on all readings to 1e-10 [EQ-MEAS-FUS-073]. The reference is what limits the
bias variance (0.0114 at the last tick with a reference every ten ticks, 0.220
without it, in the tests), and `ignoring_drift()` is the same model with a
constant bias: it is overconfident (below, a variance of 0.0018 against 0.0122)
and over 300 seeded records its 95 % interval for the final bias covers in 0.313
against 0.963 for the model with the drift.

```python
from uncertis.measurement import (
    BiasDriftModel,
    likelihood_informed_subspace_linear,
)

forward = ((1.0, 0.5, 0.2, 0.1), (0.0, 1.0, 0.4, 0.3), (0.2, 0.1, 0.05, 0.02))
noise = ((0.04, 0.01, 0.0), (0.01, 0.09, 0.0), (0.0, 0.0, 0.0625))
prior = tuple(
    tuple(0.8 ** abs(i - j) * (1.5 if i == j == 2 else 1.0) for j in range(4))
    for i in range(4)
)
lis = likelihood_informed_subspace_linear(forward, noise, prior)
lis.eigenvalues[0]  # 83.5431
lis.eigenvalues[1]  # 3.88362
lis.eigenvalues[2]  # 0.000623205
lis.truncation_error(1).forstner  # 1.58589
lis.truncation_error(2).trace  # 0.00028538
lis.rank_for_forstner(0.01)  # 2
lis.resolution()[0]  # 0.869034
lis.resolution(1)[0]  # 0.426053
lis.posterior_covariance()[0][0]  # 0.0414586

model = BiasDriftModel(0.0004, 0.004, 0.04, 0.0025, 0.0, 1.0, 0.0, 0.25)
record = model.simulate(40, 1.0, 10, 17)
readings = (
    record.fast_times,
    record.fast_values,
    record.reference_times,
    record.reference_values,
)
fused = model.fuse(*readings)
naive = model.ignoring_drift().fuse(*readings)
record.true_bias[-1]  # 0.12682
fused.filtered_bias_mean[-1]  # 0.159425
fused.filtered_bias_variance[-1]  # 0.0122123
naive.filtered_bias_mean[-1]  # 0.120499
naive.filtered_bias_variance[-1]  # 0.00175825
fused.log_likelihood  # -4.09344
naive.log_likelihood  # -6.06642
```

## 128. A confidence interval for a ratio of proportions and a band for the mean of curves

The score test of a ratio of two proportions can be inverted: the interval for
`p1 / p2` is the set of ratios that the two-sided score test does not reject,
with the constrained maximum-likelihood estimates at each hypothesized ratio
[EQ-MEAS-INT-070]. `ratio_score_interval(x1, n1, x2, n2)` finds the two ends
by bracketing and bisection and returns the statistic at both ends, which
equals plus and minus the critical value. Zero counts are closed forms, named
in `notes`: no responders in the first group gives a lower end of 0, none in
the second an infinite upper end, none in both `[0, inf)`. Swapping the groups
gives the reciprocal interval. `ratio_interval_coverage` enumerates every
table and returns the exact coverage over a grid of true proportions, with its
minimum and mean [EQ-MEAS-INT-071]; the interval is not conservative, and at
12 observations per group the grid minimum is 0.9275 against a mean of 0.9528.

For curves observed on a common grid, `simultaneous_mean_band(curves)` returns
`mean +- c * se` where `c` is the seeded simulated quantile of the largest
absolute studentized deviation over the grid [EQ-MEAS-INT-072]. The default
is a studentized wild bootstrap; `method="gaussian_max"` simulates the maximum
of a correlated normal vector with the sample correlation [EQ-MEAS-INT-073].
The pointwise and the Bonferroni constants are returned beside `c`: a band
that covers the whole curve is wider than the pointwise band, whose joint
coverage is only about 0.77 on eight grid points, and no wider than the
Bonferroni band in expectation.

```python
from uncertis.measurement import (
    ratio_interval_coverage,
    ratio_score_interval,
    simultaneous_mean_band,
)

iv = ratio_score_interval(10, 40, 5, 40)
iv.estimate  # 2
iv.lower  # 0.788557
iv.upper  # 5.21960
ratio_score_interval(0, 20, 5, 20).lower  # 0
ratio_score_interval(3, 20, 0, 20).upper  # inf
grid = [i / 20 for i in range(1, 20)]
cov = ratio_interval_coverage(12, 12, grid, grid)
cov.minimum  # 0.927508
cov.mean  # 0.952770
curves = [
    [0.2 * j + ((i * 7 + j * 13 + i * j * 3) % 11) / 10 for j in range(6)]
    for i in range(1, 31)
]
band = simultaneous_mean_band(curves, draws=500, seed=3)
band.mean[0]  # 0.510000
band.critical_value  # 2.73470
band.pointwise_value  # 2.04523
band.bonferroni_value  # 2.75639
band.upper[0] - band.lower[0]  # 0.318325
```

## 129. Covariates and several failure modes for interval-censored records

The interval-censored Weibull fit of section 104 gives one law to every instrument and one way of going out of tolerance. Two extensions keep the same records, a crossing in `(L, R]` between two checks. With covariates `z_i` (an operating temperature, a load, a site) `fit_covariate_weibull` fits an accelerated-failure-time model: the scale of instrument `i` is `eta_i = exp(mu + z_i' gamma)`, so a unit change of `z_j` multiplies every quantile of the time to out-of-tolerance by `exp(gamma_j)`, and the shape is common [EQ-MEAS-TRC-050]. The log-likelihood uses the terms of the common fit with `mu` replaced by `mu + z_i' gamma`, and the scores follow through the linear predictor. A coefficient can be held at a value with `fixed=`; with all of them at zero the fit is `fit_interval_weibull`, and the likelihood-ratio statistic of two fits tests the held effects. The intercept is the log scale at `z = 0`, so centre the covariates; collinear covariates give no covariance.

When an instrument can go out of tolerance in several ways (drift, a contaminated element, a damaged connector) and the check reports which, `ModeRecord` carries the mode with the interval, or `None` when it is not known. `fit_competing_weibull` fits independent latent Weibull times, one law per mode, from the cause-specific interval likelihood `P(L < T <= R, mode = m) = integral h_m S dt`, which has no closed form for different shapes and is integrated in log time [EQ-MEAS-TRC-051]. `mode_cumulative_incidence`, or `fit.cumulative_incidence(m, t)`, is the probability of having gone out of tolerance by mode `m` by time `t` in the presence of the others; the incidences add up to `1 - S(t)` [EQ-MEAS-TRC-052]. A mode that no record names has zero hazard in the fit (`eta = inf`, `beta = nan`), and with one mode left the fit is the common interval-censored fit.

```python
import math
import random

from uncertis.measurement import (
    IntervalOotRecord,
    ModeRecord,
    fit_competing_weibull,
    fit_covariate_weibull,
    fit_interval_weibull,
)

rng = random.Random(7)
checks = [0.5 * k for k in range(1, 7)]


def draw(eta, beta):
    return eta * (-math.log(1.0 - rng.random())) ** (1.0 / beta)


def bracket(t):
    low = 0.0
    for c in checks:
        if t <= c:
            return low, c
        low = c
    return low, math.inf


# covariate: centred operating temperature, scale eta = 2 exp(0.4 z)
z = [(rng.gauss(0.0, 1.0),) for _ in range(120)]
records = [
    IntervalOotRecord(*bracket(draw(2.0 * math.exp(0.4 * v[0]), 1.6))) for v in z
]
free = fit_covariate_weibull(records, z)
held = fit_covariate_weibull(records, z, fixed=[0.0])
common = fit_interval_weibull(records)
free.coefficients[0]  # 0.368512
free.standard_errors()[0]  # 0.0841669
free.beta  # 1.31177
2.0 * (free.loglik - held.loglik)  # 19.1622
held.loglik  # -226.8
common.loglik  # -226.8
free.survival(2.0, [1.0])  # 0.548525
free.survival(2.0, [-1.0])  # 0.206163

# two failure modes: wear-out (shape 1.8) and a sudden mode (shape 1.1)
modes = []
for _ in range(200):
    x = [draw(2.0, 1.8), draw(3.0, 1.1)]
    t = min(x)
    low, high = bracket(t)
    modes.append(ModeRecord(low, high, None if math.isinf(high) else x.index(t)))
fit = fit_competing_weibull(modes, 2)
fit.etas[0]  # 1.8578
fit.betas[0]  # 1.68797
fit.etas[1]  # 3.18229
fit.betas[1]  # 1.0638
fit.cumulative_incidence(0, 2.0)  # 0.496628
fit.cumulative_incidence(1, 2.0)  # 0.328325
1.0 - fit.survival(2.0)  # 0.824954
fit.cumulative_incidence(0, 2.0) + fit.cumulative_incidence(1, 2.0)  # 0.824954
```

## 130. Ordinal and reduced-precision dates, a clock that was stepped, and the error of an extrapolated time

A record may carry a date as the day of the year (`2024-366`, or `2024366`
without the separator) or with less precision than a day: `2024-02` for a
month, `2024` for a year, `20` for a century. `parse_ordinal_date` returns the
calendar date [EQ-MEAS-TIME-060]; `parse_reduced_date` returns a `DayInterval`,
the closed interval of days the text stands for, whose `days` counts both ends
(29 for `2024-02`, 36525 for the century `20` because the year 2000 is a leap
year) [EQ-MEAS-TIME-061]. `format_reduced_date` writes an interval back only
when it is exactly one month, one year or one century. The calendar rules are
classical and were not read from the standard; the library checks them against
`datetime` and `calendar` for every day of 1900 to 2100 and refuses what it
cannot place (`YYYYMM`, the century `00`, year 0, a day 366 in a common year).

A relative clock that was set at a known reading has a separate offset after
each step and the same rate: `fit_stepped_clock_model` fits one offset per
segment and a common rate (and drift, `degree=2`) by weighted or generalised
least squares [EQ-MEAS-TIME-062]. `step_size(j)` gives the size of the step
and its uncertainty from the covariance of the two neighbouring offsets, so
the correlation of the fit is respected. With no step epoch the fit is the
fit of `fit_clock_model`.

A fitted polynomial describes the clock on the span of the comparisons only.
Beyond the last comparison, at a distance `h`, a frequency that follows a random
walk of intensity `q` (the variance of the frequency change per second, in
1/s) adds the variance `q h^3 / 3` to the uncertainty of the parameters
[EQ-MEAS-TIME-063]. `to_absolute(stamp, frequency_walk=q)` returns the total and
its two parts. The intensity is given, not estimated: the comparisons of one
run cannot reveal how the frequency will wander after it.

```python
from datetime import date

from uncertis.core.timescales import TimeScale, TimeStamp
from uncertis.measurement import (
    fit_stepped_clock_model,
    format_ordinal_date,
    format_reduced_date,
    parse_ordinal_date,
    parse_reduced_date,
)

parse_ordinal_date("2024-366").isoformat()  # 2024-12-31
format_ordinal_date(date(2024, 3, 1), basic=True)  # 2024061
february = parse_reduced_date("2024-02")
february.days  # 29
parse_reduced_date("20").days  # 36525
format_reduced_date(february)  # 2024-02

readings = [
    0.0,
    6000.0,
    14000.0,
    22000.0,
    29000.0,
    36000.0,
    44000.0,
    52000.0,
    60000.0,
    70000.0,
    80000.0,
]
steps = (30000.0, 64000.0)
offsets = (0.35, 0.80, 0.52)
noise = [
    0.0011,
    -0.0007,
    0.0004,
    -0.0012,
    0.0009,
    0.0002,
    -0.0005,
    0.0008,
    -0.0010,
    0.0003,
    0.0006,
]
absolute = [
    r + offsets[sum(s <= r for s in steps)] + 3.0e-6 * (r - 40000.0) + e
    for r, e in zip(readings, noise, strict=True)
]
model = fit_stepped_clock_model(
    readings, absolute, steps, [0.001] * 11, degree=1, reference_reading=40000.0
)
model.parameters[0]  # 0.349715
model.step_size(1)[0]  # 0.450279
model.step_size(1)[1]  # 0.00130131
model.step_size(2)[0]  # -0.279022
model.degrees_of_freedom  # 7
inside = model.to_absolute(
    TimeStamp(50000.0, TimeScale.RELATIVE, "relative clock"), frequency_walk=1e-18
)
beyond = model.to_absolute(
    TimeStamp(110000.0, TimeScale.RELATIVE, "relative clock"), frequency_walk=1e-18
)
inside.standard_uncertainty  # 0.000504335
beyond.distance  # 30000
beyond.parameter_uncertainty  # 0.00135398
beyond.model_error  # 0.003
beyond.standard_uncertainty  # 0.00329139
```

Inside the span only the parameters count (0.50 ms); 30000 s beyond it the
parameters give 1.35 ms and the walk 3.00 ms, so the model error is the larger
part and an interval built from the parameters alone would be too narrow by a
factor of 2.4.

## 131. Non-normal readings and correlated input posteriors

The Bayesian evaluation of section 116 assumes normal readings and
independent inputs. Two relaxations are provided. `location_posterior` takes
readings `x_i = mu + sigma e_i` whose standardized error `e_i` follows a
Student `t` law with known degrees of freedom (`student_t_errors(nu)`) or a
Laplace law (`laplace_errors()`), with a known scale or one of the scale priors
of section 116 (here `sigma` is a scale parameter, not the standard deviation)
and a flat or normal prior of the location (`normal_location_prior(m, s)`)
[EQ-MEAS-GUM-070]. The marginal posterior of the location has no closed form;
it is a mixture over quadrature nodes of `log sigma`, tabulated on a grid and
read through `mean`, `standard_deviation`, `cdf`, `quantile`, the shortest
`interval` and `sample` [EQ-MEAS-GUM-071]. The marginal has a power tail, so a
small `n` with a scale prior that falls slowly gives no variance (`None`) and,
for `n + k - 1 <= 1`, no posterior. `rectangular_posterior` handles readings
uniform on `[mu - a, mu + a]` exactly: given `a` the location is uniform on
`c +- (a - R)` with `c` the midrange and `R` the half-range, and with a
log-uniform prior on an unknown `a` the density is
`(R + |mu - c|)^-n` up to a constant [EQ-MEAS-GUM-072]. As the degrees of
freedom grow the `t` posterior tends to the normal-readings posterior with the
same scale prior, here with a difference of about `0.014 / nu` in the standard
deviation [EQ-MEAS-GUM-073].

Inputs that share a calibration are correlated. `gaussian_joint_posterior`
takes the means with a covariance, or with standard uncertainties and a
correlation matrix; `straight_line_posterior` gives the joint posterior of the
intercept and slope of a straight-line fit [EQ-MEAS-GUM-076], and
`joint_posterior_from_samples` the Gaussian that matches joint draws.
`propagate_correlated_quadrature` propagates it through a model of one to
three inputs by a tensor Gauss-Hermite rule on `x = m + L z` and returns the
mean, standard deviation and skewness [EQ-MEAS-GUM-074];
`propagate_correlated_sampling` and `propagate_joint_samples` return a sampled
summary with batch standard errors [EQ-MEAS-GUM-075]. With zero correlation
the quadrature is the independent product rule, and for a linear model it is
the law of propagation with correlation. The example inverts a calibration
line: ignoring the correlation of the intercept and the slope (-0.899) triples
the uncertainty of the abscissa read from an ordinate of 9.

```python
from uncertis.uq import (
    gaussian_joint_posterior,
    laplace_errors,
    location_posterior,
    log_uniform_prior,
    propagate_correlated_quadrature,
    propagate_correlated_sampling,
    rectangular_posterior,
    straight_line_posterior,
    student_t_errors,
)

readings = [10.2, 9.8, 10.5, 9.9, 10.1, 10.4, 9.7, 10.0]
heavy = location_posterior(readings, student_t_errors(4.0), log_uniform_prior())
laplace = location_posterior(readings, laplace_errors(), log_uniform_prior())
box = rectangular_posterior(readings, log_uniform_prior())
line = straight_line_posterior(
    [1, 2, 3, 4, 5, 6], [2.1, 3.9, 6.2, 7.8, 10.1, 12.3], 0.25
)
inverse = lambda a, b: (9.0 - a) / b
shared = propagate_correlated_quadrature(inverse, line)
drawn = propagate_correlated_sampling(inverse, line, 20000, 3)
alone = gaussian_joint_posterior(line.means, uncertainties=line.standard_uncertainties)
split = propagate_correlated_quadrature(inverse, alone)

heavy.mean  # 10.0628
heavy.standard_deviation  # 0.120735
heavy.interval(0.95)[0]  # 9.82629
heavy.interval(0.95)[1]  # 10.3046
laplace.standard_deviation  # 0.1213
laplace.interval(0.95)[0]  # 9.80788
laplace.interval(0.95)[1]  # 10.2921
box.standard_deviation  # 0.10328
box.interval(0.95)[0]  # 9.88635
box.interval(0.95)[1]  # 10.3137
line.correlation[0][1]  # -0.898717
shared.mean  # 4.4512
shared.standard_deviation  # 0.0575202
drawn.mean  # 4.45071
drawn.standard_deviation  # 0.0580167
split.standard_deviation  # 0.174169
```

## 132. An estimated within-group correlation and intervals for the destructive layout with operators

Section 100 took the correlation of laboratories that share a reference as known. `fit_group_correlation_consensus` estimates it. With `x ~ N(mu 1, tau^2 C(rho) + diag(u^2))`, where `C` has entry `rho` for two laboratories of one group, the restricted likelihood of the contrasts of `x` is written block by block with the Sherman-Morrison identity, so that no matrix is formed [EQ-MEAS-MSA-050]. It is maximized over `tau^2 >= 0` and `rho` between `-1/(m - 1)` (`m` the largest group) and 1; either parameter can be fixed. The consensus value, its standard uncertainty and its weights are those of `correlated_consensus` at the estimated pair [EQ-MEAS-MSA-051], so with `rho = 0` the fit is the REML consensus. The standard uncertainty is conditional on the pair: with only a few groups the estimates of `tau^2` and `rho` are poor and the interval is too short (0.83 coverage of a nominal 0.95 for five groups in the seeded study of the registry), and `lr_independent`, twice the log-likelihood gain over `rho = 0`, is a statistic whose null law is not chi-square. When `tau^2` is estimated as 0 the correlation is undetermined and `rho` is `nan`.

For the destructive layout of section 117 (operators reading different parts of each batch) the moment estimators of the operator, batch and interaction components are differences of mean squares. `destructive_operator_intervals` gives Satterthwaite intervals for them, for the within component (exactly the chi-square interval of one mean square), for the variance of a reading and for the non-batch sum, and modified large-sample intervals for the sums, whose coefficients are all non-negative [EQ-MEAS-MSA-052]. For a difference the Satterthwaite interval is approximate, and when the estimate is not positive only `[0, U]` is given, `U` bounding the positive part. A component that is truly zero is covered only when its estimate is not positive, and the Satterthwaite interval of the non-batch sum covers 0.88 of seeded studies, so the modified large-sample interval is the one to use for it [EQ-MEAS-MSA-053].

```python
import random

from uncertis.measurement import (
    correlated_consensus,
    destructive_operator_intervals,
    destructive_operator_study,
    fit_group_correlation_consensus,
)

x = [10.1, 10.3, 9.8, 10.9, 11.0, 10.7, 10.2, 10.4]
u = [0.1, 0.15, 0.12, 0.2, 0.1, 0.1, 0.15, 0.1]
groups = ["A", "A", "A", "B", "B", "B", "C", "C"]
fit = fit_group_correlation_consensus(x, u, groups)
known = correlated_consensus(x, u, tau2=fit.tau2, groups=groups, rho=fit.rho)
indep = fit_group_correlation_consensus(x, u, groups, rho=0.0)
fit.rho  # 0.86599
fit.tau2  # 0.181886
fit.mu  # 10.4109
fit.u_mu  # 0.240114
known.mu  # 10.4109
fit.lr_independent  # 5.3317
indep.mu  # 10.4208
indep.u_mu  # 0.146141

rng = random.Random(3)
effect_o = [rng.gauss(0.0, 1.0) for _ in range(4)]
effect_b = [rng.gauss(0.0, 1.5) for _ in range(5)]
y = [
    [
        [10.0 + effect_o[i] + effect_b[j] + rng.gauss(0.0, 0.8) for _ in range(3)]
        for j in range(5)
    ]
    for i in range(4)
]
study = destructive_operator_study(y)
iv = destructive_operator_intervals(study)
iv.satterthwaite["within"].estimate  # 0.811253
iv.satterthwaite["within"].lower  # 0.546835
iv.satterthwaite["within"].upper  # 1.32812
iv.satterthwaite["batch"].estimate  # 1.54769
iv.satterthwaite["batch"].lower  # 0.543814
iv.satterthwaite["batch"].upper  # 13.9948
iv.satterthwaite["operator"].estimate  # 1.12045
iv.satterthwaite["operator"].lower  # 0.350672
iv.satterthwaite["operator"].upper  # 17.7926
iv.satterthwaite["total"].estimate  # 3.38478
iv.mls["total"].lower  # 2.08472
iv.mls["total"].upper  # 22.2494
iv.satterthwaite["operator_interaction_within"].upper  # 7.19604
iv.mls["operator_interaction_within"].upper  # 16.7528
```

## 133. A rebalanced betting portfolio and the power of unbalanced designs

A betting capital `K_t(m) = prod (1 + lambda_i (X_i - m))` bets the whole
capital with one bet at every step. Appendix B.8 of Waudby-Smith and Ramdas
lets the gambler split the capital among several portions at every step,
bet each portion separately and add the results, the recursion (48)
[EQ-MEAS-PLAN-070]. At the mean it is still a nonnegative martingale because
the weights are predictable and sum to one, so inverting it gives a
confidence sequence [EQ-MEAS-PLAN-071]. `srp_log_capital` takes the portions
from bet strategies and the target weights `theta`; `tilt` is a choice made
here for the weights, `theta_d (K_{t-1}^d)^eta` normalised, where `K^d` is
the capital of portion `d` alone. With `tilt=0` the capital is brought back
to `theta` at every step, with `tilt=1` it is never rebalanced and the
process is the average `sum theta_d K_t^d` printed in the paper (dKelly for
equal weights). `srp_log_capital_from_rule` takes any rule that returns
weights and bets from the past.

A planned design is usually not balanced either. `simulate_unbalanced_mixed_power`
draws a two-arm design with a random intercept, unequal planned numbers of
visits and a dropout whose logit depends on the last observed response
(`MarDropout`, missing at random), and tests the arm contrast with the
REML fit of the library [EQ-MEAS-PLAN-073]. With the variance components
known the generalized least squares variance and the power of the z test are
exact for a complete design [EQ-MEAS-PLAN-072], which is the reference the
simulation is checked against; with dropout the likelihood analysis stays
unbiased but loses power.

```python
from uncertis.measurement.design import (
    BetSpec,
    MarDropout,
    dkelly_log_capital,
    simulate_unbalanced_mixed_power,
    srp_log_capital,
    srp_weights,
    unbalanced_contrast_variance,
    unbalanced_known_variance_power,
)

x = [0.1, 0.7, 0.3, 1.0, 0.0, 0.45, 0.8, 0.2]
specs = [BetSpec("lbow"), BetSpec("ons", convention="ascent"), BetSpec("agrapa")]
srp_log_capital(x, 0.4, specs, tilt=0.0)[-1]  # -0.685733
srp_log_capital(x, 0.4, specs, tilt=0.5)[-1]  # -0.699114
srp_log_capital(x, 0.4, specs, tilt=1.0)[-1]  # -0.712543
dkelly_log_capital(x, 0.4, specs)[-1]  # -0.712543
srp_weights(x, 0.4, specs, tilt=1.0)[-1][0]  # 0.369149

control = (2, 3, 5, 4, 3, 2, 5)
treated = (4, 2, 5, 3, 5, 3, 4)
unbalanced_contrast_variance(control, treated, 1.0, 1.0)  # 0.372972
unbalanced_known_variance_power(control, treated, 1.0, 1.0, 1.5)  # 0.690120
dropout = MarDropout(-1.2, 0.6, 0.3)
run = simulate_unbalanced_mixed_power(
    control,
    treated,
    1.0,
    1.0,
    1.5,
    trend=0.2,
    dropout=dropout,
    analysis="known",
    replications=2000,
    seed=1,
)
run.power.power  # 0.598500
run.power.mcse  # 0.0109612
run.mean_estimate  # 1.48831
run.mean_observations  # 29.4370
```

Setting `analysis="reml"` replaces the known-variance test by the
REML fit and is about thirty times slower (0.6 ms against 18 ms per data set).

## 134. A line in coloured noise and jackknife intervals of the multitaper estimate

The Slepian eigencoefficients `y_k(f) = sum_n v_k(n) x_n e^(-2 pi i f n)` of section 126 carry two more tools. Both are classical forms of Thomson (1982) and of Thomson and Chave (1991); neither paper was read for this library (only the abstract of the first), so the formulas are derived here and checked by independent routes, not attributed to a page.

A sinusoid at `f0` gives `y_k(f0) = mu U_k` with the taper sum `U_k = sum_n v_k(n)`, which is zero for the odd tapers. The complex regression of the `K` eigencoefficients on the `U_k` through the origin has `mu_hat = sum U_k y_k / sum U_k^2` and a residual sum of squares `SSR`; with the noise eigencoefficients independent and circular, `F = (K - 1) |mu_hat|^2 sum U_k^2 / SSR` follows `F(2, 2K - 2)` under no line, whose upper tail is `(1 + F / (K - 1))^-(K - 1)` [EQ-MEAS-SIG-100]. The residual `SSR / (K - 1)` estimates the noise spectrum at `f0`, so the test needs no spectrum estimate and works in coloured noise. For a real sinusoid `a cos(2 pi f0 n + phi)` the amplitude is `2 |mu_hat|` and the phase `arg mu_hat` (`n` counted from zero), up to a mirror term at `-f0`. With a line of amplitude `a` the statistic is noncentral, `F(2, 2K - 2; delta)` with `delta = a^2 sum U_k^2 / (2 S(f0))`, and `harmonic_f_power` evaluates its tail as a Poisson mixture of binomial tails [EQ-MEAS-SIG-101]. The null law is approximate for a real record (the eigencoefficients have a pseudo-covariance and the spectrum is not flat inside the band): in 1000 seeded records of white and AR(1) noise the sizes at 0.01, 0.05 and 0.10 are within 1.6 Monte Carlo standard errors of the level, and the power of a sinusoid in AR(1) noise is 2.0 and 2.4 standard errors below the flat-spectrum prediction.

The jackknife deletes one taper at a time: `S_(j)` is the weighted mean of the other eigenspectra, `l_J = K ln S - (K - 1) mean(ln S_(j))` is the bias-corrected log estimate and `Var_J = (K - 1) / K sum_j (ln S_(j) - mean)^2` its variance, which is the variance of the mean of the pseudo-values [EQ-MEAS-SIG-102]. The interval for the spectrum is `exp(l_J +- t sqrt(Var_J))` with the Student-t quantile of `K - 1` degrees of freedom, with no spectrum model. In 300 seeded records of 128 samples the 95 % interval of the true AR(1) and AR(2) spectra covers 0.93 to 0.94 of the time (Monte Carlo standard error 0.005), slightly liberal.

```python
import math
import random

from uncertis.measurement import (
    ar_spectrum,
    harmonic_f_critical,
    harmonic_f_power,
    harmonic_f_pvalue,
    harmonic_f_test,
    harmonic_noncentrality,
    jackknife_log_estimate,
    jackknife_multitaper_psd,
    slepian_tapers,
)

rng = random.Random(2024)
n, f0 = 128, 0.2137
hist = [0.0]
for _ in range(n + 300):
    hist.append(rng.gauss(0.0, 1.0) + 0.5 * hist[-1])
noise = hist[-n:]
x = [v + 0.6 * math.cos(2 * math.pi * f0 * i + 0.7) for i, v in enumerate(noise)]
basis = slepian_tapers(n, 4.0)
line = harmonic_f_test(x, frequencies=[f0, 0.31], tapers=basis)
delta = harmonic_noncentrality(0.6, line.taper_sums, ar_spectrum((0.5,), 1.0, f0))
est = jackknife_log_estimate([1.0, 3.0])
jk = jackknife_multitaper_psd(noise, 1.0, tapers=basis)
line.f_statistic[0]  # 21.0416
line.p_value[0]  # 0.000119319
line.amplitude[0]  # 0.669548
line.phase[0]  # 0.706359
line.noise_level[0]  # 0.663676
line.f_statistic[1]  # 1.00026
line.p_value[1]  # 0.396481
harmonic_f_critical(7, 0.05)  # 3.88529
harmonic_f_pvalue(10.0, 7)  # 0.00278091
delta  # 22.9646
harmonic_f_power(7, delta, 0.05)  # 0.971102
est.log_jackknife  # 0.836988
est.log_variance  # 0.301737
jk.lower[32]  # 0.438542
jk.density[32]  # 1.32155
jk.upper[32]  # 4.94876
2 * ar_spectrum((0.5,), 1.0, 32 / 128)  # 1.6
```

## 135. Ellipsoidal tolerance regions in three components and whether to read again

A position, an orientation error or a vector of coefficients has a tolerance region that is an ellipsoid, not a box. For a normal true value in `k` components the probability of the region is the distribution function of a quadratic form in normal variables: with the shape matrix `M = L L'` the map `u = L'(x - c)` turns the ellipsoid into a ball about the origin for a normal law of covariance `L' S L`, and a non-negative mixture of chi-square laws with a bounded truncation error gives its probability [EQ-MEAS-CONF-060]. `ellipsoid_probability` returns the value with the bound and the number of terms; at `k = 2` it equals the ellipse integral of section 120 and for a sphere with a centred isotropic law it is a chi-square distribution function. The series needs more terms for an elongated region and for a region far from the law, and `converged` is false when the term limit is reached first, so a far region is flagged and not returned as a silent zero. `ellipsoid_specific_risk` then gives the specific consumer's and producer's risks of one reading from the posterior of the true value, flat or with a normal prior [EQ-MEAS-CONF-061]; the acceptance ellipsoid only sets the flag `accepted`; the global risks of an ellipsoidal acceptance region are in section 148.

The second question is scalar. After a first reading the item is accepted or rejected, or one more reading is bought and the decision is taken on the posterior after both; with a flat prior and equal noise levels that posterior mean is the mean of the two readings. The expected cost of reading again is one integral over the predictive law of the second reading, cut where the action changes [EQ-MEAS-CONF-062], and the first readings at which it pays, with the value of the option under a normal prior, follow from the gain [EQ-MEAS-CONF-063]. The specification may be open at one end. For a two-sided interval the results equal the bivariate normal closed form of `two_sided_retest_value` to rounding.

```python
from uncertis.engineering.risk import (
    Ellipsoid,
    RetestProblem,
    ellipsoid_probability,
    ellipsoid_specific_risk,
    retest_costs,
    retest_region,
    retest_value,
)

# tolerance: semi-axes 1.0, 0.8 and 0.5 mm about the nominal position
tolerance = Ellipsoid(
    (0.0, 0.0, 0.0),
    ((1.0, 0.0, 0.0), (0.0, 1.5625, 0.0), (0.0, 0.0, 4.0)),
)
sigma = ((0.09, 0.02, 0.0), (0.02, 0.04, 0.01), (0.0, 0.01, 0.0225))
inside = ellipsoid_probability(tolerance, (0.2, -0.1, 0.1), sigma)
inside.probability  # 0.974124
inside.terms  # 34
risk = ellipsoid_specific_risk(
    (0.4, 0.1, -0.1),
    tolerance,
    sigma,
    prior_mean=(0.0, 0.0, 0.0),
    prior_covariance=((0.25, 0.0, 0.0), (0.0, 0.25, 0.0), (0.0, 0.0, 0.25)),
    acceptance=Ellipsoid.ball((0.0, 0.0, 0.0), 0.8),
)
risk.conform_probability  # 0.97695
risk.consumer_risk  # 0.0230501
risk.accepted  # True

problem = RetestProblem(
    9.0, 11.0, 5.0, 1.0, 0.6, 0.4, 0.02, prior_mean=10.2, prior_sd=0.9
)
retest_costs(9.3, problem).cost_now  # 0.630497
retest_costs(9.3, problem).cost_with_retest  # 0.298599
retest_costs(9.3, problem).gain  # 0.331898
region = retest_region(problem)
region.intervals[0][0]  # 7.92879
region.intervals[0][1]  # 11.8934
value = retest_value(problem)
value.expected_cost_one_reading  # 0.473024
value.expected_cost_optional_retest  # 0.285438
value.value_of_option  # 0.187586
value.probability_retest  # 0.9234
```

## 136. The information of a transfer function from a finite record, in time and in frequency

A transfer function with known orders is identified from one record of
length `T`. Two models are covered: the ARX model `A(q) y = B(q) u + w`, whose
equation error `w` is stationary ARMA noise, and the output-error model
`y = B(q)/F(q) u + v`, whose output noise `v` is stationary ARMA noise. The
noise law is known and the unknowns are the coefficients of the denominator
and the numerator; the input is a zero-mean stationary random signal that is
independent of the noise and carries no parameter, and the record starts at
rest. The exact Fisher information of the record is the expected information
of `y` given `u` over the input law [EQ-MEAS-DES-071]: it needs only the
autocovariance of the input and of the noise [EQ-MEAS-DES-070], so a
random-phase multisine and a Gaussian input with the same covariance give the
same matrix. The frequency-domain (Whittle-type) information per sample is
the integral of the same sensitivities over the spectra, `Phi_u / Phi_w` for
the part driven by the input and a spectrum-free term for the part driven by
the noise in the ARX model [EQ-MEAS-DES-072]; it is evaluated from rational
frequency responses and shares no step with the time-domain computation. The
scaled exact information `I_T / T` approaches it with a gap that fell like
`1 / T` in the cases tried [EQ-MEAS-DES-073], a measurement and not a proved
rate. The score of one record comes from difference equations on the data
[EQ-MEAS-DES-074], and candidate input spectra of equal power are ranked by
the D and the A criterion of the exact or the asymptotic information
[EQ-MEAS-DES-075]. The frequency-domain limit is derived here and checked
numerically; the Toeplitz product limit it rests on is classical and was not
read. The example ranks ten three-line multisines and one low-pass filtered
noise: a short record prefers a multisine and a long record, like the limit,
prefers the filtered noise.

```python
from uncertis.measurement.design import (
    ArmaNoise,
    TransferFunctionModel,
    arma_input,
    convergence_gaps,
    multisine_frequency_sets,
    multisine_input,
    rank_input_spectra,
)

model = TransferFunctionModel("oe", 1, 1, 1)
theta = (-0.8, 1.0)
noise = ArmaNoise(ar=(-0.5,), ma=(0.3,), variance=0.7)
white = arma_input("white", 1.0)
exact = model.information(theta, 48, white, noise)
limit = model.asymptotic_information(theta, white, noise)
gaps = convergence_gaps(model, theta, white, noise, (12, 24, 48))
sets = multisine_frequency_sets((0.2, 0.7, 1.2, 1.9, 2.8), 3)
lowpass = arma_input("lowpass", 1.0, ar=(-0.8,))
candidates = [multisine_input(f"ms{i}", 1.0, s) for i, s in enumerate(sets)] + [lowpass]
short = rank_input_spectra(model, theta, candidates, noise, 6)
long_run = rank_input_spectra(model, theta, candidates, noise, 48)
in_limit = rank_input_spectra(model, theta, candidates, noise, 1, asymptotic=True)
exact[0][0] / 48  # 7.35769
limit[0][0]  # 8.42939
gaps[0].gap * 12  # 5.77224
gaps[2].gap * 48  # 5.99229
short[0].name  # 'ms2'
short[0].d_value  # 4.89926
long_run[0].name  # 'lowpass'
in_limit[0].name  # 'lowpass'
```

## 137. Uncertain influence inputs through the inverse study and an aging model fitted from rounded readings

The inverse study of a chain takes the influence inputs of the chain (temperature, pressure, loading) as known, although the stage that models them propagates their uncertainty to the readings to first order. `chain_input_inverse` closes that gap for the parameters of the chain. Each input is an `UncertainInput` with a nominal value, a standard uncertainty and, optionally, a sensitivity (a vector per reading, or a function of the parameters; otherwise central differences of the chain). The inputs are independent and each is one unknown value for the whole record, so a shared temperature correlates the readings. `propagate` runs the plain study at the nominal inputs and returns three covariances of the parameters [EQ-MEAS-INST-040]: `C0`, the covariance of the study; `C0 + A U A'`, where `A = -C0 J_theta' R^-1 J_w` is the derivative of the MAP in the inputs and `U` the input variances (the law of propagation through the inverse map); and the covariance of a second `InverseStudy` whose noise is `R + J_w U J_w'`, which treats the inputs as nuisance quantities. The second is never larger in the trace and equals the first when an input is confounded with a parameter, as a pressure that adds a constant is with the offset. With every uncertainty zero all three are the plain study. `uq.monte_carlo` draws the inputs and solves the MAP of the same data again for every draw, and `replication_study` draws an input for every simulated record and counts how often the three intervals cover the truth [EQ-MEAS-INST-041]: ignoring the inputs under-covers, and the propagated intervals do not. The first order needs small relative uncertainties, and `A` omits the residual times the second derivative of the response, so it is exact at zero residual only.

When the instrument reports a code of step `h`, each reading is known only to lie in a cell of width `h`. `fit_rounded_aging` maximizes the interval likelihood of the codes under the linear aging model `y = x (s0 + r t) + e` (the stochastic aging model of the aging filter at zero process variance) and reports standard errors from the analytic observed information [EQ-MEAS-INST-042], [EQ-MEAS-INST-043]. `least_squares_aging` is the unrounded fit, and applied to `h c` it is the naive fit that ignores the rounding. As the step goes to zero the interval fit tends to the least squares of `h c`: the gaps of the gain and the rate fall like `h^4`, because the `h^2` term of the likelihood has zero score at the least-squares point, and that of the noise like `h^2`. `rounded_aging_study` compares the three fits on the same simulated records [EQ-MEAS-INST-044]: with a step of one and a noise of 0.3 the naive noise is too large by about `h^2 / 12` in variance (here 0.10 in standard deviation) and its Wald interval almost never covers it, while the interval fit has only the downward bias of maximum likelihood; the naive gain and rate carry a small bias as well.

```python
import random

from uncertis.measurement import (
    InfluenceResponseStage,
    MeasurementChain,
    NoiseStage,
    WhiteNoise,
    fit_rounded_aging,
    least_squares_aging,
    quantize_readings,
    rounded_aging_study,
)
from uncertis.workflow import UncertainInput, chain_input_inverse

# a gain and an offset measured at an uncertain temperature and pressure
q = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]


def build(theta, w):
    temperature, pressure = w
    return MeasurementChain(
        [
            InfluenceResponseStage(
                theta[0],
                theta[1],
                temperature_coefficient=0.004,
                reference_temperature=20.0,
                temperature=temperature,
                cross_coefficient=0.3,
                cross_input=pressure,
            ),
            NoiseStage(WhiteNoise(0.05)),
        ]
    )


inputs = [
    UncertainInput("temperature", 25.0, 2.0),
    UncertainInput("pressure", 1.0, 0.1),
]
data = build((2.0, 0.5), (25.0, 1.0)).simulate(q, 1.0, random.Random(3)).output
study = chain_input_inverse(
    build, inputs, q, data, prior_mean=(1.8, 0.2), prior_sd=(1.0, 1.0)
)
result = study.propagate()
result.theta_hat[0]  # 2.00743
result.theta_hat[1]  # 0.471054
result.plain_covariance[0][0] ** 0.5  # 0.0151169
result.propagated_covariance[0][0] ** 0.5  # 0.0218243
result.propagated_covariance[1][1] ** 0.5  # 0.0491178
result.contributions["temperature"][0]  # 0.000247777
result.contributions["pressure"][1]  # 0.000897275
result.marginal_covariance[1][1] ** 0.5  # 0.0491096
study.monte_carlo(400, seed=1).covariance[0][0]  # 0.000229358
result.input_covariance[0][0]  # 0.000247777

# an aging record rounded to a step of one
times = [0.5 * k for k in range(40)]
refs = [1.0 + 0.37 * ((7 * k) % 11) for k in range(40)]
rng = random.Random(1)
raw = [
    x * (2.0 - 0.01 * t) + 0.3 * rng.gauss(0.0, 1.0)
    for x, t in zip(refs, times, strict=True)
]
codes = quantize_readings([raw], 1.0)[0]
fit = fit_rounded_aging(times, refs, codes, 1.0)
naive = least_squares_aging(times, refs, [float(c) for c in codes])
unrounded = least_squares_aging(times, refs, raw)
fit.rate  # -0.00525379
fit.standard_errors[1]  # 0.00286351
fit.sd  # 0.18034
naive.sd  # 0.322763
unrounded.sd  # 0.247424
sim = rounded_aging_study(times, refs, (2.0, -0.01, 0.3), 1.0, 100, seed=5)
sim.summaries[1].bias[2]  # 0.10097
sim.summaries[2].bias[2]  # -0.0230756
sim.summaries[1].coverage[2]  # 0.28
sim.summaries[2].coverage[2]  # 0.76
```

## 138. Errors in the reference vectors of a gain matrix, and estimated scales of the functional prior

The gain matrix of section 124 is fitted by least squares, which treats the
reference vectors of the standards as exact. When they are measured, `x_i =
xi_i + d_i` with errors of known covariance `Sx_i`, the least-squares gain is
attenuated and its covariance is too small. `eiv_gain_fit` maximises the joint
likelihood of `G`, `b` and the true vectors `xi_i`. Eliminating each `xi_i`
leaves `(1/2) sum r' S^-1 r` with `r = y - G x - b` and `S = Sigma_e + G Sx G'`,
and the true vectors are recovered as `x + Sx G' S^-1 r`
[EQ-MEAS-CAL-070]. The solver alternates that update with a per-channel
regression and finishes with Newton steps on the observed information; the
covariance is the inverse of the expected information `sum S^-1 kron (xi, 1)
(xi, 1)'` and both information matrices are returned
[EQ-MEAS-CAL-071]. `eiv_gain_inverse_prediction` inverts a new reading with that
covariance in the Jacobian of section 124 [EQ-MEAS-CAL-072]. With
`Sx = 0` the fit is `matrix_gain_fit` with a stated `Sigma_e`, and for one
channel it is the York line (a common reading uncertainty) and the Deming line
(a common reference variance) [EQ-MEAS-CAL-073]. The reading covariance must be
stated: with errors in the references the residuals do not identify it.
`eiv_gain_coverage_study` compares the joint region with that of the naive fit
by simulation.

The deviation scales of section 124 were inputs. `estimate_functional_scales`
maximises the marginal likelihood of the indications with the deviation and the
line integrated out, a Gaussian one for a stated line prior and the restricted
one for a flat prior [EQ-MEAS-CAL-074], with its analytic gradient in the log
scales [EQ-MEAS-CAL-075], from a grid start by a projected quasi-Newton search
[EQ-MEAS-CAL-076]. A few standards identify the scales weakly: the estimate can
sit on a bound of the search box (`at_bound`), and in the seeded study of
[EQ-MEAS-CAL-077] the curve interval at the estimated scales covers 0.920 where
the one at the true scales covers 0.980 (250 draws). The inverse interval lost
much less (0.960 and 0.960). The uncertainty of the scales is not propagated.

```python
from math import sin

from uncertis.measurement import (
    eiv_gain_fit,
    eiv_gain_inverse_prediction,
    estimate_functional_scales,
    functional_inverse_with_estimated_scales,
    matrix_gain_fit,
    matrix_gain_inverse_prediction,
)

x_true = [
    (-1.0, -2.0),
    (0.0, 1.0),
    (1.0, -1.0),
    (2.0, 0.0),
    (-0.5, 2.0),
    (1.5, 1.5),
    (0.5, -2.0),
    (-1.5, 0.5),
    (1.0, 2.0),
    (-2.0, -0.5),
]
dx = [
    (0.22, -0.15),
    (-0.18, 0.2),
    (0.1, 0.25),
    (-0.2, -0.12),
    (0.15, -0.22),
    (-0.25, 0.1),
    (0.2, 0.18),
    (-0.1, -0.2),
    (0.12, -0.1),
    (-0.15, 0.14),
]
x_meas = [(a + d[0], c + d[1]) for (a, c), d in zip(x_true, dx, strict=True)]
g = ((2.0, 0.5), (-0.4, 1.5), (0.7, 0.9))
b = (0.3, -0.2, 0.1)
wiggle = [0.03, -0.04, 0.05, -0.02, 0.04, -0.05, 0.02, -0.03, 0.06, -0.06]
y = [
    tuple(
        sum(g[j][k] * xi[k] for k in range(2)) + b[j] + wiggle[(i + 3 * j) % 10]
        for j in range(3)
    )
    for i, xi in enumerate(x_true)
]
se = ((0.0016, 0.0, 0.0), (0.0, 0.0016, 0.0), (0.0, 0.0, 0.0016))
sx = ((0.03, 0.0), (0.0, 0.03))
naive = matrix_gain_fit(x_meas, y, error_covariance=se)
fit = eiv_gain_fit(x_meas, y, sx, se)
naive.gain[0][0]  # 1.97837
fit.gain[0][0]  # 1.99982
fit.gain[1][1]  # 1.5576
fit.covariance[0][0]  # 0.0088424
fit.converged  # True
reading = (1.1, 0.4, 1.3)
reading_cov = ((0.01, 0.0, 0.0), (0.0, 0.01, 0.0), (0.0, 0.0, 0.01))
inv = eiv_gain_inverse_prediction(fit, reading, reading_cov)
inv_naive = matrix_gain_inverse_prediction(naive, reading, reading_cov)
inv.x[0]  # 0.307584
inv_naive.x[0]  # 0.308332
inv.u_x[0]  # 0.0756419
inv_naive.u_x[0]  # 0.0492322
xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
zs = [1.0 + 1.5 * t + 0.6 * sin(0.9 * t) + 0.05 * (-1) ** i for i, t in enumerate(xs)]
scales = estimate_functional_scales(xs, zs, 0.1)
scales.deviation_variance  # 0.618944
scales.length_scale  # 2.20667
scales.at_bound  # ()
scales.log_likelihood  # -3.70152
plug = functional_inverse_with_estimated_scales(xs, zs, 0.1, 7.5, 0.25)
stated = functional_inverse_with_estimated_scales(
    xs, zs, 0.1, 7.5, 0.25, known_scales=(0.5, 1.8)
)
plug.inverse.x  # 4.68105
plug.inverse.u  # 0.209033
stated.inverse.x  # 4.68175
stated.inverse.u  # 0.210129
```

## 139. A- and I-optimal split-plot designs and three error strata

The D criterion of a split-plot design says how well the coefficients are
determined jointly. Two other questions are asked as often. The A criterion
adds up the variances of the coefficients, `tr M^-1` with `M` the
generalized-least-squares information of [EQ-MEAS-DOE-080]. The I criterion
averages the prediction variance of the fitted surface over the design region,
`tr(M^-1 R)` [EQ-MEAS-DOE-090]; for a polynomial model and a box region the
moment matrix `R` of the model terms is exact, a product of one-dimensional
moments [EQ-MEAS-DOE-091]. Both are those of a completely randomized design when
the whole-plot variance ratio is zero, and both grow with the ratio. A
coordinate exchange searches the hard-to-change settings of each whole plot and
the easy-to-change settings of each run for the design that minimizes either
(or maximizes D) [EQ-MEAS-DOE-092]; it is a local search, so use several starts.

The criteria need not agree. With three whole plots of two runs, one hard and
one easy factor at levels -1, 0, 1 and a ratio of 0.5, the enumeration of every
design gives the smallest average prediction variance 7/12 (0.583333), reached by
three designs, and the smallest trace 9/8 (1.125), reached by two. A design with
the hard factor at -1, 0 and 1 reaches the same average prediction variance
but has `A = 1.25`; the I criterion cannot tell it from the A-optimal design,
which the A criterion can.

A split-split-plot layout adds a third stratum: subplots inside whole plots
and runs inside subplots, with two known ratios `eta_w` and `eta_s`. The
information, its D criterion and the generalized-least-squares fit have a
closed form that needs only column sums over the subplots and the whole plots
[EQ-MEAS-DOE-093], [EQ-MEAS-DOE-094]. With `eta_s = 0` it is the split-plot
information, and with one run per subplot the subplot and run errors cannot be
told apart, so it is the split-plot information at `eta_w / (1 + eta_s)`
divided by `1 + eta_s`. For the balanced three-way layout the expected mean
squares of the three error strata are `sigma^2 (1 + r eta_s + s r eta_w)`,
`sigma^2 (1 + r eta_s)` and `sigma^2`, and a main-effect mean square adds a
noncentrality to the error mean square of its own stratum [EQ-MEAS-DOE-095].

```python
from uncertis.measurement.design import (
    balanced_three_stratum_mean_squares,
    split_plot_a_criterion,
    split_plot_criterion_exchange,
    split_plot_d_criterion,
    split_plot_i_criterion,
    split_split_plot_d_criterion,
    split_split_plot_information,
)

plots = [
    [[-1.0, -1.0], [-1.0, 1.0]],
    [[0.0, -1.0], [0.0, 1.0]],
    [[1.0, -1.0], [1.0, 1.0]],
]
best_a = split_plot_criterion_exchange(
    (2, 2, 2), 1, 1, 0.5, criterion="A", starts=12, seed=20261203
)
best_i = split_plot_criterion_exchange(
    (2, 2, 2), 1, 1, 0.5, criterion="I", starts=12, seed=20261203
)
layout = [
    [[[-1.0, -1.0], [-1.0, 1.0]], [[-1.0, 0.0]]],
    [[[1.0, -1.0], [1.0, 1.0]], [[1.0, 0.0], [1.0, 0.0]]],
    [[[0.0, -1.0]], [[0.0, 1.0], [0.0, 0.0]]],
]
ems = balanced_three_stratum_mean_squares(
    2, 2, 2, 2, sigma2=2.5, ratio_whole=0.8, ratio_sub=0.3
)
split_plot_a_criterion(plots, 0.5)  # 1.25000
split_plot_i_criterion(plots, 0.5)  # 0.583333
split_plot_d_criterion(plots, 0.5)  # 4.96981
best_a.value  # 1.12500
best_i.value  # 0.583333
split_split_plot_d_criterion(layout, 1.0, 0.5, "main")  # 2.59300
split_split_plot_information(layout, 1.0, 0.5, "main")[0][0]  # 1.91667
ems.ems_whole  # 12.0000
ems.ems_sub  # 4.00000
ems.ems_run  # 2.50000
```

## 140. The two-sided CUSUM and a baseline estimated with its autocorrelation

The two-sided CUSUM keeps an upper statistic `C+` and a lower statistic `C-` and signals when either reaches its threshold. `cusum_two_sided_arl` follows the pair jointly for independent readings (the Brook-Evans cells of `cusum_arl` with a second statistic), with its own allowance and threshold for each side, or for one side alone with `side="upper"` or `side="lower"`; `cusum_signal_probabilities` gives `P(RL <= t)` from the same chain [EQ-MEAS-QC-070]. The classical rule `1 / ARL = 1 / ARL_upper + 1 / ARL_lower` (`combine_one_sided_arls`, `cusum_two_sided_arl_combined`, classical and not read) is checked here and not assumed [EQ-MEAS-QC-071]: with equal cell counts it equals the joint chain to rounding in the cases tried and it is exactly right for several lattice charts, but it is wrong by up to 6.7 percent in a seeded sweep when one threshold is small, and it is not proved here. For readings on an integer lattice `cusum_lattice_arl` and `cusum_lattice_signal_probabilities` solve the chain in rational arithmetic, so there is no discretization error [EQ-MEAS-QC-072].

When the readings are autocorrelated and the baseline is estimated, the chart limit has to allow for the estimate. `fit_ar1` maximizes the exact Gaussian likelihood of a stationary AR(1) record jointly in the mean, the marginal variance and the coefficient, with standard errors from the observed information [EQ-MEAS-QC-073], [EQ-MEAS-QC-074]. A chart with threshold `h` has signalled within `T` readings exactly when the peak of its statistic reaches `h`, so the limit for a false-alarm probability `alpha` within the horizon is a quantile of the peak; for known parameters it is `H(phi)` (`known_parameter_cusum_limit`) [EQ-MEAS-QC-075]. When mean, scale and `phi` are estimated from `n` readings the same limit gives a much larger false-alarm probability, and the rule `h = lambda H(phi_hat)` with a bootstrap multiplier `lambda` (`bootstrap_limit_multiplier`, `estimated_baseline_chart`) calibrates the whole procedure to first order in `1 / n`; `estimated_baseline_false_alarm_study` measures the unconditional rate by seeded simulation [EQ-MEAS-QC-076]. At 40 baseline readings the corrected limit still leaves a rate above the target, and the multiplier is Monte Carlo noisy, so it needs a few hundred worlds.

```python
import random
from fractions import Fraction

from uncertis.measurement import (
    ar1_simulate,
    combine_one_sided_arls,
    cusum_arl,
    cusum_lattice_arl,
    cusum_signal_probabilities,
    cusum_two_sided_arl,
    cusum_two_sided_arl_combined,
    estimated_baseline_chart,
    fit_ar1,
)

# two-sided chart, k = 0.5, h = 3, independent readings
cusum_two_sided_arl(0.5, 3.0, n_states=14)  # 58.5578
cusum_two_sided_arl(0.5, 3.0, shift=1.0, n_states=14)  # 6.40991
cusum_two_sided_arl(0.5, 3.0, side="upper", n_states=14)  # 117.116
cusum_arl(0.5, 3.0, n_states=14)  # 117.116
cusum_two_sided_arl_combined(0.5, 3.0, n_states=14)  # 58.5578
combine_one_sided_arls(200.0, 300.0)  # 120
cusum_signal_probabilities(0.5, 3.0, 50, n_states=14)[-1]  # 0.574263

# the same chart on an integer lattice, in exact arithmetic
law = [(-1, Fraction(1, 4)), (0, Fraction(1, 2)), (1, Fraction(1, 4))]
cusum_lattice_arl(law, 0, 3)  # 12
cusum_lattice_arl(law, 0, 3, side="upper")  # 24

# a Phase I record with autocorrelation 0.5
baseline = ar1_simulate(80, 10.0, 4.0, 0.5, random.Random(11))
fit = fit_ar1(baseline)
fit.mean  # 10.5534
fit.variance  # 3.31936
fit.phi  # 0.482756
fit.std_errors[2]  # 0.0994085
chart = estimated_baseline_chart(
    baseline, 0.5, 100, 0.1, n_boot=600, known_paths=800, seed=3
)
chart.plug_in_limit  # 12.3421
chart.corrected_limit  # 19.7461
chart.multiplier  # 1.5999
```

## 141. How much the posterior moves with the prior and the likelihood, and a bias that reverts or trends

A posterior `pi = p L / Z` of a vector parameter changes smoothly when the prior or
the likelihood is perturbed, and to first order the change of any expectation is a
covariance under the posterior itself. For a direction `u(theta)` the perturbed
density is `pi (1 + e (u - E u))`, so `d E[f] / d e = Cov(f, u)` and
`d Cov(f, g) / d e = E[(f - E f)(g - E g)(u - E u)]` [EQ-MEAS-FUS-080]. The
direction is `log p` for a power on the prior, `log L` for a power on the
likelihood and `q / p` for an epsilon contamination of the prior by a density `q`
(`L_q / L` for the likelihood) [EQ-MEAS-FUS-081]. `perturbation_sensitivity`,
`power_scaling_sensitivity` and `contamination_sensitivity` compute these from
points with weights: draws of the posterior (equal weights), importance-weighted
draws, or the nodes of a quadrature with weights `h_i pi_i` (`product_grid` builds a
trapezoid grid on a box, practical for one to three dimensions). The derivative of
the mean is returned as a vector and that of the covariance as a matrix, with
first-order standard errors for independent draws; `dsd()` gives the derivative of
each marginal standard deviation and `standardized_dmean()` the shift of the mean in
posterior standard deviations per unit of the perturbation. In one dimension the
mean and standard-deviation derivatives are exactly those of
`power_scaling_importance` on the same draws, and for a normal model they are the
closed form of `power_scaled_normal_posterior`. A finite change is evaluated by
reweighting (`power_scaled_moments`, `contaminated_moments`, `perturbed_moments`).
The example uses a Student t likelihood with three degrees of freedom, which has no
conjugate prior. Per unit of power the prior moves the posterior mean by -0.0394 and
the likelihood by +0.0212, and the likelihood power changes the spread far more
(-0.239 against -0.0163 for the standard deviation); a prior of power 2 moves the
mean from 0.963 to 0.926, and a Student t (2 degrees) contamination of the prior with
weight 0.35 moves it to 1.031. For a normal posterior the two mean derivatives are
equal and opposite, because `Cov(f, log pi) = 0`; here they sum to -0.0181.

Section 127 had a fast sensor whose bias is a random walk. Two other bias laws are
linear-Gaussian too and fit the same augmented-state filter. A mean-reverting bias
`d b = -(b - mu) / tau dt + sqrt(q_b) dW` has the exact transition
`b_k - mu = exp(-dt / tau) (b_(k-1) - mu) + w_k` with
`Var w_k = (q_b tau / 2)(1 - exp(-2 dt / tau))` [EQ-MEAS-FUS-082];
`MeanRevertingBiasModel` keeps the diffusion `q_b` of the random walk, so
`reversion_time = math.inf` is the random-walk bias exactly and a long `tau` differs
from it by a gap of order `1 / tau` (7.07e-3 in the bias mean at `tau = 100`, 7.04e-7
at `10^6` in the tests). A trending bias has the level driven by a random slope, with
the exact integrated-random-walk transition [EQ-MEAS-FUS-083];
`TrendingBiasModel.slope_estimate` returns the slope. Both equal the dense Gaussian
conditioning of all states at 1e-12 or better, with the dense covariance written from
the continuous-time law. What it costs to assume the wrong bias model is measured by
`bias_misspecification_study`, which fuses the same seeded records with each assumed
model [EQ-MEAS-FUS-084]: with a mean-reverting truth the random walk of the same
diffusion covers as well as the true model (0.95 in both, 60 records) but gives a
lower log density of the readings (-3.30 against -2.15); in the tests a constant bias
covers in 0.305 of 200 records against 0.915 for the true model, and with a trending
truth the random walk covers in 0.530 and the constant bias in 0.055. The rates, the
reversion time and the noise variances are taken as known.

```python
import math

from uncertis.measurement import (
    MeanRevertingBiasModel,
    TrendingBiasModel,
    bias_misspecification_study,
    contaminated_moments,
    contamination_sensitivity,
    power_scaled_moments,
    power_scaling_sensitivity,
    product_grid,
    weighted_moments,
)

readings = (0.4, 1.7, 0.9, -0.2, 2.6)
nodes, step = product_grid([-12.0], [14.0], [6001])
theta = [p[0] for p in nodes]
log_prior = [-0.5 * (t - 0.3) ** 2 / 4.0 for t in theta]
log_like = [
    sum(-2.0 * math.log1p(((y - t) / 0.8) ** 2 / 3.0) for y in readings) for t in theta
]
weights = [h * math.exp(a + b) for h, a, b in zip(step, log_prior, log_like)]
base = weighted_moments(nodes, weights)
sens = power_scaling_sensitivity(nodes, log_prior, log_like, weights)
base.mean[0]  # 0.963413
base.covariance[0][0]  # 0.230776
sens.prior.dmean[0]  # -0.0393512
sens.likelihood.dmean[0]  # 0.0212437
sens.prior.dsd()[0]  # -0.0163194
sens.likelihood.dsd()[0]  # -0.239479
sens.likelihood.standardized_dmean()[0]  # 0.0442216
power_scaled_moments(nodes, log_prior, log_like, prior_power=2.0, weights=weights).mean[
    0
]  # 0.926482

norm = math.exp(math.lgamma(1.5) - 0.5 * math.log(2.0 * math.pi) - math.log(1.2))
q_over_p = [
    norm
    * (1.0 + ((t - 2.5) / 1.2) ** 2 / 2.0) ** -1.5
    / (math.exp(a) / math.sqrt(2.0 * math.pi * 4.0))
    for t, a in zip(theta, log_prior)
]
heavy = contamination_sensitivity(nodes, q_over_p, weights)
heavy.dmean[0]  # 0.173577
contaminated_moments(nodes, q_over_p, 0.35, weights).mean[0]  # 1.03055

truth = MeanRevertingBiasModel(
    4e-4, 0.02, 6.0, 0.04, 0.0025, 0.0, 1.0, bias_prior_variance=0.06
)
record = truth.simulate(30, 1.0, 10, 17)
readings_in = (
    record.fast_times,
    record.fast_values,
    record.reference_times,
    record.reference_values,
)
fused = truth.fuse(*readings_in)
walk = truth.to_random_walk().fuse(*readings_in)
record.true_bias[-1]  # 0.229028
fused.filtered_bias_mean[-1]  # 0.00500388
fused.filtered_bias_variance[-1]  # 0.0179103
walk.filtered_bias_mean[-1]  # 0.0158137
walk.filtered_bias_variance[-1]  # 0.0216138
fused.log_likelihood  # -11.9426
walk.log_likelihood  # -12.8946
study = bias_misspecification_study(
    truth,
    {"true": truth, "walk": truth.to_random_walk()},
    n_fast=30,
    fast_period=1.0,
    reference_every=10,
    records=60,
    seed=100,
)
study["true"].coverage  # 0.95
study["walk"].coverage  # 0.95
study["true"].mean_log_likelihood  # -2.15257
study["walk"].mean_log_likelihood  # -3.30131

trend = TrendingBiasModel(
    4e-4,
    0.04,
    0.0025,
    0.0,
    1.0,
    level_rate=2e-3,
    slope_rate=1e-5,
    bias_prior_variance=0.1,
    slope_prior_mean=0.04,
    slope_prior_variance=4e-4,
)
rec2 = trend.simulate(30, 1.0, 10, 5)
fit2 = trend.fuse(
    rec2.fast_times, rec2.fast_values, rec2.reference_times, rec2.reference_values
)
slope, slope_var = trend.slope_estimate(fit2)
slope[-1]  # 0.0536965
slope_var[-1]  # 0.000187989
rec2.true_bias[-1]  # 1.2379
fit2.bias_mean[-1]  # 1.29414
```

## 142. A gain with an unknown noise scale, and changeover costs for hard-to-change factors

Often the noise of a measurement is known only up to a scale: the relative
variances of the readings are known, the overall level is not. With the
conjugate prior `s ~ InvGamma(a, b)` for the scale and `theta | s ~ N(m, s V)`
for the parameters, the scale can be integrated out, the data follow a
multivariate Student t law with `2a` degrees of freedom, and the data given
`theta` follow a t law with `2a + p` degrees whose scale depends on `theta`
only through a logarithm [EQ-MEAS-DES-080]. The expected information gain
about `theta` is therefore the known-noise gain `1/2 ln det(I + V F' R^-1 F)`
plus a digamma expression that depends only on the number of runs `n`, the
number of parameters `p` and the shape `a` [EQ-MEAS-DES-081]
(derived here; the entropy of a t law is classical and was not read, and the
tests check it by numerical integration and simulation). Two things follow.
The term does not depend on the design, so designs of the same size rank
exactly as under known noise, and only designs of different sizes can rank
differently once a cost per run is charged. And the term vanishes as `a`
grows, of order `1/a^2`, so a concentrated prior gives back the known-noise
gain. `unknown_scale_gain_quadrature` computes the same gain by a quadrature
over the beta-prime law of the prior quadratic form, which does not use the
digamma identity, and `nested_unknown_scale_gain` estimates it by nested Monte
Carlo from Gaussian densities only [EQ-MEAS-DES-082]; its standard error omits
the inner-sample bias. A Wishart prior for a full covariance matrix is not
covered. In the examples tried the gain with an unknown scale is the larger
one (the prior of `theta` has heavier tails); this is an observation, not a
theorem.

When some factors are hard to change, the cost of a run order is paid only
when a hard factor changes between consecutive runs [EQ-MEAS-DES-083]. Runs
with the same hard-factor levels form a whole plot and are placed together
(the weighted Hamming distance is a metric, so splitting a whole plot never
helps); the cheapest order of the whole plots is a shortest open path, found
by dynamic programming over the distinct hard settings (derived here).
`whole_plot_exchange_design` maximizes the D criterion `ln det(M/n)` or the A
criterion `-tr((M/n)^-1)` minus a trade-off times that cost, optionally under
a budget on the cost and a budget on the number of whole-plot transitions
[EQ-MEAS-DES-084]. The count budget limits the number of distinct hard
settings, not the number of level changes of a factor. With zero cost the
search returns the design of the existing changeover search, and
`enumerate_whole_plot_design` checks it on a small grid. The criterion treats
the runs as independent readings; a whole-plot variance component is in
`measurement.design.split_plot.d_optimal`.

```python
from uncertis.measurement.design import (
    MeasurementAwareDesignProblem,
    WholePlotCosts,
    best_whole_plot_order,
    enumerate_whole_plot_design,
    rank_unknown_scale_designs,
    unknown_scale_information_gain,
    whole_plot_exchange_design,
)

line = MeasurementAwareDesignProblem(
    candidates=[(-1.0,), (0.0,), (1.0,)], basis=lambda x: (1.0, x[0])
)
prior = [[2.0, 0.0], [0.0, 1.0]]
design = [(-1.0,), (1.0,)]
g = unknown_scale_information_gain(line, design, prior, 3.0)
g.known_noise  # 1.35403
g.theta  # 1.39171
g.penalty  # -0.0376821
g.joint  # 1.51153
unknown_scale_information_gain(line, design, prior, 300.0).penalty  # -5.53096e-06
ranked = rank_unknown_scale_designs(
    line,
    [[(-1.0,), (1.0,)], [(0.0,), (0.0,)], [(-1.0,), (1.0,), (0.0,)]],
    prior,
    3.0,
    run_cost=0.2,
)
ranked[0].design  # ((-1.0,), (1.0,))
ranked[0].score  # 0.991707

grid = MeasurementAwareDesignProblem(
    candidates=[
        (a, b, e) for a in (-1.0, 1.0) for b in (-1.0, 1.0) for e in (-1.0, 1.0)
    ],
    basis=lambda x: (1.0, x[0], x[1], x[2]),
)
costs = WholePlotCosts(hard_factors=(0, 1), change_costs=(5.0, 1.0))
cheap = best_whole_plot_order(
    grid, [(1.0, 1.0, -1.0), (-1.0, -1.0, 1.0), (1.0, -1.0, 1.0)], costs
)
cheap.changeover_cost  # 6
cheap.transitions  # 2
low = enumerate_whole_plot_design(grid, 6, costs, tradeoff=0.1)
low.cost.changeover_cost  # 7
low.criterion  # -0.235566
high = whole_plot_exchange_design(grid, 6, costs, tradeoff=0.3, restarts=2)
high.cost.changeover_cost  # 6
high.criterion  # -0.523248
capped = enumerate_whole_plot_design(grid, 6, costs, max_changes=2)
capped.cost.transitions  # 2
```

## 143. Time-varying covariates, a cure fraction and replacement found at a check

The covariate model of section 129 gives every instrument one covariate vector for its whole life. When the operating temperature or the load class changes at a known time, `CovariatePath` holds the vector of each segment `(s_{k-1}, s_k]`, and the model puts the covariate on the hazard: with the Weibull baseline `H_0(t) = (t / eta)^beta` the cumulative hazard is the sum over the segments of `exp(z_k' gamma)` times the baseline increment, and the in-tolerance probability is `exp(-H(t))` [EQ-MEAS-TRC-060]. The coefficients are log hazard ratios at every age. For covariates that do not change in time the model is the accelerated-failure-time model with `gamma_AFT = -gamma / beta`, and with the coefficients held at zero it is `fit_interval_weibull`; the likelihood treats interval, exact and right-censored records as before and its scores are analytic. A share `pi` of the instruments can be cured, that is never go out of tolerance; with `cure=True` the logit of `pi` is estimated (constant, or linear in `cure_covariates`) and the population survival is `pi + (1 - pi) S(t)` [EQ-MEAS-TRC-061]. The cure fraction is identified only by instruments that were followed much longer than the susceptible ones fail; a fit that ignores it explains the long tail of survivors by a larger scale.

When a failure is not seen when it happens but at the next periodic check, a replacement at the age `T` or at the first check after the failure has the expected cycle length `tau sum_{k<m} S(k tau) + (T - m tau) S(m tau)` with `m = floor(T / tau)` and an expected time `E[U]` of use out of tolerance equal to the length minus `E[min(X, T)]` [EQ-MEAS-TRC-062]. With a renewal cost, a failure cost and a cost per unit time of undetected use the long-run cost rate is the expected cost of a cycle over its expected length [EQ-MEAS-TRC-063]. The rate has a kink at every multiple of the check interval and its minimum over the age can sit at a check; with `interval = 0` it is the classical age replacement.

```python
import math
import random

from uncertis.measurement import (
    CheckedReplacementCosts,
    CovariatePath,
    IntervalOotRecord,
    checked_age_replacement_cost_rate,
    fit_tv_cure_weibull,
    optimal_checked_age,
)

rng = random.Random(11)
checks = [0.5 * k for k in range(1, 9)]


def bracket(t):
    low = 0.0
    for c in checks:
        if t <= c:
            return IntervalOotRecord(low, c)
        low = c
    return IntervalOotRecord(low, math.inf)


def draw(path, eta=2.0, beta=1.6, gamma=0.5):
    # invert the cumulative hazard segment by segment in a = (t / eta)^beta
    e = -math.log(1.0 - rng.random())
    a_lo, used = 0.0, 0.0
    bounds = [*path.change_times, math.inf]
    for z, hi in zip(path.values, bounds):
        r = math.exp(gamma * z[0])
        a_hi = (hi / eta) ** beta
        if used + r * (a_hi - a_lo) >= e:
            return eta * (a_lo + (e - used) / r) ** (1.0 / beta)
        used += r * (a_hi - a_lo)
        a_lo = a_hi


# temperature that steps at a known time (centred), 30 % of the instruments are cured
paths, records = [], []
for _ in range(250):
    path = CovariatePath(
        (1.0 + 1.5 * rng.random(),), ((rng.gauss(0, 1),), (rng.gauss(0, 1),))
    )
    t = math.inf if rng.random() < 0.3 else draw(path)
    paths.append(path)
    records.append(bracket(t))
fit = fit_tv_cure_weibull(records, paths, cure=True)
naive = fit_tv_cure_weibull(records, paths)
fit.coefficients[0]  # 0.618502
fit.standard_errors()[1]  # 0.0952298
fit.eta  # 1.93413
fit.beta  # 1.86669
fit.cure_probability()  # 0.343549
fit.loglik - naive.loglik  # 19.974
naive.eta  # 3.84376
fit.population_survival(8.0, paths[0])  # 0.343728
fit.survival(2.0, CovariatePath.constant((1.0,)))  # 0.13864
fit.survival(2.0, CovariatePath.constant((-1.0,)))  # 0.563548
fit.survival(2.0, CovariatePath((1.0,), ((-1.0,), (1.0,))))  # 0.203652

# a failure is found only at the next check: 0.5 time units between checks
costs = CheckedReplacementCosts(2.0, 10.0, 3.0)
checked_age_replacement_cost_rate(1.5, 0.5, 2.0, 2.5, costs)  # 4.35568
checked_age_replacement_cost_rate(1.5, 0.0, 2.0, 2.5, costs)  # 4.44396
best = optimal_checked_age(0.5, 2.0, 2.5, costs)
best.age  # 0.910926
best.cost_rate  # 3.75549
best.failure_probability  # 0.130643
best.run_to_detection_rate  # 6.29798
best.at_check  # False
optimal_checked_age(0.0, 2.0, 2.5, costs).age  # 0.900166
```

## 144. Attitude angles that change with time, and daylight-saving rules from POSIX strings

A frame does not always hold one attitude. Here the three Z-Y-X angles (yaw,
pitch, roll) of `source -> target` are polynomials in `t - epoch`, and the
coefficients have a joint normal law that the caller supplies, for example from
a fit [EQ-MEAS-TIME-070]. At a time `t` the rotated vector is `y = R(t) x`, and
a change `da` of the angles rotates the frame by the small angle `E da` with
the kinematic matrix `E` of the angles, so the Jacobian with respect to the
coefficients is `-[y]x E T` and the covariance is `J Sigma J^T + R S_x R^T`
[EQ-MEAS-TIME-071]. The same matrix gives the angular velocity `omega = E a'`,
in the target frame (`R' R^T`) or the source frame (`R^T R'`), and its
first-order covariance [EQ-MEAS-TIME-072]. Everything is first order: against
exact quadrature over the coefficients the relative error of the covariance
fell by a factor of 4.00 when the coefficient scale was halved. At any time the
result equals the static `rotate_with_attitude_uncertainty` with the
covariance that `attitude_error_covariance` gives, and the Z-Y-X angles lose
meaning near a pitch of plus or minus 90 degrees (`gimbal_margin`).

A POSIX `TZ` string `std offset dst [offset],start[/time],end[/time]` gives the
daylight-saving rule of a zone. The three date forms `Mm.w.d`, `Jn` and `n`,
the defaults and the grammar are classical and were not read from the standard
[EQ-MEAS-TIME-073]. The start instant reads the clock in standard time and the
end instant in daylight time, and the offset in force is set by the last
transition at or before the instant [EQ-MEAS-TIME-074]. A local reading has
zero, one or two UTC instants: `local_to_utc` flags the readings that the clock
skips (nonexistent) or repeats (ambiguous) and returns the instants by `fold`,
as PEP 495 does [EQ-MEAS-TIME-075]. The time is POSIX seconds, without leap
seconds, and the rule is applied to every year, so a zone whose rule changed
matches the tz database only from the year the rule began.

```python
from uncertis.measurement import (
    AttitudePolynomial,
    FramedVector,
    angular_velocity_at,
    local_to_utc,
    parse_posix_tz,
    rotate_at_time,
    unix_seconds_from_civil,
)

att = AttitudePolynomial(
    "body",
    "ned",
    ((0.4, 0.15), (0.3, -0.1), (-0.5, 0.2)),
    covariance=tuple(
        tuple(1e-4 if i == j else 0.0 for j in range(6)) for i in range(6)
    ),
    epoch=1.0,
)
vec = FramedVector((1.2, -0.7, 0.5), "body", "m")
y = rotate_at_time(att, vec, 2.5).vector
omega = angular_velocity_at(att, 2.5)
us = parse_posix_tz("EST5EDT,M3.2.0,M11.1.0")
start = unix_seconds_from_civil(2024, 3, 10, 7)
gap = local_to_utc(us, 2024, 3, 10, 2, 30)
overlap = local_to_utc(us, 2024, 11, 3, 1, 30)
y.values[0]  # 1.38175
y.covariance[0][0]  # 9.48558e-05
omega.values[2]  # 0.120112
omega.covariance[2][2]  # 0.000114943
us.utc_offset(start - 1)  # -18000
us.utc_offset(start)  # -14400
gap.status  # 'nonexistent'
overlap.status  # 'ambiguous'
overlap.choose(1) - overlap.choose(0)  # 3600
us.abbreviation(start)  # 'EDT'
```

## 145. Operator layouts with unequal counts, and nested layouts of any depth

The destructive operator layout of section 117 assumes that every operator reads the same number of parts of every batch. With unequal counts `n_ij` (a count of zero is a cell that was not run) the readings are `y_ijk = mu + O_i + B_j + (OB)_ij + w_ijk`, and the mean squares of the balanced analysis are no longer independent chi-square variables. The restricted likelihood is written on the cell means and the within-cell sum of squares: the within-cell contrasts are `N - C` independent variables of variance `sigma_w^2` and the cell means have covariance `G = sigma_O^2 Z_O Z_O' + sigma_B^2 Z_B Z_B' + sigma_OB^2 I + sigma_w^2 diag(1 / n_c)` [EQ-MEAS-MSA-060]. `fit_unbalanced_operator_reml` moves the log variances by Fisher scoring with the expected information `tr(P G_k P G_l) / 2` and fixes a component that reaches zero on the boundary [EQ-MEAS-MSA-061]; the estimates equal the balanced moment estimators when the layout is balanced and none is negative. `unbalanced_operator_anova` is the alternative that needs no iteration: each main effect is the reduction in the sum of squares over a fit that already has the other main effect, the interaction is the reduction over the additive fit, and equating each sum of squares to its exact expectation gives a linear system for the components [EQ-MEAS-MSA-062]. It is unbiased and can be negative, REML cannot. When every batch is read by one operator only, the batch and interaction components cannot be told apart and the fit is refused; leave the interaction out to fit batches nested in operators, which is the three-stage nested layout of section 100.

A balanced nested layout with `s` stages has `a_l` units of stage `l` in each unit of stage `l - 1` and the last stage are replicates. The mean square of stage `l` has expectation `sum_(m >= l) c_m sigma_m^2` with `c_m = a_(m+1) ... a_s`, so `sigma_l^2 = (MS_l - MS_(l+1)) / c_l` and the last component is `MS_s` [EQ-MEAS-MSA-063]. Because the mean squares are independent the variance of each estimator, and with it the Satterthwaite degrees of freedom `2 sigma_l^4 / Var`, are exact at known variances; `multistage_nested_study` gives the observed degrees of freedom and an interval for every component [EQ-MEAS-MSA-064]. The degrees of freedom of a difference of mean squares are small when the stage has few units: in the example below the second stage has about 2.4 observed degrees of freedom. At three stages the study equals `nested_gauge_study`. Simulation of 150 unbalanced data sets showed REML Wald intervals that are conservative when a component has few units and estimates on the boundary in a fifth of the sets [EQ-MEAS-MSA-065].

```python
import random

from uncertis.measurement import (
    fit_unbalanced_operator_reml,
    multistage_nested_study,
    unbalanced_operator_anova,
)

rng = random.Random(1)
counts = [[2, 3, 1, 2], [1, 2, 2, 0], [3, 0, 2, 2]]
op_effect = [rng.gauss(0, 1.5) for _ in counts]
batch_effect = [rng.gauss(0, 2.0) for _ in counts[0]]


def cell(i, j, n):
    shared = 10 + op_effect[i] + batch_effect[j] + rng.gauss(0, 0.8)
    return [shared + rng.gauss(0, 1.0) for _ in range(n)]


y = [[cell(i, j, n) for j, n in enumerate(row)] for i, row in enumerate(counts)]
reml = fit_unbalanced_operator_reml(y)
anova = unbalanced_operator_anova(y)
reml.estimates["operator"]  # 1.87931
reml.estimates["batch"]  # 0.966977
reml.estimates["within"]  # 0.423417
reml.boundary  # ()
reml.log_se["within"]  # 0.44667
anova.components["batch"]  # 1.20378
anova.negative_components  # ()

stages = [3, 2, 2, 2]
variances = [3.0, 1.5, 0.8, 0.5]


def build(depth, base):
    out = []
    for _ in range(stages[depth]):
        value = base + rng.gauss(0, variances[depth] ** 0.5)
        out.append(value if depth == 3 else build(depth + 1, value))
    return out


y4 = build(0, 5.0)
study = multistage_nested_study(y4, names=["site", "day", "run", "repeatability"])
study.degrees_of_freedom  # (2, 3, 6, 12)
study.coefficients  # (8, 4, 2, 1)
study.components[0]  # 2.35251
study.components[3]  # 0.423856
study.satterthwaite_dof[1]  # 2.43607
study.expected_dof(variances)[1]  # 1.59257
study.component_variances(variances)[1]  # 2.82563
study.component_intervals()["run"].upper  # 22.6322
```

## 146. Informative dropout and a universal-inference e-process for a normal mean

Dropout is not always driven by what was seen. A sensor that is taken out of
service when it reads high is lost *because of* the value it would have
shown. `InformativeDropout` is a selection model for this case: a unit that
was observed through visit `j - 1` is lost before visit `j` with probability
`expit(a + b y_{j-1} + g y_j + c arm)`, where `y_j` is the response it would
show and is never seen when it is lost [EQ-MEAS-PLAN-080]. With `g = 0` the
rule is the missing-at-random rule of `MarDropout` and the simulation
equals `simulate_unbalanced_mixed_power` for the same seed in every field.
`observation_probabilities` and `expected_retained_size` give the exact
probability that a visit is observed and the exact mean and variance of the
retained size by Gauss-Hermite quadrature, so the seeded dropout rate can be
checked against its expectation. `simulate_informative_dropout_power` then
analyses the retained data as if the loss were at random (REML or the GLS z
test) and reports the power, the bias of the arm contrast against its true
value and the retained size, each with its Monte Carlo standard error
[EQ-MEAS-PLAN-081]. Under a positive `g` the contrast is biased and the
power is lost with the data.

For a normal mean with unknown variance, `universal_t_log_e_process` is the
running likelihood-ratio e-value of universal inference (the construction is
classical, the normal-model forms are derived here): the likelihood of each
reading at an estimate computed from the earlier readings, over the
likelihood of all readings maximised over the null [EQ-MEAS-PLAN-082]. It
is bounded by a martingale with mean one, so stopping at `1/alpha` has type
I error at most `alpha` at any stopping time for every unknown variance, and
`min(1, 1/max E)` is an anytime-valid p-value. Because the maximised null
likelihood is quadratic in the null mean, the confidence sequence is the
closed-form interval `universal_t_confidence_sequence` [EQ-MEAS-PLAN-083].
The estimate that is plugged in has to be learned, so the sequence is wider
and slower than the scale-invariant t sequence of `gaussian_t_confidence_sequence`
in the seeded comparison below [EQ-MEAS-PLAN-084]; its advantage is that it
needs no reduced filtration and extends to any family with a computable
null maximum.

```python
from uncertis.measurement.design import (
    InformativeDropout,
    expected_retained_size,
    observation_probabilities,
    simulate_informative_dropout_power,
    simulate_universal_t_study,
    universal_t_confidence_sequence,
    universal_t_e_process,
    universal_t_log_e_process,
)

control = (2, 3, 5, 4, 3, 2, 5)
treated = (4, 2, 5, 3, 5, 3, 4)
rule = InformativeDropout(-1.2, 0.0, 0.3, 1.0)
observation_probabilities(4, 1, rule, 1.0, 1.0, 1.5, trend=0.2)[3]  # 0.0629404
expected_retained_size(control, treated, rule, 1.0, 1.0, 1.5, trend=0.2).mean  # 26.1026
run = simulate_informative_dropout_power(
    control,
    treated,
    1.0,
    1.0,
    1.5,
    trend=0.2,
    dropout=rule,
    analysis="known",
    replications=3000,
    seed=1,
)
run.run.mean_observations  # 26.1093
run.run.power.power  # 0.539667
run.run.power.mcse  # 0.00909994
run.bias  # -0.069185
run.bias_mcse  # 0.01234

x = [0.9, 1.4, 0.2, 1.1, 0.7, 1.6, 0.4, 1.2]
universal_t_log_e_process(x, 0.0, prior_scale=1.0)[-1]  # 3.96909
process = universal_t_e_process(x, null_mean=0.0, alpha=0.05)
process.stop_index  # 8
process.anytime_p_value  # 0.0188906
cs = universal_t_confidence_sequence(x, 0.05)
cs.interval()[0]  # 0.134492
cs.interval()[1]  # 1.74051
study = simulate_universal_t_study(0.5, 0.0, 1.0, 60, replications=1000, seed=32)
study.universal_rejection_rate  # 0.441
study.t_rejection_rate  # 0.792
study.rejection_mcse  # 0.0157009
study.universal_mean_width  # 1.02777
study.t_mean_width  # 0.751898
```

The retained size of 26.1 of 50 planned observations is the exact mean
(26.1026) to within its standard error 0.0659, and the bias of -0.069 is
more than five standard errors from zero, which the same design with `g = 0`
does not show (0.0043 with MCSE 0.0121).

## 147. The timing effect on a fitted transient and an estimated delay between records

A step response sampled with a timing error is fitted with the nominal times, so the error moves the fitted parameters. `step_timing_effect` carries a delay `d` common to all samples and independent jitter `j_n` through the least-squares fit of a first-order response (`g`, `tau`) or an underdamped second-order response (`g`, `omega_n`, `zeta`). With `L = (J'J)^-1 J'` and the time derivative `f'` of the response the covariance of the parameters is `L C L'` with `C = s_d^2 f' f'^T + s_j^2 diag(f'^2)`; at order two the bias adds the mean of the second-order sample effect, the curvature of the model and the movement of the Jacobian [EQ-MEAS-SIG-111]. The responses and their derivatives are in [EQ-MEAS-SIG-110]. The covariance is first order in the timing error and the response must be smooth at the sampling times (the first sample well after the step); only `0 < zeta < 1` is supported.

`estimate_delay` takes a periodic band-limited reference and a delayed noisy copy (a whole number of cycles, no content at the Nyquist bin, no noise in the reference). The least-squares delay maximizes the band-limited cross-correlation `C(D)`, which interpolates the circular cross-correlation exactly between samples; the search starts at an oversampled grid of lags and ends with Newton iteration on `C'` [EQ-MEAS-SIG-112]. Because the shift is orthogonal (`sum x x' = 0`) the information matrix of the delay and the gain is diagonal, which gives the Fisher standard uncertainty `sigma / (a sqrt(sum x'^2))` and the equal curvature form `sigma / sqrt(a (-C''))` [EQ-MEAS-SIG-113]. The estimated delay does not enter the first-order variance of the gain, only an order-two bias `sigma^2 / (2 a sum x^2)` when both come from the same copy, whereas a delay from independent data with error `s` lowers the gain by the loss factor `sum |X_k|^2 exp(-omega_k^2 s^2 / 2) / sum |X_k|^2` [EQ-MEAS-SIG-114]. The delay is defined modulo the record length and a single dominant maximum is assumed.

```python
import math

from uncertis.measurement import (
    delay_gain_effect,
    estimate_delay,
    fit_step_response,
    fitted_gain,
    step_response,
    step_timing_effect,
)

times = tuple(0.01 * i for i in range(1, 31))
effect = step_timing_effect(
    "first_order",
    times,
    (2.0, 0.05),
    sd_delay=0.003,
    sd_jitter=0.003,
    step=1.5,
    order=2,
)
effect.standard_deviation  # (0.0126399, 0.00402372)
effect.bias  # (0.0011918, 0.000246228)
effect.delay_sensitivity  # (-3.76319, -1.26365)
record = step_response("first_order", [t + 0.002 for t in times], (2.0, 0.05), step=1.5)
fit_step_response(
    "first_order", times, record, (2.0, 0.05), step=1.5
).theta  # (1.99283, 0.0475323)
n, dt = 64, 0.01
w = 2.0 * math.pi / (n * dt)
x = [
    math.sin(3 * w * i * dt + 0.4) + 0.6 * math.cos(7 * w * i * dt - 0.3)
    for i in range(n)
]
y = [
    1.7
    * (
        math.sin(3 * w * (i * dt - 0.0137) + 0.4)
        + 0.6 * math.cos(7 * w * (i * dt - 0.0137) - 0.3)
    )
    for i in range(n)
]
found = estimate_delay(x, y, dt, noise_sd=0.25)
found.delay  # 0.0137
found.gain  # 1.7
found.information_sd  # 0.000513037
found.curvature_sd  # 0.000513037
fitted_gain(x, y, dt, 0.0137 + 0.004)  # 1.67444
gain_effect = delay_gain_effect(x, dt, 1.7, 0.25, delay_sd_external=0.004)
gain_effect.gain_sd  # 0.0378962
gain_effect.joint_bias  # 0.000422389
gain_effect.loss_factor  # 0.9851
```

## 148. Global risks of an ellipsoidal acceptance region and lot risks with a non-normal error

The specific risks of one reading in three or more components (section 135)
left the global risks open: the probability that an item is both accepted and
conforming is a `k`-dimensional integral over the accepted readings of the
specific conformance probability. `ellipsoid_global_risks` evaluates it for a
tolerance ellipsoid `T` and an acceptance ellipsoid `A`, with a normal prior on
the true value and a normal error [EQ-MEAS-CONF-070]. `P(accept)` and
`P(conform)` are the ellipsoid probabilities of the chi-square mixture; the
joint probability is integrated over `A` in polar form (a Gauss-Legendre rule
in the radius, Gauss rules in the cosines of the colatitudes and an equally
spaced rule in the last angle), and the conformance probability at every node
reuses one eigen-decomposition and one set of chi-square values, because the
posterior covariance does not depend on the reading (derived here; the Gauss
rule for the Gegenbauer weight is classical and was not read, and the tests
check it by the area and the moments of the sphere). The consumer's risk is
`P(accept) - P(accept and conform)` and the producer's is
`P(conform) - P(accept and conform)`. The result reports `cubature_check`,
which only sees the smooth density and can be far below the real error, and,
on request, `error_estimate` from a rule with three quarters of the nodes. A
measurement error that is narrow against the region makes the conformance
probability change sharply near the tolerance boundary, so such a problem
needs higher orders; raise them until the estimate is small enough. The cost
grows with the colatitude order to the power `k - 2`, and the rule is not
meant for more than five components.

The guard band is a scaling `g` of the semi-axes of the acceptance ellipsoid.
The consumer's risk increases and the producer's risk decreases strictly with
`g`, so the scale that meets a target consumer's risk is the root of a monotone
function, found by Brent's method [EQ-MEAS-CONF-071]; a target above the risk
`1 - P(conform)` of accepting everything is refused. In one component the
results are those of `global_conformity_risks`.

A lot of `k` items has true values that are exchangeable normal with a common
correlation `rho` and readings with independent errors of one law, known up to
its standard deviation: Student-t, rectangular, normal or a scale mixture.
Given the common factor of the process the items are independent, so the lot
probabilities are integrals over that factor of the `k`-th power of a
one-dimensional integral over the true value of one item
[EQ-MEAS-CONF-072]. `lot_risks_nonnormal` returns the probability that the lot
is accepted, the probability that every item conforms and the consumer's and
producer's lot risks [EQ-MEAS-CONF-073]. A Student-t error with fixed standard
deviation tends to the normal error as its degrees of freedom grow, with a
difference of order `1 / nu`; a rectangular error is bounded, so a reading
cannot come from a true value farther away than its half-width, and the
consumer's risk is exactly zero when the acceptance limits lie that far inside
the tolerance limits. The common-factor model is exact for an exchangeable
process correlation and independent errors; correlated errors or other
correlation structures keep using `lot_global_risks` for a normal error.

```python
from uncertis.engineering.risk import (
    Ellipsoid,
    ellipsoid_global_risks,
    ellipsoid_guard_band,
    lot_risks_nonnormal,
    normal_error,
    student_t_error,
    uniform_error,
)

tolerance = Ellipsoid.ball((0.0, 0.0, 0.0), 2.0)
acceptance = Ellipsoid.ball((0.0, 0.0, 0.0), 1.7)
process = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
noise = [[0.2025, 0.0, 0.0], [0.0, 0.2025, 0.0], [0.0, 0.0, 0.2025]]
risks = ellipsoid_global_risks(
    tolerance,
    acceptance,
    (0.0, 0.0, 0.0),
    process,
    noise,
    radial_order=14,
    angular_order=10,
)
risks.consumer_risk  # 0.0154053
risks.producer_risk  # 0.246957
risks.probability_accept  # 0.506984
risks.probability_conform  # 0.738536
band = ellipsoid_guard_band(
    tolerance,
    (0.0, 0.0, 0.0),
    process,
    noise,
    0.005,
    radial_order=10,
    angular_order=6,
)
band.scale  # 0.726417
band.risks.consumer_risk  # 0.005
band.risks.producer_risk  # 0.36825
limits = dict(lower=8.0, upper=12.0, accept_lower=8.5, accept_upper=11.5)
normal = lot_risks_nonnormal(
    3, 10.0, 1.0, normal_error(0.25), process_correlation=0.5, **limits
)
heavy = lot_risks_nonnormal(
    3, 10.0, 1.0, student_t_error(0.25, 5.0), process_correlation=0.5, **limits
)
flat = lot_risks_nonnormal(
    3, 10.0, 1.0, uniform_error(0.25), process_correlation=0.5, **limits
)
normal.consumer_risk  # 0.000303392
heavy.consumer_risk  # 0.000513339
heavy.probability_accept  # 0.665593
heavy.producer_risk  # 0.220007
flat.producer_risk  # 0.22008
flat.consumer_risk < 1e-12  # True
```

## 149. A cubature rule that is exact to degree seven, and correlation that changes along the field

The third-degree and fifth-degree rules of the cubature filters integrate polynomials
exactly up to degree three and five. A map whose output covariance matters needs more:
the covariance of a map of degree three involves products of degree six. The fully
symmetric rule of `seventh_degree_rule` is exact for every monomial of total degree at
most seven (tested for all 1716 monomials at `n = 6`) and not at degree eight
[EQ-MEAS-FUS-090]. It has no centre: two axis orbits `+-r_1 e_i` and `+-r_2 e_i`, the
pair orbit `+-s e_i +- s e_j` with `s^2 = (n + 4) / 2` and the triple orbit
`+-t e_i +- t e_j +- t e_k` with `t^2 = (n + 4) / 3`. The seven moment equations leave one
free radius, and `t^2 = (n + 4) / 3` is the member that works for `n = 1` to `6` with
simple rational weights; the axis radii solve a two-atom moment problem in exact
rational arithmetic. In one dimension it is the four-point Gauss-Hermite rule, with
4, 12, 32, 72, 100 and 244 points for `n = 1 .. 6` against 4096 for the tensor rule
at `n = 6`. The weights are positive up to `n = 5` and the pair weight is negative from
`n = 6`; the outer axis nodes lie far out (squared radius 96.9 at `n = 6`).
`cubature7_expectation` and `cubature7_transform` return the mean, covariance and
cross-covariance of a map of a Gaussian [EQ-MEAS-FUS-091]. For `exp(0.5 x_1 + 0.3 x_2)`,
whose mean is a closed form, the degree-seven rule is correct to five digits and the
fifth-degree rule to three; the covariance of the cubic `x_1^2 x_2 + x_3` is exact.

Stationary builders (section 111) make the correlation depend on the distance only. When
the field is smooth in one region and rough in another, `gibbs_correlation` lets the
length scale be a function `l(x)` of the position (one number or one per coordinate):
`C_ik = sqrt(2 l_i l_k / (l_i^2 + l_k^2)) exp(-(x_i - x_k)^2 / (l_i^2 + l_k^2))` in one
dimension and the product over coordinates in several [EQ-MEAS-FUS-092]. A constant
length gives the stationary squared-exponential correlation exactly. The form is the
classical Gibbs construction; what is shown here is that it is a Gram matrix of normal
densities of variance `l(x)^2 / 2`, hence positive semidefinite, and the tests integrate
that product numerically. `warped_correlation` takes a stationary correlation of warped
inputs `w(x)`, positive semidefinite for any map `w` [EQ-MEAS-FUS-093]. Both come with a
covariance version that adds a nugget and refuses a matrix that is not positive
definite. `gaussian_field_posterior` conditions a field on noisy readings at some of
its points [EQ-MEAS-FUS-094], so the effect of the builder is visible in the posterior:
with a length 0.35 on the right and 1.4 on the left and readings one unit apart, the
posterior variance halfway between two readings is 0.745 on the right and 0.0029 on the
left.

```python
import math

from uncertis.measurement import (
    cubature5_expectation,
    cubature7_expectation,
    cubature7_transform,
    gaussian_field_posterior,
    gibbs_correlation,
    gibbs_covariance,
    seventh_degree_rule,
    warped_covariance,
)

rule = seventh_degree_rule(3)
len(rule.points)  # 32
sum(rule.weights)  # 1
len(seventh_degree_rule(6).points)  # 244
mean = [0.2, -0.1, 0.3]
cov = [[1.0, 0.3, 0.2], [0.3, 0.8, -0.1], [0.2, -0.1, 0.5]]
lognormal = math.exp(0.5 * 0.2 + 0.3 * -0.1 + 0.5 * 0.412)
cubature7_expectation(lambda x: [math.exp(0.5 * x[0] + 0.3 * x[1])], mean, cov)[
    0
]  # 1.31785
cubature5_expectation(lambda x: [math.exp(0.5 * x[0] + 0.3 * x[1])], mean, cov)[
    0
]  # 1.31738
lognormal  # 1.31785
cubic = cubature7_transform(lambda x: [x[0] ** 2 * x[1] + x[2]], mean, cov)
cubic.covariance[0][0]  # 4.11872
positions = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, -2.5, 2.5]
length = lambda x: 0.35 if x[0] > 0.0 else 1.4
gibbs_correlation([0.0, 2.0], lambda x: 1.0 if x[0] < 1.0 else 3.0)[0][1]  # 0.519228
prior = gibbs_covariance([1.0] * 8, positions, length, independent_variances=[1e-4] * 8)
post = gaussian_field_posterior(prior, [0, 1, 2, 3, 4, 5], [0.0] * 6, [1e-4] * 6)
post.covariance[6][6]  # 0.00290885
post.covariance[7][7]  # 0.744581
warped_covariance([1.0, 1.0], [1.0, 2.0], lambda x: x[0] ** 2, 1.0)[0][1]  # 0.011109
```

## 150. The information of sensor and prior parameters, and a controlled nested gain estimate

Two questions about a measurement design were open. The first is how much
a record says about a parameter that sits in the observation matrix (a sensor
gain or position) or in the prior of the first state (its mean or spread), in
a linear Gaussian state-space model whose transition and covariances may carry
parameters too. `StateSpaceObservationModel` takes every one of the six objects
as a function of the parameters or as a constant. The sensitivity recursion of
the Kalman filter gains the terms of a parameter in `H` and in `P_0`
[EQ-MEAS-DES-090], and the information is the sum over the readings of the
second moment of the derivative of the innovation, propagated exactly through
the system that generates the readings, plus the trace term of the innovation
covariance [EQ-MEAS-DES-091]. It equals the dense Gaussian information of the
stacked readings, which is built without a Kalman step, to 3e-16 relative on
four cases with up to eight parameters. The score is the gradient of the
log-likelihood along one record [EQ-MEAS-DES-092]. With constant `H`, `m_0` and
`P_0` everything equals the result of the transition-and-noise model. A
parameter that enters only through a product, such as `H = theta_1 theta_2`,
gives a singular matrix, which is the exact answer.

The second question is the variance of the nested Monte Carlo estimate of the
expected information gain of a nonlinear model. The forward model is linearized
at the prior mean; the linearized experiment has a gain in closed form, and the
log density ratio of the linearized model at the same random numbers has that
gain as its exact mean [EQ-MEAS-DES-093]. Randomized quasi-Monte Carlo points
(a shifted lattice or scrambled Halton points) in the outer and the inner loop,
with a fresh randomization for each outer point, keep the mean of the inner
loop unbiased for the evidence and give an error estimate from replicates
[EQ-MEAS-DES-094]. The outer control `T - b (h - G)` has the expectation of the
plain estimator for every fixed coefficient and so leaves its upward bias, the
matched control, built from the nested statistic of the linearized model with
the same inner draws, cancels part of that bias and is exact in a linear
model but is not an unbiased control for a nonlinear one [EQ-MEAS-DES-095]. A
coefficient is estimated on an independent pilot sample so that it is fixed
for the main sample. The variance ratio to the plain estimator is measured
over seeded repetitions with the standard error of its logarithm
[EQ-MEAS-DES-096]; it is a measurement for the model and budget used, not a
rate. In the example the matched control and the Halton rule lower the variance
by a factor of about 25 and 50, with a log-ratio standard error of 0.35 to 0.4,
and the pilot control (not shown) costs more evaluations than it saves.

```python
import math
from uncertis.measurement.design import (
    NonlinearExperimentModel,
    linearize_experiment,
    nested_eig_with_control,
    nested_monte_carlo_eig,
    variance_reduction_study,
)
from uncertis.inverse.filtering import StateSpaceObservationModel

sensor = StateSpaceObservationModel(
    [[0.8]],
    [[0.5]],
    [[0.3]],
    lambda t: [[t[0]]],
    lambda t: [t[1]],
    [[1.1]],
    2,
    observation_matrix_derivatives=lambda t: ([[1.0]], [[0.0]]),
    initial_mean_derivatives=lambda t: ((0.0,), (1.0,)),
)
theta = (1.3, 0.6)
every = sensor.information(theta, 5)
last = sensor.information(theta, 5, (5,))
score = sensor.score(theta, sensor.simulate(theta, 5, seed=3))
decay = NonlinearExperimentModel(
    lambda th, d: th[0] * math.exp(-th[1] * d),
    (1.5, 0.5),
    ((0.09, 0.0), (0.0, 0.0225)),
    0.3,
)
design = (0.5, 1.0, 2.0)
lin = linearize_experiment(decay, design)
plain = nested_monte_carlo_eig(decay, design, outer=48, inner=16, seed=5)
same = nested_eig_with_control(decay, design, outer=48, inner=16, seed=5)
study = variance_reduction_study(
    decay,
    design,
    {
        "plain": {"outer": 48, "inner": 16},
        "matched": {"outer": 48, "inner": 16, "control": "matched", "coefficient": 1.0},
        "halton": {
            "outer": 12,
            "replicates": 4,
            "inner": 16,
            "outer_rule": "halton",
            "inner_rule": "halton",
            "control": "matched",
            "coefficient": 1.0,
        },
    },
    baseline="plain",
    repetitions=20,
    seed=1,
)
every[0][0]  # 3.28839
every[0][1]  # 0.217973
every[1][1]  # 0.472275
last[0][0]  # 0.940501
last[1][1]  # 0.0699331
score[0]  # 0.558838
score[1]  # -1.29748
lin.gain  # 0.527112
plain.value  # 0.384832
same.value  # 0.384832
study.row("matched").variance_ratio  # 0.0395079
study.row("halton").variance_ratio  # 0.0206297
study.row("matched").log_ratio_se  # 0.353711
```

## 151. P-boxes with unbounded cells, and a sparse grid for independent posteriors

A p-box built from a normal or an exponential law has an unbounded first or last cell,
and the finite-end operations of section 103 refused exactly those boxes for a quotient or a
general monotone map. `pbox_monotone_infinite` maps every pair of cells through a function
that is monotone in each argument (the directions are stated) and takes the function's value
at `+-inf` as its limit [EQ-MEAS-GUM-080]; a pair of ends where that limit does not exist
(`0 * inf`, `inf - inf`, `inf / inf`) is refused when a cell uses it, and a cell concentrated
at an infinite value is refused outright. `pbox_monotone_unary` does the same for a function of
one argument. With every end finite the result is the finite-end one, cell for cell.
`pbox_quotient_infinite` divides cells as intervals for a divisor with every end positive or
every end negative and a numerator of any sign [EQ-MEAS-GUM-081]; a divisor whose support
contains or touches zero is refused with the support in the message, because the cell that
reaches zero has an unbounded ratio and the box does not determine the law of the quotient.
`pbox_extremum` gives the minimum or the maximum as a p-box, independent, under any dependence
or under positive quadrant dependence [EQ-MEAS-GUM-082]. When nothing is known about the
dependence, `dependency_free_cdf_bounds` combines the Frechet inequalities at the pairs of cell
ends (the Williamson-Downs style construction, classical and not read; the derivation is in the
record) with infinite ends allowed, and `dependency_free_pbox` discretises the bounds outward
into a p-box [EQ-MEAS-GUM-083]; the dependence-free quotient needs a numerator of one sign, and section 188
bounds one whose numerator changes sign.
For the ratio of an exponential load (rate 0.8) and a uniform width on `[1, 2]` the exact
value at 1.5 is 0.824603 and the 500-cell box gives 0.812 to 0.838; adding a normal offset
to the load without dependence information gives 0.05 to 0.85 at 1.0 against 0.46 to 0.505
under independence.

When four to six independent input posteriors have to be propagated, the tensor rule of
section 131 costs `n^m` evaluations. `sparse_grid_rule` builds the Smolyak combination of
Gauss-Hermite (normal posterior) and Gauss-Legendre (uniform posterior) rules for a level `L`:
it is the Gauss rule of `L + 1` points in one input and is exact for every polynomial of total
degree at most `2 L + 1` [EQ-MEAS-GUM-084]. Its weights are partly negative, so the
variance of a model the level does not resolve can come out negative, which
`propagate_sparse_grid` reports as it is [EQ-MEAS-GUM-085]. It saves evaluations from four
inputs on (389 nodes against 4096 for six inputs at level 3) but not for three, where the
tensor rule is smaller from level 3 (69 against 64 nodes); the way to judge convergence is to
compare two levels.

```python
import math

from uncertis.stats.distributions import Exponential, Normal, Uniform
from uncertis.uq import (
    NormalPosterior,
    UniformPosterior,
    dependency_free_cdf_bounds,
    pbox_extremum,
    pbox_from_law,
    pbox_monotone_infinite,
    pbox_quotient_infinite,
    propagate_sparse_grid,
    quotient_dependency_free_bounds,
    sparse_grid_rule,
)

load = pbox_from_law(Exponential(0.8), 50)
width = pbox_from_law(Uniform(1.0, 2.0), 40)
ratio = pbox_quotient_infinite(load, width, cells=500)
load.upper[-1]  # inf
ratio.upper[-1]  # inf
ratio.cdf_bounds(1.5)[0]  # 0.812
ratio.cdf_bounds(1.5)[1]  # 0.838
1 - (math.exp(-0.8 * 1.5) - math.exp(-1.6 * 1.5)) / (0.8 * 1.5)  # 0.824603
offset = pbox_from_law(Normal(0.0, 1.0), 40)
total = pbox_monotone_infinite(offset, load, lambda a, b: a + b, cells=200)
total.lower[0]  # -inf
total.cdf_bounds(1.0)[0]  # 0.46
total.cdf_bounds(1.0)[1]  # 0.505
lowest = pbox_extremum(load, offset, operation="min", dependence="any", cells=100)
lowest.cdf_bounds(0.0)[0]  # 0.5
lowest.cdf_bounds(0.0)[1]  # 0.55
free = dependency_free_cdf_bounds(offset, load, [1.0], lambda a, b: a + b)
free.lower[0]  # 0.05
free.upper[0]  # 0.85
quotient_dependency_free_bounds(load, width, [1.5]).lower[0]  # 0.68
quotient_dependency_free_bounds(load, width, [1.5]).upper[0]  # 0.92
inputs = [NormalPosterior(0.3, 0.7), UniformPosterior(0.5, 1.5)] * 3
len(sparse_grid_rule(inputs, 3).nodes)  # 389
len(sparse_grid_rule(inputs, 3).nodes) < 4**6  # True
sparse_grid_rule(inputs, 3).terms  # 84
linear = propagate_sparse_grid(lambda *x: 2.0 + sum(x), inputs, 2)
linear.mean  # 5.9
linear.variance  # 1.72
model = lambda a, b, c, d, e, f: (
    math.exp(0.2 * a) + b * c + math.sin(d) * e / (1.0 + 0.2 * f * f)
)
level3 = propagate_sparse_grid(model, inputs, 3)
level5 = propagate_sparse_grid(model, inputs, 5)
level3.mean  # 1.57303
level5.mean  # 1.57303
level5.standard_deviation  # 0.8902
level5.evaluations  # 4541
```

## 152. A shared reference error and a quadratic term in the multichannel gain model

Two limits of the multichannel calibration are lifted. First, the standards
have reference vectors that are themselves measured, and their errors need not
be independent: a reference material shared by several standards, or a common
systematic error of the reference instrument, correlates them. Stack the
reference errors of all `n` standards into one vector with a joint covariance
`Sx` of order `n q`; any block of it, between a standard and itself or between
two standards, is allowed. Eliminating the unknown true vectors leaves the
profile `(1/2) r' S^-1 r` with `S = I kron Se + A Sx A'` and `A = I kron G`
[EQ-MEAS-CAL-080]. It needs no inverse of `Sx`, so a standard with an exact
reference is a zero block, and for a block-diagonal `Sx` it is the
errors-in-variables fit with one reference covariance for each standard. The
score and both informations are dense forms of the same two Schur complements
[EQ-MEAS-CAL-081]. The effect of the correlation is on the uncertainty: for one
quantity a shared error moves every reference by the same amount and the data
cannot tell it from a change of the offset, so it is kept in the covariance of
the coefficients and passed on to every inverse prediction [EQ-MEAS-CAL-082].
Ignoring it keeps each standard's variance but loses the common part, and the
region under-covers (0.70 against 0.96 in the seeded study of the registry).

Second, a channel can bend. With `y = G x + Q(x) + b + e` and a stated list of
products `x_k x_l` the model is linear in the gains, the quadratic coefficients
and the offset, so the fit is least squares on the augmented design and the
covariance is `Se kron (X'X)^-1` [EQ-MEAS-CAL-083]; with no products it is the
linear fit, and for one channel it reproduces the certified values of the
quadratic load-cell calibration of the NIST StRD collection to eleven digits.
The reading is inverted by Newton iteration on the weighted least-squares
condition from the linear solution, and the covariance follows from the
implicit-function theorem, with one more term for the slope of the quadratic
part [EQ-MEAS-CAL-084]. A linear fit of a curved channel is biased in the
estimate by several standard errors while the quadratic fit is not
[EQ-MEAS-CAL-085].

```python
from uncertis.measurement import (
    eiv_gain_fit,
    joint_eiv_gain_fit,
    joint_eiv_inverse_prediction,
    joint_reference_covariance,
    quadratic_gain_fit,
    quadratic_gain_inverse_prediction,
    square_terms,
)

x = [0.14, 1.2, 2.07, 3.18, 4.21, 5.4]
y = [
    (0.56, -0.37),
    (2.13, -0.82),
    (4.65, -1.51),
    (6.08, -2.46),
    (8.3, -2.79),
    (10.3, -3.77),
]
se = ((0.04, 0.01), (0.01, 0.05))
sx = joint_reference_covariance(0.02, 6, 1, shared=((0.05,),))
joint = joint_eiv_gain_fit(x, y, sx, se)
blocks = eiv_gain_fit(x, y, 0.07, se)
inv = joint_eiv_inverse_prediction(joint, (3.1, -1.3), ((0.04, 0.0), (0.0, 0.05)))
joint.gain[0][0]  # 1.8866
joint.gain[1][0]  # -0.655496
joint.covariance[1][1] ** 0.5  # 0.489141
blocks.covariance[1][1] ** 0.5  # 0.399857
inv.x[0]  # 1.53108
inv.u_x[0]  # 0.259133

xq = [float(i) for i in range(-4, 5)]
yq = [-4.881, -3.871, -2.769, -1.236, 0.409, 2.295, 4.48, 6.926, 9.506]
qfit = quadratic_gain_fit(xq, yq, square_terms(1))
qinv = quadratic_gain_inverse_prediction(qfit, (4.0,), ((0.0025,),))
qfit.quadratic[0][0]  # 0.120145
qfit.gain[0][0]  # 1.79947
qinv.x[0]  # 1.7848
qinv.u_x[0]  # 0.0238188
qinv.iterations  # 4
```

## 153. Mixed-level aberration and nonregular minimum-aberration designs

The generalized word-length pattern of `measurement.design.factorial.word_length_pattern` is defined for factors with two levels. `measurement.design.factorial.mixed_aberration` extends it to factors with two, three or more levels. Each factor with `s` levels gets `s - 1` orthonormal contrasts (mean zero, mean square one over the levels). For a set of factors, the sum over the runs of a product of one contrast per factor plays the part of the J-characteristic, and `A_s` is the total of the squared sums over all sets of `s` factors and all contrast choices, divided by `n^2` [EQ-MEAS-DOE-100]. For two levels the single contrast is `-1, +1` and the pattern is the one of the two-level module. The pattern does not depend on the contrasts or on how the levels are labelled: with `w_j = s_j [x_ij = x_i'j] - 1` for a pair of runs, `A_s` is `n^-2` times the sum over pairs of runs of the elementary symmetric polynomial of degree `s` of the `w_j`, which uses only which entries coincide (derived here, [EQ-MEAS-DOE-101]). The same form gives the exact fractions and the total identity `n^2 (1 + sum A_s) = (prod s_j) sum m_g^2`. For a regular `p`-level fraction `A_s` counts every nonzero word of the defining subgroup of length `s`, so it is `p - 1` times the ordinary count of words `{w, 2w, ...}`.

The second part constructs nonregular two-level designs. A Hadamard matrix of order `N` (Sylvester doubling, the Paley constructions or a doubling of a smaller one, each verified by `H H' = N I`) with one column normalized to ones leaves `N - 1` balanced, orthogonal columns [EQ-MEAS-DOE-102]. Choosing `k` of them with the lexicographically smallest pattern `(A_1, ..., A_k)` gives a minimum-aberration design from that matrix. The product of columns is the XOR of their bit masks, so a subset costs `2^k` operations [EQ-MEAS-DOE-103]. When the subsets are too many a swap search with random restarts is used; it is a heuristic [EQ-MEAS-DOE-104]. The 16-run Sylvester matrix only gives regular fractions, so the nonregular designs come from orders such as 12, 20, 24, 28 and 36.

```python
from uncertis.measurement.design import (
    hadamard_matrix,
    minimum_aberration_hadamard,
    mixed_word_length_pattern,
)

l9 = [[a, b, (a + b) % 3, (a + 2 * b) % 3] for a in range(3) for b in range(3)]
mixed = [
    [a, b, c, (a + b + c) % 2] for a in range(2) for b in range(3) for c in range(2)
]
fit9 = mixed_word_length_pattern(l9, [3, 3, 3, 3])
fit12 = mixed_word_length_pattern(mixed, [2, 3, 2, 2])
fit9.strength  # 2
float(fit9.exact_pattern[2])  # 8
fit12.strength  # 2
float(fit12.exact_pattern[3])  # 0.888889
sum(fit12.pattern)  # 1
best = minimum_aberration_hadamard(hadamard_matrix(12), 5)
float(best.pattern[2])  # 1.11111
float(best.pattern[3])  # 0.555556
best.optimal_count  # 396
len(best.distinct_patterns)  # 2
sixteen = minimum_aberration_hadamard(hadamard_matrix(16), 8)
float(sixteen.pattern[3])  # 14
float(sixteen.pattern[7])  # 1
swap = minimum_aberration_hadamard(hadamard_matrix(20), 6, method="exchange", seed=3)
float(swap.pattern[3])  # 0.92
swap.examined  # 3296
```

## 154. A sine fit with an unknown frequency and a clock error that is not white

The sine fit of an earlier section knows the frequency and fits three linear
parameters. When the frequency is itself uncertain, `fit_sine_unknown_frequency`
fits `c + p sin(w t) + q cos(w t)` in four parameters. It starts from the
three-parameter fit at a first guess of `w`, then takes Gauss-Newton steps
`J' J delta = J' r`, halving a step that would raise the sum of squares
[EQ-MEAS-SIG-120]. The guess has to lie within a fraction of the resolution
`2 pi / (N dt)` of the record: the iteration refines a frequency, it does not
search for one. `sine_fit_frequency_covariance` gives the Fisher information
`J' J / s^2` and the covariance `s^2 (J' J)^-1`, together with the covariance
of the same three amplitude parameters when `w` is known and the ratio of the
two (the inflation, never below one), because not knowing the frequency costs
the most in the phase term [EQ-MEAS-SIG-121]. In the record below the
variance of the cosine term is 3.5 times the known-frequency value.

The second question is a clock whose error is autocorrelated. If the samples
are taken at `t_n + d_n` with `d` an AR(1) sequence of standard deviation `s_d`
and coefficient `rho`, the samples move by `f'(t_n) d_n` to first order and the
fitted parameters by `L D d`, so their covariance is `L D C D L'` with
`C = s_d^2 rho^|i - j|` [EQ-MEAS-SIG-122]. `sine_fit_ar1_clock_effect` returns
it for the three- or the four-parameter fit, with independent measurement
noise added if asked, and it reduces to the white-jitter and the common-delay
results of `sine_fit_timing_effect` at `rho = 0` and `rho = 1`. Correlation in
the clock matters: the same 1 ms standard deviation gives a phase uncertainty
2.5 times larger at `rho = 0.9` than for white jitter, and the frequency
uncertainty more than doubles. At `rho = 1` the clock is one delay, which moves only the
phase by `w d`. A linear drift of the instants is the opposite limit: the
four-parameter fit returns `w (1 + r)` exactly, so a fitted frequency carries
the clock rate along with the signal's [EQ-MEAS-SIG-123].

```python
import math
from uncertis.measurement import (
    fit_sine_unknown_frequency,
    sine_fit,
    sine_fit_ar1_clock_effect,
    sine_fit_frequency_covariance,
)

times = [0.01 * n for n in range(40)]
omega = 2 * math.pi * 3.3 / 0.4
y = [0.5 + 1.2 * math.sin(omega * t + 0.4) for t in times]
fit = fit_sine_unknown_frequency(times, y, 1.03 * omega)
fit.omega / omega  # 1
fit.iterations  # 5
fit.amplitude  # 1.2
fit.phase  # 0.4
unc = sine_fit_frequency_covariance(
    times, 1.2 * math.cos(0.4), 1.2 * math.sin(0.4), omega, 0.2
)
unc.standard_deviations[3]  # 0.338725
unc.inflation[2]  # 3.53485
lin = sine_fit(times, y, [omega])
lin.amplitudes[0]  # 1.2
white = sine_fit_ar1_clock_effect(times, omega, 1.2, 0.4, 0.001, 0.0)
red = sine_fit_ar1_clock_effect(times, omega, 1.2, 0.4, 0.001, 0.9)
white.covariance_polar_timing[1][1] ** 0.5  # 0.0199748
red.covariance_polar_timing[1][1] ** 0.5  # 0.0508765
white.covariance_polar_timing[2][2] ** 0.5 / omega  # 0.00173630
red.covariance_polar_timing[2][2] ** 0.5 / omega  # 0.00404659
delay = sine_fit_ar1_clock_effect(times, omega, 1.2, 0.4, 0.001, 1.0)
delay.covariance_polar_timing[1][1] ** 0.5  # 0.0518363
(omega * 0.001)  # 0.0518363
```

## 155. A band for the difference of two groups of curves, and a global test of equal mean curves

Section 128 gave a simultaneous band for the mean of one group of curves on a common grid. Two groups of curves, such as the response curves of an instrument before and after a repair, raise the next question: where does the difference of the two mean curves lie, and is there any difference at all? `mean_difference_band` answers the first. At each grid point it forms the difference of the group means and its Welch standard error, which allows unequal group sizes and unequal covariances, and it takes the band `d +- c se` [EQ-MEAS-INT-080]. The constant `c` is the quantile of the maximum over the grid of the studentized deviation, simulated by a seeded multiplier bootstrap with independent multipliers in the two groups, either studentized in every draw (the wild option) or as the maximum of a correlated normal vector [EQ-MEAS-INT-081]. The band is wider than the pointwise band, which covers the whole difference curve far less often than its nominal level (0.735 against 0.975 in the example of the registry), and the pointwise and Bonferroni constants come back beside it. If the second group is a known constant curve, passed as `reference`, the band is the one-sample band shifted by that curve and has the same constant for the same seed.

`functional_permutation_test` asks whether the two mean curves are equal at all. It computes the Welch `t` at every grid point, summarizes the curve by its maximum absolute value and by the trapezoid integral of its square [EQ-MEAS-INT-082], and finds the p-value of each by permuting the group labels of the pooled curves: all assignments when there are at most `max_exact` of them, and a seeded sample otherwise [EQ-MEAS-INT-083]. The maximum is sharper against a narrow difference and the integrated statistic against a broad one; both are available from the same permutations, but choose one before looking at the data.

```python
import math
import random
from uncertis.measurement import (
    functional_permutation_test,
    mean_difference_band,
    simultaneous_mean_band,
)

rng = random.Random(7)


def curves(n, sd, shift):
    out = []
    for _ in range(n):
        a, b = rng.gauss(0, 1), rng.gauss(0, 1)
        out.append(
            [
                shift[j]
                + sd
                * (
                    0.6 * (a * math.cos(0.7 * j) + b * math.sin(0.4 * j))
                    + 0.4 * rng.gauss(0, 1)
                )
                for j in range(6)
            ]
        )
    return out


before = curves(18, 1.0, [0.5 * math.sin(0.6 * j) for j in range(6)])
after = curves(31, 2.4, [0.0] * 6)
band = mean_difference_band(before, after, draws=1000, seed=3)
one = simultaneous_mean_band(before, draws=1000, seed=3)
ref = [0.1 * j for j in range(6)]
against = mean_difference_band(before, reference=ref, draws=1000, seed=3)
test = functional_permutation_test(before[:5], after[:6], grid=[0, 1, 2, 3, 4, 5])
band.critical_value  # 2.54395
max(band.pointwise_values)  # 2.0267
band.bonferroni_value  # 2.78876
band.difference[3]  # 0.0943567
band.standard_error[3]  # 0.370019
band.degrees_of_freedom[3]  # 38.135
abs(against.critical_value - one.critical_value) < 1e-12  # True
abs(against.difference[3] - (one.mean[3] - ref[3])) < 1e-12  # True
test.max_statistic  # 1.71215
test.integrated_statistic  # 5.50765
test.p_max  # 0.443723
test.p_integrated  # 0.422078
test.n_permutations  # 462
```

## 156. A shared frailty for interval-censored records, and a checked policy with an imperfect check

The interval-censored Weibull fit of section 104 treats the instruments as independent. Instruments of one lot, laboratory or site often go out of tolerance together more than that allows, and a multiplicative frailty `Z` shared by the instruments of a group expresses it: given `Z` the cumulative hazard is `Z (t / eta)^beta`, and `Z` has a gamma law of mean one and variance `theta`. The marginal likelihood of a group is the expectation of the product of its conditional record terms over `Z`. Writing every interval term as a difference of two exponentials and using the Laplace transform of the gamma law turns the expectation into a signed sum of `2^m` terms `(1 + theta s)^(-1/theta - k)`, `m` being the number of finite-interval records of the group and `k` the number of exact times [EQ-MEAS-TRC-070]. At `theta = 0` it is the ordinary interval-censored likelihood, and it tends to it linearly in `theta`. `fit_frailty_weibull` maximizes it in the logarithms of the scale, the shape and the variance with analytic scores [EQ-MEAS-TRC-071]; the scale and shape are conditional on the frailty, so the marginal survival of a new instrument is `fit.survival(t) = (1 + theta H(t))^(-1/theta)`. When the data show no shared frailty the maximum is at the boundary `theta = 0` and the fit is reported as that of the ordinary model with `at_boundary`. The sum loses digits when the intervals are narrow, so a group with more than sixteen interval records, or whose terms cancel by more than seven digits, is refused with a message.

The checked policy of section 143 assumed that a check always finds a failure that has happened and that a replacement takes no time. With a probability `p` that a check finds a failure, independently at each check after it, and a downtime `d_d` after a detected failure and `d_p` after the replacement at the age, the recursion `G_j = (1 - p) G_{j-1} + S((j-1) tau) - S(j tau)` gives the probability that a failure is found at the check `j` as `p G_j`, and the expected operating length, the undetected time and the expected cost of a cycle follow [EQ-MEAS-TRC-072]. The cost rate is the expected cost over the expected length including the downtime, and `optimal_imperfect_checked_age` searches the age [EQ-MEAS-TRC-073]. At `p = 1` and no downtime the rate and the optimum are those of section 143. The rate has a kink at every multiple of the check interval, and when the two downtimes differ it also jumps there, because the check at the age counts as a check; the minimizer is then the limit from the left, which `at_check` flags. With `p = 0` nothing is gained by replacing early and the search is refused.

```python
import math
import random

from uncertis.measurement import (
    ImperfectCheckCosts,
    IntervalOotRecord,
    fit_frailty_weibull,
    fit_interval_weibull,
    imperfect_checked_cost_rate,
    imperfect_checked_cycle,
    optimal_imperfect_checked_age,
)

rng = random.Random(5)
checks = [0.5 * k for k in range(1, 9)]


def bracket(t):
    low = 0.0
    for c in checks:
        if t <= c:
            return IntervalOotRecord(low, c)
        low = c
    return IntervalOotRecord(low, math.inf)


# 40 sites of 3 instruments; each site has its own gamma frailty of variance 0.6
groups = []
for _ in range(40):
    z = rng.gammavariate(1 / 0.6, 0.6)
    groups.append(
        [
            bracket(2.0 * (-math.log(1.0 - rng.random()) / z) ** (1 / 1.8))
            for _ in range(3)
        ]
    )
fit = fit_frailty_weibull(groups)
plain = fit_interval_weibull([r for g in groups for r in g])
fit.theta  # 0.471107
fit.beta  # 1.77536
plain.beta  # 1.44357
fit.lr_statistic  # 15.6622
fit.survival(2.0)  # 0.430293
costs = ImperfectCheckCosts(2.0, 10.0, 3.0, 0.2, 0.1, 4.0)
imperfect_checked_cost_rate(0.9, 0.3, 1.0, 2.0, 2.5, costs)  # 3.78707
imperfect_checked_cost_rate(0.9, 0.3, 0.6, 2.0, 2.5, costs)  # 3.78137
imperfect_checked_cycle(0.9, 0.3, 0.6, 2.0, 2.5, costs).undetected  # 0.0227453
best = optimal_imperfect_checked_age(0.3, 0.6, 2.0, 2.5, costs)
best.age  # 0.9
best.cost_rate  # 3.7801
```

## 157. Importance sampling for the nested inner loop, and the information of a noise that depends on the parameters

The nested Monte Carlo estimate of the expected information gain draws, for each
outer pair of a parameter and a reading, fresh parameters from the prior and
averages the likelihood over them. When the reading is informative the
likelihood sits in a small part of the prior, a few draws carry the whole mean,
and the logarithm of that mean makes the estimate too large. `laplace_proposal`
replaces the prior draws by draws from a Gaussian fitted to the posterior of the
reading: damped Gauss-Newton steps on the negative log posterior kernel from the
prior mean give the mode, and the covariance is the inverse of the prior
precision plus `J' R^-1 J` at the mode [EQ-MEAS-DES-100]. The weights
`L p / q` have the evidence as their exact mean for any proposal that depends on
the reading only, so a poor fit costs efficiency and not bias; the effective
sample size of the normalised weights shows how poor it is
[EQ-MEAS-DES-101]. In a linear-Gaussian model the proposal is the posterior,
every weight equals the evidence, and one inner draw is exact. With the prior as
the proposal the estimate equals `nested_monte_carlo_eig` for the same seed
[EQ-MEAS-DES-102]. The reduction is measured, not assumed:
`importance_reduction_study` repeats each proposal over independent seeded
streams and reports the bias against a reference gain, the variance and the
ratio of variances with the standard error of its logarithm
[EQ-MEAS-DES-103]. The Laplace loop costs more model evaluations per estimate,
so compare the ratio at equal cost.

The second question is the information of a measurement whose standard
deviation depends on the parameters, as it does when the error is a fraction of
the reading. For independent Gaussian readings each reading adds
`g_mu g_mu' / sigma^2 + 2 g_sigma g_sigma' / sigma^2`, a mean part and a
variance part, and the second is zero exactly when the spread does not depend on
the parameters [EQ-MEAS-DES-104]. If the spread is a function of the mean, the
mean part is multiplied by `1 + 2 s_mu^2` [EQ-MEAS-DES-105]. The information
equals the dense information of the joint Gaussian density; the score has mean
zero and covariance equal to the information [EQ-MEAS-DES-106]; and
`best_heteroscedastic_design` picks the D or A optimal multiset of candidate
points by exhaustive enumeration [EQ-MEAS-DES-107]. In the example a noise of
20 percent of the reading moves the best four readings from `(0, 0, 2, 2)` to
`(0, 0, 4, 4)`.

```python
import math
from uncertis.measurement.design import (
    HeteroscedasticModel,
    NonlinearExperimentModel,
    best_heteroscedastic_design,
    heteroscedastic_information,
    importance_reduction_study,
    laplace_proposal,
    nested_eig_importance,
    nested_monte_carlo_eig,
    noise_of_mean,
)

decay = NonlinearExperimentModel(
    lambda th, d: th[0] * math.exp(-th[1] * d),
    (1.5, 0.5),
    ((0.09, 0.0), (0.0, 0.0225)),
    0.2,
)
design = (0.0, 1.0, 2.0)
fit = laplace_proposal(decay, design, (1.45, 0.95, 0.55))
plain = nested_monte_carlo_eig(decay, design, outer=40, inner=8, seed=5)
prior = nested_eig_importance(
    decay, design, outer=40, inner=8, proposal="prior", seed=5
)
laplace = nested_eig_importance(decay, design, outer=40, inner=8, seed=5)
study = importance_reduction_study(
    decay, design, outer=40, inner=4, repetitions=20, seed=3
)
cv_model = noise_of_mean(
    lambda th, d: th[0] * math.exp(-th[1] * d),
    lambda mu, phi, d: 0.2 * mu,
    mean_parameters=2,
)
constant = HeteroscedasticModel(
    lambda th, d: th[0] * math.exp(-th[1] * d), lambda th, d: 0.2, 2
)
points = (0.0, 0.5, 1.0, 2.5, 4.0)
cv = heteroscedastic_information(cv_model, (1.3, 0.45), points)
flat = heteroscedastic_information(constant, (1.3, 0.45), points)
candidates = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0)
best_cv = best_heteroscedastic_design(cv_model, (1.3, 0.45), candidates, 4)
best_flat = best_heteroscedastic_design(constant, (1.3, 0.45), candidates, 4)
fit.mean[0]  # 1.47972
fit.mean[1]  # 0.485897
fit.converged  # True
plain.value  # 1.18786
prior.value  # 1.18786
laplace.value  # 1.05028
laplace.mean_effective_sample_size  # 7.76407
study.rows[0].variance  # 0.157666
study.rows[1].variance  # 0.0344245
study.rows[1].variance_ratio  # 0.218338
cv.mean_part[0][0]  # 73.9645
cv.variance_part[0][0]  # 5.91716
cv.total[0][0]  # 79.8817
flat.total[0][0]  # 54.423
best_cv.points  # (0.0, 0.0, 4.0, 4.0)
best_cv.value  # 10.2258
best_flat.points  # (0.0, 0.0, 2.0, 2.0)
best_flat.value  # 7.93507
```

## 158. An attitude between sampled quaternions, and the second order for errors that are not small

A frame is often known only at sample times, as unit quaternions with small
errors, and the attitude between two samples is the spherical linear
interpolation `exp(s log(q_2 q_1^-1)) q_1`, a rotation at constant angular rate
along the shorter arc [EQ-MEAS-TIME-080]. `SampledAttitude` holds the
quaternions, the times and the joint covariance of the small-angle errors of
all samples, so neighbouring samples may be correlated, and
`interpolate_attitude` returns the interpolated quaternion and the covariance of
its error to first order [EQ-MEAS-TIME-081]. The error of the interpolated
attitude is a linear map `A_1 theta_1 + A_2 theta_2` of the errors of the two
neighbouring samples, built from the left and right Jacobians of the rotation
group. At a sample time the map is the identity on that sample, so the
covariance equals the sample covariance, and for a constant-rate rotation whose
errors keep it a constant-rate rotation it equals the covariance of the
polynomial attitude of `attitude_trajectory`, given by
`attitude_error_covariance`. An uncertain pitch or roll rate bends the path and
the two models then differ, as they should. `rotate_interpolated` passes the
covariance to the static first-order function.

When the errors are not small the first-order covariance is too small or too
large by a relative amount of the order of the square of the angle standard
deviations. `rotate_at_time_second_order` expands the rotated vector of a
polynomial attitude as a polynomial of degree three in the Gaussian errors of
the Z-Y-X angles (and of the vector) and keeps the mean to degree two and the
covariance to degree four [EQ-MEAS-TIME-082]; the correction has a mean shift
that the first order lacks. `compose_attitude_uncertainty` does the same for the
rotation-vector error of two composed uncertain rotations, with the series of
the group for `log(exp a exp b)`, and gives the mean `E[a x b] / 2` that appears
when the two links are correlated [EQ-MEAS-TIME-083]. The second-order
covariance of an interpolated attitude is not provided, and the composition
gives the error of the rotation, not of a vector rotated through it; use
`propagate_through_links` for the vector.

```python
from uncertis.measurement import (
    AttitudePolynomial,
    FramedVector,
    Quaternion,
    SampledAttitude,
    compose_attitude_uncertainty,
    interpolate_attitude,
    rotate_at_time_second_order,
    rotate_interpolated,
    slerp,
)

q0 = Quaternion.from_euler_zyx(0.3, -0.2, 0.5)
q1 = Quaternion.from_euler_zyx(1.1, 0.4, -0.3)
sigma = 0.01
errors = tuple(
    tuple(sigma**2 * (1.0 if i == j else 0.0) * (1.0 + i) for j in range(3))
    for i in range(3)
)
samples = SampledAttitude.independent(
    "body", "ned", (0.0, 2.0), (q0, q1), (errors, errors)
)
mid = interpolate_attitude(samples, 1.0)
node = interpolate_attitude(samples, 2.0)
tip = rotate_interpolated(samples, FramedVector((1.2, -0.7, 0.5), "body", "m"), 1.0)
attitude = AttitudePolynomial(
    "body",
    "ned",
    ((0.4, 0.15), (0.3, -0.1), (-0.5, 0.2)),
    tuple(
        tuple(0.12**2 * (1.0 if i == j else 0.0) for j in range(6)) for i in range(6)
    ),
    1.0,
)
second = rotate_at_time_second_order(
    attitude, FramedVector((1.2, -0.7, 0.5), "body", "m"), 2.5
)
link = tuple(
    tuple(0.2**2 * (1.0 if i == j else 0.0) for j in range(6)) for i in range(6)
)
chain = compose_attitude_uncertainty(q0, q1, link)

slerp(q0, q1, 0.5).w  # 0.928907
mid.fraction  # 0.5
mid.covariance[0][0]  # 5.45238e-05
mid.covariance[2][2]  # 0.00015693
node.covariance[2][2]  # 0.0003
tip.covariance[0][0]  # 3.72076e-05
second.mean_shift[0]  # -0.06645
second.first_order_covariance[0][0]  # 0.0136592
second.covariance[0][0]  # 0.0167842
second.relative_covariance_correction  # 0.0837677
chain.first_order_covariance[0][0]  # 0.08
chain.covariance[0][0]  # 0.0797333
```

## 159. Scores with correlated stated uncertainties, and nested layouts of any depth

Laboratories that calibrate against one reference standard report results whose
stated uncertainties are not independent: the joint covariance `U` of the results
has off-diagonal entries. `stated_covariance` builds `U = D R D` from stated
correlations and `shared_standard_covariance` from standards shared by groups of
laboratories, in which the shared part appears in every laboratory of the group
[EQ-MEAS-MSA-070]. The generalized-least-squares consensus of `S = U + tau^2 I`
has variance `1 / 1' S^-1 1`, weights `S^-1 1 / 1' S^-1 1` that may be negative,
and, for every laboratory, a covariance with the consensus equal to that same
variance. The correlation therefore changes the uncertainty of the consensus a
great deal (here 0.0458 against 0.0262 for the analyst who treats the stated
uncertainties as independent) and its value (10.251 against 10.156), but it drops
out of the difference between a laboratory and the consensus it helped form:
`Var(x_i - mu) = U_ii - 1 / 1' S^-1 1`, so a standard shared by all laboratories
does not enter the denominator of `zeta` and `E_n` at all [EQ-MEAS-MSA-071].
`joint_scores` returns `z`, `zeta` and `E_n` of every laboratory with the
covariance and the variance it used, against the consensus, against a linear
consensus with other weights, or against an external value with stated
covariances; with a diagonal `U` the scores are those of `proficiency_scores` fed
with `participant_covariance`. `include_dark=True` adds `tau^2` to the variance of
the laboratory's own result, which is the exact variance of the deviation under
the model; the default is the stated-uncertainty convention, and a laboratory
whose variance is then not positive gets `nan` and a note. With the true
covariance `zeta` is standard normal for every laboratory; the seeded study shows
it, and shows that the formula that ignores the covariance is conservative
(coverage 0.993 for laboratory 3 against the nominal 0.95)
[EQ-MEAS-MSA-072].

The second part is a gauge study with more than three stages, for example a day,
a run, a part and a reading, with any number of children per unit.
`fit_nested_depth_reml` takes nested lists of any depth `s >= 2` and fits the `s`
variances by restricted maximum likelihood. The restricted likelihood is evaluated
in one pass over the tree [EQ-MEAS-MSA-073], the score and the expected
information from the unit sums of the inverse of one group block
[EQ-MEAS-MSA-074], and the variances by Fisher scoring on the log scale with the
boundary rule of the three-stage fit; the Wald intervals are on the log scale and
the covariance of the estimates is returned [EQ-MEAS-MSA-075]. A layout in which
every unit of a stage has one child cannot separate that stage from the next, the
information is singular, and the fit says so instead of giving an interval. At
two and three stages the fit equals `fit_nested_reml`; for a balanced layout with
interior estimates it equals the moment estimators; `nested_depth_reml_study`
measures bias and coverage by seeded simulation [EQ-MEAS-MSA-076].

```python
from uncertis.measurement import (
    fit_nested_depth_reml,
    joint_consensus,
    joint_score_study,
    joint_scores,
    shared_standard_covariance,
    stated_covariance,
)

x = [10.12, 10.31, 9.95, 10.48, 10.05, 10.62]
u_own = [0.05, 0.08, 0.06, 0.10, 0.05, 0.09]
groups = ["A", "A", "A", "B", "B", None]
cov = shared_standard_covariance(u_own, {"A": 0.08, "B": 0.05}, groups)
independent = joint_consensus(x, stated_covariance(u_own))
shared = joint_consensus(x, cov)
scores = joint_scores(x, cov, 0.2)
study = joint_score_study(cov, replications=4000, seed=3)
data = [
    [[[12.33, 9.8], [8.39, 8.86]], [[8.07, 6.73], [8.92]]],
    [[[10.41, 10.26, 9.98], [13.01, 14.04]], [[10.81, 11.08], [10.2, 10.2]]],
    [[[10.92, 13.57], [13.43, 13.48, 14.87]], [[14.23], [16.08, 14.22]]],
    [[[10.51, 10.15], [8.9, 7.43]], [[9.67, 9.69, 9.5], [12.41]]],
]
layout = fit_nested_depth_reml(data)
independent.mu  # 10.1558
independent.u_mu  # 0.0261938
shared.mu  # 10.2510
shared.u_mu  # 0.0457736
shared.weights[4]  # 0.372485
scores.scores[2].variance  # 0.00790477
scores.scores[2].zeta  # -3.38536
scores.scores[5].zeta  # 4.76203
scores.scores[5].zeta_decision  # 'unsatisfactory'
study.coverage_joint[2]  # 0.95375
study.coverage_independent[2]  # 0.993
layout.n_readings  # 32
layout.estimates[0]  # 3.80111
layout.estimates[1]  # 0.0544964
layout.estimates[2]  # 1.84536
layout.estimates[3]  # 0.790774
layout.boundary  # ()
layout.lower[2]  # 0.544180
layout.upper[2]  # 6.25780
layout.mean  # 11.0322
layout.converged  # True
```

## 160. One-sided and Bernoulli e-processes, and random slopes in the unbalanced power simulation

The universal-inference e-process of a normal mean with unknown variance tests
the simple null `mu = mu_0`. It is not valid for the composite null `mu <= mu_0`:
below the boundary it rejects, and in the example below it crossed `1/alpha` in
281 of 300 sequences drawn from `N(-1, 1)`. `one_sided_t_e_process` maximises
the likelihood over the whole one-sided null in the denominator, which gives the
closed form `log E_n = A_n + (n/2) log(2 pi e V_n / n)` with `V_n = SS_n + n
max(xbar_n - mu_0, 0)^2` [EQ-MEAS-PLAN-090]. The value is bounded by the
likelihood-ratio martingale at every law of the null, so the time-uniform type I
error is at most `alpha` over the composite null, and it never exceeds the
two-sided value; it equals it while the running mean is on the alternative side,
so the anytime p-value of the example is the same for both. The one-sided process
pays nothing in power in that case and gains validity. The Bernoulli process
`bernoulli_e_process` uses the posterior mean of a Beta prior as the predictable
rate, so its numerator is the Beta-binomial marginal of the path and the e-value
depends on the readings only through the count and the number of successes
[EQ-MEAS-PLAN-091]. That makes the time-uniform crossing probability, the first
crossing time and the exact power against a shifted rate a recursion over the
number of successes [EQ-MEAS-PLAN-092]; the tests check it against the sum over
all `2^12` paths and the seeded studies against it within four standard errors.
In the example a rate of 0.75 against the null `p <= 0.5` is detected by horizon
60 with probability 0.891 and a mean crossing time of 28.3 readings, and the
simple null has a type I error of 0.082 at horizon 12 and `alpha` 0.2 with
`E[E_12] = 1`.

The unbalanced mixed-model power simulation gains a random slope on the visit
index and separate variance components in each arm. `ArmVariance` holds the
standard deviations of the intercept, the slope and the residual and the
correlation of the intercept and the slope; the information of the generalised
least squares fit uses the Woodbury identity written so that a zero slope
variance is allowed [EQ-MEAS-PLAN-093]. With zero slope variance and equal arms
the contrast variance is that of the random-intercept design, and the simulation
reproduces `simulate_unbalanced_mixed_power` with `analysis="known"` draw for
draw. The exact power of the Wald test and its simulation with a missing-at-random
dropout follow [EQ-MEAS-PLAN-094]; the analysis uses the true variance components,
so a REML analysis with estimated slope variances is a separate question. A slope
variance raises the variance of the contrast, which the first expression below
shows against the same design without a slope.

```python
from uncertis.measurement.design import (
    ArmVariance,
    MarDropout,
    bernoulli_e_process,
    bernoulli_exact_crossing,
    one_sided_t_e_process,
    random_slope_contrast_variance,
    random_slope_known_variance_power,
    simulate_bernoulli_study,
    simulate_one_sided_t_study,
    simulate_random_slope_power,
    universal_t_e_process,
)

readings = [0.8, 1.4, 0.3, 1.9, 1.1, 1.6, 0.9, 1.7, 1.2, 1.5]
pooled = one_sided_t_e_process(readings, null_mean=0.0, alternative="greater")
two_sided = universal_t_e_process(readings, null_mean=0.0)
pooled.stop_index  # 7
pooled.anytime_p_value  # 0.00112802
pooled.anytime_p_value == two_sided.anytime_p_value  # True
below = simulate_one_sided_t_study(-1.0, 0.0, 1.0, 40, replications=300, seed=2)
below.rejection_rate  # 0.0
below.two_sided_rejection_rate  # 0.936667
shifted = simulate_one_sided_t_study(0.6, 0.0, 1.0, 60, replications=600, seed=4)
shifted.rejection_rate  # 0.695
shifted.mean_stop  # 33.4101

wins = [1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1]
bern = bernoulli_e_process(wins, null_rate=0.5, alternative="greater")
bern.stop_index  # 16
bern.anytime_p_value  # 0.00301600
exact = bernoulli_exact_crossing(0.75, 0.5, 60, alternative="greater")
exact.crossing_probability  # 0.891253
exact.mean_stop  # 28.3376
null = bernoulli_exact_crossing(0.5, 0.5, 12, alpha=0.2)
null.crossing_probability  # 0.0820312
null.expected_e_value  # 1
study = simulate_bernoulli_study(0.75, 0.5, 60, replications=800, seed=5)
study.rejection_rate  # 0.87875

control = ArmVariance(
    sigma_between=0.9, sigma_within=1.2, sigma_slope=0.5, correlation=0.4
)
treated = ArmVariance(
    sigma_between=1.4, sigma_within=0.8, sigma_slope=0.7, correlation=-0.3
)
sizes_control = [3, 5, 4, 2, 6]
sizes_treated = [4, 4, 5, 3, 6, 2]
random_slope_contrast_variance(
    sizes_control, sizes_treated, control, treated
)  # 0.681347
random_slope_contrast_variance(
    sizes_control, sizes_treated, ArmVariance(0.9, 1.2)
)  # 0.441112
random_slope_known_variance_power(
    sizes_control, sizes_treated, control, treated, 1.1
)  # 0.265715
run = simulate_random_slope_power(
    sizes_control,
    sizes_treated,
    control,
    treated,
    1.1,
    trend=-0.2,
    replications=2000,
    seed=47,
)
run.power.power  # 0.267
run.mean_estimate  # 1.08983
dropped = simulate_random_slope_power(
    sizes_control,
    sizes_treated,
    control,
    treated,
    0.0,
    trend=0.3,
    dropout=MarDropout(-1.2, 0.4, 0.3),
    replications=1500,
    seed=31,
)
dropped.power.power  # 0.052
dropped.mean_observations  # 27.3407
```

## 161. A two-sided CUSUM under autocorrelated readings, and an EWMA limit that allows for the baseline it was estimated from

The two-sided CUSUM keeps an upper and a lower statistic, and under AR(1)
readings the pair is not a Markov chain: it needs the last reading too, so the
state has three coordinates. When the readings live on the integers as a finite
Markov chain that state is finite and the run length is exact. The lattice
analogue of an AR(1) process repeats the last reading with probability `phi`
and draws a fresh one otherwise (a classical construction, not read here; its
correlation `phi^t` at lag `t` is checked as exact fractions), and
`cusum_lattice_dar1_arl` solves the chain in rational arithmetic
[EQ-MEAS-QC-080]. The run length is not monotone in `phi` for every law, so do
not assume that more dependence always shortens it; `cusum_lattice_dar1_limit`
returns the smallest integer threshold that reaches a target. For Gaussian
readings `cusum_two_sided_arl_ar1` follows the two statistics on the cells of
`cusum_two_sided_arl` together with equal-width cells of the last reading,
every cell edge cutting the next reading, so each interval between cuts goes to
one successor cell [EQ-MEAS-QC-081]. At `phi = 0` it equals the independent
chain to rounding. For `phi != 0` it is an approximation that converges with
the grids and is a few percent off at small grids, so refine the grids until the
result stops moving and compare with `cusum_two_sided_run_length_study`, which
simulates the chart on the readings or on the residuals of a fitted AR(1).

For a known coefficient the residuals `e_t = (z_t - phi z_{t-1}) / sqrt(1 -
phi^2)` are independent, so the in-control run length of the chart of residuals
is the independent one whatever `phi` is, and a persistent shift is seen first
as `delta` and afterwards only as `delta (1 - phi) / sqrt(1 - phi^2)`;
`cusum_two_sided_residual_arl` is the two-stage independent chain
[EQ-MEAS-QC-082]. A coefficient that is wrong has no formula and is simulated.
`cusum_two_sided_limit_ar1` finds the threshold for a target run length by a
root search on the grid chain [EQ-MEAS-QC-083].

An EWMA chart standardizes with a mean and a standard deviation from `m`
in-control readings. Given them the chart behaves as the known-baseline chart
with the width multiplied by `s / sigma` and the readings shifted by
`(mu - xbar) / sigma`, so the conditional run length is `ewma_arl` at those two
numbers (`ewma_baseline_conditional_arl`) and the run length averaged over the
baseline is a two-dimensional integral over independent `Z` and `W`
(`ewma_arl_estimated_baseline`) [EQ-MEAS-QC-084]. When the scale is estimated
the mean is dominated by baselines with a large `s` and can be enormous for a
short baseline, so the harmonic average is reported with it. The limit that
makes the conditional run length reach a target with a stated probability is
one root solve when the scale is known and a root of a sum of chi-square
survival functions when it is estimated (`ewma_limit_estimated_baseline`)
[EQ-MEAS-QC-085]. Estimating the scale needs the wider limit, and the limit
tends to the known one at the rate `1 / m` with the scale known but only at the
rate `m^-1/2` with the scale estimated; the averaged run length tends at `1 / m`
[EQ-MEAS-QC-086]. The numbers use the cells of `ewma_arl`, so compare at the
same `n_states`.

```python
from fractions import Fraction
from uncertis.measurement import (
    cusum_lattice_dar1_arl,
    cusum_lattice_dar1_limit,
    cusum_two_sided_arl,
    cusum_two_sided_arl_ar1,
    cusum_two_sided_limit_ar1,
    cusum_two_sided_residual_arl,
    cusum_two_sided_run_length_study,
    ewma_arl,
    ewma_arl_estimated_baseline,
    ewma_baseline_conditional_arl,
    ewma_limit_estimated_baseline,
    ewma_width_for_arl,
)

law = [(-1, Fraction(1, 4)), (0, Fraction(1, 2)), (1, Fraction(1, 4))]
lattice_0 = cusum_lattice_dar1_arl(law, 0, 0, 3)
lattice_half = cusum_lattice_dar1_arl(law, Fraction(1, 2), 0, 3)
lattice_limit = cusum_lattice_dar1_limit(law, Fraction(1, 2), 0, 12, side="upper")
grid_zero = cusum_two_sided_arl_ar1(0.5, 3.0, phi=0.0, n_states=5, n_z=6)
independent = cusum_two_sided_arl(0.5, 3.0, n_states=5)
grid = cusum_two_sided_arl_ar1(0.5, 3.0, phi=0.5, n_states=5, n_z=16)
grid_shifted = cusum_two_sided_arl_ar1(0.5, 3.0, phi=0.5, shift=1.0, n_states=5, n_z=16)
residual = cusum_two_sided_residual_arl(0.5, 3.0, phi=0.5, shift=1.0)
study = cusum_two_sided_run_length_study(0.5, 3.0, phi=0.5, n_runs=4000, seed=5)
limit = cusum_two_sided_limit_ar1(100.0, 0.5, phi=0.5, n_states=4, n_z=6)
known = ewma_arl(0.2, 2.86, n_states=41)
offset = ewma_baseline_conditional_arl(
    0.2, 2.86, baseline_offset=0.1, scale_ratio=0.95, n_states=41
)
mean_only = ewma_arl_estimated_baseline(
    0.2, 2.86, 100, estimate_scale=False, n_states=41
)
both = ewma_arl_estimated_baseline(0.2, 2.86, 100, n_states=41)
width_known = ewma_width_for_arl(0.2, 370.0, n_states=41)
width_mean = ewma_limit_estimated_baseline(
    0.2, 100, 370.0, 0.9, estimate_scale=False, n_states=41
)
width_both = ewma_limit_estimated_baseline(0.2, 100, 370.0, 0.9, n_states=41)

lattice_0  # 12
lattice_half  # 9
lattice_limit[0]  # 2
lattice_limit[1]  # 12.3333
grid_zero / independent - 1.0 < 1e-12  # True
grid  # 21.1216
grid_shifted  # 7.27326
residual  # 13.4236
study.mean  # 21.3605
study.standard_error  # 0.304522
limit  # 6.29693
known  # 367.563
offset  # 195.224
mean_only.arl  # 300.861
both.arl  # 353.556
both.harmonic_arl  # 244.585
width_known  # 2.86232
width_mean.width  # 3.11094
width_both.width  # 3.29506
```

## 162. A cubature filter on the degree-seven rule, and the reversion time of a sensor bias from data

The cubature filters of the earlier sections differ only in the points and weights
that evaluate three Gaussian moments of a map: the mean, the covariance and the
cross-covariance with the argument. `cubature7_kalman_filter` and
`cubature7_rts_smoother` run the same recursion on the degree-seven rule of
`seventh_degree_rule` [EQ-MEAS-FUS-100], [EQ-MEAS-FUS-101]. The prediction is the
image mean and covariance plus `Q`; the update uses the innovation covariance
`S + R`, the gain `C (S + R)^-1` and the log density of the reading; the smoother
repeats the prediction from every filtered moment and corrects backwards. The rule
integrates the covariance of a map of degree three and the cross-covariance of a map
of degree six exactly, so for polynomial maps up to those degrees the filter is the
Gaussian filter with exact integrals: with the cubic maps in the example every
filtered and smoothed moment equals the filter with dense trapezoidal quadrature to
3e-16, while the third-degree smoother is off in the second digit. On a linear model
every rule is exact and the filter equals the Kalman filter, so the higher degree
only costs points there (12 for two states, 72 for four, 244 for six). It is not a
claim of better accuracy for every nonlinear model: on a mildly nonlinear pendulum
the third- and seventh-degree smoothers differ by 7e-4 and have the same error. The
rule has real nodes up to six states, and from six states the pair weight is
negative, so a covariance can lose positive semidefiniteness, which the next
Cholesky factorization refuses.

The second question is how fast a sensor bias returns to its level. When the sensor
is read against a known reference, the differences `z_k = y_k - r_k` are
`mu + d_k + e_k`, with `d` a stationary Ornstein-Uhlenbeck process of standard
deviation `sigma` and reversion time `tau` and `e_k` an error of known variance. The
exact transition over any gap is `phi d + w`, `phi = exp(-dt / tau)`,
`Var w = sigma^2 (1 - phi^2)`, so the log density of the record is the scalar Kalman
likelihood on an irregular grid [EQ-MEAS-FUS-102]; it equals the dense Gaussian
density and the likelihood of `MeanRevertingBiasModel` (`reversion_model` builds it)
with the diffusion rate `2 sigma^2 / tau`. `fit_bias_reversion` maximizes it over
`(mu, log tau, log sigma)` with an exact score obtained by carrying a gradient
through the recursion [EQ-MEAS-FUS-103], takes the observed information from the
Jacobian of that score, and gives Wald intervals: the level on its own scale, `tau`,
`sigma` and the diffusion rate on the log scale [EQ-MEAS-FUS-104]. Holding
`reversion_time` at a value reproduces the fixed-reversion model, whose likelihood at
the estimates the example repeats. The interval of `tau` is wide because 80 readings
cover only twenty reversion times; with a record that is short against `tau` the
interval runs from zero to infinity, which is the honest answer.

```python
import math

from uncertis.measurement import (
    cubature7_kalman_filter,
    cubature7_rts_smoother,
    cubature_rts_smoother,
    fit_bias_reversion,
    reversion_log_likelihood,
    reversion_model,
    simulate_bias_readings,
)


def drift(x):
    return (0.7 * x[0] + 0.15 * x[0] ** 3,)


def reading(x):
    return (x[0] + 0.2 * x[0] ** 3,)


data = [(0.62,), (0.41,), (0.77,), (1.05,), (0.58,), (0.33,)]
args = (drift, reading, ((0.05,),), ((0.1,),), (0.4,), ((0.3,),), data)
seventh = cubature7_rts_smoother(*args)
third = cubature_rts_smoother(*args)
filtered = cubature7_kalman_filter(*args)
times = tuple(float(k) for k in range(1, 81))
record = simulate_bias_readings(times, 0.25, 0.4, 4.0, 1.2, 21)
fit = fit_bias_reversion(times, record[0], 0.25, confidence=0.9)
held = fit_bias_reversion(times, record[0], 0.25, reversion_time=4.0)
model = reversion_model(times[0], 0.25, held.level, 4.0, held.stationary_sd)
seventh.smoothed_means[0][0]  # 0.589963
third.smoothed_means[0][0]  # 0.621987
seventh.smoothed_covariances[0][0][0]  # 0.0917618
third.smoothed_covariances[0][0][0]  # 0.101944
seventh.log_likelihood  # -3.05804
third.log_likelihood  # -2.84567
filtered.filtered_means[6][0]  # 0.351955
fit.reversion_time  # 4.13621
fit.reversion_time_interval[0]  # 1.9629
fit.reversion_time_interval[1]  # 8.7158
fit.stationary_sd  # 1.01863
fit.stationary_sd_interval[0]  # 0.771873
fit.stationary_sd_interval[1]  # 1.34428
fit.level  # 0.74881
fit.diffusion_rate  # 0.501723
fit.diffusion_rate_interval[0]  # 0.272101
fit.diffusion_rate_interval[1]  # 0.925119
fit.log_likelihood  # -105.229
held.level  # 0.748817
held.stationary_sd  # 1.0113
held.log_likelihood  # -105.232
model.fuse(times, record[0], [], []).log_likelihood  # -105.232
reversion_log_likelihood(
    times, record[0], 0.25, held.level, 4.0, held.stationary_sd
)  # -105.232
```

## 163. A gain with an unknown noise covariance matrix, and a gain about a nonlinear target

When each run returns several responses, the noise covariance is a `d` by `d`
matrix `Sigma` and not a scale. With the conjugate prior `Sigma ~
InverseWishart(Psi, nu)` and coefficients `B | Sigma` whose covariance across
the coefficients is `V` and across the responses is `Sigma`, the covariance can
be integrated out: the data follow a matrix-t law, and given `B` alone a matrix-t
law with `p` more degrees of freedom [EQ-MEAS-DES-110]. The expected `ln det` of
such a variable is a sum of digamma differences, so the expected information
gain about `B`, and the gains about `Sigma` and about the pair, are closed forms
[EQ-MEAS-DES-111] (derived here; the Wishart facts used are classical and were
not read). The gain about `B` is `d` times the known-covariance gain
`1/2 ln det(I + V F' R^-1 F)` plus a term that depends only on the number of
runs, coefficients, responses and `nu`, so designs of one size rank as under
known covariance. For one response it equals `unknown_scale_information_gain`
with shape `nu / 2`, and as `nu` grows the gain tends to the known-covariance
gain from above with the excess `n p d (d + 1) / (4 nu^2)` [EQ-MEAS-DES-112]
(the coefficient was found numerically and is tested, not proved). The gain
about `Sigma` does not depend on the design points. `nested_wishart_noise_gain`
estimates the gain about `B` from Gaussian densities only [EQ-MEAS-DES-113]
and its standard error omits the inner-sample bias; when the prior of `B` is
independent of `Sigma` the marginal law has no closed form and
`independent_prior_noise_gain` simulates it [EQ-MEAS-DES-114].

A mission quantity is often a function `g(theta)`, and the best runs for it are
not the D-optimal runs for `theta`. For `y = F theta + e` and `theta ~ N(m, V)`
the gain about a linear target `G theta` (observed with noise `h`) is
`1/2 [ln det(G V G' + h^2 I) - ln det(G V_post G' + h^2 I)]`, and the linearised
gain of a nonlinear target uses the Jacobian at the prior mean in place of `G`
[EQ-MEAS-DES-115]; it is exact for a linear `g` and misses the curvature
otherwise. `nested_goal_gain` estimates the gain of the smoothed target
`g(theta) + h xi` without linearisation [EQ-MEAS-DES-116], and
`best_goal_design` and `rank_goal_designs` choose among candidate points and
designs [EQ-MEAS-DES-117].

```python
from uncertis.measurement.design import (
    MeasurementAwareDesignProblem,
    best_goal_design,
    linear_target_information_gain,
    linearized_goal_gain,
    nested_goal_gain,
    nested_wishart_noise_gain,
    wishart_excess_leading_term,
    wishart_noise_information_gain,
)

problem = MeasurementAwareDesignProblem(
    candidates=(-1.0, -0.5, 0.0, 0.5, 1.0),
    basis=lambda x: (1.0, x[0]),
    noise_variance=lambda x: 0.4 + 0.5 * x[0] ** 2,
)
prior = ((1.0, 0.2), (0.2, 0.5))
scale = ((2.0, 0.3), (0.3, 1.5))
runs = [-1.0, 0.0, 1.0]
gain = wishart_noise_information_gain(problem, runs, prior, scale, 5.0)
gain.theta  # 2.72392
gain.known_noise  # 2.45621
gain.penalty  # -0.267715
gain.covariance  # 0.914195
gain.joint  # 3.3704
large = wishart_noise_information_gain(problem, runs, prior, scale, 1000.0)
large.theta - large.known_noise  # 8.98106e-06
wishart_excess_leading_term(3, 2, 2, 1000.0)  # 9e-06
single = wishart_noise_information_gain(problem, runs, prior, ((2.0,),), 5.0)
single.theta  # 1.29515
flat = MeasurementAwareDesignProblem(
    candidates=(0.0, 1.0), basis=lambda x: (1.0,), noise_variance=lambda x: 1.0 + x[0]
)
exact = wishart_noise_information_gain(flat, [0.0, 1.0], ((1.0,),), scale, 4.0)
exact.theta  # 1.11045
estimate = nested_wishart_noise_gain(
    flat, [0.0, 1.0], ((1.0,),), scale, 4.0, outer=200, inner=150, seed=5
)
estimate.value  # 1.0603
estimate.standard_error  # 0.132614
target = lambda theta: (theta[0] + 0.5 * theta[1],)
mean = (0.0, 1.0)
linear = linear_target_information_gain(
    problem, runs, prior, ((1.0, 0.5),), target_noise=0.3
)
linear  # 0.716113
linearized_goal_gain(
    problem, runs, mean, prior, target, target_noise=0.3
).gain  # 0.716113
smoothed = nested_goal_gain(
    problem, runs, mean, prior, target, target_noise=0.3, outer=200, inner=250, seed=2
)
smoothed.value  # 0.739204
smoothed.standard_error  # 0.0536608
best = best_goal_design(problem, 3, mean, prior, target)
best.design  # ((0.5,), (0.5,), (0.5,))
best.gain  # 1.07422
best.evaluated  # 35
```

## 164. Global risks of polyhedral acceptance regions in three or more components, and a stopping rule for a lot

The regions of sections 107, 120, 135 and 148 are boxes, polygons, ellipses and ellipsoids. A specification on a sum or a difference of components, or a region bounded by several oblique planes, is a polyhedron `{x : a_i' x <= b_i}`, and it has no closed form for a normal vector in three or more components. With `X = m + C z` and `S = C C'` each inequality becomes `g_i' z <= h_i` with `g_i = C' a_i`, and because `C` is lower triangular an inequality whose last non-zero component is `l` bounds `z_l` given the earlier ones. Each level is drawn from the standard normal law truncated to the interval its inequalities leave, the product of the interval masses is integrated over the first `k - 1` levels on a shifted lattice and the last level is exact [EQ-MEAS-CONF-080]. For a box every inequality ends at its own level and this is the rectangle rule of section 107. `polyhedron_probability` returns the value with the standard error of the shifted copies, which is a statistical estimate and not a bound; the default rule of 4093 points reaches about 1e-5 for the probability in three components, and `lattice_points=16381` reduces the error by about an order of magnitude. The specific risks of a reading use the Gaussian posterior and the same probability [EQ-MEAS-CONF-081]. The global risks are `P(accept) - P(accept and conform)` and `P(conform) - P(accept and conform)`, the joint probability being that of the polyhedron `{(y, q) : A_A y <= b_A, A_T q <= b_T}` of the six-vector of reading and true value [EQ-MEAS-CONF-082]; `Polyhedron.scaled` shrinks the acceptance region about a point as a guard band, and the consumer's risk falls as the producer's rises. At one component the risks are the scalar ones, at two components those of the polygon integral of section 120, and for an oblique cube under isotropic laws they are products of scalar risks.

A lot of `N` items is inspected one at a time. Its nonconforming fraction has a beta prior, the lot conforms when it holds at most `c` nonconforming items, and a measurement flags a nonconforming item with probability `s` and a conforming one with probability `f < s` (for a Gaussian reading these are probabilities of falling outside the acceptance interval, computed by the caller). After `n` items with `j` flags the number of nonconforming items among those read has a posterior through a beta-binomial prior and a convolution of two binomial laws, the unread items hold a beta-binomial number given it, and `lot_conformance_probability` is the probability that the total is at most `c` [EQ-MEAS-CONF-083]. The rule accepts the lot when this probability reaches an upper bound, rejects it when it falls to a lower bound, and after `n_max` items accepts when it is at least a cutoff; without early bounds it is the fixed-sample rule of `n_max` items. The probability depends on `(n, j)` only, so the walk of `(n, j)` is a Markov chain and `lot_stopping_analysis` gives the probabilities of acceptance and rejection, the expected number of items and the exact consumer's and producer's risks by one forward recursion, and `lot_stopping_operating_characteristic` gives the acceptance probability and expected items at a fixed nonconforming fraction [EQ-MEAS-CONF-084]. The bounds are posterior probabilities of conformity, not likelihood ratios as in section 79.

```python
from uncertis.engineering.risk import (
    LotInspectionModel,
    LotStoppingPlan,
    Polyhedron,
    lot_conformance_probability,
    lot_stopping_analysis,
    lot_stopping_operating_characteristic,
    polyhedron_global_risks,
    polyhedron_probability,
    polyhedron_specific_risk,
)

# three components, a tolerance region bounded by six oblique planes
faces = (
    (1.0, 1.0, 1.0),
    (1.0, -1.0, 0.0),
    (-1.0, 0.5, 0.0),
    (0.0, -1.0, -1.0),
    (0.3, 0.0, -1.0),
    (-1.0, -1.0, 1.0),
)
tolerance = Polyhedron(faces, (3.0, 2.0, 2.0, 2.5, 1.5, 2.0))
guarded = tolerance.scaled(0.9, [0.3, 0.0, 0.0])
mean = [0.1, 0.0, 0.1]
process = [[1.0, 0.3, 0.2], [0.3, 1.5, 0.1], [0.2, 0.1, 0.8]]
error = [[0.2, 0.05, 0.0], [0.05, 0.1, 0.02], [0.0, 0.02, 0.15]]
tolerance.contains([0.5, 0.0, 0.0])  # True
tolerance.contains([2.0, 0.0, 2.0])  # False
conform = polyhedron_probability(tolerance, mean, process)
conform.value  # 0.653194
conform.error_estimate  # 5.0839e-06
risks = polyhedron_global_risks(tolerance, guarded, mean, process, error)
risks.probability_accept  # 0.515273
risks.consumer_risk  # 0.0317102
risks.producer_risk  # 0.169632
risks.conditional_consumer_risk  # 0.0615406
wide = polyhedron_global_risks(tolerance, tolerance, mean, process, error)
wide.consumer_risk  # 0.0545557
wide.producer_risk  # 0.109538
reading = polyhedron_specific_risk(
    [0.4, 0.2, -0.1], tolerance, error, prior_mean=mean, prior_covariance=process
)
reading.conformance_probability  # 0.999604

# a lot of 40 items, at most 4 nonconforming, flags with detection 0.9 and false alarm 0.05
model = LotInspectionModel(40, 4, 1.0, 9.0, 0.9, 0.05)
lot_conformance_probability(model, 0, 0)  # 0.65493
lot_conformance_probability(model, 10, 1)  # 0.756018
lot_conformance_probability(model, 10, 3)  # 0.263505
sequential = LotStoppingPlan(model, 25, 0.95, 0.05, 0.5)
fixed = LotStoppingPlan(model, 25, final_cutoff=0.5)
early = lot_stopping_analysis(sequential)
once = lot_stopping_analysis(fixed)
early.expected_items  # 21.0387
once.expected_items  # 25
early.consumer_risk  # 0.115982
once.consumer_risk  # 0.115315
early.producer_risk  # 0.0385053
once.producer_risk  # 0.0386955
early.probability_early  # 0.456784
lot_stopping_operating_characteristic(sequential, 0.02)[0]  # 0.9769
lot_stopping_operating_characteristic(sequential, 0.10)[0]  # 0.759017
lot_stopping_operating_characteristic(sequential, 0.25)[0]  # 0.177157
```

## 165. Sparse grids for correlated Gaussian posteriors of four to eight inputs, and for gamma and Student t posteriors

The tensor Gauss-Hermite rule of section 131 propagates a correlated Gaussian joint posterior through a model at the cost of `n^m` evaluations and stops at three inputs, and the sparse grid of section 151 handles four or more inputs only when they are independent. `correlated_sparse_grid_rule` builds the grid in the whitened variables: it takes the rule of `d` standard normal inputs and maps each node by `x = m + A z` with `A A' = S`, where `A` is the lower Cholesky factor of the posterior (`factor="cholesky"`, the default) or the symmetric square root of the covariance (`factor="sqrt"`) [EQ-MEAS-GUM-090]. A linear map keeps the total degree of a polynomial, so the rule of level `L` integrates every polynomial of total degree at most `2 L + 1` in the original variables exactly, whatever the correlation; the mean of the output is exact for such a model and its variance for one of degree at most `L`. The two factors place the nodes differently, so for a smooth model that is not a polynomial they agree to the resolution of the level and not to the last digit. For three inputs the grid equals the tensor rule where both are exact, for a diagonal covariance it is the independent grid of section 151, and `propagate_correlated_sparse_grid` returns the same `SparseGridOutput` with the weight norm that measures cancellation and a negative weighted variance reported as it is, as a sign of an unresolved model.

Independent posteriors that are not normal or uniform enter through `propagate_mixed_sparse_grid`. A gamma posterior `GammaPosterior(shape, scale)` of a positive input (a variance, a rate, a duration) uses the generalized Gauss-Laguerre rule of the gamma law, `gauss_laguerre_rule(n, shape)`: its nodes are the eigenvalues of the Jacobi matrix of the three-term recurrence of the gamma polynomials, polished by Newton steps, with Christoffel weights, and it reproduces `E[G^k]` for every `k <= 2 n - 1` [EQ-MEAS-GUM-091]. The Smolyak combination over normal, uniform and gamma inputs is exact for polynomials of the stated degree in those inputs [EQ-MEAS-GUM-093]. A Student t posterior `StudentTPosterior(location, scale, dof)` is the normal scale mixture `c + s Z / sqrt(lambda)` with `lambda` gamma with shape `nu / 2` and rate `nu / 2`, so it takes two dimensions of the grid, a Gauss-Hermite rule for `Z` and a Gauss-Laguerre rule for `lambda` [EQ-MEAS-GUM-092]. The factor `1 / sqrt(lambda)` is not a polynomial, so no degree of exactness is claimed for a t input: the error falls with the level, quickly for a smooth model and many degrees of freedom and slowly for a heavy tail, and moments of order `nu` and above do not exist whatever the level. The way to judge a t input is to compare two or three levels.

```python
import math

from uncertis.uq import (
    GammaPosterior,
    NormalPosterior,
    StudentTPosterior,
    correlated_sparse_grid_rule,
    gauss_laguerre_rule,
    gaussian_joint_posterior,
    mixed_sparse_grid_rule,
    propagate_correlated_quadrature,
    propagate_correlated_sparse_grid,
    propagate_mixed_sparse_grid,
)

# six correlated inputs: shared calibration terms with a common reference
means = [1.0, -0.5, 0.3, 0.8, -0.2, 0.5]
sds = [0.20, 0.25, 0.15, 0.30, 0.20, 0.10]
corr = [[1.0 if i == j else 0.5 ** abs(i - j) for j in range(6)] for i in range(6)]
joint = gaussian_joint_posterior(means, uncertainties=sds, correlation=corr)


def model(a, b, c, d, e, f):
    return a * b + math.sin(c + 0.5 * d) + math.exp(0.4 * e) + 0.3 * f * f * a


correlated_sparse_grid_rule(joint, 3).level  # 3
len(correlated_sparse_grid_rule(joint, 2).nodes)  # 85
len(correlated_sparse_grid_rule(joint, 3).nodes)  # 389
chol = propagate_correlated_sparse_grid(model, joint, 4)
root = propagate_correlated_sparse_grid(model, joint, 4, factor="sqrt")
chol.mean  # 1.1521
chol.standard_deviation  # 0.389583
root.mean  # 1.1521
chol.evaluations  # 1433
coarse = propagate_correlated_sparse_grid(model, joint, 2)
coarse.standard_deviation  # 0.389483
# a cubic model of three inputs agrees with the tensor rule of section 131
small = [r[:3] for r in corr[:3]]
joint3 = gaussian_joint_posterior(means[:3], uncertainties=sds[:3], correlation=small)


def cubic(a, b, c):
    return a * b * c + b * b - 0.5 * c


tensor = propagate_correlated_quadrature(cubic, joint3, 4)
sparse = propagate_correlated_sparse_grid(cubic, joint3, 3)
tensor.standard_deviation  # 0.314996
sparse.standard_deviation  # 0.314996

# gamma inputs: a rate with mean 2.5 * 0.7, the rule is exact for E[G^k]
nodes, weights = gauss_laguerre_rule(3, 2.5)
sum(w * x**5 for x, w in zip(nodes, weights, strict=True))  # 1407.66
rate = GammaPosterior(2.5, 0.7)
offset = NormalPosterior(0.4, 0.6)


def total(r, o):
    return r * r + o


mixed = propagate_mixed_sparse_grid(total, [rate, offset], 2)
mixed.mean  # 4.6875
mixed.variance  # 33.974

# a Student t input with 12 degrees of freedom, converging with the level
heavy = StudentTPosterior(0.3, 0.8, 12.0)


def bump(x):
    return math.exp(-0.5 * (x - 0.5) ** 2)


propagate_mixed_sparse_grid(bump, [heavy], 4).mean  # 0.753395
propagate_mixed_sparse_grid(bump, [heavy], 8).mean  # 0.753554
propagate_mixed_sparse_grid(bump, [heavy], 12).mean  # 0.753541
len(mixed_sparse_grid_rule([heavy, rate], 4).nodes)  # 137
```

## 166. A reading covariance estimated from replicates and a reading covariance per standard

Until now the covariance of the readings of the multichannel instrument was
either stated or estimated from the residuals of a single reading per standard.
Two more cases are common. Read each standard `m_i` times and the covariance
can be estimated from the replicates: with `W` the within-standard
cross-products and `L` the weighted cross-products of the residuals of the mean
readings, the maximum-likelihood covariance is `(W + L) / N`, the unbiased one
`(W + L) / (N - q - 1)` and the pooled one `W / (N - n)`, which ignores the lack
of fit [EQ-MEAS-CAL-090]. The fit alternates the generalised least-squares gain
for the current covariance and this update. Every channel has the same design,
so the gain does not depend on the covariance: the iteration is at its fixed
point after one update, and a stated covariance gives the known-covariance fit
of the mean readings. For the same reason estimating the covariance adds no
first-order term to the covariance of the gain, whose joint Hessian has no cross
block; the maximum-likelihood covariance is only too small by the factor
`(N - q - 1) / N`, which the unbiased estimate removes [EQ-MEAS-CAL-091].

The estimated covariance does matter for the inverse prediction. With more
channels than quantities the weight `Se0^-1` of the new reading is itself
estimated, and the implicit differential of the weighted least-squares condition
with the Wishart covariance of the estimate adds a term `(r' W r / nu) A^-1`
to the covariance of the estimate. The squared distance of the joint region is
then no longer chi-square: for as many channels as quantities it is Hotelling's
`T^2`, and the radius `q nu / (nu - q + 1)` times the F quantile replaces the
chi-square quantile [EQ-MEAS-CAL-091]. In the seeded study of the registry the
plug-in region with the chi-square radius covers 0.905 of the cases at a nominal
0.95, and the corrected region 0.945 [EQ-MEAS-CAL-093].

When the standards are known to have different reading covariances, for example
because the noise grows with the level, the generalised least-squares gain
weights each standard by its own inverse covariance and its covariance is the
inverse of the summed information [EQ-MEAS-CAL-092]; for equal covariances it is
the common fit. Treating all standards alike gives a region that is too wide
here (0.995 against 0.955 for the weighted fit, with predicted variances far
above the sample variances) [EQ-MEAS-CAL-093].

```python
from uncertis.measurement import (
    matrix_gain_fit,
    per_standard_gain_fit,
    replicate_gain_fit,
    replicate_gain_inverse_prediction,
)

design = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (2.0, 0.5), (0.5, 2.0)]
readings = [
    [(0.197, -0.167, 0.104), (0.289, -0.084, 0.377), (0.138, 0.174, 0.542)],
    [(1.363, -0.396, 0.71), (0.888, -0.506, 0.312)],
    [(0.75, 0.824, 0.726), (0.589, 0.665, 0.73), (0.57, 0.384, 0.937)],
    [(1.435, 0.656, 1.05), (1.272, 0.867, 1.193)],
    [(2.167, -0.055, 1.784), (1.736, 0.07, 1.625), (2.446, -0.334, 1.51)],
    [(1.55, 1.569, 1.237), (1.111, 1.359, 1.471)],
]
fit = replicate_gain_fit(design, readings, estimator="unbiased")
fit.gain[0][0]  # 0.844416
fit.gain[1][1]  # 0.849663
fit.error_covariance[0][0]  # 0.0447097
fit.dof  # 12
fit.iterations  # 2
inv = replicate_gain_inverse_prediction(fit, (0.9, -0.1, 0.8), new_replicates=2)
inv.x[0]  # 0.750742
inv.u_x[0]  # 0.184301
inv.correction[0][0]  # 0.000638198
inv.region_radius_squared(0.95, corrected=False)  # 5.99146
inv.region_radius_squared(0.95)  # 8.68865

means = [tuple(sum(c) / len(g) for c in zip(*g, strict=True)) for g in readings]
covariances = [((0.02 * (1 + i), 0.0), (0.0, 0.03 * (1 + i))) for i in range(6)]
weighted = per_standard_gain_fit(design, [m[:2] for m in means], covariances)
plain = matrix_gain_fit(design, [m[:2] for m in means], error_covariance=covariances[0])
weighted.gain[0][0]  # 0.857972
plain.gain[0][0]  # 0.842736
weighted.covariance[0][0] ** 0.5  # 0.144467
plain.covariance[0][0] ** 0.5  # 0.0841244
weighted.chi_square  # 1.28182
weighted.chi_square_dof  # 6
```

## 167. E-, G- and c-criteria of a split-plot design, and a search over split-split-plot layouts

The D criterion of a split-plot design is the log-determinant of the information
`M = X' V^-1 X` at a known ratio of the whole-plot to the run variance; the A and
I criteria are the trace of `M^-1` and the average prediction variance. Three
other summaries of the same covariance `sigma^2 M^-1` answer other questions
[EQ-MEAS-DOE-110]. The E criterion `split_plot_e_criterion` is the smallest
eigenvalue of `M`, the inverse of the largest variance of a unit-length
contrast, and it is to be made large. The c criterion `split_plot_c_criterion`
is `c' M^-1 c`, the variance of a stated linear combination `c' beta` of the
effects, for a vector `c` with one entry per model term, and it is to be made
small: the slope of a hard-to-change factor, a difference of two means, a
prediction at one point. The G criterion `split_plot_g_criterion` is the largest
prediction variance `f(x)' M^-1 f(x)` over a candidate set, by default the grid
`{-1, 0, 1}^q`, and the result carries the point where it is attained and the
mean over the set. G is the largest c criterion of the prediction contrasts
`f(x)`, and it is a maximum over the points given: a grid that misses the worst
corner gives too small a value, so compare two grids. At ratio zero the
information is `X'X` and the three criteria are those of a completely
randomised design with the same runs [EQ-MEAS-DOE-111]; as the ratio grows the
information falls, so E falls and c and G rise.

The example is a design of four whole plots of three runs with one
hard-to-change and two easy-to-change factors, all on `-1, 0, 1`. The smallest
eigenvalue is 0.489 for a completely randomised analysis and 0.310 at ratio
one. The variance of the hard-to-change slope grows from 0.781 to 1.89, while
the slope of an easy-to-change factor grows only from 0.440 to 0.592, because
the easy factors vary within whole plots and their contrast is free of the
whole-plot error. The largest prediction variance is at the corner
`(1, -1, -1)`, 12.8 at ratio zero and 18.2 at ratio one.

A layout with three error strata, whole plots, sub-plots and runs, has two
ratios `eta_w` and `eta_s`, and `split_split_plot_exchange` searches for the
layout that maximises the D criterion of its information [EQ-MEAS-DOE-093]. The
factors are given as counts of whole-plot, sub-plot and run factors; a
whole-plot factor keeps one level in a whole plot, a sub-plot factor one level
in a sub-plot, and a run factor changes from run to run. Each start draws
random settings and sweeps the coordinates, whole plots first, then their
sub-plots, then their runs, moving each to the candidate level with the largest
criterion until a sweep changes nothing [EQ-MEAS-DOE-112]. The search is local.
On two whole plots with sub-plots of two and one and of one and two runs, one
factor of each kind and levels `-1, 1`, the optimum 3.17805 is shared by 64 of
the 4096 layouts and every one of eight starts reaches it; on a case with 8
optimal layouts of 512, two starts of ten reach it, so run several starts. With
one run per sub-plot the search is the split-plot search at ratio
`eta_w / (1 + eta_s)`, with the log-determinant lowered by `p log(1 + eta_s)`.

```python
from uncertis.measurement.design import (
    split_plot_a_criterion,
    split_plot_c_criterion,
    split_plot_e_criterion,
    split_plot_g_criterion,
    split_split_plot_exchange,
)

plots = [
    [[0, 1, 0], [0, 0, 1], [0, 1, -1]],
    [[-1, 1, 0], [-1, 1, 1], [-1, -1, -1]],
    [[0, 0, -1], [0, -1, 1], [0, 1, 1]],
    [[-1, 1, 0], [-1, 0, 1], [-1, 1, 1]],
]
whole_slope = [0, 1, 0, 0, 0, 0, 0]
easy_slope = [0, 0, 1, 0, 0, 0, 0]
e_crd = split_plot_e_criterion(plots, 0.0)
e_split = split_plot_e_criterion(plots, 1.0)
g_crd = split_plot_g_criterion(plots, 0.0)
g_split = split_plot_g_criterion(plots, 1.0)
found = split_split_plot_exchange(
    [[2, 1], [1, 2]], 1, 1, 1, 1.0, 0.5, model="main", levels=(-1, 1), starts=8, seed=5
)
e_crd  # 0.489354
e_split  # 0.310049
split_plot_c_criterion(plots, 0.0, whole_slope)  # 0.780643
split_plot_c_criterion(plots, 1.0, whole_slope)  # 1.88589
split_plot_c_criterion(plots, 0.0, easy_slope)  # 0.440388
split_plot_c_criterion(plots, 1.0, easy_slope)  # 0.592431
g_crd.value  # 12.8031
g_crd.point  # (1.0, -1.0, -1.0)
g_split.value  # 18.2061
split_plot_a_criterion(plots, 1.0)  # 5.94675
found.log_det  # 3.17805
found.layout[0][0]  # ((1.0, 1.0, -1.0), (1.0, 1.0, 1.0))
```

## 168. A response against an uncertain reference and the order of an output-error model

A device is often calibrated against a reference sensor recorded at the same
time, and the reference is a measurement too. Both records are fitted by
`c + p sin(w t) + q cos(w t)` at the known frequency and each pair is written
as the complex amplitude `z = p + i q`. If the reference has the response
`G = g e^(i gamma)` from its certificate, the response of the device is
`H = G z_y / z_r`, with magnitude `M = g R_y / R_r` and phase
`Phi = gamma + phi_y - phi_r`. `reference_response` takes the two amplitudes,
the `4 x 4` covariance of their coefficients (which carries the correlation
of the two noises) and the covariance of `(g, gamma)`, and returns the
analytic Jacobian, the first-order covariance of `(M, Phi)` split into the
part of the fits and the part of the calibration [EQ-MEAS-SIG-130], and the
second-order bias `(1/2) tr(Hess S)` of both, which a ratio of noisy
amplitudes has even when each amplitude is unbiased [EQ-MEAS-SIG-131].
`sine_reference_response` does the fits from the two sampled records and
builds the coefficient covariance from the two noise standard deviations and
their correlation, given or estimated from the residuals
[EQ-MEAS-SIG-132]. With an exact reference and no calibration uncertainty the
result is the division `z_y / z_ref`, which `known_reference_response`
computes by a separate route: in the first record below the uncertain
reference raises the standard uncertainty of the magnitude from 0.1005 to
0.1350. The expansions are local: they need errors small against the
amplitudes, and the frequency is taken as known.

The second question is the order of an output-error model.
`select_output_error_order` fits every `(nb, nf)` of a grid with
`output_error_fit` on the same samples and scores each fit by AIC, AICc and
BIC from the simulation-error sum of squares and the `nb + nf` coefficients
[EQ-MEAS-SIG-133]. The criteria are classical; the library adds a floor for
records without noise, where every candidate that contains the system fits to
rounding level and `ln RSS` would rank them by rounding errors: a residual
below `1e-8` of the signal's rms counts as zero and the penalty then picks the
smallest. Fits that are refused (a common factor of `B` and `F`, no
convergence) are listed in `failures`. AIC overfits with the probability of its
asymptotic limit, `P(chi-square(1) > 2) = 0.1573` against one extra
coefficient, BIC with `P(chi-square(1) > ln n)`, and
`selection_frequencies` reports the observed frequencies of the selected
orders with their Monte Carlo standard errors [EQ-MEAS-SIG-134].

```python
import math
import random
from uncertis.measurement import (
    asymptotic_overfit_probability,
    known_reference_response,
    output_error_criteria,
    reference_response,
    select_output_error_order,
    selection_frequencies,
    sine_reference_response,
)

cov = (
    (0.010, 0.002, 0.003, 0.001),
    (0.002, 0.020, 0.000, 0.002),
    (0.003, 0.000, 0.015, -0.002),
    (0.001, 0.002, -0.002, 0.012),
)
cal = ((0.0004, 0.0001), (0.0001, 0.0009))
res = reference_response(
    0.9 + 0.4j, 1.1 - 0.3j, cov, calibration=(1.05, 0.2), calibration_covariance=cal
)
res.gain  # 0.906992
res.phase  # 0.884476
res.standard_uncertainty_gain  # 0.135020
res.standard_uncertainty_phase  # 0.158195
res.correlation  # 0.162121
res.covariance_calibration[0][0]  # 0.000298462
res.bias_gain  # 0.0132403
res.bias_phase  # -0.00594742
exact = known_reference_response(
    0.9 + 0.4j, ((0.010, 0.002), (0.002, 0.020)), 1.1 - 0.3j
)
exact.covariance[0][0] ** 0.5  # 0.100514
times = [0.01 * n for n in range(64)]
omega = 2 * math.pi * 4.3 / 0.64
rng = random.Random(4)
y = [1.5 * math.sin(omega * t + 0.4) + 0.3 + 0.2 * rng.gauss(0, 1) for t in times]
r = [math.sin(omega * t - 0.2) - 0.1 + 0.15 * rng.gauss(0, 1) for t in times]
out = sine_reference_response(
    times,
    y,
    r,
    omega,
    calibration=(1.04, 0.1),
    calibration_covariance=((0.0004, 0.0), (0.0, 0.0001)),
    noise_correlation=None,
)
out.result.gain  # 1.63125
out.result.phase  # 0.690638
out.result.standard_uncertainty_gain  # 0.0619664
out.result.standard_uncertainty_phase  # 0.0341140
out.noise_device  # 0.168646
out.noise_correlation  # 0.0600173
rng = random.Random(1)
u = [rng.gauss(0, 1) for _ in range(100)]
w = []
for t in range(100):
    w.append(
        0.5 * (u[t - 1] if t >= 1 else 0.0)
        + 0.3 * (u[t - 2] if t >= 2 else 0.0)
        + 0.7 * (w[t - 1] if t >= 1 else 0.0)
    )
exact_sel = select_output_error_order(w, u, 3, 2)
exact_sel.selected("aic")  # (2, 1)
exact_sel.selected("bic")  # (2, 1)
exact_sel.best_bic.fit.f[0]  # -0.700000
y2 = [a + 0.2 * rng.gauss(0, 1) for a in w]
noisy = select_output_error_order(y2, u, 3, 2)
noisy.selected("aic")  # (3, 1)
noisy.selected("aicc")  # (3, 1)
noisy.selected("bic")  # (2, 1)
noisy.best_bic.criteria.bic  # -309.152
len(noisy.failures)  # 0
output_error_criteria(3.7, 120, 5).aicc  # -406.756
asymptotic_overfit_probability("aic", 1, 100)  # 0.157299
asymptotic_overfit_probability("bic", 1, 100)  # 0.0318757
selection_frequencies([(2, 1)] * 6 + [(3, 1)] * 3 + [(2, 2)])[0].mcse  # 0.154919
```

## 169. Functional principal components and a band for concurrent functional regression

Curves on a common grid, such as a response recorded at five set points of an
instrument for eight units, are summarized by their principal components. With
the trapezoid weights of the grid as the inner product, the components are the
eigenfunctions of the weighted sample covariance, computed from the symmetric
matrix `W^(1/2) C W^(1/2)` [EQ-MEAS-INT-090]. Each component has unit norm in
the weighted inner product and its sign is fixed so that its entry of largest
absolute value is positive. The scores are the inner products of the centred
curves with the components, and the fraction of variance explained is
`lambda_k / sum lambda`. The curves are rebuilt from the first `K` components
with a mean squared error equal to the sum of the discarded eigenvalues
[EQ-MEAS-INT-091]; curves of rank `K` are rebuilt exactly.

When each curve also carries covariates, such as the load of each unit, the
concurrent model `y_i(t) = x_i' beta(t) + e_i(t)` gives each coefficient a
curve. The coefficients are fitted by least squares at every grid point with
the same design [EQ-MEAS-INT-092]. The band for a coefficient curve is
`betahat +- c se`, where `c` is the seeded multiplier-bootstrap quantile of
the maximum over the grid of the studentized deviation of that coefficient
[EQ-MEAS-INT-093], so that the whole coefficient curve lies inside with
probability about the level. A joint constant over all coefficients and grid
points is returned beside the per-coefficient constants, with the pointwise
and Bonferroni constants for comparison. With a column of ones as the whole
design the band equals the one-sample band of `simultaneous_mean_band` for the same seed.
With only eight curves the studentized constant has no finite-sample
guarantee, and the leverage of the design is not corrected for.

```python
from uncertis.measurement import concurrent_functional_band, functional_pca

grid = [0.0, 0.25, 0.5, 0.75, 1.0]
curves = [
    [1.0, 1.8, 2.1, 1.7, 1.1],
    [0.7, 1.2, 1.6, 1.3, 0.9],
    [1.4, 2.5, 2.9, 2.4, 1.6],
    [0.9, 1.4, 1.9, 1.7, 1.2],
    [1.2, 2.1, 2.4, 1.8, 1.5],
    [0.6, 1.1, 1.3, 1.2, 0.5],
    [1.1, 1.9, 2.6, 2.1, 1.3],
    [1.3, 2.2, 2.5, 2.2, 1.4],
]
fit = functional_pca(curves, grid=grid, n_components=2)
fit.eigenvalues[0]  # 0.197759
fit.fractions[0]  # 0.962058
fit.components[0][2]  # 1.2049
fit.scores[0][0]  # -0.0451591
sum(fit.fractions)  # 0.98183
load = [0.0, 0.5, 1.0, 0.2, 0.8, 0.1, 0.6, 0.9]
design = [[1.0, v] for v in load]
band = concurrent_functional_band(curves, design, grid=grid, draws=1000, seed=7)
band.coefficients[1][2]  # 1.06444
band.critical_values[1]  # 3.70298
band.pointwise_value  # 2.44691
band.lower[1][2]  # -0.360162
band.upper[1][2]  # 2.48903
band.joint_value  # 5.33201
```

## 170. A covariate effect on the shape, and replacement at an age for each covariate profile

The covariate fit of section 129 lets a covariate change the scale of the time to out-of-tolerance and keeps one shape for every instrument. A covariate can also change the spread of the times: a load that makes the instruments fail earlier may also make them fail more alike. `fit_shape_covariate_weibull` gives the shape a log link as well, `log eta_i = mu + z_i' gamma` and `log beta_i = rho + w_i' delta`, with covariates `z_i` for the scale and `w_i` for the shape (the same column may appear in both, and either matrix may be absent) [EQ-MEAS-TRC-080]. The exact scores come from the record scores of section 104 through the two linear predictors, and the observed information is the sum over records of the `2 x 2` matrix of second derivatives of the record in `(mu_i, rho_i)` carried to the parameters by the design of the record [EQ-MEAS-TRC-081]. With the shape coefficients held at zero the fit is that of section 129, and with no covariate it is that of section 104; a coefficient of either set can be held at a value, and the difference of two maximized log-likelihoods is the likelihood-ratio statistic of the held coefficients. A shape coefficient is determined by the spread of the times, so it needs records on both sides of the crossing, and a shape covariate that is constant is collinear with the intercept and gives no covariance.

For an instrument whose covariates are known, the fitted law is `Weibull(eta_z, beta_w)` with `eta_z = exp(mu + z' gamma)` and `beta_w = exp(rho + w' delta)`, and `covariate_replacement_age` passes it to the age-replacement policy of section 121: the optimal age and the cost rate of each profile are those of `optimal_replacement_age` for its scale and shape, with one set of costs and downtimes [EQ-MEAS-TRC-082]. The first-order standard errors of the optimal age and of the cost rate follow from the covariance of the fit: the covariance of `(mu_i, rho_i)` of the profile is `A S A'` with the design rows `A` of the profile, and the gradients of the optimal age and cost rate in `(mu_i, rho_i)` are those of the implicit-function theorem applied to the stationarity condition of the policy [EQ-MEAS-TRC-083]. The standard error of the age does not exist when the best policy is to run to failure, which a profile with a shape of at most one and no failure-consequence cost gives, and it is zero for an age capped by the policy. In the example a binary covariate that raises the shape from 1.6 to 3.2 shortens the optimal age and makes it much better determined.

```python
import math
import random

from uncertis.measurement import (
    AgeReplacementCosts,
    IntervalOotRecord,
    covariate_replacement_age,
    fit_covariate_weibull,
    fit_shape_covariate_weibull,
)

rng = random.Random(8)
checks = [0.5 * k for k in range(1, 9)]


def bracket(t):
    low = 0.0
    for c in checks:
        if t <= c:
            return IntervalOotRecord(low, c)
        low = c
    return IntervalOotRecord(low, math.inf)


# 200 instruments: a continuous covariate z shifts the scale, a binary
# covariate w changes the shape from 1.6 to 1.6 exp(0.5)
records, scale_cov, shape_cov = [], [], []
for _ in range(200):
    z = rng.gauss(0.0, 1.0)
    w = float(rng.random() < 0.5)
    eta = 2.0 * math.exp(0.3 * z)
    beta = 1.6 * math.exp(0.5 * w)
    records.append(bracket(eta * (-math.log(1.0 - rng.random())) ** (1.0 / beta)))
    scale_cov.append((z,))
    shape_cov.append((w,))
fit = fit_shape_covariate_weibull(records, scale_cov, shape_cov)
common = fit_covariate_weibull(records, scale_cov)
fit.shape_coefficients[0]  # 0.706664
fit.standard_errors()[1][0]  # 0.121543
fit.shape((1.0,))  # 3.20987
fit.loglik  # -355.025
common.loglik  # -371.294
2.0 * (fit.loglik - common.loglik)  # 32.5375
costs = AgeReplacementCosts(1.0, 5.0, 0.1, 0.2, 2.0)
plain = covariate_replacement_age(fit, (0.0,), (0.0,), costs)
sharp = covariate_replacement_age(fit, (0.0,), (1.0,), costs)
plain.age  # 0.999989
plain.age_se  # 0.0944241
plain.cost_rate  # 2.69369
sharp.age  # 0.938212
sharp.age_se  # 0.0443295
sharp.cost_rate  # 1.62421
```

## 171. A third mass, Rayleigh damping and a discrepancy term for the modal chain

The two-mass chain of laboratory 4 has a closed-form eigenproblem. With a third mass on a third spring (`wall -k1- m1 -k2- m2 -k3- m3`) the problem is the generalized symmetric one `K phi = lambda M phi` of [EQ-MEAS-LAB-120], and `ThreeDofChain` solves it with the routine of `inverse.identification.modal`. The eigenvalues move with the stiffnesses and masses by `d lambda_j / d k_i = (phi_ij - phi_(i-1)j)^2` and `d lambda_j / d m_i = -lambda_j phi_ij^2`, so the first-order covariance of the frequencies is `J C J^T` for any parameter covariance [EQ-MEAS-LAB-121]. When the third mass tends to zero, or its spring to infinite stiffness, the two lowest modes tend to those of the two-mass chain (`m3 -> 0` gives masses `m1, m2`, error of order `m3`, and `k3 -> infinity` gives the second mass `m2 + m3`, error of order `1 / k3`) [EQ-MEAS-LAB-122], and the chain of the fixture of the guide is recovered.

Damping that is proportional to mass and stiffness, `C = alpha M + beta K`, is diagonal in the mass-normalized shapes and gives each mode the ratio `zeta = alpha / (2 omega) + beta omega / 2`; two prescribed ratios fix `alpha` and `beta`, and the third ratio follows from them [EQ-MEAS-LAB-123]. The calibration takes the three frequencies and three damping ratios as data and the three stiffness scalings (and, if asked, `alpha` and `beta`) as parameters. A model never reproduces the structure exactly, so each datum carries an additive zero-mean Gaussian discrepancy of stated scale next to its reading error. The discrepancy is marginalized (the data variance becomes `R + D`) and the model is linearized at the mode, which gives a Gaussian posterior for the parameters [EQ-MEAS-LAB-124] and for the discrepancies themselves [EQ-MEAS-LAB-125]. With every scale zero the result is the fit without a discrepancy. The example below gives the frequencies the offsets of a model error: both fits give nearly the same first scaling (0.9887 and 0.9881 for a true 0.93), but the plain fit reports a standard deviation of 0.0352 and the fit with the stated scales reports 0.0786, which covers the distance of 0.059 to the true value.

```python
from uncertis.measurement import (
    ThreeDofChain,
    TwoDofChain,
    calibrate_chain_modal,
    rayleigh_coefficients,
    rayleigh_damping_ratios,
)

# a chain of three equal masses and springs, then the limit of a massless third mass
uniform = ThreeDofChain()
uniform.modes().omega[0]  # 0.445042
uniform.modes().omega[2]  # 1.80194
uniform.omega_uncertainty(0.01)[0]  # 0.00145674
uniform.omega_uncertainty(0.01, 0.01)[0]  # 0.00206014
nearly_two = ThreeDofChain(1.0, 1.0, 1e-6, 1.0, 1.0, 1.0)
nearly_two.modes().omega[0]  # 0.618034
TwoDofChain().modes().omega[0]  # 0.618034
# masses 1.0, 0.8 and 0.6 kg on springs of 1.0, 0.9 and 0.7 N/m scaled by theta
masses = (1.0, 0.8, 0.6)
nominal = (1.0, 0.9, 0.7)
truth = (0.93, 1.07, 1.02)
chain = ThreeDofChain(*masses, *(n * t for n, t in zip(nominal, truth)))
omega = chain.modes().omega
omega[0]  # 0.504092
omega[1]  # 1.24745
omega[2]  # 1.83549
alpha, beta = rayleigh_coefficients(omega[0], 0.02, omega[2], 0.03)
alpha  # 0.0128244
beta  # 0.0288823
zeta = rayleigh_damping_ratios(omega, alpha, beta)
zeta[1]  # 0.0231548
# readings that carry a frequency offset of the model, not only noise
f = (omega[0] + 0.011, omega[1] - 0.007, omega[2] + 0.009)
d = tuple(z + e for z, e in zip(zeta, (0.002, -0.002, 0.001)))
plain = calibrate_chain_modal(
    masses, nominal, f, d, omega_sd=0.005, zeta_sd=0.002, rayleigh=(alpha, beta)
)
wide = calibrate_chain_modal(
    masses,
    nominal,
    f,
    d,
    omega_sd=0.005,
    zeta_sd=0.002,
    rayleigh=(alpha, beta),
    omega_discrepancy_sd=0.01,
    zeta_discrepancy_sd=0.003,
)
plain.parameters[0]  # 0.988667
plain.sd[0]  # 0.0351826
wide.parameters[0]  # 0.988133
wide.sd[0]  # 0.078582
plain.chi_square  # 2.24045
wide.chi_square  # 0.689128
wide.discrepancy_mean[0]  # 0.00015824
wide.discrepancy_sd[0]  # 0.00999635
```

The linearization needs reading errors and discrepancies small against the frequencies; the posterior is then checked against the dense joint Gaussian of the parameters and the discrepancies (agreement to 3e-9 in the covariance) and, in a seeded study of 300 replicates with the stated scales, the 95 % intervals cover the three stiffness scalings at 0.960, 0.950 and 0.967, against 0.687, 0.683 and 0.653 for the fit that ignores the discrepancy. The scales are a statement about the model that three modes cannot check, so they are reported with the result and not tuned until the fit passes.

## 172. Triangular and arcsine readings and a Student t prior of the location

Readings that follow the triangular law (the sum of two rectangular errors) or the arcsine law (a sine of random phase) with a known half-width `a` constrain the location to the intersection of the supports, `(max x - a, min x + a)`, the same interval as for rectangular readings in section 131 and as wide as `2 (a - R)` for the half-range `R`. Inside it `triangular_posterior(readings, a)` is a polynomial of degree `n` between consecutive readings, a product of `1 - |x_i - mu| / a` [EQ-MEAS-GUM-100], and `arcsine_posterior(readings, a)` has an inverse-square-root singularity at each end, which the substitution `mu = lo + 2 (a - R) sin^2(theta / 2)` removes exactly [EQ-MEAS-GUM-101]. Both return a `ReadingPosterior` with the mean, the standard deviation, `pdf`, `cdf`, `quantile` and the shortest credible interval `interval(P)`, computed by adaptive Gauss-Legendre panels [EQ-MEAS-GUM-104]. The two laws have the support of the rectangular posterior, and the mean of the rectangular posterior (the midrange) for two readings and for readings symmetric about their midrange; they do not tend to it as `a` grows, because the posterior is a function of `mu / a`. The shortest interval of a U-shaped posterior is not symmetric: one arcsine reading has its shortest 95 % interval at an end of the support, shorter than the central one. Two readings equal to the largest value give a posterior that is not integrable and are rejected.

`reading_posterior(readings, law, scale, prior)` serves the same laws and the Student t, Laplace and rectangular laws of section 131 with a known scale, and accepts a Student t prior of the location, `student_t_location_prior(mean, scale, df)`, besides the flat and normal priors [EQ-MEAS-GUM-102]. The prior has the tail exponent `df + 1`: Laplace readings with a t prior of 3 degrees of freedom have a posterior with tail exponent 4, whose mean and standard deviation exist, and a moment that does not exist is `None`. The prior tends to the flat prior as its scale grows, with differences in the mean and the standard deviation of order `s^-2` (coefficient `-(nu + 1) / (2 nu) Cov(mu, (mu - m)^2)` under the flat posterior for the mean), and to the normal prior with the same location and scale as its degrees of freedom grow, with differences of order `1 / nu` (coefficient `Cov(mu, z^4 / 4 - z^2 / 2)` under the normal-prior posterior, `z = (mu - m) / s`) [EQ-MEAS-GUM-103]. The half-width or scale is known here; an unknown half-width of the triangular or arcsine law is not covered.

```python
from uncertis.uq import (
    arcsine_posterior,
    laplace_reading_law,
    normal_location_prior,
    reading_posterior,
    rectangular_posterior,
    rectangular_reading_law,
    student_t_location_prior,
    student_t_reading_law,
    triangular_posterior,
)

readings = [0.2, 0.9, 1.4, 2.1, 1.7]
rect = rectangular_posterior(readings, 1.5)
tri = triangular_posterior(readings, 1.5)
arc = arcsine_posterior(readings, 1.5)
rect.mean  # 1.15
tri.mean  # 1.20568
arc.mean  # 1.09607
rect.standard_deviation  # 0.317543
tri.standard_deviation  # 0.223146
arc.standard_deviation  # 0.400733
tri.support[0]  # 0.6
arc.support[1]  # 1.7
tri.interval(0.9)[0]  # 0.8455
tri.interval(0.9)[1]  # 1.57375
arc.interval(0.9)[0]  # 0.6
arc.interval(0.9)[1]  # 1.66984
tri.cdf(1.2)  # 0.474948
arc.cdf(1.2)  # 0.584369
one = arcsine_posterior([1.0], 2.0)
one.interval(0.95)[1] - one.interval(0.95)[0]  # 3.97538
heavy = student_t_location_prior(1.0, 0.3, 3.0)
laplace = reading_posterior(readings, laplace_reading_law(), 0.4)
laplace_t = reading_posterior(readings, laplace_reading_law(), 0.4, heavy)
laplace_n = reading_posterior(
    readings, laplace_reading_law(), 0.4, normal_location_prior(1.0, 0.3)
)
laplace.mean  # 1.35463
laplace_t.mean  # 1.20348
laplace_n.mean  # 1.18864
laplace_t.tail_exponent  # 4
laplace_t.standard_deviation  # 0.233286
laplace_n.standard_deviation  # 0.217771
wide = reading_posterior(
    readings, laplace_reading_law(), 0.4, student_t_location_prior(1.0, 100.0, 3.0)
)
wide.mean - laplace.mean  # -3.48731e-06
near = reading_posterior(
    readings, laplace_reading_law(), 0.4, student_t_location_prior(1.0, 0.3, 1000.0)
)
near.mean - laplace_n.mean  # 7.47459e-05
cauchy = reading_posterior([0.0], student_t_reading_law(1.0), 1.0)
cauchy.mean  # None
reading_posterior(readings, rectangular_reading_law(), 1.5, heavy).mean  # 1.05555
```

## 173. Power for binary and count readings with a random cluster effect

Readings that pass or fail, or that count events, come in clusters (a
laboratory, a batch, a device) whose own level varies on the logit or log
scale. A binary cluster of `m` readings has the event probability
`expit(b0 + b1 arm + u)` with `u ~ N(0, tau^2)` and a binomial total; a count
cluster has the rate `exp(b0 + b1 arm + u)` per reading and a Poisson total
with mean `m` times the rate [EQ-MEAS-PLAN-100]. The cluster summary is the
proportion or the rate, and the usual analysis tests the difference of the
arm means of the summaries with a pooled t test or a Wald test with unpooled
variances [EQ-MEAS-PLAN-101]. The treatment effect `b1` is on the link
scale, but the tested difference is that of the marginal means, which
`cluster_summary_moments` gives with the variance of a summary, the sum of the
variance of the cluster value and the mean reading variance over `m`; the
integrals over `u` are Gauss-Hermite sums, and the count case also has the
log-normal closed forms. `cluster_summary_distribution` returns the
probabilities of the cluster total, which a small cluster lets one enumerate.

`cluster_summary_power` treats the summaries as normal with those exact
moments and gives the noncentral-t or normal power at once; it is an
approximation, because the summaries are skewed and the sample variance moves
with the mean, so `simulate_cluster_response_power` is the reference. It draws
the cluster effect, the binomial or Poisson total by exact inversion, and
both tests, and reports the rejection rate with its Monte Carlo error, the
estimated arm difference and the moments of the simulated summaries [EQ-MEAS-PLAN-102]. With
no effect the rate is the size: the t test keeps its level with 20 clusters
per arm, while the normal reference of the Wald test rejects too often with 8.
When `tau` is small and `m` large the summary is nearly normal and the power
tends to the Gaussian random-intercept power of `cluster_treatment_power`,
which `gaussian_limit_power` evaluates at the delta-method components; the
gap falls like `tau^2` [EQ-MEAS-PLAN-103].

```python
from uncertis.measurement.design import (
    cluster_summary_moments,
    cluster_summary_power,
    gaussian_limit_power,
    simulate_cluster_response_power,
)

control = cluster_summary_moments("binary", -0.5, 0.7, 12)
treated = cluster_summary_moments("binary", 0.3, 0.7, 12)
control.mean  # 0.389202
control.variance  # 0.040809
treated.mean - control.mean  # 0.177934
cluster_summary_power("binary", -0.5, 0.8, 0.7, 12, 15)  # 0.63431
cluster_summary_power("binary", -0.5, 0.8, 0.7, 12, 15, test="wald")  # 0.664822
run = simulate_cluster_response_power(
    "binary", -0.5, 0.8, 0.7, 12, 15, replications=1000, seed=11
)
run.power.power  # 0.627
run.power.mcse  # 0.0152928
run.mean_difference  # 0.1749
counts = cluster_summary_moments("count", 0.2, 0.6, 8)
counts.mean  # 1.46228
counts.variance  # 1.10936
gaussian_limit_power("binary", -0.5, 0.035, 0.05, 1600, 15)  # 0.252114
cluster_summary_power("binary", -0.5, 0.035, 0.05, 1600, 15)  # 0.252052
```

## 174. A bias that reverts to a trend, and a Matern correlation with a varying length

The bias models of the earlier sections have either a level to which the bias returns
or a line along which it drifts. A sensor can do both: its bias is
`b(t) = mu + c (t - t0) + d(t)`, a line with an uncertain rate `c` plus an
Ornstein-Uhlenbeck deviation `d` that returns to the line with reversion time `tau`
[EQ-MEAS-FUS-110]. The state `(x, d, c)` is linear-Gaussian, the transition is
`diag(1, phi, 1)` with `phi = exp(-dt / tau)` and the deviation's exact process variance,
and the trend enters only through the observation row `(1, 1, t - t0)` of the fast
sensor, so `RevertingTrendBiasModel.fuse` is the augmented-state filter and smoother of
the earlier models with a time-dependent row, and its log-likelihood is the sum over the
innovations [EQ-MEAS-FUS-111]. It equals the dense Gaussian density of the stacked
readings to 6e-16 relative. The two limits are exact: with the rate held (a prior variance
of zero) it is `MeanRevertingBiasModel` on the readings minus the known line, and
with `tau` infinite and a constant rate it is `TrendingBiasModel`. The rate is one constant
for the whole record, so a rate that changes belongs to the trending model. In the example
a record of 48 ticks from `tau = 8` gives the rate -0.109 with standard deviation 0.043
against the simulated -0.095, and a log-likelihood 0.82 above that of the model that holds
the rate at zero. That gain is one record's, not a rule: over 150 seeded records with a
rate of standard deviation 0.5 the 95 % interval of the rate covers 0.953 of them, while the
model that ignores the rate covers the bias at the last time in 0.713.

The correlation of `nonstationary_correlation.gibbs_correlation` is squared-exponential.
`gibbs_matern_correlation` gives the Matern family for smoothness 1/2, 3/2 and 5/2 with the
same length-scale function [EQ-MEAS-FUS-112]: the Matern profile of
`r^2 = sum_d 2 (x_d - y_d)^2 / (l_d(x)^2 + l_d(y)^2)` times the prefactor of the Gibbs form.
For a constant length it is the stationary Matern correlation (2.8e-16 from
`stats.processes.CovarianceKernel`). The construction is classical and was not read, and positive
semidefiniteness is checked rather than assumed: the smallest eigenvalue of 54 random
matrices is positive for all three smoothness values, and the covariance builder refuses a
matrix that is not positive definite. The profile changes the correlation of the same pair:
in the example the points 0 and 0.4 have 0.426 for smoothness 5/2 and 0.307 for 1/2.

```python
import math

from uncertis.measurement import (
    RevertingTrendBiasModel,
    gibbs_matern_correlation,
)


def build(rate_variance):
    return RevertingTrendBiasModel(
        quantity_rate=0.05,
        drift_rate=0.3,
        reversion_time=8.0,
        fast_variance=0.05,
        reference_variance=0.02,
        quantity_prior_mean=0.0,
        quantity_prior_variance=0.5,
        bias_prior_variance=0.4,
        rate_prior_variance=rate_variance,
    )


model = build(0.25)
record = model.simulate(48, 0.5, 4, 1003)
args = (
    record.fast_times,
    record.fast_values,
    record.reference_times,
    record.reference_values,
)
fit = model.fuse(*args)
plain = model.to_mean_reverting().fuse(*args)
held = build(0.0).fuse(*args)


def width(x):
    return 0.3 + 0.5 * x[0] ** 2


points = [0.0, 0.4, 1.0, 1.5]
smooth = gibbs_matern_correlation(points, width, 2.5)
rough = gibbs_matern_correlation(points, width, 0.5)
record.true_rate  # -0.0950064
fit.rate_mean[-1]  # -0.109294
math.sqrt(fit.rate_variance[-1])  # 0.04263
fit.bias_mean[-1]  # -2.93787
record.true_bias[-1]  # -3.03724
math.sqrt(fit.bias_variance[-1])  # 0.234504
plain.bias_mean[-1]  # -2.85379
math.sqrt(plain.bias_variance[-1])  # 0.2322
fit.log_likelihood  # -47.0737
plain.log_likelihood  # -47.8981
held.log_likelihood  # -47.8981
held.rate_variance[-1]  # 0
smooth[0][1]  # 0.425887
smooth[1][2]  # 0.482842
rough[0][1]  # 0.306587
rough[1][2]  # 0.337752
```

## 175. The gain about a tail event and an exchange search for a nonlinear forward model

A mission question is often a yes-or-no event, "does the quantity `a' theta +
b` exceed `c`?". For linear-Gaussian readings the posterior of the quantity is
normal with a variance `s^2` that does not depend on the data, and its mean
varies over the data with variance `tau^2 = a' V a - s^2`, so the probability
of the event given the data is `Phi((mu - c) / s)` and the expected gain about
the binary event is `H(p0) - E H(Phi((mu - c) / s))`, a one-dimensional
quadrature however many parameters there are [EQ-MEAS-DES-120].
`tail_event_information_gain` returns it with its parts; it lies between 0 and
`ln 2`. For a target of any shape `nested_tail_event_gain` averages the log of
the ratio of two inner averages of the likelihood [EQ-MEAS-DES-121], and
`best_tail_event_design` picks the multiset of candidate points with the
largest gain [EQ-MEAS-DES-122]. For the straight line the best three runs for
the event "the prediction at `x = 0.5` exceeds 0.5" are (0.5, 1, 1), not the
spread design (-1, 0, 1) that serves the parameters.

When the reading is a nonlinear function of the parameters, `eta(x, theta)`,
the information matrix `M(theta) = sum_i J_i J_i' / s_i` depends on `theta`.
`local_design_criterion` is `ln det(M(theta_0) + V^-1)` at a guess and
`pseudo_bayesian_design_criterion` its mean over fixed draws of the prior
[EQ-MEAS-DES-123]; `nonlinear_exchange_design` runs the exchange search on
either, and `enumerate_nonlinear_design` scans all multisets of a small
candidate set. For a response linear in the parameters both criteria equal the
posterior log determinant and the search returns the D design of
`goal_oriented_exchange_design`. For an exponential decay the locally optimal
design moves with the guess of the rate.

```python
import math

from uncertis.measurement.design import (
    MeasurementAwareDesignProblem,
    NonlinearForwardProblem,
    best_tail_event_design,
    enumerate_nonlinear_design,
    nested_tail_event_gain,
    nonlinear_exchange_design,
    tail_event_information_gain,
)

line = MeasurementAwareDesignProblem(
    candidates=[-1, -0.5, 0, 0.5, 1], basis=lambda p: (1.0, p[0])
)
prior = ((1.0, 0.2), (0.2, 0.5))
spread = tail_event_information_gain(
    line, (-1, 0, 1), (0.0, 1.0), prior, (1.0, 0.5), 0.5
)
centre = tail_event_information_gain(
    line, (0.5, 0.5, 0.5), (0.0, 1.0), prior, (1.0, 0.5), 0.5
)
best = best_tail_event_design(line, 3, (0.0, 1.0), prior, (1.0, 0.5), 0.5)
nested = nested_tail_event_gain(
    line,
    (-1, 0, 1),
    (0.0, 1.0),
    prior,
    lambda t: t[0] + 0.5 * t[1],
    0.5,
    outer=400,
    inner=200,
    seed=2,
)
decay = NonlinearForwardProblem(
    candidates=[0.2 * k for k in range(1, 9)],
    response=lambda x, t: t[0] * math.exp(-t[1] * x[0]),
    noise_variance=lambda x: 0.05 + 0.02 * x[0],
)
slow = enumerate_nonlinear_design(decay, 3, guess=(1.0, 0.2))
fast = enumerate_nonlinear_design(decay, 3, guess=(1.0, 3.0))
found = nonlinear_exchange_design(decay, 3, guess=(1.0, 0.2), restarts=4)
robust = nonlinear_exchange_design(
    decay,
    4,
    criterion="pseudo_bayesian",
    prior_mean=(1.0, 1.0),
    prior_covariance=((0.04, 0.0), (0.0, 0.09)),
    draws=12,
    seed=3,
    restarts=4,
)
spread.gain  # 0.334855
centre.gain  # 0.372472
best.design  # ((0.5,), (1.0,), (1.0,))
best.gain  # 0.385587
nested.value  # 0.352682
slow.indices  # (0, 0, 7)
slow.criterion  # 6.06590
fast.indices  # (0, 0, 2)
found.criterion  # 6.06590
robust.design.points  # ((0.2,), (1.0,))
robust.criterion  # 6.85313
```

## 176. A retest rule for shaped regions and stopping with a heavy-tailed reading error

A bivariate item whose first reading falls close to the boundary of its
acceptance region can be measured again. `region_retest_risks` accepts at once
when the first reading is in a shrunk copy of the acceptance region, rejects at
once outside an enlarged copy, and otherwise reads again and decides on the
mean of the two readings in the nominal region [EQ-MEAS-CONF-090]. The risks
use that the mean reading and half the difference of the two readings are
independent, so one nested rule over the mean reading gives the probability of
accepting, the consumer's and producer's risks and the expected number of
readings [EQ-MEAS-CONF-091]; with an empty doubt zone they are the
single-reading risks of `region_global_risks`.

For a scalar reading with a Student-t or Laplace error the posterior of the
true value has no sufficient statistic, so `stopping_rule_risks` keeps the
posterior on a grid. The rule reads until the posterior probability of
conformity reaches an acceptance bound or falls to a rejection bound, or the
largest count is reached [EQ-MEAS-CONF-092]; `stopping_operating_characteristic`
gives the acceptance probability and the expected count at a fixed true value
[EQ-MEAS-CONF-093]. As the degrees of freedom of the Student-t error grow, with
its standard deviation fixed, the results tend to those of the normal error.
The stopping indicator is integrated to first order only, so check a result by
doubling `reading_panels`.

```python
from uncertis.engineering.risk import (
    Ellipse,
    laplace_reading_error,
    normal_reading_error,
    region_retest_risks,
    stopping_operating_characteristic,
    stopping_rule_risks,
    student_t_reading_error,
)

tol = Ellipse((0.0, 0.0), 1.0, 0.7, 0.3)
acc = Ellipse((0.0, 0.0), 0.9, 0.63, 0.3)
sq = ((0.25, 0.05), (0.05, 0.16))
se = ((0.04, 0.01), (0.01, 0.03))
once = region_retest_risks(tol, acc, (0.0, 0.0), sq, se, order=8)
twice = region_retest_risks(
    tol, acc, (0.0, 0.0), sq, se, inner_scale=0.8, outer_scale=1.2, order=8
)
rule = dict(accept_bound=0.9, reject_bound=0.1, max_readings=3)
t5 = stopping_rule_risks(0.0, 1.0, student_t_reading_error(1.0, 5.0), -1.0, 1.5, **rule)
lap = stopping_rule_risks(0.0, 1.0, laplace_reading_error(1.0), -1.0, 1.5, **rule)
nrm = stopping_rule_risks(0.0, 1.0, normal_reading_error(1.0), -1.0, 1.5, **rule)
oc = stopping_operating_characteristic(
    0.4, 0.0, 1.0, student_t_reading_error(1.0, 5.0), -1.0, 1.5, **rule
)

once.consumer_risk  # 0.0173575
twice.consumer_risk  # 0.0110499
once.producer_risk  # 0.140108
twice.producer_risk  # 0.111142
twice.expected_readings  # 1.28346
t5.consumer_risk  # 0.0969520
t5.expected_readings  # 2.01986
lap.consumer_risk  # 0.0907312
lap.expected_readings  # 2.03604
nrm.consumer_risk  # 0.105407
nrm.expected_readings  # 2.14722
oc.probability_accept  # 0.994862
oc.expected_readings  # 1.62703
```

## 177. Checks that find a failure by its age, and a Brownian drift in pieces

A check does not find every failure with the same probability: a failure that
happened just before the check is easier to miss than one that has been present
for a while. `AgeDetection` states the probability as a function of the time
since the failure, `p(a) = p_inf - (p_inf - p_0) exp(-a / s)`, rising from `p_0`
to `p_inf` [EQ-MEAS-TRC-090]. With it the probability that the failure at `x` is
found at the check `j tau` depends on `x`, so the expected cycle of age
replacement is an integral over the time of the failure of a sum over the checks
after it, which `aged_checked_cycle` evaluates with prefix sums and Gauss-Legendre
rules [EQ-MEAS-TRC-090]. With `p_0 = p_inf` it is the policy of
`imperfect_checked_cycle`, and with a rising function its detection probability
and undetected time lie between those of the constant policies at `p_0` and at
`p_inf`. The cost rate by the renewal-reward theorem and its minimizer over the
age follow [EQ-MEAS-TRC-091]; the rate is not smooth at the multiples of the
interval and it is not ordered by the detection probability, because earlier
detection also brings the replacement and its downtime forward.

The second model lets the drift and the diffusion of the error change at known
times (a change of use, of site or of a component). The increments of a history
are Gaussian with the mean and the variance added over the pieces they cover
[EQ-MEAS-TRC-092]; `fit_piecewise_brownian` maximizes the likelihood by Fisher
scoring, with the drift errors from the inverse information and the diffusion
errors by the delta method, and equals `fit_brownian_drift` for one piece
[EQ-MEAS-TRC-093]. An increment that straddles a break informs both pieces, so
the pieces are fitted together. The probability that the error stays inside the
limits is `piecewise_brownian_stay_probability`, a recursion of the killed
density over the pieces that equals `brownian_stay_probability` for one piece or
for pieces with equal parameters [EQ-MEAS-TRC-094].

```python
from uncertis.measurement import (
    AgeDetection,
    DriftHistory,
    ImperfectCheckCosts,
    aged_checked_cost_rate,
    aged_checked_cycle,
    fit_piecewise_brownian,
    imperfect_checked_cost_rate,
    optimal_aged_checked_age,
    piecewise_brownian_stay_probability,
)

costs = ImperfectCheckCosts(
    replacement_cost=1.0,
    failure_cost=5.0,
    undetected_cost_rate=2.0,
    downtime_detected=0.2,
    downtime_preventive=0.1,
    downtime_cost_rate=3.0,
)
rising = AgeDetection(initial=0.2, limit=0.9, time_constant=0.4)
cycle = aged_checked_cycle(1.4, 0.3, rising, 1.5, 2.0, costs)
flat_low = imperfect_checked_cost_rate(1.4, 0.3, 0.2, 1.5, 2.0, costs)
flat_high = imperfect_checked_cost_rate(1.4, 0.3, 0.9, 1.5, 2.0, costs)
best = optimal_aged_checked_age(0.3, rising, 1.5, 2.2, costs)
histories = [
    DriftHistory((0.0, 1.0, 2.5, 4.0, 5.5), (0.0, 0.4, 1.3, 0.9, 0.2)),
    DriftHistory((0.0, 0.8, 2.2, 3.1, 5.0), (0.0, 0.3, 0.9, 0.5, -0.2)),
    DriftHistory((0.0, 1.4, 1.9, 3.6, 5.8), (0.0, 0.8, 0.9, 0.5, -0.1)),
    DriftHistory((0.0, 0.6, 2.8, 4.4, 5.2), (0.0, 0.2, 1.4, 1.0, 0.7)),
]
fit = fit_piecewise_brownian(histories, [2.0])
stay = piecewise_brownian_stay_probability(
    3.0, [2.0], fit.drifts, fit.sigmas, -2.0, 2.0, 0.0
)
cycle.detected_probability  # 0.334444
cycle.undetected  # 0.171009
aged_checked_cost_rate(1.4, 0.3, rising, 1.5, 2.0, costs)  # 3.35638
flat_low  # 3.29005
flat_high  # 3.43557
best.age  # 0.692682
best.cost_rate  # 2.79787
fit.drifts[0]  # 0.626827
fit.drifts[1]  # -0.327009
fit.sigmas[0]  # 0.28001
fit.sigmas[1]  # 0.0961799
fit.se_drifts[1]  # 0.0284001
stay  # 0.961396
fit.stay_probability(3.0, -2.0, 2.0)  # 0.961396
```

## 178. The information of quantized readings and of readings correlated in time

A digital instrument reports the bin of a uniform quantizer of step `q`, not
the analogue reading `y ~ N(mu, sigma^2)`. The parameters then enter only
through the bin probabilities, and the Fisher information is the multinomial
one, `sum_k grad p_k grad p_k' / p_k` [EQ-MEAS-DES-130].
`quantized_point_information` returns it in `(mu, sigma)` and
`quantized_information` maps it to the parameter vector of a
`HeteroscedasticModel` and a design, beside the unquantized information. A
uniform dither added before the quantizer and not removed changes the bin law
to the Gaussian smoothed by the box, whose bin probabilities have a closed
form [EQ-MEAS-DES-131]; a dither that is subtracted afterwards leaves the
reading plus an independent uniform error, a continuous reading whose
information is a quadrature and does not depend on `mu` [EQ-MEAS-DES-132].
As `q` goes to zero all three tend to `1 / sigma^2` and `2 / sigma^2`; the
loss of the information of `mu` is measured to be `x / (1 + x)` with `x = q^2
/ (12 sigma^2)` (twice `x` for the non-subtractive dither of width `q`), a
log-log slope of 2 [EQ-MEAS-DES-133]. With a step coarser than the noise the
undithered information depends on where the mean sits in its bin: 0.0176 at a
bin centre and 3.98 at an edge in the block below, while a subtractive dither
gives 1.51 at every offset and a non-subtractive one lies between.
`best_quantized_design` picks the D or A multiset of design points and
`best_dither_width` the width on a grid, both by exhaustion, and
`quantized_score` with `simulate_quantized_readings` give the score whose mean
is zero and whose covariance is the information [EQ-MEAS-DES-134].

For a linear model `y = F theta + e` with an AR(1) error the information is
`F' Sigma^-1 F`, and the exact inverse of the AR(1) covariance is tridiagonal:
`ar1_information` adds the first row and each later row after removing the
part predicted by its predecessor, `(f_{i+1} - r_i f_i) / sqrt(1 - r_i^2)`,
with `r_i = rho^(t_{i+1} - t_i)`, and needs no inversion [EQ-MEAS-DES-135]. At
`rho = 0` it is `F'F / sigma^2`. `best_ar1_ordering` tries every ordering of a
set of rows in time and `best_ar1_spacing` every subset of candidate times
[EQ-MEAS-DES-136]; with `rho = 0.8` the best four of the times 0 to 9 for a
straight line are not the two ends and the two next to them that serve
independent readings (0, 1, 8, 9) but the evenly spread 0, 3, 6, 9.

```python
from uncertis.measurement.design import (
    HeteroscedasticModel,
    Quantizer,
    ar1_information,
    best_ar1_spacing,
    best_dither_width,
    quantized_point_information,
    relative_information_loss,
)

fine = quantized_point_information(0.0, 0.4, Quantizer(0.001))[0][0]
centre = quantized_point_information(0.0, 0.4, Quantizer(3.0))[0][0]
edge = quantized_point_information(1.5, 0.4, Quantizer(3.0))[0][0]
dithered = quantized_point_information(0.0, 0.4, Quantizer(3.0, "non_subtractive"))[0][
    0
]
subtracted = quantized_point_information(0.0, 0.4, Quantizer(3.0, "subtractive"))[0][0]
loss = relative_information_loss(0.13, 1.0, Quantizer(0.2))[0]
level_model = HeteroscedasticModel(
    lambda th, d: th[0],
    lambda th, d: 0.4,
    1,
    mean_gradient=lambda th, d: (1.0,),
    noise_gradient=lambda th, d: (0.0,),
)
width = best_dither_width(level_model, (0.0,), (0.0,), 3.0, (0.0, 1.0, 2.0, 3.0, 4.0))
correlated = ar1_information([(1.0,)] * 5, 0.8, 1.0)[0][0]
independent = ar1_information([(1.0,)] * 5, 0.0, 1.0)[0][0]
spacing = best_ar1_spacing(
    [(float(t), (1.0, float(t))) for t in range(10)], 4, 0.8, 1.0
)
fine  # 6.25000
centre  # 0.0175763
edge  # 3.97887
dithered  # 1.04443
subtracted  # 1.50533
loss  # 0.00332226
width[0]  # 3.00000
width[1]  # 0.0434698
correlated  # 1.44444
independent  # 5.00000
spacing.times  # (0.0, 3.0, 6.0, 9.0)
spacing.value  # 4.52673
```

## 179. A smooth attitude between samples: squad

The spherical linear rule of section 158 turns at a constant rate between two
samples and changes rate at the next one, so the angular velocity of the
interpolated attitude jumps at every interior sample. Squad removes the jump.
Between `q_i` and `q_(i+1)` it interpolates the spherical linear curve of the
samples with the spherical linear curve of two inner control points, with the
weight `2 s (1 - s)`, and the control point of an interior sample is the sample
turned by minus a quarter of the sum of the rotation vectors to its two
neighbours [EQ-MEAS-TIME-090]. The curve and the control point are classical
and were not read; the tests compare them with a nested sine formula and with
the right-sided form of the control point. The first and last sample are their
own control points. With equally spaced samples of a constant-rate rotation the
control points are the samples and squad is the spherical linear curve. The
angular velocity with respect to the interval fraction is `(D_i - B_i) / 2` on
both sides of an interior sample, with `D_i` and `B_i` the rotation vectors to
the next and the previous sample, where the spherical linear rule has `D_i` and
`-B_i` [EQ-MEAS-TIME-091]. In time this is continuous for equal spacing only:
with unequal intervals the velocity in time jumps by the ratio of their lengths.

`squad_attitude` returns the attitude with the first-order covariance of its
error from the joint covariance of the sample errors [EQ-MEAS-TIME-092]. Squad
depends on the two neighbouring samples and on the one before and the one after
them, so the Jacobian has up to four 3 x 3 blocks (three or two at the ends of
the record), and the window of samples it spans is `first_sample` and the number
of blocks. In the block below the squad velocity at `t = 2` agrees on both sides
within the step while the spherical linear rule jumps by 0.583 rad per unit
time, and at the sample time the covariance is the sample covariance.

```python
from uncertis.measurement import (
    Quaternion,
    SampledAttitude,
    interpolate_attitude,
    rotation_vector_of,
    squad_attitude,
    squad_control_points,
)

times = (0.0, 1.0, 2.0, 3.0, 4.0)
quats = tuple(
    Quaternion.from_euler_zyx(0.5 * k, 0.3 * (k % 2), 0.1 * k * k) for k in range(5)
)
cov = tuple(tuple(1e-4 if i == j else 0.0 for j in range(15)) for i in range(15))
record = SampledAttitude("body", "ned", times, quats, cov)
points = squad_control_points(record)
shift = rotation_vector_of(points[2] * quats[2].inverse())
step = 1e-6
left = rotation_vector_of(
    squad_attitude(record, 2.0).quaternion
    * squad_attitude(record, 2.0 - step).quaternion.inverse()
)
right = rotation_vector_of(
    squad_attitude(record, 2.0 + step).quaternion
    * squad_attitude(record, 2.0).quaternion.inverse()
)
lin_left = rotation_vector_of(
    interpolate_attitude(record, 2.0).quaternion
    * interpolate_attitude(record, 2.0 - step).quaternion.inverse()
)
lin_right = rotation_vector_of(
    interpolate_attitude(record, 2.0 + step).quaternion
    * interpolate_attitude(record, 2.0).quaternion.inverse()
)
jump_squad = max(abs(a - b) for a, b in zip(right, left, strict=True)) / step
jump_slerp = max(abs(a - b) for a, b in zip(lin_right, lin_left, strict=True)) / step
mid = squad_attitude(record, 1.5)
end = squad_attitude(record, 3.5)
shift[0]  # 0.136871
jump_squad < 1e-5  # True
jump_slerp  # 0.582526
mid.first_sample  # 0
len(mid.jacobian[0]) // 3  # 4
len(end.jacobian[0]) // 3  # 3
mid.covariance[0][0]  # 6.41039e-05
squad_attitude(record, 2.0).covariance[0][0]  # 0.000100000
```

## 180. A Graeco-Latin square of order 10 by a search for an orthogonal mate

`graeco_latin_square` builds a Graeco-Latin square only when every prime-power
factor of the order is at least 3, so it refuses the orders 6, 10, 14 and
every other order that is 2 modulo 4. `find_orthogonal_mate` goes the other
way: it takes a Latin square and searches for a Latin square orthogonal to it.
A mate is the same thing as a partition of the `n^2` cells into `n` disjoint
transversals, sets of `n` cells with one cell in each row and column and `n`
distinct symbols, and the symbol of the mate in a cell is the number of the
transversal through it [EQ-MEAS-DOE-120]. The search lists the transversals
(`enumerate_transversals`) and then chooses `n` disjoint ones that cover every
cell by an exact-cover search, always branching on the uncovered cell that lies
on the fewest remaining transversals [EQ-MEAS-DOE-121]. It returns one of three
results: `found` with the mate, `no_mate` when the whole tree was explored (the
cyclic square of even order has no transversal at all, so it ends at once), or
`not_found_within_budget` when the node budget stopped it; the last says nothing
about whether a mate exists and is a status, never an exception. For order 6
the search over the transversals is exhaustive and finds no mate for every
square tried, which agrees with Tarry's result, quoted and not re-derived; a
list of squares proves nothing about the others.

For order 10, `search_graeco_latin_square` tries the squares of a seeded
sequence, each the cyclic square after 200 random cycle switches of two rows
(a step that keeps a Latin square [EQ-MEAS-DOE-122]; the walk is not claimed to
be uniform). From seed 0 the first square has 796 transversals and no mate, and
the second has 844 and a mate, which is stored so that
`graeco_latin_square_search(10)` returns it at once. The pair has all 100
ordered symbol pairs exactly once. A square of order 14 has so many
transversals that the pure Python listing does not finish within a test budget,
so the search returns `not_found_within_budget` there.

```python
from uncertis.measurement.design import (
    count_graeco_latin_pairs,
    enumerate_transversals,
    find_orthogonal_mate,
    graeco_latin_square_search,
    random_latin_square,
    search_graeco_latin_square,
)

cyclic7 = tuple(tuple((i + j) % 7 for j in range(7)) for i in range(7))
cyclic8 = tuple(tuple((i + j) % 8 for j in range(8)) for i in range(8))
six = random_latin_square(6, seed=0)
ten = search_graeco_latin_square(10, seed=0)
latin, greek = graeco_latin_square_search(10)

enumerate_transversals(cyclic7).count  # 133
enumerate_transversals(cyclic8).count  # 0
find_orthogonal_mate(cyclic8).status  # 'no_mate'
find_orthogonal_mate(six).transversal_count  # 8
find_orthogonal_mate(six).status  # 'no_mate'
find_orthogonal_mate(six).exhaustive  # True
find_orthogonal_mate(latin, node_budget=50).status  # 'not_found_within_budget'
ten.status  # 'found'
ten.square_index  # 1
ten.transversal_counts  # (796, 844)
ten.outcomes  # ('no_mate', 'found')
count_graeco_latin_pairs(latin, greek).distinct_pairs  # 100
count_graeco_latin_pairs(latin, greek).exactly_once  # True
```

## 181. Universal-inference e-processes for Poisson and exponential rates

A rate measured by counts over given exposures (events per unit time, defects
per area) or by waiting times between events is tested with the running
likelihood ratio of universal inference. The Poisson count `x` over exposure
`t` and the exponential waiting time `x` share the kernel `lambda^k
exp(-lambda t)`, with `(k, t) = (x, t)` and `(1, x)`, so one routine serves
both [EQ-MEAS-PLAN-110]. The denominator is that kernel maximised over the
null, at `K_n / T_n` clipped to the null side for a one-sided null; the
numerator is a predictable product, either the Poisson or exponential density
at the plug-in rate `(a + K) / (b + T)` of a Gamma(`a`, `b`) posterior mean
(`numerator="plugin"`, the default) or the Gamma mixture, the product of the
posterior predictive laws (`numerator="mixture"`). Whichever is used,
Ville's inequality bounds the chance that the process ever reaches `1 / alpha`
by `alpha` at every rate of the null; the guide and the tests treat this bound
as checked by simulation and by exact recursion, not as proved here.
`poisson_e_process` and `exponential_e_process` give the log e-values, the
first crossing and the anytime p-value, and the one-sided value is never above
the two-sided one.

Only the mixture depends on the readings through `(n, S_n)`, because the
Poisson density at the posterior-mean rate is not the predictive law. For unit
exposures `poisson_exact_crossing` therefore carries the probability of not
having crossed over the running sum and returns the crossing probability by
every horizon, with the omitted tail mass reported
[EQ-MEAS-PLAN-111]. `rate_confidence_sequence` inverts the simple-null
process over a grid of rates: the set is an interval, its ends are refined by
bisection and clipped ends are flagged, and its running intersection keeps the
time-uniform guarantee [EQ-MEAS-PLAN-112]. `simulate_rate_study` and
`simulate_rate_coverage` give seeded type I error, power and coverage with
their standard errors [EQ-MEAS-PLAN-113].

```python
from uncertis.measurement.design import (
    exponential_e_process,
    poisson_e_process,
    poisson_exact_crossing,
    poisson_log_e_process,
    rate_confidence_sequence,
    rate_log_grid,
    simulate_rate_study,
)

counts = [4, 7, 3, 6, 8, 5, 9, 6]
waits = [0.31, 0.12, 0.45, 0.22, 0.08, 0.37, 0.15, 0.26]
alt = poisson_e_process(counts, null_rate=3.0, alternative="greater")
alt.stop_index  # None
alt.anytime_p_value  # 0.053528
alt.log_e_values[-1]  # 2.92755
two = poisson_e_process(counts, null_rate=3.0)
two.log_e_values[-1] - alt.log_e_values[-1]  # 0
below = poisson_e_process(counts, null_rate=8.0, alternative="greater")
below.rejects  # False
below.log_e_values[-1]  # -6.34351
exposure = [2.0, 1.0, 0.5, 1.5, 3.0, 1.0, 2.5, 1.5]
poisson_e_process(counts, null_rate=3.0, exposures=exposure).log_e_values[
    -1
]  # -2.88756
wait = exponential_e_process(waits, null_rate=2.0, alternative="greater")
wait.rejects  # False
wait.log_e_values[-1]  # -0.0264623
mixture = poisson_log_e_process(counts, 3.0, alternative="greater", numerator="mixture")
mixture[-1]  # 4.27653
exact = poisson_exact_crossing(3.0, 3.0, 40, alternative="greater", alpha=0.05)
exact.crossing_probability  # 0.000500853
exact.omitted_mass < 1e-11  # True
power = poisson_exact_crossing(4.5, 3.0, 40, alternative="greater", alpha=0.05)
power.crossing_probability  # 0.907845
power.mean_stop  # 20.806
grid = rate_log_grid(0.5, 30.0, 80)
seq = rate_confidence_sequence("poisson", counts, grid, alpha=0.05)
seq.lower[-1]  # 2.9915
seq.upper[-1]  # 10.5584
seq.running_lower[-1]  # 2.9915
seq.upper[0]  # 14.7647
study = simulate_rate_study("poisson", 3.0, 3.0, 40, replications=400, seed=7)
study.rejection_rate  # 0
study.two_sided_rejection_rate  # 0.02
```

## 182. An EWMA limit for readings standardized by an estimated AR(1) baseline

The EWMA chart of [EQ-MEAS-QC-011] standardizes its readings with a mean and a
scale and, with independent readings, signals at `L sqrt(lambda / (2 -
lambda))`. When the readings are a stationary AR(1) process the variance of the
statistic changes: for unit marginal variance and `a = 1 - lambda` it is
`lambda / (2 - lambda) * (1 + a phi) / (1 - a phi)` in the limit, and
`ewma_ar1_variance` gives it at any number of readings by a two-term recursion
[EQ-MEAS-QC-090]. As for the CUSUM, a chart with limit `h` has signalled
within a horizon `T` exactly when the peak of `|y_t|` reaches `h`, so for known
parameters the limit with false-alarm probability `alpha` is the `1 - alpha`
quantile of the peak of a standardized AR(1) path (`known_parameter_ewma_limit`),
and `ewma_false_alarm_probability` and `ewma_run_length_study` simulate the
probability and the run length with their standard errors [EQ-MEAS-QC-091].
The limit of the independent-reading chart is far too small for correlated
readings: in the block below it is applied at `phi = 0.5` and signals in about
61 percent of the paths.

When the mean, scale and `phi` come from a Phase I record of `m` readings, the
plug-in limit signals too often, because the estimates are wrong and the
estimated `phi` moves the limit. `estimated_ewma_chart` fits the record with
`fit_ar1` and uses `h = lambda_m H(phi_hat)` with a parametric-bootstrap
multiplier of the whole procedure, the route of the CUSUM module: a direct
calibration would need the unknown true coefficient, and by location and scale
invariance the multiplier depends on the data only through `m` and `phi_hat`
[EQ-MEAS-QC-092]. `EstimatedEwmaChart.monitor` returns the `EwmaMonitor` with
the fitted target and scale. `ewma_direct_limit` is the constant limit that
holds the averaged false-alarm probability at `alpha` for a given true
coefficient [EQ-MEAS-QC-093]; it falls with the record length towards the
known-parameter limit, 2.59 at 20 readings and 1.77 at 150 in the block below
against 1.64.

```python
import random

from uncertis.measurement import (
    ar1_simulate,
    estimated_ewma_chart,
    ewma_ar1_variance,
    ewma_direct_limit,
    ewma_false_alarm_probability,
    fit_ar1,
    known_parameter_ewma_limit,
)

record = ar1_simulate(60, 10.0, 4.0, 0.5, random.Random(7))
fit = fit_ar1(record, errors=False)
chart = estimated_ewma_chart(
    record, 0.2, 100, 0.05, n_boot=300, known_paths=500, seed=1
)
independent = ewma_ar1_variance(0.2, 0.0)
correlated = ewma_ar1_variance(0.2, 0.5)
first_five = ewma_ar1_variance(0.2, 0.5, 5)
known_iid = known_parameter_ewma_limit(0.0, 0.2, 100, 0.05, n_paths=2000, seed=1)
known_ar1 = known_parameter_ewma_limit(0.5, 0.2, 100, 0.05, n_paths=2000, seed=1)
reused = ewma_false_alarm_probability(0.5, 0.2, known_iid, 100, n_paths=2000, seed=2)
short = ewma_direct_limit(0.5, 20, 0.2, 100, 0.05, n_worlds=800, seed=3)
long = ewma_direct_limit(0.5, 150, 0.2, 100, 0.05, n_worlds=800, seed=3)
independent  # 0.111111
correlated  # 0.259259
first_five  # 0.209836
known_iid  # 1.1297
known_ar1  # 1.64479
reused[0]  # 0.611
short  # 2.59471
long  # 1.77049
fit.phi  # 0.488154
chart.plug_in_limit  # 1.66603
chart.multiplier  # 1.33676
chart.corrected_limit  # 2.22709
chart.ar1_width()  # 4.42332
```

## 183. Box-Jenkins identification by prediction error

The output-error model of an earlier section treats the disturbance as white at
the output, and ARMAX forces the transfer function and the noise to share one
denominator. The Box-Jenkins model `y = q^-k B / F u + C / D e` gives them
separate dynamics: `B / F` for the input path and `C / D` for the noise.
`box_jenkins_prediction_errors` computes the one-step prediction error `e = (D
/ C) (y - q^-k B / F u)` from zero initial states [EQ-MEAS-SIG-140]; for a
record generated from rest by the model it returns the generating innovations
at the true parameters up to rounding. `box_jenkins_fit` minimizes the sum of
squared prediction errors by Gauss-Newton with step halving, with the
sensitivities obtained by filtering through `1 / C` [EQ-MEAS-SIG-141]. The
start is the output-error fit of `(nb, nf)`, `c = 0` and an AR(nd) fit of the
output-error residual for `d`; an unstable `F` or `D`, a non-minimum-phase `C`,
a rank-deficient sensitivity matrix and a lack of convergence are refused. The
covariance is `s^2 (J^T J)^-1` and the intervals use Student's t on `n - p`
degrees of freedom [EQ-MEAS-SIG-142]. A step is accepted when the criterion
does not increase, and the fit stops when the largest step is below
`tolerance`. With `nc = nd = 0` the fit is the output-error fit.
`select_box_jenkins_order` fits a grid of `(nb, nc, nd, nf)` and scores AIC,
AICc and BIC on the prediction-error sum of squares of a common sample with the
conventions of the output-error selection [EQ-MEAS-SIG-143]. The estimate is a
local minimizer from the stated start. In the record below the output-error fit
still finds a denominator coefficient near the generating value, but its
residual variance (1.94655) is about eight times the innovation variance 0.25
because it counts the coloured noise as error, while the Box-Jenkins residual
variance is 0.249091.

```python
import random
from uncertis.measurement import (
    box_jenkins_fit,
    box_jenkins_prediction_errors,
    output_error_fit,
    select_box_jenkins_order,
)

rng = random.Random(7)
n = 300
u = [rng.gauss(0, 1) for _ in range(n)]
e = [0.5 * rng.gauss(0, 1) for _ in range(n)]
w = []
v = []
for t in range(n):
    w.append(
        (u[t - 1] if t >= 1 else 0.0)
        + 0.5 * (u[t - 2] if t >= 2 else 0.0)
        + 0.7 * (w[t - 1] if t >= 1 else 0.0)
    )
    v.append(
        e[t] + 0.5 * (e[t - 1] if t >= 1 else 0.0) + 0.8 * (v[t - 1] if t >= 1 else 0.0)
    )
y = [a + b for a, b in zip(w, v)]
errors = box_jenkins_prediction_errors(y, u, [1.0, 0.5], [-0.7], [0.5], [-0.8])
max(abs(a - b) for a, b in zip(errors, e)) < 1e-12  # True
fit = box_jenkins_fit(y, u, 2, 1, 1, 1)
fit.b[0]  # 0.994472
fit.f[0]  # -0.710815
fit.c[0]  # 0.552792
fit.d[0]  # -0.848072
fit.standard_errors[0]  # 0.0285638
fit.residual_variance  # 0.249091
oe = output_error_fit(y, u, 2, 1)
oe.f[0]  # -0.718057
oe.residual_variance  # 1.94655
sel = select_box_jenkins_order(y, u, 2, 1, 1, 1, nf_min=1)
sel.selected("bic")  # (2, 1, 1, 1)
```

## 184. A likelihood-ratio interval of the reversion time and a bias with an unknown noise variance

The maximum-likelihood fit of a mean-reverting bias gives a Wald interval of the reversion time `tau` on the log scale, and it takes the noise variance `R` of a reading as known. Two things go wrong in practice: a record that is short against `tau` has a likelihood that is flat in `tau` on one side, so a symmetric interval on the log scale is a poor description of it, and the noise variance of a sensor is often not known. The profile log-likelihood of `tau` is the maximum of the log-likelihood over the level and the stationary spread for each `tau` [EQ-MEAS-FUS-120]. The level is closed: the Kalman innovations of the readings minus the level are linear in the level and their variances do not depend on it, so the log-likelihood is a quadratic in the level and its maximum is the generalised least squares level, with variance `1 / sum x_k^2 / S_k`. The spread is found by a one-dimensional search over a function of `log sigma` that can have two maxima (the white-noise limit `sigma -> 0` and an interior one), so every local maximum of a grid is refined and the best kept, and the grid is extended upward when the best point is the last. The maximum of the profile over `tau` is the maximum of `fit_bias_reversion`. The likelihood-ratio interval is the set of `tau` whose profile is within `q / 2` of the maximum, with `q` the chi-square quantile with one degree of freedom (the squared normal quantile) [EQ-MEAS-FUS-121]. Its ends are roots found on `log tau` from a search in steps of a factor four, and an end the profile does not reach inside the search limits is returned open (`0` or `inf`) with a flag, which is what a record that is short against `tau` produces. A dip of the profile that begins and ends between two steps is not seen, and `ends_verified` reports that the excess at each closed end is small. No nominal coverage is claimed: on 40 unit-spaced readings with `tau = 5` the likelihood-ratio interval covered 0.9167 of 24 seeded records and the Wald interval 0.8333, and larger runs gave 0.9333 against 0.8667 (60 records) and 0.9333 against 0.8500 (120 records); the Wald interval falls short of 0.95 there, while 0.9333 over 120 records is 0.84 standard errors (0.020) below 0.95, which is no evidence of a shortfall.

With `R` unknown the likelihood is the same recursion evaluated for any `R >= 0` [EQ-MEAS-FUS-122]. `R` and the stationary variance `sigma^2` are separated only by the correlation of neighbouring readings: when `tau` is small against the gaps every reading is an independent draw with variance `sigma^2 + R` and any split of that sum has the same likelihood, so the fit cannot identify `R`; the fit often reports the boundary, and it reports `identified = False` when the condition number of the information exceeds 1e3 (a threshold chosen here), but a few records of such a design still pass it. `fit_bias_reversion_unknown_noise` maximizes the level-profiled likelihood over `log tau`, `log sigma` and `log R`, compares it with the maximum at the boundary `R = 0`, and reports the boundary when the interior is not larger by more than `1e-8` (`boundary` is true and `R` has no interval); the covariance of the log parameters is the inverse Hessian of the profile, which is the corresponding block of the inverse full information [EQ-MEAS-FUS-123]. The level interval uses the standard error given the covariance parameters and ignores their estimation. In the example below 60 readings give an estimate of `R` of 0.067 (true 0.25) with a very wide interval, and the interval of the level covers 0.85 of 80 seeded records (built at the true parameters it covers 0.9875, so the plug-in variance, too small because `tau` is estimated low, is the cause), so the example is a warning about how little 60 readings say about `R` and not a recommendation of the fit.

```python
from uncertis.measurement import (
    fit_bias_reversion,
    fit_bias_reversion_unknown_noise,
    noisy_reversion_log_likelihood,
    reversion_profile_interval,
    reversion_profile_log_likelihood,
    simulate_bias_readings,
)

times = [0.5 * k for k in range(1, 61)]
readings, bias = simulate_bias_readings(times, 0.25, 0.4, 3.0, 1.0, 500)
fit = fit_bias_reversion(times, readings, 0.25)
interval = reversion_profile_interval(times, readings, 0.25)
at_three = reversion_profile_log_likelihood(times, readings, 0.25, 3.0)
free = fit_bias_reversion_unknown_noise(times, readings)
white = [1.0 * k for k in range(1, 21)]
split_a = noisy_reversion_log_likelihood(white, readings[:20], 0.25, 0.0, 0.001, 1.0)
split_b = noisy_reversion_log_likelihood(white, readings[:20], 1.0, 0.0, 0.001, 0.5)
fit.reversion_time  # 3.13522
fit.reversion_time_interval[0]  # 1.12445
fit.reversion_time_interval[1]  # 8.74171
interval.lower  # 1.36412
interval.upper  # 18.8565
interval.threshold  # 3.84146
interval.upper_open  # False
at_three.log_likelihood  # -68.4438
fit.log_likelihood  # -68.4401
free.reversion_time  # 2.31777
free.stationary_sd  # 1.10482
free.noise_variance  # 0.0670487
free.log_likelihood  # -66.6961
free.noise_variance_interval[0]  # 0.00461972
free.noise_variance_interval[1]  # 0.97312
free.boundary  # False
abs(split_a - split_b) < 1e-12  # True
```

## 185. A guard band of a polyhedron that meets a target risk

A polyhedral acceptance region is usually the tolerance polyhedron made
smaller, either by a common factor about a centre inside it or by moving every
face inward by a common distance [EQ-MEAS-CONF-100]. `polyhedron_guard_band`
finds the factor or the distance at which the global consumer's risk equals a
target. The consumer's risk does not fall when the region grows, so the root is
bracketed from the neutral value (factor 1, distance 0) and solved by Brent's
method [EQ-MEAS-CONF-101]. The risk is that of the shifted lattice rule of
`polyhedron_global_risks`, which has fixed shifts and is therefore the same
function on every call: the root is the root of the rule, and the result
carries the standard error that the rule reports for the consumer's risk, the
slope of the risk at the root, the parameter error (that standard error over
the slope, a heuristic and not a bound) and the producer's risk the guard band
costs. A target above the risk of the base region widens it.

`polyhedron_specific_guard_band` does the same for a target on the largest
specific consumer's risk over the acceptance region [EQ-MEAS-CONF-102]. The
conformance probability given a reading is log-concave in the reading, so
the largest risk over a bounded polyhedron is attained at a vertex and
`polyhedron_vertices` lists them; no search over the boundary is involved. An
unbounded acceptance region is refused, and a base region that already meets
the target is returned unchanged.

```python
from uncertis.engineering.risk import (
    Polyhedron,
    inset_polyhedron,
    polyhedron_guard_band,
    polyhedron_specific_guard_band,
    polyhedron_vertices,
)

tol = Polyhedron(
    ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0), (1.0, 1.0)),
    (2.0, 2.0, 2.0, 2.0, 3.0),
)
sq = ((1.0, 0.4), (0.4, 1.2))
se = ((0.2, 0.05), (0.05, 0.1))
rule = dict(lattice_copies=2)
factor = polyhedron_guard_band(tol, (0.0, 0.0), sq, se, 0.01, centre=(0.0, 0.0), **rule)
distance = polyhedron_guard_band(tol, (0.0, 0.0), sq, se, 0.01, mode="distance", **rule)
worst = polyhedron_specific_guard_band(
    tol, se, 0.05, prior_mean=(0.0, 0.0), prior_covariance=sq, **rule
)

len(polyhedron_vertices(tol))  # 5
len(polyhedron_vertices(inset_polyhedron(tol, 0.5)))  # 5
factor.parameter  # 0.884891
factor.risks.consumer_risk  # 0.0100000
factor.producer_risk  # 0.112012
distance.parameter  # 0.232872
distance.producer_risk  # 0.112168
worst.parameter  # 0.698460
worst.boundary_risk  # 0.0500000
worst.worst_vertex[0]  # 0.758768
```

## 186. Parameter uncertainty in the stay probability and an estimated break time

The probability that the error of an instrument stays inside its tolerance for
a horizon, given the filtered state at the last reading, is computed at the
fitted drift, variance rate and noise variance as if they were known. Give the
estimator its asymptotic normal law on the scale `(mu, log s2, log r)`, with
the inverse of the observed information (second differences of the
log-likelihood at the fit) as covariance [EQ-MEAS-TRC-100].
`stay_probability_uncertainty` then returns the plug-in probability, its
first-order standard error `sqrt(g' Sigma g)` with the gradient `g` of the
whole map from the parameters to the probability, and the probability averaged
over that law by a tensor Gauss-Hermite rule of `order` nodes per parameter
[EQ-MEAS-TRC-101]. When the noise variance is given or estimated as zero it is
held and the parameters are `(mu, log s2)`. The average is not a posterior: it
has no prior and no coverage claim, and for a few readings the normal law is a
rough approximation. In the block below the average is 0.109 against the
plug-in 0.102, and the standard error 0.072 shows how little three short
histories say about a probability of staying for five time units.

When the drift changes at an unknown time, `fit_break_time` maximizes the
profile likelihood of one break between two pieces [EQ-MEAS-TRC-102]. The
overlaps of an increment with the pieces are continuous in the break, so the
likelihood is continuous with a possible kink at each reading time. When an
increment straddles the break the likelihood in the pieces' parameters is not
concave, so the inner fit is the best of several Fisher-scoring runs (the
straddling increments dropped, given to either piece, and the neighbouring
break time's estimate); it is the best point found, not a proved global
maximum. The search evaluates every reading time in the admissible range (a
break must leave `min_increments` whole increments on each side) and at least
`inner` interior points of every cell (more in long cells), then refines by
golden section around the three best scan points. It is a scan with local
refinements, not a proof of a global maximum, and it gives no interval for the
break time.
`break_likelihood_ratio_test` compares the best break with no break. The break
time is not identified under the null, so the statistic has no chi-square law;
its null law is that of the same statistic on a seeded parametric bootstrap
from the one-piece fit, and for given reading times it does not depend on the
drift and diffusion of that fit, so the draws reproduce it up to Monte Carlo
error for readings without noise (with noisy readings it is not calibrated)
[EQ-MEAS-TRC-103]. The p-value `(1 + #{T* >= T}) / (1 + B)` cannot be
below `1 / (B + 1)`.

```python
from uncertis.measurement import (
    DriftHistory,
    break_likelihood_ratio_test,
    fit_break_time,
    fit_noisy_brownian,
    stay_probability_uncertainty,
)

times = (0.0, 0.8, 2.0, 3.1, 4.0, 5.2, 6.0, 7.5)
histories = [
    DriftHistory(times, (-0.369, -0.317, 0.199, -0.947, -1.254, -0.795, 0.547, 0.988)),
    DriftHistory(times, (-0.405, 0.065, -0.625, -0.906, 0.788, 1.802, 1.857, 2.492)),
    DriftHistory(times, (0.307, -0.570, 0.843, 1.678, 1.368, 1.810, 1.951, 1.639)),
]
fit = fit_noisy_brownian(histories, noise_variance=0.095)
risk = stay_probability_uncertainty(
    histories, fit, 5.0, -1.5, 1.5, order=4, panel_order=8
)
readings = DriftHistory(
    tuple(float(t) for t in range(17)),
    (
        0.0,
        0.433,
        1.346,
        2.445,
        3.091,
        3.492,
        4.272,
        5.216,
        6.345,
        5.611,
        3.776,
        3.541,
        3.12,
        3.547,
        3.533,
        2.652,
        1.632,
    ),
)
found = fit_break_time([readings], min_increments=4, inner=1)
test = break_likelihood_ratio_test(
    [readings], n_bootstrap=19, seed=3, min_increments=4, inner=1
)
fit.drift  # 0.258036
fit.sigma2  # 0.362297
risk.plug_in  # 0.101801
risk.standard_error  # 0.0718607
risk.averaged  # 0.109292
risk.parameters  # ('drift', 'log_sigma2')
found.break_time  # 8.00000
found.fit.drifts  # (0.793125, -0.589125)
found.fit.sigmas  # (0.261910, 0.648169)
test.statistic  # 23.1623
test.p_value  # 0.0500000
```

## 187. The second order of an interpolated attitude

The first-order covariance of an interpolated attitude (section 158) treats the
error of the interpolation as a linear function of the errors of the two
samples. The error is not linear: it is the rotation vector of the true
interpolated attitude relative to the nominal one, a smooth function of the
stacked sample errors, so for errors that are not small the covariance has a
relative error of the order of the square of the error scale and the mean of
the error is not zero. `interpolate_attitude_second_order` expands that
function to degree three in the Gaussian sample errors [EQ-MEAS-TIME-110] and
gives the mean shift and the covariance to second order [EQ-MEAS-TIME-111], by
the rule of [EQ-MEAS-TIME-082] and [EQ-MEAS-TIME-083]: with `L`, `Q` and `C` the
parts of degree one, two and three, the mean is `E[Q]` and the covariance is
`Cov(L) + Cov(Q) + Cov(L, C) + Cov(C, L)`, the neglected terms being of degree
four for the mean and of degree six for the covariance. The convention is that of `SampledAttitude`: errors in the target frame are
left errors, `exp(theta) q`, errors in the source frame are right errors, `q
exp(theta)`, and the error of the result is in the same frame. The polynomial is
built by truncated series of the quaternion exponential and logarithm (the
exponential from its entire series in `|c|^2`, the logarithm by three
corrections with the left Jacobian inverse), a construction derived for this
module, and the tests check it against central differences of the exact error
map made with the library's own `slerp`; the series, the Jacobian and Isserlis'
theorem are classical and were not read.

`squad_attitude_second_order` does the same for squad with a window of up to
four samples [EQ-MEAS-TIME-112]. `SecondOrderAttitude.hessians` returns the
second derivatives of the error, `error` evaluates the polynomial, and
`curvature_ratio` is the relative size of the correction (it is not a
diagnostic of range, see the pitfalls). The expansion is an asymptotic
series: for samples at a relative rotation of 1.19 rad the second-order
covariance agrees with a simulation of the exact map at a root-mean-square
error standard deviation of 0.33 rad, and a quadrature of the exact map differs
from it by 17 percent at 0.56 rad (the 20 percent point lies between 0.56 and
0.67 rad; measured for that record only). Near a relative angle of pi the
expansion fails without warning (see the pitfalls).
In the block the sample errors have a standard deviation of 0.3 rad per
component.

```python
from uncertis.measurement import (
    Quaternion,
    SampledAttitude,
    interpolate_attitude,
    interpolate_attitude_second_order,
)

first = Quaternion.from_euler_zyx(0.2, -0.3, 0.1)
second = Quaternion.from_rotation_vector((0.9, -0.6, 0.5)) * first
sigma = 0.3
cov = tuple(tuple(sigma**2 if i == j else 0.0 for j in range(6)) for i in range(6))
record = SampledAttitude("body", "ned", (0.0, 1.0), (first, second), cov)
plain = interpolate_attitude(record, 0.4)
more = interpolate_attitude_second_order(record, 0.4)
exact_samples = SampledAttitude("body", "ned", (0.0, 1.0), (first, second))
shape = interpolate_attitude_second_order(exact_samples, 0.4)
plain.covariance[0][0]  # 0.0485698
more.first_order_covariance[0][0]  # 0.0485698
more.covariance[0][0]  # 0.0492684
more.mean[0]  # 0.000593517
more.curvature_ratio  # 0.0143123
shape.hessians()[0][0][0]  # -0.000526627
shape.mean  # (0.0, 0.0, 0.0)
```

## 188. Dependence-free bounds of a quotient with a numerator of either sign

The dependence-free bounds of a ratio in section 151 need a numerator of one sign, because the ratio is then monotone in the divisor. For a divisor above zero and a numerator `X` of either sign there is a different route: `X / Y <= z` is the event `X - z Y <= 0`, which is a sum of `X` and `V = -z Y` (for `z > 0`) or `V = |z| Y` (for `z < 0`) bounded by 0, and for `z = 0` it is `X <= 0` whatever the dependence [EQ-MEAS-GUM-120]. `signed_quotient_cdf_bounds(x, y, points)` applies the Frechet bounds of a sum at the threshold 0 to the p-boxes of `X` and `V`, taking the supremum and the infimum over the constant pieces of the step functions as `frechet_cdf_bounds` does, with every comparison decided exactly on the float values of the ends and of `z` (rational arithmetic), so that a threshold within an ulp of a ratio of two ends is handled correctly (point masses 1 and 3 at `z = 1.0 / 3.0` give exactly 0). The numerator may have infinite ends and the divisor's right ends may be `+inf`; a divisor whose support reaches or crosses zero is refused with its smallest left end in the message, because the box then admits a zero divisor. When the divisor's box reaches `+inf` the bounds jump at `z = 0` (0.2333 at `z = -1e-300`, 0.3333 at 0 for the lower bound, and 0.75 at 0 against 0.85 at `z = 1e-300` for the upper bound in the example below with 12 and 10 cells). For a nonnegative numerator the result equals `quotient_dependency_bounds` and `quotient_dependency_free_bounds`, which decompose the event differently; at `z = 0` with a divisor that reaches `+inf` it is smaller, because the event is exactly `X <= 0`.

The bounds hold for every joint law with the stated marginals and are wide: below, a normal numerator and a `1 + Exp(1)` divisor (120 cells each) give 0.575 to 1 at `z = 0.6`, against 0.7466 to 0.7584 for independence. For discrete laws of equal-weight atoms `signed_quotient_extremal_coupling` builds a coupling (a permutation of the sub-atoms) whose probability of the event is counted exactly from its pairs and equals the bound; the record proves this in exact arithmetic [EQ-MEAS-GUM-121]. The tests compare it with the minimum and the maximum over all permutations of six atoms and, for any atom counts, with a maximum bipartite matching on the sub-atoms; the sharpness of the Frechet bounds for arbitrary marginals is classical and was not read, and it is not asserted.

```python
import math
from uncertis.stats.distributions import Normal
from uncertis.uq import (
    PBox,
    pbox_from_law,
    pbox_from_quantile_bounds,
    pbox_quotient_infinite,
    signed_quotient_cdf_bounds,
    signed_quotient_extremal_coupling,
)


def one_plus_exponential(p):
    return math.inf if p >= 1.0 else 1.0 - math.log(1.0 - p)


load = pbox_from_law(Normal(0.4, 1.0), 120)
width = pbox_from_quantile_bounds(one_plus_exponential, one_plus_exponential, 120)
bounds = signed_quotient_cdf_bounds(load, width, [-0.5, 0.1, 0.6, 1.0])
bounds.lower[0]  # 0
bounds.upper[0]  # 0.191667
bounds.lower[1]  # 0.375
bounds.upper[1]  # 0.55
bounds.lower[2]  # 0.575
bounds.upper[2]  # 1
independent = pbox_quotient_infinite(load, width).cdf_table([0.6])
independent.lower[0]  # 0.746597
independent.upper[0]  # 0.758403
xs = [-1.2, -0.3, 0.4, 0.9, 1.7, 2.2]
ys = [1.1, 1.6, 2.3]
small = signed_quotient_cdf_bounds(
    PBox(tuple(xs), tuple(xs)), PBox(tuple(ys), tuple(ys)), [0.5]
)
small.lower[0]  # 0.5
small.upper[0]  # 0.666667
worst = signed_quotient_extremal_coupling(xs, ys, 0.5, bound="lower")
best = signed_quotient_extremal_coupling(xs, ys, 0.5, bound="upper")
worst.probability  # 0.5
best.probability  # 0.666667
len(worst.pairs)  # 6
signed_quotient_cdf_bounds(load, width, [0.0]).upper[0]  # 0.35
```

## 189. Searching split-plot designs for the E, G and c criteria

The criteria of [EQ-MEAS-DOE-110] only score a design that is already given. `split_plot_egc_exchange` searches for one: from random starts it visits every hard-to-change setting of a whole plot and every easy-to-change setting of a run, moves it to the candidate level with the best criterion and repeats until nothing moves [EQ-MEAS-DOE-130]. It compares criterion values only, with no gradient, so a tie of eigenvalues (E) or a largest prediction variance that jumps between region points (G) needs no special case, and a design is never worse than its start. A design with a singular information has no finite G or c value; it is ranked below every nonsingular design and by its rank among the singular ones, so a start can leave the singular set. The search is a heuristic: on a small case the G search reaches the enumerated optimum from only a few of 60 starts, so use many starts or several seeds. `split_plot_g_maximum` replaces the candidate grid of the G criterion by a box or a ball and returns the largest prediction variance found by a multistart compass search [EQ-MEAS-DOE-131]; the value is attained at the reported point, so it is a lower bound of the supremum. In the block below the three optima are those of 4 whole plots of 2 runs, one hard-to-change and one easy-to-change factor, at a variance ratio of 1; the last three lines take a one-factor quadratic model whose prediction variance peaks inside the interval, where the grid `{-1, 0, 1}` misses the maximum.

```python
from uncertis.measurement.design import (
    split_plot_egc_exchange,
    split_plot_g_criterion,
    split_plot_g_maximum,
)

e_best = split_plot_egc_exchange([2, 2, 2, 2], 1, 1, 1.0, "e", starts=12, seed=2)
g_best = split_plot_egc_exchange([2, 2, 2, 2], 1, 1, 1.0, "g", starts=60, seed=2)
c_best = split_plot_egc_exchange(
    [2, 2, 2, 2], 1, 1, 1.0, "c", contrast=(0.0, 1.0, 1.0, 0.5), starts=12, seed=2
)
one_factor = (
    ((-1.0,), (0.0,), (1.0,)),
    ((-1.0,), (1.0,), (-1.0,)),
    ((1.0,), (0.0,), (-1.0,)),
)
box = split_plot_g_maximum(one_factor, 1.0, "quadratic", seed=4)

e_best.value  # 2.66667
g_best.value  # 1.00000
c_best.value  # 0.482143
split_plot_g_criterion(one_factor, 1.0, "quadratic").value  # 0.880952
box.value  # 0.881098
box.point[0]  # 0.0122755
```

## 190. State-space identification by prediction error and order selection

ARMAX and Box-Jenkins models describe a record by polynomials; a state-space
model describes it by a state of dimension `n`. `state_space_fit` identifies the
innovations form `x+ = A x + B u + K e`, `y = C x + D u + e` of a scalar input
and output in the observer canonical form: `A` has the first column `-a` and
ones on the superdiagonal, `C = (1, 0, .., 0)`, so the free parameters are
`(a, B, K)` and, on request, `D` [EQ-MEAS-SIG-150]. Substituting the state
equations into the first one gives the ARMAX equation with `c = a + K`,
`b_0 = D` and `b_i = B_i + D a_i`; `state_space_to_armax` and
`armax_to_state_space` convert between the two. The one-step prediction error
comes from the steady-state predictor started at zero, and a predictor
`A - K C` with an eigenvalue on or outside the unit circle is refused
[EQ-MEAS-SIG-151]. The Jacobian is obtained by three scalar filters through
`1 / Cn(q)` and equals the derivative of the state recursion and central
differences [EQ-MEAS-SIG-152]. The fit is Gauss-Newton with step halving on the
sum of squares, started from the ARX fit (`K = -a`); the covariance is
`s^2 (J^T J)^-1` with Student-t intervals, and a rank-deficient Jacobian
(a common factor of the three polynomials) is refused [EQ-MEAS-SIG-153].
`select_state_space_order` scores `n = 1 .. n_max` by AIC, AICc and BIC on
a common sample [EQ-MEAS-SIG-154]. Subspace methods (N4SID, MOESP) are not
provided. The estimate is a local minimizer. In the record below, simulated
from a second-order model, the fit recovers the two denominator coefficients
within 0.63 and 0.44 reported standard errors and BIC selects `n = 2` on the grid 1 to 3.

```python
import random
from uncertis.measurement import (
    select_state_space_order,
    state_space_fit,
    state_space_predictor_stable,
    state_space_prediction_errors,
    state_space_to_armax,
)

a_true, b_true, k_true = [-1.2, 0.52], [1.0, 0.5], [0.7, -0.32]
rng = random.Random(7)
u = [rng.gauss(0, 1) for _ in range(400)]
e = [0.5 * rng.gauss(0, 1) for _ in range(400)]
x = [0.0, 0.0]
y = []
for t in range(400):
    y.append(x[0] + e[t])
    x = [
        -a_true[0] * x[0] + x[1] + b_true[0] * u[t] + k_true[0] * e[t],
        -a_true[1] * x[0] + b_true[1] * u[t] + k_true[1] * e[t],
    ]
errors = state_space_prediction_errors(y, u, a_true, b_true, k_true)
max(abs(p - q) for p, q in zip(errors, e)) < 1e-12  # True
fit = state_space_fit(y, u, 2)
fit.a[0]  # -1.18883
fit.a[1]  # 0.512942
fit.standard_errors[0]  # 0.0177770
fit.residual_variance  # 0.237695
fit.predictor_stable  # True
state_space_predictor_stable([-1.2, 0.52], [0.7, -0.32])  # True
state_space_predictor_stable([-0.7], [-0.8])  # False
state_space_to_armax(a_true, b_true, k_true)[2]  # (-0.5, 0.2)
sel = select_state_space_order(y, u, 3, tolerance=1e-4)
sel.selected("bic")  # 2
```

## 191. Cubature rules of degree nine

The degree-seven rule of section 149 integrates a map of degree three exactly in the
covariance but not a map whose covariance involves products of degree eight or nine.
`ninth_degree_rule` returns a fully symmetric rule that is exact for every monomial of
total degree at most nine for `n = 1` to `6` [EQ-MEAS-FUS-130]. It is a union of orbits of
the signed permutations of a few generators: the origin, `(r, 0, ...)`, `(r, r, 0, ...)`,
`(r, r, r, 0, ...)`, `(r, ..., r)` and a mixed orbit `(r, s, 0, ...)`. The even monomials
give one equation per partition of `k = 0 .. 4` into at most `n` parts (5, 9, 11, 12, 12
and 12 equations), the radii and weights are found by a seeded multistart of Newton steps
and stored with the residual of every equation, which is below 1e-14 relative. The rules
have 5, 20, 57, 137, 253 and 429 points; in one dimension the rule is the five-point
Gauss-Hermite rule. A rule with all weights positive was found for `n = 1` and `n = 2`
only: from `n = 3` there is a negative weight, and `negative_mass` is its total size.
A negative weight does not matter for a polynomial, but the covariance of a propagated map
is then not guaranteed positive semidefinite: `cubature9_transform` returns the flag
`covariance_psd` for it. From `n = 5` the origin weight is negative (-0.0501 at `n = 5`,
-0.0309 at `n = 6`), so an ordinary positive bump `exp(-c |x|^2)` of a standard normal
vector gets a negative variance, and for `c = 1` at `n = 6` even a negative mean (-0.0025
against the true 0.0370, variance -0.0296 against 0.00663); the degree-seven rule is
closer there, so degree nine is not uniformly more accurate than degree seven for maps
that are not polynomials. The flag does not detect a negative mean.
`cubature9_expectation` and `cubature9_transform` use the rule for the mean, covariance
and cross-covariance of a map of a Gaussian [EQ-MEAS-FUS-131]. For `exp(0.8 x_1 + 0.6 x_2)`
at `n = 3` the error of the expectation is 8.9e-6 against 2.1e-4 for degree seven and
5.9e-3 for degree five. Dimensions above six are refused: no search was made there.

```python
import math

from uncertis.measurement import (
    cubature5_expectation,
    cubature7_expectation,
    cubature9_expectation,
    ninth_degree_rule,
)

rule = ninth_degree_rule(3)
len(rule.points)  # 57
len(ninth_degree_rule(6).points)  # 429
ninth_degree_rule(2).has_negative_weight  # False
rule.has_negative_weight  # True
rule.negative_mass  # 0.000228509
max(abs(v) for v in rule.residuals) < 1e-14  # True
mean = [0.3, -0.2, 0.1]
cov = [[0.8, 0.2, -0.1], [0.2, 0.6, 0.15], [-0.1, 0.15, 0.5]]
variance = 0.8**2 * cov[0][0] + 2 * 0.8 * 0.6 * cov[0][1] + 0.6**2 * cov[1][1]
exact = math.exp(0.8 * mean[0] + 0.6 * mean[1] + 0.5 * variance)
g = lambda x: [math.exp(0.8 * x[0] + 0.6 * x[1])]
exact  # 1.78604
abs(cubature9_expectation(g, mean, cov)[0] - exact)  # 8.87816e-06
abs(cubature7_expectation(g, mean, cov)[0] - exact)  # 0.000205345
abs(cubature5_expectation(g, mean, cov)[0] - exact)  # 0.00589453
```

## 192. A permutation test of two mean curves and components for a weighted inner product

Two groups of curves on one grid can be compared by the distance between their mean curves. With `d = ybar1 - ybar2` the sup-norm statistic is `max |d_j|` and the integrated statistic is the trapezoid integral of `d^2` [EQ-MEAS-INT-100]; neither is divided by a standard error, so the distance is in the units of the measurand, groups of two curves are allowed, and a grid point with a near-zero spread causes no trouble. If the two groups have the same distribution, every assignment of the pooled curves to the two labels is equally likely, and the p-value is the share of assignments with a statistic at least as large; all `C(N, n1)` assignments are enumerated when there are at most `max_exact` of them, otherwise the p-value is `(1 + #{T* >= T}) / (1 + B)` over `B` seeded random assignments [EQ-MEAS-INT-101]. The null is exchangeability, which is stronger than equal means: with unequal covariances and unequal sizes the level for equal means can be far from nominal, and the studentized test `functional_permutation_test` is less distorted there but not valid either.

The principal components of the curves are the eigenfunctions of the covariance operator for an inner product `<f, g> = sum w_j f_j g_j`. With `W = diag(w)` and the sample covariance `S` the eigenproblem is `S W phi = lambda phi`, solved through the symmetric matrix `W^(1/2) S W^(1/2)` and mapped back by `phi = W^(-1/2) u` [EQ-MEAS-INT-102]. `functional_pca` uses the trapezoid weights of the grid unless you give `weights`. The scores are `<y_i - ybar, phi_k>`, the fractions are `lambda_k / sum lambda`, the mean squared error of a reconstruction from `K` components is the variance of the discarded ones, and `components_for` gives the smallest number of components reaching a target fraction (it refuses a target that the retained components miss by more than 1e-9) [EQ-MEAS-INT-103].

```python
import math

from uncertis.measurement import functional_pca, mean_curve_permutation_test

grid = [0.0, 0.1, 0.3, 0.45, 0.6, 0.65, 0.9, 1.0]
pairs_a = [(-1.2, 0.3), (0.4, -0.5), (0.9, 0.8), (-0.3, 0.1), (1.1, -0.2), (0.5, 0.6)]
pairs_b = [(0.2, 0.4), (-0.8, -0.1), (1.0, 0.7), (-0.6, -0.4), (0.7, 0.2), (-0.4, 0.5)]
bump = [0.8 * math.exp(-(((t - 0.5) / 0.25) ** 2)) for t in grid]


def curve(a, b, shift):
    return [
        a * math.cos(math.pi * t / 2) + b * math.sin(math.pi * t) + 0.3 * t + s
        for t, s in zip(grid, shift, strict=True)
    ]


first = [curve(a, b, bump) for a, b in pairs_a]
second = [curve(a, b, [0.0] * 8) for a, b in pairs_b]
test = mean_curve_permutation_test(first, second, grid=grid)
sampled = mean_curve_permutation_test(
    first, second, grid=grid, permutations=999, max_exact=1, seed=7
)
pca = functional_pca(first + second, grid=grid)
flat = functional_pca(first + second, weights=[1.0] * 8)
back = pca.reconstruct()
test.sup_statistic  # 0.900463
test.l2_statistic  # 0.318841
test.n_permutations  # 924
test.exact  # True
test.p_sup  # 0.119048
test.p_l2  # 0.179654
sampled.exact  # False
sampled.p_sup  # 0.124
len(pca.eigenvalues)  # 3
pca.eigenvalues[0]  # 0.513681
pca.fractions[0]  # 0.949082
pca.cumulative_fractions[1]  # 0.997522
pca.components_for(0.99)  # 2
pca.truncation_error(2)  # 0.00134126
flat.eigenvalues[0]  # 3.79987
abs(back[0][3] - (first[0][3])) < 1e-10  # True
```

## 193. Lot risks and a guard band for elliptical and ellipsoidal acceptance regions

A lot of items is accepted when every reading lies in its acceptance region, and it conforms when every true value lies in its tolerance region. When the regions are ellipses or ellipsoids in `k` components instead of boxes, the risks of a single item are those of `ellipsoid_global_risks` ([EQ-MEAS-CONF-070]), whose probabilities are a chi-square mixture and a polar cubature. For items whose true values and reading errors are independent of those of the other items (the components of one item may be correlated in any way), the events of different items are independent, so the lot's `P(accept)`, `P(conform)` and `P(accept and conform)` are products of the single-item values, and the consumer's risk is `P(accept) - P(accept and conform)` and the producer's `P(conform) - P(accept and conform)` [EQ-MEAS-CONF-110]. Items of one specification are given once with a `count`, so a lot of identical items costs one single-item evaluation. A correlation between items, such as a shared batch effect or a shared calibration error, is not supported and is not detected: with such a dependence the products are wrong. The risks are differences of products, so their accuracy is absolute, and the cubature error of a lot risk can be up to `count` times that of a single item (summed over groups); raise the orders until the `cubature_error` indicator, which repeats the rule with a lower order (so it needs orders of at least 3), is small against the risk of interest.

The acceptance regions can be shrunk by a common factor `g` on the semi-axes. The accepted set grows with `g`, so the lot's consumer's risk is non-decreasing in `g` and the producer's falls; `ellipsoid_lot_guard_band` finds the `g` that gives a target consumer's risk by bracketing from `g = 1` and Brent's method [EQ-MEAS-CONF-111]. The scale is a ratio and does not depend on the unit of length. A target at or above `1 - P(conform)`, the risk of accepting every lot, cannot be met and is refused before any search. A target close to that ceiling needs regions far wider than the reading law, where a fixed-order cubature is inaccurate; the search then refuses when the cubature indicator exceeds 10 % of the distance of the target to 0 and to the ceiling, and the remedy is higher orders. In the example three plane items have a tilted elliptical tolerance region and a shifted acceptance ellipse of the same shape, correlated true values and correlated reading errors; shrinking the acceptance region to 0.825 of its semi-axes brings the lot's consumer's risk from 0.0491 down to 0.02 and raises the producer's risk from 0.254 to 0.384.

```python
from uncertis.engineering.risk import (
    Ellipsoid,
    LotEllipsoidItem,
    ellipsoid_global_risks,
    ellipsoid_lot_guard_band,
    ellipsoid_lot_risks,
)

shape = ((2.0, 0.8), (0.8, 1.0))
item = LotEllipsoidItem(
    Ellipsoid((0.0, 0.0), shape, 1.5),
    Ellipsoid((0.1, 0.0), shape, 1.2),
    (0.2, -0.1),
    ((0.20, 0.06), (0.06, 0.15)),
    ((0.05, 0.03), (0.03, 0.06)),
    count=3,
)
lot = ellipsoid_lot_risks([item], radial_order=16, angular_order=10)
one = ellipsoid_global_risks(
    item.tolerance,
    item.acceptance,
    item.prior_mean,
    item.prior_covariance,
    item.error_covariance,
)
band = ellipsoid_lot_guard_band([item], 0.02, radial_order=12, angular_order=8)
lot.consumer_risk  # 0.0491136
lot.producer_risk  # 0.253992
lot.probability_accept  # 0.448232
one.probability_accept**3  # 0.448232
lot.conditional_consumer_risk  # 0.109572
one.consumer_risk  # 0.02904
band.scale  # 0.824976
band.risks.consumer_risk  # 0.02
band.risks.producer_risk  # 0.383873
```

## 194. A detection probability that depends on the number of earlier checks

A periodic check does not always find a failure that has already happened, and
the chance of finding it can change with every check the failure survives. The
model here counts checks from the first check after the failure: it is found at
its `n`-th check with probability `p_n`, a table `p_1, ..., p_J` whose last
value is held. `CheckCountDetection.rising` gives `1 - (1 - p_1) rho^(n-1)` (a
miss becomes less likely), `CheckCountDetection.fading` gives `p_1 rho^(n-1)`
(a miss becomes more likely) and `CheckCountDetection.constant` the constant
probability of the earlier policy. `check_count_cycle` returns the expected
operating length, undetected time, detection probability and cost of an age
replacement cycle by a recursion over the checks whose state is the number of
checks the undetected failures have passed; for equal probabilities it is the
cycle of `imperfect_checked_cycle`. `check_count_cost_rate` and
`optimal_check_count_age` follow by the renewal-reward theorem
[EQ-MEAS-TRC-110], [EQ-MEAS-TRC-111]. A falling probability leaves more failures
undetected than the constant probability of its first value, and the age and
the cost rate change with it.

The estimation uses only what the checks show: for each item the number of
checks and whether the last one found a failure, never the failure time.
`check_history_loglikelihood` sums, over the cell of the failure and the count
at which it was found, the Weibull cell probability times the probability of
missing the earlier counts and finding the next [EQ-MEAS-TRC-112].
`fit_check_count_detection` maximizes it for the scale, the shape and a table of
detection probabilities, and `fit_fading_detection` for `p_1` and `rho`; both
give standard errors from the inverse of second differences
[EQ-MEAS-TRC-113]. The histories carry only the probabilities of being found at
the checks `1, ..., M`, so a model with more parameters than the largest number
of checks (a necessary condition of identifiability), no find, or too few finds
for the number of parameters (a minimum-sample rule, not an identifiability
condition) is refused, and with one check per item only `F(tau) p_1` is
identified. Passing the refusals does not guarantee identification, and a
parameter at the edge of its search box (a probability at 0 or 1, the scale, or
a lifetime shape above about 33) is reported with `at_boundary` and no
covariance. Even when it is identified, the
lifetime and the detection are separated only through the Weibull form, so the
standard error of the probability below is large and a free table of two
probabilities is worse. `detection_trend_test` compares a constant probability
with the fading one by the likelihood-ratio statistic, whose null law has the
boundary mixture `(chi2_0 + chi2_1) / 2` [EQ-MEAS-TRC-113]; a 50-record level
check is weak evidence, since it cannot detect a level below about 0.14.

```python
from uncertis.measurement import (
    CheckCountDetection,
    ImperfectCheckCosts,
    check_count_cost_rate,
    check_count_cycle,
    detection_trend_test,
    fit_check_count_detection,
    optimal_check_count_age,
    simulate_check_histories,
)

costs = ImperfectCheckCosts(
    replacement_cost=1.0,
    failure_cost=5.0,
    undetected_cost_rate=2.0,
    downtime_detected=0.2,
    downtime_preventive=0.1,
    downtime_cost_rate=3.0,
)
falling = CheckCountDetection.fading(0.8, 0.7, 6)
constant = CheckCountDetection.constant(0.8)
cycle = check_count_cycle(2.0, 0.3, falling, 1.5, 2.0, costs)
same = check_count_cycle(2.0, 0.3, constant, 1.5, 2.0, costs)
best = optimal_check_count_age(0.3, falling, 1.5, 2.0, costs)
histories = simulate_check_histories(
    600, 0.5, CheckCountDetection.constant(0.3), 4.0, 2.5, (16, 20, 24), seed=1000
)
fit = fit_check_count_detection(histories, 0.5)
declining = simulate_check_histories(
    400, 1.0, CheckCountDetection.fading(0.6, 0.8, 24), 3.5, 2.5, (9, 10, 11), seed=4
)
trend = detection_trend_test(declining, 1.0)

cycle.detected_probability  # 0.703268
same.detected_probability  # 0.728858
cycle.undetected  # 0.187982
same.undetected  # 0.169914
check_count_cost_rate(2.0, 0.3, falling, 1.5, 2.0, costs)  # 3.75562
best.age  # 0.692934
best.cost_rate  # 2.99418
fit.eta  # 4.69090
fit.estimates[2]  # 0.422289
fit.standard_errors[2]  # 0.1619
trend.statistic  # 7.10538
trend.p_value  # 0.00384264
```

## 195. Beta and lognormal input posteriors on the sparse grid

The sparse grids of sections 151 and 165 take independent input
posteriors one dimension at a time. Two more kinds are available in
`uncertis.uq`, mixed freely with the normal, uniform, gamma and Student t
kinds. A proportion or a fraction known to lie between two limits has a beta
posterior `BetaPosterior(alpha, beta, lower, upper)`; its Gauss rule,
`beta_gauss_rule(n, alpha, beta)` on `[0, 1]`, is the set of eigenvalues of
the Jacobi matrix of the recurrence of the beta polynomials, polished by Newton
steps, with Christoffel weights, and it reproduces `E[U^k]` for every
`k <= 2 n - 1` [EQ-MEAS-GUM-130]. A positive input with a multiplicative spread
has a lognormal posterior `LognormalPosterior(log_mean, log_sd)`, the
Gauss-Hermite rule in the log [EQ-MEAS-GUM-131]. The Smolyak combination over
the inputs is `propagate_beta_lognormal_sparse_grid(model, inputs, level)`
[EQ-MEAS-GUM-132].

The two kinds differ in what the rule is exact for. With beta, normal, uniform
and gamma inputs the mean of a polynomial model is exact up to total degree
`2 L + 1` and the variance up to degree `L`: the cubic of three beta inputs
below has its variance exact at level 3. A lognormal input is exact only for
polynomials in its log, because `x^r = exp(r m + r s z)` is not a polynomial in
the Gauss variable `z`; `E[X^r] = exp(r m + r^2 s^2 / 2)` is approximated with a
relative error that depends on `r s` only and falls with the level (3.0e-8 at
level 4 for `r s` = 0.5 and `m` = 0.3, 3.3e-12 at level 6), and a high power of
a widely spread lognormal input needs a high level. The shapes of a beta input
are accepted from `1e-3` to `1e5`, a conservative range: the rule loses
accuracy when `beta` is much smaller than `alpha`, because the nodes then
crowd near 1 more closely than doubles can resolve, and
`beta_rule_moment_error(n, alpha, beta)` returns the relative error of the
moments and of the variance of the rule for any pair inside the range.
The last model mixes a beta, a lognormal, a gamma and a normal input.

```python
import math

from uncertis.uq import (
    BetaPosterior,
    GammaPosterior,
    LognormalPosterior,
    NormalPosterior,
    beta_gauss_rule,
    beta_rule_moment_error,
    propagate_beta_lognormal_sparse_grid,
)

rule = beta_gauss_rule(3, 2.0, 5.0)
cubic_inputs = [
    BetaPosterior(2.0, 3.0, 0.0, 2.0),
    BetaPosterior(0.5, 1.5, -1.0, 1.0),
    BetaPosterior(4.0, 1.25, 1.0, 5.0),
]
cubic = propagate_beta_lognormal_sparse_grid(
    lambda a, b, c: 1.0 + 2.0 * a * b - c * c + a * b * c, cubic_inputs, 3
)
exact = math.exp(0.3 + 0.5**2 / 2.0)
level4 = propagate_beta_lognormal_sparse_grid(
    lambda x: x, [LognormalPosterior(0.3, 0.5)], 4
)
level6 = propagate_beta_lognormal_sparse_grid(
    lambda x: x, [LognormalPosterior(0.3, 0.5)], 6
)
four = [
    BetaPosterior(2.0, 5.0, 0.0, 2.0),
    LognormalPosterior(0.1, 0.4),
    GammaPosterior(3.0, 0.5),
    NormalPosterior(1.0, 0.3),
]
model = lambda a, b, c, d: math.exp(-0.5 * a * b) * math.sin(c) + math.sqrt(1.0 + d * d)
mixed = propagate_beta_lognormal_sparse_grid(model, four, 7)
rule[0][0]  # 0.110907
rule[1][0]  # 0.374205
cubic.mean  # -18.2667
cubic.variance  # 38.3228
exact  # 1.52959
level4.mean / exact - 1.0  # -3.02233e-08
level6.mean / exact - 1.0  # -3.304e-12
mixed.mean  # 1.94501
mixed.variance  # 0.126596
mixed.evaluations  # 5346
beta_rule_moment_error(10, 1e-3, 1e5)[1] < 1e-9  # True
```

## 196. Generalized pivotal intervals for single gauge components and gauge ratios

A balanced crossed gauge study gives four independent mean squares, and
`nu_i MS_i / E_i` has a chi-square law with `nu_i` degrees of freedom. The
modified large-sample interval implemented in `mls_interval` takes
non-negative coefficients only, so here it covers the repeatability, the gauge
variance and the total variance but not the operator, interaction and part
components (differences of mean squares) or the gauge ratios; the published
modified large-sample intervals for those quantities were not read and are not
implemented. `crossed_pivotal_intervals` replaces each expected mean
square by the pivot `nu_i ms_i / W_i` with a seeded chi-square draw `W_i`,
forms every component, the gauge variance and the ratios `GRR / total`,
`sigma_P^2 / GRR` and `sigma_P^2 / total` from the same draws
[EQ-MEAS-MSA-081], and returns percentiles with the Monte Carlo standard
error of each end [EQ-MEAS-MSA-080]. With one term the interval is the exact
chi-square interval up to that error; with several terms no exact coverage
is claimed, and seeded simulations of whole studies gave coverage between
0.92 and 0.97 for 95 per cent intervals at three designs, lower for the
gauge variance when the operator variance is small, where every miss is at the
lower end and the upper end is conservative [EQ-MEAS-MSA-082]. Published
generalized confidence intervals for gauge studies were not read, and no
equivalence with them is claimed.

A component pivot can be negative. A single component keeps the untruncated
percentiles and is cut at zero afterwards, which does not change whether a
positive value is covered (for a true value of zero it can only add coverage);
the gauge variance and the ratios truncate the component pivots at zero first,
as the fit truncates its estimates, which can lower the coverage.
`negative_fraction` reports how often a negative pivot (or, for the gauge
variance and the ratios, a truncated component pivot) occurred, a cut end has
no Monte Carlo error (`None`), and a note about a cut appears only when an end
really sits at zero. For the stored study below the interaction estimate is
negative and 55 per cent of its pivot draws are negative, so its interval
starts at zero. The three ratios are monotone functions of one another draw
by draw and carry one coverage.

```python
from uncertis.measurement import (
    crossed_pivotal_intervals,
    mls_interval,
    pivotal_combination_interval,
)

y = [
    [[10.1, 10.3], [10.4, 10.2], [10.0, 10.1]],
    [[12.2, 12.0], [12.5, 12.6], [12.1, 12.2]],
    [[9.4, 9.6], [9.9, 9.8], [9.5, 9.3]],
    [[11.0, 11.2], [11.4, 11.3], [10.9, 11.1]],
    [[13.1, 12.9], [13.4, 13.3], [13.0, 13.2]],
]
gpq = crossed_pivotal_intervals(y, draws=20000, seed=1)
iv = gpq.intervals
round(iv["operator"].estimate, 5)  # 0.03329
round(iv["operator"].lower, 3)  # 0.008
round(iv["operator"].upper, 1)  # 1.4
round(iv["interaction"].estimate, 6)  # -0.000792
iv["interaction"].lower  # 0.0
round(iv["interaction"].upper, 3)  # 0.015
round(iv["interaction"].negative_fraction, 2)  # 0.55
round(iv["grr_over_total"].estimate, 4)  # 0.0216
round(iv["grr_over_total"].lower, 3)  # 0.003
round(iv["grr_over_total"].upper, 2)  # 0.4
one = pivotal_combination_interval([0.014], [15], [1.0], draws=20000, seed=1)
exact = mls_interval([0.014], [15], [1.0])
round(one.lower, 4), round(exact.lower, 4)  # (0.0076, 0.0076)
round(one.upper, 4), round(exact.upper, 4)  # (0.0333, 0.0335)
round(one.upper_mcse, 4)  # 0.0003
```

## 197. Partially balanced designs with three associate classes

A group divisible design has two kinds of pairs, and its information matrix
has two nonzero eigenvalues. When the treatments lie on a grid, a block design
often treats three kinds of pair differently: two cells in the same row, two in
the same column, and two that share neither. The rectangular scheme of an
`m x n` grid names these classes, and the cubic scheme of `s^3` treatments names
the pairs that differ in one, two or three coordinates [EQ-MEAS-DOE-140].
`scheme_axioms` decides from integer products of the association matrices that
every product `A_i A_j` is a combination of the `A_k` with integer coefficients,
and returns those coefficients; the closed forms of the rectangular scheme come
from Kronecker products of the one-dimensional relations. The eigenvalues of the
association matrices are stored with the scheme and can be confirmed with
`check_scheme_eigenstructure` [EQ-MEAS-DOE-141].

A block design is partially balanced on the scheme when every treatment has the
same replication, the blocks have one size, and the pairs of each class concur
in the same number of blocks, `lambda_1`, `lambda_2` and `lambda_3`.
`check_three_class` counts the concurrences; for each class it takes the most
common concurrence as the reference and names the first pair that differs from
it, with the first pair that has the reference value [EQ-MEAS-DOE-142]. In the
example the block that held cell 0 is changed to hold cell 19, so the pair
(0, 1) loses a concurrence and is named, while (0, 3) still concurs as often
as the rest of its class. For such a design the information matrix has three nonzero
eigenvalues, one for each eigenspace of the scheme (contrasts between rows,
between columns and the interaction for the rectangular scheme), and the three
efficiency factors are those eigenvalues over the replication
[EQ-MEAS-DOE-143]. A pair of treatments of class `c` has a variance factor
that is a weighted sum of the inverse eigenvalues, so the three classes have
three different variances, and a class that touches an eigenspace without
information has infinite variance while the others stay finite
[EQ-MEAS-DOE-144]. Exact rational arithmetic makes a zero factor exact.

Products give designs without a search: every block of a design on the rows
times every block of a design on the columns, with `lambda_1 = r_1 mu_2`,
`lambda_2 = mu_1 r_2` and `lambda_3 = mu_1 mu_2`; the cube is built the same
way from one design used three times [EQ-MEAS-DOE-145]. The intrablock analysis
of `measurement.design.analyze_ibd_intrablock` applies unchanged through
`ThreeClassDesign.analyze_intrablock`. A design built on a scheme verifies the
stored eigenvalue table exactly, so a wrong table is refused.

```python
import itertools

from uncertis.measurement.design import (
    check_three_class,
    cubic_product_design,
    rectangular_product_design,
)

rows = list(itertools.combinations(range(4), 2))
cols = list(itertools.combinations(range(5), 3))
design = rectangular_product_design(rows, 4, cols, 5)
cube = cubic_product_design(list(itertools.combinations(range(3), 2)), 3)
broken = [list(b) for b in design.blocks]
broken[0][0] = 19
check = check_three_class(broken, design.scheme)
design.parameters.lambdas  # (9, 6, 3)
design.efficiency.factors  # (0.666667, 0.833333, 0.944444)
design.efficiency.average  # 0.863406
design.variance_factors  # (0.121569, 0.127451, 0.131373)
cube.parameters.lambdas  # (4, 2, 1)
cube.efficiency.factors  # (0.75, 0.9375, 0.984375)
check.is_partially_balanced  # False
check.offending_pair  # (0, 1)
check.reference_pair  # (0, 3)
```

## 198. The stacked likelihood-ratio test of multiple imputations

The pooled likelihood-ratio statistic `D_3` (`likelihood_ratio_d3`) evaluates the
complete-data likelihoods at the average of the per-imputation estimates. It
can be negative, it needs the likelihood as a function of the parameters, and
it changes when the estimates are averaged in another parametrisation. The
stacked test of Chan and Meng avoids all three: stack the `m` completed data
sets into one data set of `m n` rows and use only three maximised
log-likelihoods, the full model on each completed data set, the full model on
the stacked data set and the null model on the stacked data set [EQ-MEAS-QC-100].
With `delta_L` twice the mean of the separate maxima and `delta_hat_L` twice
the stacked maximum divided by `m`, the odds of missing information is
`r_m = (m + 1)(delta_L - delta_hat_L) / (h (m - 1))`, where `h` is the number
of parameters of the full model, and the statistic is the stacked
likelihood-ratio statistic over `m`, divided by `k (1 + r_m)` with `k` the
number of constraints. It is referred to an `F` law with `k` and
`h (m - 1) / f_m^2` degrees of freedom, `f_m = r_m / (1 + r_m)`, and to the
chi-square law over `k` when `r_m = 0` [EQ-MEAS-QC-101]. Both the statistic
and `r_m` are non-negative and depend on the model only through the
maxima, so they do not depend on the parametrisation.

`stacked_lr_test_from_data` takes the completed data sets and two functions
that return the maximised log-likelihood of a data set under the full and
under the null model; `stacked_lr_test` takes the numbers. The worked model
is a multivariate normal sample with the null that all means are equal
(`k = p - 1`, `h = p + p (p + 1) / 2`), whose maxima are in closed form
[EQ-MEAS-QC-102], with wholly missing rows imputed from the posterior
predictive law under the Jeffreys prior [EQ-MEAS-QC-103]. There the gap
`delta_L - delta_hat_L` is `n` times the log-determinant of the pooled
covariance minus the mean log-determinant of the separate ones, which is
non-negative [EQ-MEAS-QC-104]. Only this test is implemented, not the
second proposal of the paper, its variants for dependent data or the
small-sample degrees of freedom.

```python
from uncertis.measurement import (
    common_mean_dimensions,
    fit_common_mean,
    impute_normal_rows,
    stacked_lr_test_from_data,
)

observed = [
    (4.1, 5.3),
    (3.2, 3.9),
    (5.0, 6.2),
    (4.4, 4.9),
    (3.8, 4.8),
    (4.9, 5.1),
    (3.5, 4.6),
    (4.2, 5.8),
    (5.3, 5.9),
    (3.9, 4.3),
    (4.6, 5.6),
    (3.4, 4.5),
]
completed = impute_normal_rows(observed, 12, 5, 11)
k, h = common_mean_dimensions(2)
full = lambda rows: fit_common_mean(rows).loglik
null = lambda rows: fit_common_mean(rows).null_loglik
result = stacked_lr_test_from_data(completed, full, null, k, h)
(k, h)  # (1, 5)
result.statistic  # 12.465
result.odds_missing  # 1.62403
result.fraction_missing  # 0.618907
result.df_denominator  # 52.2131
result.p_value  # 0.00087562
result.d_hat  # 32.7087
fit_common_mean(observed).lr_statistic  # 21.9168
```

## 199. Least-squares design of a deconvolution filter

A sensor with the frequency response `H` distorts what it measures. To undo it
once for every record, design a finite impulse response filter `G` whose
response follows the target `D(w) = L(w) e^{-jwd} / H(e^{jw})` on a stated
grid: the inverse of the sensor, delayed by `d` samples so that the filter may
be causal, and multiplied by a real low-pass `L` that gives up the band where
the inverse cannot be trusted [EQ-MEAS-SIG-160]. `design_deconvolution_filter`
minimizes `sum q_i |G(w_i) - D(w_i)|^2` over real taps from the normal
equations and reports the weighted residual computed directly and the minimum
read off the normal equations. The sensor comes from numerator and denominator
coefficients, from a second-order sensor at a sampling rate, or from any
sampled response; the fit holds on the grid only, and a target that is
undefined (a sensor zero on a grid frequency where the low-pass is not zero) or
a singular normal matrix is refused.

The uncertainty of the sensor parameters reaches the taps through the
right-hand side of the normal equations only, so
`dg/d theta = M^-1 dr/d theta` with `dD/d theta = -D dlnH/d theta`
[EQ-MEAS-SIG-161]; `filter_coefficient_uncertainty` returns the Jacobian and the
first-order covariance of the taps from the logarithmic derivatives that
`rational_sensor_response` and `second_order_sensor_response` provide. The
estimated input of a record then has the data-noise covariance and the tap
covariance of the existing FIR routine, and `input_error_budget` splits the
mean squared error against the delayed truth into bias, data noise,
coefficients and the product of the coefficient and data-noise covariances, whose squares add up
[EQ-MEAS-SIG-162]; the budget is the expected error only for a noise-free
record. The noise gain `sum g^2` and the relative residual diagnose an
ill-posed inverse: with a zero of the sensor near the unit circle a filter of
fixed order cannot follow the peak of the target unless the low-pass removes
it, and both numbers depend on the grid [EQ-MEAS-SIG-163].

```python
import cmath
import math

from uncertis.measurement import (
    SecondOrderSensor,
    aligned_reference,
    butterworth_lowpass,
    design_deconvolution_filter,
    filter_coefficient_uncertainty,
    frequency_grid,
    input_error_budget,
    second_order_sensor_response,
)

rate = 1000.0
sensor = SecondOrderSensor(2 * math.pi * 100.0, 0.25, 1.5)
grid = frequency_grid(100)
sampled = second_order_sensor_response(sensor, grid, rate)
lowpass = butterworth_lowpass(grid, 2 * math.pi * 130.0 / rate, 4)
design = design_deconvolution_filter(grid, sampled.response, 24, 12, lowpass=lowpass)
rel = (0.005, 0.01, 0.005)
theta = (sensor.omega_n, sensor.zeta, sensor.gain)
cov = [
    [(rel[i] * theta[i]) ** 2 if i == j else 0.0 for j in range(3)] for i in range(3)
]
taps = filter_coefficient_uncertainty(design, sampled, cov)
components = [(15.0, 1.0, 0.1), (45.0, 0.5, 0.7), (90.0, 0.3, 1.3)]
x = [
    sum(a * math.sin(2 * math.pi * f * n / rate + p) for f, a, p in components)
    for n in range(100)
]
y = [
    sum(
        a
        * abs(sensor.frequency_response(f))
        * math.sin(
            2 * math.pi * f * n / rate + p + cmath.phase(sensor.frequency_response(f))
        )
        for f, a, p in components
    )
    for n in range(100)
]
noise = [[1e-4 if i == j else 0.0 for j in range(100)] for i in range(100)]
budget = input_error_budget(
    design,
    y,
    aligned_reference(design, x),
    noise,
    coefficient_covariance=taps.covariance,
)
len(design.coefficients)  # 25
design.noise_gain  # 0.111742
design.relative_residual  # 3.60202e-05
design.coefficients[10]  # 0.209319
design.coefficients[12]  # -0.0754853
taps.standard_uncertainties[12]  # 0.002952
budget.rms_bias  # 0.00538478
budget.rms_noise  # 0.00334278
budget.rms_coefficient  # 0.00587755
budget.rms_cross  # 4.38409e-05
budget.rms_error  # 0.00864393
```

## 200. Optimal low-rank approximations of the posterior mean

For `y = G x + e`, `x ~ N(m_0, Gamma)`, `e ~ N(0, Sigma)` the posterior mean is a
fixed matrix applied to the centred data, and a cheaper approximation is another
matrix. Spantini et al. rate an approximation `A` by its Bayes risk in the norm of
the posterior precision, `E ||A (y - G m_0) - (x - m_0)||^2` with weight
`H + Gamma^-1`, which is `n` for the exact map [EQ-MEAS-FUS-142], and give the best
approximation in two classes. With `delta_i^2` the generalized eigenvalues of
`(H, Gamma^-1)` (the `lambda_i` of section 127), `w_i` the directions and `v_i`
the data-space vectors with `v_i' Sigma v_i = 1`, the best map of rank at most `r`
is `sum_(i <= r) delta_i / (1 + delta_i^2) w_i v_i'` with risk
`n + sum_(i > r) delta_i^2` [EQ-MEAS-FUS-140], and the best update
`(Gamma - B) G' Sigma^-1` with `rank B <= r` is the one with the low-rank
covariance of section 127, `Gamma_r G' Sigma^-1`, with risk
`n + sum_(i > r) delta_i^6` [EQ-MEAS-FUS-141]. So the mean of
`measurement.LikelihoodInformedSubspace.posterior_mean(data, r)` is the optimal
element of the second class. The two optimality statements are the paper's; here they are
checked numerically, not proved. `posterior_mean_low_rank` finds the triplets from
the singular value decomposition of the whitened forward map `S^-1 G L`, as in
Remark 4 of the paper, on its smaller side [EQ-MEAS-FUS-143], without squaring and
without a rank threshold, and returns a `LowRankMeanBasis` with the two maps, the
closed risks, `risk_of_matrix` for any matrix (a whitened sum of squares) and a
table of risks against the order.

Which one to use depends on the order. The difference of the two risks is
`sum_(i > r) delta_i^2 (1 + delta_i^2)(1 - delta_i^2)`, so the update is never
worse than the map from the order `basis.resolved` (the number of eigenvalues above
one) on. Below it the update's risk carries `delta_i^6` of the large eigenvalues and
can be much worse, 62.6 against 7.88 at order 1 in the example, and the paper says
only that the low-rank map tends to be more accurate there; it is not a rule: with
`delta^2 = (5, 1.05, 0.9, 0.89, 0.88, 0.87)` the order 1 is under-resolved and the
update has the smaller risk, 9.93 against 10.59. The example is the 3 x 4 problem of
section 127; the posterior mean of the first parameter with the order-2 map and
update is 1.22265 and 1.22246 against the exact 1.22246. A seeded 8 x 8 problem in
the tests has risks 31.07 and 3401.05 at order 1 and 8.584 and 8.048 at order 4.
The singular values are resolved to about `max(m, n)` machine epsilons of the largest,
and the risk of a given map is evaluated to an absolute error of about
`eps (1 + delta_1^2)`; the decomposition of 200 readings and 200 parameters takes
about a minute in pure Python, of 150 readings and 2 parameters about 0.1 s.

```python
from uncertis.measurement import posterior_mean_low_rank

forward = ((1.0, 0.5, 0.2, 0.1), (0.0, 1.0, 0.4, 0.3), (0.2, 0.1, 0.05, 0.02))
noise = ((0.04, 0.01, 0.0), (0.01, 0.09, 0.0), (0.0, 0.0, 0.0625))
prior = tuple(
    tuple(0.8 ** abs(i - j) * (1.5 if i == j == 2 else 1.0) for j in range(4))
    for i in range(4)
)
basis = posterior_mean_low_rank(forward, noise, prior)
data = (1.2, -0.4, 0.7)
basis.delta[0] ** 2  # 83.5431
basis.delta[1] ** 2  # 3.88362
basis.triplets  # 3
basis.resolved  # 2
basis.bayes_risk("low_rank", 1)  # 7.88425
basis.bayes_risk("low_rank_update", 1)  # 62.5748
basis.bayes_risk("low_rank", 2)  # 4.00062
basis.bayes_risk("low_rank_update", 2)  # 4.00000
basis.risk_of_matrix(basis.low_rank_matrix(2))  # 4.00062
basis.posterior_mean(data, "low_rank", 2)[0]  # 1.22265
basis.posterior_mean(data, "low_rank_update", 2)[0]  # 1.22246
basis.posterior_mean(data, "exact")[0]  # 1.22246
basis.risk_table()[3].under_resolved  # False
```

## 201. A lot whose readings share an error

When one instrument reads the whole lot, a calibration error `u` is common to
every reading: the reading of item `i` is `y_i = q_i + u + w_i` with `w_i` an
independent error of its own. The errors `u + w_i` are then correlated and, if
`u` or `w_i` is rectangular or heavy tailed, not normal, so neither the normal
lot of `LotModel` nor the independent errors of `lot_risks_nonnormal` apply.
Given the common factor `c` of the true values and `u`, the items are again
independent and identically distributed, so the lot probabilities are the
expectation over `(c, u)` of the `k`-th power of one item's probabilities
[EQ-MEAS-CONF-120]. The consumer's and producer's risks are
`P(accept) - P(accept and conform)` and `P(conform) - P(accept and conform)`;
`P(conform)` does not depend on `u` because the tolerance acts on the true
values, while the acceptance acts on the readings and depends on `c` and `u`
only through `m_c + u` [EQ-MEAS-CONF-121]. `lot_risks_common_error` evaluates
the three integrals by Gauss-Legendre panels, over the common error up to the
point where the law has 1e-13 of its mass left (reported as
`common_tail_mass`), and `halving=True` repeats the computation with every
panel width halved and reports the largest change of the five probabilities
[EQ-MEAS-CONF-122]. The reported mass bounds only the truncation of the
integral over `u`; for a heavy-tailed `u` the quadrature error of the tail
panels on the default grid can be larger (about 1e-10 in a measured case), and
the halving difference is the estimate that shows it. With normal laws the lot is an exchangeable normal one
with error correlation `s_u^2 / (s_u^2 + s_w^2)`, which the tests use as a
reference. A shared error is not an independent one: for three items with a
rectangular common error of standard deviation 0.5 and Student-t item errors of
0.3 with 4 degrees of freedom, the independent errors of the same total
variance give a consumer's risk of 0.00486632, the shared ones 0.00948019, a
factor of 1.95 more.

```python
from uncertis.engineering.risk import (
    lot_risks_common_error,
    lot_risks_nonnormal,
    normal_error,
    student_t_error,
    uniform_error,
)

limits = {"lower": 8.0, "upper": 12.0, "accept_lower": 8.5, "accept_upper": 11.5}
item = student_t_error(0.3, 4.0)
shared = uniform_error(0.5)
lot = lot_risks_common_error(
    3, 10.0, 1.0, item, shared, process_correlation=0.4, **limits
)
apart = lot_risks_nonnormal(
    3, 10.0, 1.0, student_t_error(0.583095, 4.0), process_correlation=0.4, **limits
)
single = lot_risks_common_error(
    1, 10.0, 1.0, normal_error(0.2), normal_error(0.15), **limits
)
lot.probability_accept  # 0.571377
lot.consumer_risk  # 0.00948019
lot.producer_risk  # 0.317742
lot.common_tail_mass  # 0.0
apart.probability_accept  # 0.556946
apart.consumer_risk  # 0.00486632
single.consumer_risk  # 0.000194615
single.producer_risk  # 0.100304
```

## 202. An inverse Gaussian frailty, two frailty laws compared, and a variance that depends on a covariate

The shared frailty of section 156 is gamma, which fixes the shape of the marginal survival `(1 + theta H)^(-1/theta)` and gives every group the same variance. Two changes are available. An inverse Gaussian frailty of mean one and variance `theta` has the Laplace transform `exp((1 - sqrt(1 + 2 theta s)) / theta)` and, for the same mean and variance, a larger skewness than the gamma law (`3 sqrt(theta)` against `2 sqrt(theta)`, from the third raw moment `1 + 3 theta + 3 theta^2`), and its marginal survival is that transform at the cumulative hazard `H`. The marginal likelihood of a group of interval-censored records expands, as in the gamma case, into signed terms `E[Z^k exp(-s Z)]`; the moments follow from a polynomial of positive coefficients in `u = (1 + 2 theta s)^(-1/2)` and are evaluated in logarithms, so a group with many exact times is no problem [EQ-MEAS-TRC-120]. The likelihood, its scores and the fit have the same arguments and results as the gamma ones [EQ-MEAS-TRC-121]. The fit differs in what it reports: `converged` is true only when every score is small, the information is positive definite and the variance is away from the edges of the search range `[1e-5, 1e3]`, `n_agree` of `n_starts` says how many of three starts reached the best log-likelihood, and a boundary at `theta = 0` comes with the slope of the log-likelihood in `theta` there, which must not be positive [EQ-MEAS-TRC-122].

`compare_frailty_laws` fits both laws to the same records and lists the log-likelihoods without frailty, with the gamma and with the inverse Gaussian law, their difference and the marginal survival of a new instrument at chosen times [EQ-MEAS-TRC-123]. The two laws have the same mean and variance, so their Laplace transforms agree to first order in `theta` and the log-likelihoods are close unless the variance is of the order of one and the groups are many; the models are not nested and no test between them is made, so the difference is a description. The marginal likelihood of a group is refused when its signed terms cancel by more than nine digits, which on checks every 0.5 happens at about 10 interval records (8 are evaluated, to about 3e-8 against the integral over the frailty); the gamma likelihood of section 156 refuses at about 7, so the comparison needs groups of at most about 6 interval records. The variance can also depend on a covariate of the group, `log theta_g = a + b x_g`, for the gamma law: the scores in `a` and `b` are sums over groups of the gamma score in `log theta_g` and of that score times `x_g`, and the likelihood-ratio statistic of the slope against the common-variance fit is `lr_statistic_slope` [EQ-MEAS-TRC-124].

```python
import math
import random

from uncertis.measurement import (
    IntervalOotRecord,
    compare_frailty_laws,
    fit_gamma_frailty_covariate,
    fit_inverse_gaussian_frailty,
    inverse_gaussian_frailty_moment,
)

checks = [0.5 * k for k in range(1, 9)]


def bracket(t):
    low = 0.0
    for c in checks:
        if t <= c:
            return IntervalOotRecord(low, c)
        low = c
    return IntervalOotRecord(low, math.inf)


def inverse_gaussian(rng, theta):
    nu = rng.gauss(0.0, 1.0) ** 2
    x = 1.0 + theta * nu / 2.0 - theta / 2.0 * math.sqrt(4.0 * nu / theta + nu * nu)
    return x if rng.random() <= 1.0 / (1.0 + x) else 1.0 / x


# 40 sites of 3 instruments; each site has an inverse Gaussian frailty of variance 0.6
rng = random.Random(5)
groups = []
for _ in range(40):
    z = inverse_gaussian(rng, 0.6)
    groups.append(
        [
            bracket(2.0 * (-math.log(1.0 - rng.random()) / z) ** (1 / 1.8))
            for _ in range(3)
        ]
    )
fit = fit_inverse_gaussian_frailty(groups)
fit.theta  # 0.598521
fit.beta  # 1.85583
fit.loglik  # -249.892
fit.n_agree  # 3
fit.survival(2.0)  # 0.491027
inverse_gaussian_frailty_moment(0.5, 0.6, 2)  # 0.592556
both = compare_frailty_laws(groups, (0.5, 1.0, 2.0, 4.0))
both.loglik_gamma  # -249.957
both.loglik_inverse_gaussian  # -249.892
both.loglik_difference  # 0.0657818
both.survival_gamma[2]  # 0.485145
both.survival_inverse_gaussian[2]  # 0.491027

# a gamma frailty whose variance rises with a covariate of the site; the
# simulated truth is b = 0.9 and variance(1.0) = 0.5 exp(0.9) = 1.23
x = [(i % 5 - 2) * 0.5 for i in range(50)]
rng = random.Random(31)
sites = []
for xg in x:
    theta = 0.5 * math.exp(0.9 * xg)
    z = rng.gammavariate(1 / theta, theta)
    sites.append(
        [
            bracket(2.0 * (-math.log(1.0 - rng.random()) / z) ** (1 / 1.8))
            for _ in range(4)
        ]
    )
slope = fit_gamma_frailty_covariate(sites, x)
slope.b  # 2.01072
slope.a  # -1.17168
slope.loglik  # -393.988
slope.lr_statistic_slope  # 17.1994
slope.variance(1.0)  # 2.31415
```

## 203. Correlated non-Gaussian input posteriors through a Gaussian copula

The sparse grids of sections 151, 165 and 195 propagate independent inputs
of the normal, uniform, gamma, Student t, beta and lognormal kinds, and
`propagate_correlated_sparse_grid` propagates correlated Gaussian inputs. Inputs
with such marginal posteriors that depend on each other are propagated by
`propagate_copula_sparse_grid(model, inputs, correlation, level)`, with
`correlation` the correlation matrix `R` of a Gaussian copula [EQ-MEAS-GUM-141].
With `w` standard normal and `L` the Cholesky factor of `R`, the scores
`z = L w` have correlation `R`, and the input `i` is `x_i = F_i^-1(Phi(z_i))`,
so the copula keeps every marginal law exactly (the rule approximates its
moments) and the dependence is that of the Gaussian copula and no other
[EQ-MEAS-GUM-140]. The matrix `R` is the correlation of the normal scores, not
the Pearson correlation of the inputs: for the gamma and beta inputs below at
`r = 0.6` the inputs have Pearson correlation 0.585 (0.584608 from a tensor
Gauss-Hermite rule built from the distribution classes). The inverse distribution functions are the
`quantile` and `isf` of the existing distribution classes. A Student t input
needs more than two degrees of freedom because its variance must be finite (with
`2 < nu <= 4` moments of order `nu` and above do not exist, yet the rule still
returns a number). A matrix that is not square of the
size of the inputs, not symmetric, not of unit diagonal, not finite or not
positive definite (a squared Cholesky pivot of at most `1e-10`) is refused. The
rule is the Smolyak rule of the independent standard normal variables `w`, so
it integrates exactly every polynomial in `w` of total degree up to `2 L + 1`.
That makes a polynomial model of the inputs exact **only when every input is
normal**: the gaussian line below is exact at level 2 for the product of two
correlated normal inputs (mean 2.3). For any other marginal the map
`F^-1(Phi(z))` is not a polynomial in `z`, the rule is an approximation, and its
error is measured by comparing levels. The gamma input with the beta input below
has the mean of their product within a relative error of 4.2e-4 (absolute
8.5e-4) of the converged value at level 2 and within a relative error of 1.8e-9
at level 8, the product of two distribution functions needs
level 12 for 5e-5, and the variance of a bounded uniform input converges slowly
(3.6e-5 at level 12). With `R = I` the rule reproduces the independent modules
for normal and lognormal inputs and differs from them for the others: for
uniform, gamma and beta inputs the independent rules are exact for polynomial
models and this one is not, and for a Student t input both are approximations.

A rank correlation is the quantity a Gaussian copula controls, and it does not
depend on the marginals: two inputs with correlation `r` of their scores have
Spearman's rho `(6 / pi) asin(r / 2)` [EQ-MEAS-GUM-142], which is 0.683 for
`r = 0.7`, `copula_correlation_from_spearman` inverts it, and the Pearson
correlation of the inputs themselves depends on the marginals and is not given
in closed form here. Only the Gaussian copula is provided: a Student t or an
Archimedean copula and tail dependence are not.

```python
from uncertis.uq import (
    BetaPosterior,
    GammaPosterior,
    NormalPosterior,
    copula_correlation_from_spearman,
    copula_spearman_rho,
    propagate_copula_sparse_grid,
)

inputs = [GammaPosterior(3.0, 0.5), BetaPosterior(2.0, 5.0, 0.0, 4.0)]
corr = [[1.0, 0.6], [0.6, 1.0]]
product = lambda a, b: a * b
coarse = propagate_copula_sparse_grid(product, inputs, corr, 2)
fine = propagate_copula_sparse_grid(product, inputs, corr, 8)
independent = propagate_copula_sparse_grid(product, inputs, [[1.0, 0.0], [0.0, 1.0]], 8)
normals = [NormalPosterior(1.0, 0.5), NormalPosterior(2.0, 1.0)]
gaussian = propagate_copula_sparse_grid(product, normals, corr, 2)
fine.mean  # 2.03774
coarse.mean - fine.mean  # -0.000853146
independent.mean  # 1.71429
fine.standard_deviation  # 2.11091
gaussian.mean  # 2.3
fine.evaluations  # 281
copula_spearman_rho(0.7)  # 0.682911
copula_correlation_from_spearman(0.5)  # 0.517638
```

## 204. A cubic term per channel in the matrix-gain calibration

A response that bends twice, or a quadratic correction that is not enough over a wide range, needs a cubic term. The model is `y = G x + Q(x) + C(x) + b + e` with `Q` a sum over a stated list of index pairs (`full_quadratic_terms`, `square_terms`) and `C_j(x) = sum_s d_js x_a x_b x_c` over a stated list of index triples `a <= b <= c`, the same lists for every channel and coefficients that differ by channel; `full_cubic_terms(q)` lists every triple and `cube_terms(q)` the pure cubes. The model is linear in `(G, c, d, b)`, so `cubic_gain_fit` is least squares on the design `(x, monomials, 1)` with the covariance `Se kron (X'X)^-1` of the stacked coefficients [EQ-MEAS-CAL-100]. A design whose columns are not independent is refused by a stated rule: with the columns scaled to unit norm, the Cholesky pivot of each column is the squared sine of its angle to the span of the earlier columns and must exceed `rank_tolerance` (1e-12 by default), which is how too few distinct standards for the terms shows itself; `min_pivot` reports the smallest. With no cubic term the fit is `quadratic_gain_fit`.

`cubic_gain_inverse_prediction` recovers `x` from a new reading by Newton iteration on the weighted least-squares condition and returns the first-order covariance by the implicit-function theorem, `Jt cov(theta) Jt' + M Se0 M'` [EQ-MEAS-CAL-101]. A cubic in one channel can be non-monotone, so a reading can be produced by more than one `x`. The function therefore scans a grid over the calibrated range of the fit, starts Newton from the best grid basins and from the linear start, and keeps the converged runs inside the range [EQ-MEAS-CAL-102]. Two points fit equally well when their objectives differ by no more than a few times an error bound of the objective itself (at rounding level for the default `tolerance`, growing as `tolerance` squared when it is loosened), not by a fraction of the size of the readings; the estimate is the equal-fit point nearest the start (the linear inverse of the model about the centre of the references, or a stated `start`), the others are `alternatives`, local minima with a larger residual are `worse_minima`, and for `p = q` a minimum with a non-zero residual is reported as such and not as a root (`reproduces_reading`). `unique` is true only when the scan ran, the estimate is in the calibrated range and its run converged, no other equal point was found, Newton was started from every basin of the grid (`grid_basins`, `scan_starts`; `n_starts` limits the number of starts), every run converged, the grid has at least five points per quantity (so never for 7 to 9 quantities, where it has 4, 3 and 3), and the estimate reproduces the reading when `p = q`; `note` states each condition that fails. The step of the iteration is measured in units of the calibrated width of each quantity, so the answer does not depend on the units of `x`. The covariance belongs to the returned point and says nothing about the others, and the scan finds the roots whose basins the grid separates, so two roots closer than a grid cell can be missed whatever the flags say. In the example the curve `x^3 - 3 x` is fitted on [-2, 1.2]; a reading of 1.9 has two roots in that range and a third at 1.98881 outside it, which is not searched for.

```python
from uncertis.measurement import (
    cube_terms,
    cubic_gain_fit,
    cubic_gain_inverse_prediction,
    full_cubic_terms,
)

standards = [-2.0 + 3.2 * k / 12 for k in range(13)]
readings = [x**3 - 3 * x for x in standards]
fit = cubic_gain_fit(standards, readings, cube_terms(1), error_covariance=[[1e-4]])
two = cubic_gain_inverse_prediction(fit, [1.9], [[1e-4]])
other = cubic_gain_inverse_prediction(fit, [1.9], [[1e-4]], start=[-1.3])
len(full_cubic_terms(2))  # 4
fit.gain[0][0]  # -3.00000
fit.cubic[0][0]  # 1.00000
two.x[0]  # -0.811401
two.alternatives[0][0]  # -1.17740
len(two.alternatives)  # 1
two.unique  # False
two.reproduces_reading  # True
two.grid_basins  # 3
two.in_range  # True
two.u_x[0]  # 0.0107522
other.x[0]  # -1.17740
other.u_x[0]  # 0.00949404
```

## 205. Universal-inference e-processes for a gamma rate and a negative binomial mean

A rate measured by waiting times that follow a gamma law with a known shape `k` (the time to `k` events, a summed exposure), and the mean of an overdispersed count with a known negative binomial size `r`, are tested with the same running likelihood ratio of universal inference as the Poisson and exponential rates. The gamma density `lambda^k x^(k-1) exp(-lambda x) / Gamma(k)` has the kernel `lambda^k exp(-lambda x)`, the kernel of section 181 with the event count `k` per reading, so `gamma_rate_e_process` reuses that routine and shape 1 is the exponential process [EQ-MEAS-PLAN-120]. For the counts, the probability `Gamma(x + r) / (x! Gamma(r)) p^r (1 - p)^x` has the kernel `p^r (1 - p)^x`; the mean `mu = r (1 - p) / p` falls as `p` rises, so the null `mu <= mu_0` is `p >= r / (r + mu_0)` and its likelihood maximiser is the larger of `r n / (r n + S_n)` and that boundary [EQ-MEAS-PLAN-121]. Each process has a plug-in numerator (the Gamma or Beta posterior mean, the default) and a mixture numerator (the product of the predictive laws), and a simple null or either one-sided null. Ville's inequality bounds the chance of ever reaching `1 / alpha` by `alpha` at every parameter of the null; the guide and the tests treat the bound as checked by simulation, quadrature and enumeration, not as proved here.

`simulate_gamma_nb_study` draws seeded sequences and reports the crossing rate with its standard error, the mean first crossing time, the share of sequences that had crossed by chosen reading counts and the reading counts by which chosen shares had crossed, which is the stopping-time distribution [EQ-MEAS-PLAN-122].

```python
from uncertis.measurement.design import (
    exponential_log_e_process,
    gamma_rate_e_process,
    gamma_rate_log_e_process,
    negative_binomial_e_process,
    negative_binomial_log_e_process,
    simulate_gamma_nb_study,
)

waits = [0.9, 1.4, 0.6, 1.1, 0.5, 0.8, 0.7, 1.2]
rate = gamma_rate_e_process(waits, shape=3.0, null_rate=1.0, alternative="greater")
rate.stop_index  # 4
rate.anytime_p_value  # 5.11468e-05
rate.log_e_values[-1]  # 9.88081
gamma_rate_log_e_process(waits, 1.0, shape=3.0)[-1]  # 9.88081
gamma_rate_log_e_process(waits, 1.0, shape=3.0, numerator="mixture")[-1]  # 9.38138
gamma_rate_log_e_process(waits, 3.0, shape=1.0)[-1]  # 5.54903
exponential_log_e_process(waits, 3.0)[-1]  # 5.54903
counts = [3, 5, 2, 6, 4, 7, 3, 5]
nb = negative_binomial_e_process(counts, size=3.0, null_mean=2.0, alternative="greater")
nb.stop_index  # 6
nb.anytime_p_value  # 0.0176163
negative_binomial_log_e_process(counts, 2.0, size=3.0, alternative="greater")[
    -1
]  # 4.03893
negative_binomial_log_e_process(counts, 2.0, size=3.0, alternative="less")[
    -1
]  # -0.426828
study = simulate_gamma_nb_study("gamma", 2.0, 1.5, 1.0, 100, replications=400, seed=3)
study.rejection_rate  # 1
study.stop_quantiles  # (9.0, 16.0, 27.0, 43.0, 63.0)
```

## 206. How a posterior quantile moves when the prior or the likelihood is power scaled

Section 141 differentiates the posterior mean and covariance along a perturbation direction. A quantile is not a function of those moments: the `p`-quantile `q_p` solves `F(q_p) = p`, and under the perturbation `pi (1 + e (u - E u))` the distribution function at a fixed `x` moves by `e Cov(1{theta <= x}, u)`. Differentiating `F_e(q_e) = p` gives `d q_p / d e = - Cov(1{theta <= q_p}, u) / f(q_p)`, which needs the posterior density `f` at the quantile [EQ-MEAS-FUS-150]. The direction is `u = log p` for power scaling of the prior, `u = log L` for the likelihood, or a density ratio for a contamination, as in section 141.

`power_scaling_quantile_sensitivity` takes draws (or weighted draws) of a scalar parameter with the log prior and the log likelihood at each draw and returns, for the prior and for the likelihood, the quantile, the density estimate, the bandwidth, `d F / d e`, the derivative of the quantile and its standard error. The density is a Gaussian kernel estimate with the bandwidth `0.9 min(s, IQR / 1.34) n_eff^(-1/5)` (a rule of thumb for a whole density, not tuned to a tail; the `bandwidth` argument overrides it). The standard error is a delta-method approximation for independent draws that includes the covariance, the density and the sample quantile itself [EQ-MEAS-FUS-151]. It leaves out the kernel bias of the density estimate, a relative `(h^2 / 2) f'' / f` that for a normal posterior is `-h^2 / (2 sd^2)` at the median and `+0.32 h^2 / sd^2` at the 0.9 quantile; at the rule's bandwidth the exact smoothed normal density is +1.30% at the 0.9 quantile with 1500 draws, +0.69% with 8000 and +0.10% with a million (the second-order formula gives +1.40% and +0.71% for the first two), because it falls like `n^(-2/5)`. In the block (8000 draws) the density 0.2931 is 2.2% below the exact 0.2997, and that gap is mostly sampling: the sample quantile 1.855 lies beyond the exact 1.848, where the exact density is 0.2951, and the kernel-smoothed density there is 0.2972, which is 1.4% above the printed 0.2931. The tilt `u = theta` is a check: every quantile of a normal posterior moves by the posterior variance. `perturbed_quantile` gives the quantile after an exact reweighting by a density ratio, the finite counterpart. The interval `estimate +- 1.96 se` under-covers: for the 0.9 quantile of a normal posterior it covers 0.9285 (Monte Carlo standard error 0.0058, 3.7 standard errors below 0.95) with 1500 draws, 0.933 with 1000 and 0.9315 with importance weights. Removing the bias raises the coverage with 1500 draws only to 0.9405, and using the true spread in place of the estimated error to 0.9425; the rest is the run-to-run variation of the estimated error (coefficient of variation 0.14). Treat the interval as a little too narrow when a 95% level matters, and do not read the simulation windows of the tests as a proof of the level. Autocorrelated draws are not covered: thin the chain first.

```python
import math
import random

from uncertis.measurement import (
    perturbed_quantile,
    power_scaled_normal_posterior,
    power_scaling_quantile_sensitivity,
    quantile_sensitivity,
)

# normal prior N(0, 2^2), six readings of noise sd 1.5 with mean 1.2
post = power_scaled_normal_posterior(
    prior_mean=0.0, prior_sd=2.0, noise_sd=1.5, observations=6, data_mean=1.2
)
rng = random.Random(7)
draws = [rng.gauss(post.mean, post.sd) for _ in range(8000)]
log_prior = [-0.5 * (t / 2.0) ** 2 for t in draws]
log_like = [-0.5 * 6 * ((t - 1.2) / 1.5) ** 2 for t in draws]
z90 = 1.2815515655446004
post.mean + post.sd * z90  # 1.84754
post.dmean + post.dsd * z90  # -0.126201
res = power_scaling_quantile_sensitivity(draws, log_prior, log_like, 0.9)
res.prior.quantile  # 1.855
res.prior.density  # 0.2931
res.prior.dquantile  # -0.1278
res.prior.dquantile_se  # 0.005777
res.likelihood.dquantile  # -0.2508
res.likelihood.dquantile_se  # 0.01599
tilt = quantile_sensitivity(draws, draws, 0.5)
tilt.dquantile  # 0.3422
post.sd**2  # 0.342857
w = [math.exp(0.5 * v) for v in log_prior]
perturbed_quantile(draws, w, 0.9)  # 1.789
at15 = power_scaled_normal_posterior(
    prior_mean=0.0,
    prior_sd=2.0,
    noise_sd=1.5,
    observations=6,
    data_mean=1.2,
    power=1.5,
)
at15.mean + at15.sd * z90  # 1.78687
```

## 207. Lot risks when the regions are polytopes

A lot of items whose tolerance region and acceptance region are convex
polytopes `{x : A x <= c}` in `k` components has the same structure as a lot of
boxes or ellipsoids: the lot is accepted when every item's reading lies in its
acceptance polytope. When the items are independent, the events "item `i` is
accepted", "item `i` conforms" and "item `i` is accepted and conforms" are
independent across items, so the three lot probabilities are products of the
three single-item probabilities of one item (powers, for identical items) and
the consumer's and producer's risks are `P(accept) - P(accept and conform)` and
`P(conform) - P(accept and conform)`; no inclusion and exclusion over the items
is needed [EQ-MEAS-CONF-130]. `polytope_lot_risks` takes the groups of
identical items as `PolytopeLotItem` objects with their `count`, evaluates one
single-item risk per group with the lattice rule of `polyhedron_global_risks`
and multiplies. The lattice reports a standard error for each single-item
probability; the error of the lot probability `prod p_j^(n_j)` is propagated to
first order (the delta method): each single-item error `e_j` is multiplied by
`n_j p_j^(n_j - 1) prod_(i != j) p_i^(n_i)`, the derivative of the product, and
`PolytopeLotRisks` carries these sums for the three probabilities and the sum
of two of them for each risk [EQ-MEAS-CONF-131]. The factor matters for a lot of
many items: the simple sum `n_j e_j` ignores it and overstates the error by
about `1 / p^(n-1)`. These are first-order standard errors and not bounds,
valid while `(n_j - 1) e_j` is small against `p_j`, and a risk well below its
error is not resolved. Items must be independent: a shared
batch effect or a shared calibration error across items is not supported and is
not detected. A region may be unbounded (a half space or a wedge) but must have
an interior; an empty region, or one without interior (tested by a
Chebyshev-ball linear program with no limit on the number of faces), is
refused when the group is built.

```python
from uncertis.engineering.risk import Polyhedron, PolytopeLotItem, polytope_lot_risks

tolerance = Polyhedron(((-1.0, 0.0), (0.0, -1.0), (1.0, 1.0)), (0.0, 0.0, 2.0))
acceptance = tolerance.scaled(0.9, (2 / 3, 2 / 3))
group = PolytopeLotItem(
    tolerance,
    acceptance,
    (0.7, 0.6),
    ((0.09, 0.03), (0.03, 0.09)),
    ((0.02, 0.005), (0.005, 0.03)),
    count=3,
)
lot = polytope_lot_risks([group], lattice_copies=4)
single = polytope_lot_risks(
    [
        PolytopeLotItem(
            tolerance,
            acceptance,
            (0.7, 0.6),
            ((0.09, 0.03), (0.03, 0.09)),
            ((0.02, 0.005), (0.005, 0.03)),
        )
    ],
    lattice_copies=4,
)
lot.items  # 3
lot.probability_accept  # 0.496113
lot.probability_all_conforming  # 0.709975
lot.consumer_risk  # 0.0341525
lot.producer_risk  # 0.248015
single.consumer_risk  # 0.0185991
single.probability_accept**3  # 0.496113
lot.error_consumer  # 8.10507e-05
single.error_consumer  # 4.52081e-05
```

Three items of the triangle `x1 >= 0, x2 >= 0, x1 + x2 <= 2` with an acceptance
triangle shrunk by 0.9 about the centroid have a consumer's risk of 0.0342 and a
producer's risk of 0.248; the single item has 0.0186, and the lot's acceptance
probability is the cube of the single item's.

## 208. A frailty likelihood for groups of narrow intervals, by quadrature

The closed form of the shared gamma frailty in section 156 writes the likelihood of a group as a signed sum of `2^m` exponentials, one for each subset of its `m` finite intervals [EQ-MEAS-TRC-070]. The terms cancel when the intervals are narrow, so the module refuses a group with more than sixteen finite-interval records and any group whose terms cancel by more than seven digits; on checks every 0.1 a group of six records is already refused. `quadrature_frailty_loglikelihood` computes the same quantity as an expectation over the frailty, `E[prod_j (S(a_j | Z) - S(b_j | Z))]`, and forms no signed sum. The factors of the exact and right-censored records and the lower ends of the intervals combine with the gamma density into a gamma density, so that only the interval factors `1 - exp(-z delta_j)` remain to be integrated, each written with `expm1` so that a narrow interval does not cancel; the mean of that product is taken by a Gauss rule for the gamma law of the group [EQ-MEAS-TRC-131]. `gamma_frailty_rule(theta, m)` returns the rule for the frailty itself: `m` nodes and weights, the nodes being the eigenvalues of a Jacobi matrix (classical, not read), exact for polynomials of degree up to `2 m - 1` [EQ-MEAS-TRC-130].

The result carries an error estimate, the summed difference of the group log-likelihoods of the rules of `m` and `2m` nodes. The order doubles from 16 nodes until the estimate is below the tolerance (default 1e-10) and the call is refused when it is still above it at 256 nodes. The estimate is a heuristic about the rule of `m` nodes and not a bound on the one that is returned. The factors of the finite intervals are not absorbed into that gamma law (each behaves like `z delta_j`), so the order needed grows with the number of finite intervals: on single groups at `theta = 0.6` 8 to 20 narrow intervals need 16 to 32 nodes, 40 need 64, 80 need 128, 320 need 256 and 400 are refused at the default `max_order` of 256; wide intervals need more nodes than narrow ones. The largest order `max_order` is rounded down to `16 2^j` and the order returned is never above it.

`fit_quadrature_frailty` maximizes the likelihood in `(log eta, log beta, log theta)` from three starts, with the scores of `quadrature_frailty_scores` [EQ-MEAS-TRC-132]: the scores in `log eta` and `log beta` are posterior means of the derivatives of the log record terms, and the score in `log theta` is a five-point difference of the quadrature log-likelihood, that approximates the derivative of the approximation (truncation `h^4 l^(5) / 30`, rounding about 1e-10 here), itself not the derivative of the exact likelihood. `converged` is `True` only if every score is below 1e-6, the information is positive definite, the variance is not at an edge of `[1e-5, 1e3]` and the error estimate at the solution is below the tolerance; a vanishing step is not convergence [EQ-MEAS-TRC-134]. When no positive variance beats the fit without frailty the maximum is reported at `theta = 0`, and `frailty_variance_slope` gives the slope of the log-likelihood in `theta` there, `sum_g (phi_g'' + phi_g'^2) / 2` at `z = 1`, which needs no quadrature: a positive slope says that some positive variance raises the likelihood and the boundary is not confirmed [EQ-MEAS-TRC-133]. In the block below the closed form refuses the sites, the quadrature evaluates them with 32 nodes, and the fit recovers the simulated truth `eta = 2`, `beta = 1.8`, `theta = 0.6` within its standard errors; the standard error of `log theta` is 0.373, so a variance is far less sharply determined than the scale and shape.

```python
import math
import random

from uncertis.measurement import (
    IntervalOotRecord,
    fit_quadrature_frailty,
    frailty_variance_slope,
    frailty_weibull_loglikelihood,
    gamma_frailty_rule,
    quadrature_frailty_loglikelihood,
)


def bracket(t):
    low = 0.0
    for k in range(1, 60):
        if t <= 0.1 * k:
            return IntervalOotRecord(low, 0.1 * k)
        low = 0.1 * k
    return IntervalOotRecord(low, math.inf)


# 16 sites of 12 instruments, checked every 0.1; each site has a gamma frailty
# of variance 0.6 (simulated truth: eta = 2, beta = 1.8)
rng = random.Random(3)
groups = []
for _ in range(16):
    z = rng.gammavariate(1 / 0.6, 0.6)
    groups.append(
        [bracket(2.0 * (rng.expovariate(1.0) / z) ** (1 / 1.8)) for _ in range(12)]
    )


def closed_form_refuses(sites):
    try:
        frailty_weibull_loglikelihood(sites, 2.0, 1.8, 0.6)
    except ValueError:
        return True
    return False


rule = gamma_frailty_rule(0.6, 16)
sum(w * z**2 for z, w in zip(rule.nodes, rule.weights))  # 1.6
closed_form_refuses(groups)  # True
like = quadrature_frailty_loglikelihood(groups, 2.0, 1.8, 0.6)
like.loglik  # -683.537
like.order  # 32
like.error_estimate < 1e-10  # True
fit = fit_quadrature_frailty(groups)
fit.converged  # True
fit.eta  # 1.97350
fit.beta  # 1.87073
fit.theta  # 0.617546
fit.loglik  # -683.342
fit.lr_statistic  # 84.7903
fit.quadrature_error < 1e-10  # True
math.sqrt(fit.covariance[2][2])  # 0.3730
frailty_variance_slope(groups, 2.0, 1.8)  # 3593.17
fit.survival(2.0)  # 0.451903
```

## 209. A covariance estimated for each standard in the matrix-gain calibration

Standards that are read several times often differ in spread, and one error covariance then weights them wrongly. `separate_covariance_fit` takes the `r_j` replicate readings of every standard, estimates the covariance of one reading of standard `j` by the sample covariance `S_j` (divisor `r_j - 1`) and fits the gain and offset by generalized least squares on the standard means with the weights `(S_j / r_j)^-1` [EQ-MEAS-CAL-110], [EQ-MEAS-CAL-111]. The weights are estimated, so this is a feasible generalized least squares, and the returned `covariance`, `(sum Z' W Z)^-1`, treats them as known. It understates the true variance when the `r_j` are small: on a line `y = 2 x + 0.5` with six standards whose standard deviations rise from 0.05 to 1.6, the Wald region of the two coefficients at the nominal 0.95 covered 0.95 with known weights and 0.532, 0.7465, 0.871 and 0.930 with estimated weights for 3, 5, 10 and 30 replicates (2000 replications, seed 11, Monte Carlo standard error 0.005 to 0.011), and the true variance of the slope was 4.98, 2.07, 1.34 and 1.07 times the stated one (at 3 replicates the ratio is heavy-tailed and varies by about 0.25 between batches of 2000 replications) [EQ-MEAS-CAL-114]. These numbers belong to that design and those replicate counts. No correction of the covariance for the estimated weights is derived here. A standard needs at least `p + 1` replicates for `p` channels, since fewer give a singular `S_j`, and a covariance whose squared Cholesky pivot is at most `1e-12` times the variance of its channel is refused as numerically singular.

`pool=True` replaces every `S_j` by the pooled covariance (the same fit as `replicate_gain_fit(estimator="pooled")`, whose `replicate_gain_inverse_prediction` is the better inverse for it); the estimate stays unbiased, but its stated covariance is right only when the covariances are equal; with standard deviations that differ by a factor of 32 the pooled fit covered 0.775 to 0.86 for the same replicate counts and does not approach 0.95. `equal_covariance_test` uses `M = nu ln det S_p - sum nu_j ln det S_j`, the likelihood-ratio form written with the unbiased covariances (divisors `r_j - 1`); it is classical and was not read, and it is not the exact likelihood ratio [EQ-MEAS-CAL-113]. `M` is unchanged by a common affine change of the readings, so its null law is simulated (derived here) with covariance `I` and the same `r_j`, and the p-value is `(1 + #{M_b >= M}) / (B + 1)` with `B` = 999 by default and an error `sqrt(p (1 - p) / B)` reported. The level of such a test is exactly `k / (B + 1)`; measured rates for equal normal covariances were 0.042, 0.050, 0.070 and 0.054 at four sizes (`B` = 199, 500 data sets each, standard error 0.0097), and an independent review run at (2, 4, 6) over 6000 data sets gave 0.0508 (standard error 0.0028). The fit never pools by itself, and a failure to reject is not a proof of equality. `separate_gain_inverse_prediction` recovers `x` from a reading, or from the mean of `m` readings whose covariance is stated or estimated from them (`Sigma_0 / m`), with the implicit-function covariance of the existing inverse [EQ-MEAS-CAL-112]; its region uses the chi-square reference and inherits the understatement. In the example five standards are read four times, with the spread rising along the range.

```python
from uncertis.measurement import (
    equal_covariance_test,
    separate_covariance_coverage_study,
    separate_covariance_fit,
    separate_gain_inverse_prediction,
)

standards = [0.0, 1.0, 2.0, 3.0, 4.0]
readings = [
    [0.02, -0.01, 0.03, -0.04],
    [2.10, 1.85, 2.20, 1.97],
    [3.90, 4.30, 4.05, 3.75],
    [6.20, 5.60, 6.45, 5.95],
    [8.50, 7.40, 8.90, 7.70],
]
fit = separate_covariance_fit(standards, readings)
pooled = separate_covariance_fit(standards, readings, pool=True)
fit.gain[0][0]  # 2.01587
fit.offset[0]  # 0.000164510
fit.covariance[0][0] ** 0.5  # 0.0348505
pooled.covariance[0][0] ** 0.5  # 0.0588827
test = equal_covariance_test(readings, seed=11)
test.p_value  # 0.003
test.replications  # 999
inv = separate_gain_inverse_prediction(fit, [5.0], [[0.01]])
inv.x[0]  # 2.48024
inv.u_x[0]  # 0.0648624
study = separate_covariance_coverage_study(
    [[2.0]],
    [0.5],
    standards,
    [2.5],
    [[[0.01 * (1 + j) ** 2]] for j in range(5)],
    3,
    [[0.01]],
    replications=400,
    weights="estimated",
    seed=7,
)
study.coefficient_coverage  # 0.49
study.variance_ratio[0]  # 3.36347
```

## 210. Lot risks when every reading carries the same error

The lot of section 207 treats the items as independent, so each reading has only its own error. A lot read with one instrument has more: the calibration error `u` of that instrument is added to every reading, `y_i = q_i + e_i + u`, with `u ~ N(0, Su)` in the same components as the items. Given `u` the items are independent again, and a reading is accepted exactly when `q_i + e_i` lies in the acceptance polytope moved by `-u`, so `P(accept) = E_u[prod_i pa_i(u)]` and `P(accept and conform) = E_u[prod_i pj_i(u)]`, while `P(conform)` does not depend on `u` [EQ-MEAS-CONF-140]. The expectation over `u` is not the product of expectations: adding the variance of `u` to each item's reading error gives different risks, and in the example below that shortcut understates the acceptance probability (0.45691 against 0.46149) and overstates the consumer's risk (0.014000 against 0.013399); the signs belong to this example and are not general.

`polytope_lot_risks_shared_error` evaluates the expectation by a tensor Gauss-Hermite rule in the whitened `u` and calls the single-item routine of section 207 at each node [EQ-MEAS-CONF-141]. The rank of `Su` is limited to 3 and the number of calls to 1000 because the cost grows as `order**rank`; the number of components of the items is not limited by that. It runs the rule at `order` and at `order - 1` and reports the differences as quadrature errors, next to the lattice errors of the single-item routine. Both are estimates and neither is a bound, and a difference between two orders can be small where both are wrong. For `Su = 0` the result is that of `polytope_lot_risks`.

```python
from uncertis.engineering.risk import (
    Polyhedron,
    PolytopeLotItem,
    polytope_lot_risks,
    polytope_lot_risks_shared_error,
)

item = PolytopeLotItem(
    Polyhedron.box([9.0], [11.0]),
    Polyhedron.box([9.2], [10.8]),
    (10.0,),
    ((0.25,),),
    ((0.0625,),),
    count=4,
)
shared = polytope_lot_risks_shared_error([item], ((0.04,),), order=8, lattice_copies=2)
alone = polytope_lot_risks([item], lattice_copies=2)
added = polytope_lot_risks(
    [
        PolytopeLotItem(
            item.tolerance,
            item.acceptance,
            item.prior_mean,
            item.prior_covariance,
            ((0.1025,),),
            count=4,
        )
    ],
    lattice_copies=2,
)

shared.consumer_risk  # 0.013399
shared.producer_risk  # 0.38196
shared.probability_accept  # 0.46149
alone.consumer_risk  # 0.010172
added.consumer_risk  # 0.014000
shared.quadrature_error_consumer < 1e-6  # True
shared.rank  # 1
```

## 211. Is the frailty gamma or inverse Gaussian? A bootstrap test

The gamma and the inverse Gaussian frailty of a group have the same mean (one) and variance `theta`, so the two Weibull models have the same number of parameters and their maximized log-likelihoods can be compared, but the models are not nested and the chi-square law of a likelihood ratio does not apply. `frailty_law_bootstrap_test` gives the difference `D = l_IG - l_gamma` a null distribution by a parametric bootstrap [EQ-MEAS-TRC-140]: the fitted gamma model simulates `B` data sets with the groups, the common check grid and the censoring of the data, both laws are refitted to each, and the p-value is `(1 + #{D_b >= D}) / (B + 1)`. The same is done with the roles swapped (null: inverse Gaussian, statistic `-D`), and the two results are reported side by side. They can both reject (neither law describes the data), both fail to reject (the records cannot tell the laws apart, the usual case for a small variance) or one can reject; a null that is not rejected is not shown to be true.

A replicate whose refit fails (an error, a non-finite log-likelihood or a fit that reports `converged = False`) is counted and enters the p-value as an exceedance, so that within a direction the p-value is never smaller than with the failures dropped; `p_value_excluding_failed` gives the value without them [EQ-MEAS-TRC-141]. The records are simulated by inversion of the conditional survival, with the gamma law and, for the inverse Gaussian law, a transformation with two roots derived here (its selection probability follows from the Jacobian) [EQ-MEAS-TRC-142]. A finite interval must be one cell of the check grid (an interval over several checks is refused). The bootstrap size is at least 19, and each replicate fits two models (about 0.15 to 0.3 s for six to ten groups of three or four records), so `B = 99` takes 15 to 30 s per direction. If a fit to the observed records does not converge (for the inverse Gaussian law typically `theta` at the edge 1e3 of the search range) no direction is computed. Each direction reports `min_p_from_failures = (1 + n_failed) / (B + 1)`, the smallest p-value its failures allow.

The size and power were measured in a scratch study with `frailty_law_level_study` [EQ-MEAS-TRC-143]: 10 groups of 3 records on the checks 1 to 4, `eta = 2`, `beta = 1.8`, `B = 39`, level 0.1, 60 data sets per truth. For gamma data with `theta` = 1 and 3 the gamma null was rejected in 8 and 3 of 60 data sets (0.133 and 0.050), and for inverse Gaussian data the inverse Gaussian null in 2 and 1 of 60 (0.033 and 0.017); the nominal standard error is 0.039, and only the last rate is clearly below 0.1. These figures were measured before the rule that a direction is not computed when a fit to the observed records does not converge; under the current rule 0, 15, 2 and 6 of the 60 data sets (gamma `theta` = 1 and 3, inverse Gaussian `theta` = 1 and 3) are not computed (an inverse Gaussian fit at the edge) and count as not rejected, which an independent re-evaluation of those 23 data sets with the same seeds puts at: size rates and both gamma-truth cells unchanged, power of the gamma null on inverse Gaussian data 7 of 60 and 9 of 60 (0.150), so the power is at most 0.15. The study was not re-run. How much of the low rates and of the low power comes from the failure rule was not measured: at `theta = 3` most failures are inverse Gaussian fits at the edge `theta = 1e3`, and in a small review sample the failures alone forbade a rejection at 0.1 in most gamma data sets. With the small data below, neither null is rejected.

```python
import random
from uncertis.measurement import (
    IntervalOotRecord,
    frailty_law_bootstrap_test,
    simulate_frailty_groups,
)

checks = [2.0, 4.0]
template = [[IntervalOotRecord(2.0, 4.0)] * 3 for _ in range(6)]
groups = simulate_frailty_groups(
    random.Random(21), template, checks, "gamma", 2.0, 1.8, 0.8
)
test = frailty_law_bootstrap_test(groups, checks, n_boot=19, seed=4)
round(test.difference, 4)  # 0.1463
test.gamma_null.p_value  # 0.2
test.gamma_null.n_failed  # 1
test.inverse_gaussian_null.p_value  # 0.95
test.inverse_gaussian_null.n_failed  # 3
round(test.gamma_null.null_theta, 3)  # 0.538
test.outcome(0.1)  # 'neither rejected'
```

## 212. How large is the variance when the weights are estimated? A bootstrap

`separate_covariance_fit` weights every standard by `r_j S_j^-1` with `S_j` estimated from its own replicates, and the covariance it returns treats these weights as known. With few replicates the true variance of the coefficients is larger (the study of the separate-covariance fit measured the understatement). `separate_covariance_bootstrap` measures the variance directly [EQ-MEAS-CAL-115]: it fits the data, then `n_boot` times redraws `r_j` readings per standard from the fitted line with the covariance `S_j` of that standard, re-estimates every `S_j` from the redrawn readings, refits, and reports the covariance of the refitted coefficients. This estimates the variance of the feasible generalized least squares including the estimation of the weights. It is random, and reports the Monte Carlo error of each variance, which shrinks like `n_boot ** -0.5` (an asymptotic plug-in that understates the error at small `n_boot` when the coefficients are heavy-tailed, so treat it as a lower bound); the smallest `n_boot`, 50, is a floor chosen here.

The bootstrap world is the fitted model, so the sampling error of the `S_j` themselves is inherited. In a seeded study on a line with standard deviations from 0.05 to 1.6 (500 replications, `n_boot = 100`, nominal 0.95), the Wald region built with the bootstrap covariance covered 0.696, 0.834, 0.892 and 0.942 for 3, 5, 10 and 30 replicates per standard, against 0.526, 0.772, 0.872 and 0.942 with the covariance that treats the weights as known [EQ-MEAS-CAL-116]. The bootstrap covers more than the covariance of the fit at 3 and 5 replicates (at 10 the difference, 0.02, has no paired error) but does not restore the nominal level at three to ten replicates. No analytic small-sample correction is provided.

```python
import random
from uncertis.measurement import separate_covariance_bootstrap

design = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
sds = [0.05, 0.1, 0.2, 0.4, 0.8, 1.6]
rng = random.Random(3)
data = [
    [2.0 * x + 0.5 + s * rng.gauss(0.0, 1.0) for _ in range(5)]
    for x, s in zip(design, sds)
]
res = separate_covariance_bootstrap(design, data, n_boot=1000, seed=5)
round(res.gain[0][0], 3)  # 1.949
round(res.known_covariance[0][0] ** 0.5, 3)  # 0.022
round(res.covariance[0][0] ** 0.5, 3)  # 0.026
round(res.variance_ratio[0], 1)  # 1.3
res.variance_mcse[0] / res.covariance[0][0] < 0.06  # True
```

## 213. Lot risks when the true values of the items move together

A lot is often made in one batch, so the true values of its items share a
common offset: `x_i = m + g + d_i` with one `g ~ N(0, Sg)` for the whole lot and
the item deviations `d_i` independent of it. Given `g` the items are independent
and the whole law of an item is shifted by `g`, so both the probability that an
item conforms and the probability that it is accepted change with `g`
[EQ-MEAS-CONF-142]. The lot probabilities are expectations over `g` of products
of single-item probabilities, which is not the product of the expectations:
treating the items as independent and adding `Sg` to the process variance keeps
each item's marginal law but loses the correlation, and gives other risks. The
expectation is evaluated by a tensor Gauss-Hermite rule in the whitened lot
effect [EQ-MEAS-CONF-141], at two orders so that the difference between them is
reported. `polytope_lot_risks_exchangeable` takes the groups and `Sg` (rank at
most 3). Here four items with a process spread of 0.25 around 10.15 and a reading
spread of 0.25, tolerance [9, 11], acceptance [9.2, 10.8], and a lot effect of
standard deviation 0.3.

```python
from uncertis.engineering.risk import (
    Polyhedron,
    PolytopeLotItem,
    polytope_lot_risks,
    polytope_lot_risks_exchangeable,
)

lot = [
    PolytopeLotItem(
        Polyhedron.box([9.0], [11.0]),
        Polyhedron.box([9.2], [10.8]),
        (10.15,),
        ((0.0625,),),
        ((0.0625,),),
        count=4,
    )
]
independent = polytope_lot_risks(lot, lattice_copies=2)
effect = polytope_lot_risks_exchangeable(lot, ((0.09,),), order=9, lattice_copies=2)
independent.consumer_risk  # 0.000184294
effect.consumer_risk  # 0.00211116
effect.probability_all_conforming  # 0.949271
independent.probability_all_conforming  # 0.998645
effect.rank  # 1
```

The common offset raises the chance that the whole lot is off target together,
so the probability that every item conforms falls from 0.9986 to 0.9493 and the
consumer's risk rises more than tenfold.

## 214. How the numbers in this guide are checked

Every number the measurement guide quotes comes from a fixture of the oracle
catalogue, and a contract test (`tests/test_measurement_fixture_coverage.py`)
fails when a fixture loses its test or a test names a fixture that does not
exist. Tests come in tiers. The fast tier holds closed forms, edge cases and
invariances and runs on every commit. The scientific tier compares against
independent oracles with predeclared seeds and tolerances based on the Monte
Carlo standard error, never on the output that happened to come out. The slow
tier holds nested simulations and large inverse problems and is run once per
release candidate. The integration tier covers whole campaigns and the
packaged wheel. `python benchmarks/run.py --suite measurement --quick` runs
a representative subset of the benchmark matrix and prints, per row, the
method, `n`, the seed count, the error against the oracle, the Monte Carlo
standard error for stochastic methods, the wall time and the evaluation
count. Quick mode shows that every row runs; it is not statistical evidence,
and the wall times make no claim about other tools.

The measurement benchmark now runs every row of the validation matrix
(M01 to M23); row M13 runs only when the pinned public PTB sample is supplied. Each row is compared with the oracle values stored in the
fixture catalogue, so the benchmark answers "does the code still reproduce
the stored number" and not "does it agree with another program". Row M13 (digital certificate) reads the public PTB mass-set example only
when `UNCERTIS_DCC_SAMPLE` names it and its SHA-256 matches the pinned
digest; the file carries no licence statement and is not in the repository,
so the row reports "not run: sample not supplied" otherwise, and the external references that need other software (R,
PyDynamic, NIST Consensus Builder) were not run for any row. Deterministic
rows print an error at or below the resolution of the stored digits, and
analytic oracles agree to rounding; the seeded stochastic rows (the polar
Monte Carlo, the mass Monte Carlo, the white-noise spectral level, the
simulated detection rates, the five-look simulation and the interpolation
variance) print their Monte Carlo standard error beside the error. In quick
mode the slow group-sequential boundary searches are skipped; full mode runs
them.

Rows M06, M15 and M16 follow the same rules and add the cases that fail on
purpose. A case whose name ends in `-negative` runs the wrong procedure
(reading a regression coefficient as the high-minus-low effect, reading a
main effect from a resolution III half fraction, treating a shared reference
as independent, fitting thermocouple readings without the sensor lag, using a
white-only gyro model in the filter, updating a structure without the sensor
mass) and is scored against the true value, so it is required to miss it; its
error is the size of the trap, not a regression. The design row (M06)
reproduces the stored coefficients, effects, aliases, orthogonalities, point
counts and Lenth margins of the six DOE fixtures; it has no pure-error case,
because the two-level design functions estimate none. The real-data row
(M15) refuses any data file whose SHA-256 differs from the digest stored in
the fixture, scores the StRD files marked Observed Data by log relative
error and the NIST resistivity study by its three nested levels and ten
probe biases, and keeps the printed level-1 values that the data do not
reproduce as an open discrepancy. The laboratory row (M16) loads the thermal,
IMU and structural laboratories as modules and scores their library paths
against analytic or synthetic references: the Allan variance of white noise,
the SP 1065 printed deviations, the shared-reference covariance, the
sensor-lag baselines, the unit-chain frequencies, and held-out trajectories,
sessions and an added mass. Their sizes (record length, trajectories,
sessions and seeds) are predeclared for quick and full mode, quick mode runs
two or three seeds and is illustrative only, and the full run of the new rows
has not been made.

## Common pitfalls

- Independent fusion of estimates that share a calibration or reference
  halves the claimed variance for the fixture (0.8 against 1.6); use
  covariance intersection, or model the shared error, when the correlation is
  unknown.
- A sensor offset and a physical intercept are identifiable only through
  their sum until an independent calibration reading is added; a full-rank
  Jacobian is a local statement, not global identifiability or detectable
  signal.
- A shared offset is not averaged away: the information gain of `n` readings
  saturates at `1/2 ln(1 + v / s)`; only an independent calibration changes the
  ceiling, and the gain of calibration is not submodular, so a greedy choice
  carries no guarantee (use `search_calibration_allocation`).
- A c-optimal design is generally not unique on a fine grid, and a
  rounded exact design is not D-optimal: read `RoundingReport.efficiency`.
- A non-significant difference is not equivalence: use `equivalence_from_summary`
  with margins fixed beforehand and read `equivalent`, not `not_different`.
- A SIMEX extrapolant depends on the polynomial degree; one number without
  `simex_sensitivity` hides a modelling choice that moves the slope by 0.2 on
  this fixture. A pointwise band is not a simultaneous band, and the
  max-statistic constant needs the full covariance, not only the variances.
- Two instruments traced to one reference are not independent: treating them
  so overstates the uncertainty of their difference (0.0409 against 0.0320)
  and understates that of their mean (0.0205 against 0.0241). A missing
  upstream link is refused by `source_graph`, never dropped.
- A reported strength must say whether it is the Weibull scale
  (characteristic strength, 383 MPa) or the mean strength (365 MPa), and
  which interval method was used; profile-likelihood and Wald intervals
  differ in the last digit. Roll from gravity has no first-order uncertainty
  near a pitch of 90 degrees.
- The independent-sample `s / sqrt(n)` understates the uncertainty of the
  mean of autocorrelated readings (a factor of 3.3 for the TN 1900 E20 bath);
  the ARMA-based value is conditional on the model order, which is recorded.
- An overlapping and a non-overlapping Allan deviation agree at an averaging
  factor of 1 and differ at larger ones; check an implementation against a
  published suite at more than one factor.
- A simulated output has a mean and a standard deviation only when every
  input t law has more than two degrees of freedom; with fewer, report the
  median and the coverage intervals with the count of rejected draws.
- A t law stated by its scale does not have that standard deviation; rescale
  it with `scaled_student_t` when a source gives a standard uncertainty.
- An intraclass correlation without its form is not a result: `ICC(2,1)` and
  `ICC(3,1)` of the same data differ (0.289764 against 0.714841 in the
  Shrout-Fleiss example).
- The weighting of a line through the origin changes the answer by more than
  its stated uncertainty (GUM-5 Example 9: 1.01065 against 1.00849); record
  the estimator with the result.
- An unbounded Fieller or profile-likelihood set is an answer, not a failure;
  a finite delta-method uncertainty there describes curvature at the
  estimate, not a confidence statement.
- The estimator belongs to the consensus: DerSimonian-Laird, Paule-Mandel and
  REML give different `tau^2`, and with two results `tau` is essentially
  unidentified.
- A number without a defined measurand is not a measurement result. For a
  method-defined quantity, state the procedure and its version; a different
  version defines a different quantity.
- Two timestamps on different scales or from different epochs cannot be
  subtracted; convert upstream with a leap-second table and record it.
- A standard run order confounds the levels with any drift in time; check
  `order_level_correlation` and randomize with an explicit seed.
- `degC` and `degC_diff` are different kinds. Adding two absolute
  temperatures is refused; subtracting them gives a temperature difference.
- Repeating a reading against the same reference does not reduce the
  reference's uncertainty; declare the reference with `SourceScope.REFERENCE`
  so the graph shares it.
- York standard errors come in two conventions; compare a published table
  with the convention it uses.
- A Deming fit needs a known variance ratio; an arbitrary ratio moves the
  slope.
- First-order inverse uncertainty can be low; request the Monte Carlo check
  before relying on it.
- A conformance probability is a probability about the measurand under a
  stated model, not a frequentist confidence level.
- A detection limit computed with the normal rule from a small Poisson
  background exceeds its nominal false-positive rate; use
  `poisson_critical_count`, which reports the achieved rate.
- A guard band trades risks; report both global risks, not only the
  consumer's.
- A negative variance component is information about the design, not an
  error. Report it raw; a ratio that truncates it says so in `truncation`.
- A high correlation between two methods says nothing about their
  agreement; look at the bias, the limits and the trend.
- A one-sided finite-difference step of one standard uncertainty is
  biased; prefer the default exact derivatives or `derivatives="symmetric"`,
  and report which was used.
- First-order propagation at a stationary point reports zero uncertainty.
  Check with `order=2` or the exact quadratic moments.
- Marginal intervals of several outputs do not cover them jointly at the
  same probability.
- Averaging readings of a steady input that never leave one code does not
  reduce the uncertainty; check `resolution_assessment` before quoting
  `s / sqrt(n)`.
- A saturated code is not the end value. Use the code probabilities, which
  give it the whole tail mass.
- Interpolated or resampled values are not new independent measurements;
  carry their covariance, including the shared calibration term.
- A pairwise-complete correlation matrix may not be positive semidefinite;
  check it before using it as a covariance.
- A `runtime_checkable` protocol checks only that the member names exist:
  an inverse law is called `log_likelihood(y, eta)` and a quantized chain
  `log_likelihood(codes, q)`, and both satisfy `ObservationLikelihood`.
  Read the concrete signature before passing one where the other was meant.
- A covariance with a shared source and no independent noise is singular:
  `solve` and `log_det` raise `ValueError`, `is_positive_definite` is false.
  Keep the singular model and work with `apply` or a projected form; do not
  add a nugget to make it invertible.
- A flicker (`1 / f`) model built from Gauss-Markov terms is accurate only
  inside its band: read `FlickerApproximation.max_relative_error()` (1.0068
  percent for the defaults on two decades, 10.7 percent with half a decade of
  margin), and keep the band well below `1 / (2 dt)` or the corners alias.
- `MeasurementChain.log_likelihood` raises for coloured or random-walk noise,
  dither and any stage between the noise and the quantizer: a product of bin
  probabilities would be wrong there. A stated accuracy `+/- a` is not a
  standard uncertainty; give `AccuracyStatement` a distribution and a
  provenance.
- A Markov-chain ARL is an approximation: report the number of cells, and
  check that it has converged (the one-sided CUSUM error falls roughly as
  `1 / N^2`; the two-sided chain has `N^2` states, so keep `N` small there and
  extrapolate). The value assumes independent standardized observations; an
  autocorrelated stream has a shorter in-control run length than the table.
- Rubin's rules pool the imputation uncertainty, not the bias of a wrong
  missingness assumption: MCAR, MAR and MNAR cannot be told apart from the
  data, and `m` of 3 to 5 gives a noisy `B`.
- Algorithm A's cutoff 1.5, consistency constant 1.134 and the score bands 2 and 3 are
  recalled from ISO 13528 and were not verified against the standard; a robust
  consensus is also not the true value, and `u_assigned = 1.25 s* / sqrt(p)` is the
  recalled attached uncertainty, not a measured one.
- Pooling all repeated pairs as independent narrows the bias interval of a method
  comparison (coverage 0.877 against 0.952 for the proper analysis in the test design); use
  `repeated_bland_altman`, whose limits describe a difference of two single readings.
  Alpha overstates reliability when errors are correlated (0.852 against 0.708).
- A Lomb-Scargle `power` is a squared amplitude and is not integrable as a
  density; and coherence estimated from few segments is biased upward (mean
  `1 / K` for independent noise), so report the number of segments with it.
- An Allan confidence interval depends on the assumed noise type and on an
  approximate degrees-of-freedom formula; identify the noise at the same
  averaging time, remove drift and outliers first, and treat the result as
  approximate.
- A NIS or NEES average inside its chi-square bounds does not prove a filter
  consistent, and the bounds assume independent statistics: the values of one
  run are serially dependent, so pool independent runs at a fixed step or pass
  an effective sample size. NEES needs the true state.
- `scaled_covariance` of `gls_fusion` multiplies the model covariance by
  `max(1, birge_ratio^2)`; it is a reported alternative, not a correction that
  makes an inconsistent model valid, and a leave-one-out flag is a decision at
  a stated threshold, not a proof that a sensor is faulty.
- A single-use inverse interval applied to many future indications gives no
  joint guarantee; in the seeded study of ADR-0150 only 61 % of calibrations
  kept a population coverage of 0.95 at five reference values, against 99 %
  for `multiple_use=(0.95, 0.05)`. State which one you report.
- A reference standard shared by several levels is not averaged away: it adds
  `a^2 u^2` to the intercept variance and to the inverse prediction in full.
  Fitting with independent reference variances understates the uncertainty.
- The joint expected information gain about `(theta, offset)` grows without
  bound with the number of readings because it credits the offset; use the
  physics-only gain (`nuisance_information_gain(...).physics_only`) to rank
  designs for the physical parameter.
- The efficiency of `budgeted_exchange_design` is against the unconstrained
  approximate optimum, so a value well below one can reflect the budget and
  the integer number of runs rather than a poor search.
- A campaign refuses an input and records the refusal, but it does not refuse a
  bad result: a failed held-out check, a plan confounded with time or an expired
  certificate under the default `"flag"` policy leaves the campaign running, so
  read the findings list of the report before using the numbers. In the lab the
  confounded campaign passes its single held-out check although its slope is
  biased; the order-level correlation flag is the evidence.
- A held-out run is not free to use for calibration: `reclassify` keeps its raw
  record but discards the fit, inferences and validation that depended on the
  old roles, and a validation needs runs that were never reclassified. A plan
  is "performed" only for runs that were ingested, so a plan issued and not
  ingested is reported as not performed.
- A thermocouple lag is a bias, not noise: fitting conductances with an
  unlagged model on a heater step moves the box-to-panel conductance by
  11 percent (first-order formula -0.245 W/K, simulated -0.219) and leaves
  intervals that never cover the truth. The Birge ratio (2.86 against 0.83)
  flags it; read it before quoting the conductance.
- A reference shared by all channels is one source: treated as independent
  readings it understates the spread of the panel conductance threefold
  (claimed 0.011 W/K, observed 0.035). In the other direction it cancels from
  every difference between channels, so the box-to-panel conductance barely
  depends on it.
- A white-noise model calibrated at the shortest Allan time predicts a drift
  that falls as `tau^(-1/2)` forever; the rate random walk turns it around
  (a factor 5.6 at 102 s, 28 in the angle after 600 s here). A filter built on
  the white-only model is overconfident (mean NEES 410 against an upper bound
  of 2.78).
- A scale error common to the three accelerometer axes cancels from pitch and
  roll (they are homogeneous of degree zero in the force); independent
  per-axis scale errors do not, so declare which one a calibration certificate
  gives.
- A Bayesian Type A standard uncertainty is not the GUM one: under the
  reference prior it is `sqrt((n - 1) / (n - 3))` times larger and does not
  exist for three readings or fewer (`None`, or `ValueError` from
  `bayesian_standard_uncertainty`). The 95 % interval is the same set in both
  evaluations, so do not both widen the interval and switch to the larger
  standard deviation. Name the evaluation in the report.
- EVSI and the optimal sample size belong to the stated prior, accept value,
  noise model, cost and search limit. `at_upper_bound` means a larger sample
  was not searched; `best_n = 0` means no sample pays under those
  assumptions, not that measurement is useless. A clearly negative EVSI raises
  `ArithmeticError` instead of being clipped.
- A shared offset is not averaged away in model discrimination either: two
  models that differ by a constant are separated by at most `delta^2 / (2
  tau^2)` nats however many readings are taken, and the best design with a
  large offset mixes points whose gaps cancel; check `discrimination_score`
  at the planned design, and do not read a divergence as a statement about
  the precision of either model's parameters.
- Passing double cancellation and independence on a finite table is evidence,
  not proof, of interval structure, and the number of violations that noise
  alone produces depends on the declared noise standard deviation:
  `assess_additivity` with a noise level that is too large passes every table;
  the Thomsen condition is vacuous on a table without ties.
- A fixture ID in a test name is not enough for a fixture with a trap: the
  test must exercise the trap (both York standard-error conventions, the raw
  negative variance component, the first-order gap of an inverse prediction,
  the normal rule at a Poisson background mean of 4, the non-PSD pairwise
  matrix). `tests/test_measurement_fixture_coverage.py` checks this by text.
- A benchmark error is measured against the oracle as stored. Oracle values
  stored with 7 to 10 digits cannot be matched better than half a unit of
  the last digit, so a relative error near 1e-8 for a seven-digit oracle is
  agreement, not a defect; the benchmark output carries that resolution next
  to each error. A Monte Carlo error is read against its MCSE, and the MCSE
  of a biased estimator (nested Monte Carlo EIG) does not include the bias.
- Orthogonal distance regression reports two standard-error conventions: with
  Pearson's data and York's weights the slope error is 0.0580 with the stated
  uncertainties taken as known and 0.0706 after scaling by `sqrt(S / (n - 2))`.
  Compare like with like; the two differ by 22 %.
- Calibrating several channels one by one against the same standards, each with
  its own copy of the reference uncertainty, drops the correlation between
  their coefficients: with a shared offset of 0.3 the two intercepts covary by
  about `a_1 a_2 u^2`, and the uncertainty of any quantity that combines the
  channels is wrong without it. Use `multichannel_line_fit` and
  `joint_inverse_prediction`.
- The interval of the gauge variance from `unbalanced_gauge_study` is
  optimistic: in a one-off simulation of an unbalanced 8 x 4 study, 200
  datasets, its coverage was 0.885 against 0.95 nominal, while the
  intervals of single components covered 0.95 to 0.97. A component at the
  boundary has no upper limit, and with few parts or operators the degrees of
  freedom are below 4.
- `western_electric_signals` applies rules as commonly stated, not as read
  from the handbook, and the false-alarm rate of several rules together is
  higher than that of the three-sigma rule alone; control limits estimated
  from the plotted data (Phase I) are themselves uncertain, which the charts do not
  propagate.
- A noninferiority bound inside the margin says the new method is not worse
  by more than `M`; the two-sided p-value of a zero difference answers another
  question, and the margin must be fixed before the data are seen.
- A futility boundary is not free: with a binding design the type I error is
  nominal only if the boundary is obeyed, and ignoring it gives 0.0280 for a
  nominal 0.025 in the five-look example. Decide before the study whether the
  boundary is binding, and keep the efficacy boundaries of a non-binding design
  if you may continue.
- The confidence sequence needs the mixing count, or the sample size it is
  tuned for, declared before the data and a known standard deviation; choosing
  it after looking at the data, or plugging in an estimated standard deviation,
  voids the time-uniform guarantee. The regression partial EVPI standard error
  comes from the bootstrap at a fixed degree and does not contain the bias of a
  degree that is too low; compare degrees (`press_by_degree`) before trusting a
  small value.
- A multitaper bandwidth is a trade, not a free gain: `NW = 4` gives the
  resolution `2 W fs`, features closer than that are merged, and the
  `2 K` degrees of freedom of the density are a label, not a result. Tapers
  beyond `2 NW - 1` have poor concentration and let outside power in.
- The chi-square interval of `deviation_interval` assumes the stated noise
  covariance (white frequency noise by default), Gaussian data and no drift,
  outliers or gaps. For flicker or random-walk noise the default degrees of
  freedom are too large; they are not the SP 1065 values and not Greenhall's.
- A smoother conditions on all the data: the smoothed variance of an early
  state is smaller than its filtered variance because later readings are used,
  so it must not be compared with real-time filter performance, and a
  mis-specified process model is smoothed into a confident wrong trajectory.
- A tipping-point `delta` is in the unit of the data and depends on the held
  fixed imputations; a tipping point far from zero does not show that the data
  are MAR. Redrawing imputations for each `delta` hides or fakes a crossing.
- Out-of-tolerance inspection entries are intervals, not exact values and not
  missing data; dropping them biases the fitted drift downward, and an entry
  with unknown sign (`|dev| > L`) must be assigned a side before fitting.
- A joint gain over `(theta, offset)` credits information about the offset
  and keeps growing with repeated readings; rank designs for the physical
  parameter with the physics-only objective (the default). The reported
  standard error of a nested or contrastive estimate omits the bias, so check
  it against the closed form or an inner-budget study.
- The goal-oriented and changeover searches are exchange searches, not
  proofs of optimality. Compare them with full enumeration on a small grid,
  and read `converged`; with a flat prior a design that is singular in the
  full parameter vector has infinite variance even if the goal is estimable,
  so give a weak proper prior to search such designs.
- A validation set drawn by random points from the runs used for calibration
  passes a record-level check but not `check_run_leakage`: points of one run
  share its conditions, so split by run or session.
- The Brook-Evans average run length of a CUSUM or EWMA assumes independent
  standardized observations; for AR(1) data with a lag-one correlation of 0.5
  the simulated run length is 38 % of it (44.7 against 117.59). Check the
  false-alarm rate on a held-out baseline with `false_alarm_study`.
- A heteroscedastic stage evaluates its standard deviation at the stage input,
  which is the noise-free value only when no noise stage comes before it. The
  adapter refuses heteroscedastic and mixture noise because their covariance
  depends on the parameters or is not Gaussian.
- `path_known=True` is an assertion, not a fix: the likelihood of a hysteretic
  sensor is conditional on the input path and the declared initial memory, and
  a noisy input before the hysteresis has no closed form at all.
- A pointwise 95 % band does not cover the whole curve 95 % of the time:
  two independent points give 0.9025 (factor 1.95996 against 2.23648 for a
  joint 95 %). Use the simultaneous factor when a statement is about the
  curve as a whole, and never read a flat grid profile as a proof of
  structural non-identifiability: the grid shows only the range it covers,
  and the Jacobian rank is the check.
- A robust fusion model is a declaration (`dof`, or `contamination` and
  `inflation`), not something the data prove, and a passed rank test of
  simulation-based calibration validates the sampler against the stated prior
  and simulator only; a failed one names the direction (`overconfident`,
  `underconfident`, `posterior_too_low`, `posterior_too_high`) but not the
  cause. The predictive t law of a linear output holds only when the inputs
  share one variance parameter; with separate variances the output is not a
  t law and its variance may not exist.
- A deconvolution estimate with a small `covariance` is not an estimate with a
  small error: the covariance is the sampling part only. The regularization
  bias `(R - I) x` is separate, and `bias_estimate` (computed from the estimate
  itself) understates it; use `bias_at` with a hypothetical truth, or compare
  `trace R` with the number of samples to see how much was smoothed away. The
  discrepancy principle oversmooths a well-conditioned sensor.
- The filter and the dynamic-calibration covariances are first order. The IIR
  or FIR coefficient term omits the signal-by-coefficient product, and the
  calibration covariance `(J'J)^-1` holds near the solution only: a start far
  from the truth can end in a local minimum with a plausible covariance, so
  check `converged` and refit from a second start.
- A model that omits the accelerometer mass fits the frequencies as well as the
  correct one (two parameters, two frequencies) and returns a confident,
  biased stiffness; the first-order bias is `S^-1 d lambda` with
  `d lambda_j = -lambda_j sum_i phi_ij^2 m_i`. Check it with a held-out
  condition that changes the mass, not with the fit residual.
- Frequencies alone cannot separate the two solutions of a symmetric structure
  (`theta_1 <-> theta_3`); a local fit started at the mirror image of data with
  shapes slides to the true branch, so judge the branches by the log posterior
  at both images, not by two optimizer runs.
- The H1 variance `S_nn / (K S_ff)` holds for the realized force spectrum;
  averaged over force realizations the factor is `1 / (K - 1)`, which is 33 %
  larger for four segments.
- A benchmark row that reproduces its stored oracle says nothing about a
  tool that was never run next to it: the matrix keeps its "external
  reference" column open for the rows whose references need R, PyDynamic or
  Consensus Builder, and a quick run (five seeds) is a consistency check of
  the harness, not coverage evidence.
- The structural and the functional errors-in-variables fits give the same
  slope but not the same error variance: the functional maximum-likelihood
  estimate is exactly half of the structural one (0.01527 against 0.03055 on the
  Deming data). Compare variances only inside one model.
- A flat improper prior on the unknown reference value gives no posterior (its
  tail decays like `1 / x0`), so `bayesian_inverse_prediction` needs a proper
  prior that you declare, and the result carries it. Likewise the posterior of
  the dark standard deviation depends on the declared bound `tau_max`; check
  `edge_density_ratio` and `dark_uncertainty_prior_sensitivity` before quoting
  it. Maximum-likelihood dark variances are biased low in small samples; prefer
  `method="reml"`.
- A percentile parametric bootstrap interval for a variance component is not
  a 95 % interval: in 300 simulated 5 x 3 x 2 studies it covered the gauge
  variance in 82 % of runs, against 96 % for the modified large-sample
  interval. Read the method name next to the interval.
- Re-estimating the control limits from the data being monitored absorbs the
  shift into the limits; Phase II uses the Phase I limits unchanged, and a
  Phase I chart with points beyond its limits is refused until they are dealt
  with.
- An e-process stopped at `E_n >= 1/alpha` is valid only for the mixing count
  `m` and the known `sigma` declared before the data; choosing `m` after
  looking, or plugging in an estimated `sigma`, voids the guarantee.
- Monte Carlo assurance with a heavy-tailed design prior differs from the
  normal closed form with the same location and scale; report the prior family
  next to the number, and the standard error with it.
- A two-sided p-value above `alpha` is not equivalence: `interpretation_from_equivalence` stores it with a warning, and the decision comes from the `1 - 2 alpha` interval against the margins. A failed noninferiority test is `inconclusive`, never "inferior".
- `validated` is not a free label. Without a clean run-level leakage report the record accepts only `none` or `calibrated`, and a record whose objective is post hoc or an exploratory endpoint must carry the exploratory status.
- The standard error of a regression partial EVPI or EVSI is the bootstrap
  error with the basis fixed. It does not contain the bias of a basis that
  cannot represent the net benefit: with `interactions=False` or a degree that
  is too low a product of inputs is missed by more than the printed error, so
  compare degrees (`press_by_degree`) and, when a closed form exists, check
  against it. A regression EVSI is the value of the summary, not of the data.
- A recommended interval from a fit rests on the asymptotic covariance of a
  maximum-likelihood fit, which is unreliable for a short history, and the
  predictive deviation includes the scatter of an as-found reading. When the
  mean deviation is still inside the tolerance the plug-in risk is lower than
  the risk with the parameter uncertainty; compare both before shortening or
  extending an interval, and read `warnings` for a drift rate within one
  standard error of zero.
- The mean of `n` pixels does not have `u / sqrt(n)` once the errors share a calibration or a structure: the independent-pixel value 0.209 K above is an effective sample of 6 pixels, not 20, and the shortfall grows with the grid because the common term is a floor. Propagate the full covariance, and check the answer by the coverage of its interval over simulated realizations, not by the agreement of two propagations that use the same covariance.
- Filled and resampled pixels are not new measurements: they are linear combinations of native pixels with covariance `P Sigma P^T`, and they pass the common error through unchanged. Counting them as independent understates the uncertainty (0.199 K against 0.389 K for the half-pixel resampled mean). Saturation and masks remove pixels for a reason that depends on the value, so the valid-pixel mean is shifted (-0.228 K here); the covariance does not account for that shift.
- `T / tau` is not derived from the number of data: SP 1065 says only "the
  length of the data record", so pass the ratio in the sense you use and state
  it; `N tau0 / tau` and `(N - 1) tau0 / tau` differ by one in the ratio.
- The total-variance and modified-total-variance formulae are linear in
  `T / tau` and become non-positive for short records; the function raises
  instead of clipping. Use the Table 7 and Table 8 rules only for the noise type
  you identified, and note that the Hadamard and modified Allan rules are not
  available here.
- A UTC conversion is only as good as the table you pass: `valid_until` is
  your assertion that no leap second is missing before it, and a reading inside
  an inserted second is refused rather than mapped to a neighbour. The 19 s and
  32.184 s defaults are parameters that were not re-read from a source here.
- Adding two `FramedVector` values adds their covariances, which is right only
  for independent errors; vectors that share a source need a joint covariance.
  Equal frame labels are a declaration, not a check that the axes agree.
- A benchmark case named `...-negative` is meant to miss its oracle: its large
  error shows that the trap is visible, and it must not be read as a
  regression or averaged with the cases beside it. Conversely, a quick-mode
  share of "within 1.96 MCSE" for a laboratory case rests on a handful of
  pairs (3 to 21 in the recorded run); read the MCSE column and the seed count
  before reading the share.
- A split derived for a nuisance shared by every reading and independent of the
  quantity does not carry over to a nuisance that also changes the sensitivity
  of the readings to the quantity, or to calibration readings whose error is
  shared with the readings: the effective variance changes. Use the stacked
  covariance for such a design.
- Full observability rank of the lagged system is not identifiability in
  practice: read the eigenvalues of the information and the profile
  likelihood on the grid of physically plausible values; a profile that rises
  without crossing the threshold inside the grid is a practical, not a
  structural, problem.
- The design gain is the Laplace information only when the response is affine
  in the parameters; for a nonlinear chain it is local at the point of
  linearization and the posterior covariance depends on the data.
- Without the log-determinant term a noise standard deviation among the
  parameters is not identified; a Bayesian interval has its nominal coverage
  averaged over the prior, not at every fixed truth.
- An integral or an average of a measured curve taken with a diagonal
  covariance assumes independent samples; with a shared reference (FX-02-SHARED-REF,
  `[[5, 4], [4, 5]]`) the two-point integral variance is 18, not 10.
- The parabolic peak uncertainty is first order and conditional on the
  selected sample; with noise comparable to the spacing between neighbouring
  samples, check it with `peak_monte_carlo` (it reports how often the
  maximum moves) and never read a refused interpolation (tie, boundary,
  non-concave) as a peak time.
- Theo1 at an averaging factor `m` belongs to `tau = 0.75 m tau0`, not `m tau0`;
  comparing it with an Allan value at `m tau0` mixes two averaging times. It
  is biased for every noise type except white FM; the bias factor needs the
  noise type and, like the degrees of freedom, is an empirical fit with
  two-decimal constants.
- An ARX fit with an input that does not excite the model is refused; do not
  work around it by lowering the rank tolerance. A good residual does not show
  that the equation error is white: with coloured disturbance the ARX
  parameters are biased and the printed intervals undercover.
- A passed per-component SBC does not validate the joint posterior: removing
  the posterior correlation leaves every marginal rank uniform. Add a joint
  test quantity (the joint log density) to the family, and read the family
  size in the result because the Bonferroni level is `alpha / m`.
- Power-scaling derivatives and importance weights from autocorrelated chain
  output have standard errors that are too small, and importance weights at a
  power far from 1 collapse (check `ess`); thin or use independent draws.
- A Bayesian posterior of the calibration line is not a posterior of an
  inverted reference value: `infer_bayesian` stores coefficients and noise
  variance, while `infer` still inverts the fitted line for a new indication.
- The design ranking is conditional on one plug-in noise variance and scores one
  more run at a time; a gain that is small is a result, and a candidate the
  budget cannot pay for turns the recommendation into "stop", not an error.
- Do not present the paper's orders as predictions of a measured number: the
  theorems bound the mean squared error up to constants and require
  assumptions that the logarithm of the gain does not meet.
- A measured slope or ranking probability belongs to the budgets, seed and
  designs that produced it. Do not quote the slope of the nested bias as a rate,
  and note that at a large inner size the bias can fall below its own standard
  error, which flattens the fit.
- A Toeplitz sequence with a positive first entry can still define an indefinite
  matrix; `solve` and `log_det` raise instead of repairing it. The Hutchinson
  standard error covers probe sampling only and says nothing about whether the
  chosen structure fits the true covariance.
- Treating a Bayesian assurance as the power at the design mean: with a spread design prior the assurance differs from it (for `s_d = 0.5` against `0` at `n = 30` by more than 0.05); report both priors.
- Assuming the assurance curve is monotone in `n`: under an informative analysis prior at odds with the design prior it falls, and the unknown-variance width probability falls for two to six readings. Use the scan flags `monotone` and `stays_above` instead of a bisection on `n`.
- A confidence sequence is wider than the fixed-sample interval at the same
  `n`, because it pays for being valid at every `n`. The fixed-time functions
  (`horizon = n`) are valid at that `n` only; do not read their earlier
  intervals or continue past `n`.
- The betting set is computed on a grid. A coarse `grid_size` only widens the
  interval (by at most `2/grid_size`) and never breaks coverage, but it can
  hide the fact that the sequence is narrower than the grid; raise it when
  the interval is of the order of `1/grid_size`. The t e-process is an
  e-process for the filtration of readings divided by the first reading, not
  for the filtration of the readings; it needs a first reading different from
  the null mean.
- `multivariate_wald_d1` uses the large-sample `nu_1` of equation (5.4). For
  the book's own `nhanes2` example (`k = 2`, `m = 10`, `r_1 = 0.63`) that is
  85.4 degrees of freedom, whereas the `mice` output prints 14.4; Reiter's
  small-sample degrees of freedom (`measurement.inference.imputation_lr`) give 11.84
  for the same inputs, so neither formula reproduces the printed value. Use
  the small-sample degrees of freedom when the sample is small.
- `pool_chi_square_d2` can return a negative statistic (then `p = 1`) and is
  optimistic for large samples with fractions of missing information above
  0.3; prefer `multivariate_wald_d1` whenever the covariance matrices are
  available.
- The degrees of freedom belong to one noise type, one variance and one
  estimator: `alpha`, `d`, `modified` and `overlapped` all change them, and the
  overlapped Allan edf from this algorithm is not the SP 1065 Table 5 value
  (170.0 against 186.4 for white FM at `m = 8`, `N = 1025`). Choose the noise
  type from the data before reading the interval.
- `n_phase` is the number of phase data `N`, not of frequency values, and must be
  at least `L = m / F + m d`; a modified variance needs `m + m d` points, an
  unmodified one `1 + m d`. The nonoverlapped estimator has far fewer summands
  (`M = 1 + floor((N - L) / m)`), hence smaller degrees of freedom.
- A noninferiority p-value or interval depends on the direction (higher or
  lower is better) and on the sign convention of the null difference: the
  Farrington-Manning note takes `p_1 - p_2 = s_0` with a negative `s_0` for
  "higher is better", other texts reverse the sign. The functions take a
  positive margin and a direction, never a signed null.
- A meta-regression coefficient is read together with the estimator of
  `tau^2` that produced it, and the Knapp-Hartung `t` and `F` tests give
  larger p-values than the `z` and chi-square tests; with 13 studies a
  moderator tested without the adjustment can look significant when it is
  not. A printed result from another program may differ in the last digits
  because it stopped the `tau^2` iteration earlier.
- Kenward-Roger needs a REML fit with all variance components in the interior:
  an ML fit or a fit with a variance estimated at zero raises `ValueError`
  rather than returning a pseudo-inverse result. Refit with fewer random
  effects or use the Satterthwaite t test.
- `lambda F`, not `F`, is referred to `F(d, m)`; `p_value` already does this.
  For a single contrast the scaling is typically 1 and the test equals the
  t test with Kenward-Roger standard error `sqrt(L Phi_A L')` and `m`
  degrees of freedom.
- A certificate file is untrusted input: `read_dcc` refuses any DOCTYPE or entity declaration and a size above 8 MiB, keeps the unit as text (no conversion, no dimension check) and reports the quantities without an `si:real` as skipped, so a count of skipped quantities that is not zero means part of the certificate was not read. `write_dcc` output has no administrative data and is not a certificate.
- The staircase rule needs factors the guide does not give, and the guide warns against taking an interval to extremes; the factors and the bounds are required arguments. The uncertainty of the calibration is not used in the comparison with the error limit.
- The shipped leap-second table expires on 2027-06-28 and the library refuses
  later dates; replace the data when a newer list is published, and do not
  read a refusal near the expiry as a bug.
- A quaternion `q` and `-q` are the same rotation, and `rotation_to_quaternion`
  returns the one with a non-negative scalar part; compare rotations by
  their matrices, not by their components. Z-Y-X Euler angles are undefined at
  a pitch of +-90 degrees and the library raises there.
- The delta-method standard error is asymptotic: at `n = 20` with a known
  ratio the Wald interval covered 0.935 of 3000 data sets (nominal 0.95,
  standard error 0.0045). Report the bootstrap or the posterior interval at
  small `n`, and do not read a coverage below the nominal level as the
  Monte Carlo error before comparing it with `mcse`.
- A credible interval from `bayesian_eiv_line` depends on `EivPrior` and its
  frequentist coverage is only checked at the truths that were simulated;
  quote the prior with the interval (`EivPrior.describe`) and the effective
  sample size of the chain, and do not describe the interval as a confidence
  interval.
- A Williams design balances first-order carryover only, and the effects are
  reported centred (sum zero); with an odd number of treatments one square is
  not balanced, so use both (`2 t` sequences).
- A direct-effect difference is less precise once carryover is in the model
  (variance factor 0.55 for four treatments); a saturated design (a single
  3 x 3 square) has no residual degrees of freedom and `sigma2` is `None`.
- Reading an ARMAX fit as proof of a causal structure: a converged extended
  least-squares iteration with a minimum-phase `C` only says that the linear
  model with white innovations fits; the covariance is asymptotic and the
  Student-t interval a finite-sample convention. Noise-free data are refused
  for `nc > 0` because the innovations are then not identifiable.
- Fitting an output-error model to a record that does not start at rest: the
  simulation starts from zero state and the start-up transient biases the
  estimate unless `discard` leaves it out. A first-order frequency-response
  uncertainty is also only as good as the linearization: it is exact for small
  coefficient errors and degrades near the unit circle.
- `student_t_fusion` with one block, or with all blocks agreeing, returns the
  generalized-least-squares estimate: one weight scales a whole block, so it
  cannot flag a single outlying reading inside a correlated block. Give each
  independent unit its own block (`independent_blocks` for laboratories).
- The estimated degrees of freedom of a few blocks are unstable; check
  `converged` and `gaussian_limit`, and compare the likelihood at a few fixed
  `dof` with `student_t_log_likelihood` before reporting a tail index.
  Near-Gaussian data make the iteration creep and stop at the iteration limit.
- `unscented_rts_smoother` takes maps of the state only and refuses an
  indefinite covariance instead of repairing it; with `alpha < 1` the zeroth
  covariance weight is negative and the refusal can occur.
- The global producer's risk is the probability that an item is rejected
  and conforms, not the share of rejected items that conform. In the
  ball-bearing example of JCGM 106 clause 9.5.4 the text reads
  `R_P = 7.5 %` as "75 of every 1000 bearings that fail inspection would
  conform"; the correct reading is 75 of every 1000 bearings produced, and
  about 646 of every 1000 rejected bearings conform (0.07549 / 0.11687).
- Expression (24) of JCGM 106 integrates only the rejection above `A`, while
  the stated acceptance interval `0 <= Ym <= A` also rejects negative
  measured values (the consumer's risk, expression (23), does keep the lower
  limit). With the interval as stated the producer's risk at `r = 0.6563` is
  0.0894, not 0.0755.
- A shared error correlation leaves the risk of each item unchanged and
  still changes the joint probability that both conform and the risks of a
  lot decision; multiplying single-item probabilities understates the joint
  conformance when the posterior correlation is positive.
- The standard deviation `a + b |mu|` is a function of the noise-free level, not
  of the quantized reading, and a quantizer with noise of a fraction of a step
  still has a bias (0.116 steps at level 2.2 above): the law shows it, an
  average of readings does not remove it.
- `KnownPathPlayStage` is an assertion that the quantities are the actual path
  from the declared initial memory, and the adapter does not check that the
  half-width is fixed; a half-width that depends on the parameters makes the
  latent map non-smooth. The standardized hold-out errors of one run are
  correlated, so judge the run by its Mahalanobis statistic.
- A defining word of even length survives every fold-over on all letters: the
  sonoluminescent fraction has seven words of length four, so folding over all
  seven factors repeats the same 16 runs. Fold on a subset of the letters, and
  read `FoldoverAliasing.surviving_words` and `removed_words` before spending
  runs.
- `interblock_analysis` without supplied variances estimates the weights, and
  `combined_variance` then ignores that estimation; with `b = v` there are no
  degrees of freedom for the block-total variance and the call is refused, and
  an estimated block-total variance below the within-block one is raised to it
  (`truncated`), which turns the combination into the complete-block value
  `2 sigma^2 / r`.
- The two parameter rules answer different questions: in the example the discrepancy principle gives `lambda = 2.25` and a mean squared error 2.82 for the known boxcar, generalized cross-validation gives `lambda = 0.321` and 36.98. A square, well-conditioned operator can have its cross-validation minimum below the smallest singular value; the routine then flags `gcv_minimum_at_grid_boundary` and the parameter should not be trusted.
- The first-order operator covariance holds the regularization parameter fixed and uses the measured data in the Jacobian; it does not include the bias, a model error beyond `U`, or a correlation between the coefficient estimate and this record. The Wiener identity with Tikhonov needs the circulant matrix and symmetric spectra; the causal zero-boundary matrix gives a different estimate near the ends of the record.
- Wald's approximate operating characteristic and average sample number
  ignore the overshoot of the limits: for the printed binomial example the
  approximate sample number at `p2` is 16.4 against an exact 22.4 for the test
  truncated at 156. Use `binomial_sequential_exact` or `normal_sequential_exact`
  when the sample size drives a cost.
- The nominal `alpha` and `beta` are not the error rates of the truncated test
  that decides the undecided paths by the midline; read the exact rates
  (0.0220557 and 0.0996376 in the printed example) from the exact functions
  and report the share still undecided at truncation.
- A cubature smoother is only third-order exact: a strongly skewed or
  heavy-tailed filtering density, or a map with large fourth-order terms, is
  poorly summarised by the `2n` points, and the unscented smoother with a
  centre point is not the same method unless `alpha = 1`, `beta = 0`,
  `kappa = 0`.
- Thinning by effective sample size leaves some autocorrelation and the
  effective sample size is itself an estimate from a short chain: a step
  above `max_stride` is refused, and a thinned rank histogram that still
  fails is evidence against the sampler, not a reason to thin harder
  without looking at the chain.
- Per-reading Student-t weights through a Cholesky factor act on decorrelated
  residuals. A single bad reading in a correlated block also lowers the
  weights of the later whitened components, and reordering the readings
  changes the model; with a diagonal covariance the weights are per reading.
- The six estimators of `tau^2` answer the same question differently (0.280 to
  0.346 on the BCG trials); name the estimator next to the number, and do not
  read a truncated zero of HE, DL or PM as "no heterogeneity" (the estimate is
  on the boundary, `I^2` is then 0 and the interval still extends upward).
- The likelihood-ratio test of a dark variance is not a chi-square test on one
  degree of freedom: its reference law has half of its mass at zero, so the
  ordinary p-value is twice too large. The boundary law is asymptotic; below
  ten results, and for the ordinary (unrestricted) statistic below a few
  hundred, the true size is visibly below the nominal one.
- Do not use the prediction formula of a bulletin to rebuild its predicted
  rows: the bulletin says it will not reproduce them (here 0.012 to 0.035 s
  off), and the conversion of a date to Besselian years is not printed, so the
  last digit of `bulletin_a_ut1_minus_utc` depends on a convention.
- `UT1 - UTC` jumps by one second at a leap second; `Ut1UtcTable` refuses to
  interpolate between the two days around one and at 23:59:60 rather than
  joining the two sides, so a reading on a leap-second day needs a row at its
  own midnight.
- Reiter's expression needs `k (m - 1) > 4` and a complete-data size that is
  large enough for the relative increase (`c_2 > 0`); `reiter_df` refuses
  otherwise, and in a small-sample simulation about 1 % of the replicates
  were refused. Do not expect it to reproduce the `df2 = 14.4` printed in the
  book's `D1()` example: for the printed inputs it gives 11.84.
- `likelihood_ratio_d3` can return a negative `D_3` (then `p = 1`) and a huge
  `r_3`; both come with a warning and mean the statistic should not be trusted
  (`D_1` is the better option below `n = 200`). It re-evaluates the supplied
  log-likelihoods at the pooled estimates, so those must be the full
  log-likelihoods of the completed data, constants included only if they are
  the same for the full and restricted model.
- Reading a passed workflow as a measurement: the data of laboratories 2 to 5
  are closed-form model values, the report says "Synthetic run", and the
  workflow wraps the library kernels, not the replicated simulations of the
  example scripts.
- Comparing fingerprints across machines: the fingerprint hashes every stored
  number, so two platforms whose libm differs in the last place can disagree,
  and a record from one is refused by the other; compare records produced on
  one platform, and use the stage results (not the hash) across platforms.
- Treating observations that share a reference as independent: the diagonal
  likelihood overstates the information (for the test graph the shared source
  changes the log-likelihood by more than 0.1); keep the graph covariance, and
  expect a refusal when the graph has fewer independent latent instances than
  observations.
- Registering a corrected formula under an old identifier: the registry
  refuses it; register a new version, because a stored record names
  `name@version` and must keep its meaning.
- The same standard deviation does not mean the same risk. At `u = 0.25` a
  Student-t error with 5 degrees of freedom has a smaller consumer's risk
  (0.00731) than the normal error (0.00801) for the tolerance `[8, 12]` and a
  rectangular error a larger one (0.00883); a guard band wider than the
  rectangular half-width `u sqrt(3)` removes the consumer's risk entirely, a
  normal-theory guard band of the same width does not. State the error law
  with the standard uncertainty.
- The one-step look-ahead rule is not an optimal stopping rule. With cost
  0.02 per reading and four readings allowed it costs 0.0122 more than
  backward induction; where one noisy reading never pays but several do it
  never reads at all. The expected cost of the vector retest policy is a
  tensor quadrature over a decision surface with kinks: check it at a second
  `order` (the option value moves by about 1e-3 between orders 8 and 16 for
  two components), and treat the retest probabilities, which integrate an
  indicator, as the roughest outputs.
- A natural interval extension is only as tight as the expression is free of
  repeated inputs: `x - x * x` on `[0, 1]` is `[-1, 1]`, not `[0, 0.25]`.
  Rewrite the function with each input once, or use `refine_range`, and read
  `converged` before quoting the result. `monotone_range` trusts the
  directions you give it.
- A p-box built with `pbox_envelope` is exact only for the laws in the list;
  a parameter that varies over an interval needs a family fine enough for the
  purpose. Independence bounds are valid only when the inputs are independent;
  when they may be dependent use `frechet_cdf_bounds`, whose bounds are much
  wider (a sum of two uniform variables on `[0, 1]` at `s = 1` is `[0, 1]`
  against `[0.49, 0.53]` for independence with 50 cells).
- `HS` and `HSk` weight by `1 / v_i` alone and are biased for small `tau^2`
  (0.2284 and 0.2492 against 0.3181 for `EB` on the BCG trials); `EB` is not
  a new estimator but the Paule-Mandel root, so reporting both as separate
  evidence double counts.
- The profile-likelihood interval of `tau^2` is not symmetric and its lower
  limit is exactly zero whenever the boundary ratio is below the cut; with ML and 13 studies it covers
  about 93 % at a nominal 95 %, and a true value of zero is covered more often
  than nominal because the cut ignores the boundary mixture.
- A credible interval is not a confidence interval: the shares above are the
  prior-averaged ones, and at a fixed truth the interval for a between
  variance from few levels falls short of nominal; set the prior in the units
  of the readings and report it.
- Resampling single readings treats within-part readings as independent
  units; the intervals of the part variance and of the ratios then reflect
  only the repeatability and cover far too rarely (0.0833 against 0.8833 for
  parts). The part bootstrap fixes the operators; do not read it as an
  interval for operator-to-operator variability.
- Limits estimated from a few reference samples lengthen or shorten the
  average run length and spread the conditional run length widely; an average
  run length with `finite_expectation == False` is not an average at all.
- The naive test of a whole-plot factor refers the contrast to the residual
  degrees of freedom `n - cells`, as if every observation were independent.
  With a positive whole-plot variance it rejects too often (14 of 120 against
  the nominal 5 % in the simulation above); read `denominator_df` of the
  Kenward-Roger test, which reflects the number of whole plots. The test does
  not exist when the REML whole-plot variance is zero, and `analyze_split_plot_kr`
  then raises instead of returning the naive one.
- A crossover design balanced for first-order carryover says nothing about the
  second order. A Williams design of four treatments has as many runs as
  parameters in the second-order model (residual df 0, no variance estimate),
  and a cyclic Latin square cannot separate the effects at all (refused). Count
  the pairs at lag 2 with `lag_balance` and check `df` before reading the
  carryover estimates; an extra-period design has treatments following
  themselves, so only the off-diagonal of the lag-1 counts is balanced.
- A shared reference value looks like extra spread but is not: it moves the
  intercept or the consensus value together and enters only their variance.
  Reading it as dark uncertainty inflates `tau^2` for nothing, and repeating
  the same reference does not reduce it.
- Unknown error variances need replicates. With one reading per point only the
  prior speaks about `vx` and `vz`, so the posterior of the slope then depends
  on the prior; the function refuses unless some point has two readings of each
  quantity, and a stated variance is kept with a concentrated prior.
- An exponential-approach fit needs readings on both sides of the time
  constant: a history that is still straight (`k t` small) or already flat
  (`k t` large) makes `J' J` singular and is refused, and a fit that
  converged on a nearly flat history has an enormous variance of `k`. Read
  `fit.covariance` and the interval width, not only `converged`.
- Weibull records are taken as exact check times, and an event is the
  as-found check that revealed the crossing; the crossing itself is earlier,
  so the fitted scale and the interval are too long, and dropping the
  censored records shortens them (2.15 against 1.46 on the test data). The
  lower confidence limit of the interval is an asymptotic Wald limit and
  covered 0.922 of 500 seeded sets of 250 records at the nominal 0.95.
  `cost_optimal_interval` returns `finite_minimum = False` when a
  calibration costs more than `c_oot` times the mean time to
  out-of-tolerance; do not read the policy maximum it returns then as an
  optimum.
- The without-replacement sequence does not collapse to a point at `t = N`:
  its width is at most `1 / N` plus the grid cells (checked over all orders of
  a five-point population). A candidate mean that the data contradict gets
  infinite capital, and when no grid point passes the code reports the cell
  around the smallest capital, so read a very narrow late interval together
  with its grid size.
- The aGRAPA and GRAPA sets need not be intervals (Appendix E.4 of the paper);
  the code reports the hull of the passing grid points widened by one cell, so
  the stated width is conservative. Bets truncated at `c < 1` are used here
  where the paper allows `c <= 1`, and the without-replacement forms of both
  bets are formed here from Remark 4, not printed in the paper.
- An unreplicated design has no pure error: the residual of a reduced model
  is pure error plus lack of fit, and dividing it into a lack-of-fit F
  statistic gives a test of nothing. Replicate settings first (centre runs
  are the cheapest), and read the degrees of freedom `n - s` before the mean
  square.
- The peak-memory column is a Python-allocation peak of one extra call, not
  the resident size of the process, and the values of small rows are
  dominated by the fixture file that every case reads; compare rows by order
  of magnitude, not by the last digit.
- Treating the 30-term `nutation_in_longitude_arcsec` as the full IAU 2000A
  series: terms 31 to 1365 are not included and the circular states no
  truncation error. When millisecond-of-arc accuracy matters, compute `Delta
  psi` from the full series elsewhere and pass it as `dpsi_arcsec`.
- Adding `240 lambda` seconds to GAST with the geodetic longitude: LAST needs
  the longitude corrected for polar motion (eq. 2.16), which `sidereal_times`
  applies and `local_sidereal_time` does not (it uses the longitude it is
  given). The formula is first order and is refused at the poles.
- The weight of `tv_reconstruction` multiplies an unsquared penalty and the
  data are used as given: a noise standard deviation other than one means
  scaling the rows of `y` and `H` first, and the same `lambda` then means
  something else. Total variation also shrinks every segment by about
  `lambda / L` (length `L`), so a short plateau loses most of its height; read
  the levels with that bias in mind and never compare them with a Tikhonov
  estimate at "the same" weight, because the two weights are not on one scale.
- Order criteria are only comparable on one set of residuals, and AIC and FPE
  keep a positive chance (about 16 % per extra coefficient) of choosing an
  order that is too large however long the record. A selected order is a
  candidate model, not a verdict: check the residuals of the chosen fit, and
  read `failures` before concluding that a missing order was worse.
- The initial sequence estimators are overestimates, and the positive one is the
  largest: on short chains the effective size is underestimated and the thinning
  step is on the safe side, but a chain that is not reversible
  has no guarantee. A thinning step computed from
  64 draws can be about half of the one computed from a longer run of the same
  chain, because the sum is cut early.
- The fifth-degree rule has negative weights for dimension five and above, so a
  covariance assembled from it can be indefinite and the filter refuses it; it is
  exact for more polynomials than the third-degree rule, not necessarily closer
  on a given nonlinear model.
- In the three-level model the two variance components trade off when few
  studies have more than one estimate: the fit may put all heterogeneity into
  one component and zero into the other (the example above), and with one
  estimate per study only `tau_w^2 + tau_b^2` is identified and the fit is
  refused. Report the pair, not one component, and compare with `fix_within2`.
- Wald intervals of the pooled mean with estimated variance components cover
  less than the nominal level with few studies (0.883 over 60 replications at
  12 studies; 0.83 and 0.75 over 12 multivariate replications at 8 studies);
  the multivariate ML and REML fits are local maxima from three starts, and the
  moment estimate is truncated to a semidefinite matrix.
- `unknown_variance_stopping` integrates the Student-t predictive numerically
  at every stage, so its work grows like `(panels * order)^horizon` and its value
  carries an algebraic quadrature error (3.7e-4 at the default 8 by 12 nodes for
  one reading); raise `panels` and `order` for a tighter value, and do not use a
  horizon above three. The prior is the conjugate one in which the variance of the
  measurand scales with the noise variance, not an independent prior on both.
- `SkewNormalError(sd, shape)` has mean zero by construction, so a skewed error
  with a bias needs the bias modelled separately; with a positive shape a reading
  just below an upper limit is less conforming than a normal error of the same
  standard deviation suggests. For a reading far on the side where the error
  density is negligible the specific risk is refused or loses relative accuracy.
- A destructive study reports `sigma_w^2`, not a repeatability: dividing it by
  the total variance gives an upper bound on the gauge share, not an estimate,
  and no number of batches or parts per batch changes that; add a repeated
  study of a stable reference or state the bound.
- Treating correlated laboratories as independent understates the uncertainty
  of the consensus (stated 0.69 of the true value in the simulated case, so a
  nominal 95 % interval covers about 82 %); modelling the correlation needs the
  group structure and `rho` stated from knowledge of the traceability chain,
  because the data of a few laboratories cannot estimate them.
- A ratio of root-mean-square errors between quasi-Monte Carlo and plain Monte
  Carlo is a measurement for the integrand, dimension, budget and seed used; it
  is not a rate and need not hold for another integrand. Compare estimators at equal evaluation counts.
- A control coefficient fitted on the same draws makes the estimate slightly
  biased and its standard error slightly small, and a small effective sample
  size of an importance sampler means degenerate weights: read
  `effective_sample_size` before the estimate, and use the plain form when
  unbiasedness matters more than variance.
- A crossover model with first-order carryover does not give the same estimates
  with random and with fixed subject effects, not even in a Williams design: the
  subject mean of the carryover columns depends on the last treatment of the
  sequence, so the subjects carry information on carryover. The equality of
  `analyze_crossover_random_subjects` and the fixed-subject least squares holds
  when `subject_mean_spread` is zero (a design without carryover in which every
  subject receives every treatment equally often); read `subject_balanced`
  before treating the two as interchangeable.
- A Graeco-Latin square of order 10 or 14 is refused by the direct product, not
  because the order was shown to have none (for order 6 none exists); the
  direct product needs an orthogonal pair for every prime-power factor and the
  factor 2 has none. Order 10 is found by the search of section 180; order 14
  was not found within its budget. The coefficient map of
  `fit_scheffe_bounded` maps coefficients only: the standard errors of the fit
  in pseudo-components are not those of the original coefficients.
- **A sign of the correlation is not quadrant dependence.** The tighter
  bounds of `dependence="pqd"` and `"nqd"` assume `P(X <= t, Y <= u)` is at
  least (at most) `F(t) G(u)` everywhere. A positive Spearman coefficient
  does not imply it (the tests hold a three-atom table with coefficient 0.125
  that fails the condition), and the opposite sign (negative for a
  product, positive for a quotient) gives no gain: the dependence-free bounds
  come back.
- **The function is the caller's claim.** `pbox_monotone` and
  `dependency_bounds` check only the grid of cell ends and refuse a reversed
  cell image; a function that is not monotone between the ends, or the wrong
  `directions`, can still give invalid bounds. The cell ends must be finite, so
  clip an unbounded law (for example with `pbox_from_quantile_bounds`) before
  dividing, and a divisor must stay above zero.
- A check at which an instrument was found out of tolerance bounds the
  crossing time from above only; fitting the check time as an exact event time
  makes the Weibull scale too long (on 400 simulated instruments checked every
  0.5 units: 2.25 against 2.02 for the interval fit, true value 2). Use
  `interval_record_from_checks` and `fit_interval_weibull`.
- The stay probability of the Brownian model is the probability of no exit at
  any time, which is lower than the probability of being inside at one time,
  and it assumes errors read without noise: a reading with noise inflates the
  fitted diffusion and shortens the interval.
- The run length under autocorrelation is a property of the grid as well as of
  the chart: raise `n_states` and `n_z` until `ewma_arl_ar1` and
  `cusum_arl_ar1` stop changing, especially for a negative `phi` with wide
  limits (EWMA `lambda = 0.2`, `L = 2`, `phi = -0.5` is 504 on the
  (12, 10) grid and 522 on (18, 16)) and for `|phi|` near one.
- A chart of prediction errors keeps the in-control run length of independent
  data, but it hides part of a persistent shift when `phi > 0`: the shift seen
  after the first changed reading is `delta (1 - phi) / sqrt(1 - phi^2)`, so
  the residual chart can be much slower than the chart of the readings.
- A variance function fitted from repeated readings treats the readings as real
  numbers and, with a free mean per level, underestimates the variances by
  `(n_i - 1) / n_i`; an estimate with `b = 0` or `a = 0` sits on the boundary,
  has no Wald interval and gets a profile interval clipped at zero.
- The aging filter takes the process variances and the noise standard deviation
  as given; if they are too small it is too sure of the current sensitivity,
  and a prediction to a later date widens only as fast as the process variance
  says.
- The error estimate of a lot risk with `k >= 4` comes from eight shifted copies
  of a lattice rule: it is a standard error of a heuristic, not a bound, and the
  default (about `1e-4` at `k = 5`) is far from the `1e-14` of the tensor rule at
  `k = 2` (its own estimate is about `1e-6` at `k = 3`); raise `lattice_points` to 16381 or compare with the exact
  exchangeable integral when a risk of the order `1e-4` matters.
- A requirement report is a record, not a proof: its digest says that two
  reports print the same fields, not that the risks were computed from the other
  fields or that the model behind them was right; a lot risk copied from a
  different limit set or model is accepted as given.
- Using `J' R^-1 J` when the covariance depends on the parameters: it leaves
  out the trace term, which for noise that grows with the signal is as large as
  the mean term (in the guide example 2.46 against 1.76 for the first
  parameter), and it can change which design is chosen. Use
  `ParameterGaussianModel.information`, and remember that the ranking holds at
  the parameter value where it was computed.
- Reading the MAP of the wrapped study as the maximum-likelihood point: it
  maximises likelihood times prior. A weak prior brings it close, never onto
  it; maximise `SourceInverseProblem.log_likelihood` for the likelihood alone.
- ONS-m as printed in Algorithm 1 is a valid test martingale but bets against the data; its confidence sequence on 25 draws from Beta(5, 3) has mean final width 0.995, against 0.235 for `convention="ascent"`. Choose the ascent form when power matters.
- gKelly and the single-strategy bets (LBOW, ONS-m, aGRAPA) are not guaranteed to give an interval; the reported set is the grid hull of the passing candidates, widened by one cell. Only hgKelly and ConBo give intervals.
- The covariance of a cascade output is first order in the coefficient error and
  assumes the input and the coefficients are independent; a filter whose
  coefficients were estimated from the same record has a correlation between
  the output and the data that `cascade_covariance` does not model, and a
  coefficient covariance that is large against the distance of a pole to the
  unit circle is outside the reach of the formula (the output is then far from
  linear in the coefficients). The dense `N` by `N` covariance needs `O(N^2)`
  memory (`max_samples = 2000`).
- A timing error is not an additive noise: the effect on a sample is
  proportional to the slope, so a delay that is common to all samples gives a
  fully correlated, rank-one effect and independent jitter an uncorrelated one,
  and the first-order variance overstates the effect once `omega s` is no longer
  small (the exact attenuation `exp(-omega^2 s^2 / 2)` saturates). The
  spectral derivative and the exact shift apply to a periodic record with a
  whole number of cycles and no content at the Nyquist bin; they are not an
  interpolation of an arbitrary record.
- Noise that sits inside the map is not the same as noise added to it:
  adding `Q` after pushing the state through `f(x, q)` counts the noise twice.
  Use `non_additive_rts_smoother`, whose default product scheme equals the
  additive smoothers when `f = f0 + q`, and remember that the booklet's joint
  scheme does not; the unscented rule with `beta != 0` also biases the variance
  of interaction terms such as `x q`.
- A distance-decay or AR(1) covariance has to be positive definite, and two
  readings at one position or one index give a singular matrix: add an
  independent variance. A correlation that is assumed but absent costs
  coverage the other way: fused with the independence assumption the 95 %
  interval of the example covers about 0.65.
- The linearized gain is the gain at the prior mean only. For a model that
  curves over the prior it can be far from the average local gain and from
  the exact gain (1.62216 against 1.56526 in the curved example), and the
  Laplace estimate is also an approximation with no known sign; check a
  nonlinear design against a nested estimate with a large inner size, or a
  quadrature when the parameter has one or two dimensions. The nested
  estimate is biased upward and its reported standard error omits that bias,
  and it can be erratic for a model whose predictions grow quickly in the
  parameters, because few inner draws then fall near the posterior.
- Readings with positive correlation carry less information than independent
  readings and readings with negative correlation carry more, so a design
  scored with a diagonal noise covariance can be ranked wrongly. A
  correlation near one makes the covariance numerically singular and is
  refused. With level-dependent changeover costs identical runs need not be
  placed together; the search is exact but the number of states is the product
  of one plus the replicate counts of the distinct points, and a larger design
  is refused.
- The score test of a ratio is not exact: with 12 to 30 subjects per arm its
  size at a nominal 0.025 was 0.0290 to 0.0340 (0.0386 at a margin ratio of
  0.5), and always on the null boundary. Run `ratio_test_size` for the sample
  sizes at hand before relying on a borderline decision, and do not read a
  non-rejection as inferiority.
- A small p-value of `leakage_permutation_test` says that seen groups are
  predicted better than unseen ones, not why; groups that are easier to predict
  and also more often in training give the same signal. A large p-value does
  not clear the split either: with few groups the exact p-value cannot go below
  `1 / C(G, k)` (0.0143 for 8 groups with 4 seen), and tied errors make the
  test conservative.
- The second `60` of a leap-second day keeps its label in every zone: 23:59:60Z
  is 05:29:60 at +05:30. A local `05:30:60+05:30` is 00:00:60Z and is refused,
  as is a second 60 with a one-hour offset. Only fixed offsets in whole
  minutes are read; a named zone or a daylight-saving rule is not.
- The uncertainty of a converted time covers the fitted offset, rate and drift
  and the reading's own uncertainty, not a clock that jumps or changes rate
  outside the compared span; a reading outside it is flagged `extrapolated`
  and its uncertainty grows quickly with the drift term. Two converted times
  share the fitted parameters, so the uncertainty of their difference is not
  the root of the sum of the two variances: use `elapsed_absolute`. Also, an
  absolute stamp counted in seconds from 1900 (about 4e9 s) has a float
  spacing of about 5e-7 s, which limits a round trip through it.
- A zero estimate of a process variance is a boundary estimate, not a
  measurement of "no drift": the sensitivity and the rate variances are weakly
  separated by a short record (7 and 2 zero estimates in 30 simulated records
  of 60 readings), the Wald intervals of 16 readings span two to three orders
  of magnitude, and a coverage computed over the records that have an interval
  is conditional on the estimate being off the boundary.
- Fitting rounded values `h c` as continuous readings inflates the fitted
  variance by about `h^2 / 12` when the step is not small against the standard
  deviation; the code likelihood removes that, but its fit of the levels
  `a + b x^2` is a separate function and does not extend to the aging filter,
  which still treats readings as real numbers.
- A heavy-tailed prior of the standard deviation can leave the posterior of
  the mean without a variance: a uniform prior needs `n > 4` and a half-Cauchy
  prior `n > 2` readings, otherwise `standard_deviation` is `None` and the
  credible interval is the only summary; do not substitute `s / sqrt(n)`. The
  output moments of `propagate_quadrature` are finite sums, so a nonlinear
  model with infinite moments (`exp(X)` under a half-Cauchy prior) returns a
  large number that is an artefact of the truncation; check the model, not
  the number.
- The shortest coverage interval of a heavy-tailed output is ill-conditioned:
  the interval length is flat near its minimum and the ends can move by
  1e-3 of the width for a change of 2.6e-5 in the distribution function. A
  prior scale wider than the data also widens the interval: half-Cauchy of
  scale 1 for a true standard deviation 0.5 covered 0.9775 of 400 simulated
  data sets (nominal 0.95). The coverage study is one truth, not a guarantee.
- A REML interval on the log scale is a large-sample statement and its width
  follows the number of groups at the top: with five groups the group variance
  has an interval spanning ten orders of magnitude, and in 120 simulated
  three-stage studies with eight groups one data set in 120 put the group
  variance at zero. Read the intervals of the top components as "not
  bounded by this study" when the interval is that wide, and do not report a
  boundary zero as "no group effect".
- A destructive layout with operators estimates the within sum
  `sigma_P^2 + sigma_e^2`, not the repeatability; dividing a component by the
  total gives shares of the sum, and the operator-by-batch component can be
  negative (it is reported, not truncated). Supply a repeated study of the same
  gauge or state the bound.
- A group divisible design has two efficiency factors; quoting the single
  factor `lambda v / (r k)` of a balanced design for it is wrong, and the
  variance of a difference of two treatments mixes both factors unless the two
  lie in the same group or are group-constant contrasts.
- The standard error of the combined estimate treats the REML block variance as
  known, so it is too small when the inter-block stratum has few degrees of
  freedom; a ratio estimate on the zero boundary reduces the combined estimate
  to the pooled analysis, which is wrong if blocks do differ.
- A limit designed with an estimated autocorrelation is not a limit with the
  target run length: the run length obtained is random, its mean exceeds the
  target (108.5 for a target of 100, a record of 100 readings and `phi = 0.4`)
  and its 5 and 95 percent quantiles are 62 and 183. The normal law of the
  estimate ignores the downward bias of a short record, which moves the mean by
  about five percent for 200 readings; pass it as `bias` when it is known.
- The design is a grid solution: for estimates above about 0.7 the default grids
  give a limit that is off by one to two percent (width 4.23 on (10, 8) against
  4.17 on (16, 14) at an estimate of 0.8), and quadrature nodes beyond 0.95 are
  rejected, so a short record with a large `phi` needs a longer record or finer
  grids.
- A guard band for a shaped region is one scale of the tolerance region, not a
  band per component: shrinking a rectangle by a factor is not the same as
  subtracting `w` from each limit, and the result is not the region of
  smallest producer's risk for the target (that is a level set of the
  conformance probability).
- `region_global_risks` is a nested integral; a very small error covariance
  against a large acceptance region needs many panels and takes seconds, and
  `estimate_error=True` costs about eight times as much. The guard-band search
  assumes that the boundary risk falls as the region shrinks and takes the
  largest boundary risk from a finite sample refined locally, so it can be
  slightly low for a region with several sharp corners.
- Fitting the noise-free Brownian model to readings with noise inflates the
  diffusion by about `2 r / dt` (a mean variance rate of 0.239 against the true
  0.09 in 120 seeded sets with `r = 0.04` and a step of 0.5, where the noisy fit
  gives 0.0795) and shortens the interval. A noise estimate of zero is common
  for a few increments and means that the data do not separate the two
  variances, not that there is no noise; give the noise variance from the
  calibration uncertainty when it is known.
- The filtered stay probability treats the fitted parameters as known and is
  too confident for short histories. Replacement at an age with a non-increasing
  failure rate (shape at most one) or without a failure cost never pays: the
  result is run to failure, not the edge of a search grid.
- The information of a parameter in `F`, `Q` or `R` is evaluated at one value
  and depends on it; a schedule or sensor that is best at the guessed value can
  lose elsewhere, and the D and A criteria can disagree (`(4, 5, 6)` against
  `(1, 5, 6)` in the example).
- `H`, the prior mean and the prior covariance are known: a parameter in `H`
  is handled by ranking candidate sensors, and a record with too few readings
  gives a singular matrix (`-inf` for D, `inf` for A) rather than an error.
- The first-order covariance of a rotated vector does not grow with the
  neglected terms, but its error does: at angle standard deviations near
  0.2 rad the covariance was 3 to 15 percent off in the test cases and the
  first-order mean is too long by `(tr(S) I - S) y / 2`. Check
  `relative_covariance_correction` and use a simulation when it is not small.
- The second-order result is a truncation, not a bound. Beyond angle standard
  deviations of about 0.5 rad it can be worse than a simulation; and a joint
  covariance must cover all `6 n` link parameters in the order
  `(theta_1, tau_1, ..., theta_n, tau_n)`, each as three angles then three
  translation errors.
- The gain-matrix inversion is first order and treats the new reading as
  independent of the calibration; with an estimated error covariance the F-based
  region radius is a small-sample rule (conservative, 0.985 against 0.95 in the
  simulated case), and a gain that is nearly rank deficient makes `G'WG`
  ill-conditioned and the covariance large.
- The deviation variance and length scale of the functional prior are inputs:
  the posterior is conditional on them, a long length scale makes the matrix
  badly conditioned, and the mean curve must be monotone on the search interval
  or the inverse prediction raises an error.
- A split-plot design that is optimal at one variance ratio is not optimal at
  another, and the coordinate exchange returns only the best of its random
  starts; with few runs a start can stay singular, so use several starts and
  check the result against the information of a second ratio.
- The generalized word-length pattern includes the words of length one and two,
  so an unbalanced column shows as aberration and lowers the generalized
  resolution below 2; reading only `A_3` onward, as the ordinary pattern of a
  regular fraction does, would hide it. Equal patterns do not make two
  nonregular designs equivalent.
- The adaptive weights need the variance `sigma^2` of the process as the broadband level. By default it is the mean square of the detrended record, which includes the peak you are trying to resolve, and the effective degrees of freedom are a label for smooth spectra: near a steep part of the spectrum the simulated variance is larger than `2 / nu`.
- The covariance of the calibration parameters from a timing error is first order. It is reliable while `omega s` is small and the phase stays well away from `-pi / 2`; for a first-order system with `omega tau` near 1.6 the delta-method variance of `tau` and `g` can be several times too small. A delay and jitter in the same record are different structures (`correlation="common"` or `"independent"`), and the two records' errors are taken as independent of each other.
- The truncated posterior covariance is only as good as the eigenvalue gap: the
  Foerstner distance is the root of the sum of `ln^2(1 + lambda_i)` over the
  dropped directions, so a dropped direction with `lambda = 0.5` costs 0.41 and
  dropping three of them costs 0.70, which is not small. The mean computed with
  the truncated covariance is optimal only among low-rank updates of the prior
  covariance; below the number of eigenvalues above one it can be much worse than
  the best rank-`r` map, and from that order on it is never worse (section 200).
  The preconditioned
  Hessian squares the conditioning of the whitened forward map, so eigenvalues
  near 1e-15 of the largest are rounding zeros, not information.
- A constant-bias model fitted to a drifting sensor is overconfident, not just
  biased: in the tests the 95 % interval for the final bias covers in 0.313 of
  300 records and the root mean squared bias error doubles (0.210 against 0.105).
  The drift rate has to come from the sensor's stability data, since the
  filter takes the rates and noise variances as known; with a wrong rate the
  coverage is wrong in either direction.
- The score interval for a ratio is not conservative: its exact coverage
  dips below the nominal level for small groups (minimum 0.9275 at 12 per
  group on a grid of 361 proportions), and a table with no responders in the
  second group has an infinite upper end that no continuity correction fixes.
- The simulated constant of a band is itself random and is only close to the
  Bonferroni constant when the grid points are nearly independent and the
  number of curves is small (the example above has 2.7347 against 2.7564);
  use enough draws and fix the seed, and do not read the band as a band for a
  new curve.
- The coefficient `gamma_j` is a log time ratio, not a hazard ratio unless the shape is one, and the intercept is the scale at `z = 0`: with a covariate far from zero (a temperature in kelvin) the intercept is an extrapolation that is strongly correlated with the coefficients, so centre the covariates; a constant or collinear column gives `covariance = None`.
- The independence of the latent times of the failure modes cannot be tested from the records, only the cause-specific hazards are determined; the cumulative incidence of a mode is the probability of failing by that mode in the presence of the others, not the probability if the others were removed. A mode with a handful of events has a shape that is hardly determined, and a mode that no record names is reported with `eta = inf` and `beta = nan`, which is not a finding that it cannot happen.
- A date such as `2024-02` is an interval of 29 days, not the first of the
  month: comparing it with a day-precision record needs `contains` or the two
  ends, and `YYYYMM` without a hyphen is refused because it reads like
  `YYMMDD`.
- The model error of an extrapolation is added for a `q` you supply and the
  parameter uncertainty alone is too small beyond the comparisons (in the
  seeded study 0.60 coverage for a 95 % interval); `q` is not fitted, and a
  clock that wanders inside the span is not covered by either part.
- The scale of a Student `t` or Laplace reading is not the standard deviation
  (`sigma sqrt(nu / (nu - 2))` for the `t` law, `sigma sqrt(2)` for the
  Laplace law), so a scale prior chosen for a standard deviation is a prior of
  this scale instead. A moment that does not exist is `None`, never a number,
  and the shortest interval of a skewed posterior is not symmetric.
- A normal location prior far from the readings (many posterior widths) is
  badly resolved by the grid, and a normal location prior with an unknown
  rectangular half-width is refused. For correlated inputs the covariance must
  be positive semidefinite (a correlation matrix with entries 0.8, -0.5 and 0.3
  is not), the quadrature stops at three inputs, and sampling rows of a Markov
  chain needs thinning first.
- The standard uncertainty of `fit_group_correlation_consensus` is conditional on the estimated `(tau^2, rho)` and does not carry their estimation error; with a handful of groups the interval undercovers (0.83 for five groups in the registry study), and an estimated `rho` at the bound 1 or `tau^2 = 0` (`rho` is `nan`) says the data cannot tell the correlation from the between-laboratory variance.
- Satterthwaite intervals of the operator, batch and interaction components of the destructive layout are approximate differences of mean squares and cover a component that is exactly zero only when its estimate is not positive; for the non-batch sum use the modified large-sample interval.
- **Rebalancing changes the capital, not the guarantee.** `tilt=1` is the
  closed-form average of the paper and equals dKelly for equal weights; any
  smaller tilt rebalances and gives a different capital that is still a
  martingale at the mean. The set `{m : K_t(m) < 1/alpha}` of a rebalanced
  portfolio is reported as the hull of the grid points that pass, because the
  paper does not say that it is an interval.
- **Power with dropout is not the planned power.** The exact `unbalanced_known_variance_power`
  is for complete data with the variances known. Dropout lowers it (0.690 to
  0.599 for 29.4 of 50 planned observations kept), a REML analysis estimates
  the variances and differs from it within Monte Carlo error, and a fit that
  fails counts as a non-rejection; read `power.failures` and the Monte Carlo
  standard error before comparing two designs.
- The harmonic F-test assumes a single line inside the resolution band `2 W` and a noise spectrum that is nearly flat across it; two lines closer than the band, or a steep spectrum slope, inflate the residual or bias the amplitude, and a frequency near zero or the Nyquist frequency is refused or degraded because the eigencoefficients are almost real there. Testing every bin of a grid is a multiple test: the number of false lines at level `alpha` is about `alpha` times the number of independent bins (`N / (2 NW)`), not `alpha`.
- The jackknife interval is for the spectrum value itself, but the multitaper estimate is biased by leakage where the spectrum falls steeply and by the resolution at a narrow peak, and the interval does not cover that bias; with `K = 7` tapers the interval is wide (in the example of the guide the estimate is 1.32 with the limits 0.44 and 4.95) and its seeded coverage is 0.93 to 0.94, below the nominal level.
- The series behind `ellipsoid_probability` needs terms in proportion to the squared Mahalanobis offset of the region from the law: an interval 1,200 standard deviations from the reading, or any region very far out, exhausts `max_terms` and returns `converged = False` with a bound near one. Read `converged` and `error_bound` before using the probability, and centre the region on the law when a small tolerance sits far from the reading.
- `retest_region` scans the gain on a grid (`grid_points`, 401 by default); a retest interval narrower than the grid spacing is missed, which can happen for a very narrow specification. With a zero retest cost the region is the whole line because a free reading never hurts.
- The information of a multisine is that of random phases (its second moment
  only). A record with fixed phases has a different information, and inputs of
  unequal power are not comparable, so `rank_input_spectra` refuses them.
- The input that is best for the frequency-domain limit need not be best for a
  short record: rank by the exact information at the horizon you will use, and
  by the limit only for long records.
- The propagated covariance `C0 + A U A'` and the marginal covariance of the study with the inputs in the noise answer two questions: the first carries the input uncertainty through the fixed estimator, the second lets the data say something about the inputs. They coincide only when an input cannot be told apart from a parameter. The derivative `A` is Gauss-Newton: exact at a point of zero residual, and it drops the residual times the curvature of the response otherwise.
- Fitting the codes `h c` as readings inflates the noise by about `h^2 / 12` in variance, makes the standard errors of every parameter too large and biases the gain and the rate a little when the noise is below one step. When every cell contains the fitted line the interval likelihood has no maximum in the noise: the fit reports `boundary = "noise"` and no standard errors, and the asymptotic Wald interval of the noise under-covers with a few tens of readings.
- A multichannel calibration fitted by `matrix_gain_fit` to measured reference
  vectors shrinks the gain toward zero and reports a covariance that ignores
  the reference errors (in the example the first gain is 1.97837 against the
  true 2.0 and the standard uncertainty of the first estimate 0.0492 against
  0.0756 with the errors accounted for): pass the reference covariance to
  `eiv_gain_fit`, and state the reading covariance, which the fit does not
  estimate.
- `estimate_functional_scales` returns a point of a search box, and a few
  standards leave the scales weakly identified: check `at_bound` and the
  `standard_errors` of the log scales, and do not read the interval of the
  curve at the estimated scales as having its nominal level (0.920 against
  0.980 in 250 seeded draws), because the uncertainty of the scales is not in
  it.
- A, I and D are optimal at one variance ratio each; a design chosen at the
  wrong ratio can be clearly worse at the true one, and the exchange is a local
  search, so run several starts (in the enumerated cases 10 of 12 starts reached
  the optimum at ratio 0.5).
- The I criterion is the variance of the mean response over a box, and its
  value depends on the region (by default the box spanned by the smallest and
  largest candidate level); a design is not I-optimal for a different region
  or for the prediction of a new observation.
- In a split-split-plot layout with one run per subplot the subplot and run
  variances are not separately identified; only the combination
  `eta_w / (1 + eta_s)` matters, so do not try to estimate both from such data.
- A limit designed from a Phase I mean, standard deviation and autocorrelation that are treated as the truth gives a false-alarm probability several times the target when the baseline is short (0.42 against 0.1 at 40 readings with autocorrelation 0.5, 0.20 at 200): use `estimated_baseline_chart`, whose limit is larger, and check its false-alarm rate with `estimated_baseline_false_alarm_study`; at 40 readings it still leaves 0.14.
- `1 / ARL = 1 / ARL_upper + 1 / ARL_lower` is not an identity for the two-sided CUSUM: it held exactly or to rounding in most of the cases tried but was off by up to 6.7 percent when one threshold is small, so use `cusum_two_sided_arl` (or `cusum_lattice_arl` for integer readings) when the thresholds are short or unequal.
- The standard errors of a sensitivity are for independent draws and are first
  order. They are optimistic for a few hundred draws (the mean square of the
  standardized error of a covariance derivative was 1.40 at 500 draws and 1.08 at
  2000 in the tests), and they are meaningless for quadrature weights or for the
  autocorrelated draws of a chain: thin the chain, or use a grid. A contamination
  density `q` with heavier tails than the posterior makes the ratio `q / p`
  unbounded under the baseline and the derivative noisy; check the effective sample
  size of the reweighted points before trusting a finite contamination.
- A random-walk bias model fitted to a mean-reverting sensor is not detected by its
  coverage: with the same diffusion it covered in 0.950 of the records against 0.915
  for the true model, and the loss shows only in the likelihood of the readings
  (-3.44 against -2.31) and in the bias variance, which grows without bound. A
  trending bias treated as a random walk is detected (coverage 0.530). The reversion
  time and the rates are inputs: a wrong `tau` is a misspecification of the kind the
  study measures, not something the filter estimates.
- The prior covariance of the unknown-scale gain is relative to the noise scale
  (`theta | s ~ N(m, s V)`), so it is not the prior covariance of the
  known-noise functions; the gain also does not depend on the prior mean or on
  the scale parameter `b`.
- A budget on the number of whole-plot transitions limits the number of
  distinct hard-factor settings of the design, not the number of level changes
  of each factor; with unequal costs it differs from a budget on the cost.
- A coefficient of the time-varying model is a log hazard ratio at every age, not a log time ratio: for a covariate that is constant in time the accelerated-failure-time coefficient is `-gamma / beta`. A cure fraction needs follow-up well beyond the failure times of the susceptible instruments; with short follow-up it is confounded with the scale (the fit then has a covariance of `None` or a logit that runs off) and a fit that ignores a real cure fraction overstates the scale (in the study of the ADR by a factor `exp(0.61)`).
- The cost rate of replacement with checks counts the time of use out of tolerance at a given rate and assumes a perfect check; it can be lower than the classical rate at the same age because the cycle is longer, so the two are not one policy measured two ways. Its minimum can be at a multiple of the check interval, where the derivative jumps.
- The coefficient covariance is a covariance of Z-Y-X angles, not of a small
  rotation vector. Another Euler sequence, or a covariance given as a small
  rotation, needs its own mapping, and near a pitch of plus or minus 90 degrees
  a small physical error is a large angle error and the first-order result
  fails; check `gimbal_margin` and the scale of the angle errors.
- A POSIX string has no history: the offset is the one of the rule for every
  year. A rule that changed (the United States before 2007) gives a wrong offset
  before the change. A local reading in a gap has no UTC instant and one in an
  overlap has two, so test the `status` before using a single instant, and
  never read a transition time as UTC: the start is in standard time and the
  end in daylight time.
- An unbalanced layout has no single set of mean squares to read off: the ANOVA-type estimates depend on the order of the reductions (each main effect adjusted for the other, the interaction last, here) and can be negative, while REML estimates are never negative but are often exactly zero when there are few operators or batches, and the Wald interval of a component that is not zero is conditional on that.
- A nested layout of four stages gives a difference of mean squares for every stage but the last, and its Satterthwaite degrees of freedom can be below 3; an interval from it is approximate and a component whose mean square is below that of the stage under it is reported negative, not set to zero.
- **A likelihood analysis does not repair informative dropout.** REML and
  the GLS z test are valid when the loss depends only on what was observed;
  when it depends on the unobserved current value the contrast is biased
  (here -0.069 for a true 1.5) and the standard error does not show it. The
  simulation reports the bias so that a planned design can be judged under an
  assumed mechanism, but the mechanism itself cannot be estimated from the
  retained data alone.
- **The universal-inference sequence is valid for any predictable estimate,
  not powerful for every one.** The prior mean, scale, weight and degrees of
  freedom are declared before the data and change the width and the crossing
  time, never the guarantee; the e-value is invariant only when the prior is
  moved with the data (location and scale). On the seeded runs it is wider
  than the scale-invariant t sequence (1.028 against 0.752 at 60 readings),
  and the t martingale is valid only on its own reduced filtration.
- The covariance of `step_timing_effect` is first order and its bias is the order-two correction: for the second-order response the bias of the damping ratio can exceed the standard error of a few hundred records (7.2 standard errors in the seeded check), so report it with the covariance. The sampling times must lie several timing standard deviations after the step, because the response is zero before it and has a kink there.
- `estimate_delay` assumes a periodic band-limited reference with a whole number of cycles, a noise-free reference and a positive gain; a record that is not periodic leaks and the Fourier interpolation is then wrong. The delay is returned modulo the record length in `[-N dt / 2, N dt / 2)`, and a copy with several comparable maxima of the correlation can give the wrong one.
- The global risks of an ellipsoid rule are computed by a cubature whose error
  is not bounded: `cubature_check` sees only the smooth density, and a
  measurement error that is narrow against the tolerance region (a sharp
  transition of the conformance probability) needs much higher orders than the
  defaults. Request `estimate_error=True` and raise `radial_order` and
  `angular_order` until `error_estimate` is below what the decision needs;
  `ellipsoid_guard_band` returns a scale whose risk is only as accurate as that
  rule.
- `lot_risks_nonnormal` assumes an exchangeable normal process and independent
  errors of one law with a known standard deviation. A Student-t law with the
  same standard deviation as a normal one is not equivalent to it at moderate
  degrees of freedom (three degrees of freedom change a producer's lot risk of
  0.2 by 0.013 in the checked case), and a rectangular error is bounded, so
  its consumer's risk can be exactly zero.
- The degree-seven rule is exact for polynomials, not for the smooth maps one meets in
  practice. For `exp(0.5 x_1 + 0.3 x_2)` it is better than the fifth-degree rule (error
  2.2e-6 against 4.7e-4), but the covariance of a smooth nonlinear map is exact only when
  the products of its components have degree at most seven: for `sin(x_1) x_3 + x_2^2`
  with `1 / (1 + x_3^2)` the covariance entries differ from tensor quadrature by up to 0.039,
  no better than the fifth-degree rule's 0.044. From `n = 6` the pair weight is negative,
  so a computed covariance can be indefinite, and the outer axis nodes lie 9.8 standard
  deviations out at `n = 6`: a map that is huge or undefined that far from the mean is
  not safe.
- A Gibbs correlation is not the local stationary kernel. Two points at distance 2 with
  lengths 1 and 3 have correlation 0.519, between the stationary values 0.135 (length 1)
  and 0.801 (length 3), and the prefactor `sqrt(2 l_i l_k / (l_i^2 + l_k^2))` (0.775 here)
  damps the correlation whenever the lengths differ. A warp that compresses the inputs
  (a bounded or flat map) puts distinct points almost on top of each other and gives a
  matrix that is semidefinite but numerically singular (eigenvalues below 1e-15 in the
  tests), which the Cholesky check refuses unless an independent variance is added.
- A parameter that enters only through a product with another (a gain and an
  amplitude, `H = theta_1 theta_2`) has a singular information matrix; fix one
  of them or reparametrize before ranking designs by the D or A criterion. A
  prior parameter of a state that no reading sees has zero information.
- The control variate does not remove the upward bias of the nested estimate:
  only a larger inner sample or the matched control (whose expectation is the
  gain of the linearized model only as the inner size grows) changes it.
  Compare variance ratios at equal forward evaluations, counting the pilot
  sample, and report their standard errors, which are large for heavy-tailed
  estimates.
- A p-box with an unbounded cell is not a bounded one: the ratio, the product and the
  difference of boxes keep the unbounded cells, so a quantile near 0 or 1 of the output can be
  infinite and `mean_bounds` is infinite. A divisor that is a normal law, or a uniform law that
  includes zero, is refused and not truncated.
- The sparse-grid variance is a weighted sum with negative weights, not a sum of squares: for
  a model that the level does not resolve it is off by 2e-3 relative at level 2 in the
  three-input example and can be negative (reported as NaN). Compare two levels, and for three inputs use the tensor rule.
- A shared reference error is not removed by a better fit: for one quantity it
  moves every reference together and is absorbed in the offset, so it appears
  as a larger covariance of the offset and of every inverse prediction. A fit
  that keeps each standard's variance but drops the correlation reports an
  interval that is too narrow.
- The inverse of a quadratic channel can have two roots, and the iteration
  starts from the linear solution and stops at a root near it. Check the root
  against the range of the standards, or pass a start, before quoting it.
- A level that never appears in a column is still a level: pass `levels` to `mixed_word_length_pattern`, otherwise the number of levels is the largest code plus one and an unbalanced two-level column hides a third level. For three levels the pattern is twice the ordinary count of words `{w, 2w}` of a regular fraction.
- `minimum_aberration_hadamard` searches the columns of the one Hadamard matrix it is given, and a swap search ("exchange") can miss the optimum. Orders 16 from the Sylvester matrix give only regular fractions, and Hadamard matrices of one order need not be equivalent, so pass another matrix to reach other designs.
- The four-parameter fit refines a frequency; a first guess far from it (more
  than a fraction of `2 pi / (N dt)`) can end in another minimum, so check
  `converged` and the residual, and start from a periodogram peak when the
  frequency is not known to a few percent.
- A clock error with `rho` near one is mostly a delay and moves the phase, not
  the frequency; with `rho` away from one the same marginal `s_d` moves both,
  and white jitter understates the phase uncertainty. The covariance is first
  order in `w s_d`, with no bias term.
- A band for the difference of two mean curves is not a band for the difference of two new curves, and not a test of the same hypothesis as a pointwise comparison: the pointwise band covers the whole difference curve far less often than its level (0.735 against a target of 0.95 for 6 grid points), so reading "no point is outside the pointwise band" as "the curves agree" or "some point is outside" as "the curves differ" gives the wrong error rate. Use the simultaneous band, or the global permutation test, and decide beforehand whether the maximum or the integrated statistic is the one of interest.
- The permutation p-value assumes that, under the null, the two groups have the same law of curves, not only the same mean curve: with very different spreads or correlation structures a significant result can come from the spread. The sampled p-value has resolution `1 / (B + 1)` and is never zero.
- The variance of a shared frailty is identified only from groups of two or more records, and the scale and shape of the fit are conditional on the frailty, not those of the marginal law: a fit that ignores a frailty of variance 0.6 has a shape too small by a factor `exp(-0.22)` in the study of the ADR, while the fit with the frailty has errors within their standard errors. A maximum at `theta = 0` (`at_boundary`) says the data show no shared frailty. The group likelihood is an alternating sum, so a group of narrow intervals is refused, not evaluated with lost digits.
- A policy with an imperfect check is not a perfect check at a longer interval: a missed check leaves the failed instrument in use and lengthens the cycle. At a fixed age the cost rate need not be higher for a worse check (here a lower detection probability lowers it, because fewer cycles end with the longer downtime after a detected failure), so two detection probabilities are two policies and not an improvement. When the downtimes differ the rate jumps at a multiple of the interval and the best age is a hair before the check.
- The importance estimate of the evidence is unbiased, its logarithm is not: the
  gain keeps an upward bias that shrinks as the proposal approaches the
  posterior. A posterior with several modes or heavier tails than the Gaussian
  gives weights of very large variance; read `mean_effective_sample_size` and
  widen the proposal with `inflation`. The variance ratio is a measurement for
  one model, design and budget, and the Laplace fits cost extra model
  evaluations.
- A design chosen for a constant noise level is not optimal when the noise
  depends on the mean, and the variance part of the information, which a
  linear-Gaussian criterion leaves out, is not a small correction: it is `2 c^2`
  times the mean part for a proportional error `c` (8 percent at 20 percent
  error) and several times the mean part for a noise with a floor. One reading
  with `sigma` proportional to the mean has a singular information matrix for
  two parameters of the mean.
- Interpolated errors equal the polynomial ones only for errors that keep a
  constant-rate rotation a constant-rate rotation (yaw, yaw rate, constant
  pitch and roll offsets); an uncertain pitch or roll rate bends the path, so
  compare the two models only for such errors, and never extrapolate outside
  the sampled interval (`interpolate_attitude` refuses it).
- The second order of `rotate_at_time_second_order` is in Z-Y-X angle errors,
  while `rotate_with_attitude_uncertainty_second_order` is in a Gaussian
  rotation vector: the same standard deviations in the two parameterisations
  are different physical errors, so do not mix their covariances.
- A shared reference standard changes the uncertainty and the value of the
  consensus but cancels from `Var(x_i - mu)`: do not add the shared uncertainty
  to the denominator of `zeta` or `E_n` of a laboratory against a consensus it
  helped form, and do not leave the covariance term out either (the independent
  formula covered 0.973 to 0.995 of the sets in the six-laboratory study).
  Declare `tau^2` and `include_dark` together: with `tau^2` above most stated
  `u_i^2` the stated convention gives a non-positive variance for those
  laboratories, and the score is `nan`, not zero.
- A nested layout in which every unit of a stage has one child (a single day per
  operator, a single part per day) cannot separate that stage from its child;
  `fit_nested_depth_reml` reports the singular information and gives no
  interval. The Wald intervals of a layout with a few dozen readings are
  conservative for the upper stages (coverage 1.000 in the 60-set study with eight
  groups) and variances on the boundary are fixed at zero, so the other
  intervals are conditional on them.
- A two-sided universal-inference e-process is valid only for the simple null; for
  a directional hypothesis use the one-sided process, which is never larger and
  keeps the type I error below `alpha` over the whole null. The exact crossing
  probability of the Bernoulli process holds only without `restrict_estimate`.
- The random-slope simulation tests the contrast with the true variance
  components, so its size is exact and its power ignores the cost of estimating
  the slope variance; do not read it as the power of a REML fit.
- Reading the grid run length of `cusum_two_sided_arl_ar1` as exact: it is the
  run length of a discretized chain and sits a few percent from seeded runs at
  small grids. Raise `n_states` and `n_z` until it stops moving, and keep the
  lattice functions for readings that really are integers.
- Using the asymptotic EWMA limit with a baseline of a few dozen readings: with
  the scale and mean estimated from `m = 100` readings the average run length
  of an `L = 2.86` chart is 354 against 368, and its harmonic average is 245,
  so a large share of baselines raise false alarms much sooner. Choose the width
  with `ewma_limit_estimated_baseline` and a stated probability, and remember
  that its distance from the known width shrinks only like `m^-1/2` when the
  scale is estimated.
- The degree-seven filter is exact where the products of the map's components have degree at most seven, not for every smooth map. For `x + 0.6 sin x` and `exp(0.4 x)` its smoothed mean is off by 9.5e-5 against dense quadrature (1.5e-2 for the third-degree rule), but on a mildly nonlinear pendulum the two rules differ by 7e-4 and have the same error, and on a linear model there is nothing to gain; from six states the pair weight is negative and a covariance can become indefinite.
- The reversion time needs a record that is long against it. Sixty unit-spaced readings from a bias with `tau = 5` gave the estimate 16.4 (true value 5), 150 readings with `tau = 6` gave `log tau` bias -0.055 (standard error 0.035) and a `sigma` interval that covered 0.887 of 80 seeded records; eight readings against `tau = 200` give an interval from 0 to infinity. The noise variance is an input, not an estimate.
- The prior covariance `V` of the unknown-covariance gain is relative to the
  noise covariance (given `Sigma` the covariance of a response column of `B` is
  `V` times the matching entry of `Sigma`), the gain depends on `Psi` and the
  prior mean through nothing but `d`, and the nested estimates carry an
  inner-sample bias of order `1/M` that the reported standard error omits.
- A target that is flat at the prior mean (`g = theta^2` with `m = 0`) has no
  linearised gain, the nested goal gain is the gain of the smoothed target
  `g + h xi` and needs a large inner sample when `h` is small, and the best
  design for a target is generally not the D-optimal design for `theta`.
- The standard error of `polyhedron_probability` and of the global risks is the spread of eight shifted copies of one lattice. It is a statistical estimate, not a bound: for a region with many oblique faces it can be several times smaller than the true error, and the risks of the order of 1e-4 are not resolved by the default 4093 points. Use `lattice_points=16381` and compare the two results.
- The stopping rule treats the detection and false alarm probabilities as given constants of the measurement. They must be computed from the reading model for the same acceptance interval (and for the nonconforming items they depend on how far the item is from the limit), and the consumer's risk of the rule is then conditional on that simplification.
- Sparse grids of correlated Gaussian and of gamma and Student t posteriors: the rule is exact for total degree `2 L + 1` only in the inputs of the normal, uniform and gamma families, and for a Gaussian joint posterior in the original variables; a Student t input is an approximation whose error falls slowly with the level for a heavy tail (error 2.6e-4 at level 12 for 5 degrees of freedom against 6.7e-6 at level 10 for 12), and the moments of order `nu` and above of a t input do not exist, so a model that needs them is not resolved at any level. Compare two levels before trusting a number.
- The gamma and t inputs of `propagate_mixed_sparse_grid` are independent, and a correlated joint posterior must be Gaussian (`propagate_correlated_sparse_grid`); correlated gamma or t posteriors go through a Gaussian copula (`propagate_copula_sparse_grid`, section 203), which is an approximation for them and not a rule that is exact for polynomials. A weight norm far above one (`weight_l1` 681 for 1433 evaluations at level 4 for six inputs) means cancellation among signed weights, and a negative weighted variance is returned as it is with a NaN standard deviation.
- Estimating the covariance from replicates does not change the gain, only its
  covariance estimate and the reference law of the region: use the unbiased
  estimate (the maximum-likelihood covariance is too small by
  `(N - q - 1) / N`) and the Hotelling radius, since the chi-square radius
  treats an estimate with a few degrees of freedom as the truth and covers too
  little (0.905 for 0.95 in the seeded study).
- The Hotelling radius is exact to first order only when there are as many
  channels as quantities; with more channels it is applied unchanged and
  checked only by simulation (0.945 with Monte Carlo standard error 0.011 for
  three channels and two quantities).
- The E criterion is an eigenvalue of `X' V^-1 X` and depends on the scale of
  the factors and on the way the model terms are coded: code every factor to
  `[-1, 1]` first, and do not compare E values of two models. The G value is a
  maximum over the points scanned, so a grid of three levels can miss the worst
  point between its nodes; compare two grids, and read `point` to see where the
  variance is largest.
- All three criteria and the exchange depend on the two variance ratios, which
  are inputs, not estimates. A layout chosen at one pair is generally not
  optimal at another, and a single start of the coordinate exchange can stop at
  a local optimum: take the best of several starts and check a small case by
  enumeration.
- The magnitude of a ratio of two fitted amplitudes is biased upward by order
  `s^2` even when both amplitudes are unbiased, and the first-order variance
  understates the spread once the errors reach a few percent of the reference
  amplitude (3 % low at 8 %); the reference's own noise and calibration add to
  the variance that an exactly known reference would leave out, and the
  covariance of the two coefficient pairs must carry the correlation of the
  channels when they share a disturbance.
- Information criteria compare structures of one record; a noise-free record
  needs the floor (`resolution`) or the exact candidates are ranked by
  rounding, AIC keeps selecting one extra coefficient about 16 % of the time
  against a true model (BIC about 3 % at 100 samples), and a candidate whose
  Gauss-Newton fit does not converge is dropped and listed in `failures`
  (7 % of the fits in the study of ADR-0296), so check `failures` before
  trusting a selection.
- The principal components of a covariance matrix on an unequally spaced grid
  are not the components of the curves: the inner product needs the quadrature
  weights, and `functional_pca` uses the trapezoid rule by default (or the given `weights`). Components of rough
  curves are those of the discretized covariance. The sign of a component is
  arbitrary in general, so compare components only after the stated sign
  convention (largest entry positive) and never average them across data sets
  without aligning signs.
- The per-coefficient constants of `concurrent_functional_band` cover each
  coefficient curve with the stated level, not all curves together; use
  `joint_value` for that. With few curves and a high-leverage covariate the
  studentized constant can be below the pointwise `t` constant (1.56 against
  2.16 in a 16-curve example in the ADR), so compare against the Gaussian
  maximum on small samples.
- A shape coefficient is hardly determined by few failures or by a covariate with little spread: its standard error is large and the fit can trade it against a scale coefficient. Hold it at zero and compare the log-likelihoods (twice the difference is the statistic) before keeping it, and centre the covariates, because `eta` and `beta` are the scale and shape at zero covariates and are strongly correlated with the coefficients when zero is far from the data.
- The standard error of an optimal replacement age is first order in the parameter covariance and takes the costs as known. A profile whose shape is near one (and, without a failure-consequence cost, one) can lie on either side of the boundary between a finite age and run to failure within the uncertainty of the fit: the age is then infinite or finite from fit to fit and the standard error is `None`. Report the profile's shape and its interval with the age, and do not read the standard error of a flat minimum as a confidence interval for the age.
- The posterior of `calibrate_chain_modal` is a linearization at the mode: with reading errors and discrepancies that are a large fraction of the frequencies it understates the nonlinear spread, and the first undamped Gauss-Newton step from the nominal scalings can leave the region where the linearization holds (it did for one of 300 seeded replicates), so the iteration is damped and `converged` and `iterations` should be read.
- A discrepancy scale is an assumption and not an estimate: setting it to zero when the model is wrong gives intervals that cover far less than their stated level (0.65 to 0.69 against 0.95 in the seeded study), and a scale larger than the model error only widens the intervals.
- Triangular and arcsine readings: the half-width must exceed the half-range of the readings, two readings equal to the largest (or the smallest) value make the arcsine posterior improper and are rejected, and the posterior is a function of `mu / a`, so it does not approach the rectangular posterior as `a` grows (the standard-deviation ratio is 0.33 and 1.68 for the triangular and arcsine law at `a = 1000`); use the shortest `interval`, not a symmetric one, for the arcsine law, whose density is U-shaped.
- Student t prior of the location: a heavy-tailed prior is not the same as a wide normal one. The posterior tail exponent is `df + 1` for Laplace readings (and `n (nu + 1) + df + 1` for t readings), so the standard deviation exists only for `df > 2` with Laplace readings, and the differences from the flat and normal priors fall as `s^-2` and `1 / df`, slowly for a small `df`.
- The effect `b1` of a binary or count model is on the logit or log scale, but
  the cluster-level test compares marginal means: the difference of the arm
  means (0.1779 for `b1` 0.8, `b0` -0.5, `tau` 0.7) is not the difference at
  `u = 0`, and the arm variances differ (0.0408 and 0.0426 here, 1.11 and 2.82
  for counts), so a Gaussian power with one common variance is only a limit.
- The normal-theory power is an approximation for skewed summaries and few
  clusters (for counts with 12 clusters per arm the simulated Wald power is
  0.42 against 0.38), and a Wald test with a normal reference rejects 6.6 %
  of the data sets at no effect with 8 clusters per arm: simulate before
  fixing the number of clusters, and prefer the t test.
- A rate held at zero variance is not filtered: the singular state covariance is refused by the smoother, so `fuse` subtracts the known line and fuses the two-state model. A tiny positive variance (1e-12) gives the same answer to 3.5e-10 in the log-likelihood but is the filtered path. The rate is also one constant for the record: if the drift itself wanders, use `TrendingBiasModel`.
- The Gibbs-Matern correlation takes only smoothness 0.5, 1.5 and 2.5 and refuses other values instead of interpolating. Its positive semidefiniteness is the classical result for this construction, which was not read here, so the builder keeps the Cholesky check and two readings at one position need an independent variance.
- The nested tail estimate includes the outer draw in its inner sample and
  takes the log of an average, so it carries a bias of order `1 / inner` that
  its standard error omits, and its standard error is wide (0.027 for 400
  outer draws here): use the exact gain whenever the quantity is linear and
  the nested one only to check or for a target that is not.
- The locally optimal criterion is only as good as its guess, and the
  exchange search is local: the optimal design for a decay rate of 0.2 differs
  from that for 3.0. Use the pseudo-Bayesian criterion for a spread of
  plausible values and check a small candidate set against the enumeration;
  tied designs (two multisets with the same determinant) are returned in
  search order.
- A doubt zone lowers the consumer's risk by sending more items to a second
  reading and raises the producer's risk less; the scales must satisfy
  `inner_scale <= 1 <= outer_scale` and the scaling point must lie inside the
  acceptance region, otherwise the shrunk and enlarged copies are not nested
  and the risks are not those of the rule.
- The stopping rule of `stopping_rule_risks` is a bound on the posterior
  probability of conformity, not the cost-based rule of
  `engineering.risk.conformity.stopping`; the stopping indicator is integrated to first
  order in the node spacing (about 1e-2 to 3e-2 at the defaults), so compare
  a result at `reading_panels` and twice that value before relying on a digit.
- A rising detection function is not a constant probability with the mean
  detection of the cycle: a failure just before a check is found with `p_0`
  there, so the first check after a failure is the weakest and the undetected
  time is longer than the mean would give. The cost rate of the policy has a
  kink at every multiple of the check interval and is not ordered by the
  detection probability, so read the optimal age with its `at_check` flag.
- The break times of the piecewise drift are known and not estimated; a wrong
  break biases both neighbouring pieces, and a piece that few increments overlap
  has a standard error that is too small (about 8 percent for the last piece in
  the seeded study). Pieces much shorter than the band are refused by the stay
  probability instead of being evaluated on a coarse grid.
- A quantizer coarser than the noise makes the information of the mean depend
  on the offset of the mean within its bin, from nearly nothing at a bin
  centre to several times the unquantized value at an edge: a design or a
  report that uses one offset is not a statement about the instrument. A
  subtractive dither removes the dependence, a non-subtractive one only
  narrows it and adds variance that is not undone, and the information of the
  spread `sigma` is lost about twice as fast as that of the mean.
- Positive correlation between readings lowers the information of a level
  (five readings at `rho = 0.8` carry 1.44 against 5 independent ones), and
  the best ordering or spacing of the design points differs from the
  independent one (0, 3, 6, 9 against 0, 1, 8, 9 here); `rho` is a
  correlation per unit time, so a change of time unit raises it to a power.
- Squad is smooth in time only for equally spaced samples. With unequal
  intervals the control point of a constant-rate record is displaced by
  `|Delta_i - Delta_(i-1)| |w| / 4` and the angular velocity in time jumps by
  the ratio of the two interval lengths, so a record with gaps is better
  resampled or interpolated by the spherical linear rule (whose jump is then
  at least a known one).
- The covariance of a squad attitude depends on up to four samples, and
  the errors of those samples are not interpolated away: at the same time its
  variances are 1.27 to 1.29 times those of the spherical linear rule for one
  record (author's check script `wp02m_numbers.py`, not asserted in the test).
  Most of the increase comes from the control points of the two interval end
  samples; the two outer samples add only 0.13 to 2.1 percent
  (`wp02m_outer.py`). Sample errors must be passed as a joint covariance when
  they are correlated.
- `"not_found_within_budget"` is a limit of the search and `"no_mate"` is the
  only status that says a square has no mate; a seeded list of order-6 squares
  without a mate is not Tarry's result, and a mate of one square says nothing
  about squares that are not isotopic to it.
- Randomising the rows, columns and symbols of a Latin square does not change
  whether it has a mate; to try other squares change them by cycle switches
  (`random_latin_square`), not by relabelling; at a prime order the walk stays
  in the isotopy class of the cyclic square, so it is meant for the even
  orders 10, 14, ...
- The plug-in numerator of the Poisson and exponential e-processes depends on
  the whole path, not on `(n, S_n)`; only `numerator="mixture"` allows the
  exact crossing recursion, and the two numerators give different e-values for
  the same readings (4.28 against 2.93 in section 181), so choose one before
  looking at the data.
- A confidence sequence from a grid narrower than the set is clipped at the
  grid end (`lower_clipped`, `upper_clipped`) and is `nan` where no grid point
  is accepted; widen the grid before reading such an end as a bound.
- An empty running intersection (`running_empty`) means no rate on the grid is
  accepted at every n so far; its ends are `nan`, which is not a bound.
- The limit of an EWMA designed for independent readings (`L sqrt(lambda / (2
  - lambda))`, here 1.13 for 5 percent in 100 readings) is not a limit for
  AR(1) readings: at `phi = 0.5` the same limit signals in 61 percent of
  simulated paths (known parameters), and the variance of the statistic is
  larger by the factor `(1 + a phi) / (1 - a phi)`, 2.33 at `lambda = 0.2`.
- With a Phase I record of 100 readings and `phi = 0.5` the averaged
  false-alarm rate within 100 later readings is 0.162 with the plug-in limit
  and 0.056 with the corrected limit against a target of 0.05 (well-resolved
  curve, five runs), and with 30 readings 0.380 and 0.093: the correction
  removes most of the excess and leaves a remainder of about +0.006 at 100
  readings and more at 30. The standard error of the study is conditional on
  the limit curve; a coarse curve (few grid points, few bootstrap worlds) adds
  noise of the same size, so tabulate on ten or more grid points with
  thousands of worlds. `monitor_steady_ar1` corrects the width for an
  estimated coefficient alone by an additive constant under a run-length
  criterion, which can be negative, so its sign need not agree with this
  multiplier.
- A Box-Jenkins fit is a local minimizer found from the output-error start:
  with a short record, a pole-zero cancellation between `B` and `F` or between
  `C` and `D`, or a poor start, the iteration can be refused or can stop at a
  poor point. Check `last_change`, `f_stable`, `d_stable` and `minimum_phase`,
  and compare the residual variance with that of a smaller model; pass
  `initial` to start elsewhere.
- The prediction errors start from rest, as the simulated output does: the
  first samples of a record that does not start at rest carry a transient, and
  `discard` leaves them out of the criterion but not out of the recursion. The
  AIC, AICc and BIC of `select_box_jenkins_order` compare candidates on one
  common sample and, for a small grid on one record, can pick a larger model
  than the generating one (BIC is the cautious criterion).
- The likelihood-ratio interval of the reversion time can be open: a record that is short against `tau` (or readings that are independent noise) has a profile that never falls by `q / 2`, and the end is returned as `0` or `inf` with `lower_open` or `upper_open` set, as it is when the end lies beyond the search limit (default 0.02 times the smallest gap and 1000 times the span). Read the flags before using an end as a number. The ends come from a search in steps of a factor four, so a dip between two steps is not seen (`ends_verified` checks the excess at each closed end), and the coverage is not nominal on short records (0.92 against 0.95 for 24 seeded records of 40 readings, with the Wald interval at 0.83).
- With `R` unknown, the noise variance and the stationary variance are separated only by the correlation of neighbouring readings. Readings far apart against `tau` fix `sigma^2 + R` and nothing else: the fit often returns `boundary = True` (`R = 0`) and `identified = False` (also when the information has a condition number above 1e3), though not for every record, and `total_variance` is the quantity to use. Even an interior, identified fit of 60 readings gave an interval of `R` from 0.0046 to 0.97 for a true 0.25, and `log R` was estimated low (mean -0.19 over 80 seeded records), so treat `R` from the data as weakly determined unless the readings are dense against `tau`.
- The guard band is the root of the lattice rule of `polyhedron_global_risks`
  at the lattice size and number of copies used, not of the exact risk: the
  reported standard error is the spread of the shifted copies and is not a
  bound, and with 2 copies roots were found 3 to 6.3 times it from another assembly or
  from an exact quadrature, so it is an order of magnitude only. Repeat the search with 16381 points and 8
  copies before relying on more than the first two digits of the parameter, and
  read `parameter_error` as a heuristic. Each risk is an integral in
  `2k - 1` levels, so a search in three components takes tens of seconds at 8
  copies.
- The factor needs a centre inside the base region (the prior mean by default,
  which is refused when it lies outside); the distance is measured
  perpendicular to the faces in the units of the coordinates, so it is the same
  for all faces whatever the length of their normals. A negative distance is the inset of the faces as given (a redundant face that
  touches the region cuts the widened region), not the dilation. The specific
  guard band needs a bounded acceptance region and never widens it: when the base region
  already meets the target it is returned with `binding` false.
- A standard error of a probability is a first-order scale, symmetric and not
  confined to the unit interval, and the averaged probability is a plug-in
  average over a normal approximation, not a posterior: for a few readings,
  and when the noise variance is only weakly identified, neither is a
  calibrated interval. With a noise estimate on its boundary the information
  holds the noise variance, so its uncertainty is not in the result.
- The statistic that compares a break with no break has no chi-square law,
  because the break time is not identified under the null. In 300 seeded null
  histories of one design 11.7 percent exceeded the chi-square(4) 95 percent
  point. Use the bootstrap p-value, which cannot be below `1 / (B + 1)`, and do
  not read the estimated break time as an interval: the profile can have
  several maxima and kinks at the reading times, and a single Fisher-scoring
  run of the two-piece fit can end at a lower stationary point when an
  increment straddles the break. The bootstrap draws readings without noise.
- The second-order result is an expansion in the error scale, not a bound: with
  samples 1.19 rad apart it agrees with a simulation up to a root-mean-square
  error of 0.33 rad per component, differs from a quadrature of the exact map by
  17.2 to 17.4 percent at 0.56 rad (the scale factor 0.5 of the test record) and
  by 28 to 31 percent in simulations at 0.67 rad, so the 20 percent point lies
  between 0.56 and 0.67 rad (one record).
- `curvature_ratio` is not a range diagnostic. It does not see a relative angle
  of the samples near pi: for samples 3.0 rad apart with errors of 0.1 rad it is
  0.0018 while the trace of the simulated covariance is 1.63 against 0.030 for
  the polynomial, because the shorter-arc logarithm flips within a few standard
  deviations of pi. Keep pi minus the relative angle well above a few standard
  deviations of the sample errors; the module has no guard.
- The mean of the interpolated error is not zero for errors that are not small
  and a covariance alone hides it: for the record above the mean shift is of the
  order of 1e-3 rad at 0.33 rad error, which the first-order result reports as
  zero. A plain simulation of the covariance cannot see the second-order
  correction at moderate sample sizes (its relative standard error is about 2
  percent while the correction is 0.2 to 2 percent), so compare the mean and
  the covariance minus the linear part instead.
- A numerator that changes sign needs the sum route, not the cell-end route of `quotient_dependency_free_bounds`, which refuses it. The bounds cover every dependence and may be far wider than the independent quotient (0.575 to 1 against 0.7466 to 0.7584 at `z = 0.6` in the example); they are not an uncertainty statement for the independent case, which `pbox_quotient_infinite` gives.
- The divisor must stay above zero: a p-box built from a lognormal or an exponential law has first left end 0 and is refused, so shift or truncate the divisor on purpose. At `z = 0` the answer is `P(X <= 0)` for every dependence; do not expect it to equal the cell-end routes when the divisor reaches `+inf`, and expect a jump of the bounds across 0 in that case (0.3333 at 0 against 0.2333 at `z = -1e-300` for the lower bound in the example). A threshold that is a float ratio `x0 / y0` is not the exact ratio: the event is decided on the float values, so `z = 1.0 / 3.0` with the ends 1 and 3 is just below 1/3 and the probability is 0, not 1.
- The exchange is a local search of a discrete problem and the G criterion in particular is rugged: on a small enumerable case (8 runs, 4 whole plots, a 3 x 3 candidate grid) the optimum was reached from 4, 1, 3 and 0 of 60 starts for four seeds, so one run can return a design 25 percent worse than the optimum; use many starts and several seeds, and keep the enumeration check for small cases.
- A design whose information is singular is never returned as G- or c-optimal, even when the linear combination of the c criterion is estimable from it, and the continuous maximum of the prediction variance is a value attained at a point (a lower bound of the supremum), not a certified upper bound; compare it with a dense grid.
- The order above the true one is not a nested model in the canonical form: it
  has a common factor in `A`, `Bn` and `Cn`, so its Jacobian is nearly rank
  deficient and its fit can be refused or poorly conditioned (in the study of
  the ADR it was fitted on 38 of 40 records and refused on the stability
  boundary of the predictor on two, and two order-1 fits did not converge in
  150 iterations; at the default tolerance of 1e-10 and `max_iter` of 100 an
  underfitted order is often listed in `failures` rather than scored). Look at `failures`, `last_change` and `min_relative_pivot`
  before trusting a candidate, and read AIC with care: it chose `n = 3` in 5 of
  40 records where BIC chose `n = 2` every time.
- The predictor `A - K C` must be stable, but `A` need not be: `a_stable` reports
  the plant. The prediction errors start from a zero state, so a record that
  does not start at rest carries a transient (`discard` leaves it out of the
  criterion, not out of the recursion). The ARX start is biased for coloured
  noise; pass `initial` if it is refused.
- A cubature rule of degree nine with a negative weight (every stored rule from three
  dimensions on) integrates polynomials exactly, but the covariance of a propagated map
  can come out indefinite. From five dimensions the origin weight is negative, so even a
  positive bump at the mean can get a negative variance (`exp(-|x|^2)` at six dimensions:
  mean -0.0025 against 0.0370, variance -0.0296 against 0.00663) and the degree-seven
  rule is closer; check `has_negative_weight` and `covariance_psd` before a filter uses it.
- The stored rules are one member of a family of solutions (one or two free parameters
  from `n = 3`); an exact degree is a property of the moments, not of the accuracy on a
  non-polynomial map, and the outermost points lie far out (largest coordinate 2.9 to 4.9
  standard deviations, largest distance from the mean up to 5.7 at four dimensions), so a map that grows quickly in the tails is evaluated far from the mean.
- The permutation test of two mean curves is exact (up to the relative 1e-9 tie tolerance) for the null that the two groups have the same distribution, not for equal means alone: with unequal covariances and unequal group sizes its level for equal means can be far from nominal (rejection rate 0.30 at 0.05 for 4 curves of standard deviation 2.0 against 10 of 0.5 in a seeded simulation of the review), and the studentized statistics of `functional_permutation_test` were less distorted (0.18) but not valid either. With equal sizes a relabelling and its complement have the same statistic, so exact p-values are multiples of `2 / C(N, n1)`; the smallest p-value is 1/3 for 2 + 2 curves and 0.1 for 3 + 3, so such groups cannot reject at 0.05.
- The sup-norm and the integrated statistic answer different alternatives (in 200 seeded records of 5 + 5 curves the sup-norm rejected a local shift 0.735 of the time against 0.495 for the integrated statistic, and a broad shift 0.530 against 0.690); choose one before looking at the data, because taking the smaller of the two p-values has no adjustment here. The `weights` of `functional_pca` must be strictly positive and are part of the answer: other weights give other components, and the components are those of the discretized covariance operator, not a smoothed one. `components_for` raises when the retained components (`n_components` below the rank, or eigenvalues dropped by a large `tolerance`) miss the target by more than 1e-9.
- Lot risks of ellipsoidal regions assume the items are independent of one another. A shared batch effect in the true values or a shared calibration error across items is not detected, and the products `P(accept) = prod pa^n` are then wrong. For boxes with an exchangeable correlation use `engineering.risk.lot_global_risks`.
- The lot risks are differences of products of single-item probabilities, so a risk far below the cubature error (the `cubature_error` indicator with `estimate_error=True`) is not resolved, and a narrow reading error against the region needs higher orders: for the three plane items of the guide example the risks at orders (12, 8) and (16, 10) differ by 4.7e-6, and the lot error can be several times the single-item error (orders (6, 4): 9.13e-3 for one item, 1.50e-2 for three).
- The lot guard band is computed on the computed risk. Near `1 - P(conform)` the cubature of a wide acceptance region can overshoot the ceiling, so a scale found there would be wrong; the function refuses with a message to raise the orders (configuration A at orders (8, 5), target 0.99 of the ceiling) instead of returning one.
- The count is the number of checks since the failure, not the index of the
  check in the instrument's life and not the time since the failure; a failure
  in the cell `i` meets the counts `1, 2, ...` at the checks `i, i + 1, ...`.
  The age-dependent model of `aged_checked_cycle` is a different model.
- The detection probability and the lifetime law are separated from check
  histories only through the parametric lifetime and the shape of the
  distribution of the check index. With few checks per item, a short lifetime
  relative to the interval, a detection delay that is short against the spread
  of the lifetime, or a probability near 1 the maximum can run to the boundary
  (reported, with no covariance) and the standard errors of a free table are
  wide; the parameters are refused when the order condition fails.
- A lognormal input is not integrated exactly by the sparse grid even for a
  model that is a low-degree polynomial in the input itself: the exactness is
  in the log. Compare two or three levels, and expect the error to grow with
  `r s` for a power `r` of an input with log spread `s`.
- The raw moments of a beta rule hide the loss of accuracy that occurs when
  `beta` is much smaller than `alpha` (nodes crowding near 1), because the law
  sits near its mean there; check the variance of the rule (the second number
  of `beta_rule_moment_error`). The loss is one-sided: the mirrored pair is
  accurate. Shapes outside `1e-3` to `1e5` are refused as a conservative
  choice, and a `BetaPosterior` with equal ends is the constant.
- A generalized pivotal interval has no coverage guarantee for a difference of
  mean squares or a ratio, and it is random: report `draws` and the Monte
  Carlo standard error of each end next to it. The upper end of a ratio with a
  part variance on few degrees of freedom is long-tailed, so a larger `draws`
  moves it by a visible amount.
- Truncating the component pivots at zero inside the gauge variance and the
  ratios matches the point estimates but, in the simulations of this
  package, covered less than the combination without truncation when the
  operator variance was small (0.92 to 0.96 against 0.94 to 0.96), and every
  miss was at the lower end (the true value below it in 0.05 to 0.07 of the
  studies, above the upper end in at most 0.001): read the upper end as the
  conservative one and the lower end as not a one-sided bound at its nominal
  level. Do not read the three ratios as three independent intervals, they are
  monotone functions of one another.
- The three efficiency factors differ; quote the smallest, not the harmonic
  mean, when a particular kind of comparison matters. A factor of zero makes
  only the contrasts that load that eigenspace inestimable: in a design whose
  blocks are the rows of a grid, pairs in one row are still compared.
- Partial balance is a statement about labelled treatments. Exchanging the
  labels of two cells of a rectangular design can break it, and the check names
  a pair whose concurrence differs from the most common one of its class; when
  fewer than half of the pairs of a class keep their concurrence the rule
  cannot tell which side was changed. A relabelling by a symmetry of the
  scheme (a row swap of the grid) keeps the design valid.
- The pair stored in `offending_pair` is the smallest deviating pair over all
  classes, so it can come from a class without a majority while another class
  has one; read the per-class messages in `violations` when the classes differ.
- The three log-likelihoods must be maxima: the stacked maximum cannot exceed
  the sum of the separate maxima and the null maximum cannot exceed the full
  one. A value that violates this by more than rounding (`1e-9` relative) means
  that an optimiser stopped early, and `stacked_lr_test` raises instead of
  clamping it.
- The estimate `r_m` of the odds is biased upward in small samples (1.48
  against 1.2 at `n = 40` with half of the rows missing and `m = 5` in the
  worked model, from this run's 300 replicates; 1.41 in the reviewer's 3000),
  and the `F` law ignores its uncertainty. The test is conservative at half
  missing: the reviewer's 3000-replicate run (own code) rejected 0.038 (error
  0.0035) of true nulls at nominal 0.05 at `n = 40`, `m = 5`, against 0.0333 in
  this run's 300. Check the size by simulation for a small sample, and treat a
  very large `r_m` as a sign that the imputation model carries most of the
  information.
- A sample with nearly collinear columns is refused alike by `fit_common_mean`
  and `impute_normal_rows` (smallest squared correlation pivot at most
  `1e-12`), not accepted on rounding luck.
- The design is a least-squares fit on the grid you give it, to a target that
  includes the delay and the low-pass; a small residual says the filter follows
  that target, not that the response is right between grid points or above the
  cutoff. Anything the low-pass removes comes back as bias (a 200 Hz component
  that the 130 Hz cutoff removes gives an rms bias of 0.235 against 0.0054 in
  band in the example), so choose the cutoff from the band of the signal.
- A sensor zero near the unit circle does not stop the design, and a zero on
  the circle between grid points is not even noticed: without a low-pass the
  relative residual rises toward one (0.891 on 120 midpoints, 0.973 on 1200 at
  radius 0.999), and the noise gain rises on a fine grid (5.99, 13.2, 16.1 on
  1200 midpoints at radii 0.9, 0.99, 0.999) but not on a coarse one (11.3 then
  7.26 on 120). Read `relative_residual` as well as `noise_gain`, for the grid
  you use. The covariance of the taps is the first-order statement for small
  parameter uncertainty and the sensor parameters are taken independent of the
  data noise.
- A fractional delay cannot be followed near `pi`, where a real response has no
  phase: on an exactly invertible sensor (order 16, 64 midpoints) the relative
  residual is 5e-31 at `d = 3` and 0.0725 at `d = 3.5`; use a low-pass that is
  small near `pi` (0.0021 with a Butterworth cutoff of 2.0, exponent 8). The
  in-band `rms_bias` of the example is the Butterworth passband droop at 90 Hz,
  not a fit error, and the budget is the expected error only when given the
  noise-free record.
- The best rank-`r` map and the best rank-`r` update are different estimators with different risks, and the update is not the safer one: below the number of `delta_i^2` above one its risk carries `delta_i^6` and can be much larger (62.6 against 7.88 at order 1 in the example of the section; 3401 against 31 on the 8 x 8 test problem), although it is not always larger below that order (9.93 against 10.59 for `delta^2 = (5, 1.05, 0.9, 0.89, 0.88, 0.87)`), so compare the two risks of `risk_table()` instead of relying on the `under_resolved` flag.
- The risk is an average over the prior and the noise of the model in the norm of the posterior precision. It is not the error for one data set, and a map that is optimal for the prior given is not optimal for another prior. When two `delta_i` are equal the map at a rank that splits the tie depends on the eigensolver, while the risk does not.
- A shared reading error is not the same as independent errors of the same
  total variance: it makes the readings of a lot err together, which raises the
  probability that the whole lot is accepted and, for three items, nearly
  doubled the consumer's risk in the worked example (0.00948 against 0.00487).
  Do not fold a calibration error into the per-item error of
  `lot_risks_nonnormal`; give it as `common_error`.
- `common_error` is a zero-mean law. A known bias of the instrument is not a
  common error: move the acceptance limits by it instead. The reported
  `common_tail_mass` is the mass of the law left out of the grid, a bound on the
  truncation error only; for a heavy-tailed common error (Student-t with 2.5
  degrees of freedom) the panel quadrature error of the default grid, about
  1e-10, is 1000 times larger. `halving_difference` is an estimate of the
  discretisation error and not a bound, so set `halving=True` when the item
  error is rectangular or the common error has heavy tails.
- A lot risk of three or more correlated items is a difference of rectangle
  probabilities that have few nodes per level at the default size (13 for three
  items). Where a difference is not above its stated error `lot_global_risks`
  returns the sum of the probabilities of the disjoint regions instead: for
  three items with guard bands (`rho = 0.5`, error sd 0.25 and error correlation
  0.36) the consumer's risk is 0.00036887 against 0.00036881 by the shared-error
  route, where the difference alone gave 0.000278, and the call takes about
  eight times as long. Its error estimate is 3.7e-3, ten times the risk: it
  compares two rules of few nodes and is not a relative accuracy. Raise
  `max_evaluations` when the estimate matters (4,000,000 gives 3.2e-5 and agrees
  with the shared-error route to 1.7e-9).
- A fit with `converged = False` is not a fit with a large standard error: a score is not small, the information is not positive definite or the variance sits at an edge of `[1e-5, 1e3]`. Read `notes` before using `theta`. When all the records of a group are alike and the groups differ completely, the likelihood keeps rising with the variance and the estimate runs to the edge.
- The inverse Gaussian and the gamma frailty with the same variance give nearly the same likelihood for a small `theta` (their transforms differ by `-theta^2 H^3 / 6` in the logarithm), so a log-likelihood difference between the two fits is a description of one data set, not evidence for a law; the models are not nested and `compare_frailty_laws` makes no test.
- The slope of a covariate-dependent variance is identified only when the covariate varies across the groups, and `a` is the log variance at `x = 0`: centre the covariate. Only the gamma law has a covariate-dependent variance here. In the block the fitted slope 2.01 and `variance(1.0)` 2.31 are from one seed and sit 1.8 standard errors above the simulated 0.9 and 1.23; over 100 sets of the same design the mean slope was 1.131 (Monte Carlo error 0.058) against 0.9 (seed 4242), so a slope estimate at 50 groups of four records is biased upward by about 0.23 (about 4 Monte Carlo errors; the standard error was calibrated, 0.576 against 0.559) and should not be read to better than that.
- The marginal likelihood is refused for groups of about 10 or more interval records on checks every 0.5 (and the gamma one for about 7), however small the data set: split large lots or merge intervals.
- A Gaussian copula with a polynomial model is exact only for normal inputs:
  for gamma, beta, uniform and Student t inputs the rule is an approximation
  that converges with the level and not at the rate of the independent rules, so
  compare two or three levels (a bounded uniform input is the slowest, and the
  result of `R = I` is not that of `propagate_mixed_sparse_grid`). The matrix
  controls the correlation of the normal scores and the rank correlation, not
  the Pearson correlation of the inputs (0.585 for the gamma and beta inputs of
  section 203 at `r = 0.6`). A Student t input with `2 < nu <= 4` returns a
  number although moments of order `nu` and above do not exist.
- The correlation matrix is checked, not repaired: a singular matrix (a
  correlation of one), an asymmetric one or one whose diagonal is not one is
  refused, a boolean entry is a type error, and a Student t input with two or
  fewer degrees of freedom is refused because its variance must be finite.
- A cubic calibration curve that is not monotone over the calibrated range gives a reading with several roots: `cubic_gain_inverse_prediction` returns the one nearest the linear start and lists the others in `alternatives`, and the first-order covariance holds at the returned point only, so check `unique` (it is false when the scan was truncated by `n_starts`, did not converge, found the estimate outside the range, used fewer than five grid points per quantity, or ended at a minimum with a non-zero residual) and pass `start` when the intended branch is known; a root outside the calibrated range is not searched for.
- Terms of high degree on a range far from zero give small pivots (1.4e-6 for a line, a cube and an offset on 13 equally spaced standards from 10 to 11): the fit is accepted but poorly conditioned, and centring the reference vectors first raises the pivots; a design whose smallest pivot is at or below `rank_tolerance` is refused.
- The known shape or size is part of the model: a gamma process with the wrong `k` or a negative binomial process with the wrong `r` keeps its error bound only if the readings really have that shape or size; the tests do not examine a misspecified shape or size, so fix them from design knowledge, not from the readings being tested.
- With a large size the prior of the negative binomial process has to scale with the size. With the default Beta(1, 1) prior the plug-in's first step puts the success probability at 1/2 while the data say it is near 1, so the e-value starts about `r log 2` below zero and the process is not useful (`r` 1e6, true mean 3 against 2, 100 readings, 300 sequences, seed 5: rejection rate 0 with the default prior and 0.99 with `a = r`). Validity is not affected, only power.
- The negative binomial null is on the mean, but the likelihood is in the success probability, which falls as the mean rises: `alternative="greater"` (null `mu <= mu_0`) keeps the larger of the free success probability and `r / (r + mu_0)` as the null maximiser. Section 205 shows the same data giving 4.04 for `"greater"` and -0.43 for `"less"`.
- The 95% interval of a quantile derivative covers only about 0.93 (0.9285 with 1500 draws, 3.7 Monte Carlo standard errors below 0.95): about half of the shortfall is the kernel bias and the rest is the variation of the estimated standard error from run to run. The standard error assumes independent draws and leaves out the kernel bias of the density at the quantile; thin a chain before using it, and treat the 0.05 and 0.95 quantiles of a small sample (a few thousand draws) as rough, because the kernel rule is made for the whole density, its relative bias is about +1.3% at the 0.9 quantile of a normal posterior with 1500 draws, and the derivative inherits it (it is divided by the density).
- A quantile derivative is per unit of the perturbation parameter and first order: for a power of 1.5 instead of 1 use `perturbed_quantile` with the exact reweighting. In the gamma example of the tests (0.9 quantile, `a = 1.05`) the exact derivative predicts -0.0544 for an exact change of -0.0533, the difference 0.0011 being the second-order term; the estimated derivative predicts -0.0564, a further 0.0020 away, which is its sampling error (one standard error times the step is 0.0024).
- A lot of `n` items is not `n` times the risk of one item: the acceptance and
  conformance probabilities are powers, and the risks are differences of those
  powers, so a producer's risk that is small for one item grows quickly with the
  lot size. The reported error is `n p^(n-1)` times the single-item error
  (first order), so it can be far below `n e`; a risk well below its error is
  not resolved, and the remedy is to lower the single-item error `e` with
  `lattice_points=16381` or more `lattice_copies`. The first-order error is a
  linearisation and is not reliable when `(n - 1) e` is not small against `p`.
- The routine assumes independent items. A shared batch effect (a common shift
  of the true values) or a shared calibration error makes the products wrong,
  and nothing in the call detects it; use `lot_global_risks` (boxes with an
  exchangeable correlation) or `lot_risks_common_error` when the dependence is
  of that kind.
- A group of wide intervals converges slowly under the quadrature. Four intervals such as `(0, 6]`, `(1, 5]`, `(0, 3]` and `(2, 6]` need 128 nodes at `theta = 0.6` (a group of 12 narrow intervals needs 32, and the order grows with the number of intervals: 64 for 40, 128 for 80, 256 for 320, a refusal for 400), and two groups of two and three of them at `theta = 50` leave the error estimate at 1.43e-6 at 256 nodes, so the call is refused; for a few wide intervals the closed form of the shared gamma frailty is exact and cheaper. The error estimate is the difference of two orders, a heuristic about the lower rule that was larger than the true error in every case the tests examine, not a bound.
- The score in `log theta` is a five-point difference of the quadrature log-likelihood, so a fit costs about five likelihood evaluations per score and about 3 s for 16 groups of 12 records on Python 3.12. A variance that runs to the upper edge of the search range (two groups of four identical records give `theta = 1e3`) is reported with `converged = False` and notes, not as an estimate; with groups of one record the variance is identified only through the shape of the marginal law (a Burr XII law for the Weibull baseline), weakly and by the parametric form, while groups of two or more records identify it through the dependence within a group. A tolerance below about 1e-13 cannot be met, because the estimate has a rounding floor of that size.
- The `covariance` of `separate_covariance_fit` treats the estimated weights as known: with few replicates per standard it is too small (a slope variance 2 to 5 times too small at 3 to 5 replicates in the studied design), so its intervals undercover. Use many replicates per standard, or treat the intervals as optimistic.
- Pooling the sample covariances is right only for equal covariances. `equal_covariance_test` helps but does not prove equality, and the covariance after pooling after a non-rejection is not corrected for that choice.
- A shared reading error is not the same as a larger independent reading error: the lot of `n` items with the shared variance added to each item's error gives a different acceptance probability and consumer's risk (0.014000 against 0.013399 in section 210), because the expectation over `u` of a power is not the power of the expectation. Use `polytope_lot_risks_shared_error` when one instrument reads the whole lot.
- The rank of the shared covariance, not the number of components, sets the cost: a rank 3 `Su` at order 8 needs 512 + 343 single-item calls per group, each of seconds in several components. A direction below `1e-12` of the largest variance counts as zero, so a matrix nearly singular at that level is decided by the threshold. The two reported quadrature errors are differences between orders and not bounds.
- The bootstrap p-value is for the fitted null model with estimated parameters, and a replicate whose refit fails counts as an exceedance (`n_failed`; 24.3 % of the replicates, over both directions, failed for gamma data with `theta = 3` in the study, mostly inverse Gaussian fits at the edge `theta = 1e3`). At a large `theta` with few groups the failure rule, not the data, often decides the outcome: when `min_p_from_failures = (1 + n_failed) / (B + 1)` exceeds the level, no rejection is possible. With a small variance the two laws agree to first order in `theta` and neither null is rejected.
- `B` is the size of each direction and the smallest p-value is `1 / (B + 1)`; a level of 0.05 needs `B >= 19` (the minimum accepted) and 0.01 needs 99. The two tests are separate: both can reject, both can fail to reject, and a null that is not rejected is not shown to be true.
- The covariance returned by `separate_covariance_fit` treats the estimated weights as known and is too small at few replicates; `separate_covariance_bootstrap` gives a larger, random estimate whose own error is reported, but at three to ten replicates its region still covers below the nominal level.
- A bootstrap covariance depends on `n_boot` and the seed: quote `variance_mcse` with it, and do not compare two runs with different seeds as if they were exact.
- A correlation of the true values between items (a batch effect) is not the
  same as a larger process variance: the independent-item lot with `Sg` added to
  the process variance has the same item marginals but a different lot risk;
  use `polytope_lot_risks_exchangeable` when the offset is common to the lot.
- The rank of `Sg` is at most 3 and the rule costs `G (order**r + (order-1)**r)`
  single-item calls; the reported quadrature error is the difference between two
  orders, not a bound, and only a lot effect of one covariance for every group
  is provided. When `Sg` is much larger than `Sq` the two-order estimate can understate the error (reviewer's case `Sq` = 0.01, `Sg` = 0.25, 5 items, order 20: true error 6.5e-4 against a reported 2.0e-4; order 30 covered it).

# Measurement, Calibration and Conformity

## 1. A measurement result is more than a number

A recorded indication is what the instrument showed; a measurement result is
the value attributed to the measurand together with its uncertainty
([REF-JCGM-200-2012], entries 2.9 and 4.1). Between the two sit a unit, a
calibration and a model of where the uncertainty comes from. The
`probstat.measurement` package keeps these pieces apart: the raw indication is
never overwritten, a missing cell stays missing, and every conversion or
correction is an explicit step.

## 2. Units are metadata with explicit conversion

A unit has a dimension, a kind and an affine map to its coherent SI unit
([EQ-MEAS-UNIT-001]). Two units of one dimension may still be different kinds:
an absolute temperature and a temperature difference, or energy and torque.
Conversion between kinds is refused.

```python
from probstat.foundations import convert_covariance, convert_value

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
from probstat.uq import MeasurementSource, SourceGraph, SourceObservation, SourceScope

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
entry 2.39). The ladder in `probstat.measurement` goes from exact references
(`ols_line`, [EQ-MEAS-CAL-001]) to errors in both variables with a known
variance ratio (`deming_line`, [EQ-MEAS-CAL-002]) and to point-by-point
uncertainties with optional correlation (`york_line`, [EQ-MEAS-CAL-003]).

The York fit of Pearson's data with York's weights is the standard test case
([REF-CANTRELL-2008]):

```python
import math
from probstat.measurement import york_line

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
from probstat.measurement import inverse_prediction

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
from probstat.risk import conformance_probability, decide_conformity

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
from probstat.risk import effective_noise_variance, normal_value_of_information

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
[REF-STEVENS-1946]). `probstat.foundations.meaningfulness` returns a warning,
not a prohibition ([REF-VELLEMAN-WILKINSON-1993]):

```python
from probstat.foundations import meaningfulness

meaningfulness("mean", "ordinal").meaningful
# False
meaningfulness("median", "ordinal").meaningful
# True
```

## 8. One campaign, one report

`probstat.design.randomized_run_order` gives a seeded, replicated run plan;
`probstat.measurement.read_indications_csv` imports the indications with their
source identifiers; `probstat.workflow.calibration_report` combines plan,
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
from probstat.measurement import fieller_set, poisson_critical_count, polynomial_calibration
from probstat.risk import global_conformity_risks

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
from probstat.distributions import LogNormal
from probstat.measurement import (
    chi_square_from_rmsr,
    information_criteria,
    logistic_ratio_fit,
    origin_line_fit,
    origin_line_posterior,
    poisson_jeffreys_posterior,
)
from probstat.risk import global_conformity_risks_relative_noise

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
from probstat.measurement import bland_altman, concordance_correlation, crossed_gauge_study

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

`probstat.uq` evaluates the inputs and propagates them through the model.
Type A and Type B evaluations and the Welch-Satterthwaite degrees of freedom
follow the GUM ([EQ-MEAS-GUM-001], [EQ-MEAS-GUM-002]). `propagate_gum`
returns the full output covariance with the derivative method named
([EQ-MEAS-GUM-003]): exact forward-mode derivatives by default, or steps of
one standard uncertainty.

```python
import math

from probstat.uq import (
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

from probstat.distributions import StudentT, Uniform
from probstat.numerics import admath
from probstat.uq import (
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
from probstat.measurement import Quantizer, resolution_assessment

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
from probstat.measurement import (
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
from probstat.foundations import TimeScale, TimeStamp, elapsed_seconds, parse_unit, power_level_db
from probstat.measurement import MeasurementProcedure, variance_shares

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

A measured series is not a list of independent readings. `probstat.measurement`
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

from probstat.measurement import (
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
its uncertainty? `probstat.measurement` answers the first with named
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
from probstat.measurement import (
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
errors are independent. `probstat.measurement` therefore offers both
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
from probstat.measurement import (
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
from probstat.design import (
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
from probstat.measurement import (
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
from probstat.measurement import (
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
used to import a concrete class. `probstat.foundations` now names the shared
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
from probstat.foundations import (
    CovarianceLike,
    covariance_capabilities,
    observation_capabilities,
)
from probstat.linalg import DiagonalCovariance, LowRankPlusDiagonalCovariance
from probstat.uq import (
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
from probstat.measurement import (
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
from probstat.foundations import ScaleType
from probstat.foundations.timescales import TimeScale
from probstat.measurement import (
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
module `measurement.proficiency` keeps them apart. Algorithm A of ISO 13528 gives a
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
from probstat.measurement import (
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

`probstat.measurement.spectral` adds to the kernels of section 15. For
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
from probstat.measurement import (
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
from probstat.measurement import (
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
from probstat.measurement import (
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
from probstat.design import (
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
from probstat.workflow import CampaignBudget, ExperimentCampaign, QCPolicy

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
from probstat.aerospace import (
    GyroStarTrackerModel,
    allan_model_variance,
    steady_state_attitude_closed_form,
)
from probstat.measurement import (
    gls_fusion_from_source_graph,
    heater_step_response,
    stability_suite,
    tilt_uncertainty,
)
from probstat.uq import (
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
`probstat.uq.bayesian_type_a` names the evaluation (the reference prior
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
from probstat.risk import (
    beta_binomial_optimal_sample_size,
    beta_binomial_value_of_information,
    lognormal_value_of_information,
    normal_prior_value_of_information,
)
from probstat.uq import (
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
from probstat.design import (
    DiscriminationModel,
    best_discriminating_design,
    constant_shift_divergence,
    discrimination_score,
    gaussian_selection_probability,
    quantized_discrimination,
    simulate_correct_selection,
    t_criterion,
)
from probstat.measurement import (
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

## 33. How the numbers in this guide are checked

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

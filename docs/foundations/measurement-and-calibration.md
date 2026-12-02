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

## Common pitfalls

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

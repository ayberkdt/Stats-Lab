# Cost Analysis: Life-Cycle Cost, Cost Risk, and Maintenance Economics

`uncertis.engineering.cost` covers the cost side of systems engineering: discounting,
life-cycle cost (LCC) models, cost-risk analysis with S-curves and reserves,
learning curves, preventive-maintenance optimisation, spare provisioning, and
the cost of unreliability. The package plugs into the rest of the library:
an LCC model becomes a `ProbabilisticModel`, so `UQStudy` can propagate it and
rank the cost drivers by Sobol indices. Reliability parameters estimated in
`uncertis.engineering.reliability.data` can enter as epistemic inputs.

All numbers below were produced by the library and, where marked, are checked
in `tests/test_cost_analysis.py`. Independent oracles (SciPy, closed forms,
brute-force sums) are listed in ADR-0062.

## 1. Time value of money

| Quantity | Formula | Function |
|---|---|---|
| Discount factor | `(1 + r)^-t` or `exp(-r t)` [EQ-COST-DISC-001] | `discount_factor` |
| NPV | `sum_k CF_k DF(t_k)` [EQ-COST-DISC-002] | `net_present_value` |
| Annuity factor | `(1 - (1 + r)^-n) / r` [EQ-COST-ANN-001] | `annuity_factor` |
| Capital recovery, EAC | `PV r / (1 - (1 + r)^-n)` | `capital_recovery_factor`, `equivalent_annual_cost` |
| Fisher | `(1 + n) = (1 + r)(1 + i)` [EQ-COST-FISHER-001] | `real_rate`, `nominal_rate` |
| Escalation | `A_0 (1 + e)^t` [EQ-COST-ESC-001] | `escalate` |

**Real or nominal, never both.** Discount constant-currency (base-year)
amounts with a real rate. Then-year amounts that include inflation are
discounted with the nominal rate. The Fisher relation is applied exactly;
`nominal - inflation` is only a first-order approximation. Equivalent annual
cost compares alternatives with unequal lives if each is renewed like for
like.

## 2. Life-cycle cost model

A `CostElement` is one line of the cost breakdown structure. Its value `X` is
fixed or has a continuous law, and its *profile* `((t, m), ...)` says when it
is paid. Helper constructors build the usual shapes:

```python
from uncertis.engineering.cost import CostElement, LifeCycleCostModel
from uncertis.stats.distributions import LogNormal, Normal

model = LifeCycleCostModel(
    (
        CostElement.spread("development", Normal(1000, 100), {0: 0.4, 1: 0.6},
                           category="research_development"),
        CostElement.one_time("production", LogNormal(6.0, 0.2), 2, category="acquisition"),
        CostElement.recurring("operations", Normal(50, 5), 3, 7, escalation=0.02,
                              category="operation"),
        CostElement.one_time("disposal", 80.0, 8, category="disposal"),
    ),
    discount_rate=0.05,
)
breakdown = model.deterministic()
```

Present value 1615.34 (undiscounted 1767.71). By category: research and
development 971.43, acquisition 373.31, operation 216.45, disposal 54.15
(tested against a hand-built cash-flow sum).

**Linearity.** Every total equals `sum_i a_i X_i` with
`a_i = sum_k m_ik DF(t_ik)` [EQ-COST-LCC-001]. Evaluating at the element means
therefore gives the **exact expected LCC**, not a percentile. The variance
of the total is exactly `a' Sigma a`, which `model.moments(rho)` returns.

**Integration.** `model.as_probabilistic_model(rho)` returns a
`ProbabilisticModel` with QoIs `lcc_present_value`, `lcc_undiscounted` and
`pv_<category>`. Fixed elements become fixed parameters. Correlations are
Pearson by default; the Nataf transform finds the matching Gaussian-copula
matrix. Pass `kind="latent"` to give the copula matrix directly. In the test
suite, `UQStudy.sensitivity` on such a model recovers the exact first-order
Sobol indices `a_i^2 sigma_i^2 / Var` of the linear total.

## 3. Cost-risk analysis (NASA CEH v4.0 practice)

`cost_risk_analysis(elements, rho)` (or `life_cycle_cost_risk(model, rho)`)
reports two S-curves:

1. **Method of moments.** The mean `sum a_i mu_i` and the variance
   `sum_ij a_i a_j rho_ij sigma_i sigma_j` are exact [EQ-COST-MOM-001]. A
   lognormal (default) or normal total with these moments is *assumed*
   [EQ-COST-MOM-002]. Its percentiles are an approximation.
2. **Monte Carlo.** The elements are sampled jointly through `JointInput`,
   with their own marginals and a Gaussian copula calibrated to the same
   Pearson correlations. Percentiles are sample quantiles
   [EQ-COST-SCURVE-001].

The result also gives the *independent* counterpart and the contingency
`quantile - point estimate` at each level.

Worked example (the model above, `rho = [[1, .5, 0], [.5, 1, .3], [0, .3, 1]]`,
20 000 samples, seed 2026, point estimate = deterministic 1615.34):

| Level | Analytic (lognormal) | Analytic, correlation ignored | Monte Carlo | Contingency (MC) |
|---|---|---|---|---|
| P50 | 1607.99 | 1610.54 | 1609.53 | -5.81 |
| P70 | 1690.56 | 1677.06 | 1689.39 | 74.05 |
| P80 | 1742.55 | 1718.63 | 1740.44 | 125.10 |
| P90 | 1817.30 | 1778.00 | 1810.59 | 195.25 |

The standard deviation is 154.59 with correlation and 124.87 without. Ignoring
correlation would understate the spread by 19.2 % and the P80 reserve by about
24. With five identical `LogNormal(3, 0.4)` elements (mean 21.76 each) and
pairwise correlation 0.3, the standard deviation is 30.06 against 20.27
independent, and the Monte Carlo P80 (20 000 samples, seed 1) is 132.20
against 125.01. **Omitting correlation
understates the reserve.** The result therefore carries a note in `notes`
whenever no correlation is supplied (no Python warning is raised).

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/cost-risk-s-curve-dark.png"><img alt="Cumulative probability of the life-cycle cost from Monte Carlo, the moment-matched lognormal, and the independent approximation" src="../images/guides/cost-risk-s-curve.png"></picture>

*The correlated Monte Carlo S-curve and the moment-matched lognormal agree; ignoring correlation steepens the curve and puts the P80 budget at 1718.63 instead of 1740.44, so the P80 reserve over the point estimate 1615.34 falls from 125.10 by about a sixth.*

For normal elements the total is exactly normal. The test suite checks that
the analytic quantiles equal `scipy.stats.norm` to 1e-6. It also checks that
the Monte Carlo quantiles lie within four quantile standard errors.

**Joint cost and schedule confidence (JCL).**
`joint_confidence_level(costs, schedules, C, S)` estimates
`P(cost <= C and schedule <= S)` from paired samples [EQ-COST-JCL-001].
`cost_for_joint_confidence` returns the smallest budget that reaches a JCL
for a given schedule. It returns `None` when the schedule alone makes the
level unreachable. The samples must come from one joint simulation, so that
the cost-schedule dependence is kept.

## 4. Learning curves

The power law `Y = T_1 x^b` uses `b = log2(slope)` [EQ-COST-LEARN-001]:

- **Crawford (unit)**: `Y` is the unit cost; lot costs are exact sums.
- **Wright (cumulative average)**: `Y` is the average of the first `n` units.
  The total is `T_1 n^(b+1)` and lot costs are differences of totals
  [EQ-COST-LEARN-002].

For an 85 % curve with `T_1 = 1000`: units 1-100 cost 43 753.87 under unit
theory and 33 967.96 under cumulative-average theory. The midpoint
approximation [EQ-COST-LEARN-003] gives 9974.99 for the lot of units 11-30
(exact 9974.60, relative error 3.9e-5, lot midpoint 19.433). For the first lot
(units 1-10) the error rises to 2.6e-3. The approximation is always returned
next to the exact sum and labelled as an approximation.

## 5. Maintenance optimisation

All policies minimise the long-run expected cost per unit time from the
renewal-reward theorem (Barlow and Proschan 1965). Results report
`finite_optimum`, the interval, the cost rate, the run-to-failure rate
`c_f / MTTF`, and the savings.

| Policy | Cost rate | Function |
|---|---|---|
| Age replacement | `(c_p R(T) + c_f F(T)) / int_0^T R` [EQ-COST-AGE-001] | `optimize_age_replacement` |
| Block replacement | `(c_p + c_f M(T)) / T` [EQ-COST-BLOCK-001] | `optimize_block_replacement` |
| Minimal repair + overhaul | `(c_p + c_m Lambda(T)) / T` [EQ-COST-MINREP-001] | `minimal_repair_overhaul`, `optimize_periodic_overhaul` |
| Corrective cost | `c int_0^H w(t) e^{-rt} dt` [EQ-COST-CORR-001] | `expected_corrective_cost` |

- **Age replacement** first scans a log grid, then refines with Brent's
  method. For Weibull(shape 2, scale 1) with `c_p = 1`, `c_f = 10` it gives
  `T* = 0.3364512` and `C* = 6.0561214`. SciPy gives `0.336451191` from the
  optimality condition `h(T) int_0^T R - F(T) = c_p / (c_f - c_p)`. With an
  **exponential** lifetime the rate decreases monotonically, and the result
  reports *no finite optimum*. The same holds for any non-increasing hazard.
- **Block replacement** solves the renewal equation numerically with Xie's
  trapezoidal Riemann-Stieltjes scheme [EQ-COST-RENEW-001]. The result
  carries a step-halving error estimate. Checks: `M(t) = lambda t` for the
  exponential and `M(t) = t/2 - 1/4 + exp(-2t)/4` for Erlang-2, both to about
  1e-5. The optimum sits on the renewal grid and is refined by a parabola;
  `resolution` reports the grid step.
- **Minimal repair** with the power-law process gives
  `T* = eta (c_p / ((beta - 1) c_m))^(1/beta)`. For `beta = 2.5`,
  `eta = 100`, `c_p = 5000` and `c_m = 800`: `T* = 176.976`,
  `C* = 47.087`. The general numeric optimiser reproduces this.

Weibull(2.5, 1000) with `c_p = 1000` and `c_f = 10 000`: age replacement at
354.6 h costs 4.751 per hour, block replacement at about 349 h costs 4.868 per
hour, and run-to-failure costs 11.271 per hour.

<picture><source media="(prefers-color-scheme: dark)" srcset="../images/guides/cost-age-replacement-dark.png"><img alt="Long-run cost rate of age replacement against the replacement age with the optimum and the run-to-failure rate" src="../images/guides/cost-age-replacement.png"></picture>

*Replacing too early pays the preventive cost too often and replacing too late pays for failures: the minimum at 354.6 h costs 4.751 per hour, 58% less than the run-to-failure rate 11.271 that the curve approaches for long intervals.*

## 6. Spare parts

Demand in a period is `Poisson(lambda n T)` [EQ-COST-SPARE-001]. The
expected backorders use the exact identity
`EBO(s) = mu P(D >= s) - s P(D >= s + 1)` [EQ-COST-SPARE-002]. The plan
`s c_u + c_b EBO(s)` is convex, and its optimum is the critical fractile
`P(D <= s) >= 1 - c_u / c_b` [EQ-COST-SPARE-003].

Example: 8 units, `lambda = 1e-4 /h`, 4000 h, so `mu = 3.2`. A 95 %
protection level needs 6 spares (protection 0.9554, EBO 0.0696). With
`c_u = 100` and `c_b = 2000` the optimum is also 6, at total cost 739.18.
These values match `scipy.stats.poisson` to 1e-12.

## 7. Cost of unreliability and trade-offs

`cost_of_unreliability` gives the present value of the expected cost of
failure modes with constant frequencies, `sum lambda_i C_i (1 - e^{-rH})/r`.
This is exact by Campbell's theorem [EQ-COST-UNREL-001].
`compare_alternatives` ranks designs by LCC plus risk cost.
`reliability_decision_problem` builds a `engineering.risk.DecisionProblem` across
failure-rate scenarios. Its EVPI is the most it is worth paying to learn
which scenario holds, for example through a test programme.

## Assumptions and limitations

- The cost totals are linear in the element values. Nonlinear cost models,
  such as cost-estimating relationships with uncertain exponents, should be
  wrapped as a custom `ProbabilisticModel` and propagated.
- The analytic S-curve is a moment-matched approximation. Use Monte Carlo
  for the tails. The Gaussian copula has no tail dependence.
- A Pearson correlation matrix must be attainable for the chosen marginals
  (the Nataf transform raises an error otherwise), and the implied latent
  matrix must be positive definite.
- The maintenance models assume negligible repair times, constant costs, a
  known lifetime law, and a single component. The block-replacement optimum
  is resolved only to the renewal-grid step.
- The spares model is single-item, single-echelon, and has no repair within
  the period.

## Common pitfalls

- **Fisher, not subtraction.** `real_rate(nominal, inflation)` is exact;
  `nominal - inflation` is only first order.
- **Missing correlation is reported, not raised.** Without `correlation`,
  `cost_risk_analysis` treats the elements as independent and says so only in
  `notes`.
- **Two learning theories.** `LearningCurve` defaults to `theory="unit"`
  (Crawford). The same slope under `"cumulative_average"` (Wright) gives a
  much smaller total.
- **No finite optimum is a valid answer.** With a non-increasing hazard
  `optimize_age_replacement` returns `finite_optimum=False`: run to failure.
- **The contingency is relative to the point estimate.** Without
  `point_estimate=` the point estimate is the mean total.

```python
from uncertis.engineering.cost import LearningCurve, cost_risk_analysis, optimize_age_replacement, real_rate
from uncertis.stats.distributions import Exponential, Normal
from uncertis.uq.modeling import RandomInput

round(real_rate(0.07, 0.03), 6)                      # 0.038835, not 0.04
result = cost_risk_analysis(
    [RandomInput("a", Normal(100, 10)), RandomInput("b", Normal(50, 5))],
    samples=2000, seed=1,
)
any("No correlation was supplied" in note for note in result.notes)   # True
result.point_estimate                                # 150.0, the mean total
round(LearningCurve(1000, 0.85).cumulative_cost(100), 2)              # 43753.87
round(LearningCurve(1000, 0.85, "cumulative_average").cumulative_cost(100), 2)   # 33967.96
optimize_age_replacement(Exponential(0.01), 1.0, 10.0).finite_optimum   # False
```

## Schedule risk and joint cost-schedule confidence

`cost_risk_analysis` gives a cost S-curve and `joint_confidence_level` scores a
(cost, date) pair, but both need paired samples that something has to produce.
`ActivityNetwork` is that source: an activity-on-node network whose durations
are numbers or laws from `uncertis.stats.distributions`, with finish-to-start (the
default), start-to-start (`"SS"`) and finish-to-finish (`"FF"`) relations and
optional lags. A cycle is rejected with its name (`a -> b -> a`).

- `critical_path` is the deterministic method: early and late dates, total
  and free float, and every critical path.
- `pert_estimate` is the classical approximation: mean and variance summed
  along one critical path, a normal completion time. For a series
  of independent activities the mean and variance are exact (the normal law
  only when the activities are normal); it is optimistic wherever paths merge, because the
  expected maximum of two paths exceeds the larger expected path.
- `simulate_schedule` samples every duration (optionally through a Gaussian
  copula on the normal scores, `correlation=`), adds discrete
  `ScheduleRiskEvent` records built on `Risk`, and reports the completion
  quantiles with distribution-free intervals, `probability_by` with an exact
  Clopper-Pearson interval, and per activity the criticality index,
  cruciality (correlation of its duration with the completion time) and the
  schedule sensitivity index.
- `cost_schedule_samples` loads cost: a time-independent cost per activity, a
  burn rate times the sampled duration, and a project rate times the sampled
  completion time. `joint_cost_schedule_confidence` and
  `cost_schedule_frontier` hand the pairs to the joint confidence functions.

**The joint confidence of a pair is at most the smaller marginal.** The example
below has two parallel builds. The date that the schedule meets with 70 %
confidence and the cost that an independent cost element meets with 70 %
confidence meet *both* targets only about 49 % of the time (0.7 x 0.7); with
cost that grows with duration (a burn rate) the joint value is higher than
the product but still never above the smaller marginal. A frontier at a
stated joint confidence therefore needs a cost and a date that each have a
higher marginal confidence.

```python
from uncertis.engineering.cost import (
    Activity, ActivityNetwork, cost_schedule_frontier, cost_schedule_samples,
    critical_path, joint_cost_schedule_confidence, simulate_schedule,
)
from uncertis.stats.distributions import Normal, Uniform

network = ActivityNetwork((
    Activity("design", 10),
    Activity("build_a", Uniform(8, 14), ("design",)),
    Activity("build_b", Uniform(8, 14), ("design",)),
    Activity("test", 5, ("build_a", "build_b")),
))
critical_path(network).duration                      # 26.0
len(critical_path(network).critical_paths)           # 2
result = simulate_schedule(network, samples=4000, seed=1)
round(result.pert.mean, 1)                           # 26.0, PERT keeps one path
round(result.mean, 1)                                # 27.0, closed form below
round(result.activity("build_a").criticality, 1)     # 0.5
deadline = result.quantile(0.7).estimate
pairs = cost_schedule_samples(result, fixed_costs={"build_a": Normal(500, 50)}, seed=2)
joint = joint_cost_schedule_confidence(pairs, 526.2, deadline)
round(joint.cost_only, 1), round(joint.schedule_only, 1)   # (0.7, 0.7)
round(joint.joint, 2)                                # 0.49
round(cost_schedule_frontier(pairs, 0.7).points[0].cost_confidence, 1)   # 1.0
```

The simulated mean is the closed-form value 27: the maximum of two
independent Uniform(8, 14) durations has mean `8 + 6 * 2/3 = 12`, plus the
fixed 10 and 5. PERT reports 26 and cannot see the gap.

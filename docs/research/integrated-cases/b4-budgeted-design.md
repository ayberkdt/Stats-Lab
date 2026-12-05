# Case B4: uncertainty-aware design under a computational budget

A study, not a library API. Code: `benchmarks/case_b4_budgeted_design.py`;
stored report: `benchmarks/results/case_b4_budgeted_design.json` (schema
version 1); fast test: `tests/test_case_b4_budgeted_design.py`; decision
record: ADR-0436. Command:

    python benchmarks/case_b4_budgeted_design.py

The full run takes about six minutes (Python 3.12, one core), most of it the
confidence-sequence replicates. Every input is synthetic and generic; nothing
here validates a physical system.

## Problems

One decision `x`, a cooling resource, lowers a component's temperature
excess over its limit. The margin `Y` (kelvin above the limit) is negative
when the component is safe; the loss is `L = c x + w max(Y, 0)`.

| | A (analytic) | S (simulator-like) |
|---|---|---|
| margin | `Y = 6 + xi - 1.5 x` | `Y = theta - 25`, `(0.8 + x) theta + 0.01 theta^2 = Q` |
| input | `xi ~ N(0, 3^2)` K | `Q` lognormal, median 40 W, log-sd 0.25 |
| decision | `x` in [0, 20] W | `x` in [0, 6] W/K |
| cost, penalty | `c = 0.5` per W, `w = 2` per K | `c = 2` per W/K, `w = 1` per K |
| model call | one evaluation of `Y` | one counted Newton solve |

Objectives, each defined separately: `deterministic` (nominal input),
`saa_mean` (sample average of `L`), `cvar` (CVaR at level 0.9 of `L`),
`chance` (minimum `x` with at most `floor(0.02 N)` failing scenarios of `N`).
Problem A also has `robust_box` (the margin is nonpositive on `|xi| <= 2
sigma`; a set, not a probability) and `gauss_plugin` (Gaussian chance
constraint with moments estimated from the batch). Problem A has a closed
form for every optimum (ADR-0436); S has a numerical reference by quadrature.

## What the data show

All numbers below are in the stored report. "Exact" failure probabilities
are computed from the survival function of the stated law, never from a
batch. Replicates are independent batches (30 per size); sizes are 50, 200
and 800 scenarios.

**The machinery reproduces the closed forms.** Quadrature and golden-section
references differ from the closed-form optima of A by at most 3.7e-8 (the
objective is flat at its minimum, which limits a search to about the square
root of rounding); the quadrature of the mean and CVaR agrees with the closed
forms to about 5e-15.

**Decisions and their reliability (A, 800 scenarios).** The deterministic
design (x = 4 W) fails with probability 0.5. The SAA-mean design (mean 5.930,
sd 0.085 across batches, reference 5.935) fails with probability 0.167 on
average: it targets the cost ratio, not a reliability. The CVaR design (mean
8.209, sd 0.221, reference 8.256) has mean failure probability 0.0182, and
30 percent of its batches give a design above 0.02. The empirical chance
design (mean 8.032, sd 0.227) has mean 0.0226 and 63 percent of batches above
0.02, the Gaussian plug-in (8.123) 57 percent. The share of designs above the
target does not fall toward zero with `N` for the two chance-type designs: a
design that sits at the sample quantile of the target level is infeasible about
half the time at any `N`. CVaR at level 0.9 with this cost ratio is a
chance design at 1/60 (derived in ADR-0436), which leaves a margin below
0.02, so its share above 0.02 is smaller (0.30, 0.37 and 0.30 at 50, 200
and 800 scenarios in A, 30 replicates each: no trend can be read from it; the
share tends to zero only as the sample grows, slowly). The box design (x = 8, no scenario, no model call) has
failure probability 0.0228 under the assumed law: it is a set statement, and
it exceeds 0.02 only because its radius is a free choice. Problem S shows the
same ordering (800 scenarios: 0.5, 0.168, 0.0233 for CVaR, 0.0226 for chance).

**Cost.** A solve is a fixed number of search steps times `N`: 37 evaluations
for the mean and CVaR searches, about 25 for the chance bisection, so 37 N and
25 N model calls (29,600 and 20,000 at N = 800); the baseline needs 37 calls,
the box none, the plug-in N. Wall time at N = 800 was 0.14 s (mean, CVaR) and
0.08 s (chance) in A and 0.31, 0.34 and 0.20 s in S, where a call costs about
four Newton iterations (the mean solve took about 114,000 iterations for
28,000 calls). The decision's standard deviation falls roughly as
`1/sqrt(N)` for the mean (0.40, 0.23, 0.085 at 50, 200, 800 in A); the CVaR
and chance decisions fall more slowly (0.90, 0.38, 0.22 and 0.69, 0.41,
0.23) because they depend on a tail. To halve the spread of the CVaR decision
the data suggest more than doubling `N`; no rate is claimed beyond the three
sizes.

**An independent holdout cannot certify the design here.** On 4,000 holdout
scenarios (replicate-0 designs at N = 800, valid because the holdout did not
choose them) the 95 percent Clopper-Pearson upper bounds on the failure
probability were 0.0216 (CVaR, exact 0.0176), 0.0319 (chance, exact 0.0261)
and 0.0210 (plug-in, exact 0.0170): none is below 0.02, although two designs
have a true probability below it. With zero failures 149 scenarios would
suffice; with a true probability near the target thousands more are needed.

**Common random numbers.** Comparing two designs on the same holdout
scenarios helps when their losses are correlated: the mean loss difference
between CVaR and chance has paired standard error 0.002 against 0.009
unpaired, deterministic against SAA-mean 0.038 against 0.060; for
deterministic against CVaR the gain is negligible (0.053 against 0.055).

**Sensitivity to the distribution assumption (exact).** In A, a 25 percent
larger standard deviation (total-variation distance 0.1075 from the assumed
law) raises the failure probability of the CVaR design from 0.0176 to 0.046,
the chance design 0.0261 to 0.060, the box design 0.0228 to 0.055. A
Student-t law with five degrees of freedom and the same variance (distance
0.0872) changes the CVaR design only from 0.0176 to 0.0209. In S, a 40
percent larger log-spread (distance 0.161) takes the CVaR design from 0.0261
to 0.083, and a 10 percent higher median load (distance 0.151) to 0.059 and
the deterministic design from 0.5 to 0.649. The distances are quadrature
values (error about 1e-6) and say nothing about which law is true.

**Sensitivity to the ambiguity radius (A, one batch of 200).** Minimizing the
worst-case mean over an L1 ball of radius rho moves the design up with rho:
x = 6.01 (rho 0), 6.55 (0.1), 6.98 (0.2), 9.22 (0.4 and 0.8; the transfer is
then limited by the largest scenario and the design no longer changes).
Failure probability under the assumed law: 0.157, 0.101, 0.068, 0.0045. Under
the 25 percent larger spread the radius 0.2 design (an L1 radius is twice a
total-variation distance, so 0.2 is close to the 0.215 that matches the
distance 0.1075) still fails with
probability 0.117: worst-case expectation over an ambiguity set controls the
mean loss over that set, not a tail probability. The KL ball gives x = 6.55,
6.94, 7.76 for radii 0.02, 0.1, 0.3 (failure 0.101, 0.071, 0.030) and cost
about 14 times as much wall time as the L1 ball (about 1 s against 0.07 s per
solve) at the same scenario count. No radius is calibrated.

**Adaptive effort in verifying a failure probability.** Design: A, designs with
known failure probabilities 0.5, 0.1667, 0.02 and 0.0167; target half-width
0.03 and 0.02 at 95 percent; the confidence sequence is
`design.sequential_bounded_mean` (20 replicates per cell, batch 200); the
fixed plan is Hoeffding (2,050 and 4,612 draws).

| p | h | fixed n | sequence mean n | ratio | coverage (20 runs) |
|---|---|---|---|---|---|
| 0.5 | 0.03 | 2050 | 6010 | 2.93 | 1.00 |
| 0.5 | 0.02 | 4612 | 15490 | 3.36 | 0.95 |
| 0.1667 | 0.03 | 2050 | 2570 | 1.25 | 1.00 |
| 0.1667 | 0.02 | 4612 | 6610 | 1.43 | 0.95 |
| 0.02 | 0.03 | 2050 | 280 | 0.14 | 1.00 |
| 0.02 | 0.02 | 4612 | 680 | 0.15 | 1.00 |
| 0.0167 | 0.03 | 2050 | 300 | 0.15 | 1.00 |
| 0.0167 | 0.02 | 4612 | 630 | 0.14 | 1.00 |

The adaptive plan reduces the cost to 14 to 15 percent of the fixed plan when
the failure probability is near 0.02, and the advantage disappears (1.25 to
3.4 times more draws) when it is 0.17 or 0.5. A fixed Hoeffding plan ignores
the variance; a fixed plan that used the unknown probability would be
shorter, so this is a comparison with a plan that can be written before the
data, not with an oracle. With 20 replicates per cell, coverage can only show
a gross failure (one in twenty uncovered is consistent with 0.95). The
contrast rule, a Wilson interval examined after every batch of 200 draws, had
coverage 0.93 to 0.96 over 400 replicates per cell, the lowest 0.9325 (at
p = 0.1667 with h = 0.02 and at p = 0.02 with h = 0.03); with a standard error of about
0.012 no shortfall is detectable here, and the rule remains without a
guarantee (it stops at 200 draws after zero failures at p = 0.02). The draw
cost of the sequence is counted in model calls; its wall time grows
quadratically with the number of looks (9.2 s per run at p = 0.5, h = 0.02).

## Research question

When does adaptive computational effort reduce cost at fixed verified
precision? In this case, for verifying a failure probability from independent
indicator draws: when the probability is small (about 0.02 and below) the
sequence needs about one seventh of the draws of a fixed Hoeffding plan; for
a probability of 0.17 or more it needs 1.25 to 3.4 times more. That is the
whole claim. It was not studied for the design step (the batch size of the
optimization), for the nonlinear problem S, or with a cheap surrogate.

## Limits and findings left open

* Heuristic results: the empirical chance design, the Gaussian plug-in and
  the box design carry no guarantee; they are labelled so in the report.
* Two-phase importance sampling with a surrogate is not studied (there is no
  second model).
* The confidence-sequence study is for problem A only and has 20 replicates
  per cell.
* The ambiguity radius is swept, not calibrated, and the alternative laws
  were chosen by the author.
* The replicate decisions of problem S use the same standard normal draws as
  those of A (the scenario seeds do not depend on the case), so the two cases
  are not independent experiments.

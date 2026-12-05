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

All numbers below are in the stored report (`studies.*`). "Exact" failure
probabilities are computed from the survival function of the stated law, never
from a batch. Replicates of one size are independent batches (30 per size);
sizes are 50, 200 and 800 scenarios. Problems A and S have separate seed
streams (root seed derived from the case name), so they are independent
experiments. Within a replicate the batches of the three sizes are nested (the
50-scenario batch is the first 50 scenarios of the 800-scenario batch), so
comparisons across sizes are positively correlated; the figures across sizes
are descriptive, not independent samples.

**The machinery reproduces the closed forms.** Quadrature and golden-section
references differ from the closed-form optima of A by at most 3.7e-8 (the
objective is flat at its minimum, which limits a search to about the square
root of rounding); the quadrature of the mean and CVaR agrees with the closed
forms to about 5e-15. The one-sided slopes of the population objectives at the
references have the right signs (stored in `kkt_or_residual_evidence`: for the
mean in A, -1.9e-4 on the left and +1.9e-4 on the right with step 1e-3).

**Decisions and their reliability, problem A (800 scenarios).** The
deterministic design (x = 4 W) fails with probability 0.5. The SAA-mean design
(mean 5.937, sd 0.099 across batches, reference 5.935) fails with probability
0.167: it targets the cost ratio, not a reliability. The CVaR design (mean
8.268, sd 0.216, reference 8.256) has mean failure probability 0.0169; the empirical chance design
(8.099, sd 0.188) 0.0206; the Gaussian plug-in (8.091) 0.0206. The share of
batches whose design exceeds the target 0.02 (A, sizes 50, 200, 800):

| design | share above 0.02 |
|---|---|
| empirical chance | 0.83, 0.63, 0.43 |
| Gaussian plug-in | 0.53, 0.60, 0.53 |
| CVaR | 0.47, 0.50, 0.20 |

For the empirical chance design the share has an exact, distribution-free
value (derived here): the design is the order statistic with `k = floor(eps N)`
scenarios above it, its true failure probability is a beta variable, and it
exceeds `eps` exactly when `Bin(N, eps) <= k`. That probability is 0.736, 0.629
and 0.566 at N = 50, 200, 800, falling toward one half from above, so "about
half" is the limit and not the value at small N. The observed shares
(30 replicates, standard error about 0.09) are within two standard errors of
these in A (0.83, 0.63, 0.43) and in S (0.63, 0.67, 0.53); the test checks
this at four standard errors. For CVaR in A, if the design is approximated by
the empirical `(1 - 1/60)`-quantile, the share is about `P(Bin(N, 0.02) <=
floor(N/60))`, which is 0.36, 0.43 and 0.27 (derived, approximate; the SAA
CVaR design splits an atom and is not exactly that order statistic); it tends
to zero as `N` grows because the population CVaR optimum has failure
probability 1/60, below 0.02, but not monotonically.

**Problem S (800 scenarios).** The deterministic design (x = 0.55 W/K) fails
with probability 0.5, the SAA-mean design 0.168, the CVaR design 0.0231 and the
empirical chance design 0.0221. Here CVaR does not sit below the target: the
population CVaR optimum (x = 1.602) itself has failure probability 0.0216 > 0.02
(from the quadrature reference), because the cost ratio of S is not the one of
A, so the CVaR level 0.9 corresponds to a chance level above 0.02. Derived
consequence: the share of S's CVaR designs above 0.02 tends to one as `N` grows
(it is 0.63, 0.67 and 0.60 at the three sizes, with no decrease). In A the
CVaR design is more reliable than the chance design at 800 scenarios (0.0169
against 0.0206); in S it is the other way round (0.0231 against 0.0221); the
ordering depends on the problem, not on the objective.

The box design in A (x = 8, no scenario, no model call) has failure
probability 0.0228 under the assumed law: it is a set statement, and it
exceeds 0.02 only because its radius (two standard deviations) is a free
choice.

**Cost.** A solve is a fixed number of search steps times `N`: 37 evaluations
for the mean and CVaR searches and about 25 for the chance bisection, so 37 N
and 25 N model calls (29,600 and 20,000 at N = 800 in A); the baseline needs 37
calls (35 in S), the box none, the plug-in N. Wall time at N = 800 was 0.12 s
(mean), 0.15 s (CVaR) and 0.06 s (chance) in A and 0.27, 0.33 and 0.18 s in S,
where a call costs about four Newton iterations (114,407 iterations for 28,000
calls in the mean solve). The spread of the decision falls between N = 50 and
N = 800 by a factor 3.8 (mean), 4.3 (CVaR), 3.6 (chance) and 3.7 (plug-in) in A
and 4.6, 3.0, 3.3 in S; `1/sqrt(N)` predicts 4. With 30 replicates the standard
error of a standard deviation is about 13 percent, so all of these are
consistent with the `1/sqrt(N)` rate and no difference between objectives is
shown.

**An independent holdout cannot certify the design here.** On 4,000 holdout
scenarios (replicate-0 designs at N = 800, valid because the holdout did not
choose them) the 95 percent Clopper-Pearson upper bounds on the failure
probability, problem A, were 0.0208 (CVaR, exact 0.0166), 0.0281 (chance,
exact 0.0204), 0.0295 (box, 0.0228) and 0.0303 (plug-in, 0.0237); in S 0.0257
(CVaR, exact 0.0237) and 0.0249 (chance, 0.0231). None is below 0.02, and only
the CVaR design of A actually has a probability below it. With zero failures
149 scenarios would suffice; with a true probability near the target thousands
more are needed (the bound for 68 failures in 4,000 is still above 0.02).

**Common random numbers.** Comparing two designs on the same holdout scenarios
helps when their losses are correlated: in A the mean loss difference between
CVaR and chance has paired standard error 0.0011 against 0.0074 unpaired,
deterministic against SAA-mean 0.035 against 0.062; for deterministic against
CVaR the gain is negligible (0.054 against 0.056). In S, CVaR against chance:
0.0002 against 0.0115.

**Sensitivity to the distribution assumption (exact).** In A, a 25 percent
larger standard deviation (total-variation distance 0.1075 from the assumed
law) raises the failure probability of the CVaR design from 0.0166 to 0.0443,
the chance design from 0.0204 to 0.0509, the box design from 0.0228 to 0.0548.
A Student-t law with five degrees of freedom and the same variance (distance
0.0872) changes the CVaR design only from 0.0166 to 0.0202. In S, a 40 percent
larger log-spread (distance 0.161) takes the CVaR design from 0.0237 to 0.0784,
and a 10 percent higher median load (distance 0.151) to 0.0547 and the
deterministic design from 0.5 to 0.648. (These are the designs of the
replicate-0 batch at 800 scenarios.) The distances are quadrature values (error
well below 1e-6) and say nothing about which law is true.

**Sensitivity to the ambiguity radius (A, one batch of 200).** Minimizing the
worst-case mean over an L1 ball of radius rho moves the design up with rho:
x = 5.75 (rho 0), 6.21 (0.1), 6.82 (0.2), 8.94 (0.4 and 0.8; the transfer is
then limited by the largest scenario and the design no longer changes).
Failure probability under the assumed law: 0.191, 0.135, 0.079, 0.0068. Under
the 25 percent larger spread the radius 0.2 design (an L1 radius is twice a
total-variation distance, so 0.2 is close to the 0.215 that matches the
distance 0.1075) still fails with probability 0.130: worst-case expectation
over an ambiguity set controls the mean loss over that set, not a tail
probability. The KL ball gives x = 6.31, 6.83, 7.78 for radii 0.02, 0.1, 0.3
(failure 0.124, 0.078, 0.029) and costs about 12 times the wall time of the
L1 ball (about 0.8 s against 0.06 s per solve in A, machine dependent) at the
same scenario count. In S the L1 radius 0.4 gives failure 0.020 and radius 0.8
gives 0.0084. No radius is calibrated.

**Adaptive effort in verifying a failure probability.** Design: A, designs with
known failure probabilities 0.5, 0.1667, 0.02 and 0.0167; target half-width
0.03 and 0.02 at 95 percent; the confidence sequence is
`measurement.design.sequential_bounded_mean` (20 replicates per cell, batch 200); the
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

For p = 0.02 and 0.0167 the adaptive plan costs 14 to 15 percent of the fixed
plan; for p = 0.1667 and 0.5 the advantage disappears (1.25 to 3.4 times more
draws). No other probability was run. A fixed Hoeffding plan ignores the
variance; a fixed plan that used the unknown probability would be shorter, so
this is a comparison with a plan that can be written before the data, not with
an oracle. With 20 replicates per cell, coverage can only show a gross failure
(one in twenty uncovered is consistent with 0.95). The contrast rule, a Wilson
interval examined after every batch of 200 draws, had coverage 0.93 to 0.96
over 400 replicates per cell, the lowest 0.9325 (at p = 0.1667 with h = 0.02
and at p = 0.02 with h = 0.03); with a standard error of about 0.012 no
shortfall is detectable here, and the rule remains without a guarantee (it
stops at 200 draws after zero failures at p = 0.02, which happens with
probability 0.98^200 = 0.018 and gives an interval that misses p). The wall
time of the sequence grows quadratically with the number of looks (6 s per run
at p = 0.5, h = 0.02 on the development machine).

## Research question

When does adaptive computational effort reduce cost at fixed verified
precision? In this case, for verifying a failure probability from independent
indicator draws: for failure probabilities 0.0167 and 0.02 the sequence needs about one
seventh of the draws of a fixed Hoeffding plan (the first look at 200 draws
sets a floor of about 0.1 on the ratio at h = 0.03); for 0.1667 and 0.5 it needs
1.25 to 3.4 times more. That is the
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
* Within a replicate the batches of different sizes are nested, so the
  cross-size figures are correlated. Problems A and S use separate streams.

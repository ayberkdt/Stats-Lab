# ADR-0436: Integrated case B4, uncertainty-aware design under a computational budget

- Status: Accepted (a study: one benchmark script, one stored report, one test and one note; no library code changes)
- Date: 2026-12-05

## Context

The infrastructure of ADR-0390 (scenario batches, sample-average objective),
ADR-0391 (CVaR representation, ambiguity sets) and ADR-0392 (robust
counterparts, zero-failure sample size) is meant to compose. This case
composes it on a civilian thermal-control design, with the confidence sequence
of `measurement.design.sequential_bounded_mean` for adaptive effort. It imports only public
names; nothing in `src/` changes. The case code is
`benchmarks/case_b4_budgeted_design.py`, the stored report
`benchmarks/results/case_b4_budgeted_design.json`, the study note
`docs/research/integrated-cases/b4-budgeted-design.md` and the test
`tests/test_case_b4_budgeted_design.py`. The report follows the shared format of
the integrated cases (schema version 1).

## Decision

### Problems

Problem A: margin `Y(x, xi) = delta + xi - kappa x` (kelvin above the limit),
`xi ~ N(0, sigma^2)`, loss `L = c x + w max(Y, 0)`, `x` in `[0, x_max]`;
`delta = 6`, `kappa = 1.5`, `sigma = 3`, `c = 0.5`, `w = 2`, `x_max = 20`. Failure
means `Y > 0`. Problem S: `(h0 + x) theta + beta theta^2 = Q`, `Y = theta -
theta_limit`, `Q` lognormal, solved by a counted Newton iteration; reference by
quadrature in the standard normal variable (no scenarios).

### Closed forms for A (derived here; classical newsvendor argument, not read)

Let `r = c / (w kappa) = 1/6 < 1`, `z = Phi^-1`, `zk(x) = (kappa x - delta) /
sigma` (so `Y > 0` iff `z_input > zk`), and `E[(Z - t)^+] = phi(t) - t (1 -
Phi(t))`.

* Mean. `E L = c x + w sigma (phi(zk) - zk (1 - Phi(zk)))` and `d/dx E L = c -
  w kappa P(Y > 0)`, increasing in `x`; zero at `P(Y > 0) = r`, so `x_mean =
  (delta + sigma z(1 - r)) / kappa` = 5.9348.
* CVaR at level `a`. `L` is nondecreasing in `xi`, so its upper `1 - a` tail
  is `xi > sigma z(a)` and `CVaR_a L = c x + (w / (1 - a)) E[Y^+ ; Z > z(a)]`
  (the tail mean of a nondecreasing function of one continuous variable;
  compare EQ-RISK-CVAR-001). Its derivative is `c - w kappa (1 - max(a,
  Phi(zk))) / (1 - a)`, increasing in `x` (convex), zero where `P(Y > 0) = r
  (1 - a)`, which has a solution with `Phi(zk) > a` because `r < 1`. So
  `x_cvar = (delta + sigma z(1 - r (1 - a))) / kappa` = 8.2561 for `a = 0.9`.
* Chance constraint `P(Y > 0) <= eps`, minimum `c x`: `x_cc = (delta + sigma
  z(1 - eps)) / kappa` = 8.1075 for `eps = 0.02`. The CVaR optimum is the chance
  optimum at `eps = r (1 - a)` = 1/60.
* Deterministic (`xi = 0`): `c < w kappa`, so the kink `x = delta / kappa` = 4.
* Box `|xi| <= rho sigma`: `x = (delta + rho sigma) / kappa` = 8 for `rho = 2`
  (EQ-REL-ROBUST-002, evaluated through `engineering.reliability.robust_affine_support`);
  its failure probability under the assumed law is `1 - Phi(2)` = 0.02275. It is
  a set statement.
* Gaussian plug-in: the constraint of EQ-REL-CHANCE-NORMAL-001 with the sample
  mean and standard deviation of the batch, solved by bisection on `x`.

The test recomputes these with `math.erf` (not `NormalDist`), checks the first
order conditions as failure probabilities, a grid minimum, an equal-mass
quantile average of the CVaR tail and the quadrature.

### Scenario solves

All designs of one replicate use the same batch (partition `optimization`,
replicate `r`, `ScenarioProvider` with the root seed `derive_seed(ROOT_SEED,
case name)`, so problems A and S are independent experiments); the test batch
is partition `holdout`, replicate 0; partition `tuning` is unused because no
code path tunes anything (the constants are fixed in the source and no code
reads the holdout to choose a design). The search is
golden section on a convex objective (mean, CVaR, worst-case mean) or bisection
on a monotone constraint (chance, box, plug-in); the mean solve is checked
against the order statistic with `floor(r N)` scenarios above it, the chance
solve against the `N - floor(eps N)`-th order statistic. Model calls are counted
by the model, not inferred; for the mean and CVaR searches calls equal
evaluations times `N`.

Common random numbers: replicates of one size are independent (their variance
is the object of study). Within a replicate the batches of the three sizes are
nested, because a scenario seed depends only on the root, partition, replicate,
block and scenario number: the 50-scenario batch is the first 50 scenarios of
the 200- and 800-scenario batches, so cross-size comparisons are correlated.
All objectives of a replicate share its batch. Two designs are compared on the
same holdout scenarios, with the paired standard error of the difference next
to the unpaired one; that is the one deliberate pairing. Problems A and S no
longer share a stream (the first version did, which made the deterministic and
empirical-chance rows of S exact transforms of those of A).

The convexity needed by the golden-section search holds in S: with `a = h0 + x`
and `D = a + 2 beta theta`, `theta' = -theta / D` and `theta'' = 2 theta (a +
beta theta) / D^3 > 0`, so `theta` is convex and decreasing in `x`, the hinge of
the margin is convex, and the mean, CVaR and worst-case mean of convex losses
are convex (derived here).

Exact share of the empirical chance design above `eps` (derived here): the
design is the order statistic with `k = floor(eps N)` scenarios above it, its
true failure probability is a beta variable, and it exceeds `eps` exactly when
`Bin(N, eps) <= k`; this is distribution-free (0.736, 0.629, 0.566 at N = 50,
200, 800) and is a test oracle for the stored shares. For CVaR in A the share
is approximately `P(Bin(N, eps) <= floor(N/60))` (0.36, 0.43, 0.27; derived,
approximate) and tends to zero; in S the population CVaR optimum has failure
probability 0.0216 > 0.02 (quadrature reference), so the share there tends to
one.

### Distribution and ambiguity sensitivity

Exact failure probabilities under alternative laws (survival functions: scale,
Student t with five degrees of freedom, lognormal changes). The total-variation
distance of each alternative from the assumed law is computed by quadrature (error
about 1e-6), to compare a radius with the misspecification; the L1 radius is
twice the distance. The worst-case-mean design uses
`engineering.risk.worst_case_expectation_tv` (L1 convention) and `worst_case_expectation_kl`
on the batch losses, minimized over `x` (convex: a supremum of functions linear
in the loss vector, which is convex in `x`). No radius is calibrated.

### Adaptive effort

Reliability of a fixed design is verified to a half-width `h` from independent
indicator draws in `[0, 1]`, which is the declared domain of
`measurement.design.sequential_bounded_mean` (predictable plug-in empirical-Bernstein
confidence sequence, EQ-MEAS-PLAN-031, [REF-WAUDBY-SMITH-RAMDAS-2024]; the
interval holds at the data-dependent stopping time). The comparison is the
fixed plan `n = ceil(log(2 / alpha) / (2 h^2))` from Hoeffding's inequality
(classical, not read), valid for every probability and chosen before the data.
A Wilson interval re-examined after every batch is run as a contrast and
labelled invalid after adaptive stopping. The confidence sequence is not
applied to weighted, dependent or unbounded observations, and not to the loss.

### Not done

Two-phase importance sampling (no second fidelity exists in this case); a
sequence study for problem S; a calibrated radius; a joint solve of the design
and the ambiguity weights.

## Consequences

- Results (stored report; numbers in the note). Problem A, 800 scenarios: the
  SAA-mean design is unreliable by construction (failure 0.167); the share of
  batches above 0.02 is 0.83, 0.63, 0.43 for the empirical chance design (exact
  binomial 0.74, 0.63, 0.57), 0.53, 0.60, 0.53 for the plug-in and 0.47, 0.50,
  0.20 for CVaR at sizes 50, 200, 800; CVaR at 0.9 is the chance design at 1/60
  in A. Problem S: CVaR is above 0.02 in 0.63, 0.67, 0.60 of batches, because
  its population optimum already fails with probability 0.0216. A holdout of
  4,000 scenarios cannot certify 0.02 for any scenario-based design here
  (bounds 0.021 to 0.030 in A; only the CVaR design of A has a true
  probability, 0.0166, below 0.02).
- Adaptive effort cost 14 to 15 percent of the fixed plan for failure
  probabilities 0.0167 and 0.02 and 1.25 to 3.4 times the fixed plan for 0.1667
  and 0.5; no other probability was run, and the claim is limited to that
  verification task.
- Limits: 30 replicates per cell, three sizes (nested within a replicate),
  one parameter set per case; the sequence coverage rests on 20 runs per cell;
  the alternative laws are the author's choice.

## Verification evidence

Commands run at the repository root (base 9c55d815), `PYTHONPATH="src;tests"`.

- `python benchmarks/case_b4_budgeted_design.py`: wrote the report
  (252.9 s, Python 3.12).
- `python -m unittest test_case_b4_budgeted_design`: 34 tests, OK, 18.1 s
  (Python 3.12.1); 34 tests, OK, 18.9 s (Python 3.11.15, uv interpreter).
- Exact checks stored in `studies.exact_checks_A`: quadrature references differ
  from the closed-form optima by at most 3.7e-8 (a flat minimum), the mean and
  CVaR formulas by at most 5.3e-15. The CVaR optimum is also found by an
  independent minimisation of the Rockafellar-Uryasev form over the auxiliary
  variable and then `x` (test), and the stored Clopper-Pearson bounds are
  checked against a binomial inversion written in the test.
- Negative controls (applied in-process, not kept): CVaR level 0.5 in the
  design search (1 test fails), cost ratio without `kappa` (4), the sign of the
  `x` term in the model (6), the population CVaR level 0.5 (3).

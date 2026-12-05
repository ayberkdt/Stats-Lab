# ADR-0460: Computable sample size rules for preregistration

- Status: Accepted (additions to one experimental module; no existing behaviour changes)
- Date: 2026-12-05

## Context

ADR-0450 added `Preregistration` and `check_preregistration` and left the
sample size rule as text: nothing recomputed it, so a record could say "n = 400,
half-width at most 0.05" with no check that 400 is what the rule gives (row
MR-12-09, "no power or precision calculator"). Document 12 section 7 asks for
the replication count to come from a power or precision calculation.

What exists, found by reading the code before writing any:

- `stats.inference.zero_failure_sample_size(confidence, violation_level)`
  (ADR-0392): the zero-failure rule `n >= ln(1 - c) / ln(1 - eps)`, with an exact
  rational decision near a tie; and `engineering.reliability.success_run_sample_size`
  (same count for ordinary `eps`).
- `stats.inference.clopper_pearson_interval` and `clopper_pearson_bound`: the
  exact interval and bound for a given count, by a beta-quantile root search
  (`stats.distributions._special.regularized_beta`).
- `measurement.design.power.proportion_sample_size` and
  `exact_binomial_power`: the size for detecting a rise in a proportion; no
  function returns the size for a target interval width, and none exists for
  the half-width of a mean (`shared_bias_sample_size` is a standard-uncertainty
  rule with a shared bias, a different quantity). `stats.inference.required_sample_size`
  is the size for a test power.

All of these live in layers above `core` (`tests/test_architecture.py`: `core` is
layer 0, `stats.distributions` 1, `stats.inference` 2, `measurement` and
`engineering.reliability` 5), and the architecture test parses every import,
including one inside a function. `core.campaign_report` therefore cannot call
them. The mean and proportion rules below are computed inside
`core.campaign_report` and checked in the tests against those functions and
against independent exact searches. The zero-failure computation is moved down
by the rule of ADR-0453: its body is now `core._scalar.zero_failure_size`
(no validation), and both `stats.inference.zero_failure_sample_size` (which
keeps its signature, checks and messages) and the zero-failure rule call it,
so the two routes cannot differ. A first draft kept a copy in
`core.campaign_report` that lacked the `n >= 2^53` early return and differed
at violation levels of `1e-17` and below; the move removes the copy.

## Decision

1. **Where a rule lives.** `Preregistration.parameters["sample_size_computation"]`
   (constant `SAMPLE_SIZE_RULE_KEY`) holds a rule as plain data: `kind`, the
   declared size `n`, and the inputs of the kind. No new dataclass field, so
   the canonical form and the digest of a record without a rule are unchanged.
   Because the rule is inside `parameters` it is inside the digest: a changed
   input, kind or declared size changes the digest, and a report that cites the
   old digest is refused by the existing digest check (as for a changed text).
2. **Validation at construction.** The constructor checks the structure only
   (known kind, exactly the fields of the kind, ranges, `n` a positive integer,
   booleans refused); it evaluates nothing, so building a record stays cheap.
3. **Evaluation.** `evaluate_sample_size_rule(rule)` returns the size the rule
   determines; `Preregistration.computed_sample_size()` returns it for a record
   (or `None`). `check_preregistration` re-evaluates after the digest and time
   checks and refuses (`PreregistrationError`) a rule that cannot be evaluated
   or whose size differs from the declared `n`. Equality is required, not
   `declared >= computed`: the rule determines `n`, and the proportion rule is
   not monotone in `n` (below), so a larger size is not guaranteed to meet it.
   `PreregistrationCheck.sample_size` carries the verified size (default `None`,
   so existing constructions are unchanged).
4. **Kinds.**
   - `mean_half_width` (`sigma`, `half_width`, `level`): the smallest `n` with
     `z sigma / sqrt(n) <= h`, `z` the normal quantile at `1 - (1 - level) / 2`
     (`statistics.NormalDist`). Normal theory with a known planning `sigma`:
     there is no Student-t correction, so a real study with an estimated `sigma`
     needs more. Derived here (the closed form is classical, not read).
   - `proportion_clopper_pearson` (`half_width`, `level`, `sides`, `planning`,
     optional `max_n`, default 5000): with the exact one-sided limits `U(x; n)`
     (solving `P(X <= x; U) = a`) and `L(x; n)` (solving `P(X >= x; L) = a`) at
     tail `a = 1 - level` for one side or `(1 - level) / 2` for two, the margins
     are `U - x/n` and `x/n - L`; the rule is that every margin (the upper one
     for one side, both for two) is at most `h`. This "contained in
     `p_hat +- h`" reading is stricter than `(U - L) / 2 <= h` and is the one
     that can be decided exactly (below); it is a definition made here.
     `planning = "worst"` requires it for every count `x` in `0..n` (counts
     above `n/2` are skipped for two sides, by the symmetry `x -> n - x`);
     a number `p` requires it at `x = floor(n p + 1/2)`, and `p = 0` is the
     zero-failure case. The result is the smallest `n` from 1 upward. Derived
     here from the Clopper-Pearson definition (EQ-INF-CI-CP-001, -002).
   - `zero_failure` (`confidence`, `violation_level`): the smallest `n` with
     `(1 - p)^n <= 1 - confidence`, i.e. `n >= ln(alpha) / ln(1 - p)` (EQ-INF-CI-ZERO-001),
     by `log1p`, both neighbours checked, and exact rational arithmetic within
     a relative `1e-9` of a tie for `n <= 4096`.
5. **Exact decision without a beta quantile.** `P(X <= x; p)` decreases and
   `P(X >= x; p)` increases in `p`, so `U <= x/n + h` holds exactly when
   `P(X <= x; x/n + h) <= a`, and `L >= x/n - h` exactly when
   `P(X >= x; x/n - h) <= a`. The rule therefore compares binomial tails
   (direct summation of `exp` of log terms, `math.fsum`; the complement for
   the longer side) and never searches for a limit. This replaces the beta
   quantile that the work package suggested, because `stats.distributions` is
   above `core`; the beta-quantile interval is used as an independent check in
   the test. The tails are floating-point sums, so a case that sits within
   about `1e-9` (relative) of the boundary at `max_n` could be decided either way;
   the cause is the accumulated error of the log-factorial table. Against
   exact integer tails the measured relative error is `1e-12` (n = 300, 2000),
   `1.2e-11` (n = 4000) and `5.6e-11` direct, `5.6e-10` through the complement
   (n = 5000, the default `max_n`). The exact integer search in the test
   covers the small cases.
6. **Search cost.** The sizes are tried in order and a size fails at the first
   count that violates the rule (middle counts first), so a failing size costs
   about one tail. Measured at the repository root: two sided, worst case,
   `h = 0.05`, 95%: `n = 404` in about 0.2 s; one sided, planned `p = 0.1`,
   `h = 0.02`: 0.04 s. A rule that no size up to `max_n` meets is refused.

## Consequences

- A preregistration can carry its sample size as a computation, and the
  check refuses a record whose declared size is not what the rule gives, or whose
  rule changed after the digest was cited.
- The proportion rule is not monotone in `n` for a planning value (n = 34
  meets one sided 90%, `h = 0.1`, `p = 0.1`, and n = 35 does not); the rule
  returns the first size that meets it, which is not the start of a run of
  sizes that all do. The worst-case form was found monotone on the cases tried
  (four settings up to `n = 159`), not proved.
- The rules do not choose a replication count for a coverage study by power
  (the power of detecting an undercoverage is not computed); the half-width
  rule gives the precision of an estimated coverage. A power rule is open.
- A small half-width is costly: `h = 0.03` (n = 1100) takes about 1.9 s.
- `sides = 1` bounds the upper margin only; a user who needs the lower bound
  passes `1 - p` as the planning proportion. `sides` must be the integer 1 or 2.
- The tails assume independent identically distributed Bernoulli draws; they do
  not apply to weighted or dependent draws.
- Not done: use by the existing calibration scripts; a Student-t mean rule; a
  one-sided mean rule; a rule for a difference of proportions; new equation
  records (the existing EQ keys are cited, and the new derivations are
  labelled "derived here" in the docstrings).

## Verification evidence

Commands run at the repository root (base 25052f56) with `src` and `tests` on
the module search path (`PYTHONPATH`).

- `python -m pytest tests/test_preregistration_rules.py`: 20 tests passing
  (61 subtests), about 18 seconds. Fixtures: the mean rule against hand values
  (62 for `sigma = 2`, `h = 0.5`, 95%; 664 for `sigma = 1`, `h = 0.1`, 99%) and a
  literal normal quantile; the zero-failure rule against 299 (`ln 0.05 / ln 0.99`),
  an exact tie (`n = 3` at `p = 1/4`, `1 - c = 27/64`), a `Fraction` search over
  25 settings, and equality with `zero_failure_sample_size`,
  `success_run_sample_size` and the proportion rule with zero planned failures;
  the proportion rule against a search in exact integer arithmetic (each
  limit by bisection on a grid of `2^-44`) for six small settings, and against
  the beta-quantile interval of `stats.inference` for `n = 106` (two sided, 95%,
  `h = 0.1`, worst case: every count meets `h` at 106 and some count fails at each
  smaller size) and a one-sided planned case; the digest changes with each rule
  input, the kind and the declared size, and each such record is refused when a
  report cites the old digest; a declared size that differs from the rule (298,
  300, 1000 for 299), an unevaluable rule and a malformed rule are refused.
- Negative controls (kept out of the commit): not halving the two-sided tail,
  taking `z` from the one-sided level, reversing the upper-tail comparison,
  rounding the planned count down and using the wrong tail for the lower limit
  each make at least one test fail.
- The commands for the other suites are listed in the notes of the package.

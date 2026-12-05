"""Numerical cross-check of the ADR-0474 Lean theorems against the library.

One block per Lean file. Every check prints one line; the exit code is 0 when all
pass. From the repository root:
``PYTHONPATH=src python formal/scripts/check_engineering_foundations.py``.

1. ``SuccessRun``: ``success_run_sample_size(R, C)`` equals
   ``ceil(log(1 - C) / log R)`` (``pow_le_iff_ceil_le``) and
   ``zero_failure_sample_size(C, 1 - R)`` (``clopperPearson_le_iff``); with
   ``allowed_failures = r`` it is the least ``n`` with ``F(r; n, 1 - R) <= 1 - C``,
   found by brute force (``binomCdf_antitone``, ``passes_of_le``); the Pascal
   identity ``binomCdf_succ`` holds.
2. ``GumPropagation``: ``propagate_gum`` on a linear model returns ``c' S c``
   (``variance_linear``), contributions and cross terms that add up to it
   (``variance_linear_contributions``), and ``u_c <= sum |c_i| u_i``
   (``sqrt_variance_linear_le``).
3. ``GaussianLimitState``: ``form_hlrf`` on a hyperplane in standard normal space
   returns ``beta = a / ||b||`` and ``Phi(-beta)`` (``failure_prob_standard``,
   ``hasoferLind_isLeast``); a Monte Carlo estimate under ``N(m, S)`` agrees with
   ``failure_prob_linear``; ``P(chi2_k <= rho^2) <= 1 - 2 eps``
   (``stdGaussian_ball_le``).
4. ``RobustAffineSupport``: ``robust_affine_support`` returns
   ``a + b' mu + rho ||L' b||`` and ``a + b' mu + sum r_i |b_i|``.
5. ``ImportanceSampling``: the pdf ratio equals ``exp(-x^2/2 + ln s + e^2/2)``
   (``gaussian_weight``); the nominal proposal of
   ``importance_sampling_normal_mean`` has unit weights; on a grid, the optimal
   proposal gives a second moment equal to the bound (``second_moment_ge``,
   ``optProposal_second_moment``) and other proposals exceed it.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping

import numpy as np
from scipy import stats

from uncertis.engineering.reliability import (
    BoxUncertainty,
    EllipsoidalUncertainty,
    ModelLimitState,
    form_hlrf,
    robust_affine_support,
    success_run_sample_size,
)
from uncertis.measurement.design import importance_sampling_normal_mean
from uncertis.stats.distributions import Normal
from uncertis.stats.inference import zero_failure_sample_size
from uncertis.uq import QuantityOfInterest, propagate_gum
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    """Print one result line and record a failure."""
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    if not ok:
        FAILURES.append(name)


def binom_cdf(n: int, r: int, p: float) -> float:
    """Binomial distribution function by the definition of ``binomCdf``."""
    return math.fsum(
        math.comb(n, k) * p**k * (1.0 - p) ** (n - k) for k in range(r + 1)
    )


def success_run() -> None:
    """Block 1."""
    worst = 0
    for reliability in (0.5, 0.9, 0.95, 0.99, 0.999):
        for confidence in (0.5, 0.8, 0.9, 0.95, 0.99):
            n = success_run_sample_size(reliability, confidence)
            closed = math.ceil(math.log(1.0 - confidence) / math.log(reliability))
            zf = zero_failure_sample_size(confidence, 1.0 - reliability)
            worst = max(worst, abs(n - closed), abs(n - zf))
    check(
        "success run = ceil(log(1-C)/log R) = zero_failure",
        worst == 0,
        f"max |difference| over 25 cases = {worst}",
    )
    mismatches = 0
    for reliability in (0.8, 0.9, 0.95):
        for confidence in (0.8, 0.9):
            for r in (1, 2, 3):
                n = success_run_sample_size(reliability, confidence, allowed_failures=r)
                alpha = 1.0 - confidence
                least = next(
                    m
                    for m in range(1, 10_000)
                    if binom_cdf(m, r, 1.0 - reliability) <= alpha
                )
                mismatches += n != least
    check(
        "bisection returns the least passing n",
        mismatches == 0,
        f"{mismatches} mismatches over 18 cases",
    )
    err = max(
        abs(
            binom_cdf(n + 1, r, p)
            - (binom_cdf(n, r, p) - p * math.comb(n, r) * p**r * (1 - p) ** (n - r))
        )
        for n in range(0, 30)
        for r in range(0, 8)
        for p in (0.1, 0.37, 0.8)
    )
    check("binomCdf_succ identity", err < 1e-12, f"max error {err:.1e}")


def gum() -> None:
    """Block 2."""
    rng = np.random.default_rng(474)
    c = np.array([1.5, -2.0, 0.7, 3.1])
    a_mat = rng.standard_normal((4, 4))
    cov = a_mat @ a_mat.T
    x = rng.standard_normal(4)
    result = propagate_gum(
        lambda z: 2.0 + sum(float(ci) * zi for ci, zi in zip(c, z, strict=True)),
        x.tolist(),
        cov.tolist(),
    )
    exact = float(c @ cov @ c)
    got = result.covariance[0][0]
    check(
        "propagate_gum = c' S c",
        abs(got - exact) < 1e-9 * exact,
        f"{got:.12g} vs {exact:.12g}",
    )
    split = math.fsum(v * v for v in result.contributions) + math.fsum(
        result.cross_terms.values()
    )
    check(
        "contributions + cross terms = u_c^2",
        abs(split - exact) < 1e-9 * exact,
        f"{split:.12g}",
    )
    bound = float(np.sum(np.abs(c) * np.sqrt(np.diag(cov))))
    check(
        "u_c <= sum |c_i| u_i",
        math.sqrt(exact) <= bound,
        f"{math.sqrt(exact):.6g} <= {bound:.6g}",
    )


def plane_state(a: float, b: tuple[float, ...]) -> ModelLimitState:
    """``G(u) = a + b . u`` on standard normal inputs."""
    names = tuple(f"u{i + 1}" for i in range(len(b)))
    inputs = JointInput.independent(*(RandomInput(n, Normal(0.0, 1.0)) for n in names))

    def response(p: Mapping[str, float]) -> dict[str, float]:
        return {"y": a + math.fsum(bi * p[n] for bi, n in zip(b, names, strict=True))}

    model = ProbabilisticModel(inputs, response, (QuantityOfInterest("y", "response"),))
    return ModelLimitState(model, "y", 0.0, "below")


def gaussian_limit_state() -> None:
    """Block 3."""
    a, b = 3.0, (1.0, -2.0, 0.5)
    norm_b = math.sqrt(sum(v * v for v in b))
    beta = a / norm_b
    result = form_hlrf(plane_state(a, b))
    check(
        "form_hlrf beta = a/||b||",
        abs(result.beta - beta) < 1e-6,
        f"{result.beta:.9f} vs {beta:.9f}",
    )
    check(
        "form_hlrf P_f = Phi(-beta)",
        abs(result.probability - stats.norm.cdf(-beta)) < 1e-8,
        f"{result.probability:.6e}",
    )
    rng = np.random.default_rng(1)
    mean = np.array([1.0, -0.5])
    s = np.array([[2.0, 0.6], [0.6, 1.0]])
    bb, aa = np.array([1.0, 2.0]), -1.5
    xi = rng.multivariate_normal(mean, s, size=400_000)
    mc = float(np.mean(aa + xi @ bb <= 0.0))
    exact = float(stats.norm.cdf(-(aa + bb @ mean) / math.sqrt(bb @ s @ bb)))
    se = math.sqrt(exact * (1 - exact) / len(xi))
    check(
        "P(a + b'xi <= 0) = Phi(-beta) under N(m, S)",
        abs(mc - exact) < 5 * se,
        f"MC {mc:.5f} vs {exact:.5f} (5 se = {5 * se:.1e})",
    )
    worst = -1.0
    for eps in (0.01, 0.05, 0.2, 0.5):
        rho = float(stats.norm.ppf(1 - eps))
        for k in range(1, 11):
            worst = max(worst, float(stats.chi2.cdf(rho * rho, k)) - (1 - 2 * eps))
    check(
        "P(chi2_k <= rho^2) <= 1 - 2 eps",
        worst <= 1e-12,
        f"max excess {worst:.1e} (k = 1..10)",
    )


def robust() -> None:
    """Block 4."""
    a, b = 0.5, (1.0, -2.0, 0.5)
    mu = (0.2, 0.1, -0.3)
    factor = ((1.0, 0.0, 0.0), (0.3, 0.8, 0.0), (0.0, -0.4, 0.5))
    rho = 1.7
    got = robust_affine_support(
        a, b, EllipsoidalUncertainty(mu, rho, factor)
    ).worst_value
    lt_b = np.array(factor).T @ np.array(b)
    exact = a + float(np.dot(b, mu)) + rho * float(np.linalg.norm(lt_b))
    check(
        "ellipsoid worst = a + b'mu + rho ||L'b||",
        abs(got - exact) < 1e-12,
        f"{got:.12g} vs {exact:.12g}",
    )
    r = (0.3, 0.0, 1.2)
    got = robust_affine_support(a, b, BoxUncertainty(mu, r)).worst_value
    exact = (
        a
        + float(np.dot(b, mu))
        + math.fsum(ri * abs(bi) for ri, bi in zip(r, b, strict=True))
    )
    check(
        "box worst = a + b'mu + sum r|b|",
        abs(got - exact) < 1e-12,
        f"{got:.12g} vs {exact:.12g}",
    )


def importance() -> None:
    """Block 5."""
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(200):
        m, s, e = rng.normal(), math.exp(rng.normal()), rng.normal()
        x = m + s * e
        ratio = stats.norm.pdf(x) / stats.norm.pdf(x, loc=m, scale=s)
        formula = math.exp(-x * x / 2 + math.log(s) + e * e / 2)
        worst = max(worst, abs(ratio / formula - 1.0))
    check(
        "phi(x)/q(x) = exp(-x^2/2 + ln s + e^2/2)",
        worst < 1e-12,
        f"max relative error {worst:.1e}",
    )
    res = importance_sampling_normal_mean(lambda z: z[0] ** 2, 2, 64, seed=3)
    check(
        "nominal proposal has unit weights",
        all(w == 1.0 for w in res.weights),
        f"{len(res.weights)} weights",
    )
    grid = np.linspace(-8, 8, 20_001)
    dx = grid[1] - grid[0]
    p = stats.norm.pdf(grid)
    f = (grid > 2.0).astype(float) * (1 + grid**2)
    bound = float(np.sum(np.abs(f) * p) * dx) ** 2
    mask = f * p > 0
    q_opt = np.abs(f) * p / float(np.sum(np.abs(f) * p) * dx)
    second_opt = float(np.sum((f[mask] * p[mask]) ** 2 / q_opt[mask]) * dx)
    check(
        "q* attains the Kahn-Marshall bound",
        abs(second_opt / bound - 1) < 1e-9,
        f"{second_opt:.6e} vs {bound:.6e}",
    )
    second = []
    for shift in (0.0, 1.0, 2.5, 4.0):
        q = stats.norm.pdf(grid, loc=shift)
        second.append(float(np.sum((f * p) ** 2 / q) * dx))
    check(
        "other proposals exceed the bound",
        min(second) >= bound,
        f"min ratio {min(second) / bound:.3f}",
    )


def main() -> int:
    """Run all blocks."""
    success_run()
    gum()
    gaussian_limit_state()
    robust()
    importance()
    print(f"{len(FAILURES)} failures")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())

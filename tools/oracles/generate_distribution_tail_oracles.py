"""Generate high-precision tail references for the public distributions.

Run offline from the repository root::

    python tools/oracles/generate_distribution_tail_oracles.py

The script writes ``tests/data/distribution_tail_oracles.json``. The primary
value of every record comes from mpmath evaluated at two working precisions
(60 and 90 decimal digits); a record is kept only if the two precisions agree
to at least 45 significant digits. That is precision stability, not proof of
accuracy: two runs that follow the same path agree even when both are wrong.
Every stored inverse therefore also carries a residual check, ``|T(x) - p| / p``
evaluated at 90 digits at the stored (rounded) root, which must be below
1e-42 plus the effect of that rounding.
SciPy is stored as a second, independent library value; it never decides a
primary value.

The module imports nothing from ``uncertis``. Parameter conventions are those
of the ``uncertis`` classes (read from their docstrings), mapped to the
formulas below and to the SciPy keyword names recorded in each record.
Quantiles are found by a bisection and a Newton polish written here, and the
``cdf`` and ``sf`` records of the continuous families (only those) are
cross-checked by integrating the density with mpmath quadrature (the smallest
agreement, at least 5 digits, is stored in the file header; it checks the
formulas, not the precision). ``--output PATH`` writes elsewhere than the
fixture, so the run can be repeated without touching the repository.

References:
    [REF-NIST-DLMF-BETA], [REF-NIST-DLMF-GAMMA], [REF-NIST-DLMF]. The
    formulas are classical closed forms, not read from these sources, written
    out in the functions below; the precision sweep, the residual check and the
    integration cross-check are the evidence for them.

"""

from __future__ import annotations

import argparse
import functools
import json
import math
import platform
import sys
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import mpmath
import numpy
import scipy
import scipy.stats as st
from mpmath import mp, mpf

GENERATOR_VERSION = "2"
PRIMARY_DIGITS = 60
CHECK_DIGITS = 90
MIN_AGREEMENT = 45
STORED_DIGITS = 50
OUTPUT = Path(__file__).resolve().parents[2] / "tests" / "data"
OUTPUT = OUTPUT / "distribution_tail_oracles.json"
RESIDUAL_LIMIT = mpf(10) ** -42

PROBABILITY_GRID = (1e-300, 1e-12, 1e-6, 0.5, 1 - 1e-6, 1 - 1e-12)
POINT_LEVELS = (
    ("lower", 1e-300),
    ("lower", 1e-12),
    ("lower", 0.5),
    ("upper", 1e-12),
    ("upper", 1e-300),
    # Beyond the double range: the tail mass itself underflows, its logarithm
    # (about -2302.6) does not. Given as text because no double holds it.
    ("lower", "1e-1000"),
    ("upper", "1e-1000"),
    # In and just above the subnormal band (logarithms lose digits there
    # without reaching minus infinity) and where a squared or higher-order
    # lower tail underflows although its argument does not.
    ("lower", "1e-320"),
    ("upper", "1e-320"),
    ("lower", "1e-400"),
    ("upper", "1e-400"),
)
FLOAT_MIN_NORMAL = 2.2250738585072014e-308

Fns = dict[str, Callable[[Any], Any]]


def _normal(mu: Any, sigma: Any) -> Fns:
    """Return the normal law ``N(mu, sigma^2)`` through ``erfc``.

    References:
        [REF-NIST-DLMF, Chapter 7]. Evaluates ``F(x) = erfc(-z/sqrt(2))/2``
        with ``z = (x-mu)/sigma``.

    """
    root2 = mp.sqrt(2)

    def logpdf(x: Any) -> Any:
        """Return the log density.

        References:
            [REF-NIST-DLMF, Chapter 7]. Evaluates ``-z^2/2 - log(sigma
            sqrt(2 pi))``.

        """
        z = (x - mu) / sigma
        return -(z * z) / 2 - mp.log(sigma * mp.sqrt(2 * mp.pi))

    return {
        "logpdf": logpdf,
        "pdf": lambda x: mp.exp(logpdf(x)),
        "cdf": lambda x: mp.erfc(-((x - mu) / sigma) / root2) / 2,
        "sf": lambda x: mp.erfc(((x - mu) / sigma) / root2) / 2,
    }


def _lognormal(mu: Any, sigma: Any) -> Fns:
    """Return the log-normal law with log-location ``mu`` and log-scale ``sigma``.

    References:
        [REF-NIST-DLMF, Chapter 7]. Evaluates the normal law of ``log x``.

    """
    base = _normal(mu, sigma)

    def logpdf(x: Any) -> Any:
        """Return the log density.

        References:
            [REF-NIST-DLMF, Chapter 7]. Evaluates ``log phi(log x) - log x``.

        """
        return base["logpdf"](mp.log(x)) - mp.log(x)

    return {
        "logpdf": logpdf,
        "pdf": lambda x: mp.exp(logpdf(x)),
        "cdf": lambda x: base["cdf"](mp.log(x)),
        "sf": lambda x: base["sf"](mp.log(x)),
    }


def _gamma(shape: Any, rate: Any) -> Fns:
    """Return the gamma law with shape ``k`` and rate ``lambda``.

    References:
        [REF-NIST-DLMF-GAMMA, Chapter 8]. Evaluates the regularized
        incomplete gamma function ``P(k, lambda x)`` and its complement.

    """

    def logpdf(x: Any) -> Any:
        """Return the log density.

        References:
            [REF-NIST-DLMF-GAMMA, Chapter 8]. Evaluates ``k log(rate) +
            (k-1) log x - rate x - log Gamma(k)``.

        """
        return (
            shape * mp.log(rate)
            + (shape - 1) * mp.log(x)
            - rate * x
            - mp.loggamma(shape)
        )

    return {
        "logpdf": logpdf,
        "pdf": lambda x: mp.exp(logpdf(x)),
        "cdf": lambda x: mp.gammainc(shape, 0, rate * x, regularized=True),
        "sf": lambda x: mp.gammainc(shape, rate * x, mp.inf, regularized=True),
    }


def _beta(a: Any, b: Any) -> Fns:
    """Return the beta law on ``(0, 1)``.

    References:
        [REF-NIST-DLMF-BETA]. Evaluates the regularized
        incomplete beta function ``I_x(a, b)`` and, for the survival
        function, ``I_(1-x)(b, a)`` (a classical identity, not read; ``1 - x`` is
        rounded to the working precision, so it is 1 below about 1e-60 and
        the survival function is then 1 to that precision), because the
        upper-limit form of the mpmath routine loses all digits in some tails.

    """

    def logpdf(x: Any) -> Any:
        """Return the log density.

        References:
            [REF-NIST-DLMF-BETA]. Evaluates ``(a-1) log x +
            (b-1) log(1-x) - log B(a, b)``.

        """
        return (
            (a - 1) * mp.log(x)
            + (b - 1) * mp.log(1 - x)
            - (mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b))
        )

    return {
        "logpdf": logpdf,
        "pdf": lambda x: mp.exp(logpdf(x)),
        "cdf": lambda x: mp.betainc(a, b, 0, x, regularized=True),
        "sf": lambda x: mp.betainc(b, a, 0, 1 - x, regularized=True),
    }


def _student_t(nu: Any, mu: Any, sigma: Any) -> Fns:
    """Return the location-scale Student t law with ``nu`` degrees of freedom.

    References:
        [REF-NIST-DLMF-BETA]. Evaluates
        ``F(z) = I_{nu/(nu+z^2)}(nu/2, 1/2)/2`` for ``z <= 0``.

    """

    def logpdf(x: Any) -> Any:
        """Return the log density.

        References:
            [REF-NIST-DLMF-GAMMA, Chapter 5]. Evaluates the Student density
            with a log-gamma normalizer.

        """
        z = (x - mu) / sigma
        return (
            mp.loggamma((nu + 1) / 2)
            - mp.loggamma(nu / 2)
            - mp.log(mp.sqrt(nu * mp.pi) * sigma)
            - (nu + 1) / 2 * mp.log(1 + z * z / nu)
        )

    def lower(z: Any) -> Any:
        """Return ``P(T <= z)`` for ``z <= 0`` through the beta function.

        References:
            [REF-NIST-DLMF-BETA]. See the factory; for an
        argument above one half the complementary form is used (a classical
        identity, not read).

        """
        argument = nu / (nu + z * z)
        if argument > mpf(1) / 2:
            # I_x(a, b) = 1 - I_(1-x)(b, a), with 1 - x = z^2/(nu + z^2).
            other = z * z / (nu + z * z)
            half = mpf(1) / 2
            return (1 - mp.betainc(half, nu / 2, 0, other, regularized=True)) / 2
        return mp.betainc(nu / 2, mpf(1) / 2, 0, argument, regularized=True) / 2

    def cdf(x: Any) -> Any:
        """Return the distribution function.

        References:
            [REF-NIST-DLMF-BETA]. Symmetry about ``mu``.

        """
        z = (x - mu) / sigma
        return lower(z) if z <= 0 else 1 - lower(-z)

    def sf(x: Any) -> Any:
        """Return the survival function.

        References:
            [REF-NIST-DLMF-BETA]. Symmetry about ``mu``.

        """
        z = (x - mu) / sigma
        return lower(-z) if z >= 0 else 1 - lower(z)

    return {"logpdf": logpdf, "pdf": lambda x: mp.exp(logpdf(x)), "cdf": cdf, "sf": sf}


def _weibull(shape: Any, scale: Any) -> Fns:
    """Return the Weibull law with shape ``k`` and scale ``lambda``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. Evaluates ``S(x) = exp(-(x/lambda)^k)``.

    """

    def logpdf(x: Any) -> Any:
        """Return the log density.

        References:
            [REF-NIST-DLMF-ELEMENTARY]. Evaluates ``log(k/lambda) + (k-1)
            log(x/lambda) - (x/lambda)^k``.

        """
        t = x / scale
        return mp.log(shape / scale) + (shape - 1) * mp.log(t) - t**shape

    return {
        "logpdf": logpdf,
        "pdf": lambda x: mp.exp(logpdf(x)),
        "cdf": lambda x: -mp.expm1(-((x / scale) ** shape)),
        "sf": lambda x: mp.exp(-((x / scale) ** shape)),
    }


def _exponential(rate: Any) -> Fns:
    """Return the exponential law with rate ``lambda``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. Evaluates ``S(x) = exp(-lambda x)``.

    """
    return {
        "logpdf": lambda x: mp.log(rate) - rate * x,
        "pdf": lambda x: rate * mp.exp(-rate * x),
        "cdf": lambda x: -mp.expm1(-rate * x),
        "sf": lambda x: mp.exp(-rate * x),
    }


def _rayleigh(scale: Any) -> Fns:
    """Return the Rayleigh law with scale ``sigma``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. Evaluates ``S(x) = exp(-x^2/(2 sigma^2))``.

    """

    def half_square(x: Any) -> Any:
        """Return the cumulative hazard ``x^2/(2 sigma^2)``.

        References:
            [REF-NIST-DLMF-ELEMENTARY]. Evaluates ``(x/sigma)^2/2``.

        """
        return (x / scale) ** 2 / 2

    def logpdf(x: Any) -> Any:
        """Return the log density.

        References:
            [REF-NIST-DLMF-ELEMENTARY]. Evaluates ``log x - 2 log sigma - h``.

        """
        return mp.log(x) - 2 * mp.log(scale) - half_square(x)

    return {
        "logpdf": logpdf,
        "pdf": lambda x: mp.exp(logpdf(x)),
        "cdf": lambda x: -mp.expm1(-half_square(x)),
        "sf": lambda x: mp.exp(-half_square(x)),
    }


def _gumbel(mu: Any, beta: Any, kind: str) -> Fns:
    """Return the Gumbel law for maxima or minima.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. Maximum: ``F = exp(-exp(-z))``; minimum:
        the reflection ``F(x) = 1 - exp(-exp(z))``, ``z = (x - mu)/beta``.

    """
    sign = 1 if kind == "max" else -1

    def logpdf(x: Any) -> Any:
        """Return the log density in the reflected coordinate.

        References:
            [REF-NIST-DLMF-ELEMENTARY]. Evaluates ``-log beta - w - exp(-w)``.

        """
        w = sign * (x - mu) / beta
        return -mp.log(beta) - w - mp.exp(-w)

    def lower(w: Any) -> Any:
        """Return ``exp(-exp(-w))``.

        References:
            [REF-NIST-DLMF-ELEMENTARY]. The maximum-form lower tail.

        """
        return mp.exp(-mp.exp(-w))

    def upper(w: Any) -> Any:
        """Return ``1 - exp(-exp(-w))`` through ``expm1``.

        References:
            [REF-NIST-DLMF-ELEMENTARY]. The maximum-form upper tail.

        """
        return -mp.expm1(-mp.exp(-w))

    def reflected(x: Any) -> Any:
        """Return the reflected standardized point.

        References:
            [REF-NIST-DLMF-ELEMENTARY]. ``w = +-(x - mu)/beta``.

        """
        return sign * (x - mu) / beta

    return {
        "logpdf": logpdf,
        "pdf": lambda x: mp.exp(logpdf(x)),
        "cdf": lambda x: lower(reflected(x)) if sign == 1 else upper(reflected(x)),
        "sf": lambda x: upper(reflected(x)) if sign == 1 else lower(reflected(x)),
    }


def _logistic(mu: Any, s: Any) -> Fns:
    """Return the logistic law with location ``mu`` and scale ``s``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F = 1/(1 + exp(-z))``, ``z = (x - mu)/s``.

    """

    def logpdf(x: Any) -> Any:
        """Return the log density.

        References:
            [REF-NIST-DLMF-ELEMENTARY]. Evaluates ``-log s - z - 2 log(1 +
            exp(-z))``.

        """
        z = (x - mu) / s
        return -mp.log(s) - z - 2 * mp.log(1 + mp.exp(-z))

    return {
        "logpdf": logpdf,
        "pdf": lambda x: mp.exp(logpdf(x)),
        "cdf": lambda x: 1 / (1 + mp.exp(-(x - mu) / s)),
        "sf": lambda x: 1 / (1 + mp.exp((x - mu) / s)),
    }


def _cauchy(loc: Any, scale: Any) -> Fns:
    """Return the Cauchy law with location ``loc`` and scale ``scale``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F = atan2(1, -z)/pi``, ``S = atan2(1, z)/pi``.

    """

    def logpdf(x: Any) -> Any:
        """Return the log density.

        References:
            [REF-NIST-DLMF-ELEMENTARY]. Evaluates ``-log(pi s) - log(1 + z^2)``.

        """
        z = (x - loc) / scale
        return -mp.log(mp.pi * scale) - mp.log(1 + z * z)

    return {
        "logpdf": logpdf,
        "pdf": lambda x: mp.exp(logpdf(x)),
        "cdf": lambda x: mp.atan2(1, -(x - loc) / scale) / mp.pi,
        "sf": lambda x: mp.atan2(1, (x - loc) / scale) / mp.pi,
    }


def _chi_square(nu: Any) -> Fns:
    """Return the chi-square law with ``nu`` degrees of freedom.

    References:
        [REF-NIST-DLMF-GAMMA, Chapter 8]. The gamma law with shape ``nu/2``
        and rate one half.

    """
    return _gamma(nu / 2, mpf(1) / 2)


def _fisher_f(nu1: Any, nu2: Any) -> Fns:
    """Return the F law with ``nu1`` and ``nu2`` degrees of freedom.

    References:
        [REF-NIST-DLMF-BETA]. ``F(x) = I_y(nu1/2, nu2/2)`` and ``S(x) =
        I_(1-y)(nu2/2, nu1/2)`` with ``y = nu1 x/(nu1 x + nu2)`` and ``1 - y =
        nu2/(nu1 x + nu2)`` formed directly (a classical identity, not read).

    """
    a, b = nu1 / 2, nu2 / 2
    log_beta = mp.loggamma(a) + mp.loggamma(b) - mp.loggamma(a + b)

    def logpdf(x: Any) -> Any:
        """Return the log density.

        References:
            [REF-NIST-DLMF-BETA]. Evaluates ``a log y + b log(1-y) - log x -
            log B(a, b)``.

        """
        denominator = nu1 * x + nu2
        return (
            a * mp.log(nu1 * x / denominator)
            + b * mp.log(nu2 / denominator)
            - mp.log(x)
            - log_beta
        )

    return {
        "logpdf": logpdf,
        "pdf": lambda x: mp.exp(logpdf(x)),
        "cdf": lambda x: mp.betainc(
            a, b, 0, nu1 * x / (nu1 * x + nu2), regularized=True
        ),
        "sf": lambda x: mp.betainc(b, a, 0, nu2 / (nu1 * x + nu2), regularized=True),
    }


def _pareto(scale: Any, shape: Any) -> Fns:
    """Return the Pareto (type I) law with minimum ``scale`` and tail ``shape``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``S(x) = (scale/x)^shape`` for ``x >= scale``.

    """

    def hazard(x: Any) -> Any:
        """Return the cumulative hazard ``shape log(x/scale)`` (zero below).

        References:
            [REF-NIST-DLMF-ELEMENTARY]. Evaluates ``shape log(x/scale)``.

        """
        return shape * mp.log(x / scale) if x >= scale else mpf(0)

    def logpdf(x: Any) -> Any:
        """Return the log density (``-inf`` below the support).

        References:
            [REF-NIST-DLMF-ELEMENTARY]. Evaluates ``log(shape/scale) -
            (shape + 1) log(x/scale)``.

        """
        if x < scale:
            return -mp.inf
        return mp.log(shape / scale) - (shape + 1) * mp.log(x / scale)

    return {
        "logpdf": logpdf,
        "pdf": lambda x: mp.exp(logpdf(x)),
        "cdf": lambda x: -mp.expm1(-hazard(x)),
        "sf": lambda x: mp.exp(-hazard(x)),
    }


def _gpd(mu: Any, sigma: Any, xi: Any) -> Fns:
    """Return the generalized Pareto law (shape ``xi >= 0`` regimes only).

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``S(x) = (1 + xi z)^(-1/xi)`` and
        ``exp(-z)`` at ``xi = 0``, with ``z = (x - mu)/sigma``.

    """

    def hazard(x: Any) -> Any:
        """Return ``log1p(xi z)/xi`` (``z`` at ``xi = 0``), zero below ``mu``.

        References:
            [REF-NIST-DLMF-ELEMENTARY]. The cumulative hazard.

        """
        z = (x - mu) / sigma
        if z < 0:
            return mpf(0)
        return z if xi == 0 else mp.log1p(xi * z) / xi

    def logpdf(x: Any) -> Any:
        """Return the log density (``-inf`` below ``mu``).

        References:
            [REF-NIST-DLMF-ELEMENTARY]. Evaluates ``-log sigma - (1/xi + 1)
            log1p(xi z)``.

        """
        z = (x - mu) / sigma
        if z < 0:
            return -mp.inf
        if xi == 0:
            return -mp.log(sigma) - z
        return -mp.log(sigma) - (1 / xi + 1) * mp.log1p(xi * z)

    return {
        "logpdf": logpdf,
        "pdf": lambda x: mp.exp(logpdf(x)),
        "cdf": lambda x: -mp.expm1(-hazard(x)),
        "sf": lambda x: mp.exp(-hazard(x)),
    }


# Each entry: family name, factory(params as mpf), support kind, regimes with
# double parameters, SciPy frozen-law builder and the SciPy keyword record.
FAMILIES: list[dict[str, Any]] = [
    {
        "family": "normal",
        "factory": lambda p: _normal(p["mu"], p["sigma"]),
        "support": "real",
        "reach": 14,
        "regimes": [
            {"mu": 0.0, "sigma": 1.0},
            {"mu": 1000.0, "sigma": 0.001953125},
            {"mu": -3.0, "sigma": 64.0},
        ],
        "scipy": lambda p: st.norm(loc=p["mu"], scale=p["sigma"]),
        "scipy_params": lambda p: {"loc": p["mu"], "scale": p["sigma"]},
    },
    {
        "family": "lognormal",
        "factory": lambda p: _lognormal(p["mu"], p["sigma"]),
        "support": "positive",
        "reach": 746,
        "regimes": [
            {"mu": 0.0, "sigma": 1.0},
            {"mu": 2.0, "sigma": 0.25},
            {"mu": -5.0, "sigma": 3.0},
        ],
        "scipy": lambda p: st.lognorm(s=p["sigma"], scale=math.exp(p["mu"])),
        "scipy_params": lambda p: {"s": p["sigma"], "scale": math.exp(p["mu"])},
    },
    {
        "family": "gamma",
        "factory": lambda p: _gamma(p["shape"], p["rate"]),
        "support": "positive",
        "reach": 746,
        "regimes": [
            {"shape": 0.1, "rate": 1.0},
            {"shape": 2.5, "rate": 0.5},
            {"shape": 1000.0, "rate": 8.0},
        ],
        "scipy": lambda p: st.gamma(a=p["shape"], scale=1.0 / p["rate"]),
        "scipy_params": lambda p: {"a": p["shape"], "scale": 1.0 / p["rate"]},
    },
    {
        "family": "beta",
        "factory": lambda p: _beta(p["alpha"], p["beta"]),
        "support": "unit",
        "reach": 746,
        "regimes": [
            {"alpha": 0.5, "beta": 0.5},
            {"alpha": 2.0, "beta": 5.0},
            {"alpha": 100.0, "beta": 150.0},
        ],
        "scipy": lambda p: st.beta(p["alpha"], p["beta"]),
        "scipy_params": lambda p: {"a": p["alpha"], "b": p["beta"]},
    },
    {
        "family": "student_t",
        "factory": lambda p: _student_t(p["nu"], p["mu"], p["sigma"]),
        "support": "real",
        "reach": 800,
        "regimes": [
            {"nu": 1.5, "mu": 0.0, "sigma": 1.0},
            {"nu": 5.0, "mu": 0.0, "sigma": 1.0},
            {"nu": 30.0, "mu": 2.0, "sigma": 0.5},
        ],
        "scipy": lambda p: st.t(df=p["nu"], loc=p["mu"], scale=p["sigma"]),
        "scipy_params": lambda p: {
            "df": p["nu"],
            "loc": p["mu"],
            "scale": p["sigma"],
        },
    },
    {
        "family": "weibull",
        "factory": lambda p: _weibull(p["shape"], p["scale"]),
        "support": "positive",
        "reach": 746,
        "regimes": [
            {"shape": 0.5, "scale": 1.0},
            {"shape": 2.0, "scale": 3.0},
            {"shape": 10.0, "scale": 0.5},
        ],
        "scipy": lambda p: st.weibull_min(c=p["shape"], scale=p["scale"]),
        "scipy_params": lambda p: {"c": p["shape"], "scale": p["scale"]},
    },
    {
        "family": "exponential",
        "factory": lambda p: _exponential(p["rate"]),
        "support": "positive",
        "reach": 746,
        "regimes": [
            {"rate": 1.0},
            {"rate": 0.25},
            {"rate": 1024.0},
            {"rate": 2.0**-664},
        ],
        "scipy": lambda p: st.expon(scale=1.0 / p["rate"]),
        "scipy_params": lambda p: {"scale": 1.0 / p["rate"]},
    },
]


# The families added by the log-tail repair. (``reach`` is the half-width of
# the search in ``w`` with ``x = sinh(w)``: 9 spans ``|x|`` up to 4000, enough
# for every level of the Gumbel and logistic laws and small enough that
# ``exp(exp(x))`` stays representable; the Cauchy law needs the wide range.)
# They are generated after every
# family above, so the records above keep their identifiers. ``floor`` names
# the lower end of a support that does not start at zero (a point at or below
# it is not a usable argument); ``extra_levels`` adds probability levels that
# only a regime with a tiny tail index reaches; ``quad_params`` maps the
# parameters to the (centre, scale) pair of the integration cross-check, and
# ``quad: False`` skips that check (a density with a jump).
NEW_FAMILIES: list[dict[str, Any]] = [
    {
        "family": "rayleigh",
        "factory": lambda p: _rayleigh(p["scale"]),
        "support": "positive",
        "reach": 746,
        "regimes": [{"scale": 1.0}, {"scale": 1e200}],
        "scipy": lambda p: st.rayleigh(scale=p["scale"]),
        "scipy_params": lambda p: {"scale": p["scale"]},
    },
    {
        "family": "gumbel",
        "factory": lambda p: _gumbel(p["mu"], p["beta"], p["kind"]),
        "support": "real",
        "reach": 9,
        "regimes": [
            {"mu": 0.0, "beta": 1.0, "kind": "max"},
            {"mu": 0.0, "beta": 1.0, "kind": "min"},
        ],
        "scipy": lambda p: (st.gumbel_r if p["kind"] == "max" else st.gumbel_l)(
            loc=p["mu"], scale=p["beta"]
        ),
        "scipy_params": lambda p: {
            "dist": "gumbel_r" if p["kind"] == "max" else "gumbel_l",
            "loc": p["mu"],
            "scale": p["beta"],
        },
        "affine": lambda p: (p["mu"], p["beta"]),
        # The doubly exponential density overflows the tanh-sinh nodes that
        # reach far into the light tail; the closed form is elementary.
        "quad": False,
        "quad_params": lambda p: {"mu": p["mu"], "sigma": p["beta"]},
    },
    {
        "family": "logistic",
        "factory": lambda p: _logistic(p["mu"], p["s"]),
        "support": "real",
        "reach": 9,
        "regimes": [
            {"mu": 0.0, "s": 1.0},
            {"mu": -100.0, "s": 0.001953125},
        ],
        "scipy": lambda p: st.logistic(loc=p["mu"], scale=p["s"]),
        "scipy_params": lambda p: {"loc": p["mu"], "scale": p["s"]},
        "affine": lambda p: (p["mu"], p["s"]),
        "quad_params": lambda p: {"mu": p["mu"], "sigma": p["s"]},
    },
    {
        "family": "cauchy",
        "factory": lambda p: _cauchy(p["loc"], p["scale"]),
        "support": "real",
        "reach": 800,
        "regimes": [
            {"loc": 0.0, "scale": 1.0},
            {"loc": 0.0, "scale": 1e-300},
        ],
        "scipy": lambda p: st.cauchy(loc=p["loc"], scale=p["scale"]),
        "scipy_params": lambda p: {"loc": p["loc"], "scale": p["scale"]},
        "affine": lambda p: (p["loc"], p["scale"]),
        "quad_params": lambda p: {"mu": p["loc"], "sigma": p["scale"]},
    },
    {
        "family": "chi_square",
        "factory": lambda p: _chi_square(p["nu"]),
        "support": "positive",
        "reach": 746,
        "regimes": [{"nu": 1.0}, {"nu": 250.0}],
        "scipy": lambda p: st.chi2(df=p["nu"]),
        "scipy_params": lambda p: {"df": p["nu"]},
    },
    {
        "family": "fisher_f",
        "factory": lambda p: _fisher_f(p["nu1"], p["nu2"]),
        "support": "positive",
        "reach": 746,
        "regimes": [
            {"nu1": 1.0, "nu2": 200.0},
            {"nu1": 5.0, "nu2": 5.0},
        ],
        "scipy": lambda p: st.f(dfn=p["nu1"], dfd=p["nu2"]),
        "scipy_params": lambda p: {"dfn": p["nu1"], "dfd": p["nu2"]},
    },
    {
        "family": "gpd",
        "factory": lambda p: _gpd(p["mu"], p["sigma"], p["xi"]),
        "support": "positive",
        "reach": 746,
        "regimes": [
            {"mu": 0.0, "sigma": 1e100, "xi": 0.0},
            {"mu": 0.0, "sigma": 0.5, "xi": 1.5},
        ],
        "scipy": lambda p: st.genpareto(c=p["xi"], loc=p["mu"], scale=p["sigma"]),
        "scipy_params": lambda p: {"c": p["xi"], "loc": p["mu"], "scale": p["sigma"]},
    },
    {
        "family": "pareto",
        "factory": lambda p: _pareto(p["scale"], p["shape"]),
        "support": "positive",
        "reach": 746,
        "floor": lambda p: p["scale"],
        "extra_levels": (
            ("lower", "1e-315"),
            ("lower", "1e-310"),
            ("lower", "1e-305"),
        ),
        "quad": False,
        "regimes": [
            {"scale": 1.0, "shape": 3.0},
            {"scale": 1.0, "shape": 1e-300},
        ],
        "scipy": lambda p: st.pareto(b=p["shape"], scale=p["scale"]),
        "scipy_params": lambda p: {"b": p["shape"], "scale": p["scale"]},
    },
]


def _exact(params: dict[str, float]) -> dict[str, Any]:
    """Convert double parameters to exact mpf values.

    References:
        No mathematical equation is evaluated.

    """
    return {
        key: value if isinstance(value, str) else mpf(value)
        for key, value in params.items()
    }


def _tail_solve(
    fns: Fns,
    support: str,
    mass: Any,
    upper: bool,
    digits: int,
    reach: int,
    affine: tuple[Any, Any] | None = None,
) -> Any:
    """Solve ``T(x) = mass`` for the lower (cdf) or upper (sf) tail ``T``.

    A bisection on a transformed variable brackets the root, then Newton's
    method with the exact density polishes it to the working precision, and a
    perturbation of 1e-30 on either side must straddle the mass. ``None`` is
    returned when the root lies outside the search range (the point is then
    skipped; ``reach`` is 746 for the positive and unit supports, which spans
    ``exp(-746)`` to ``exp(746)`` and so every normal or subnormal double, and
    is wide enough for the real-line families, so that this happens only for
    roots that no double can represent). ``None`` is returned also where the
    density at the iterate is zero (a root so close to the edge of the support
    that the working precision cannot separate it). On the real line
    ``affine = (centre, scale)`` replaces ``x = sinh(w)`` by
    ``x = centre + scale sinh(w)``, so that a law with a tiny scale is
    resolved relative to its own scale; the root snaps to ``centre`` when it is
    within ``1e-(digits-10)`` scales of it.

    References:
        [REF-NIST-DLMF]. Root finding on a monotone function; the caller
        checks the result at two precisions.

    """
    tail = fns["sf"] if upper else fns["cdf"]
    centre, scale = affine if affine is not None else (mpf(0), mpf(1))

    def point(w: Any) -> Any:
        """Map the search variable to the support.

        References:
            No mathematical equation is evaluated.

        """
        return centre + scale * mp.sinh(w) if support == "real" else mp.exp(w)

    if support == "real":
        low, high = mpf(-reach), mpf(reach)
    elif support == "positive":
        low, high = mpf(-reach), mpf(reach)
    else:
        low, high = mpf(-reach), mpf(0)
    sign = -1 if upper else 1
    if sign * (tail(point(low)) - mass) >= 0 or sign * (tail(point(high)) - mass) < 0:
        return None
    for _ in range(70):
        middle = (low + high) / 2
        if sign * (tail(point(middle)) - mass) < 0:
            low = middle
        else:
            high = middle
    x = point((low + high) / 2)
    edge = 1 - mpf(10) ** (-(digits - 10))
    if support == "unit" and x > edge:
        return None
    tol = mpf(10) ** (-(digits - 8))
    for _ in range(60):
        density = mp.exp(fns["logpdf"](x))
        if density == 0:
            return None
        step = (tail(x) - mass) / (sign * density)
        while not _inside(x - step, support):
            step /= 2
        x -= step
        if support == "unit" and x > edge:
            return None
        if abs(step) <= tol * abs(x):
            break
        if support == "real" and abs(x - centre) <= scale * mpf(10) ** (-(digits + 20)):
            break
    else:
        if support == "unit":
            return None
        raise RuntimeError(f"Newton iteration did not converge: mass={mass}")
    if support == "real" and abs(x - centre) < scale * mpf(10) ** (-(digits - 10)):
        return centre
    if x != 0:
        # The root must be bracketed by a relative perturbation of 1e-30.
        nudge = mpf(10) ** -30 * abs(x)
        if not (
            sign * (tail(x - nudge) - mass) <= 0 <= sign * (tail(x + nudge) - mass)
        ):
            raise RuntimeError(f"root not bracketed: x={x}, mass={mass}")
    return x


def _inside(x: Any, support: str) -> bool:
    """Say whether ``x`` lies strictly inside the support kind.

    References:
        No mathematical equation is evaluated.

    """
    if support == "real":
        return True
    return bool(x > 0) and (support == "positive" or bool(x < 1))


def _inverse_residual(make: Callable[[], Fns], text: str, p: float, upper: bool) -> int:
    """Return ``-log10`` of the relative residual of a stored inverse.

    The stored (rounded) root ``x`` is evaluated at 90 digits and the tail
    function ``T`` of the smaller side is compared with its mass:
    ``|T(x) - m| / m``. A root of zero is judged by the absolute residual.
    Raises ``RuntimeError`` when the residual exceeds ``RESIDUAL_LIMIT`` plus
    the effect of rounding the root to ``STORED_DIGITS`` digits.

    References:
        [REF-NIST-DLMF]. A residual test independent of how the iteration
        stopped.

    """
    with mpmath.workdps(CHECK_DIGITS):
        fns = make()
        x = mpf(text)
        exact = mpf(p)
        small = exact <= mpf(1) / 2
        mass = exact if small else 1 - exact
        use_sf = upper if small else not upper
        value = fns["sf" if use_sf else "cdf"](x)
        residual = abs(value - mass) / (mass if x != 0 else 1)
        # Rounding the root to 50 significant digits moves it by at most
        # 5e-50 |x| (half a unit of the last place, which is 1e-49 |x| when the
        # leading digit is 1), so T moves by about 1e-49 * x f(x) / m relative
        # to the mass; that sensitivity is allowed for.
        sensitivity = abs(x) * mp.exp(fns["logpdf"](x)) / mass if x != 0 else 0
        allowed = RESIDUAL_LIMIT + mpf(10) ** -49 * sensitivity
        if residual > allowed:
            raise RuntimeError(f"inverse residual {residual} at {text} for p={p}")
        return 999 if residual == 0 else int(-mp.log10(residual))


def _affine_of(spec: dict[str, Any], params: dict[str, float]) -> Any:
    """Return the ``(centre, scale)`` pair of a real-line family, or ``None``.

    The pair is converted at the precision in force, so it is called inside
    the ``workdps`` block of each solve.

    References:
        No mathematical equation is evaluated.

    """
    if "affine" not in spec:
        return None
    return tuple(mpf(v) for v in spec["affine"](_exact(params)))


def _quantile(
    fns: Fns,
    support: str,
    p: float | str,
    digits: int,
    reach: int,
    *,
    upper: bool,
    affine: tuple[Any, Any] | None = None,
) -> Any:
    """Return ``Q(p)`` (``upper=False``) or ``S^-1(p)`` for the exact double ``p``.

    References:
        [REF-NIST-DLMF]. Solves in the smaller tail so that no mass is lost
        to cancellation; for ``p`` above one half ``1 - p`` of a double is exact
        in mpmath, and for ``p`` at most one half ``p`` itself is used.

    """
    exact = mpf(p)
    if exact <= mpf(1) / 2:
        return _tail_solve(fns, support, exact, upper, digits, reach, affine)
    return _tail_solve(fns, support, 1 - exact, not upper, digits, reach, affine)


def _log_tail(own: Any, other: Any) -> Any:
    """Return ``log(own)`` where ``own`` and ``other`` sum to one.

    The logarithm of the larger one of two complementary probabilities is
    taken as ``log1p(-smaller)`` so that it keeps its digits (a value such as
    ``1 - 1e-300`` is not representable at 60 digits, ``1e-300`` is).

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``log(1 - s) = log1p(-s)``.

    """
    if own <= mpf(1) / 2:
        return mp.log(own)
    return mp.log1p(-other)


def _agree(a: Any, b: Any) -> int:
    """Return the number of agreeing significant digits of two mpf values.

    References:
        No mathematical equation is evaluated.

    """
    if a == b:
        return 999
    scale = max(abs(a), abs(b))
    return int(-mp.log10(abs(a - b) / scale))


def _fmt(value: Any) -> str:
    """Format an mpf as a decimal string of ``STORED_DIGITS`` digits.

    References:
        No mathematical equation is evaluated.

    """
    if value == 0:
        return "0"
    if value == -mp.inf:
        return "-inf"
    return str(mp.nstr(value, STORED_DIGITS, min_fixed=1, max_fixed=0))


def _scipy_value(value: Any) -> Any:
    """Make a SciPy float JSON-safe (finite numbers stay numbers).

    References:
        No mathematical equation is evaluated.

    """
    number = float(value)
    if math.isfinite(number):
        return number
    return "nan" if math.isnan(number) else ("inf" if number > 0 else "-inf")


def _two_precision(evaluate: Callable[[int], Any]) -> tuple[str, int]:
    """Evaluate at both precisions; return the stored text and agreement.

    The text is the primary value rounded to ``STORED_DIGITS`` digits; the
    agreement compares the 90-digit value with that rounded text, so the
    rounding itself is part of what is tested.

    References:
        No mathematical equation is evaluated.

    """
    with mpmath.workdps(PRIMARY_DIGITS):
        text = _fmt(evaluate(PRIMARY_DIGITS))
    with mpmath.workdps(CHECK_DIGITS):
        second = evaluate(CHECK_DIGITS)
        first = -mp.inf if text == "-inf" else mpf(text)
        if first == -mp.inf and second == -mp.inf:
            return text, 999
        return text, _agree(second, first)


def _representable(value: float, support: str, floor: float | None = None) -> bool:
    """Say whether a root is a usable double argument or level.

    ``floor`` is the lower end of a support that does not start at zero; a
    root at or below it is not a point of the support.

    References:
        No mathematical equation is evaluated.

    """
    if not math.isfinite(value):
        return False
    if floor is not None and value <= floor:
        return False
    if support == "real":
        return True
    if value == 0.0:
        return False
    if abs(value) < FLOAT_MIN_NORMAL:
        return False
    return not (support == "unit" and value >= 1.0)


class _Collector:
    """Collect records and count candidates dropped by the precision test.

    References:
        No mathematical equation is evaluated.

    """

    def __init__(self, base: dict[str, Any]) -> None:
        """Store the fields shared by all records of one regime.

        References:
            No mathematical equation is evaluated.

        """
        self.base = base
        self.records: list[dict[str, Any]] = []
        self.dropped = 0
        self.dropped_items: list[str] = []

    def add(
        self,
        function: str,
        arg_kind: str,
        arg: float,
        evaluate: Callable[[int], Any],
        library: Any,
    ) -> None:
        """Append one record or count it as dropped.

        References:
            No mathematical equation is evaluated.

        """
        text, agreement = _two_precision(evaluate)
        if agreement < MIN_AGREEMENT:
            self.dropped += 1
            self.dropped_items.append(
                f"{self.base['family']} {self.base['params']} {function} "
                f"{arg_kind}={arg!r} agreement={agreement}"
            )
            return
        self.records.append(
            {
                **self.base,
                "function": function,
                arg_kind: arg,
                "mpmath": text,
                "scipy": _scipy_value(library),
                "digits": PRIMARY_DIGITS,
                "agree_digits": min(agreement, 99),
            }
        )


def _continuous_log(fns: Fns, function: str, x: Any) -> Any:
    """Return ``log F(x)`` or ``log S(x)`` without losing the larger tail.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. See ``_log_tail``.

    """
    cdf, sf = fns["cdf"](x), fns["sf"](x)
    return _log_tail(cdf, sf) if function == "logcdf" else _log_tail(sf, cdf)


def continuous_records(
    spec: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[str], int]:
    """Build all records of one continuous family.

    Returns:
        Records, descriptions of dropped candidate records, and the smallest number
        of digits by which the integration cross-check agreed.

    References:
        [REF-NIST-DLMF-GAMMA]. Tail levels are the fixed grid above.

    """
    support = spec["support"]
    reach = spec["reach"]
    levels = POINT_LEVELS + tuple(spec.get("extra_levels", ()))
    out: list[dict[str, Any]] = []
    dropped: list[str] = []
    quad_min = 999
    for params in spec["regimes"]:
        frozen = spec["scipy"](params)
        collector = _Collector(
            {
                "family": spec["family"],
                "params": params,
                "scipy_params": spec["scipy_params"](params),
            }
        )

        def make(params: dict[str, float] = params) -> Fns:
            """Build the functions at the precision in force.

            References:
                No mathematical equation is evaluated.

            """
            return spec["factory"](_exact(params))

        floor = spec["floor"](params) if "floor" in spec else None
        points: list[float] = []
        with mpmath.workdps(PRIMARY_DIGITS):
            fns = make()
            affine = _affine_of(spec, params)
            for side, level in levels:
                root = _quantile(
                    fns,
                    support,
                    level,
                    PRIMARY_DIGITS,
                    reach,
                    upper=side == "upper",
                    affine=affine,
                )
                if root is None:
                    continue
                value = float(root)
                if _representable(value, support, floor) and value not in points:
                    points.append(value)
        for x in points:
            for function in ("pdf", "logpdf", "cdf", "sf"):
                collector.add(
                    function,
                    "x",
                    x,
                    lambda d, f=function, x=x: make()[f](mpf(x)),
                    getattr(frozen, function)(x),
                )
            for function in ("logcdf", "logsf"):
                collector.add(
                    function,
                    "x",
                    x,
                    lambda d, f=function, x=x: _continuous_log(make(), f, mpf(x)),
                    getattr(frozen, function)(x),
                )
        for p in PROBABILITY_GRID:
            for function in ("ppf", "isf"):
                upper = function == "isf"
                with mpmath.workdps(PRIMARY_DIGITS):
                    root = _quantile(
                        make(),
                        support,
                        p,
                        PRIMARY_DIGITS,
                        reach,
                        upper=upper,
                        affine=affine,
                    )
                if root is None or not _representable(float(root), support, floor):
                    continue
                before = len(collector.records)
                collector.add(
                    function,
                    "p",
                    p,
                    lambda d, u=upper, p=p, sp=spec, pr=params: _quantile(
                        make(), support, p, d, reach, upper=u, affine=_affine_of(sp, pr)
                    ),
                    getattr(frozen, function)(p),
                )
                if len(collector.records) > before:
                    record = collector.records[-1]
                    record["residual_log10"] = _inverse_residual(
                        make, record["mpmath"], p, upper
                    )
        if spec.get("quad", True):
            quad_min = min(quad_min, _quad_check(spec, params, points))
        out.extend(collector.records)
        dropped += collector.dropped_items
    return out, dropped, quad_min


def _tail_integral(
    fns: Fns, support: str, params: dict[str, float], x: Any, lower: bool
) -> Any:
    """Integrate the density over one tail in a variable suited to the family.

    Positive laws integrate over ``t = log x``, the unit-interval law over
    ``log x`` (lower tail) or ``log(1 - x)`` (upper tail), and the real-line
    laws over ``z = (x - mu)/sigma``; the nodes of each piece are spaced
    geometrically so that the tanh-sinh rule sees a smooth integrand.

    References:
        [REF-NIST-DLMF-GAMMA]. Change of variables in a one-dimensional
        integral; no special function of the closed form is used.

    """
    inf = mp.inf
    offsets = [mpf(2) ** j / 1000 for j in range(18)]
    if support in {"positive", "unit"} and (lower or support == "positive"):
        top = mp.log(x)
        if lower:
            edges = [-inf] + [top - k for k in reversed(offsets)] + [top]
        else:
            edges = [top] + [top + k for k in offsets]
        return mp.quad(
            lambda t: mp.exp(fns["logpdf"](mp.exp(t)) + t), edges, maxdegree=10
        )
    if support == "unit":
        top = mp.log(1 - x)
        edges = [-inf] + [top - k for k in reversed(offsets)] + [top]
        return mp.quad(lambda s: mp.exp(fns["logpdf"](1 - mp.exp(s)) + s), edges)
    centre = mpf(params.get("mu", 0.0))
    scale = mpf(params.get("sigma", 1.0))
    z0 = (x - centre) / scale
    sgn = -1 if lower else 1
    steps = [mpf(m) / (1 + abs(z0)) for m in (0.3, 1, 3, 10, 30, 100)]
    ahead = [z0 + sgn * d for d in steps] + [z0 * f for f in (2, 10, 1000, 10**5)]
    ahead += [sgn * mpf(10) ** k for k in (1, 3, 5, 8)]
    # Unit-spaced doubling steps resolve a tail that decays like exp(-|z|)
    # far from the centre (the logistic and Gumbel laws at |z| = 2000).
    ahead += [z0 + sgn * mpf(2) ** j for j in range(13)]
    if lower:
        edges = [-inf] + sorted({c for c in ahead if c < z0}) + [z0]
    else:
        edges = [z0] + sorted({c for c in ahead if c > z0}) + [inf]
    return mp.quad(lambda z: scale * mp.exp(fns["logpdf"](centre + scale * z)), edges)


def _quad_check(spec: dict[str, Any], params: dict[str, float], xs: list[float]) -> int:
    """Cross-check cdf/sf by numerical integration of the density.

    Integrates the density over the smaller tail at 40 digits and returns the
    smallest agreement, in digits, with the closed-form value.

    References:
        [REF-NIST-DLMF-GAMMA]. A quadrature identity independent of the
        special-function route.

    """
    worst = 999
    shape = spec["quad_params"](params) if "quad_params" in spec else params
    with mpmath.workdps(40):
        fns = spec["factory"](_exact(params))
        for x in xs:
            xm = mpf(x)
            cdf, sf = fns["cdf"](xm), fns["sf"](xm)
            lower = cdf <= sf
            integral = _tail_integral(fns, spec["support"], shape, xm, lower)
            worst = min(worst, _agree(cdf if lower else sf, integral))
    return worst


@functools.cache
def _binomial_tables(n: int, p: float) -> tuple[tuple[Fraction, ...], ...]:
    """Return exact pmf, cdf and sf tuples of a binomial with double ``p``.

    References:
        [REF-ROSS-2019, Section 4.3]. Sums the exact rational masses
        ``C(n,k) p^k (1-p)^(n-k)``; ``p`` is the exact double value.

    """
    prob = Fraction(p)
    mass = [math.comb(n, k) * prob**k * (1 - prob) ** (n - k) for k in range(n + 1)]
    cdf: list[Fraction] = []
    running = Fraction(0)
    for value in mass:
        running += value
        cdf.append(running)
    sf = [Fraction(0)] * (n + 1)
    running = Fraction(0)
    for k in range(n, -1, -1):
        sf[k] = running
        running += mass[k]
    return tuple(mass), tuple(cdf), tuple(sf)


@functools.cache
def _poisson_tables(lam: float, digits: int) -> tuple[tuple[Any, ...], ...]:
    """Return pmf, cdf and sf tuples of a Poisson law up to a negligible tail.

    The masses follow ``m(k+1) = m(k) lambda/(k+1)`` from ``m(0) = exp(-lambda)``
    up to ``lambda + 120 sqrt(lambda + 1) + 1500``, far beyond any level used.

    References:
        [REF-ROSS-2019, Section 4.7]. Direct summation of positive terms.

    """
    with mpmath.workdps(digits):
        lam_m = mpf(lam)
        mass = [mp.exp(-lam_m)]
        for k in range(int(lam + 120 * math.sqrt(lam + 1) + 1500)):
            mass.append(mass[-1] * lam_m / (k + 1))
        cdf: list[Any] = []
        running = mpf(0)
        for value in mass:
            running += value
            cdf.append(running)
        sf: list[Any] = [mpf(0)] * len(mass)
        running = mpf(0)
        for k in range(len(mass) - 1, -1, -1):
            sf[k] = running
            running += mass[k]
    return tuple(mass), tuple(cdf), tuple(sf)


def _summed(mass: list[Any]) -> tuple[tuple[Any, ...], ...]:
    """Return the mass, cdf and sf tuples of a list of masses.

    The cdf is the running sum from zero and the sf the running sum from the
    end, so each tail is a sum of terms of its own size.

    References:
        [REF-ROSS-2019, Chapter 4]. Direct summation of positive terms.

    """
    cdf: list[Any] = []
    running = mpf(0)
    for value in mass:
        running += value
        cdf.append(running)
    sf: list[Any] = [mpf(0)] * len(mass)
    running = mpf(0)
    for k in range(len(mass) - 1, -1, -1):
        sf[k] = running
        running += mass[k]
    return tuple(mass), tuple(cdf), tuple(sf)


@functools.cache
def _geometric_tables(p: float, digits: int) -> tuple[tuple[Any, ...], ...]:
    """Return pmf, cdf and sf tuples of the failures-before-success geometric law.

    The masses follow ``m(k+1) = m(k) (1-p)`` from ``m(0) = p`` until they are
    below ``1e-1150``, past every level used.

    References:
        [REF-ROSS-2019, Section 4.5]. ``P(X = k) = p (1-p)^k``.

    """
    with mpmath.workdps(digits):
        prob = mpf(p)
        keep = 1 - prob
        mass = [prob]
        while mass[-1] > mpf(10) ** -1150:
            mass.append(mass[-1] * keep)
        return _summed(mass)


@functools.cache
def _negative_binomial_tables(
    r: int, p: float, digits: int
) -> tuple[tuple[Any, ...], ...]:
    """Return pmf, cdf and sf tuples of the negative binomial law.

    The masses follow ``m(k+1) = m(k) (k + r)(1 - p)/(k + 1)`` from
    ``m(0) = p^r`` until they are past the mean and below ``1e-1150``.

    References:
        [REF-ROSS-2019, Section 4.5]. ``P(X = k) = C(k+r-1, k) p^r (1-p)^k``.

    """
    with mpmath.workdps(digits):
        prob = mpf(p)
        keep = 1 - prob
        mass = [prob**r]
        mean = r * (1 - p) / p
        k = 0
        while k < mean or mass[-1] > mpf(10) ** -1150:
            mass.append(mass[-1] * (k + r) * keep / (k + 1))
            k += 1
        return _summed(mass)


_TABLE_CACHE: dict[tuple[str, str, int], tuple[tuple[Any, ...], ...]] = {}


def _tables(case: dict[str, Any], digits: int) -> tuple[tuple[Any, ...], ...]:
    """Return the mass, cdf and sf tables as mpf at the precision ``digits``.

    The result is cached per regime and precision.

    References:
        [REF-ROSS-2019, Chapter 4]. See the table builders.

    """
    key = (case["family"], json.dumps(case["params"], sort_keys=True), digits)
    if key not in _TABLE_CACHE:
        if case["family"] == "binomial":
            exact = _binomial_tables(case["params"]["n"], case["params"]["p"])
            with mpmath.workdps(digits):
                _TABLE_CACHE[key] = tuple(
                    tuple(mpf(v.numerator) / v.denominator for v in table)
                    for table in exact
                )
        elif case["family"] == "geometric":
            _TABLE_CACHE[key] = _geometric_tables(case["params"]["p"], digits)
        elif case["family"] == "negative_binomial":
            _TABLE_CACHE[key] = _negative_binomial_tables(
                case["params"]["r"], case["params"]["p"], digits
            )
        else:
            _TABLE_CACHE[key] = _poisson_tables(case["params"]["lam"], digits)
    return _TABLE_CACHE[key]


def _discrete_cases() -> list[dict[str, Any]]:
    """Return the binomial and Poisson regimes.

    References:
        No mathematical equation is evaluated.

    """
    cases: list[dict[str, Any]] = []
    for n, p in ((10, 0.3), (100, 0.01), (1000, 0.5), (1000, 0.999)):
        cases.append(
            {
                "family": "binomial",
                "params": {"n": n, "p": p},
                "scipy_params": {"n": n, "p": p},
                "frozen": st.binom(n, p),
            }
        )
    for lam in (0.01, 3.5, 100.0, 1000.0):
        cases.append(
            {
                "family": "poisson",
                "params": {"lam": lam},
                "scipy_params": {"mu": lam},
                "frozen": st.poisson(lam),
            }
        )
    return cases


def _new_discrete_cases() -> list[dict[str, Any]]:
    """Return the geometric and negative binomial regimes (added last).

    References:
        No mathematical equation is evaluated.

    """
    cases: list[dict[str, Any]] = []
    for p in (0.5, 0.1, 0.02):
        cases.append(
            {
                "family": "geometric",
                "params": {"p": p},
                "scipy_params": {"p": p, "loc": -1},
                "frozen": st.geom(p, loc=-1),
            }
        )
    for r, p in ((5, 0.5), (1000, 0.5), (3, 0.9)):
        cases.append(
            {
                "family": "negative_binomial",
                "params": {"r": r, "p": p},
                "scipy_params": {"n": r, "p": p},
                "frozen": st.nbinom(r, p),
            }
        )
    return cases


def _first(values: tuple[Any, ...], predicate: Callable[[Any], bool]) -> int:
    """Return the first index whose value satisfies ``predicate`` (or -1).

    References:
        No mathematical equation is evaluated.

    """
    for index, value in enumerate(values):
        if predicate(value):
            return index
    return -1


def _discrete_log(case: dict[str, Any], digits: int, function: str, k: int) -> Any:
    """Return the logarithm of a mass, cdf or sf entry of a table.

    References:
        [REF-ROSS-2019, Chapter 4]. The cdf and sf entries use ``_log_tail``.

    """
    mass, cdf, sf = _tables(case, digits)
    if function == "logpmf":
        return mp.log(mass[k])
    if function == "logcdf":
        return _log_tail(cdf[k], sf[k])
    return _log_tail(sf[k], cdf[k])


def _discrete_inverse(
    case: dict[str, Any], digits: int, p: float, *, upper: bool
) -> Any:
    """Return the discrete ``ppf`` (smallest ``k`` with ``F(k) >= p``) or ``isf``.

    The inverse survival function is the smallest ``k`` with ``S(k) <= p``.

    References:
        [REF-ROSS-2019, Chapter 4]. Table search with the exact double ``p``.

    """
    _, cdf, sf = _tables(case, digits)
    level = mpf(p)
    if upper:
        return mpf(_first(sf, lambda value: value <= level))
    return mpf(_first(cdf, lambda value: value >= level))


def discrete_records(case: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """Build all records of one discrete regime.

    References:
        [REF-ROSS-2019, Chapter 4]. Quantile convention: smallest ``k`` with
        ``F(k) >= p``; inverse survival: smallest ``k`` with ``S(k) <= q``.

    """
    collector = _Collector(
        {
            "family": case["family"],
            "params": case["params"],
            "scipy_params": case["scipy_params"],
        }
    )
    frozen = case["frozen"]
    _, cdf, sf = _tables(case, PRIMARY_DIGITS)
    ks = {0}
    with mpmath.workdps(PRIMARY_DIGITS):
        for level in ("1e-1000", "1e-400", "1e-320", 1e-300, 1e-12, 0.3, 0.7):
            ks.add(_first(cdf, lambda v, lv=level: v >= mpf(lv)))
        for level in (1e-12, 1e-300, "1e-320", "1e-400", "1e-1000"):
            ks.add(_first(sf, lambda v, lv=level: v <= mpf(lv)))
    ks.discard(-1)
    for k in sorted(ks):
        for function, index, library in (
            ("pmf", 0, frozen.pmf),
            ("cdf", 1, frozen.cdf),
            ("sf", 2, frozen.sf),
        ):
            collector.add(
                function,
                "k",
                k,
                lambda d, i=index, k=k: _tables(case, d)[i][k],
                library(k),
            )
        for function, library in (
            ("logpmf", frozen.logpmf),
            ("logcdf", frozen.logcdf),
            ("logsf", frozen.logsf),
        ):
            collector.add(
                function,
                "k",
                k,
                lambda d, f=function, k=k: _discrete_log(case, d, f, k),
                library(k),
            )
    for p in PROBABILITY_GRID:
        with mpmath.workdps(PRIMARY_DIGITS):
            exact = mpf(p)
            tie = any(abs(v - exact) < mpf(10) ** -40 * exact for v in cdf) or any(
                abs(v - exact) < mpf(10) ** -40 * exact for v in sf
            )
        if tie:
            collector.dropped_items.append(
                f"{case['family']} {case['params']} ppf/isf p={p!r} tie"
            )
            continue
        collector.add(
            "ppf",
            "p",
            p,
            lambda d, p=p: _discrete_inverse(case, d, p, upper=False),
            frozen.ppf(p),
        )
        collector.add(
            "isf",
            "p",
            p,
            lambda d, p=p: _discrete_inverse(case, d, p, upper=True),
            frozen.isf(p),
        )
    return collector.records, collector.dropped_items


def main(argv: list[str] | None = None) -> None:
    """Generate the data file and print a one-line summary.

    Args:
        argv: Command-line arguments; ``--output PATH`` selects the file to
            write (default: the fixture under ``tests/data``).

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description="Generate tail oracle data.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args(argv).output
    mp.dps = PRIMARY_DIGITS
    records: list[dict[str, Any]] = []
    dropped: list[str] = []
    quad_min = 999
    for spec in FAMILIES:
        found, lost, quad = continuous_records(spec)
        records.extend(found)
        dropped += lost
        quad_min = min(quad_min, quad)
    for case in _discrete_cases():
        found, lost = discrete_records(case)
        records.extend(found)
        dropped += lost
    # The families added by the log-tail repair come last so that the records
    # above keep their identifiers.
    for spec in NEW_FAMILIES:
        found, lost, quad = continuous_records(spec)
        records.extend(found)
        dropped += lost
        quad_min = min(quad_min, quad)
    for case in _new_discrete_cases():
        found, lost = discrete_records(case)
        records.extend(found)
        dropped += lost
    for index, record in enumerate(records):
        record["id"] = f"DT-{index + 1:04d}"
    meta = {
        "generator": "tools/oracles/generate_distribution_tail_oracles.py",
        "generator_version": GENERATOR_VERSION,
        "mpmath": mpmath.__version__,
        "scipy": scipy.__version__,
        "numpy": numpy.__version__,
        "python": platform.python_version(),
        "primary_digits": PRIMARY_DIGITS,
        "check_digits": CHECK_DIGITS,
        "min_agreement_digits": MIN_AGREEMENT,
        "stored_digits": STORED_DIGITS,
        "dropped_candidates": dropped,
        "quadrature_cross_check_min_digits": quad_min,
        "record_count": len(records),
        "conventions": {
            "ppf": "continuous: Q(p); discrete: smallest k with F(k) >= p",
            "isf": "continuous: S^-1(q); discrete: smallest k with S(k) <= q",
            "levels": "p and q are exact doubles; 1 - p is exact for p above one half",
            "inverse_residual": (
                "every continuous inverse: |T(x)-p|/p < 1e-42 at 90 digits"
            ),
        },
    }
    lines = [json.dumps(record, separators=(",", ":")) for record in records]
    text = '{"meta":' + json.dumps(meta, separators=(",", ":")) + ',"records":[\n'
    text += ",\n".join(lines) + "\n]}\n"
    output.write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(
        f"wrote {len(records)} records to {output} "
        f"(dropped {len(dropped)}, quadrature check >= {quad_min} digits)\n"
    )


if __name__ == "__main__":
    main()

"""Generate closed-form references for one-dimensional quadrature.

Run offline from the repository root::

    python tools/oracles/generate_quadrature_oracles.py

The script writes ``tests/data/quadrature_oracles.json``. Every record is a
definite integral of a named integrand over finite, half-infinite or infinite
limits, with the value taken from a closed form (an antiderivative, evaluated
by mpmath at the limits). The closed form is evaluated at two working
precisions (60 and 90 decimal digits) and a record is kept only if they agree
to at least 45 significant digits; the stored value has 40 digits. That is
precision stability, not proof of correctness, so every record also carries the
number of digits to which mpmath's own quadrature at 60 digits, applied to the
integrand itself, agrees with the closed form. A record whose agreement is
below 30 digits is dropped and listed in the header: the formula and the
integrand disagree, or the integrand is too hard for the check.

All numbers that a consumer has to turn into doubles (limits, integrand
parameters, the magnitude factor) are stored as decimal text. The reference is
that of the integrand defined by the *doubles* those strings denote, so the
producer converts them exactly as ``float()`` does (``mpf(float(text))``); the
reference of ``x**-0.9`` is the integral of ``x**-0.8999999999999999778``.
Infinite limits are the strings ``"inf"`` and ``"-inf"``.

The module imports nothing from ``uncertis``. The integrand identifiers are
mapped to mpmath functions here and, independently, to float functions in the
consumer. ``--output PATH`` writes elsewhere than the fixture, so the run can
be repeated without touching the repository.

References:
    [REF-NIST-DLMF-ELEMENTARY], [REF-NIST-DLMF]. The antiderivatives are
    classical closed forms, not read from these sources, written out in the
    functions below; the two-precision comparison and the mpmath quadrature
    cross-check are the evidence for them.

"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mpmath
from mpmath import mp, mpf

GENERATOR_VERSION = "1"
PRIMARY_DIGITS = 60
CHECK_DIGITS = 90
MIN_AGREEMENT = 45
MIN_QUAD_AGREEMENT = 30
STORED_DIGITS = 40
OUTPUT = Path(__file__).resolve().parents[2] / "tests" / "data"
OUTPUT = OUTPUT / "quadrature_oracles.json"

Params = dict[str, str]


def _number(text: str) -> Any:
    """Return the exact value of the double that ``float(text)`` yields.

    References:
        No mathematical equation is evaluated.

    """
    if text in ("inf", "+inf"):
        return mp.inf
    if text == "-inf":
        return -mp.inf
    return mpf(float(text))


def _is_inf(x: Any) -> bool:
    """Return whether ``x`` is an infinity.

    References:
        No mathematical equation is evaluated.

    """
    return bool(mp.isinf(x))


def _sign(x: Any) -> int:
    """Return the sign of ``x`` as an integer.

    References:
        No mathematical equation is evaluated.

    """
    return 1 if x > 0 else -1 if x < 0 else 0


def _f_exp(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``exp(x)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = exp(x)``.

    """
    return mpf(0) if x == -mp.inf else mp.exp(x)


def _f_exp_neg(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``exp(-x)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = -exp(-x)``.

    """
    return mpf(0) if x == mp.inf else -mp.exp(-x)


def _f_exp_neg_sq(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``exp(-x^2)``.

    References:
        [REF-NIST-DLMF, Chapter 7]. ``F(x) = sqrt(pi) erf(x)/2``.

    """
    return mp.sqrt(mp.pi) / 2 * mp.erf(x)


def _f_x2_exp_neg_sq(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``x^2 exp(-x^2)``.

    References:
        [REF-NIST-DLMF, Chapter 7]. ``F(x) = sqrt(pi) erf(x)/4 - x exp(-x^2)/2``.

    """
    tail = mpf(0) if _is_inf(x) else x * mp.exp(-x * x) / 2
    return mp.sqrt(mp.pi) / 4 * mp.erf(x) - tail


def _f_power(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``x^p`` for ``p > -1``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = x^(p+1)/(p+1)``.

    """
    q = p["p"]
    return mpf(0) if x == 0 else x ** (q + 1) / (q + 1)


def _f_log(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``log x``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = x log x - x``.

    """
    return mpf(0) if x == 0 else x * mp.log(x) - x


def _f_recip_1p(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``1/(1+x)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = log(1+x)``.

    """
    return mp.log(1 + x)


def _f_inv_cube(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``1/(1+x)^3``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = -1/(2 (1+x)^2)``.

    """
    return mpf(0) if _is_inf(x) else -1 / (2 * (1 + x) ** 2)


def _f_rational(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``1/(1+x^2)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = atan x``.

    """
    return mp.atan(x)


def _f_runge(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``1/(1+25 x^2)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = atan(5x)/5``.

    """
    return mp.atan(5 * x) / 5


def _f_lorentz(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``1/(1 + ((x-c)/w)^2)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = w atan((x-c)/w)``.

    """
    return p["w"] * mp.atan((x - p["c"]) / p["w"])


def _f_gaussian(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``exp(-((x-c)/w)^2/2)``.

    References:
        [REF-NIST-DLMF, Chapter 7]. ``F(x) = w sqrt(pi/2) erf((x-c)/(w sqrt 2))``.

    """
    return p["w"] * mp.sqrt(mp.pi / 2) * mp.erf((x - p["c"]) / (p["w"] * mp.sqrt(2)))


def _f_sin(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``sin x``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = -cos x``.

    """
    return -mp.cos(x)


def _f_sin_k(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``sin(k x)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = -cos(k x)/k``.

    """
    return -mp.cos(p["k"] * x) / p["k"]


def _f_cos_k(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``cos(k x)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = sin(k x)/k``.

    """
    return mp.sin(p["k"] * x) / p["k"]


def _f_x_sin_k(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``x sin(k x)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = sin(k x)/k^2 - x cos(k x)/k``.

    """
    k = p["k"]
    return mp.sin(k * x) / k**2 - x * mp.cos(k * x) / k


def _f_sqrt_disc(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``sqrt(1 - x^2)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = (x sqrt(1-x^2) + asin x)/2``.

    """
    return (x * mp.sqrt(1 - x * x) + mp.asin(x)) / 2


def _f_inv_sqrt_disc(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``1/sqrt(1 - x^2)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = asin x``.

    """
    return mp.asin(x)


def _f_abs_power(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``|x-c|^q`` for ``q > -1``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = (x-c)|x-c|^q/(q+1)``.

    """
    d = x - p["c"]
    return mpf(0) if d == 0 else d * abs(d) ** p["q"] / (p["q"] + 1)


def _f_exp_neg_abs(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``exp(-|x|)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = sign(x) (1 - exp(-|x|))``.

    """
    return _sign(x) * (1 - mp.exp(-abs(x)))


def _f_sech(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``1/cosh x``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = 2 atan(exp x)``.

    """
    return 2 * mp.atan(mp.exp(x))


def _f_x2_exp_neg(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``x^2 exp(-x)``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = -(x^2 + 2x + 2) exp(-x)``.

    """
    return mpf(0) if x == mp.inf else -(x * x + 2 * x + 2) * mp.exp(-x)


def _f_exp_neg_inv_sqrt(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``exp(-x)/sqrt(x)``.

    References:
        [REF-NIST-DLMF, Chapter 7]. ``F(x) = sqrt(pi) erf(sqrt x)``.

    """
    return mp.sqrt(mp.pi) * mp.erf(mp.sqrt(x))


def _f_exp_neg_cos(x: Any, p: dict[str, Any]) -> Any:
    """Return the antiderivative of ``exp(-x) cos x``.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. ``F(x) = exp(-x) (sin x - cos x)/2``.

    """
    return mpf(0) if x == mp.inf else mp.exp(-x) * (mp.sin(x) - mp.cos(x)) / 2


ANTIDERIVATIVES: dict[str, Callable[[Any, dict[str, Any]], Any]] = {
    "exp": _f_exp,
    "exp_neg": _f_exp_neg,
    "exp_neg_sq": _f_exp_neg_sq,
    "x2_exp_neg_sq": _f_x2_exp_neg_sq,
    "power": _f_power,
    "log": _f_log,
    "recip_1p": _f_recip_1p,
    "inv_cube": _f_inv_cube,
    "rational": _f_rational,
    "runge": _f_runge,
    "lorentz": _f_lorentz,
    "gaussian": _f_gaussian,
    "sin": _f_sin,
    "sin_k": _f_sin_k,
    "cos_k": _f_cos_k,
    "x_sin_k": _f_x_sin_k,
    "sqrt_disc": _f_sqrt_disc,
    "inv_sqrt_disc": _f_inv_sqrt_disc,
    "abs_power": _f_abs_power,
    "exp_neg_abs": _f_exp_neg_abs,
    "sech": _f_sech,
    "x2_exp_neg": _f_x2_exp_neg,
    "exp_neg_inv_sqrt": _f_exp_neg_inv_sqrt,
    "exp_neg_cos": _f_exp_neg_cos,
}


def integrand(name: str, p: dict[str, Any]) -> Callable[[Any], Any]:
    """Return the mpmath integrand of an identifier.

    Args:
        name: Integrand identifier.
        p: Parameters converted by ``_number``.

    Returns:
        A function of one mpmath number.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. The integrands are elementary functions
        written out below.

    """
    table: dict[str, Callable[[Any], Any]] = {
        "exp": lambda x: mp.exp(x),
        "exp_neg": lambda x: mp.exp(-x),
        "exp_neg_sq": lambda x: mp.exp(-x * x),
        "x2_exp_neg_sq": lambda x: x * x * mp.exp(-x * x),
        "power": lambda x: x ** p["p"],
        "log": lambda x: mp.log(x),
        "recip_1p": lambda x: 1 / (1 + x),
        "inv_cube": lambda x: 1 / (1 + x) ** 3,
        "rational": lambda x: 1 / (1 + x * x),
        "runge": lambda x: 1 / (1 + 25 * x * x),
        "lorentz": lambda x: 1 / (1 + ((x - p["c"]) / p["w"]) ** 2),
        "gaussian": lambda x: mp.exp(-(((x - p["c"]) / p["w"]) ** 2) / 2),
        "sin": lambda x: mp.sin(x),
        "sin_k": lambda x: mp.sin(p["k"] * x),
        "cos_k": lambda x: mp.cos(p["k"] * x),
        "x_sin_k": lambda x: x * mp.sin(p["k"] * x),
        "sqrt_disc": lambda x: mp.sqrt(1 - x * x),
        "inv_sqrt_disc": lambda x: 1 / mp.sqrt(1 - x * x),
        "abs_power": lambda x: abs(x - p["c"]) ** p["q"],
        "exp_neg_abs": lambda x: mp.exp(-abs(x)),
        "sech": lambda x: 1 / mp.cosh(x),
        "x2_exp_neg": lambda x: x * x * mp.exp(-x),
        "exp_neg_inv_sqrt": lambda x: mp.exp(-x) / mp.sqrt(x),
        "exp_neg_cos": lambda x: mp.exp(-x) * mp.cos(x),
    }
    return table[name]


def _spec(
    klass: str,
    name: str,
    lower: str,
    upper: str,
    params: Params | None = None,
    scale: str = "1",
) -> dict[str, Any]:
    """Return one record specification.

    References:
        No mathematical equation is evaluated.

    """
    return {
        "class": klass,
        "integrand": name,
        "params": params or {},
        "scale": scale,
        "lower": lower,
        "upper": upper,
    }


def specifications() -> list[dict[str, Any]]:
    """Return the record specifications in storage order.

    References:
        No mathematical equation is evaluated.

    """
    pi = "3.141592653589793"
    third = "0.3333333333333333"
    s = _spec
    return [
        # smooth
        s("smooth", "exp", "0.0", "1.0"),
        s("smooth", "exp", "-1.0", "1.0"),
        s("smooth", "power", "0.0", "2.0", {"p": "5"}),
        s("smooth", "power", "-1.0", "2.0", {"p": "10"}),
        s("smooth", "rational", "0.0", "1.0"),
        s("smooth", "rational", "-5.0", "5.0"),
        s("smooth", "sin", "0.0", pi),
        s("smooth", "exp_neg_sq", "-3.0", "3.0"),
        s("smooth", "recip_1p", "0.0", "1.0"),
        # oscillatory
        s("oscillatory", "sin_k", "0.0", "1.0", {"k": "50"}),
        s("oscillatory", "cos_k", "0.0", "1.0", {"k": "200"}),
        s("oscillatory", "x_sin_k", "0.0", "1.0", {"k": "50"}),
        # endpoint singularities
        s("endpoint", "power", "0.0", "1.0", {"p": "-0.5"}),
        s("endpoint", "log", "0.0", "1.0"),
        s("endpoint", "power", "0.0", "1.0", {"p": "-0.9"}),
        s("endpoint", "sqrt_disc", "-1.0", "1.0"),
        s("endpoint", "sqrt_disc", "0.0", "1.0"),
        s("endpoint", "inv_sqrt_disc", "-1.0", "1.0"),
        # peaked
        s("peaked", "runge", "-1.0", "1.0"),
        s("peaked", "lorentz", "0.0", "1.0", {"c": "0.3", "w": "1e-2"}),
        s("peaked", "lorentz", "0.0", "1.0", {"c": "0.3", "w": "1e-4"}),
        s("peaked", "lorentz", "0.0", "1.0", {"c": "0.7123456789", "w": "1e-4"}),
        s("peaked", "gaussian", "0.0", "1.0", {"c": "0.3", "w": "1e-3"}),
        # kinked
        s("kinked", "abs_power", "0.0", "1.0", {"c": third, "q": "1"}),
        s("kinked", "abs_power", "0.0", "1.0", {"c": third, "q": "1.5"}),
        s("kinked", "exp_neg_abs", "-inf", "inf"),
        # half-line
        s("half-line", "exp_neg", "0.0", "inf"),
        s("half-line", "x2_exp_neg", "0.0", "inf"),
        s("half-line", "exp_neg_inv_sqrt", "0.0", "inf"),
        s("half-line", "inv_cube", "0.0", "inf"),
        s("half-line", "exp_neg", "5.0", "inf"),
        s("half-line", "inv_cube", "-0.5", "inf"),
        s("half-line", "exp", "-inf", "0.0"),
        s("half-line", "rational", "0.0", "inf"),
        s("half-line", "exp_neg_cos", "0.0", "inf"),
        # whole line
        s("whole-line", "exp_neg_sq", "-inf", "inf"),
        s("whole-line", "rational", "-inf", "inf"),
        s("whole-line", "gaussian", "-inf", "inf", {"c": "3.0", "w": "1.0"}),
        s("whole-line", "sech", "-inf", "inf"),
        s("whole-line", "x2_exp_neg_sq", "-inf", "inf"),
        # wide finite ranges
        s("wide", "exp_neg", "0.0", "1000.0"),
        s("wide", "rational", "0.0", "1000.0"),
        s("wide", "sin", "0.0", "1000.0"),
        # tiny and huge magnitudes
        s("magnitude", "exp", "0.0", "1.0", scale="1e-200"),
        s("magnitude", "exp", "0.0", "1.0", scale="1e200"),
        s("magnitude", "exp_neg", "0.0", "inf", scale="1e-200"),
        s("magnitude", "exp_neg", "0.0", "inf", scale="1e200"),
        s("magnitude", "exp_neg_sq", "-inf", "inf", scale="1e-200"),
        s("magnitude", "exp_neg_sq", "-inf", "inf", scale="1e200"),
        # shifted ranges
        s("shifted", "sin", "1000000.0", "1000001.0"),
        s("shifted", "rational", "1000000.0", "1000001.0"),
        s(
            "shifted",
            "gaussian",
            "1000000.0",
            "1000001.0",
            {"c": "1000000.5", "w": "0.25"},
        ),
    ]


def _parameters(spec: dict[str, Any]) -> dict[str, Any]:
    """Return the integrand parameters of a specification as exact numbers.

    References:
        No mathematical equation is evaluated.

    """
    return {key: _number(value) for key, value in spec["params"].items()}


def closed_form(spec: dict[str, Any], digits: int) -> Any:
    """Return ``scale * (F(upper) - F(lower))`` at ``digits`` digits.

    Args:
        spec: Record specification.
        digits: Working precision in decimal digits.

    Returns:
        The integral of the integrand defined by the stored doubles.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. Fundamental theorem of calculus with the
        antiderivatives above (infinite limits through their limits).

    """
    with mpmath.workdps(digits):
        p = _parameters(spec)
        antiderivative = ANTIDERIVATIVES[spec["integrand"]]
        lower, upper = _number(spec["lower"]), _number(spec["upper"])
        return _number(spec["scale"]) * (
            antiderivative(upper, p) - antiderivative(lower, p)
        )


def _breakpoints(spec: dict[str, Any]) -> list[Any]:
    """Return the panel boundaries handed to mpmath's quadrature.

    Peaks, kinks and oscillations are split so that the independent check does
    not fail for want of a hint; the closed form does not depend on them.

    References:
        No mathematical equation is evaluated.

    """
    lower, upper = _number(spec["lower"]), _number(spec["upper"])
    p = _parameters(spec)
    inner: list[Any] = []
    klass = spec["class"]
    if "k" in p and klass == "oscillatory":
        inner = [lower + (upper - lower) * i / 20 for i in range(1, 20)]
    elif spec["integrand"] == "sin" and klass == "wide":
        inner = [upper * i / 100 for i in range(1, 100)]
    elif spec["integrand"] in ("lorentz", "gaussian"):
        c, w = p["c"], p["w"]
        inner = [c + w * m for m in (-100, -10, -1, 0, 1, 10, 100)]
    elif spec["integrand"] == "abs_power":
        inner = [p["c"]]
    elif spec["integrand"] in ("exp_neg_abs", "gaussian"):
        inner = [mpf(0)]
    elif klass == "wide":
        inner = [mpf(10) ** j for j in range(0, 3)]
    elif klass == "endpoint" and spec["integrand"] == "power":
        # An algebraic singularity at the lower end: geometric panels toward it,
        # down to where the remaining mass is below the working precision.
        inner = [lower + mpf(10) ** -j for j in range(1, 700, 5)]
    inner = [x for x in inner if lower < x < upper]
    return [lower, *sorted(inner), upper]


def quadrature_agreement(spec: dict[str, Any], reference: Any) -> int:
    """Return the digits to which mpmath quadrature matches the closed form.

    Args:
        spec: Record specification.
        reference: Closed-form value at ``PRIMARY_DIGITS`` digits.

    Returns:
        Number of agreeing significant digits (capped at ``PRIMARY_DIGITS``).

    References:
        [REF-NIST-DLMF-ELEMENTARY]. The integrand is integrated numerically
        at 60 digits, independently of the antiderivative.

    """
    with mpmath.workdps(PRIMARY_DIGITS):
        p = _parameters(spec)
        function = integrand(spec["integrand"], p)
        scale = _number(spec["scale"])
        value = scale * mp.quad(function, _breakpoints(spec))
        difference = abs(value - reference)
        if difference == 0:
            return PRIMARY_DIGITS
        digits = -mp.log10(difference / abs(reference))
        return int(max(0, min(PRIMARY_DIGITS, mp.floor(digits))))


def build_record(spec: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Build one record, or explain why it was dropped.

    References:
        [REF-NIST-DLMF-ELEMENTARY]. The two precisions of the closed form must
        agree to ``MIN_AGREEMENT`` digits and the mpmath quadrature to
        ``MIN_QUAD_AGREEMENT`` digits.

    """
    label = f"{spec['class']}/{spec['integrand']} {spec['params']} " + (
        f"[{spec['lower']}, {spec['upper']}] x {spec['scale']}"
    )
    primary = closed_form(spec, PRIMARY_DIGITS)
    check = closed_form(spec, CHECK_DIGITS)
    with mpmath.workdps(CHECK_DIGITS):
        if primary == 0 or check == 0:
            return None, label + ": zero value"
        relative = abs(primary - check) / abs(check)
        agree = (
            CHECK_DIGITS
            if relative == 0
            else int(max(0, min(CHECK_DIGITS, mp.floor(-mp.log10(relative)))))
        )
    if agree < MIN_AGREEMENT:
        return None, label + f": precisions agree to {agree} digits"
    quad = quadrature_agreement(spec, primary)
    if quad < MIN_QUAD_AGREEMENT:
        return None, label + f": mpmath quadrature agrees to {quad} digits"
    with mpmath.workdps(PRIMARY_DIGITS):
        text = mp.nstr(primary, STORED_DIGITS, strip_zeros=False)
    record = {
        "class": spec["class"],
        "integrand": spec["integrand"],
        "params": spec["params"],
        "scale": spec["scale"],
        "lower": spec["lower"],
        "upper": spec["upper"],
        "reference": text,
        "digits": PRIMARY_DIGITS,
        "agree_digits": agree,
        "quad_agree_digits": quad,
    }
    return record, None


def main(argv: list[str] | None = None) -> None:
    """Generate the data file and print a one-line summary.

    Args:
        argv: Command-line arguments; ``--output PATH`` selects the file to
            write (default: the fixture under ``tests/data``).

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description="Generate quadrature oracle data.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args(argv).output
    records: list[dict[str, Any]] = []
    dropped: list[str] = []
    for spec in specifications():
        record, reason = build_record(spec)
        if record is None:
            dropped.append(str(reason))
        else:
            records.append(record)
    for index, record in enumerate(records):
        record["id"] = f"QR-{index + 1:03d}"
    classes: dict[str, int] = {}
    for record in records:
        classes[record["class"]] = classes.get(record["class"], 0) + 1
    meta = {
        "generator": "tools/oracles/generate_quadrature_oracles.py",
        "generator_version": GENERATOR_VERSION,
        "mpmath": mpmath.__version__,
        "python": platform.python_version(),
        "primary_digits": PRIMARY_DIGITS,
        "check_digits": CHECK_DIGITS,
        "min_agreement_digits": MIN_AGREEMENT,
        "min_quadrature_agreement_digits": MIN_QUAD_AGREEMENT,
        "stored_digits": STORED_DIGITS,
        "dropped_candidates": dropped,
        "class_counts": classes,
        "record_count": len(records),
        "conventions": {
            "numbers": "decimal text; the reference is for the doubles float() gives",
            "infinity": "the strings inf and -inf",
            "integrand": "scale * base(x; params), identifiers mapped by the consumer",
        },
    }
    lines = [json.dumps(record, separators=(",", ":")) for record in records]
    text = '{"meta":' + json.dumps(meta, separators=(",", ":")) + ',"records":[\n'
    text += ",\n".join(lines) + "\n]}\n"
    output.write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(
        f"wrote {len(records)} records to {output} (dropped {len(dropped)})\n"
    )


if __name__ == "__main__":
    main()

"""Generate high-precision references for least squares, minimizers and roots.

Run offline from the repository root::

    python tools/oracles/generate_optimization_oracles.py

The script writes ``tests/data/optimization_oracles.json`` with three kinds of
record.

``least_squares``: a nonlinear regression whose data are the exact model at
known parameters plus the fixed perturbation ``1e-3 sin(7 i + 1)`` (``i`` the
one-based observation index; no random generator), so that the residual at the
minimum is not zero. Abscissas and data are stored as decimal text. The
minimiser is the one of the problem *defined by the doubles those strings
denote*, because the consumer converts them with ``float()``: the producer
reads every stored string as ``mpf(float(text))``. The minimiser is found by
Newton's method on the gradient of the residual sum of squares, with mpmath at
60 digits started from the generating parameters, and is accepted only if the
gradient norm is below 1e-45, the Hessian is positive definite, and a second
run at 90 digits agrees to 40 digits. The record carries the parameters, the
residual sum of squares, the standard errors ``sqrt(diag(s^2 (J'J)^-1))`` with
``s^2 = RSS / (n - p)``, the condition number of the Hessian and starting
points marked ``near`` or ``far``. The analytic Jacobian used here is checked
against numerical differentiation of the model by mpmath at the minimiser.

``minimize``: smooth unconstrained problems whose minimiser is a closed form
(Rosenbrock, a quadratic of condition number 1e8, Beale, a six-dimensional
convex function); the stored minimiser is checked to have a zero gradient and
a positive-definite Hessian at 90 digits, and the quadratic's is the solution
of its linear system at two precisions.

``root``: scalar roots with a closed form or a 40-digit value, each checked by
a bracketing solve at two precisions and by the residual at 90 digits.

The module imports nothing from ``uncertis``. ``--output PATH`` writes
elsewhere than the fixture, so the run can be repeated without touching the
repository.

References:
    [REF-NOCEDAL-WRIGHT-2006, Chapter 10], [REF-BRENT-1973, Chapter 4]. The
    formulas are classical, written out in the functions below; the
    two-precision comparison, the gradient and residual checks are the
    evidence for them.

"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import mpmath
from mpmath import mp, mpf

GENERATOR_VERSION = "1"
PRIMARY_DIGITS = 60
CHECK_DIGITS = 90
MIN_AGREEMENT = 40
STORED_DIGITS = 40
GRADIENT_LIMIT = mpf(10) ** -45
OUTPUT = Path(__file__).resolve().parents[2] / "tests" / "data"
OUTPUT = OUTPUT / "optimization_oracles.json"

Vector = list[Any]


def _x(text: str) -> Any:
    """Return the exact value of the double that ``float(text)`` yields.

    References:
        No mathematical equation is evaluated.

    """
    return mpf(float(text))


def _text(value: Any, digits: int = STORED_DIGITS) -> str:
    """Return ``value`` with ``digits`` significant digits as text.

    References:
        No mathematical equation is evaluated.

    """
    return str(mp.nstr(value, digits, strip_zeros=False))


def _agree(a: Any, b: Any) -> int:
    """Return the number of agreeing significant digits of two numbers.

    References:
        No mathematical equation is evaluated.

    """
    if a == b:
        return 999
    scale = max(abs(a), abs(b))
    if scale == 0:
        return 999
    return int(max(0, mp.floor(-mp.log10(abs(a - b) / scale))))


# --- regression models: value and analytic partial derivatives -------------


def _exp_decay(t: Any, th: Vector) -> tuple[Any, Vector]:
    """Return ``a exp(-b t)`` and its partials with respect to ``(a, b)``.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. Exponential decay.

    """
    e = mp.exp(-th[1] * t)
    return th[0] * e, [e, -th[0] * t * e]


def _two_exp(t: Any, th: Vector) -> tuple[Any, Vector]:
    """Return ``a1 e^(-b1 t) + a2 e^(-b2 t)`` and its four partials.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. Sum of two exponentials.

    """
    e1, e2 = mp.exp(-th[1] * t), mp.exp(-th[3] * t)
    return th[0] * e1 + th[2] * e2, [e1, -th[0] * t * e1, e2, -th[2] * t * e2]


def _rational(t: Any, th: Vector) -> tuple[Any, Vector]:
    """Return ``(p1 + p2 t)/(1 + q1 t + q2 t^2)`` and its four partials.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. Rational model; the quotient
        rule gives the partials.

    """
    den = 1 + th[2] * t + th[3] * t * t
    value = (th[0] + th[1] * t) / den
    return value, [1 / den, t / den, -value * t / den, -value * t * t / den]


def _logistic(t: Any, th: Vector) -> tuple[Any, Vector]:
    """Return ``L/(1 + exp(-k (t - t0)))`` and its three partials.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. Logistic curve.

    """
    u = mp.exp(-th[1] * (t - th[2]))
    s = 1 / (1 + u)
    return th[0] * s, [s, th[0] * s * s * u * (t - th[2]), -th[0] * s * s * u * th[1]]


def _gaussian(t: Any, th: Vector) -> tuple[Any, Vector]:
    """Return ``a exp(-(t-m)^2/(2 s^2))`` and its three partials.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. Gaussian peak.

    """
    d = t - th[1]
    e = mp.exp(-(d * d) / (2 * th[2] ** 2))
    a = th[0]
    return a * e, [e, a * e * d / th[2] ** 2, a * e * d * d / th[2] ** 3]


def _power(t: Any, th: Vector) -> tuple[Any, Vector]:
    """Return ``a t^b`` and its partials with respect to ``(a, b)``.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. Power law.

    """
    p = t ** th[1]
    return th[0] * p, [p, th[0] * p * mp.log(t)]


MODELS: dict[str, Callable[[Any, Vector], tuple[Any, Vector]]] = {
    "exp_decay": _exp_decay,
    "two_exp": _two_exp,
    "rational": _rational,
    "logistic": _logistic,
    "gaussian": _gaussian,
    "power": _power,
}

# name, generating parameters, abscissa step, first index, count; the
# abscissas are step * (first index + k) for k = 0 .. count - 1.
REGRESSIONS: list[tuple[str, list[str], str, int, int]] = [
    ("exp_decay", ["2.5", "0.7"], "0.25", 0, 20),
    ("two_exp", ["2.0", "0.4", "1.5", "2.5"], "0.2", 0, 30),
    ("rational", ["1200", "0.8", "0.01", "2e-6"], "10", 1, 25),
    ("logistic", ["10.0", "1.2", "4.0"], "0.5", 0, 25),
    ("gaussian", ["3.0", "5.0", "1.5"], "0.4", 0, 26),
    ("power", ["2.0", "1.5"], "0.5", 1, 20),
]


def abscissas(step: str, first: int, count: int) -> list[str]:
    """Return the decimal abscissas ``step * (first + k)`` as exact text.

    References:
        No mathematical equation is evaluated.

    """
    return [str(Decimal(step) * (first + k)) for k in range(count)]


def observations(name: str, theta: list[str], ts: list[str]) -> list[str]:
    """Return the data: exact model plus ``1e-3 sin(7 i + 1)``, as text.

    Args:
        name: Model name.
        theta: Generating parameters as text.
        ts: Abscissas as text.

    Returns:
        Twenty-significant-digit decimal strings, ``i`` counted from one.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. A deterministic perturbation
        replaces measurement noise.

    """
    with mpmath.workdps(PRIMARY_DIGITS):
        th = [_x(v) for v in theta]
        out = []
        for i, t in enumerate(ts, start=1):
            value = MODELS[name](_x(t), th)[0] + mpf("1e-3") * mp.sin(7 * i + 1)
            out.append(_text(value, 20))
        return out


def _residual_and_jacobian(
    name: str, ts: list[str], ys: list[str], th: Vector
) -> tuple[Vector, list[Vector]]:
    """Return the residuals ``m - y`` and the analytic Jacobian.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10].

    """
    residuals: Vector = []
    jacobian: list[Vector] = []
    for t, y in zip(ts, ys, strict=True):
        value, partials = MODELS[name](_x(t), th)
        residuals.append(value - _x(y))
        jacobian.append(partials)
    return residuals, jacobian


def _gradient(name: str, ts: list[str], ys: list[str], th: Vector) -> Vector:
    """Return the gradient ``2 J'r`` of the residual sum of squares.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10].

    """
    r, j = _residual_and_jacobian(name, ts, ys, th)
    return [2 * mp.fsum(j[i][k] * r[i] for i in range(len(r))) for k in range(len(th))]


def _hessian(name: str, ts: list[str], ys: list[str], th: Vector) -> Any:
    """Return the Hessian of the sum of squares by central differences of the gradient.

    The Newton iteration only needs it to converge, and the positive-definite
    check does not depend on its last digits.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10].

    """
    p = len(th)
    h = mp.matrix(p, p)
    for k in range(p):
        step = mpf(10) ** -(mp.dps // 3) * abs(th[k])
        hi = list(th)
        lo = list(th)
        hi[k] += step
        lo[k] -= step
        gh = _gradient(name, ts, ys, hi)
        gl = _gradient(name, ts, ys, lo)
        for j in range(p):
            h[j, k] = (gh[j] - gl[j]) / (2 * step)
    return (h + h.T) / 2


def _newton(
    name: str, ts: list[str], ys: list[str], start: list[str], digits: int
) -> tuple[Vector, Any, Any]:
    """Return the minimiser, the final gradient norm and the Hessian.

    Args:
        name: Model name.
        ts: Abscissas as text.
        ys: Data as text.
        start: Starting parameters as text.
        digits: Working precision in decimal digits.

    Returns:
        ``(theta, gradient_norm, hessian)`` at ``digits`` digits.

    Raises:
        RuntimeError: If Newton's method does not settle.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. Newton's method on ``grad = 0``.

    """
    with mpmath.workdps(digits):
        th = [mpf(v) for v in start]
        for _ in range(80):
            g = mp.matrix(_gradient(name, ts, ys, th))
            h = _hessian(name, ts, ys, th)
            delta = mp.lu_solve(h, -g)
            th = [th[k] + delta[k] for k in range(len(th))]
            if mp.norm(delta) <= mpf(10) ** -(digits - 8) * mp.norm(mp.matrix(th)):
                g = mp.matrix(_gradient(name, ts, ys, th))
                return th, mp.norm(g), _hessian(name, ts, ys, th)
        raise RuntimeError(f"Newton did not settle for {name}")


def _check_jacobian(name: str, ts: list[str], th: Vector) -> int:
    """Return the digits to which the analytic partials match mpmath's ``diff``.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. Independent numerical
        differentiation of the model in the parameters.

    """
    worst = 999
    for t in ts[:: max(1, len(ts) // 5)]:
        tv = _x(t)
        analytic = MODELS[name](tv, th)[1]
        for k in range(len(th)):

            def along(z: Any, k: int = k, tv: Any = tv) -> Any:
                """Return the model with parameter ``k`` replaced by ``z``.

                References:
                    [REF-NOCEDAL-WRIGHT-2006, Chapter 10].

                """
                moved = list(th)
                moved[k] = z
                return MODELS[name](tv, moved)[0]

            numeric = mp.diff(along, th[k])
            if abs(analytic[k]) > mpf(10) ** -30:
                worst = min(worst, _agree(analytic[k], numeric))
    return worst


def _starts(theta: list[str]) -> list[dict[str, Any]]:
    """Return the labelled starting points derived from the generating values.

    References:
        No mathematical equation is evaluated.

    """
    signs = [1 if k % 2 == 0 else -1 for k in range(len(theta))]
    out = []
    for label, factors in (
        ("near", [1 + mpf("0.1") * s for s in signs]),
        ("far", [1 + mpf("0.5") * s for s in signs]),
        ("far", [1 - mpf("0.6") * s for s in signs]),
    ):
        x0 = [_text(_x(v) * f, 6) for v, f in zip(theta, factors, strict=True)]
        out.append({"class": label, "x0": x0})
    return out


def least_squares_record(
    spec: tuple[str, list[str], str, int, int],
) -> dict[str, Any]:
    """Build one least-squares record or raise if a check fails.

    Raises:
        RuntimeError: If the gradient, positive-definiteness, agreement or
            Jacobian checks fail.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 10]. The covariance is
        ``s^2 (J'J)^-1`` with ``s^2 = RSS/(n-p)``.

    """
    name, theta, step, index, count = spec
    ts = abscissas(step, index, count)
    ys = observations(name, theta, ts)
    with mpmath.workdps(PRIMARY_DIGITS):
        start = [_text(_x(v), 50) for v in theta]
        th60, grad60, hessian = _newton(name, ts, ys, start, PRIMARY_DIGITS)
    with mpmath.workdps(CHECK_DIGITS):
        th90, grad90, _ = _newton(name, ts, ys, start, CHECK_DIGITS)
    with mpmath.workdps(PRIMARY_DIGITS):
        if not grad60 < GRADIENT_LIMIT:
            raise RuntimeError(f"{name}: gradient norm {grad60}")
        try:
            mp.cholesky(hessian)
        except ValueError as error:
            raise RuntimeError(f"{name}: Hessian not positive definite") from error
        agree = min(_agree(a, b) for a, b in zip(th60, th90, strict=True))
        if agree < MIN_AGREEMENT:
            raise RuntimeError(f"{name}: precisions agree to {agree} digits")
        jac_digits = _check_jacobian(name, ts, th60)
        if jac_digits < 25:
            raise RuntimeError(f"{name}: Jacobian differs from numerical partials")
        eigenvalues = mp.eigsy(hessian, eigvals_only=True)
        values = list(eigenvalues)
        condition = max(values) / min(values)
        r, j = _residual_and_jacobian(name, ts, ys, th60)
        rss = mp.fsum(v * v for v in r)
        n, p = len(ts), len(th60)
        jtj = mp.matrix(p, p)
        for a in range(p):
            for b in range(p):
                jtj[a, b] = mp.fsum(j[i][a] * j[i][b] for i in range(n))
        inverse = jtj**-1
        s2 = rss / (n - p)
        errors = [mp.sqrt(s2 * inverse[k, k]) for k in range(p)]
        return {
            "kind": "least_squares",
            "problem": name,
            "n": n,
            "p": p,
            "t": ts,
            "y": ys,
            "generating": theta,
            "parameters": [_text(v) for v in th60],
            "rss": _text(rss),
            "std_errors": [_text(v) for v in errors],
            "starts": _starts(theta),
            "gradient_norm_log10": int(mp.floor(mp.log10(grad60)))
            if grad60 > 0
            else -999,
            "agree_digits": agree,
            "jacobian_check_digits": jac_digits,
            "hessian_condition": _text(condition, 6),
        }


# --- smooth minimisation problems with closed-form minimisers --------------


def _rosenbrock_grad(x: Vector, data: dict[str, Any]) -> Vector:
    """Return the gradient of ``100 (y - x^2)^2 + (1 - x)^2``.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 2]. Rosenbrock's function.

    """
    return [
        -400 * x[0] * (x[1] - x[0] ** 2) - 2 * (1 - x[0]),
        200 * (x[1] - x[0] ** 2),
    ]


def _quadratic_grad(x: Vector, data: dict[str, Any]) -> Vector:
    """Return ``A x - b`` of the quadratic ``x'Ax/2 - b'x``.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 2]. Quadratic model.

    """
    a, b = data["A"], data["b"]
    return [mp.fsum(a[i][j] * x[j] for j in range(2)) - b[i] for i in range(2)]


def _beale_grad(x: Vector, data: dict[str, Any]) -> Vector:
    """Return the gradient of Beale's function.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 2]. Beale's function
        ``sum (c_k - x + x y^k)^2`` with ``c = (1.5, 2.25, 2.625)``.

    """
    u, v = x
    g = [mpf(0), mpf(0)]
    for k, c in ((1, mpf("1.5")), (2, mpf("2.25")), (3, mpf("2.625"))):
        r = c - u + u * v**k
        g[0] += 2 * r * (-1 + v**k)
        g[1] += 2 * r * u * k * v ** (k - 1)
    return g


def _convex_grad(x: Vector, data: dict[str, Any]) -> Vector:
    """Return the gradient of ``sum w_i (e^u_i - u_i - 1) + (sum u_i)^2/2``.

    Here ``u = x - m``.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 2]. A strictly convex function.

    """
    u = [x[i] - data["m"][i] for i in range(6)]
    total = mp.fsum(u)
    return [data["w"][i] * (mp.exp(u[i]) - 1) + total for i in range(6)]


def _convex_hessian(x: Vector, data: dict[str, Any]) -> Any:
    """Return the Hessian of the six-dimensional convex function.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 2].

    """
    h = mp.ones(6, 6)
    for i in range(6):
        h[i, i] += data["w"][i] * mp.exp(x[i] - data["m"][i])
    return h


def _numerical_hessian(grad: Callable[..., Vector], x: Vector, data: Any) -> Any:
    """Return a central-difference Hessian of an analytic gradient.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 2].

    """
    n = len(x)
    h = mp.matrix(n, n)
    for k in range(n):
        step = mpf(10) ** -(mp.dps // 3) * max(abs(x[k]), mpf(1))
        hi, lo = list(x), list(x)
        hi[k] += step
        lo[k] -= step
        gh, gl = grad(hi, data), grad(lo, data)
        for j in range(n):
            h[j, k] = (gh[j] - gl[j]) / (2 * step)
    return (h + h.T) / 2


def minimize_record(name: str) -> dict[str, Any]:
    """Build one minimisation record or raise if a check fails.

    Raises:
        RuntimeError: If the stored minimiser has a gradient above 1e-45, or a
            Hessian that is not positive definite, or the precisions disagree.

    References:
        [REF-NOCEDAL-WRIGHT-2006, Chapter 2]. First- and second-order
        sufficient conditions.

    """
    stored: dict[str, Any] = {}
    starts: list[dict[str, Any]]
    if name == "rosenbrock":
        data_text: dict[str, Any] = {}
        starts = [
            {"class": "near", "x0": ["-1.2", "1.0"]},
            {"class": "near", "x0": ["0.0", "0.0"]},
            {"class": "far", "x0": ["-5.0", "5.0"]},
        ]
        grad: Callable[..., Vector] = _rosenbrock_grad
        solutions = {d: [mpf(1), mpf(1)] for d in (PRIMARY_DIGITS, CHECK_DIGITS)}
        dim = 2
    elif name == "quadratic_cond_1e8":
        data_text = {
            "A": [["50000000.5", "49999999.5"], ["49999999.5", "50000000.5"]],
            "b": ["3.0", "-1.0"],
        }
        starts = [
            {"class": "near", "x0": ["0.0", "0.0"]},
            {"class": "near", "x0": ["1.0", "-1.0"]},
            {"class": "far", "x0": ["100.0", "-50.0"]},
        ]
        grad = _quadratic_grad
        solutions = {}
        for d in (PRIMARY_DIGITS, CHECK_DIGITS):
            with mpmath.workdps(d):
                a = mp.matrix([[_x(v) for v in row] for row in data_text["A"]])
                b = mp.matrix([_x(v) for v in data_text["b"]])
                solutions[d] = list(mp.lu_solve(a, b))
        dim = 2
    elif name == "beale":
        data_text = {}
        starts = [
            {"class": "near", "x0": ["1.0", "1.0"]},
            {"class": "near", "x0": ["2.0", "0.0"]},
            {"class": "far", "x0": ["-2.0", "3.0"]},
        ]
        grad = _beale_grad
        solutions = {d: [mpf(3), mpf("0.5")] for d in (PRIMARY_DIGITS, CHECK_DIGITS)}
        dim = 2
    elif name == "convex_6d":
        data_text = {
            "m": ["1.0", "-2.0", "0.5", "3.0", "-1.5", "0.25"],
            "w": ["1.0", "2.0", "3.0", "4.0", "5.0", "6.0"],
        }
        starts = [
            {"class": "near", "x0": ["0.0"] * 6},
            {"class": "near", "x0": ["1.5", "-1.0", "1.0", "2.0", "-1.0", "0.5"]},
            {"class": "far", "x0": ["5.0", "-6.0", "4.5", "7.0", "-5.5", "4.25"]},
        ]
        grad = _convex_grad
        solutions = {
            d: [_x(v) for v in data_text["m"]] for d in (PRIMARY_DIGITS, CHECK_DIGITS)
        }
        dim = 6
    else:
        raise ValueError(name)
    for digits, solution in solutions.items():
        with mpmath.workdps(digits):
            data = _data_values(data_text)
            norm = mp.norm(mp.matrix(grad(solution, data)))
            if not norm < mpf(10) ** -(digits * 3 // 4):
                raise RuntimeError(f"{name}: gradient norm {norm} at {digits} digits")
            hessian = _numerical_hessian(grad, solution, data)
            try:
                mp.cholesky(hessian)
            except ValueError as error:
                raise RuntimeError(f"{name}: Hessian not positive definite") from error
            if digits == PRIMARY_DIGITS:
                stored["gradient_norm_log10"] = (
                    int(mp.floor(mp.log10(norm))) if norm > 0 else -999
                )
    agree = min(
        _agree(a, b)
        for a, b in zip(solutions[PRIMARY_DIGITS], solutions[CHECK_DIGITS], strict=True)
    )
    if agree < MIN_AGREEMENT:
        raise RuntimeError(f"{name}: precisions agree to {agree} digits")
    with mpmath.workdps(PRIMARY_DIGITS):
        minimiser = [_text(v) for v in solutions[PRIMARY_DIGITS]]
        if name == "quadratic_cond_1e8":
            data = _data_values(data_text)
            x = solutions[PRIMARY_DIGITS]
            fmin = -mp.fsum(data["b"][i] * x[i] for i in range(2)) / 2
        else:
            fmin = mpf(0)
        fmin_text = _text(fmin)
    return {
        "kind": "minimize",
        "problem": name,
        "dim": dim,
        "data": data_text,
        "minimiser": minimiser,
        "fmin": fmin_text,
        "starts": starts,
        "agree_digits": agree,
        **stored,
    }


def _data_values(data_text: dict[str, Any]) -> dict[str, Any]:
    """Return the problem data of a minimisation record as exact numbers.

    References:
        No mathematical equation is evaluated.

    """
    out: dict[str, Any] = {}
    for key, value in data_text.items():
        if key == "A":
            out[key] = [[_x(v) for v in row] for row in value]
        else:
            out[key] = [_x(v) for v in value]
    return out


# --- scalar roots ----------------------------------------------------------


def _root_functions(
    name: str, constants: dict[str, str]
) -> tuple[Callable[[Any], Any], Callable[[], Any] | None]:
    """Return the mpmath function of a root problem and its closed-form root.

    References:
        [REF-BRENT-1973, Chapter 4]. The closed forms are stated in the
        comments of each branch.

    """
    c = {k: _x(v) for k, v in constants.items()}
    if name == "cos_fixed_point":
        return (lambda x: mp.cos(x) - x), None
    if name == "cubic":
        return (lambda x: x**3 - 2 * x - 5), None
    if name == "exp_shift":
        # exp(x) = c has the root log(c).
        return (lambda x: mp.exp(x) - c["c"]), (lambda: mp.log(c["c"]))
    if name == "lambert_one":
        # x exp(x) = 1 has the root W(1), the omega constant.
        return (lambda x: x * mp.exp(x) - 1), (lambda: mp.lambertw(1))
    if name == "sqrt_scale":
        # x^2 = c has the positive root sqrt(c).
        return (lambda x: x * x - c["c"]), (lambda: mp.sqrt(c["c"]))
    if name == "exp_scale":
        # exp(x/s) = 3 has the root s log 3.
        return (lambda x: mp.exp(x / c["s"]) - 3), (lambda: c["s"] * mp.log(3))
    raise ValueError(name)


ROOTS: list[tuple[str, dict[str, str], str, str]] = [
    ("cos_fixed_point", {}, "0.0", "1.0"),
    ("cubic", {}, "2.0", "3.0"),
    ("exp_shift", {"c": "1e-10"}, "-50.0", "10.0"),
    ("lambert_one", {}, "0.0", "1.0"),
    ("sqrt_scale", {"c": "2e24"}, "1e12", "2e12"),
    ("exp_scale", {"s": "1e12"}, "0.0", "5e12"),
]


def _bracket_root(function: Callable[[Any], Any], lower: Any, upper: Any) -> Any:
    """Return a root in a sign-changing bracket by the Illinois method.

    The iteration ends when the bracket is narrower than ``10^-(dps-4)`` of its
    larger end (at least one), or ``f`` is exactly zero.

    Raises:
        RuntimeError: If the bracket does not change sign or the iteration
            does not settle.

    References:
        [REF-BRENT-1973, Chapter 4]. Regula falsi with halving of the retained
        endpoint value.

    """
    a, b = lower, upper
    fa, fb = function(a), function(b)
    if (fa > 0) == (fb > 0):
        raise RuntimeError("bracket does not change sign")
    side = 0
    for _ in range(2000):
        x = (a * fb - b * fa) / (fb - fa)
        fx = function(x)
        if fx == 0:
            return x
        if (fx > 0) == (fb > 0):
            b, fb = x, fx
            if side == -1:
                fa /= 2
            side = -1
        else:
            a, fa = x, fx
            if side == 1:
                fb /= 2
            side = 1
        if abs(b - a) <= mpf(10) ** -(mp.dps - 4) * max(abs(a), abs(b), mpf(1)):
            return (a + b) / 2
    raise RuntimeError("root iteration did not settle")


def root_record(spec: tuple[str, dict[str, str], str, str]) -> dict[str, Any]:
    """Build one root record or raise if a check fails.

    Raises:
        RuntimeError: If the precisions disagree, the closed form differs from
            the bracketing solve, or the residual at 90 digits is too large.

    References:
        [REF-BRENT-1973, Chapter 4]. Residual and agreement checks.

    """
    name, constants, lower, upper = spec
    roots: dict[int, Any] = {}
    for digits in (PRIMARY_DIGITS, CHECK_DIGITS):
        with mpmath.workdps(digits):
            function, closed = _root_functions(name, constants)
            roots[digits] = _bracket_root(function, _x(lower), _x(upper))
            if closed is not None and _agree(roots[digits], closed()) < MIN_AGREEMENT:
                raise RuntimeError(f"{name}: solve differs from the closed form")
    agree = _agree(roots[PRIMARY_DIGITS], roots[CHECK_DIGITS])
    if agree < MIN_AGREEMENT:
        raise RuntimeError(f"{name}: precisions agree to {agree} digits")
    with mpmath.workdps(CHECK_DIGITS):
        function, closed = _root_functions(name, constants)
        value = roots[CHECK_DIGITS]
        # |f(r)| against the slope-scaled size of f over the bracket's root.
        slope = abs(mp.diff(function, value))
        step = abs(function(value)) / slope if slope > 0 else mpf(0)
        residual = step / max(abs(value), mpf(1))
        if not residual < mpf(10) ** -80:
            raise RuntimeError(f"{name}: residual step {residual}")
        reference = closed() if closed is not None else value
    return {
        "kind": "root",
        "problem": name,
        "constants": constants,
        "lower": lower,
        "upper": upper,
        "root": _text(reference),
        "closed_form": closed is not None,
        "agree_digits": agree,
        "residual_step_log10": int(mp.floor(mp.log10(residual)))
        if residual > 0
        else -999,
    }


def main(argv: list[str] | None = None) -> None:
    """Generate the data file and print a one-line summary.

    Args:
        argv: Command-line arguments; ``--output PATH`` selects the file to
            write (default: the fixture under ``tests/data``).

    References:
        No mathematical equation is evaluated.

    """
    parser = argparse.ArgumentParser(description="Generate optimization oracle data.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args(argv).output
    mp.dps = PRIMARY_DIGITS
    records: list[dict[str, Any]] = []
    for spec in REGRESSIONS:
        records.append(least_squares_record(spec))
    for name in ("rosenbrock", "quadratic_cond_1e8", "beale", "convex_6d"):
        records.append(minimize_record(name))
    for root in ROOTS:
        records.append(root_record(root))
    for index, record in enumerate(records):
        record["id"] = f"OR-{index + 1:03d}"
    counts: dict[str, int] = {}
    for record in records:
        counts[record["kind"]] = counts.get(record["kind"], 0) + 1
    meta = {
        "generator": "tools/oracles/generate_optimization_oracles.py",
        "generator_version": GENERATOR_VERSION,
        "mpmath": mpmath.__version__,
        "python": platform.python_version(),
        "primary_digits": PRIMARY_DIGITS,
        "check_digits": CHECK_DIGITS,
        "min_agreement_digits": MIN_AGREEMENT,
        "stored_digits": STORED_DIGITS,
        "kind_counts": counts,
        "record_count": len(records),
        "conventions": {
            "numbers": "decimal text; each reference is for the doubles float() gives",
            "perturbation": "y_i = model + 1e-3 sin(7 i + 1), i counted from one",
            "standard_errors": "sqrt(diag(s2 (J'J)^-1)), s2 = RSS / (n - p)",
            "rss": "residual sum of squares, not half of it",
        },
    }
    lines = [json.dumps(record, separators=(",", ":")) for record in records]
    text = '{"meta":' + json.dumps(meta, separators=(",", ":")) + ',"records":[\n'
    text += ",\n".join(lines) + "\n]}\n"
    output.write_text(text, encoding="utf-8", newline="\n")
    sys.stdout.write(f"wrote {len(records)} records to {output}\n")


if __name__ == "__main__":
    main()

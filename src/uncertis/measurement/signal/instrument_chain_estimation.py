"""A smoother and estimated variances for the aging model, and fits from codes.

Additions to :mod:`uncertis.measurement.signal.instrument_chain_inference`:

- a fixed-interval Rauch-Tung-Striebel smoother of the stochastic aging model:
  the sensitivity and the aging rate at every reading time given all the
  readings (:func:`aging_smoother` [EQ-MEAS-INST-030]);
- the maximum-likelihood estimate of the process variances of the
  sensitivity and of the rate and of the noise variance from the innovations
  likelihood of the Kalman filter, with Wald intervals on the log scale and a
  seeded bias and coverage study (:func:`fit_aging_variances`
  [EQ-MEAS-INST-031], :func:`aging_variance_intervals`,
  :func:`aging_variance_study` [EQ-MEAS-INST-032]);
- the likelihood of readings rounded to a code step under a normal error
  with the variance function ``a + b x^2``, from interval probabilities
  (:func:`code_log_likelihood` [EQ-MEAS-INST-033]) and the fit of
  ``(a, b)`` from codes with a free mean per level
  (:func:`fit_variance_from_codes`), with a seeded study of the bias with
  and without the quantization term (:func:`quantization_bias_study`
  [EQ-MEAS-INST-034]).

Common pitfalls:
    - The smoother and the likelihood are those of the model as stated: a
      wrong noise or process variance gives overconfident smoothed states.
    - A process variance whose estimate is zero is a boundary estimate: it has
      no Wald interval, and the intervals of the other parameters are
      conditional on it. The Wald interval on the log scale is asymptotic and
      is poor with a short record or a variance near zero.
    - The process variances of the sensitivity and of the rate are weakly
      separated by a short record; the likelihood can be flat along a ridge
      and the Wald intervals are then wide or refused.
    - Treating the codes ``h c`` as continuous readings inflates the fitted
      variance by about ``h^2 / 12`` when the step ``h`` is not small against
      the standard deviation; the code likelihood does not.

References:
    [EQ-MEAS-INST-030], [EQ-MEAS-INST-031], [EQ-MEAS-INST-032],
    [EQ-MEAS-INST-033], [EQ-MEAS-INST-034].

"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core import require_finite_real
from uncertis.core._checks import finite_entries, known_number, seeded_generator
from uncertis.measurement.signal.instrument_chain_inference import (
    AgingFilterResult,
    AgingModel,
    Cov2,
    StateProcess,
    _time_update,
    aging_filter,
    fit_variance_function,
    level_statistics,
    simulate_aging_record,
    simulate_level_readings,
)

__all__ = [
    "AgingSmootherResult",
    "AgingVarianceFit",
    "AgingVarianceInterval",
    "AgingVarianceStudy",
    "EstimatorSummary",
    "QuantizationBiasStudy",
    "QuantizedVarianceFit",
    "aging_smoother",
    "aging_variance_intervals",
    "aging_variance_study",
    "fit_aging_variances",
    "fit_variance_from_codes",
    "quantization_bias_study",
    "quantize_readings",
    "code_log_likelihood",
    "code_profile_log_likelihood",
]

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_NAMES = ("sensitivity", "rate", "noise")
_ETA_LIMIT = 60.0


# ----------------------------------------------------------- small numerics


@_equation("EQ-MEAS-INST-031")
def _maximize(
    objective: Callable[[Sequence[float]], float],
    start: Sequence[float],
    step: float,
    *,
    tol: float = 1e-14,
    max_iter: int = 6000,
) -> tuple[list[float], float, int]:
    """Maximize a function by the Nelder-Mead simplex with restarts.

    Args:
        objective: Function to maximize; ``-inf`` marks an invalid point.
        start: Starting point.
        step: Initial simplex edge.
        tol: Relative tolerance on the value spread of the simplex.
        max_iter: Iteration cap of one simplex run.

    Returns:
        The best point, its value and the number of evaluations. The simplex
        is restarted from the best point with a smaller edge until a restart
        improves the value by less than ``1e-12`` (relative).

    Raises:
        ValueError: If the objective is ``-inf`` at the starting point.

    References:
        [EQ-MEAS-INST-031]. No mathematical equation is evaluated.

    """
    n = len(start)
    best = list(start)
    best_val = objective(best)
    if not math.isfinite(best_val):
        raise ValueError("the objective is not finite at the starting point")
    evals = 1
    edge = step
    for _ in range(8):
        pts = [list(best)]
        for i in range(n):
            p = list(best)
            p[i] += edge
            pts.append(p)
        vals = [-best_val] + [-objective(p) for p in pts[1:]]
        evals += n
        for _ in range(max_iter):
            order = sorted(range(n + 1), key=lambda i: vals[i])
            pts = [pts[i] for i in order]
            vals = [vals[i] for i in order]
            size = max(
                abs(pts[i][j] - pts[0][j]) for i in range(1, n + 1) for j in range(n)
            )
            if abs(vals[-1] - vals[0]) <= tol * (1.0 + abs(vals[0])) and size <= 1e-9:
                break
            cen = [sum(pts[i][j] for i in range(n)) / n for j in range(n)]
            worst = pts[-1]
            refl = [cen[j] + (cen[j] - worst[j]) for j in range(n)]
            fr = -objective(refl)
            evals += 1
            if fr < vals[0]:
                expd = [cen[j] + 2.0 * (cen[j] - worst[j]) for j in range(n)]
                fe = -objective(expd)
                evals += 1
                pts[-1], vals[-1] = (expd, fe) if fe < fr else (refl, fr)
                continue
            if fr < vals[-2]:
                pts[-1], vals[-1] = refl, fr
                continue
            if fr < vals[-1]:
                con = [cen[j] + 0.5 * (refl[j] - cen[j]) for j in range(n)]
            else:
                con = [cen[j] + 0.5 * (worst[j] - cen[j]) for j in range(n)]
            fc = -objective(con)
            evals += 1
            if fc < min(fr, vals[-1]):
                pts[-1], vals[-1] = con, fc
                continue
            for i in range(1, n + 1):
                pts[i] = [pts[0][j] + 0.5 * (pts[i][j] - pts[0][j]) for j in range(n)]
                vals[i] = -objective(pts[i])
                evals += 1
        top = -min(vals)
        gain = top - best_val
        if top > best_val:
            best = list(pts[vals.index(min(vals))])
            best_val = top
        if gain <= 1e-12 * (1.0 + abs(best_val)):
            break
        edge = max(0.1 * edge, 1e-3)
    return best, best_val, evals


@_equation("EQ-MEAS-INST-032")
def _cholesky_ok(matrix: Sequence[Sequence[float]]) -> bool:
    """Return whether a symmetric matrix is positive definite.

    Args:
        matrix: Square symmetric matrix.

    Returns:
        ``True`` if the Cholesky factorization has positive pivots.

    References:
        [EQ-MEAS-INST-032]. No mathematical equation is evaluated.

    """
    n = len(matrix)
    lo = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = matrix[i][j] - sum(lo[i][k] * lo[j][k] for k in range(j))
            if i == j:
                if not s > 0.0:
                    return False
                lo[i][i] = math.sqrt(s)
            else:
                lo[i][j] = s / lo[j][j]
    return True


@_equation("EQ-MEAS-INST-032")
def _invert(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Invert a small matrix by Gauss-Jordan elimination with pivoting.

    Args:
        matrix: Square matrix.

    Returns:
        The inverse.

    Raises:
        ValueError: If the matrix is singular.

    References:
        [EQ-MEAS-INST-032]. No mathematical equation is evaluated.

    """
    n = len(matrix)
    aug = [
        list(matrix[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)
    ]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(aug[r][c]))
        if abs(aug[p][c]) < 1e-300:
            raise ValueError("the matrix is singular")
        aug[c], aug[p] = aug[p], aug[c]
        piv = aug[c][c]
        aug[c] = [v / piv for v in aug[c]]
        for r in range(n):
            if r != c:
                f = aug[r][c]
                aug[r] = [u - f * v for u, v in zip(aug[r], aug[c], strict=True)]
    return [row[n:] for row in aug]


# ------------------------------------------------------------- the smoother


@dataclass(frozen=True)
class AgingSmootherResult:
    """Smoothed aging state at every reading time.

    Attributes:
        times: Reading times.
        means: Smoothed mean ``(s, r)`` given all readings.
        covariances: Smoothed covariance ``(P_ss, P_sr, P_rr)``.
        filtered: The filter output that was smoothed.

    References:
        [EQ-MEAS-INST-030].

    """

    times: tuple[float, ...]
    means: tuple[tuple[float, float], ...]
    covariances: tuple[Cov2, ...]
    filtered: AgingFilterResult

    @_equation("EQ-MEAS-INST-030")
    def sensitivity(self, k: int) -> tuple[float, float]:
        """Return the smoothed sensitivity and its standard deviation.

        Args:
            k: Index of the reading.

        Returns:
            ``(s_(k|N), sqrt(P_ss(k|N)))``.

        References:
            [EQ-MEAS-INST-030].

        """
        return self.means[k][0], math.sqrt(self.covariances[k][0])


@_equation("EQ-MEAS-INST-030")
def _pseudo_inverse(cov: Cov2) -> Cov2:
    """Return the Moore-Penrose inverse of a symmetric ``2 x 2`` matrix.

    Args:
        cov: ``(P_ss, P_sr, P_rr)``, positive semidefinite.

    Returns:
        The inverse when ``det > 1e-13 tr^2``; ``P / tr^2`` for a matrix of
        rank one (the nonzero eigenvalue is ``tr``); zeros for the zero
        matrix.

    References:
        [EQ-MEAS-INST-030].

    """
    p, q, r = cov
    tr = p + r
    if tr <= 0.0:
        return 0.0, 0.0, 0.0
    det = p * r - q * q
    if det > 1e-13 * tr * tr:
        return r / det, -q / det, p / det
    t2 = tr * tr
    return p / t2, q / t2, r / t2


@_equation("EQ-MEAS-INST-030")
@_scientific_method(
    "uncertis.aging_smoother", operation="measurement.instrument.state_smoother"
)
def aging_smoother(result: AgingFilterResult) -> AgingSmootherResult:
    """Smooth the filtered aging state by the Rauch-Tung-Striebel recursion.

    Backward from the last reading, with ``m^-`` and ``P^-`` the time update
    of the filtered state at ``k`` to ``k + 1`` and ``G = P F' (P^-)^+``:
    ``m^s_k = m_k + G (m^s_(k+1) - m^-)`` and
    ``P^s_k = P_k + G (P^s_(k+1) - P^-) G'``.

    Args:
        result: Output of :func:`uncertis.measurement.aging_filter`.

    Returns:
        :class:`AgingSmootherResult`; the last smoothed state is the last
        filtered one.

    References:
        [EQ-MEAS-INST-030].

    """
    n = len(result.times)
    model = result.model
    means = list(result.means)
    covs = list(result.covariances)
    for k in range(n - 2, -1, -1):
        dt = result.times[k + 1] - result.times[k]
        psi = model.sensitivity.step(dt)[0]
        phi = model.rate.step(dt)[0]
        m_pred, p_pred = _time_update(model, result.means[k], result.covariances[k], dt)
        pss, psr, prr = result.covariances[k]
        # P F' with F = [[psi, dt], [0, phi]]
        c11, c12 = psi * pss + dt * psr, phi * psr
        c21, c22 = psi * psr + dt * prr, phi * prr
        i11, i12, i22 = _pseudo_inverse(p_pred)
        g11, g12 = c11 * i11 + c12 * i12, c11 * i12 + c12 * i22
        g21, g22 = c21 * i11 + c22 * i12, c21 * i12 + c22 * i22
        d0, d1 = means[k + 1][0] - m_pred[0], means[k + 1][1] - m_pred[1]
        means[k] = (
            result.means[k][0] + g11 * d0 + g12 * d1,
            result.means[k][1] + g21 * d0 + g22 * d1,
        )
        e11 = covs[k + 1][0] - p_pred[0]
        e12 = covs[k + 1][1] - p_pred[1]
        e22 = covs[k + 1][2] - p_pred[2]
        h11, h12 = g11 * e11 + g12 * e12, g11 * e12 + g12 * e22
        h21, h22 = g21 * e11 + g22 * e12, g21 * e12 + g22 * e22
        covs[k] = (
            pss + h11 * g11 + h12 * g12,
            psr + 0.5 * (h11 * g21 + h12 * g22 + h21 * g11 + h22 * g12),
            prr + h21 * g21 + h22 * g22,
        )
    return AgingSmootherResult(result.times, tuple(means), tuple(covs), result)


# --------------------------------------------- estimated process variances


@_equation("EQ-MEAS-INST-031")
def _model_with(start: AgingModel, values: dict[str, float]) -> AgingModel:
    """Return ``start`` with the variances in ``values``.

    Args:
        start: Model whose correlation times and means are kept.
        values: Variances of ``"sensitivity"``, ``"rate"`` and ``"noise"``.

    Returns:
        The model with those variances (the noise as ``sqrt``).

    References:
        [EQ-MEAS-INST-031]. No mathematical equation is evaluated.

    """
    return AgingModel(
        StateProcess(
            values["sensitivity"], start.sensitivity.tau, start.sensitivity.mean
        ),
        StateProcess(values["rate"], start.rate.tau, start.rate.mean),
        math.sqrt(values["noise"]),
    )


@_equation("EQ-MEAS-INST-031")
def _innovations_log_likelihood(
    times: Sequence[float],
    inputs: Sequence[float],
    readings: Sequence[float],
    start: AgingModel,
    initial_mean: tuple[float, float],
    initial_cov: Cov2,
    values: dict[str, float],
) -> float:
    """Return the innovations log-likelihood at the given variances.

    Args:
        times: Reading times.
        inputs: Inputs ``x_k``.
        readings: Readings ``y_k``.
        start: Model supplying correlation times and means.
        initial_mean: Prior mean.
        initial_cov: Prior covariance.
        values: Variances by name.

    Returns:
        ``sum_k log N(v_k; 0, S_k)``; ``-inf`` for a non-positive noise
        variance or a failed filter.

    References:
        [EQ-MEAS-INST-031].

    """
    if not values["noise"] > 0.0 or not math.isfinite(values["noise"]):
        return -math.inf
    try:
        model = _model_with(start, values)
        ll = aging_filter(
            times, inputs, readings, model, initial_mean, initial_cov
        ).log_likelihood
    except ValueError:
        return -math.inf
    return ll if math.isfinite(ll) else -math.inf


@dataclass(frozen=True)
class AgingVarianceFit:
    """Maximum-likelihood variances of the aging model.

    Attributes:
        sensitivity_variance: Process variance of the sensitivity.
        rate_variance: Process variance of the rate.
        noise_variance: Variance of a reading.
        free: Names that were estimated.
        boundary: Names of process variances whose estimate is zero.
        log_likelihood: Maximized innovations log-likelihood.
        evaluations: Likelihood evaluations used.
        model: The fitted :class:`AgingModel`.
        filtered: Kalman-filter output at the fitted model.
        start: The model the search started from (kept for the intervals).
        data: ``(times, inputs, readings, initial_mean, initial_cov)``.

    References:
        [EQ-MEAS-INST-031].

    """

    sensitivity_variance: float
    rate_variance: float
    noise_variance: float
    free: tuple[str, ...]
    boundary: tuple[str, ...]
    log_likelihood: float
    evaluations: int
    model: AgingModel
    filtered: AgingFilterResult
    start: AgingModel
    data: tuple[
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, ...],
        tuple[float, float],
        Cov2,
    ]

    @_equation("EQ-MEAS-INST-031")
    def variances(self) -> dict[str, float]:
        """Return the fitted variances by name.

        Returns:
            ``{"sensitivity": ..., "rate": ..., "noise": ...}``.

        References:
            [EQ-MEAS-INST-031]. No mathematical equation is evaluated.

        """
        return {
            "sensitivity": self.sensitivity_variance,
            "rate": self.rate_variance,
            "noise": self.noise_variance,
        }


@_equation("EQ-MEAS-INST-031")
@_scientific_method(
    "uncertis.fit_aging_variances",
    operation="measurement.instrument.aging_variance_mle",
)
def fit_aging_variances(
    times: Sequence[float],
    inputs: Sequence[float],
    readings: Sequence[float],
    start: AgingModel,
    initial_mean: tuple[float, float],
    initial_cov: Cov2,
    *,
    free: Sequence[str] = _NAMES,
) -> AgingVarianceFit:
    """Estimate the process variances and the noise variance by maximum likelihood.

    The log-likelihood is the sum of the log densities of the filter
    innovations. It is maximized over the log variances of the ``free``
    parameters by a Nelder-Mead search started at the variances of ``start``
    (a zero starting variance is replaced by ``1e-2`` of the noise variance).
    A process variance whose estimate is below ``1e-3`` of its starting value
    is compared with the refit that fixes it at zero and is reported as a
    boundary estimate when that refit is not worse by more than
    ``1e-9 (1 + |l|)``.

    Args:
        times: Strictly increasing reading times.
        inputs: Inputs ``x_k``.
        readings: Readings ``y_k``.
        start: Starting model; its correlation times, means and the variances
            of the parameters that are not free are kept.
        initial_mean: Prior mean ``(s_0, r_0)``.
        initial_cov: Prior covariance.
        free: Parameters to estimate, a non-empty subset of
            ``("sensitivity", "rate", "noise")``.

    Returns:
        :class:`AgingVarianceFit`.

    Raises:
        ValueError: If ``free`` is empty, repeated or contains an unknown
            name, or the data are refused by the filter.

    References:
        [EQ-MEAS-INST-031].

    """
    names = tuple(free)
    if (
        not names
        or len(set(names)) != len(names)
        or any(n not in _NAMES for n in names)
    ):
        raise ValueError("free must be a non-empty subset of " + ", ".join(_NAMES))
    base = {
        "sensitivity": start.sensitivity.variance,
        "rate": start.rate.variance,
        "noise": start.noise_sd**2,
    }
    scale = dict(base)
    for nm in names:
        if scale[nm] <= 0.0:
            scale[nm] = 1e-2 * base["noise"]
    aging_filter(times, inputs, readings, start, initial_mean, initial_cov)
    t_in, x_in, y_in = tuple(times), tuple(inputs), tuple(readings)

    def values_of(active: Sequence[str], eta: Sequence[float]) -> dict[str, float]:
        """Return the variance dictionary for log variances ``eta``.

        Args:
            active: Names being searched.
            eta: Their log variances.

        Returns:
            Variances: ``exp(eta)`` for active names, zero for the free names
            held at zero, the starting value otherwise.

        References:
            [EQ-MEAS-INST-031].

        """
        out = {nm: (0.0 if nm in names else base[nm]) for nm in _NAMES}
        out.update(zeros_now)
        for nm, e in zip(active, eta, strict=True):
            out[nm] = math.exp(max(-_ETA_LIMIT, min(_ETA_LIMIT, e)))
        return out

    zeros_now: dict[str, float] = {}

    def run(
        active: Sequence[str], eta0: Sequence[float]
    ) -> tuple[list[float], float, int]:
        """Maximize over the log variances of ``active``.

        Args:
            active: Names being searched.
            eta0: Starting log variances.

        Returns:
            Best log variances, log-likelihood, evaluations.

        References:
            [EQ-MEAS-INST-031].

        """

        def objective(eta: Sequence[float]) -> float:
            """Return the log-likelihood at the log variances ``eta``.

            Args:
                eta: Log variances of ``active``.

            Returns:
                The innovations log-likelihood.

            References:
                [EQ-MEAS-INST-031].

            """
            return _innovations_log_likelihood(
                t_in,
                x_in,
                y_in,
                start,
                initial_mean,
                initial_cov,
                values_of(active, eta),
            )

        return _maximize(objective, eta0, 1.0)

    active = list(names)
    eta, best, evals = run(active, [math.log(scale[nm]) for nm in active])
    current = dict(zip(active, eta, strict=True))
    for nm in list(active):
        if (
            nm == "noise"
            or math.exp(current[nm]) > 1e-3 * scale[nm]
            or len(active) == 1
        ):
            continue
        rest = [a for a in active if a != nm]
        zeros_now[nm] = 0.0
        eta2, val2, ev2 = run(rest, [current[a] for a in rest])
        evals += ev2
        if val2 >= best - 1e-9 * (1.0 + abs(best)):
            active, best = rest, val2
            current = dict(zip(rest, eta2, strict=True))
        else:
            del zeros_now[nm]
    values = values_of(active, [current[a] for a in active])
    boundary = tuple(nm for nm in names if nm in zeros_now)
    model = _model_with(start, values)
    filt = aging_filter(t_in, x_in, y_in, model, initial_mean, initial_cov)
    return AgingVarianceFit(
        values["sensitivity"],
        values["rate"],
        values["noise"],
        names,
        boundary,
        filt.log_likelihood,
        evals,
        model,
        filt,
        start,
        (t_in, x_in, y_in, initial_mean, initial_cov),
    )


@dataclass(frozen=True)
class AgingVarianceInterval:
    """A Wald interval of one variance on the log scale.

    Attributes:
        parameter: ``"sensitivity"``, ``"rate"`` or ``"noise"``.
        estimate: Maximum-likelihood variance.
        lower: Lower limit ``v exp(-z se)``.
        upper: Upper limit ``v exp(z se)``.
        log_se: Standard error of the log variance.
        level: Confidence level.

    References:
        [EQ-MEAS-INST-032].

    """

    parameter: str
    estimate: float
    lower: float
    upper: float
    log_se: float
    level: float

    @_equation("EQ-MEAS-INST-032")
    def contains(self, value: float) -> bool:
        """Return whether ``value`` lies in the closed interval.

        Args:
            value: Number to test.

        Returns:
            ``lower <= value <= upper``.

        Raises:
            ValueError: If a number is missing.

        References:
            [EQ-MEAS-INST-032]. No mathematical equation is evaluated.

        """
        known_number(value, "value")
        return self.lower <= value <= self.upper


@_equation("EQ-MEAS-INST-032")
@_scientific_method(
    "uncertis.aging_variance_intervals",
    operation="measurement.signal.variance_wald_intervals",
)
def aging_variance_intervals(
    fit: AgingVarianceFit, level: float = 0.95, *, delta: float = 0.01
) -> tuple[AgingVarianceInterval, ...]:
    """Return Wald intervals of the variances that are not on the boundary.

    The Hessian of the log-likelihood in the log variances is taken by central
    differences of step ``delta``; boundary parameters stay at zero, so the
    intervals are conditional on them.

    Args:
        fit: Result of :func:`fit_aging_variances`.
        level: Confidence level in ``(0, 1)``.
        delta: Difference step in the log variance.

    Returns:
        One :class:`AgingVarianceInterval` per free parameter off the
        boundary.

    Raises:
        ValueError: If the level is outside ``(0, 1)`` or the negative
            Hessian is not positive definite.

    References:
        [EQ-MEAS-INST-032].

    """
    lv = require_finite_real(level, name="level")
    if not 0.0 < lv < 1.0:
        raise ValueError("level must be in (0, 1)")
    active = [nm for nm in fit.free if nm not in fit.boundary]
    vals = fit.variances()
    eta0 = [math.log(vals[nm]) for nm in active]
    t_in, x_in, y_in, m0, p0 = fit.data

    def at(shift: Sequence[float]) -> float:
        """Return the log-likelihood at ``eta0 + shift``.

        Args:
            shift: Offsets of the log variances.

        Returns:
            The innovations log-likelihood.

        References:
            [EQ-MEAS-INST-032].

        """
        out = dict(vals)
        for nm, e, s in zip(active, eta0, shift, strict=True):
            out[nm] = math.exp(e + s)
        return _innovations_log_likelihood(t_in, x_in, y_in, fit.start, m0, p0, out)

    k = len(active)
    f0 = at([0.0] * k)
    info = [[0.0] * k for _ in range(k)]
    for i in range(k):
        up = [delta if j == i else 0.0 for j in range(k)]
        dn = [-delta if j == i else 0.0 for j in range(k)]
        info[i][i] = -(at(up) - 2.0 * f0 + at(dn)) / (delta * delta)
        for j in range(i):
            pp = [delta * ((a == i) + (a == j)) for a in range(k)]
            mm = [-delta * ((a == i) + (a == j)) for a in range(k)]
            pm = [delta * ((a == i) - (a == j)) for a in range(k)]
            mp = [-delta * ((a == i) - (a == j)) for a in range(k)]
            h = (at(pp) - at(pm) - at(mp) + at(mm)) / (4.0 * delta * delta)
            info[i][j] = info[j][i] = -h
    if not _cholesky_ok(info):
        raise ValueError("the information matrix is not positive definite")
    cov = _invert(info)
    z = NormalDist().inv_cdf(0.5 + 0.5 * lv)
    out_list = []
    for i, nm in enumerate(active):
        se = math.sqrt(cov[i][i])
        v = vals[nm]
        out_list.append(
            AgingVarianceInterval(
                nm, v, v * math.exp(-z * se), v * math.exp(z * se), se, lv
            )
        )
    return tuple(out_list)


@dataclass(frozen=True)
class AgingVarianceStudy:
    """Seeded bias and coverage of the variance estimates.

    Attributes:
        replications: Number of simulated records.
        level: Nominal level of the Wald intervals.
        parameters: Estimated names.
        truth: True variances in the order of ``parameters``.
        mean_estimate: Mean of the estimates over the replications.
        bias: ``mean_estimate - truth``.
        bias_mcse: Monte Carlo standard error of the mean estimate.
        coverage: Share of intervals containing the truth, among the
            replications that have an interval for the parameter.
        coverage_mcse: ``sqrt(c (1 - c) / m)``.
        interval_counts: Replications with an interval, per parameter.
        boundary_counts: Replications with a zero estimate, per parameter.

    References:
        [EQ-MEAS-INST-032].

    """

    replications: int
    level: float
    parameters: tuple[str, ...]
    truth: tuple[float, ...]
    mean_estimate: tuple[float, ...]
    bias: tuple[float, ...]
    bias_mcse: tuple[float, ...]
    coverage: tuple[float, ...]
    coverage_mcse: tuple[float, ...]
    interval_counts: tuple[int, ...]
    boundary_counts: tuple[int, ...]


@_equation("EQ-MEAS-INST-032")
@_scientific_method(
    "uncertis.aging_variance_study", operation="measurement.instrument.variance_study"
)
def aging_variance_study(
    times: Sequence[float],
    inputs: Sequence[float],
    truth: AgingModel,
    initial_mean: tuple[float, float],
    initial_cov: Cov2,
    start: AgingModel,
    *,
    replications: int,
    seed: int,
    level: float = 0.9,
    free: Sequence[str] = _NAMES,
) -> AgingVarianceStudy:
    """Simulate records, fit the variances and summarize bias and coverage.

    Args:
        times: Reading times.
        inputs: Inputs ``x_k``.
        truth: Model that generates the records.
        initial_mean: Prior mean (the initial state is drawn from the prior).
        initial_cov: Prior covariance.
        start: Starting model of every fit.
        replications: Number of records, at least 2.
        seed: Seed of the generator.
        level: Nominal level of the Wald intervals.
        free: Parameters to estimate.

    Returns:
        :class:`AgingVarianceStudy`. A replication whose information matrix is
        not positive definite has no interval for any parameter.

    Raises:
        ValueError: If ``replications < 2``.

    References:
        [EQ-MEAS-INST-032].

    """
    if replications < 2:
        raise ValueError("replications must be at least 2")
    names = tuple(free)
    true_vals = {
        "sensitivity": truth.sensitivity.variance,
        "rate": truth.rate.variance,
        "noise": truth.noise_sd**2,
    }
    rng = seeded_generator(seed)
    est: dict[str, list[float]] = {nm: [] for nm in names}
    hit = dict.fromkeys(names, 0)
    have = dict.fromkeys(names, 0)
    bnd = dict.fromkeys(names, 0)
    for _ in range(replications):
        _, ys = simulate_aging_record(
            times, inputs, truth, initial_mean, initial_cov, rng
        )
        fit = fit_aging_variances(
            times, inputs, ys, start, initial_mean, initial_cov, free=names
        )
        vals = fit.variances()
        for nm in names:
            est[nm].append(vals[nm])
            bnd[nm] += nm in fit.boundary
        try:
            ints = aging_variance_intervals(fit, level)
        except ValueError:
            continue
        for iv in ints:
            have[iv.parameter] += 1
            hit[iv.parameter] += iv.contains(true_vals[iv.parameter])
    means, biases, mcses, covs, cmcses = [], [], [], [], []
    for nm in names:
        xs = est[nm]
        m = sum(xs) / replications
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (replications - 1))
        means.append(m)
        biases.append(m - true_vals[nm])
        mcses.append(sd / math.sqrt(replications))
        c = hit[nm] / have[nm] if have[nm] else math.nan
        covs.append(c)
        cmcses.append(math.sqrt(c * (1.0 - c) / have[nm]) if have[nm] else math.nan)
    return AgingVarianceStudy(
        replications,
        level,
        names,
        tuple(true_vals[nm] for nm in names),
        tuple(means),
        tuple(biases),
        tuple(mcses),
        tuple(covs),
        tuple(cmcses),
        tuple(have[nm] for nm in names),
        tuple(bnd[nm] for nm in names),
    )


# ----------------------------------------------- variance fit from codes


@_equation("EQ-MEAS-INST-033")
@_scientific_method(
    "uncertis.quantize_readings", operation="measurement.signal.reading_quantization"
)
def quantize_readings(
    readings: Sequence[Sequence[float]], step: float
) -> tuple[tuple[int, ...], ...]:
    """Round readings to integer codes of a step.

    Args:
        readings: One sequence of readings per level.
        step: Code step ``h > 0``.

    Returns:
        ``floor(y / h + 1/2)`` for each reading (a code ``c`` stands for the
        interval ``[(c - 1/2) h, (c + 1/2) h)``).

    Raises:
        ValueError: If the step is not positive and finite.

    References:
        [EQ-MEAS-INST-033].

    """
    h = require_finite_real(step, name="step")
    if h <= 0.0:
        raise ValueError("step must be positive")
    return tuple(
        tuple(math.floor(require_finite_real(y, name="reading") / h + 0.5) for y in g)
        for g in readings
    )


@_equation("EQ-MEAS-INST-033")
def _normal_cell(z1: float, z2: float) -> float:
    """Return ``Phi(z2) - Phi(z1)`` without cancellation in the tails.

    Args:
        z1: Lower standardized edge.
        z2: Upper standardized edge, ``z2 >= z1``.

    Returns:
        The probability of the interval; the complementary error function is
        used on the side of the tail the interval lies in.

    References:
        [EQ-MEAS-INST-033].

    """
    if z1 >= 0.0:
        return 0.5 * (math.erfc(z1 / _SQRT2) - math.erfc(z2 / _SQRT2))
    if z2 <= 0.0:
        return 0.5 * (math.erfc(-z2 / _SQRT2) - math.erfc(-z1 / _SQRT2))
    return 1.0 - 0.5 * math.erfc(-z1 / _SQRT2) - 0.5 * math.erfc(z2 / _SQRT2)


@_equation("EQ-MEAS-INST-033")
def _cells(group: Sequence[int]) -> list[tuple[int, int]]:
    """Return the distinct codes of a group with their counts.

    Args:
        group: Codes of one level.

    Returns:
        Sorted ``(code, count)`` pairs.

    References:
        [EQ-MEAS-INST-033]. No mathematical equation is evaluated.

    """
    return sorted(Counter(group).items())


@_equation("EQ-MEAS-INST-033")
def _level_log_likelihood(
    cells: Sequence[tuple[int, int]], step: float, mean: float, sd: float
) -> float:
    """Return the log-likelihood of one level at a mean and a standard deviation.

    Args:
        cells: ``(code, count)`` pairs.
        step: Code step.
        mean: Level mean ``mu_i``.
        sd: Standard deviation ``sigma_i``.

    Returns:
        ``sum n_c log [Phi(((c + 1/2) h - mu) / s) - Phi(((c - 1/2) h - mu) / s)]``.

    References:
        [EQ-MEAS-INST-033].

    """
    total = 0.0
    for c, n in cells:
        z1 = ((c - 0.5) * step - mean) / sd
        z2 = ((c + 0.5) * step - mean) / sd
        total += n * math.log(max(_normal_cell(z1, z2), 1e-300))
    return total


@_equation("EQ-MEAS-INST-033")
def _level_mean_derivatives(
    cells: Sequence[tuple[int, int]], step: float, mean: float, sd: float
) -> tuple[float, float]:
    """Return the first two derivatives of the level log-likelihood in the mean.

    Args:
        cells: ``(code, count)`` pairs.
        step: Code step.
        mean: Level mean.
        sd: Standard deviation.

    Returns:
        ``sum n_c P_c' / P_c`` and ``sum n_c (P_c'' / P_c - (P_c' / P_c)^2)``
        with ``P_c' = [phi(z_1) - phi(z_2)] / s`` and
        ``P_c'' = [z_1 phi(z_1) - z_2 phi(z_2)] / s^2``.

    References:
        [EQ-MEAS-INST-033].

    """
    score = 0.0
    curv = 0.0
    for c, n in cells:
        z1 = ((c - 0.5) * step - mean) / sd
        z2 = ((c + 0.5) * step - mean) / sd
        p = max(_normal_cell(z1, z2), 1e-300)
        f1 = _INV_SQRT_2PI * math.exp(-0.5 * z1 * z1)
        f2 = _INV_SQRT_2PI * math.exp(-0.5 * z2 * z2)
        d1 = (f1 - f2) / (sd * p)
        d2 = (z1 * f1 - z2 * f2) / (sd * sd * p)
        score += n * d1
        curv += n * (d2 - d1 * d1)
    return score, curv


@_equation("EQ-MEAS-INST-033")
def _level_profile(
    cells: Sequence[tuple[int, int]], step: float, sd: float
) -> tuple[float, float]:
    """Maximize the level log-likelihood over the mean.

    The log-likelihood is concave in the mean (a normal density integrated
    over a convex set is log-concave). The root of the score is found by
    Newton steps safeguarded by the bracket
    ``[(c_min - 1/2) h, (c_max + 1/2) h]``, which is halved where a step
    leaves it.

    Args:
        cells: ``(code, count)`` pairs.
        step: Code step.
        sd: Standard deviation.

    Returns:
        The maximizing mean and the maximized level log-likelihood.

    References:
        [EQ-MEAS-INST-033].

    """
    lo = (cells[0][0] - 0.5) * step
    hi = (cells[-1][0] + 0.5) * step
    total = sum(n for _, n in cells)
    mu = min(max(step * sum(c * n for c, n in cells) / total, lo), hi)
    for _ in range(100):
        score, curv = _level_mean_derivatives(cells, step, mu, sd)
        if score > 0.0:
            lo = mu
        else:
            hi = mu
        new = mu - score / curv if curv < 0.0 else 0.5 * (lo + hi)
        if not lo < new < hi:
            new = 0.5 * (lo + hi)
        if abs(new - mu) <= 1e-12 * (abs(mu) + step) or hi - lo <= 1e-15 * (
            abs(mu) + step
        ):
            mu = new
            break
        mu = new
    return mu, _level_log_likelihood(cells, step, mu, sd)


@_equation("EQ-MEAS-INST-033")
def _check_codes(
    levels: Sequence[float],
    codes: Sequence[Sequence[int]],
    step: float,
    minimum: int = 1,
) -> tuple[tuple[float, ...], float]:
    """Validate levels, codes and step.

    Args:
        levels: Levels ``x_i``.
        codes: Codes per level.
        step: Code step.
        minimum: Smallest number of levels allowed.

    Returns:
        The levels and the step as floats.

    Raises:
        ValueError: If the shapes differ, a level has no code, fewer than
            ``minimum`` levels are given or the step is not positive.

    References:
        [EQ-MEAS-INST-033]. No mathematical equation is evaluated.

    """
    finite_entries(codes, "codes")
    if len(levels) != len(codes) or len(levels) < minimum:
        raise ValueError(f"levels and codes need the same length, at least {minimum}")
    if any(len(g) == 0 for g in codes):
        raise ValueError("each level needs at least one code")
    h = require_finite_real(step, name="step")
    if h <= 0.0:
        raise ValueError("step must be positive")
    return tuple(require_finite_real(x, name="level") for x in levels), h


@_equation("EQ-MEAS-INST-033")
@_scientific_method(
    "uncertis.code_log_likelihood",
    operation="measurement.instrument.quantized_log_likelihood",
)
def code_log_likelihood(
    levels: Sequence[float],
    codes: Sequence[Sequence[int]],
    step: float,
    offset: float,
    slope: float,
    means: Sequence[float],
) -> float:
    """Return the log-likelihood of codes under ``N(mu_i, a + b x_i^2)``.

    Args:
        levels: Levels ``x_i``.
        codes: Integer codes ``c_ij`` per level.
        step: Code step ``h``.
        offset: ``a >= 0``.
        slope: ``b >= 0``.
        means: Mean ``mu_i`` of the unrounded readings at each level.

    Returns:
        ``sum_ij log [Phi(((c_ij + 1/2) h - mu_i) / s_i) -
        Phi(((c_ij - 1/2) h - mu_i) / s_i)]`` with ``s_i^2 = a + b x_i^2``;
        ``-inf`` where some variance is not positive.

    Raises:
        ValueError: If the shapes differ or the step is not positive.

    References:
        [EQ-MEAS-INST-033].

    """
    finite_entries(means, "means")
    known_number(offset, "offset")
    known_number(slope, "slope")
    xs, h = _check_codes(levels, codes, step)
    if len(means) != len(xs):
        raise ValueError("means must have one value per level")
    total = 0.0
    for x, g, m in zip(xs, codes, means, strict=True):
        v = offset + slope * x * x
        if not v > 0.0 or not math.isfinite(v):
            return -math.inf
        total += _level_log_likelihood(_cells(g), h, m, math.sqrt(v))
    return total


@_equation("EQ-MEAS-INST-033")
@_scientific_method(
    "uncertis.code_profile_log_likelihood",
    operation="measurement.signal.quantized_readings_likelihood",
)
def code_profile_log_likelihood(
    levels: Sequence[float],
    codes: Sequence[Sequence[int]],
    step: float,
    offset: float,
    slope: float,
) -> tuple[float, tuple[float, ...]]:
    """Return the log-likelihood of codes maximized over the level means.

    Args:
        levels: Levels ``x_i``.
        codes: Integer codes per level.
        step: Code step ``h``.
        offset: ``a >= 0``.
        slope: ``b >= 0``.

    Returns:
        The profile log-likelihood and the maximizing means; ``-inf`` where
        some variance is not positive.

    Raises:
        ValueError: If a number is missing.

    References:
        [EQ-MEAS-INST-033].

    """
    known_number(offset, "offset")
    known_number(slope, "slope")
    xs, h = _check_codes(levels, codes, step)
    total = 0.0
    mus: list[float] = []
    for x, g in zip(xs, codes, strict=True):
        v = offset + slope * x * x
        if not v > 0.0 or not math.isfinite(v):
            return -math.inf, ()
        mu, ll = _level_profile(_cells(g), h, math.sqrt(v))
        mus.append(mu)
        total += ll
    return total, tuple(mus)


@dataclass(frozen=True)
class QuantizedVarianceFit:
    """Maximum-likelihood fit of ``v(x) = a + b x^2`` from codes.

    Attributes:
        offset: ``a_hat >= 0``.
        slope: ``b_hat >= 0``.
        means: Maximizing mean of the unrounded readings at each level.
        log_likelihood: Maximized log-likelihood of the codes.
        boundary: ``"none"``, ``"offset"`` or ``"slope"``.
        step: Code step.
        evaluations: Likelihood evaluations used.

    References:
        [EQ-MEAS-INST-033].

    """

    offset: float
    slope: float
    means: tuple[float, ...]
    log_likelihood: float
    boundary: str
    step: float
    evaluations: int

    @_equation("EQ-MEAS-INST-033")
    def variance(self, x: float) -> float:
        """Return the fitted variance at the level ``x``.

        Args:
            x: Level.

        Returns:
            ``a_hat + b_hat x^2``.

        References:
            [EQ-MEAS-INST-033].

        """
        return self.offset + self.slope * x * x


@_equation("EQ-MEAS-INST-033")
@_scientific_method(
    "uncertis.fit_variance_from_codes",
    operation="measurement.instrument.quantized_variance_mle",
)
def fit_variance_from_codes(
    levels: Sequence[float], codes: Sequence[Sequence[int]], step: float
) -> QuantizedVarianceFit:
    """Fit ``a + b x^2`` from codes with a free mean per level.

    The profile log-likelihood is maximized over ``(log a, log b)`` by a
    simplex search started at the fit of the codes treated as readings with
    the Sheppard allowance ``h^2 / 12`` removed (a classical rule of thumb,
    used only as a starting point). Where the interior estimate puts less
    than 1 % of the mean variance on one term, the boundary ``b = 0`` or, when
    every level is nonzero, ``a = 0`` is maximized too, and a boundary
    candidate within ``1e-9 (1 + |l|)`` of the best is reported as the
    estimate.

    Args:
        levels: Levels ``x_i``, at least two distinct ``|x_i|``.
        codes: Integer codes per level.
        step: Code step ``h``.

    Returns:
        :class:`QuantizedVarianceFit`.

    Raises:
        ValueError: If fewer than two distinct squared levels are present or
            every level holds a single code (the likelihood then has no
            maximum at a positive variance).

    References:
        [EQ-MEAS-INST-033].

    """
    xs, h = _check_codes(levels, codes, step, 2)
    zs = [x * x for x in xs]
    if len({round(z, 300) for z in zs}) < 2:
        raise ValueError("at least two distinct levels (in absolute value) needed")
    if all(len(set(g)) == 1 for g in codes):
        raise ValueError("every level holds a single code: no spread to fit")
    cells = [_cells(g) for g in codes]
    count = [0]

    def total(a: float, b: float) -> float:
        """Return the profile log-likelihood at ``(a, b)``.

        Args:
            a: Offset.
            b: Slope.

        Returns:
            The sum of the level profiles, ``-inf`` for a non-positive
            variance.

        References:
            [EQ-MEAS-INST-033].

        """
        count[0] += 1
        acc = 0.0
        for z, cl in zip(zs, cells, strict=True):
            v = a + b * z
            if not v > 0.0 or not math.isfinite(v):
                return -math.inf
            acc += _level_profile(cl, h, math.sqrt(v))[1]
        return acc

    try:
        naive = fit_variance_function(
            level_statistics(xs, [[h * c for c in g] for g in codes])
        )
        a0, b0 = naive.offset - h * h / 12.0, naive.slope
    except ValueError:
        a0, b0 = h * h / 12.0, h * h / 12.0 / max(zs)
    floor = 1e-4 * h * h
    a0, b0 = max(a0, floor), max(b0, floor / max(max(zs), 1e-300))

    def clip(e: float) -> float:
        """Return ``exp`` of ``e`` with the log variance bounded.

        Args:
            e: Log parameter.

        Returns:
            The parameter.

        References:
            [EQ-MEAS-INST-033].

        """
        return math.exp(max(-_ETA_LIMIT, min(_ETA_LIMIT, e)))

    cands: list[tuple[float, float, float, str]] = []
    e2, v2, _ = _maximize(
        lambda e: total(clip(e[0]), clip(e[1])), [math.log(a0), math.log(b0)], 1.0
    )
    cands.append((clip(e2[0]), clip(e2[1]), v2, "none"))
    a_in, b_in = cands[0][0], cands[0][1]
    vbar = a_in + b_in * sum(zs) / len(zs)
    if b_in * max(zs) <= 1e-2 * vbar:
        e1, v1, _ = _maximize(lambda e: total(clip(e[0]), 0.0), [math.log(a0)], 1.0)
        cands.append((clip(e1[0]), 0.0, v1, "slope"))
    if all(z > 0.0 for z in zs) and a_in <= 1e-2 * vbar:
        e0, v0, _ = _maximize(lambda e: total(0.0, clip(e[0])), [math.log(b0)], 1.0)
        cands.append((0.0, clip(e0[0]), v0, "offset"))
    top = max(c[2] for c in cands)
    tol = 1e-9 * (1.0 + abs(top))
    pick = [c for c in cands if c[2] >= top - tol and c[3] != "none"]
    a_hat, b_hat, _, label = pick[0] if pick else max(cands, key=lambda c: c[2])
    ll, mus = code_profile_log_likelihood(xs, codes, h, a_hat, b_hat)
    return QuantizedVarianceFit(a_hat, b_hat, mus, ll, label, h, count[0])


@dataclass(frozen=True)
class EstimatorSummary:
    """Summary of one estimator of ``(a, b)`` over simulated records.

    Attributes:
        name: ``"unrounded"``, ``"codes"`` (the likelihood of codes) or
            ``"rounded values"`` (the rounded readings treated as continuous).
        mean_offset: Mean estimate of ``a``.
        mean_slope: Mean estimate of ``b``.
        mcse_offset: Monte Carlo standard error of ``mean_offset``.
        mcse_slope: Monte Carlo standard error of ``mean_slope``.
        paired_offset: Mean of ``a_hat`` minus the unrounded ``a_hat``.
        paired_offset_mcse: Its Monte Carlo standard error.
        paired_slope: Mean of ``b_hat`` minus the unrounded ``b_hat``.
        paired_slope_mcse: Its Monte Carlo standard error.

    References:
        [EQ-MEAS-INST-034].

    """

    name: str
    mean_offset: float
    mean_slope: float
    mcse_offset: float
    mcse_slope: float
    paired_offset: float
    paired_offset_mcse: float
    paired_slope: float
    paired_slope_mcse: float


@dataclass(frozen=True)
class QuantizationBiasStudy:
    """Bias of the variance fit with and without the quantization term.

    Attributes:
        replications: Number of simulated record sets.
        step: Code step.
        truth: True ``(a, b)``.
        summaries: One :class:`EstimatorSummary` per estimator.
        boundary_counts: Boundary fits per estimator (same order).

    References:
        [EQ-MEAS-INST-034].

    """

    replications: int
    step: float
    truth: tuple[float, float]
    summaries: tuple[EstimatorSummary, ...]
    boundary_counts: tuple[int, ...]


@_equation("EQ-MEAS-INST-034")
@_scientific_method(
    "uncertis.quantization_bias_study",
    operation="measurement.instrument_chain.rounding_bias_assessment",
)
def quantization_bias_study(
    levels: Sequence[float],
    counts: Sequence[int],
    offset: float,
    slope: float,
    step: float,
    *,
    replications: int,
    seed: int,
    means: Sequence[float] | None = None,
) -> QuantizationBiasStudy:
    """Compare three fits of ``(a, b)`` on the same simulated records.

    Each replication draws readings ``N(m_i, a + b x_i^2)``, fits them
    unrounded (:func:`fit_variance_function`), fits their codes with the
    interval-probability likelihood (:func:`fit_variance_from_codes`) and fits
    the rounded values ``h c`` as if they were readings. The paired
    differences to the unrounded fit remove most of the sampling noise.

    Args:
        levels: Levels ``x_i``.
        counts: Readings per level, at least 2.
        offset: True ``a``.
        slope: True ``b``.
        step: Code step ``h``.
        replications: Number of record sets, at least 2.
        seed: Seed of the generator.
        means: Mean of the readings per level (default: the level).

    Returns:
        :class:`QuantizationBiasStudy`.

    Raises:
        ValueError: If ``replications < 2``.

    References:
        [EQ-MEAS-INST-034].

    """
    if replications < 2:
        raise ValueError("replications must be at least 2")
    rng = seeded_generator(seed)
    est: list[list[tuple[float, float]]] = [[], [], []]
    bnd = [0, 0, 0]
    for _ in range(replications):
        raw = simulate_level_readings(levels, counts, offset, slope, rng, means=means)
        codes = quantize_readings(raw, step)
        unrounded = fit_variance_function(level_statistics(levels, raw))
        from_codes = fit_variance_from_codes(levels, codes, step)
        naive = fit_variance_function(
            level_statistics(levels, [[step * c for c in g] for g in codes])
        )
        for j, (a_hat, b_hat, label) in enumerate(
            (
                (unrounded.offset, unrounded.slope, unrounded.boundary),
                (from_codes.offset, from_codes.slope, from_codes.boundary),
                (naive.offset, naive.slope, naive.boundary),
            )
        ):
            est[j].append((a_hat, b_hat))
            bnd[j] += label != "none"

    def mean_se(xs: Sequence[float]) -> tuple[float, float]:
        """Return the mean and its standard error.

        Args:
            xs: Values.

        Returns:
            ``(mean, sd / sqrt(n))``.

        References:
            [EQ-MEAS-INST-034].

        """
        m = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
        return m, sd / math.sqrt(len(xs))

    names = ("unrounded", "codes", "rounded values")
    out = []
    for j, nm in enumerate(names):
        ma, sa = mean_se([e[0] for e in est[j]])
        mb, sb = mean_se([e[1] for e in est[j]])
        pa, psa = mean_se([e[0] - r[0] for e, r in zip(est[j], est[0], strict=True)])
        pb, psb = mean_se([e[1] - r[1] for e, r in zip(est[j], est[0], strict=True)])
        out.append(EstimatorSummary(nm, ma, mb, sa, sb, pa, psa, pb, psb))
    return QuantizationBiasStudy(
        replications, step, (offset, slope), tuple(out), tuple(bnd)
    )

"""A functional prior for the calibration curve: a line plus a smooth deviation.

The calibration curve is modelled as ``f(x) = a x + b + g(x)``, a straight
line plus a deviation ``g`` that is a zero-mean Gaussian process with the
squared-exponential covariance
``k(x, x') = tau^2 exp(-(x - x')^2 / (2 ell^2))`` of known variance ``tau^2``
and length scale ``ell``. The indications of ``n`` reference standards are
``z_i = f(x_i) + e_i`` with known independent error standard deviations
``sigma_i``. The line has a flat prior or a stated Gaussian prior.

- :func:`functional_calibration_posterior` integrates the deviation out and
  returns the posterior of the line coefficients and of the curve at any
  point (mean, derivative, variance and joint covariance) [EQ-MEAS-CAL-064].
- :meth:`FunctionalCalibrationPosterior.inverse_prediction` inverts the
  posterior mean curve for a new indication and propagates the posterior
  variance of the curve to the unknown reference value to first order
  [EQ-MEAS-CAL-065].
- :func:`functional_prior_study` draws the line, the deviation and the data
  from the prior and checks the posterior by simulation [EQ-MEAS-CAL-066].

With ``tau^2 = 0`` the curve is the line, and the posterior is the Bayesian
line with known error scale; its inverse prediction equals
:func:`~uncertis.measurement.calibration.calibration.inverse_prediction` for the
covariance of that line [EQ-MEAS-CAL-066]. The formulas are derived here; no
published source was read for them. The module is standard library only and
sits in layer 5.

References:
    [EQ-MEAS-CAL-064], [EQ-MEAS-CAL-065], [EQ-MEAS-CAL-066],
    [REF-JCGM-100-2008].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import RandomStream, require_finite_real, resolve_stream
from uncertis.numerics.linalg import (
    cholesky_semidefinite,
    inverse_spd,
    matvec,
)

Matrix = tuple[tuple[float, ...], ...]
Vector = tuple[float, ...]

_SCAN_POINTS = 64


@_equation("EQ-MEAS-CAL-064")
def _vector(values: Sequence[float], name: str) -> Vector:
    """Return a vector of finite floats.

    Args:
        values: Candidate components.
        name: Field name used in error messages.

    Returns:
        The vector as a tuple.

    References:
        [EQ-MEAS-CAL-064]. No mathematical equation is evaluated.

    """
    return tuple(require_finite_real(v, name=name) for v in values)


@_equation("EQ-MEAS-CAL-064")
def _kernel(x: float, y: float, variance: float, length: float) -> float:
    """Return the squared-exponential covariance of the deviation.

    Args:
        x: First point.
        y: Second point.
        variance: ``tau^2``.
        length: ``ell``.

    Returns:
        ``tau^2 exp(-(x - y)^2 / (2 ell^2))``.

    References:
        [EQ-MEAS-CAL-064].

    """
    d = (x - y) / length
    return variance * math.exp(-0.5 * d * d)


@dataclass(frozen=True)
class FunctionalCalibrationPosterior:
    """Posterior of a line plus a Gaussian-process deviation.

    Attributes:
        x: Reference values of the standards.
        z: Indications.
        noise_sd: Known standard deviation of each indication.
        deviation_variance: ``tau^2`` of the deviation (zero for a line).
        length_scale: ``ell`` of the squared-exponential covariance.
        coefficients: Posterior mean ``(slope, intercept)`` of the line.
        coefficient_covariance: Posterior covariance of ``(slope,
            intercept)`` with the deviation integrated out.
        precision: ``Sigma^-1`` with ``Sigma = K + diag(sigma^2)``.
        alpha: ``Sigma^-1 (z - H beta_hat)``.

    References:
        [EQ-MEAS-CAL-064], [EQ-MEAS-CAL-065].

    """

    x: Vector
    z: Vector
    noise_sd: Vector
    deviation_variance: float
    length_scale: float
    coefficients: tuple[float, float]
    coefficient_covariance: Matrix
    precision: Matrix
    alpha: Vector

    @_equation("EQ-MEAS-CAL-064")
    def _k(self, point: float) -> Vector:
        """Return the covariance of the deviation at a point with the data's.

        Args:
            point: Reference value.

        Returns:
            ``k(point, x_i)`` for every standard.

        References:
            [EQ-MEAS-CAL-064].

        """
        return tuple(
            _kernel(point, xi, self.deviation_variance, self.length_scale)
            for xi in self.x
        )

    @_equation("EQ-MEAS-CAL-064")
    def _d(self, point: float) -> tuple[float, float]:
        """Return ``h - H' Sigma^-1 k`` for the line part at a point.

        Args:
            point: Reference value.

        Returns:
            The two components, for the slope and the intercept.

        References:
            [EQ-MEAS-CAL-064].

        """
        sk = matvec(self.precision, self._k(point))
        return (
            point - math.fsum(xi * s for xi, s in zip(self.x, sk, strict=True)),
            1.0 - math.fsum(sk),
        )

    @_equation("EQ-MEAS-CAL-064")
    def mean(self, point: float) -> float:
        """Return the posterior mean of the curve at a point.

        ``m(x) = h' beta_hat + k(x)' Sigma^-1 (z - H beta_hat)``
        [EQ-MEAS-CAL-064].

        Args:
            point: Reference value.

        Returns:
            The posterior mean of ``f(point)``.

        References:
            [EQ-MEAS-CAL-064].

        """
        pt = require_finite_real(point, name="point")
        a, b = self.coefficients
        return (
            a * pt
            + b
            + math.fsum(k * al for k, al in zip(self._k(pt), self.alpha, strict=True))
        )

    @_equation("EQ-MEAS-CAL-065")
    def slope(self, point: float) -> float:
        """Return the derivative of the posterior mean curve.

        ``m'(x) = a_hat + sum_i alpha_i dk(x, x_i)/dx`` with
        ``dk/dx = -(x - x_i) k / ell^2`` [EQ-MEAS-CAL-065].

        Args:
            point: Reference value.

        Returns:
            ``m'(point)``.

        References:
            [EQ-MEAS-CAL-065].

        """
        pt = require_finite_real(point, name="point")
        ell2 = self.length_scale**2
        return self.coefficients[0] + math.fsum(
            -(pt - xi) / ell2 * k * al
            for xi, k, al in zip(self.x, self._k(pt), self.alpha, strict=True)
        )

    @_equation("EQ-MEAS-CAL-064")
    def covariance(self, points: Sequence[float]) -> Matrix:
        """Return the posterior covariance of the curve at several points.

        ``cov(f(s), f(t)) = k(s, t) - k(s)' Sigma^-1 k(t) + d(s)' A^-1 d(t)``
        with ``d = h - H' Sigma^-1 k`` and ``A^-1`` the posterior covariance
        of the line coefficients [EQ-MEAS-CAL-064].

        Args:
            points: Reference values.

        Returns:
            The symmetric matrix of posterior covariances.

        References:
            [EQ-MEAS-CAL-064].

        """
        pts = _vector(points, "points")
        ks = [self._k(t) for t in pts]
        sk = [matvec(self.precision, k) for k in ks]
        ds = [self._d(t) for t in pts]
        c = self.coefficient_covariance
        out = []
        for i, s in enumerate(pts):
            row = []
            for j, t in enumerate(pts):
                prior = _kernel(s, t, self.deviation_variance, self.length_scale)
                explained = math.fsum(a * b for a, b in zip(ks[i], sk[j], strict=True))
                line = math.fsum(
                    ds[i][r] * c[r][u] * ds[j][u] for r in range(2) for u in range(2)
                )
                row.append(prior - explained + line)
            out.append(tuple(row))
        return tuple(out)

    @_equation("EQ-MEAS-CAL-064")
    def variance(self, point: float) -> float:
        """Return the posterior variance of the curve at a point.

        Args:
            point: Reference value.

        Returns:
            ``var f(point)`` with the deviation integrated out.

        References:
            [EQ-MEAS-CAL-064].

        """
        return self.covariance((point,))[0][0]

    @_equation("EQ-MEAS-CAL-065")
    @_source(
        "REF-JCGM-100-2008",
        where="Section 5.1.2, Eq. (10)",
        review="equation_read",
        relation="background",
        note="Locator read in the archived open-access copy (www.bipm.org).",
    )
    def inverse_prediction(
        self,
        z_new: float,
        u_z: float,
        *,
        search: tuple[float, float] | None = None,
    ) -> FunctionalInversePrediction:
        """Invert the posterior mean curve for a new indication.

        The estimate solves ``m(x) = z_new``; to first order
        ``u(x)^2 = (var f(x) + u_z^2) / m'(x)^2``, because at the root the
        error of the curve at ``x`` is the only first-order effect of the
        curve's uncertainty [EQ-MEAS-CAL-065].

        Args:
            z_new: New indication.
            u_z: Non-negative standard uncertainty of ``z_new``.
            search: Interval to search for the root; default the range of
                the standards widened by its width on each side.

        Returns:
            The estimate and its first-order uncertainty.

        Raises:
            ValueError: If ``u_z`` is negative, the root is not bracketed or
                the mean curve is not monotone on the interval.

        References:
            [EQ-MEAS-CAL-065], [REF-JCGM-100-2008, Section 5.1.2, Eq. (10)].

        """
        z0 = require_finite_real(z_new, name="z_new")
        uz = require_finite_real(u_z, name="u_z")
        if uz < 0.0:
            raise ValueError("u_z must be non-negative")
        if search is None:
            lo0, hi0 = min(self.x), max(self.x)
            width = hi0 - lo0
            lo, hi = lo0 - width, hi0 + width
        else:
            lo = require_finite_real(search[0], name="search")
            hi = require_finite_real(search[1], name="search")
            if not lo < hi:
                raise ValueError("search needs low < high")
        slopes = [
            self.slope(lo + (hi - lo) * i / _SCAN_POINTS)
            for i in range(_SCAN_POINTS + 1)
        ]
        if not (all(s > 0.0 for s in slopes) or all(s < 0.0 for s in slopes)):
            raise ValueError("the mean curve is not monotone on the search interval")
        flo, fhi = self.mean(lo) - z0, self.mean(hi) - z0
        if flo * fhi > 0.0:
            raise ValueError("the new indication is outside the curve on the interval")
        x = 0.5 * (lo + hi)
        iterations = 0
        for _ in range(200):
            iterations += 1
            fx = self.mean(x) - z0
            if fx == 0.0:
                break
            if (fx < 0.0) == (flo < 0.0):
                lo = x
            else:
                hi = x
            dfx = self.slope(x)
            step = x - fx / dfx
            if not lo < step < hi:
                step = 0.5 * (lo + hi)
            if abs(step - x) <= 1e-15 * max(1.0, abs(x)):
                x = step
                break
            x = step
        slope = self.slope(x)
        var = self.variance(x)
        return FunctionalInversePrediction(
            x=x,
            u=math.sqrt((var + uz * uz) / (slope * slope)),
            curve_variance=var,
            curve_slope=slope,
            iterations=iterations,
        )


@dataclass(frozen=True)
class FunctionalInversePrediction:
    """Inverse prediction from a calibration curve with a deviation.

    Attributes:
        x: Root of ``m(x) = z_new``.
        u: First-order standard uncertainty of ``x``.
        curve_variance: Posterior variance of the curve at ``x``.
        curve_slope: Slope ``m'(x)`` of the posterior mean curve at ``x``.
        iterations: Iterations of the root search.

    References:
        [EQ-MEAS-CAL-065].

    """

    x: float
    u: float
    curve_variance: float
    curve_slope: float
    iterations: int


@_equation("EQ-MEAS-CAL-064")
def _validated_inputs(
    x: Sequence[float],
    z: Sequence[float],
    noise_sd: Sequence[float] | float,
) -> tuple[Vector, Vector, Vector]:
    """Validate the standards, indications and error scales.

    Args:
        x: Reference values.
        z: Indications.
        noise_sd: One standard deviation or one per standard.

    Returns:
        The three vectors.

    Raises:
        ValueError: If there are fewer than two standards or they coincide,
            or a standard deviation is not positive.

    References:
        [EQ-MEAS-CAL-064]. No mathematical equation is evaluated.

    """
    xs, zs = _vector(x, "x"), _vector(z, "z")
    if len(xs) != len(zs) or len(xs) < 2:
        raise ValueError("x and z need the same length, at least two")
    if max(xs) == min(xs):
        raise ValueError("the reference values must not all be equal")
    if isinstance(noise_sd, int | float):
        sds = (require_finite_real(noise_sd, name="noise_sd"),) * len(xs)
    else:
        sds = _vector(noise_sd, "noise_sd")
        if len(sds) != len(xs):
            raise ValueError("noise_sd needs one value per standard")
    if any(s <= 0.0 for s in sds):
        raise ValueError("noise_sd must be positive")
    return xs, zs, sds


@_equation("EQ-MEAS-CAL-064")
@_equation("EQ-MEAS-CAL-066")
@_scientific_method(
    "uncertis.functional_calibration_posterior",
    operation="measurement.calibration.functional_posterior",
)
def functional_calibration_posterior(
    x: Sequence[float],
    z: Sequence[float],
    noise_sd: Sequence[float] | float,
    deviation_variance: float,
    length_scale: float,
    *,
    prior_mean: Sequence[float] | None = None,
    prior_covariance: Sequence[Sequence[float]] | None = None,
) -> FunctionalCalibrationPosterior:
    """Return the posterior of ``f = a x + b + g`` with the deviation integrated out.

    With ``Sigma = K + diag(sigma^2)``, ``H`` the rows ``(x_i, 1)`` and the
    line prior ``(a, b) ~ N(m0, P)`` (flat when omitted, ``P^-1 = 0``), the
    marginal law of the data given the line is ``N(H beta, Sigma)``, so
    ``A = H' Sigma^-1 H + P^-1``, ``beta_hat = A^-1 (H' Sigma^-1 z + P^-1 m0)``
    and ``cov(beta) = A^-1`` [EQ-MEAS-CAL-064]. For ``tau^2 = 0`` this is the
    Bayesian line with known error scale [EQ-MEAS-CAL-066].

    Args:
        x: Reference values (at least two, not all equal).
        z: Indications.
        noise_sd: Known standard deviation of the indications, one number or
            one per standard.
        deviation_variance: ``tau^2 >= 0`` of the deviation.
        length_scale: ``ell > 0`` of the deviation.
        prior_mean: Prior mean ``(slope, intercept)``; needs
            ``prior_covariance``; default zero when that is given.
        prior_covariance: Positive-definite 2 by 2 prior covariance of
            ``(slope, intercept)``; omit for a flat prior.

    Returns:
        The posterior.

    Raises:
        ValueError: If an input is invalid or the posterior precision is
            singular.

    References:
        [EQ-MEAS-CAL-064], [EQ-MEAS-CAL-066].

    """
    xs, zs, sds = _validated_inputs(x, z, noise_sd)
    tau2 = require_finite_real(deviation_variance, name="deviation_variance")
    ell = require_finite_real(length_scale, name="length_scale")
    if tau2 < 0.0:
        raise ValueError("deviation_variance must be non-negative")
    if ell <= 0.0:
        raise ValueError("length_scale must be positive")
    n = len(xs)
    sigma = tuple(
        tuple(
            _kernel(xs[i], xs[j], tau2, ell) + (sds[i] ** 2 if i == j else 0.0)
            for j in range(n)
        )
        for i in range(n)
    )
    prec = inverse_spd(sigma)
    h = tuple((xi, 1.0) for xi in xs)
    ps = [matvec(prec, tuple(row[c] for row in h)) for c in range(2)]
    a_mat = [
        [math.fsum(h[i][r] * ps[u][i] for i in range(n)) for u in range(2)]
        for r in range(2)
    ]
    rhs = [math.fsum(ps[r][i] * zs[i] for i in range(n)) for r in range(2)]
    if prior_covariance is not None:
        pc = tuple(_vector(r, "prior_covariance") for r in prior_covariance)
        if len(pc) != 2 or any(len(r) != 2 for r in pc):
            raise ValueError("prior_covariance must be 2 by 2")
        p_inv = inverse_spd(pc)
        m0 = (0.0, 0.0) if prior_mean is None else _vector(prior_mean, "prior_mean")
        if len(m0) != 2:
            raise ValueError("prior_mean must have two values")
        for r in range(2):
            for u in range(2):
                a_mat[r][u] += p_inv[r][u]
            rhs[r] += math.fsum(p_inv[r][u] * m0[u] for u in range(2))
    elif prior_mean is not None:
        raise ValueError("prior_mean needs a prior_covariance")
    cov = inverse_spd(tuple(tuple(r) for r in a_mat))
    beta = (
        math.fsum(cov[0][u] * rhs[u] for u in range(2)),
        math.fsum(cov[1][u] * rhs[u] for u in range(2)),
    )
    resid = tuple(zs[i] - beta[0] * xs[i] - beta[1] for i in range(n))
    alpha = matvec(prec, resid)
    return FunctionalCalibrationPosterior(
        x=xs,
        z=zs,
        noise_sd=sds,
        deviation_variance=tau2,
        length_scale=ell,
        coefficients=beta,
        coefficient_covariance=cov,
        precision=prec,
        alpha=alpha,
    )


@dataclass(frozen=True)
class FunctionalPriorStudy:
    """Seeded check of the posterior with data drawn from the prior.

    Attributes:
        replications: Number of draws of line, deviation and data.
        level: Nominal level of the intervals.
        curve_z_mean: Mean of the standardised error of the posterior mean
            of ``f(x_true)``.
        curve_z_variance: Variance of the same standardised error.
        curve_coverage: Coverage of the central interval for ``f(x_true)``.
        inverse_coverage: Coverage of ``x_hat +- z u`` for ``x_true`` from a
            new indication.
        mcse_curve: Monte Carlo standard error of ``curve_coverage``.
        mcse_inverse: Monte Carlo standard error of ``inverse_coverage``.
        skipped: Draws whose inverse prediction failed (not bracketed or
            not monotone), left out of the inverse coverage.

    References:
        [EQ-MEAS-CAL-066].

    """

    replications: int
    level: float
    curve_z_mean: float
    curve_z_variance: float
    curve_coverage: float
    inverse_coverage: float
    mcse_curve: float
    mcse_inverse: float
    skipped: int


@_equation("EQ-MEAS-CAL-066")
@_scientific_method(
    "uncertis.functional_prior_study",
    operation="measurement.calibration.functional_prior_check",
)
def functional_prior_study(
    design: Sequence[float],
    true_x: float,
    noise_sd: float,
    deviation_variance: float,
    length_scale: float,
    prior_mean: Sequence[float],
    prior_covariance: Sequence[Sequence[float]],
    *,
    new_noise_sd: float | None = None,
    level: float = 0.95,
    replications: int = 500,
    seed: int | RandomStream | None = None,
) -> FunctionalPriorStudy:
    """Check the posterior and the inverse prediction by drawing from the prior.

    Each replication draws ``(a, b) ~ N(m0, P)``, the deviation on the design
    and at ``true_x`` from the Gaussian process, the calibration indications
    and a new indication at ``true_x`` with error standard deviation
    ``new_noise_sd``, computes the posterior of
    :func:`functional_calibration_posterior`, and records whether
    ``f(true_x)`` lies in its central interval and whether ``true_x`` lies in
    ``x_hat +- z u`` of the inverse prediction [EQ-MEAS-CAL-066]. The
    standardised error of the curve has mean 0 and variance 1 exactly for
    draws from the prior; the inverse coverage is first order.

    Args:
        design: Reference values of the standards.
        true_x: Reference value of the new indication.
        noise_sd: Standard deviation of the calibration indications.
        deviation_variance: ``tau^2``.
        length_scale: ``ell``.
        prior_mean: Prior mean of ``(slope, intercept)``.
        prior_covariance: Prior covariance of ``(slope, intercept)``.
        new_noise_sd: Standard deviation of the new indication (default
            ``noise_sd``).
        level: Nominal level in ``(0, 1)``.
        replications: Number of replications (at least 20).
        seed: Seed of the simulation.

    Returns:
        The study.

    Raises:
        ValueError: If an input is invalid.

    References:
        [EQ-MEAS-CAL-066].

    """
    xs = _vector(design, "design")
    xt = require_finite_real(true_x, name="true_x")
    sd = require_finite_real(noise_sd, name="noise_sd")
    sd0 = (
        sd
        if new_noise_sd is None
        else require_finite_real(new_noise_sd, name="new_noise_sd")
    )
    tau2 = require_finite_real(deviation_variance, name="deviation_variance")
    ell = require_finite_real(length_scale, name="length_scale")
    m0 = _vector(prior_mean, "prior_mean")
    pc = tuple(_vector(r, "prior_covariance") for r in prior_covariance)
    lv = require_finite_real(level, name="level")
    if not 0.0 < lv < 1.0:
        raise ValueError("level must be in (0, 1)")
    if isinstance(replications, bool) or not isinstance(replications, int):
        raise TypeError("replications must be an integer")
    if replications < 20:
        raise ValueError("replications must be at least 20")
    if sd <= 0.0 or sd0 <= 0.0 or tau2 < 0.0 or ell <= 0.0:
        raise ValueError("scales must be positive (deviation variance non-negative)")
    rng = resolve_stream(seed).child("functional-prior-study").generator()
    pts = (*xs, xt)
    m = len(pts)
    gram = tuple(
        tuple(_kernel(pts[i], pts[j], tau2, ell) for j in range(m)) for i in range(m)
    )
    lg = cholesky_semidefinite(gram, tolerance=1e-10)
    lp = cholesky_semidefinite(pc)
    crit = NormalDist().inv_cdf(0.5 + 0.5 * lv)
    zs: list[float] = []
    hit_curve = hit_inv = skipped = 0
    for _ in range(replications):
        e = (rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0))
        a = m0[0] + lp[0][0] * e[0]
        b = m0[1] + lp[1][0] * e[0] + lp[1][1] * e[1]
        w = [rng.gauss(0.0, 1.0) for _ in range(m)]
        g = [math.fsum(lg[i][k] * w[k] for k in range(i + 1)) for i in range(m)]
        data = [a * xs[i] + b + g[i] + rng.gauss(0.0, sd) for i in range(len(xs))]
        truth = a * xt + b + g[-1]
        post = functional_calibration_posterior(
            xs, data, sd, tau2, ell, prior_mean=m0, prior_covariance=pc
        )
        sdv = math.sqrt(post.variance(xt))
        zv = (truth - post.mean(xt)) / sdv
        zs.append(zv)
        hit_curve += abs(zv) <= crit
        z_new = truth + rng.gauss(0.0, sd0)
        try:
            inv = post.inverse_prediction(z_new, sd0)
        except ValueError:
            skipped += 1
            continue
        hit_inv += abs(inv.x - xt) <= crit * inv.u
    r = replications
    mean_z = math.fsum(zs) / r
    var_z = math.fsum((v - mean_z) ** 2 for v in zs) / (r - 1)
    cc = hit_curve / r
    used = r - skipped
    ci = hit_inv / used if used else math.nan
    return FunctionalPriorStudy(
        replications=r,
        level=lv,
        curve_z_mean=mean_z,
        curve_z_variance=var_z,
        curve_coverage=cc,
        inverse_coverage=ci,
        mcse_curve=math.sqrt(cc * (1.0 - cc) / r),
        mcse_inverse=math.sqrt(ci * (1.0 - ci) / used) if used else math.nan,
        skipped=skipped,
    )

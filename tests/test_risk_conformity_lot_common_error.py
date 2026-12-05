"""Tests for lot risks when the readings of a lot share a common error.

The stored values come from the fixture ``FX-14-GLOBAL-RISK`` of the
measurement roadmap (``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``:
process N(10, 1), tolerance [8, 12], measurement standard uncertainty 0.25,
acceptance [8.5, 11.5]) and are compared within half a unit of the last stored
digit: a single item whose reading error is the sum of a common normal error and an item
normal error with the stored total variance. The lot risks with a common error of
another law have no stored value; each is checked against a formula or an assembly
recomputed here by another route (the existing lot of
``uncertis.engineering.risk.lot_risks_nonnormal`` and the normal lots and pairs of
``uncertis.engineering.risk.lot_global_risks`` and
``uncertis.engineering.risk.pair_global_risks``, an assembly that conditions on the
common error and integrates the existing lot over it, a closed form for a rectangular
item error and a seeded simulation of whole lots within four standard errors), never
used as an expected value.

References:
    [EQ-MEAS-CONF-120], [EQ-MEAS-CONF-121], [EQ-MEAS-CONF-122],
    [REF-JCGM-106-2012].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.engineering.risk import (
    CommonErrorLotRisks,
    MeasurementErrorLaw,
    PairModel,
    lot_risks_common_error,
    lot_risks_nonnormal,
    normal_error,
    pair_global_risks,
    scale_mixture_error,
    student_t_error,
    uniform_error,
)
from uncertis.engineering.risk.conformity.scalar import _legendre_rule
from uncertis.numerics import integrate

_STANDARD = NormalDist()
LIMITS = {"lower": 8.0, "upper": 12.0, "accept_lower": 8.5, "accept_upper": 11.5}


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The decimal as written.

    Returns:
        ``0.5 * 10^-decimals``.

    References:
        [REF-JCGM-106-2012]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def draw(law: MeasurementErrorLaw, rng: random.Random) -> float:
    """Draw one error of a normal, rectangular or Student-t law.

    Args:
        law: The error law.
        rng: Seeded generator.

    Returns:
        A draw with the standard deviation of the law.

    References:
        [EQ-MEAS-CONF-120]. Direct sampling of the model, used only as an
        independent check.

    """
    if law.kind == "normal":
        return rng.gauss(0.0, law.sd)
    if law.kind == "uniform":
        half = law.sd * math.sqrt(3.0)
        return rng.uniform(-half, half)
    nu = float(law.dof or 0.0)
    scale = law.sd * math.sqrt((nu - 2.0) / nu)
    return scale * rng.gauss(0.0, 1.0) / math.sqrt(rng.gammavariate(nu / 2.0, 2.0) / nu)


def simulate(
    items: int,
    rho: float,
    item_law: MeasurementErrorLaw,
    common_law: MeasurementErrorLaw | None,
    draws: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    """Simulate lots and return estimates with their standard errors.

    Args:
        items: Lot size.
        rho: Common correlation of the true values (process N(10, 1)).
        item_law: Law of the independent item errors.
        common_law: Law of the shared error, or ``None``.
        draws: Number of lots.
        seed: Seed of the generator.

    Returns:
        ``(estimate, standard error)`` of ``accept``, ``conform``, ``joint``,
        ``consumer`` and ``producer`` for the limits of ``LIMITS``.

    References:
        [EQ-MEAS-CONF-120]. Direct simulation of the model, used only as an
        independent check.

    """
    rng = random.Random(seed)
    keys = ("accept", "conform", "joint", "consumer", "producer")
    counts = dict.fromkeys(keys, 0)
    for _ in range(draws):
        factor = rng.gauss(0.0, 1.0)
        shared = 0.0 if common_law is None else draw(common_law, rng)
        acc = con = True
        for _ in range(items):
            q = (
                10.0
                + math.sqrt(rho) * factor
                + math.sqrt(1.0 - rho) * rng.gauss(0.0, 1.0)
            )
            y = q + shared + draw(item_law, rng)
            acc = acc and LIMITS["accept_lower"] <= y <= LIMITS["accept_upper"]
            con = con and LIMITS["lower"] <= q <= LIMITS["upper"]
        counts["accept"] += acc
        counts["conform"] += con
        counts["joint"] += acc and con
        counts["consumer"] += acc and not con
        counts["producer"] += con and not acc
    out = {}
    for key, c in counts.items():
        p = c / draws
        out[key] = (p, math.sqrt(p * (1.0 - p) / draws))
    return out


def ramp_mean(c: float, m: float, s: float) -> float:
    """Return ``E[(c - Q)^+]`` for ``Q ~ N(m, s^2)``.

    Args:
        c: Threshold.
        m: Mean.
        s: Standard deviation.

    Returns:
        ``(c - m) Phi(d) + s phi(d)`` with ``d = (c - m) / s``.

    References:
        [EQ-MEAS-CONF-120]. The expected positive part of a normal variable,
        recomputed here.

    """
    d = (c - m) / s
    return (c - m) * _STANDARD.cdf(d) + s * _STANDARD.pdf(d)


def truncated_ramp(c: float, m: float, s: float, lo: float, hi: float) -> float:
    """Return ``E[(c - Q)^+ ; lo <= Q <= hi]`` for ``Q ~ N(m, s^2)``.

    Args:
        c: Threshold.
        m: Mean.
        s: Standard deviation.
        lo: Lower end of the range of ``Q``.
        hi: Upper end of the range of ``Q``.

    Returns:
        ``(c - m) (Phi(d2) - Phi(d1)) + s (phi(d2) - phi(d1))`` with
        ``d1 = (lo - m) / s`` and ``d2 = (min(hi, c) - m) / s``, zero when
        ``c <= lo`` (derived here).

    References:
        [EQ-MEAS-CONF-120].

    """
    top = min(hi, c)
    if top <= lo:
        return 0.0
    d1 = (lo - m) / s
    d2 = (top - m) / s
    return (c - m) * (_STANDARD.cdf(d2) - _STANDARD.cdf(d1)) + s * (
        _STANDARD.pdf(d2) - _STANDARD.pdf(d1)
    )


def rectangular_item(
    m: float, s: float, half: float, shift: float
) -> tuple[float, float]:
    """Return ``(a, b)`` for a rectangular item error by a closed form.

    ``P_w(x) = [R(A_U - x + h) - R(A_U - x - h) - R(A_L - x + h) + R(A_L - x -
    h)] / (2 h)`` with ``R`` the positive part and ``x = q + u``, so the mean of
    ``P_w`` under the normal law of ``q``, over all values or over the
    tolerance interval, is a combination of the expected positive parts of
    ``ramp_mean`` and ``truncated_ramp`` at the thresholds ``A +- h - u``
    (derived here).

    Args:
        m: Mean of the true value given the common factor.
        s: Standard deviation of the true value given the common factor.
        half: Half-width ``h`` of the rectangular item error.
        shift: The common error ``u``.

    Returns:
        ``a`` (accepted) and ``b`` (accepted and conforming) of one item for
        the limits of ``LIMITS``.

    References:
        [EQ-MEAS-CONF-120].

    """
    lo, hi = LIMITS["lower"], LIMITS["upper"]
    a_lo, a_hi = LIMITS["accept_lower"], LIMITS["accept_upper"]
    corners = ((a_hi, 1.0), (a_hi, -1.0), (a_lo, 1.0), (a_lo, -1.0))
    signs = (1.0, -1.0, -1.0, 1.0)
    total = conform = 0.0
    for (edge, side), sign in zip(corners, signs, strict=True):
        threshold = edge - shift + side * half
        total += sign * ramp_mean(threshold, m, s)
        conform += sign * truncated_ramp(threshold, m, s, lo, hi)
    return total / (2.0 * half), conform / (2.0 * half)


def closed_form_lot(
    items: int, rho: float, item_sd: float, common: MeasurementErrorLaw
) -> tuple[float, float]:
    """Return ``(P(accept), P(accept and conform))`` for a rectangular item error.

    For independent items (``rho = 0``) the integral over the common error is
    the adaptive rule of ``uncertis.numerics.integrate`` over the closed-form
    single-item probabilities. For correlated items the common error must be
    rectangular and the integral over it, and over the common factor of the
    process, are fixed Gauss-Legendre rules (16 nodes on 4 panels of width 4
    over the factor; 16 nodes on each panel between the points where a kink of
    the item error reaches a limit over the common error), assemblies that
    share no code with the grids of ``lot_risks_common_error`` (derived here;
    the kink points are only used where the adaptive rule has confirmed that
    this does not matter, at ``rho = 0``).

    Args:
        items: Lot size.
        rho: Common correlation of the true values (process N(10, 1)).
        item_sd: Standard deviation of the rectangular item error.
        common: Law of the common error.

    Returns:
        The two probabilities for the limits of ``LIMITS``.

    References:
        [EQ-MEAS-CONF-120].

    """
    half = item_sd * math.sqrt(3.0)
    s = math.sqrt(1.0 - rho)
    nodes, weights = _legendre_rule(16)
    if rho == 0.0:
        factors = [(0.0, 1.0)]
    else:
        factors = [
            (c, 2.0 * w * _STANDARD.pdf(c))
            for panel in range(4)
            for x, w in zip(nodes, weights, strict=True)
            for c in (-8.0 + 4.0 * panel + 2.0 * (x + 1.0),)
        ]
    reach = common.half_width
    if rho > 0.0:
        assert reach is not None
        points = {-reach, reach}
        for a_edge in (LIMITS["accept_lower"], LIMITS["accept_upper"]):
            for t_edge in (LIMITS["lower"], LIMITS["upper"]):
                for kink in (-half, half):
                    if -reach < a_edge - kink - t_edge < reach:
                        points.add(a_edge - kink - t_edge)
        edges = sorted(points)
    p_acc = p_joint = 0.0
    for c, weight in factors:
        m = 10.0 + math.sqrt(rho) * c
        if rho == 0.0:

            def integrand(u: float, index: int, m: float = m) -> float:
                """Return the common-error density times the ``k``-th power.

                References:
                    [EQ-MEAS-CONF-120].

                """
                return common.pdf(u) * rectangular_item(m, s, half, u)[index] ** items

            lim = math.inf if reach is None else reach
            p_acc += (
                weight
                * integrate(lambda u: integrand(u, 0), -lim, lim, rel_tol=1e-13).value
            )
            p_joint += (
                weight
                * integrate(lambda u: integrand(u, 1), -lim, lim, rel_tol=1e-13).value
            )
        else:
            for left, right in zip(edges[:-1], edges[1:], strict=True):
                for x, w in zip(nodes, weights, strict=True):
                    u = left + 0.5 * (right - left) * (x + 1.0)
                    a_val, b_val = rectangular_item(m, s, half, u)
                    f = weight * 0.5 * (right - left) * w * common.pdf(u)
                    p_acc += f * a_val**items
                    p_joint += f * b_val**items
    return p_acc, p_joint


def item_error_route(
    items: int, rho: float, mean: float, h: float, dof: float, u_sd: float
) -> tuple[float, float, float]:
    """Return three lot probabilities integrating over the item error first.

    Rectangular item error of half-width ``h`` and Student-t common error of
    ``dof`` degrees of freedom and standard deviation ``u_sd``; the process is
    ``N(mean, 1)``, the tolerance [8, 12] and the acceptance [8.4, 11.7]. For
    each ``(c, u)`` the single-item probabilities are integrals over the item
    error ``w`` of normal distribution functions (the opposite order to the
    module, which integrates over the true value): ``a = E_w[Phi((A_U - u - w
    - m) / s) - Phi((A_L - u - w - m) / s)]`` and ``b = E_w[(Phi((min(T_U, A_U
    - u - w) - m) / s) - Phi((max(T_L, A_L - u - w) - m) / s))^+]``. The
    common error is integrated in the angle ``u = scale sqrt(nu) tan(t)``,
    which turns its density into ``cos^(nu - 1)`` times a constant, over panels
    that end at the points where a breakpoint in ``w`` reaches the end of the
    support, and the common factor by 8 panels of 16 nodes; stdlib only
    (derived here).

    Args:
        items: Lot size.
        rho: Common correlation of the true values.
        mean: Process mean.
        h: Half-width of the rectangular item error.
        dof: Degrees of freedom of the common error.
        u_sd: Standard deviation of the common error.

    Returns:
        ``P(accept)``, ``P(conform)`` and ``P(accept and conform)``.

    References:
        [EQ-MEAS-CONF-120], [EQ-MEAS-CONF-121].

    """
    t_lo, t_hi, a_lo, a_hi = 8.0, 12.0, 8.4, 11.7
    s = math.sqrt(1.0 - rho)
    scale = u_sd * math.sqrt((dof - 2.0) / dof)
    nodes, weights = _legendre_rule(16)

    def panels(edges: list[float]) -> list[tuple[float, float]]:
        """Return the nodes and weights of Gauss-Legendre panels.

        References:
            [EQ-MEAS-CONF-120]. No mathematical equation is evaluated.

        """
        out = []
        for left, right in zip(edges[:-1], edges[1:], strict=True):
            for x, w in zip(nodes, weights, strict=True):
                out.append(
                    (left + 0.5 * (right - left) * (x + 1.0), 0.5 * (right - left) * w)
                )
        return out

    cuts = sorted(
        {
            math.atan((a - kink - t) / (scale * math.sqrt(dof)))
            for a in (a_lo, a_hi)
            for t in (t_lo, t_hi)
            for kink in (-h, h)
        }
    )
    half_pi = 0.5 * math.pi
    theta_edges = [-half_pi, *[c for c in cuts if abs(c) < half_pi], half_pi]
    constant = math.gamma(0.5 * (dof + 1.0)) / (
        math.sqrt(math.pi) * math.gamma(0.5 * dof)
    )
    u_nodes = [
        (
            scale * math.sqrt(dof) * math.tan(t),
            w * constant * math.cos(t) ** (dof - 1.0),
        )
        for t, w in panels(theta_edges)
    ]
    c_nodes = [
        (c, w * _STANDARD.pdf(c))
        for panel in range(8)
        for x, w in zip(nodes, weights, strict=True)
        for c in (-8.0 + 2.0 * panel + (x + 1.0),)
    ]
    p_acc = p_conf = p_joint = 0.0
    for c, wc in c_nodes:
        m = mean + math.sqrt(rho) * c
        t_c = _STANDARD.cdf((t_hi - m) / s) - _STANDARD.cdf((t_lo - m) / s)
        p_conf += wc * t_c**items
        for u, wu in u_nodes:
            points = {-h, h}
            for a in (a_lo, a_hi):
                for t in (t_lo, t_hi):
                    if -h < a - u - t < h:
                        points.add(a - u - t)
            a_val = b_val = 0.0
            for w, ww in panels(sorted(points)):
                d_hi = (min(t_hi, a_hi - u - w) - m) / s
                d_lo = (max(t_lo, a_lo - u - w) - m) / s
                a_val += ww * (
                    _STANDARD.cdf((a_hi - u - w - m) / s)
                    - _STANDARD.cdf((a_lo - u - w - m) / s)
                )
                b_val += ww * max(_STANDARD.cdf(d_hi) - _STANDARD.cdf(d_lo), 0.0)
            a_val /= 2.0 * h
            b_val /= 2.0 * h
            p_acc += wc * wu * a_val**items
            p_joint += wc * wu * b_val**items
    return p_acc, p_conf, p_joint


def conditional_assembly(
    items: int,
    rho: float,
    item_sd: float,
    common_sd: float,
    panels: int,
    nodes_per_panel: int,
) -> tuple[float, float]:
    """Return ``(P(accept), P(accept and conform))`` for a normal common error.

    Given the common error ``u`` the lot is the lot of ``lot_risks_nonnormal``
    with the acceptance limits moved by ``-u``, so the probabilities are the
    integral over ``u`` of that lot's probabilities, here by Gauss-Legendre
    panels on ``[0, 7 s_u]`` doubled (the process N(10, 1) and the limits
    ``LIMITS`` are symmetric about 10, so the lot is the same for ``u`` and
    ``-u``; derived here); the inner grids are those of the existing module and
    share no code with ``lot_risks_common_error``.

    Args:
        items: Lot size.
        rho: Common correlation of the true values (process N(10, 1)).
        item_sd: Standard deviation of the normal item error.
        common_sd: Standard deviation of the normal common error.
        panels: Number of panels over the common error.
        nodes_per_panel: Gauss-Legendre nodes per panel.

    Returns:
        The two probabilities for the limits of ``LIMITS``.

    References:
        [EQ-MEAS-CONF-120].

    """
    nodes, weights = _legendre_rule(nodes_per_panel)
    reach = 7.0 * common_sd
    width = reach / panels
    p_acc = p_joint = 0.0
    for panel in range(panels):
        left = panel * width
        for x, w in zip(nodes, weights, strict=True):
            u = left + 0.5 * width * (x + 1.0)
            weight = 2.0 * 0.5 * width * w * NormalDist(0.0, common_sd).pdf(u)
            inner = lot_risks_nonnormal(
                items,
                10.0,
                1.0,
                normal_error(item_sd),
                process_correlation=rho,
                lower=LIMITS["lower"],
                upper=LIMITS["upper"],
                accept_lower=LIMITS["accept_lower"] - u,
                accept_upper=LIMITS["accept_upper"] - u,
            )
            p_acc += weight * inner.probability_accept
            p_joint += weight * inner.accept_and_all_conforming
    return p_acc, p_joint


class StoredAndDegenerate(unittest.TestCase):
    """The stored fixture, a missing common error and a negligible one."""

    def test_fx_14_global_risk_stored_values_with_a_split_error(self) -> None:
        """FX-14-GLOBAL-RISK: one item, error variance 0.0625 split in two parts.

        A common error of standard deviation 0.15 and an item error of 0.2
        add to the stored total 0.25 as variances (0.0225 + 0.04), so the
        stored risks come out; adding the deviations (0.35) would not.
        """
        wide = lot_risks_common_error(
            1,
            10.0,
            1.0,
            normal_error(0.2),
            normal_error(0.15),
            lower=8.0,
            upper=12.0,
        )
        guarded = lot_risks_common_error(
            1, 10.0, 1.0, normal_error(0.2), normal_error(0.15), **LIMITS
        )
        stored = (
            (wide.consumer_risk, "0.008006084834"),
            (wide.producer_risk, "0.01485088421"),
            (wide.conditional_consumer_risk, "0.008448312275"),
            (guarded.consumer_risk, "0.0001946147747"),
            (guarded.producer_risk, "0.1003044463"),
        )
        for value, text in stored:
            with self.subTest(text=text):
                self.assertLessEqual(abs(value - float(text)), half_unit(text))
        self.assertLessEqual(wide.common_tail_mass, 1.0e-13)

    def test_no_common_error_equals_lot_risks_nonnormal(self) -> None:
        """A missing common error: the lot of lot_risks_nonnormal at 1e-10."""
        for law in (normal_error(0.25), student_t_error(0.3, 4.5), uniform_error(0.4)):
            for k, rho in ((3, 0.5), (4, 0.0)):
                ref = lot_risks_nonnormal(
                    k, 10.0, 1.0, law, process_correlation=rho, **LIMITS
                )
                got = lot_risks_common_error(
                    k, 10.0, 1.0, law, None, process_correlation=rho, **LIMITS
                )
                with self.subTest(kind=law.kind, k=k, rho=rho):
                    self.assertEqual(got.common_nodes, 1)
                    self.assertTrue(math.isnan(got.halving_difference))
                    self.assertAlmostEqual(
                        got.consumer_risk, ref.consumer_risk, delta=1e-10
                    )
                    self.assertAlmostEqual(
                        got.producer_risk, ref.producer_risk, delta=1e-10
                    )
                    self.assertAlmostEqual(
                        got.probability_accept, ref.probability_accept, delta=1e-10
                    )
                    self.assertAlmostEqual(
                        got.accept_and_all_conforming,
                        ref.accept_and_all_conforming,
                        delta=1e-10,
                    )


class NormalEquivalent(unittest.TestCase):
    """Normal common and item errors: an exchangeable normal error vector."""

    def test_one_item_is_a_normal_error_of_the_summed_variance(self) -> None:
        """One item: equal to lot_risks_nonnormal with the error sqrt(su^2 + sw^2)."""
        total = math.hypot(0.3, 0.4)
        for rho in (0.5,):
            ref = lot_risks_nonnormal(
                1, 10.0, 1.0, normal_error(total), process_correlation=rho, **LIMITS
            )
            got = lot_risks_common_error(
                1,
                10.0,
                1.0,
                normal_error(0.4),
                normal_error(0.3),
                process_correlation=rho,
                **LIMITS,
            )
            with self.subTest(rho=rho):
                # the common error's mass outside its grid (1e-13) bounds the gap
                for name in (
                    "consumer_risk",
                    "producer_risk",
                    "probability_accept",
                    "accept_and_all_conforming",
                ):
                    self.assertAlmostEqual(
                        getattr(got, name), getattr(ref, name), delta=2.0e-13
                    )

    def test_two_items_equal_the_pair_with_correlated_errors(self) -> None:
        """Two items: equal to pair_global_risks with error correlation su^2 / total."""
        total = math.hypot(0.3, 0.4)
        pair = pair_global_risks(
            PairModel((10.0, 10.0), (1.0, 1.0), 0.5, (total, total), 0.3**2 / total**2),
            order=32,
            **LIMITS,
        )
        got = lot_risks_common_error(
            2,
            10.0,
            1.0,
            normal_error(0.4),
            normal_error(0.3),
            process_correlation=0.5,
            **LIMITS,
        )
        self.assertAlmostEqual(got.consumer_risk, pair.consumer_risk, delta=1e-11)
        self.assertAlmostEqual(got.producer_risk, pair.producer_risk, delta=1e-11)
        self.assertAlmostEqual(
            got.accept_and_all_conforming, pair.accept_and_both_conforming, delta=1e-11
        )

    def test_three_items_equal_the_assembly_conditioned_on_the_common_error(
        self,
    ) -> None:
        """Three items, rho = 0.5: equal to the existing lot integrated over u."""
        p_acc, p_joint = conditional_assembly(3, 0.5, 0.5, 0.5, 2, 12)
        got = lot_risks_common_error(
            3,
            10.0,
            1.0,
            normal_error(0.5),
            normal_error(0.5),
            process_correlation=0.5,
            **LIMITS,
        )
        self.assertAlmostEqual(got.probability_accept, p_acc, delta=1e-9)
        self.assertAlmostEqual(got.accept_and_all_conforming, p_joint, delta=1e-9)
        self.assertAlmostEqual(got.consumer_risk, p_acc - p_joint, delta=1e-9)


class MixtureCommonError(unittest.TestCase):
    """A scale-mixture common error is a mixture of the lots of its components."""

    def test_probabilities_are_linear_in_the_law_of_the_common_error(self) -> None:
        """Mixture (0.7, 0.3): equal to 0.7 and 0.3 of the normal-offset lots, 1e-12."""
        weights, relative = (0.7, 0.3), (1.0, 3.0)
        level = 0.3 / math.sqrt(
            sum(w * r * r for w, r in zip(weights, relative, strict=True))
        )
        item = normal_error(0.3)
        mixed = lot_risks_common_error(
            3,
            10.0,
            1.0,
            item,
            scale_mixture_error(0.3, weights, relative),
            **LIMITS,
        )
        parts = [
            lot_risks_common_error(
                3, 10.0, 1.0, item, normal_error(level * r), **LIMITS
            )
            for r in relative
        ]
        for name in (
            "probability_accept",
            "accept_and_all_conforming",
            "consumer_risk",
            "producer_risk",
        ):
            expected = math.fsum(
                w * getattr(part, name) for w, part in zip(weights, parts, strict=True)
            )
            with self.subTest(name=name):
                self.assertAlmostEqual(getattr(mixed, name), expected, delta=1e-12)


class RectangularClosedForm(unittest.TestCase):
    """A rectangular item error: the ramp closed form and an adaptive rule."""

    def test_independent_items_against_the_closed_form(self) -> None:
        """Independent items: normal, rectangular and Student-t common errors, 1e-10."""
        for common in (
            normal_error(0.3),
            uniform_error(0.4),
            student_t_error(0.25, 3.5),
        ):
            p_acc, p_joint = closed_form_lot(3, 0.0, 0.3, common)
            got = lot_risks_common_error(
                3, 10.0, 1.0, uniform_error(0.3), common, **LIMITS
            )
            with self.subTest(kind=common.kind):
                self.assertAlmostEqual(got.probability_accept, p_acc, delta=1e-10)
                self.assertAlmostEqual(
                    got.accept_and_all_conforming, p_joint, delta=1e-10
                )
                self.assertAlmostEqual(got.consumer_risk, p_acc - p_joint, delta=1e-10)

    def test_correlated_items_against_the_closed_form(self) -> None:
        """Correlated items, k = 3: a rectangular common error, 1e-10."""
        common = uniform_error(0.4)
        p_acc, p_joint = closed_form_lot(3, 0.4, 0.3, common)
        got = lot_risks_common_error(
            3,
            10.0,
            1.0,
            uniform_error(0.3),
            common,
            process_correlation=0.4,
            **LIMITS,
        )
        self.assertAlmostEqual(got.probability_accept, p_acc, delta=1e-10)
        self.assertAlmostEqual(got.accept_and_all_conforming, p_joint, delta=1e-10)

    def test_student_t_common_error_against_the_item_error_route(self) -> None:
        """Rectangular item error, Student-t common error, k = 5, rho = 0.6, 4e-12.

        The reference integrates over the item error in the opposite order to
        the module; the limits are asymmetric about the process mean 10.3, so
        a wrong sign of the common error or of a limit would be caught. The
        window is 4e-12 because the default grid is 1.9e-12 from the reference
        for P(accept) (the halved grid is 3e-14 away but takes 40 s).
        """
        ref = item_error_route(5, 0.6, 10.3, 0.25 * math.sqrt(3.0), 3.0, 0.3)
        got = lot_risks_common_error(
            5,
            10.3,
            1.0,
            uniform_error(0.25),
            student_t_error(0.3, 3.0),
            process_correlation=0.6,
            lower=8.0,
            upper=12.0,
            accept_lower=8.4,
            accept_upper=11.7,
        )
        self.assertAlmostEqual(got.probability_accept, ref[0], delta=4e-12)
        self.assertAlmostEqual(got.probability_all_conforming, ref[1], delta=4e-12)
        self.assertAlmostEqual(got.accept_and_all_conforming, ref[2], delta=4e-12)

    def test_common_error_matters_a_lot_for_the_lot(self) -> None:
        """A shared error is not an independent one: the closed forms differ by 1e-2."""
        shared, _ = closed_form_lot(3, 0.0, 0.3, normal_error(0.4))
        independent = lot_risks_nonnormal(
            3, 10.0, 1.0, uniform_error(0.3), **LIMITS
        ).probability_accept
        self.assertGreater(abs(shared - independent), 1.0e-2)


class Simulation(unittest.TestCase):
    """Seeded simulation of whole lots with a rectangular offset."""

    def test_rectangular_common_error_with_student_t_item_errors(self) -> None:
        """Three items, 30,000 lots: five probabilities within 4 standard errors.

        The same simulation rejects the lot of independent errors with the same
        total variance (P(accept) more than 4 standard errors away), so the
        window is able to fail.
        """
        item = student_t_error(0.3, 4.0)
        common = uniform_error(0.5)
        got = lot_risks_common_error(
            3, 10.0, 1.0, item, common, process_correlation=0.4, order=4, **LIMITS
        )
        sim = simulate(3, 0.4, item, common, 30_000, 20261203)
        values = {
            "accept": got.probability_accept,
            "conform": got.probability_all_conforming,
            "joint": got.accept_and_all_conforming,
            "consumer": got.consumer_risk,
            "producer": got.producer_risk,
        }
        for key, value in values.items():
            estimate, se = sim[key]
            with self.subTest(key=key):
                self.assertLess(abs(value - estimate), 4.0 * se)
        total = student_t_error(math.hypot(0.3, 0.5), 4.0)
        independent = lot_risks_nonnormal(
            3, 10.0, 1.0, total, process_correlation=0.4, **LIMITS
        )
        estimate, se = sim["accept"]
        self.assertGreater(abs(independent.probability_accept - estimate), 4.0 * se)


class Quadrature(unittest.TestCase):
    """The reported discretisation error and the truncation of the common error."""

    def test_halving_the_panel_width_changes_nothing_visible(self) -> None:
        """Halved panels: the five probabilities move by at most 1e-11."""
        cases = ((normal_error(0.3), uniform_error(0.4), 0.5),)
        for item, common, rho in cases:
            got = lot_risks_common_error(
                3,
                10.0,
                1.0,
                item,
                common,
                process_correlation=rho,
                halving=True,
                **LIMITS,
            )
            with self.subTest(item=item.kind, common=common.kind):
                self.assertLess(got.halving_difference, 1.0e-11)

    def test_a_coarse_grid_is_detected_by_the_halving_difference(self) -> None:
        """Order 3 on the same problem: the reported difference exceeds 1e-8."""
        coarse = lot_risks_common_error(
            3,
            10.0,
            1.0,
            normal_error(0.3),
            uniform_error(0.4),
            process_correlation=0.5,
            order=3,
            halving=True,
            **LIMITS,
        )
        fine = lot_risks_common_error(
            3,
            10.0,
            1.0,
            normal_error(0.3),
            uniform_error(0.4),
            process_correlation=0.5,
            **LIMITS,
        )
        self.assertGreater(coarse.halving_difference, 1.0e-8)
        # the returned (halved) coarse grid is within 10 reported differences of the
        # default grid
        self.assertLess(
            abs(coarse.consumer_risk - fine.consumer_risk),
            10.0 * coarse.halving_difference,
        )

    def test_heavy_tailed_common_error_reports_its_left_out_mass(self) -> None:
        """Student-t common error with 3.5 degrees of freedom: tail mass 1e-13."""
        got = lot_risks_common_error(
            3,
            10.0,
            1.0,
            normal_error(0.3),
            student_t_error(0.25, 3.5),
            process_correlation=0.3,
            order=6,
            **LIMITS,
        )
        self.assertLessEqual(got.common_tail_mass, 1.0e-13)
        self.assertGreater(got.common_tail_mass, 0.0)
        self.assertGreater(got.common_nodes, 100)
        self.assertIsInstance(got, CommonErrorLotRisks)

    def test_tail_mass_is_not_the_quadrature_error_of_a_heavy_tail(self) -> None:
        """Student-t common error, 2.5 degrees of freedom, order 6: error 3e-7.

        The mass left out is 1e-13, yet the grid differs from the halved grid by
        more than 1e-9 (3.2e-7 is measured, from the panels of the geometric
        tail, which have a lower order), and the halving difference is at least
        the actual difference, so it covers the error. A test that only checked
        the tail mass would not see it. At the default order the same effect is
        about 1e-10 (measured with a correlated process, not asserted here for
        its running time).
        """
        args = (3, 10.0, 1.0, normal_error(0.3), student_t_error(0.5, 2.5))
        coarse = lot_risks_common_error(*args, order=6, **LIMITS)
        fine = lot_risks_common_error(*args, order=6, halving=True, **LIMITS)
        names = (
            "probability_accept",
            "accept_and_all_conforming",
            "probability_all_conforming",
            "consumer_risk",
            "producer_risk",
        )
        actual = max(abs(getattr(coarse, n) - getattr(fine, n)) for n in names)
        self.assertLessEqual(coarse.common_tail_mass, 1.0e-13)
        self.assertGreater(actual, 1.0e-9)
        self.assertLess(actual, 1.0e-5)
        self.assertLessEqual(actual, fine.halving_difference + 1.0e-15)

    def test_one_sided_limits(self) -> None:
        """An upper limit only: the quoted values and the ordering."""
        got = lot_risks_common_error(
            3,
            10.0,
            1.0,
            normal_error(0.4),
            student_t_error(0.3, 3.5),
            process_correlation=0.3,
            upper=11.5,
            accept_upper=11.0,
            order=6,
        )
        self.assertAlmostEqual(got.probability_accept, 0.5977705936048104, delta=1e-12)
        self.assertAlmostEqual(
            got.probability_all_conforming, 0.830489482063782, delta=1e-12
        )
        self.assertAlmostEqual(
            got.accept_and_all_conforming, 0.5911383593998394, delta=1e-12
        )
        self.assertTrue(0.0 < got.probability_accept < 1.0)
        self.assertLessEqual(got.accept_and_all_conforming, got.probability_accept)
        self.assertLessEqual(
            got.accept_and_all_conforming, got.probability_all_conforming
        )
        self.assertGreater(got.consumer_risk, 0.0)
        self.assertGreater(got.producer_risk, 0.0)


class Validation(unittest.TestCase):
    """Argument checks."""

    def test_bad_arguments_raise(self) -> None:
        """Out-of-range sizes, laws and limits raise ValueError."""
        base = {
            "items": 3,
            "process_mean": 10.0,
            "process_sd": 1.0,
            "item_error": normal_error(0.3),
            **LIMITS,
        }
        for change in (
            {"items": 0},
            {"items": True},
            {"process_sd": 0.0},
            {"process_correlation": 1.0},
            {"process_correlation": -0.1},
            {"order": 1},
            {"item_error": 0.3},
            {"common_error": 0.3},
            {"lower": None, "upper": None},
            {"lower": 12.0, "upper": 8.0},
            {"accept_lower": 12.0},
            {"max_nodes": 10},
            {"accept_lower": float("nan")},
            {"accept_upper": float("nan")},
        ):
            args = dict(base)
            args.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                lot_risks_common_error(**args)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()

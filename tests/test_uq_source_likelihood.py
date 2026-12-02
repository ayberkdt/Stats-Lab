"""Tests for the source-graph likelihood, the transformation registry and records.

No roadmap fixture states a number for these objects; every expected value
is recomputed here from a definition by a route that does not share code with
the implementation: a covariance assembled entry by entry from the scoped
sources, a dense Gauss-Jordan elimination for the multivariate normal
density, central differences for every derivative, and seeded simulation
within a few standard errors for the score. Analytic values are compared at
relative 1e-12.

References:
    [REF-JCGM-100-2008], [REF-KAIPIO-SOMERSALO-2007], [REF-JCGM-102-2011].

"""

from __future__ import annotations

import copy
import json
import math
import unittest

from probstat.uq import (
    MeasurementSource,
    SourceGraph,
    SourceGraphRecord,
    SourceLaw,
    SourceLikelihood,
    SourceObservation,
    SourceScope,
    Transformation,
    TransformationRegistry,
    default_transformations,
)

TIMES = (0.5, 1.0, 1.5, 2.0)


def make_graph() -> SourceGraph:
    """Return a graph with two references, two runs and repeatability.

    Returns:
        Four observations: references R1 (obs 1-3) and R2 (obs 3-4) with
        different sensitivities, runs A (obs 1-2) and B (obs 3-4), and one
        independent repeatability source per observation.

    References:
        [REF-JCGM-100-2008]. No mathematical equation is evaluated.

    """
    sources = [
        MeasurementSource(
            "ref", 0.3, scope=SourceScope.REFERENCE, unit="K", degrees_of_freedom=7.0
        ),
        MeasurementSource("run", 0.2, scope=SourceScope.RUN),
        MeasurementSource("rep", 0.1, scope=SourceScope.OBSERVATION),
        MeasurementSource("camp", 0.05, scope=SourceScope.CAMPAIGN),
    ]
    obs = [
        SourceObservation(
            "y1",
            {"ref": 1.0, "run": 1.0, "rep": 1.0, "camp": 1.0},
            {"reference": "R1", "run": "A"},
        ),
        SourceObservation(
            "y2",
            {"ref": 1.0, "run": 1.0, "rep": 1.0, "camp": 1.0},
            {"reference": "R1", "run": "A"},
        ),
        SourceObservation(
            "y3",
            {"ref": 0.5, "run": 1.0, "rep": 1.0, "camp": 1.0},
            {"reference": "R1", "run": "B"},
        ),
        SourceObservation(
            "y4",
            {"ref": 2.0, "run": 1.0, "rep": 1.0, "camp": 1.0},
            {"reference": "R2", "run": "B"},
        ),
    ]
    return SourceGraph(sources, obs)


def hand_covariance() -> list[list[float]]:
    """Return the covariance of :func:`make_graph` entry by entry.

    Entry ``(i, j)`` adds, for every source, ``c_i c_j u^2`` when the two
    observations share the latent instance (same key for the scope), and for
    ``i == j`` the repeatability term; the campaign source is shared by all.

    Returns:
        The 4 by 4 covariance.

    References:
        [EQ-MEAS-SRC-001]. Recomputed from the definition.

    """
    ref_key = ["R1", "R1", "R1", "R2"]
    run_key = ["A", "A", "B", "B"]
    c_ref = [1.0, 1.0, 0.5, 2.0]
    u_ref, u_run, u_rep, u_camp = 0.3, 0.2, 0.1, 0.05
    out = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            v = u_camp**2
            if ref_key[i] == ref_key[j]:
                v += c_ref[i] * c_ref[j] * u_ref**2
            if run_key[i] == run_key[j]:
                v += u_run**2
            if i == j:
                v += u_rep**2
            out[i][j] = v
    return out


def dense_solve_det(a: list[list[float]], b: list[float]) -> tuple[list[float], float]:
    """Solve ``a x = b`` and return ``ln |det a|`` by Gauss-Jordan elimination.

    Args:
        a: Square matrix.
        b: Right-hand side.

    Returns:
        The solution and the log of the absolute determinant.

    References:
        [REF-KAIPIO-SOMERSALO-2007]. Textbook elimination, independent of
        the library factorisation.

    """
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    logdet = 0.0
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        p = m[col][col]
        logdet += math.log(abs(p))
        m[col] = [v / p for v in m[col]]
        for r in range(n):
            if r != col:
                f = m[r][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    return [m[i][n] for i in range(n)], logdet


def dense_mvn_logpdf(
    y: list[float], mean: list[float], cov: list[list[float]]
) -> float:
    """Return the log-density of ``N(mean, cov)`` at ``y``.

    Args:
        y: Point.
        mean: Mean.
        cov: Covariance.

    Returns:
        ``-n/2 ln 2 pi - 1/2 ln det cov - 1/2 r' cov^-1 r``.

    References:
        [REF-KAIPIO-SOMERSALO-2007]. Textbook density.

    """
    r = [a - b for a, b in zip(y, mean, strict=True)]
    x, logdet = dense_solve_det(cov, r)
    quad = sum(a * b for a, b in zip(r, x, strict=True))
    return -0.5 * (len(y) * math.log(2.0 * math.pi) + logdet + quad)


def exp_model() -> Transformation:
    """Return the mean model ``m_i = a exp(-k t_i)`` with its Jacobian.

    Returns:
        A two-parameter, four-output transformation.

    References:
        [REF-JCGM-102-2011]. Derivatives by calculus.

    """

    def fn(theta: tuple[float, ...]) -> tuple[float, ...]:
        """Evaluate the model.

        Args:
            theta: ``(a, k)``.

        Returns:
            The four means.

        References:
            [REF-JCGM-102-2011]. No mathematical equation is evaluated.

        """
        a, k = theta
        return tuple(a * math.exp(-k * t) for t in TIMES)

    def jac(theta: tuple[float, ...]) -> tuple[tuple[float, ...], ...]:
        """Evaluate the Jacobian.

        Args:
            theta: ``(a, k)``.

        Returns:
            Rows ``(exp(-k t), -a t exp(-k t))``.

        References:
            [REF-JCGM-102-2011]. No mathematical equation is evaluated.

        """
        a, k = theta
        return tuple((math.exp(-k * t), -a * t * math.exp(-k * t)) for t in TIMES)

    return Transformation("exp_decay", 1, fn, jac, input_dim=2, output_dim=4)


def central(f, x: list[float], step: float = 1e-6) -> list[list[float]]:
    """Return the central-difference Jacobian of ``f`` at ``x``.

    Args:
        f: Map from a list to a sequence of floats.
        x: Point.
        step: Relative step.

    Returns:
        Rows are outputs.

    References:
        [REF-JCGM-102-2011]. Numerical differentiation, independent of the
        analytic Jacobians.

    """
    cols = []
    for j in range(len(x)):
        h = step * max(1.0, abs(x[j]))
        up, dn = list(x), list(x)
        up[j] += h
        dn[j] -= h
        fu, fd = f(up), f(dn)
        cols.append([(a - b) / (2.0 * h) for a, b in zip(fu, fd, strict=True)])
    return [list(r) for r in zip(*cols, strict=True)]


class SourceLikelihoodTests(unittest.TestCase):
    """Gaussian likelihood of a source graph."""

    def setUp(self) -> None:
        """Build the graph, the model and a data vector.

        References:
            [EQ-MEAS-SRC-012]. No mathematical equation is evaluated.

        """
        self.graph = make_graph()
        self.model = exp_model()
        self.like = SourceLikelihood(self.graph, self.model)
        self.theta = [2.0, 0.7]
        self.data = [1.31, 0.92, 0.66, 0.41]

    def test_covariance_matches_hand_assembly(self) -> None:
        """The graph covariance is the entry-by-entry assembly (precondition)."""
        hand = hand_covariance()
        sigma = self.like.noise_matrix()
        for i in range(4):
            for j in range(4):
                self.assertAlmostEqual(sigma[i][j], hand[i][j], delta=1e-15)

    def test_log_likelihood_equals_dense_mvn(self) -> None:
        """Log-likelihood equals a dense normal density at relative 1e-12."""
        mean = list(self.model(self.theta))
        want = dense_mvn_logpdf(self.data, mean, hand_covariance())
        got = self.like.log_likelihood(self.theta, self.data)
        self.assertLess(abs(got - want), 1e-12 * abs(want))

    def test_log_det_equals_dense(self) -> None:
        """``ln det Sigma`` equals the elimination value at relative 1e-12."""
        _, logdet = dense_solve_det(hand_covariance(), [0.0] * 4)
        got = self.like.log_det_covariance()
        self.assertLess(abs(got - logdet), 1e-12 * abs(logdet))

    def test_shared_reference_matters(self) -> None:
        """Dropping the correlation changes the density (shared source kept)."""
        cov = hand_covariance()
        diag = [[cov[i][j] if i == j else 0.0 for j in range(4)] for i in range(4)]
        mean = list(self.model(self.theta))
        full = dense_mvn_logpdf(self.data, mean, cov)
        indep = dense_mvn_logpdf(self.data, mean, diag)
        self.assertGreater(abs(full - indep), 0.1)
        self.assertIsNone(self.like.noise_variances())

    def test_gradient_equals_central_differences(self) -> None:
        """The gradient equals central differences of the log-likelihood."""
        grad = self.like.gradient(self.theta, self.data)
        fd = central(lambda t: [self.like.log_likelihood(t, self.data)], self.theta)[0]
        for g, f in zip(grad, fd, strict=True):
            self.assertLess(abs(g - f), 1e-6 * max(1.0, abs(f)))

    def test_gradient_with_data_transformation(self) -> None:
        """The gradient is unchanged by the data log-Jacobian term."""
        reg = default_transformations()
        like = SourceLikelihood(
            self.graph, self.model, data_transformation=reg.get("log@1")
        )
        grad = like.gradient(self.theta, self.data)
        fd = central(lambda t: [like.log_likelihood(t, self.data)], self.theta)[0]
        for g, f in zip(grad, fd, strict=True):
            self.assertLess(abs(g - f), 1e-6 * max(1.0, abs(f)))

    def test_information_equals_dense_and_negative_hessian(self) -> None:
        """``J' Sigma^-1 J`` equals a dense product and the linear-model Hessian."""
        jac = [list(r) for r in self.model.jacobian_at(self.theta)]
        cov = hand_covariance()
        cols = [[row[j] for row in jac] for j in range(2)]
        solved = [dense_solve_det(cov, c)[0] for c in cols]
        info = self.like.information(self.theta)
        for i in range(2):
            for j in range(2):
                want = sum(a * b for a, b in zip(cols[i], solved[j], strict=True))
                self.assertLess(abs(info[i][j] - want), 1e-12 * abs(want))
        # For a mean linear in theta the Hessian is exactly -J' Sigma^-1 J.
        lin = Transformation(
            "lin",
            1,
            lambda t: tuple(t[0] + t[1] * x for x in TIMES),
            lambda t: tuple((1.0, x) for x in TIMES),
            input_dim=2,
            output_dim=4,
        )
        like = SourceLikelihood(self.graph, lin)
        hess = central(lambda t: like.gradient(t, self.data), [0.3, 0.8], 1e-4)
        info_lin = like.information([0.3, 0.8])
        for i in range(2):
            for j in range(2):
                self.assertLess(abs(-hess[i][j] - info_lin[i][j]), 1e-7)

    def test_data_transformation_adds_log_jacobian(self) -> None:
        """Lognormal density: dense normal density of ``log y`` minus ``sum ln y``."""
        reg = default_transformations()
        like = SourceLikelihood(
            self.graph, self.model, data_transformation=reg.get("log@1")
        )
        mean = list(self.model(self.theta))
        z = [math.log(v) for v in self.data]
        want = dense_mvn_logpdf(z, mean, hand_covariance()) - sum(z)
        got = like.log_likelihood(self.theta, self.data)
        self.assertLess(abs(got - want), 1e-12 * abs(want))

    def test_polar_data_transformation_log_determinant(self) -> None:
        """A non-diagonal change of variables adds ``ln r`` (determinant ``r``)."""
        reg = default_transformations()
        g = SourceGraph(
            [MeasurementSource("e", 0.1, scope=SourceScope.OBSERVATION)],
            [
                SourceObservation("x", {"e": 1.0}),
                SourceObservation("y", {"e": 1.0}),
            ],
        )
        ident = Transformation(
            "mean2", 1, lambda t: (t[0], t[1]), lambda t: ((1.0, 0.0), (0.0, 1.0))
        )
        like = SourceLikelihood(
            g, ident, data_transformation=reg.get("polar_to_cartesian@1")
        )
        r, a = 2.0, 0.4
        z = [r * math.cos(a), r * math.sin(a)]
        cov = [[0.01, 0.0], [0.0, 0.01]]
        want = dense_mvn_logpdf(z, [1.0, 1.0], cov) + math.log(r)
        got = like.log_likelihood([1.0, 1.0], [r, a])
        self.assertLess(abs(got - want), 1e-12 * abs(want))

    def test_score_mean_and_information_by_simulation(self) -> None:
        """Seeded simulation: the score has mean 0 and covariance the information."""
        draws = self.graph.sample(6000, 20261203)
        mean = self.model(self.theta)
        scores = []
        for e in draws:
            y = [m + v for m, v in zip(mean, e, strict=True)]
            scores.append(self.like.gradient(self.theta, y))
        n = len(scores)
        info = self.like.information(self.theta)
        for j in range(2):
            col = [s[j] for s in scores]
            mu = sum(col) / n
            var = sum((c - mu) ** 2 for c in col) / (n - 1)
            self.assertLess(abs(mu), 4.0 * math.sqrt(info[j][j] / n))
            self.assertLess(
                abs(var - info[j][j]), 4.0 * math.sqrt(2.0 / n) * info[j][j]
            )

    def test_refusals(self) -> None:
        """Singular covariance, rectangular law and bad dimensions are refused."""
        shared_only = SourceGraph(
            [MeasurementSource("ref", 0.3, scope=SourceScope.REFERENCE)],
            [
                SourceObservation("a", {"ref": 1.0}, {"reference": "R"}),
                SourceObservation("b", {"ref": 1.0}, {"reference": "R"}),
            ],
        )
        ident = Transformation(
            "mean2",
            1,
            lambda t: (t[0], t[1]),
            lambda t: ((1.0, 0.0), (0.0, 1.0)),
            input_dim=2,
            output_dim=2,
        )
        with self.assertRaisesRegex(ValueError, "singular"):
            SourceLikelihood(shared_only, ident)
        rect = SourceGraph(
            [
                MeasurementSource(
                    "e", 0.1, scope=SourceScope.OBSERVATION, law=SourceLaw.RECTANGULAR
                )
            ],
            [SourceObservation("a", {"e": 1.0})],
        )
        one = Transformation(
            "one",
            1,
            lambda t: (t[0],),
            lambda t: ((1.0,),),
            input_dim=1,
            output_dim=1,
        )
        with self.assertRaisesRegex(ValueError, "not normal"):
            SourceLikelihood(rect, one)
        accepted = SourceLikelihood(rect, one, allow_non_normal=True)
        want = dense_mvn_logpdf([1.2], [1.0], [[0.01]])
        self.assertLess(abs(accepted.log_likelihood([1.0], [1.2]) - want), 1e-12)
        with self.assertRaisesRegex(ValueError, "for 4 observations"):
            SourceLikelihood(self.graph, ident)
        with self.assertRaisesRegex(ValueError, "data needs 4"):
            self.like.log_likelihood(self.theta, [1.0, 2.0])


class TransformationRegistryTests(unittest.TestCase):
    """Registry of named, versioned transformations."""

    def test_builtin_jacobians_equal_central_differences(self) -> None:
        """Every built-in Jacobian equals central differences at relative 1e-7."""
        reg = default_transformations()
        points = {
            "identity@1": [0.3, -1.2, 4.0],
            "log@1": [0.3, 1.2, 4.0],
            "exp@1": [0.3, -1.2, 2.0],
            "sqrt@1": [0.3, 1.2, 4.0],
            "reciprocal@1": [0.3, -1.2, 4.0],
            "logit@1": [0.2, 0.5, 0.9],
            "decibel_power@1": [0.3, 1.2, 40.0],
            "polar_to_cartesian@1": [1.7, 0.6],
        }
        self.assertEqual(set(points), set(reg.identifiers()))
        for key, x in points.items():
            t = reg.get(key)
            fd = central(lambda v, t=t: t(v), x)
            an = t.jacobian_at(x)
            for i, row in enumerate(fd):
                for j, v in enumerate(row):
                    self.assertLess(
                        abs(an[i][j] - v), 1e-7 * max(1.0, abs(v)), (key, i, j)
                    )

    def test_builtin_values(self) -> None:
        """Values equal the defining formulas at relative 1e-12."""
        reg = default_transformations()
        self.assertEqual(reg.get("log@1")((math.e,)), (1.0,))
        want = 10.0 * math.log10(3.0)
        self.assertLess(abs(reg.get("decibel_power@1")((3.0,))[0] - want), 1e-12 * want)
        x, y = reg.get("polar_to_cartesian@1")((2.0, 0.5))
        self.assertLess(abs(x - 2.0 * math.cos(0.5)), 1e-12)
        self.assertLess(abs(y - 2.0 * math.sin(0.5)), 1e-12)
        jac = reg.get("polar_to_cartesian@1").jacobian_at((2.0, 0.5))
        det = jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]
        self.assertLess(abs(det - 2.0), 1e-12 * 2.0)

    def test_duplicate_and_unknown_are_refused(self) -> None:
        """A duplicate identifier and an unknown one raise; a new version is fine."""
        reg = default_transformations()
        dup = Transformation("log", 1, lambda x: tuple(x), lambda x: ((1.0,),))
        with self.assertRaisesRegex(ValueError, "already registered"):
            reg.register(dup)
        with self.assertRaisesRegex(ValueError, "unknown transformation identifier"):
            reg.get("cube@1")
        with self.assertRaisesRegex(ValueError, "unknown transformation identifier"):
            reg.get("log@2")
        with self.assertRaisesRegex(ValueError, "unknown transformation name"):
            reg.latest("cube")
        reg.register(Transformation("log", 2, lambda x: tuple(x), lambda x: ((1.0,),)))
        self.assertEqual(reg.latest("log").identifier, "log@2")
        self.assertIn("log@2", reg)
        self.assertNotIn("log@3", reg)
        with self.assertRaises(ValueError):
            Transformation("Bad Name", 1, lambda x: x, lambda x: x)
        with self.assertRaises(ValueError):
            Transformation("ok", 0, lambda x: x, lambda x: x)

    def test_domain_and_shape_refusals(self) -> None:
        """Out-of-domain inputs and wrong lengths are refused."""
        reg = default_transformations()
        for key, bad in (("log@1", [0.0]), ("sqrt@1", [-1.0]), ("logit@1", [1.0])):
            with self.assertRaises(ValueError):
                reg.get(key)(bad)
        with self.assertRaisesRegex(ValueError, "needs 2 inputs"):
            reg.get("polar_to_cartesian@1")((1.0,))
        with self.assertRaises(ValueError):
            reg.get("reciprocal@1")((0.0,))

    def test_fingerprint_changes_with_catalogue(self) -> None:
        """The fingerprint is stable and changes when the catalogue changes."""
        a, b = default_transformations(), default_transformations()
        self.assertEqual(a.fingerprint(), b.fingerprint())
        b.register(Transformation("log", 2, lambda x: tuple(x), lambda x: ((1.0,),)))
        self.assertNotEqual(a.fingerprint(), b.fingerprint())
        self.assertIsInstance(TransformationRegistry().catalogue(), list)
        self.assertEqual(len(a), 8)


class SourceGraphRecordTests(unittest.TestCase):
    """Versioned, hashed records of a source graph."""

    def setUp(self) -> None:
        """Build the graph and its record.

        References:
            [EQ-MEAS-SRC-014]. No mathematical equation is evaluated.

        """
        self.graph = make_graph()
        self.record = SourceGraphRecord.from_graph(self.graph)

    def test_round_trip_is_exact(self) -> None:
        """Dictionary and JSON round trips rebuild an equal graph exactly."""
        via_dict = SourceGraphRecord.from_dict(copy.deepcopy(self.record.to_dict()))
        via_json = SourceGraphRecord.from_json(self.record.canonical_json())
        for rec in (via_dict, via_json):
            self.assertEqual(rec.graph_digest, self.record.graph_digest)
            graph = rec.to_graph()
            self.assertEqual(graph.to_dict(), self.graph.to_dict())
            self.assertEqual(graph.covariance(), self.graph.covariance())
            self.assertEqual(graph.content_hash(), self.graph.content_hash())
        text = self.record.canonical_json()
        self.assertEqual(json.loads(text), self.record.to_dict())
        # infinite degrees of freedom survive as null and come back as inf
        inf_graph = self.record.to_graph()
        dofs = [s.degrees_of_freedom for s in inf_graph.sources]
        self.assertEqual(dofs, [7.0, math.inf, math.inf, math.inf])

    def test_hash_changes_when_any_node_changes(self) -> None:
        """Changing any one node changes the graph digest and that node's only."""
        base = self.record.to_dict()
        nodes = [("sources", i) for i in range(len(base["sources"]))] + [
            ("observations", i) for i in range(len(base["observations"]))
        ]
        digests = {self.record.graph_digest}
        for kind, i in nodes:
            doc = copy.deepcopy(base)
            node = doc[kind][i]
            if kind == "sources":
                node["standard_uncertainty"] = node["standard_uncertainty"] * 1.5
            else:
                key = sorted(node["sensitivities"])[0]
                node["sensitivities"][key] += 0.25
            changed = SourceGraphRecord._with_digests(
                tuple(doc["sources"]), tuple(doc["observations"])
            )
            self.assertNotIn(changed.graph_digest, digests, (kind, i))
            digests.add(changed.graph_digest)
            differing = [
                k
                for k in changed.node_digests
                if changed.node_digests[k] != self.record.node_digests[k]
            ]
            self.assertEqual(len(differing), 1, (kind, i))
        # a scope key, the observation order and a renamed identifier also count
        doc = copy.deepcopy(base)
        doc["observations"][3]["scope_keys"]["run"] = "C"
        keyed = SourceGraphRecord._with_digests(
            tuple(doc["sources"]), tuple(doc["observations"])
        )
        swapped = SourceGraphRecord._with_digests(
            tuple(base["sources"]),
            (base["observations"][1], base["observations"][0])
            + tuple(base["observations"][2:]),
        )
        for rec in (keyed, swapped):
            self.assertNotIn(rec.graph_digest, digests)
            digests.add(rec.graph_digest)
        self.assertEqual(len(digests), 1 + len(nodes) + 2)

    def test_tampering_and_unknown_documents_are_refused(self) -> None:
        """A stale digest, version, kind or field is refused, not migrated."""
        base = self.record.to_dict()
        doc = copy.deepcopy(base)
        doc["sources"][0]["standard_uncertainty"] = 0.31
        with self.assertRaisesRegex(ValueError, "node digests do not match"):
            SourceGraphRecord.from_dict(doc)
        doc = copy.deepcopy(base)
        doc["graph_digest"] = "sha256:" + "0" * 64
        with self.assertRaisesRegex(ValueError, "graph digest"):
            SourceGraphRecord.from_dict(doc)
        doc = copy.deepcopy(base)
        doc["schema_version"] = 99
        with self.assertRaisesRegex(ValueError, "schema version"):
            SourceGraphRecord.from_dict(doc)
        doc = copy.deepcopy(base)
        doc["kind"] = "Other"
        with self.assertRaisesRegex(ValueError, "not a SourceGraphRecord"):
            SourceGraphRecord.from_dict(doc)
        doc = copy.deepcopy(base)
        doc["extra"] = 1
        with self.assertRaisesRegex(ValueError, "unknown record fields"):
            SourceGraphRecord.from_dict(doc)
        doc = copy.deepcopy(base)
        del doc["node_digests"]
        with self.assertRaisesRegex(ValueError, "missing record fields"):
            SourceGraphRecord.from_dict(doc)
        with self.assertRaises(ValueError):
            SourceGraphRecord.from_json("[1, 2]")


if __name__ == "__main__":
    unittest.main()

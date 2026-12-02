"""Tests for the Bayesian and design-search stages of the campaign.

No roadmap fixture states a number for these two stages, so every expected
value is an analytic closed form recomputed in the test with plain 2 by 2
algebra, independently of ``inference`` and ``design``: the conjugate
posterior [EQ-WF-CAMPAIGN-001], the information gain and the goal variance of
one more run [EQ-WF-CAMPAIGN-002], and the recomputation on resume
[EQ-WF-CAMPAIGN-003]. The data are the small deterministic line of
``test_workflow_campaign`` (invented numbers).

References:
    [EQ-WF-CAMPAIGN-001], [EQ-WF-CAMPAIGN-002], [EQ-WF-CAMPAIGN-003],
    [REF-GELMAN-ETAL-2013].

"""

from __future__ import annotations

import json
import math
import unittest

from test_workflow_campaign import drive, fresh

from probstat.workflow import (
    CampaignBudgetError,
    CampaignInputError,
    CampaignIntegrityError,
    CampaignState,
    CampaignTransitionError,
    ExperimentCampaign,
)

S = CampaignState
REL = 1e-12
PRIOR = {
    "prior_mean": (0.5, 1.5),
    "prior_scale": ((4.0, 0.5), (0.5, 2.0)),
    "prior_shape": 3.0,
    "prior_rate": 0.4,
}


def calibration_data(campaign: ExperimentCampaign) -> tuple[list[float], list[float]]:
    """Return the usable calibration records as ``(x, z)`` lists.

    Args:
        campaign: A campaign with ingested data.

    Returns:
        References and indications, in ingestion order.

    References:
        [EQ-WF-CAMPAIGN-001]. No equation is evaluated.

    """
    rows = [
        o
        for o in campaign.observations
        if o.record.is_complete and campaign.run_role(o.record.run_id) == "calibration"
    ]
    return (
        [o.record.reference for o in rows],
        [float(o.record.indication) for o in rows if o.record.indication is not None],
    )


def inv2(m: list[list[float]]) -> list[list[float]]:
    """Return the inverse of a 2 by 2 matrix.

    References:
        [EQ-WF-CAMPAIGN-001]. Adjugate formula of a 2 by 2 matrix.

    """
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    return [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]]


def mv2(m: list[list[float]], v: list[float]) -> list[float]:
    """Return the product of a 2 by 2 matrix and a vector.

    References:
        [EQ-WF-CAMPAIGN-001]. Matrix-vector product.

    """
    return [m[0][0] * v[0] + m[0][1] * v[1], m[1][0] * v[0] + m[1][1] * v[1]]


def closed_form(
    xs: list[float],
    zs: list[float],
    mean: tuple[float, float],
    scale: tuple[tuple[float, float], tuple[float, float]],
    shape: float,
    rate: float,
) -> dict[str, object]:
    """Return the normal-inverse-gamma posterior of ``z = b + a x`` in closed form.

    Args:
        xs: References.
        zs: Indications.
        mean: Prior mean (intercept, slope).
        scale: Prior scale matrix ``V_0``.
        shape: Prior shape.
        rate: Prior rate.

    Returns:
        ``V_n``, ``m_n``, ``a_n``, ``b_n`` and the covariance.

    References:
        [EQ-WF-CAMPAIGN-001], [EQ-BAYES-NIG-001].

    """
    p0 = inv2([list(r) for r in scale])
    n = len(xs)
    gram = [
        [float(n), math.fsum(xs)],
        [math.fsum(xs), math.fsum(x * x for x in xs)],
    ]
    xz = [math.fsum(zs), math.fsum(x * z for x, z in zip(xs, zs, strict=True))]
    precision = [[p0[i][j] + gram[i][j] for j in range(2)] for i in range(2)]
    v_n = inv2(precision)
    rhs = [a + b for a, b in zip(mv2(p0, list(mean)), xz, strict=True)]
    m_n = mv2(v_n, rhs)
    resid = math.fsum(
        (z - m_n[0] - m_n[1] * x) ** 2 for x, z in zip(xs, zs, strict=True)
    )
    shift = [m_n[0] - mean[0], m_n[1] - mean[1]]
    quad = sum(shift[i] * mv2(p0, shift)[i] for i in range(2))
    a_n = shape + n / 2.0
    b_n = rate + 0.5 * (resid + quad)
    factor = b_n / (a_n - 1.0)
    return {
        "v_n": v_n,
        "m_n": m_n,
        "a_n": a_n,
        "b_n": b_n,
        "covariance": [[factor * v for v in row] for row in v_n],
        "mean_sigma2": factor,
    }


def at_inference(**overrides: object) -> ExperimentCampaign:
    """Return a campaign driven through calibration (inference complete).

    References:
        [REF-PROBSTAT-REPORTING]. No equation is evaluated.

    """
    campaign = drive(fresh(budget=1.0, **overrides), "calibrate")  # type: ignore[arg-type]
    assert campaign.state is S.INFERENCE_COMPLETE
    return campaign


class BayesianPosteriorTests(unittest.TestCase):
    """The conjugate posterior of the calibration line."""

    def test_posterior_matches_the_closed_form_at_1e12(self) -> None:
        """Mean, covariance, shape and rate equal plain 2 by 2 algebra."""
        campaign = at_inference()
        stored = campaign.infer_bayesian(**PRIOR)  # type: ignore[arg-type]
        xs, zs = calibration_data(campaign)
        exact = closed_form(
            xs,
            zs,
            **{  # type: ignore[arg-type]
                "mean": PRIOR["prior_mean"],
                "scale": PRIOR["prior_scale"],
                "shape": PRIOR["prior_shape"],
                "rate": PRIOR["prior_rate"],
            },
        )
        self.assertEqual(stored["n"], len(xs))
        for i in range(2):
            self.assertAlmostEqual(
                stored["posterior"]["mean"][i] / exact["m_n"][i],
                1.0,
                delta=REL,  # type: ignore[index]
            )
            for j in range(2):
                self.assertAlmostEqual(
                    stored["covariance"][i][j] / exact["covariance"][i][j],  # type: ignore[index]
                    1.0,
                    delta=1e-11,
                )
        self.assertEqual(stored["posterior"]["shape"], exact["a_n"])
        self.assertAlmostEqual(
            stored["posterior"]["rate"] / exact["b_n"], 1.0, delta=REL
        )  # type: ignore[operator]
        self.assertAlmostEqual(
            stored["noise_variance_mean"] / exact["mean_sigma2"],
            1.0,
            delta=REL,  # type: ignore[operator]
        )
        self.assertEqual(stored["intercept"], stored["posterior"]["mean"][0])
        self.assertEqual(stored["slope"], stored["posterior"]["mean"][1])

    def test_the_prior_is_recorded_in_the_event_and_the_state_advances_not(
        self,
    ) -> None:
        """The prior is written to the event; the state stays as it was."""
        campaign = at_inference()
        stored = campaign.infer_bayesian(label="informative", **PRIOR)  # type: ignore[arg-type]
        event = campaign.events[-1]
        self.assertEqual(event.kind, "bayes")
        self.assertEqual(event.payload["inputs"]["prior_mean"], [0.5, 1.5])
        self.assertEqual(
            event.payload["inputs"]["prior_scale"], [[4.0, 0.5], [0.5, 2.0]]
        )
        self.assertEqual(event.payload["inputs"]["prior_shape"], 3.0)
        self.assertEqual(event.payload["inputs"]["prior_rate"], 0.4)
        self.assertEqual(stored["label"], "informative")
        self.assertEqual(campaign.state, S.INFERENCE_COMPLETE)
        self.assertEqual(campaign.result("bayes")[0]["index"], 1)

    def test_posterior_tends_to_least_squares_as_the_prior_goes_flat(self) -> None:
        """Differences from the OLS line and the covariance ratio shrink to 0."""
        campaign = at_inference()
        gaps = []
        for v in (1e2, 1e4, 1e6, 1e8):
            stored = campaign.infer_bayesian(
                prior_mean=(0.0, 0.0),
                prior_scale=((v, 0.0), (0.0, v)),
                prior_shape=1.0 / v,
                prior_rate=1.0 / v,
            )
            f = stored["frequentist"]
            ratios = [r for row in f["covariance_ratio"] for r in row]
            gaps.append(
                max(
                    abs(f["intercept_difference"]),
                    abs(f["slope_difference"]),
                    *(abs(r - 1.0) for r in ratios),
                )
            )
            self.assertAlmostEqual(
                f["intercept"], stored["intercept"], delta=1e-1 / math.sqrt(v) + 1e-9
            )
        self.assertEqual(gaps, sorted(gaps, reverse=True))
        self.assertLess(gaps[-1], 1e-6)
        fit = campaign.fit
        assert fit is not None
        last = campaign.result("bayes")[-1]
        self.assertAlmostEqual(last["slope"], fit.slope, delta=1e-6)
        self.assertAlmostEqual(last["intercept"], fit.intercept, delta=1e-6)

    def test_flat_limit_covariance_is_the_residual_scale_covariance(self) -> None:
        """``b_n / (a_n - 1) V_n`` tends to ``RSS / (n - 2) (X'X)^-1``."""
        campaign = at_inference()
        stored = campaign.infer_bayesian(
            prior_mean=(0.0, 0.0),
            prior_scale=((1e10, 0.0), (0.0, 1e10)),
            prior_shape=1e-10,
            prior_rate=1e-10,
        )
        fit = campaign.fit
        assert fit is not None and fit.covariance is not None
        (va, cab), (_, vb) = fit.covariance
        got = stored["covariance"]
        for have, want in ((got[0][0], vb), (got[0][1], cab), (got[1][1], va)):
            self.assertAlmostEqual(have / want, 1.0, delta=1e-6)

    def test_a_prior_that_disagrees_with_the_data_is_a_result(self) -> None:
        """A tight, wrong prior is stored with its weight, not refused."""
        campaign = at_inference()
        before = len(campaign.events)
        stored = campaign.infer_bayesian(
            prior_mean=(-30.0, 9.0),
            prior_scale=((1e-3, 0.0), (0.0, 1e-3)),
            prior_shape=2.0,
            prior_rate=1.0,
        )
        self.assertEqual(len(campaign.events), before + 1)
        self.assertGreater(stored["prior_weight"], 10.0)
        self.assertGreater(abs(stored["frequentist"]["slope_difference"]), 0.5)
        self.assertEqual(campaign.ledger().blocked_attempts, 0)

    def test_run_selection_uses_calibration_runs_only(self) -> None:
        """A held-out run cannot enter the posterior; a calibration subset can."""
        campaign = at_inference()
        held = sorted(
            {
                o.record.run_id
                for o in campaign.observations
                if campaign.run_role(o.record.run_id) == "validation"
            }
        )
        with self.assertRaises(CampaignInputError):
            campaign.infer_bayesian(run_ids=held, **PRIOR)  # type: ignore[arg-type]
        calib = sorted(
            {
                o.record.run_id
                for o in campaign.observations
                if campaign.run_role(o.record.run_id) == "calibration"
            }
        )
        stored = campaign.infer_bayesian(run_ids=calib[:6], **PRIOR)  # type: ignore[arg-type]
        self.assertLessEqual(stored["n"], 6)
        self.assertTrue(set(stored["run_ids_used"]) <= set(calib[:6]))

    def test_invalid_inputs_are_refused_and_recorded(self) -> None:
        """A bad prior, interval level or data set is a recorded refusal."""
        campaign = at_inference()
        bad = [
            {**PRIOR, "prior_scale": ((1.0, 0.0), (0.0, -1.0))},
            {**PRIOR, "prior_scale": ((1.0, 2.0), (2.0, 1.0))},
            {**PRIOR, "prior_mean": (0.0, 0.0, 0.0)},
            {**PRIOR, "prior_shape": 0.0},
            {**PRIOR, "prior_rate": -1.0},
            {**PRIOR, "interval_probability": 1.5},
            {**PRIOR, "prior_mean": (math.nan, 0.0)},
        ]
        for count, arguments in enumerate(bad, start=1):
            with self.assertRaises(CampaignInputError, msg=str(arguments)):
                campaign.infer_bayesian(**arguments)  # type: ignore[arg-type]
            self.assertEqual(campaign.ledger().blocked_attempts, count)
        self.assertEqual(campaign.result("bayes"), [])
        self.assertEqual(campaign.state, S.INFERENCE_COMPLETE)

    def test_stage_order_is_enforced(self) -> None:
        """Before calibration the stage is a transition error without a record."""
        campaign = drive(fresh(), "qc")
        before = len(campaign.events)
        with self.assertRaises(CampaignTransitionError):
            campaign.infer_bayesian(**PRIOR)  # type: ignore[arg-type]
        with self.assertRaises(CampaignTransitionError):
            campaign.search_design(candidates=(1.0,))
        self.assertEqual(len(campaign.events), before)

    def test_intervals_and_noise_variance_are_reported(self) -> None:
        """The credible intervals bracket the posterior mean."""
        campaign = at_inference()
        stored = campaign.infer_bayesian(interval_probability=0.9, **PRIOR)  # type: ignore[arg-type]
        for name in ("intercept", "slope"):
            low, high = stored[f"{name}_interval"]
            self.assertLess(low, stored[name])
            self.assertGreater(high, stored[name])
        low_v, high_v = stored["noise_variance_interval"]
        self.assertLess(low_v, stored["noise_variance_mean"])
        self.assertGreater(high_v, low_v)
        self.assertEqual(stored["interval_probability"], 0.9)


class DesignSearchTests(unittest.TestCase):
    """Ranking of candidate next calibration levels."""

    def setUp(self) -> None:
        """Create a campaign with one informative posterior."""
        self.campaign = at_inference()
        self.post = self.campaign.infer_bayesian(**PRIOR)  # type: ignore[arg-type]
        self.xs, self.zs = calibration_data(self.campaign)
        self.exact = closed_form(
            self.xs,
            self.zs,
            PRIOR["prior_mean"],  # type: ignore[arg-type]
            PRIOR["prior_scale"],  # type: ignore[arg-type]
            PRIOR["prior_shape"],  # type: ignore[arg-type]
            PRIOR["prior_rate"],  # type: ignore[arg-type]
        )

    def test_d_optimal_gain_is_half_log_one_plus_leverage(self) -> None:
        """``gain(x) = 1/2 log(1 + (1, x) V_n (1, x)')`` at 1e-12."""
        levels = (0.0, 1.0, 2.5, 4.0, 6.0, 9.0)
        found = self.campaign.search_design(candidates=levels)
        v = self.exact["v_n"]
        by_level = {row["level"]: row for row in found["ranking"]}
        for x in levels:
            lever = v[0][0] + 2.0 * x * v[0][1] + x * x * v[1][1]  # type: ignore[index]
            want = 0.5 * math.log1p(lever)
            self.assertAlmostEqual(
                by_level[x]["information_gain"] / want, 1.0, delta=REL
            )

    def test_ranking_is_ordered_and_the_extreme_level_wins(self) -> None:
        """The gain grows away from the centre of the data, so 9 beats 6."""
        found = self.campaign.search_design(candidates=(2.5, 4.0, 6.0, 9.0, 0.0))
        gains = [r["information_gain"] for r in found["ranking"]]
        self.assertEqual(gains, sorted(gains, reverse=True))
        self.assertEqual([r["rank"] for r in found["ranking"]], [1, 2, 3, 4, 5])
        self.assertEqual(found["chosen"], 9.0)
        self.assertEqual(found["ranking"][0]["level"], 9.0)
        self.assertEqual(self.campaign.events[-1].kind, "design_search")

    def test_goal_variance_is_the_posterior_variance_after_one_more_run(
        self,
    ) -> None:
        """``s2 c' (V_n^-1 + (1,x)(1,x)')^-1 c`` at 1e-11, and the baseline."""
        goal = (1.0, 6.0)
        levels = (1.0, 2.5, 5.0, 6.0, 8.0)
        found = self.campaign.search_design(
            candidates=levels, criterion="goal_variance", goal=goal
        )
        s2 = self.exact["mean_sigma2"]
        v = self.exact["v_n"]
        self.assertAlmostEqual(found["noise_variance_used"] / s2, 1.0, delta=REL)  # type: ignore[operator]
        base = s2 * sum(goal[i] * v[i][j] * goal[j] for i in range(2) for j in range(2))  # type: ignore[index,operator]
        self.assertAlmostEqual(found["baseline_goal_variance"] / base, 1.0, delta=1e-11)
        precision = inv2(v)  # type: ignore[arg-type]
        for row in found["ranking"]:
            x = row["level"]
            bumped = [
                [precision[0][0] + 1.0, precision[0][1] + x],
                [precision[1][0] + x, precision[1][1] + x * x],
            ]
            inv = inv2(bumped)
            want = s2 * sum(
                goal[i] * inv[i][j] * goal[j] for i in range(2) for j in range(2)
            )  # type: ignore[operator]
            self.assertAlmostEqual(row["goal_variance"] / want, 1.0, delta=1e-11)
            self.assertAlmostEqual(
                row["goal_variance_reduction"],
                base - want,
                delta=1e-12,  # type: ignore[operator]
            )
        scores = [r["goal_variance"] for r in found["ranking"]]
        self.assertEqual(scores, sorted(scores))
        self.assertEqual(found["chosen"], found["ranking"][0]["level"])

    def test_a_given_noise_variance_is_recorded(self) -> None:
        """A user-supplied plug-in variance replaces the posterior mean."""
        found = self.campaign.search_design(
            candidates=(1.0, 6.0), noise_variance=0.25, label="given"
        )
        self.assertEqual(found["noise_variance_used"], 0.25)
        self.assertEqual(found["noise_variance_source"], "given")
        self.assertEqual(found["label"], "given")

    def test_ties_break_by_level(self) -> None:
        """Candidates are ordered by score, then cost, then level."""
        symmetric = self.campaign.search_design(
            candidates=(3.0, 1.0),
            criterion="goal_variance",
            goal=(0.0, 1.0),
            posterior=1,
        )
        keys = [
            (r["goal_variance"], r["cost"], r["level"]) for r in symmetric["ranking"]
        ]
        self.assertEqual(keys, sorted(keys))

    def test_unaffordable_candidates_stop_the_search_without_blocking(self) -> None:
        """A cost above the remaining budget is a result: choose nothing."""
        before = self.campaign.ledger().blocked_attempts
        remaining = self.campaign.ledger().remaining_cost
        assert remaining is not None
        found = self.campaign.search_design(
            candidates=(1.0, 6.0), cost_per_run=remaining + 1.0
        )
        self.assertIsNone(found["chosen"])
        self.assertFalse(any(r["affordable"] for r in found["ranking"]))
        self.assertIn("affordable", found["reason"])
        self.assertEqual(self.campaign.ledger().blocked_attempts, before)
        self.assertEqual(found["summary"], "recommendation: stop")
        affordable = self.campaign.search_design(
            candidates=(1.0, 6.0), cost_per_run=remaining / 2.0
        )
        self.assertEqual(affordable["chosen"], 6.0)

    def test_a_small_gain_is_not_a_refusal(self) -> None:
        """A search whose best gain is tiny is recorded and chosen."""
        found = self.campaign.search_design(candidates=(2.5,))
        self.assertEqual(found["chosen"], 2.5)
        self.assertGreater(found["ranking"][0]["information_gain"], 0.0)

    def test_invalid_inputs_are_refused_and_recorded(self) -> None:
        """Bad candidates, costs, goals and criteria are recorded refusals."""
        bad: list[dict[str, object]] = [
            {"candidates": ()},
            {"candidates": (1.0, 1.0)},
            {"candidates": (1.0, math.inf)},
            {"candidates": (1.0, math.nan)},
            {"candidates": (1.0,), "cost_per_run": -1.0},
            {"candidates": (1.0,), "cost_per_run": math.inf},
            {"candidates": (1.0,), "criterion": "a_optimal"},
            {"candidates": (1.0,), "criterion": "goal_variance"},
            {"candidates": (1.0,), "goal": (0.0, 0.0)},
            {"candidates": (1.0,), "goal": (1.0, 2.0, 3.0)},
            {"candidates": (1.0,), "noise_variance": 0.0},
            {"candidates": (1.0,), "posterior": 2},
        ]
        for count, arguments in enumerate(bad, start=1):
            with self.assertRaises(CampaignInputError, msg=str(arguments)):
                self.campaign.search_design(**arguments)  # type: ignore[arg-type]
            self.assertEqual(self.campaign.ledger().blocked_attempts, count)
        self.assertEqual(self.campaign.result("design_search"), [])

    def test_a_candidate_outside_the_approved_range_is_refused(self) -> None:
        """The reference range of the constraints applies to candidates."""
        campaign = at_inference(constraints={"reference_range": (0.0, 5.0)})
        campaign.infer_bayesian(**PRIOR)  # type: ignore[arg-type]
        with self.assertRaises(CampaignInputError) as caught:
            campaign.search_design(candidates=(1.0, 5.5))
        self.assertIn("approved range", str(caught.exception))
        found = campaign.search_design(candidates=(1.0, 5.0))
        self.assertEqual(found["chosen"], 5.0)

    def test_no_posterior_blocks_the_search(self) -> None:
        """Without a Bayesian posterior the search has nothing to extend."""
        campaign = at_inference()
        with self.assertRaises(CampaignInputError) as caught:
            campaign.search_design(candidates=(1.0,))
        self.assertIn("posterior", str(caught.exception))

    def test_search_is_allowed_after_a_decision_and_budget_class_is_input(
        self,
    ) -> None:
        """The search runs in later states; an over-budget cost is not an error."""
        campaign = at_inference()
        campaign.infer_bayesian(**PRIOR)  # type: ignore[arg-type]
        drive(campaign, "decision")
        self.assertEqual(campaign.state, S.DECISION_RECORDED)
        with self.assertRaises(CampaignTransitionError):
            campaign.infer_bayesian(**PRIOR)  # type: ignore[arg-type]
        found = campaign.search_design(candidates=(1.0, 5.0), cost_per_run=1e6)
        self.assertIsNone(found["chosen"])
        self.assertTrue(issubclass(CampaignBudgetError, CampaignInputError))


class ReplayTests(unittest.TestCase):
    """The record reproduces both stages, and an edited number is caught."""

    def full(self) -> ExperimentCampaign:
        """Return a campaign with two posteriors and two searches.

        References:
            [EQ-WF-CAMPAIGN-003]. No equation is evaluated.

        """
        campaign = at_inference()
        campaign.infer_bayesian(label="informative", **PRIOR)  # type: ignore[arg-type]
        campaign.infer_bayesian(
            prior_mean=(0.0, 0.0),
            prior_scale=((1e6, 0.0), (0.0, 1e6)),
            prior_shape=1e-6,
            prior_rate=1e-6,
            label="flat",
        )
        campaign.search_design(candidates=(0.0, 2.5, 6.0), posterior=1)
        campaign.search_design(
            candidates=(1.0, 5.0, 7.0),
            criterion="goal_variance",
            goal=(1.0, 7.0),
            cost_per_run=0.01,
        )
        return campaign

    def test_resume_reproduces_the_head_hash_and_the_record(self) -> None:
        """Replaying the saved record gives the same head hash and JSON."""
        campaign = self.full()
        resumed = ExperimentCampaign.from_json(campaign.to_json())
        self.assertEqual(resumed.head_sha256, campaign.head_sha256)
        self.assertEqual(resumed.to_json(), campaign.to_json())
        self.assertEqual(resumed.result("bayes"), campaign.result("bayes"))
        self.assertEqual(
            resumed.result("design_search"), campaign.result("design_search")
        )
        self.assertEqual(resumed.to_markdown(), campaign.to_markdown())

    def test_same_inputs_give_the_same_head_hash(self) -> None:
        """Two campaigns driven the same way have the same hash chain."""
        self.assertEqual(self.full().head_sha256, self.full().head_sha256)

    def test_resume_then_continue_equals_an_uninterrupted_run(self) -> None:
        """A campaign resumed between the stages ends with the same record."""
        straight = self.full()
        half = at_inference()
        half.infer_bayesian(label="informative", **PRIOR)  # type: ignore[arg-type]
        resumed = ExperimentCampaign.from_json(half.to_json())
        resumed.infer_bayesian(
            prior_mean=(0.0, 0.0),
            prior_scale=((1e6, 0.0), (0.0, 1e6)),
            prior_shape=1e-6,
            prior_rate=1e-6,
            label="flat",
        )
        resumed.search_design(candidates=(0.0, 2.5, 6.0), posterior=1)
        resumed.search_design(
            candidates=(1.0, 5.0, 7.0),
            criterion="goal_variance",
            goal=(1.0, 7.0),
            cost_per_run=0.01,
        )
        self.assertEqual(resumed.to_json(), straight.to_json())

    def test_the_stages_do_not_change_the_evidence_hash(self) -> None:
        """Derived results are not evidence: only plans and data are."""
        base = at_inference()
        extended = self.full()
        self.assertEqual(base.evidence_sha256(), extended.evidence_sha256())

    def repaired(self, edit: object) -> str:
        """Return the saved record after ``edit`` with the hash chain repaired.

        Args:
            edit: Function applied to the decoded event list.

        Returns:
            The JSON text with recomputed event hashes and head.

        References:
            [EQ-WF-CAMPAIGN-003]. No equation is evaluated.

        """
        from probstat.workflow.campaign import _event_hash

        data = json.loads(self.full().to_json())
        edit(data["events"])  # type: ignore[operator]
        previous = data["events"][0]["event_sha256"]
        for event in data["events"][1:]:
            event["previous_sha256"] = previous
            event["event_sha256"] = _event_hash(
                event["sequence"],
                event["kind"],
                event["state_before"],
                event["state_after"],
                event["payload"],
                event["previous_sha256"],
            )
            previous = event["event_sha256"]
        data["head_sha256"] = previous
        return json.dumps(data)

    def test_an_edited_posterior_number_is_caught_even_with_repaired_hashes(
        self,
    ) -> None:
        """Recomputation exposes a posterior mean changed after the fact."""

        def edit(events: list[dict]) -> None:
            """Change the slope of the first posterior.

            References:
                [EQ-WF-CAMPAIGN-003]. No equation is evaluated.

            """
            first = next(e for e in events if e["kind"] == "bayes")
            first["payload"]["slope"] += 1e-6

        with self.assertRaises(CampaignIntegrityError) as caught:
            ExperimentCampaign.from_json(self.repaired(edit))
        self.assertIn("recomputation", str(caught.exception))

    def test_an_edited_prior_or_ranking_is_caught(self) -> None:
        """A changed prior or a swapped chosen level fails the recomputation."""

        def prior(events: list[dict]) -> None:
            """Change a recorded prior value.

            References:
                [EQ-WF-CAMPAIGN-003]. No equation is evaluated.

            """
            first = next(e for e in events if e["kind"] == "bayes")
            first["payload"]["inputs"]["prior_rate"] = 0.5

        def chosen(events: list[dict]) -> None:
            """Change the chosen level of the first search.

            References:
                [EQ-WF-CAMPAIGN-003]. No equation is evaluated.

            """
            first = next(e for e in events if e["kind"] == "design_search")
            first["payload"]["chosen"] = 0.0

        for edit in (prior, chosen):
            with self.assertRaises(CampaignIntegrityError):
                ExperimentCampaign.from_json(self.repaired(edit))

    def test_reclassification_discards_both_stages_from_the_view_only(self) -> None:
        """The record keeps the events; the current view drops the results."""
        campaign = drive(fresh(), "validate")
        campaign.infer_bayesian(**PRIOR)  # type: ignore[arg-type]
        campaign.search_design(candidates=(1.0, 6.0))
        held = sorted(
            {
                o.record.run_id
                for o in campaign.observations
                if campaign.run_role(o.record.run_id) == "validation"
            }
        )
        campaign.reclassify(held, to="calibration", reason="too few levels")
        self.assertEqual(campaign.result("bayes"), [])
        self.assertEqual(campaign.result("design_search"), [])
        kinds = [e.kind for e in campaign.events]
        self.assertIn("bayes", kinds)
        self.assertIn("design_search", kinds)
        again = ExperimentCampaign.from_json(campaign.to_json())
        self.assertEqual(again.head_sha256, campaign.head_sha256)


class ReportTests(unittest.TestCase):
    """The report shows both stages."""

    def test_report_has_the_posterior_and_the_ranking(self) -> None:
        """Sections for the posterior, the least-squares column and the choice."""
        campaign = at_inference()
        campaign.infer_bayesian(label="informative", **PRIOR)  # type: ignore[arg-type]
        campaign.search_design(candidates=(0.0, 6.0), label="next")
        text = campaign.to_markdown()
        self.assertIn("## Bayesian calibration: informative", text)
        self.assertIn("Least squares", text)
        self.assertIn("## Design search: next", text)
        self.assertIn("Chosen: **level", text)
        self.assertIn("| bayes |", text)
        self.assertIn("| design_search |", text)


if __name__ == "__main__":
    unittest.main()

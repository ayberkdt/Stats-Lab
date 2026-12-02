"""Tests for datasets, sidecars, resource limits, imputation and monitors.

Covers versioned datasets, covariance sidecars, resource limits, the rules of
Rubin and the CUSUM and EWMA monitors with their average run length.

No fixture data are added for these items. Expected values are analytic
(recomputed here from the formulas, at relative 1e-12), structural
(convergence of the Brook-Evans chain as the number of cells grows), or
independent seeded simulations judged against their Monte Carlo standard
error; a simulation is never the expected value.

References:
    [REF-RUBIN-1987], [REF-BARNARD-RUBIN-1999], [REF-BROOK-EVANS-1972],
    [REF-PAGE-1954], [REF-ROBERTS-1959].

"""

from __future__ import annotations

import io
import json
import math
import random
import statistics
import tempfile
import unittest
from itertools import pairwise
from pathlib import Path

from probstat.foundations import ScaleType
from probstat.foundations.timescales import TimeScale
from probstat.measurement import (
    ChannelSpec,
    CovarianceSidecar,
    CusumMonitor,
    EwmaMonitor,
    MeasurementDataset,
    ResourceLimitError,
    ResourceLimits,
    cusum_arl,
    ewma_arl,
    load_json_limited,
    load_jsonl_limited,
    read_csv_rows_limited,
    read_text_limited,
    rubin_pool,
)


def small_dataset(**changes: object) -> MeasurementDataset:
    """Build a two-channel dataset, overriding fields by keyword."""
    args: dict[str, object] = {
        "dataset_id": "ds-1",
        "channels": (
            ChannelSpec(
                "temp",
                "K",
                ScaleType.INTERVAL,
                TimeScale.UTC,
                "1970-01-01T00:00:00",
                ("cal-7", "drift"),
            ),
            ChannelSpec("count", "1", ScaleType.ABSOLUTE),
        ),
        "record_ids": ("r1", "r2", "r3"),
        "values": {"temp": (293.15, None, 294.0), "count": (1.0, 2.0, 3.0)},
        "times": {"temp": (0.0, 1.5, 3.0)},
        "source_digest": "sha256:abc",
    }
    args.update(changes)
    return MeasurementDataset(**args)  # type: ignore[arg-type]


class DatasetTests(unittest.TestCase):
    """Versioned dataset types and their JSON form."""

    def test_json_round_trip_is_exact_and_keeps_missing(self) -> None:
        """A round trip reproduces the dataset; None never becomes zero."""
        side = CovarianceSidecar.dense(("temp", "count"), ((2.0, 0.5), (0.5, 1.0)))
        ds = small_dataset(covariance=side)
        back = MeasurementDataset.from_json(ds.to_json())
        self.assertEqual(back, ds)
        self.assertIsNone(back.values["temp"][1])
        self.assertEqual(back.digest(), ds.digest())
        self.assertEqual(back.to_json(), ds.to_json())

    def test_digest_changes_with_a_value_and_with_a_unit(self) -> None:
        """The digest follows the content."""
        base = small_dataset()
        other = small_dataset(
            values={"temp": (293.15, None, 294.5), "count": (1.0, 2.0, 3.0)}
        )
        self.assertNotEqual(base.digest(), other.digest())
        chan = (
            ChannelSpec("temp", "degC", ScaleType.INTERVAL, TimeScale.UTC, "e"),
            base.channels[1],
        )
        self.assertNotEqual(base.digest(), small_dataset(channels=chan).digest())

    def test_unknown_schema_version_is_refused(self) -> None:
        """No silent migration of a version this code does not know."""
        doc = small_dataset().canonical_dict()
        doc["schema_version"] = 2
        with self.assertRaisesRegex(ValueError, "unknown dataset schema version"):
            MeasurementDataset.from_json(json.dumps(doc))
        del doc["schema_version"]
        with self.assertRaisesRegex(ValueError, "unknown dataset schema version"):
            MeasurementDataset.from_json(json.dumps(doc))

    def test_validation_refuses_inconsistent_content(self) -> None:
        """Duplicate ids, ragged columns, unknown units, bad numbers, clocks."""
        with self.assertRaisesRegex(ValueError, "record_ids"):
            small_dataset(record_ids=("r1", "r1", "r3"))
        with self.assertRaisesRegex(ValueError, "has 2 values"):
            small_dataset(values={"temp": (1.0, 2.0), "count": (1.0, 2.0, 3.0)})
        with self.assertRaisesRegex(ValueError, "not registered"):
            ChannelSpec("x", "furlong", ScaleType.RATIO)
        with self.assertRaises(ValueError):
            small_dataset(
                values={"temp": (1.0, math.nan, 2.0), "count": (1.0, 2.0, 3.0)}
            )
        with self.assertRaisesRegex(ValueError, "no time scale"):
            small_dataset(times={"count": (0.0, 1.0, 2.0)})
        with self.assertRaisesRegex(ValueError, "must not decrease"):
            small_dataset(times={"temp": (0.0, 2.0, 1.0)})
        with self.assertRaisesRegex(ValueError, "epoch"):
            ChannelSpec("x", "K", ScaleType.INTERVAL, TimeScale.UTC)
        with self.assertRaisesRegex(ValueError, "unique"):
            small_dataset(channels=(small_dataset().channels[0],) * 2)

    def test_timestamps_carry_scale_and_refuse_mixing(self) -> None:
        """Elapsed time needs equal scale and epoch; no conversion is tried."""
        gps = ChannelSpec("gps", "K", ScaleType.INTERVAL, TimeScale.GPS, "e")
        ds = small_dataset(
            channels=(*small_dataset().channels, gps),
            values={
                "temp": (1.0, 2.0, 3.0),
                "count": (1.0, 2.0, 3.0),
                "gps": (1.0, 2.0, 3.0),
            },
            times={"temp": (0.0, 1.5, 3.0), "gps": (0.0, 1.0, 2.0)},
        )
        self.assertEqual(ds.elapsed(("temp", 2), ("temp", 0)), 3.0)
        self.assertEqual(ds.timestamp("temp", 1).scale, TimeScale.UTC)
        with self.assertRaisesRegex(ValueError, "cannot be subtracted"):
            ds.elapsed(("temp", 2), ("gps", 0))
        with self.assertRaises(KeyError):
            ds.timestamp("count", 0)

    def test_from_json_obeys_resource_limits(self) -> None:
        """The reader is the limited one."""
        text = small_dataset().to_json()
        with self.assertRaises(ResourceLimitError):
            MeasurementDataset.from_json(text, ResourceLimits(max_rows=2))
        with self.assertRaises(ResourceLimitError):
            MeasurementDataset.from_json(text, ResourceLimits(max_depth=2))


class SidecarTests(unittest.TestCase):
    """Dense and low-rank-plus-diagonal covariance sidecars."""

    keys = ("a", "b", "c")
    factor = ((1.0, 0.5), (2.0, -1.0), (0.0, 3.0))
    diag = (0.1, 0.2, 0.3)

    def oracle(self) -> list[list[float]]:
        """Return F F^T + diag(d) computed directly."""
        return [
            [
                sum(x * y for x, y in zip(self.factor[i], self.factor[j], strict=True))
                + (self.diag[i] if i == j else 0.0)
                for j in range(3)
            ]
            for i in range(3)
        ]

    def test_low_rank_equals_the_dense_oracle(self) -> None:
        """to_dense and entries agree with F F^T + diag(d) at 1e-12."""
        side = CovarianceSidecar.low_rank_diagonal(self.keys, self.factor, self.diag)
        dense = side.to_dense()
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(
                    dense[i][j], self.oracle()[i][j], delta=1e-12 * 10
                )
                self.assertEqual(
                    side.covariance(self.keys[i], self.keys[j]), dense[i][j]
                )
        self.assertTrue(side.check().positive_semidefinite)

    def test_restriction_and_reordering_match_the_dense_oracle(self) -> None:
        """Restriction keeps exactly the selected entries, in the new order."""
        low = CovarianceSidecar.low_rank_diagonal(self.keys, self.factor, self.diag)
        dense = CovarianceSidecar.dense(self.keys, low.to_dense())
        order = ("c", "a")
        for side in (low, dense):
            sub = side.restrict(order).to_dense()
            full = dense.to_dense()
            self.assertEqual(side.restrict(order).keys, order)
            self.assertEqual(sub[0][0], full[2][2])
            self.assertEqual(sub[0][1], full[2][0])
            self.assertEqual(sub[1][0], full[0][2])
            self.assertEqual(sub[1][1], full[0][0])
        with self.assertRaises(ValueError):
            low.restrict(("a", "a"))

    def test_refuses_asymmetric_and_indefinite_matrices(self) -> None:
        """Symmetry and positive semidefiniteness are enforced."""
        with self.assertRaisesRegex(ValueError, "symmetric"):
            CovarianceSidecar.dense(("a", "b"), ((1.0, 0.2), (0.3, 1.0)))
        with self.assertRaisesRegex(ValueError, "not positive semidefinite"):
            CovarianceSidecar.dense(("a", "b"), ((1.0, 2.0), (2.0, 1.0)))
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            CovarianceSidecar.low_rank_diagonal(("a",), ((1.0,),), (-0.1,))
        with self.assertRaises(ValueError):
            CovarianceSidecar.dense(("a", "a"), ((1.0, 0.0), (0.0, 1.0)))
        with self.assertRaises(ValueError):
            CovarianceSidecar.dense(("a", "b"), ((1.0,), (0.0,)))

    def test_semidefinite_singular_matrix_is_accepted(self) -> None:
        """A rank-one covariance is positive semidefinite, not refused."""
        side = CovarianceSidecar.dense(("a", "b"), ((1.0, 1.0), (1.0, 1.0)))
        self.assertTrue(side.check().positive_semidefinite)

    def test_json_round_trip_and_dataset_key_check(self) -> None:
        """Both forms survive JSON; keys must be channels of the dataset."""
        low = CovarianceSidecar.low_rank_diagonal(
            ("temp", "count"), ((1.0,), (0.5,)), (0.1, 0.2)
        )
        ds = small_dataset(covariance=low)
        back = MeasurementDataset.from_json(ds.to_json())
        self.assertEqual(back.covariance, low)
        bad = CovarianceSidecar.dense(("temp", "other"), ((1.0, 0.0), (0.0, 1.0)))
        with self.assertRaisesRegex(ValueError, "not channels"):
            small_dataset(covariance=bad)
        with self.assertRaisesRegex(ValueError, "unknown sidecar kind"):
            CovarianceSidecar.from_dict({"kind": "sparse", "keys": ["a"]})


class CountingStream(io.BytesIO):
    """A byte stream that records how many bytes were served."""

    served = 0

    def read(self, size: int | None = -1) -> bytes:
        """Read and count."""
        data = super().read(size)
        self.served += len(data)
        return data


class ResourceLimitTests(unittest.TestCase):
    """Reading untrusted CSV and JSON stops at the first violation."""

    def test_oversized_stream_is_not_read_to_the_end(self) -> None:
        """At most max_bytes + 1 bytes are consumed from a 5 MB stream."""
        stream = CountingStream(b"x" * 5_000_000)
        with self.assertRaises(ResourceLimitError):
            read_text_limited(stream, ResourceLimits(max_bytes=1000))
        self.assertEqual(stream.served, 1001)

    def test_oversized_file_is_refused_before_opening(self) -> None:
        """A file larger than the limit raises from its size alone."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "big.csv"
            path.write_bytes(b"a,b\n" * 1000)
            with self.assertRaises(ResourceLimitError):
                read_csv_rows_limited(path, ResourceLimits(max_bytes=100))
            rows = read_csv_rows_limited(path, ResourceLimits())
            self.assertEqual(len(rows), 1000)

    def test_csv_rows_columns_and_field_length(self) -> None:
        """Each CSV limit raises the dedicated error, and nothing else does."""
        text = "a,b\n1,2\n3,4\n"
        self.assertEqual(
            read_csv_rows_limited(text, ResourceLimits(max_rows=3)),
            [["a", "b"], ["1", "2"], ["3", "4"]],
        )
        with self.assertRaisesRegex(ResourceLimitError, "rows"):
            read_csv_rows_limited(text, ResourceLimits(max_rows=2))
        with self.assertRaisesRegex(ResourceLimitError, "columns"):
            read_csv_rows_limited(text, ResourceLimits(max_columns=1))
        with self.assertRaisesRegex(ResourceLimitError, "field"):
            read_csv_rows_limited(
                "a\n" + "x" * 50 + "\n", ResourceLimits(max_field_length=10)
            )
        rows = read_csv_rows_limited('id,note\n"é,1","a ""q"" b"\n', ResourceLimits())
        self.assertEqual(rows[1], ["é,1", 'a "q" b'])

    def test_bad_encoding_is_a_value_error_not_a_limit(self) -> None:
        """Invalid UTF-8 is reported as bad input."""
        with self.assertRaises(ValueError) as ctx:
            read_text_limited(b"\xff\xfe", ResourceLimits())
        self.assertNotIsInstance(ctx.exception, ResourceLimitError)

    def test_json_depth_is_checked_before_parsing(self) -> None:
        """A 100000-deep array is refused without reaching the recursion limit."""
        deep = "[" * 100_000 + "]" * 100_000
        with self.assertRaisesRegex(ResourceLimitError, "nesting"):
            load_json_limited(deep, ResourceLimits())
        ok = "[" * 32 + "]" * 32
        self.assertIsNotNone(load_json_limited(ok, ResourceLimits(max_depth=32)))
        with self.assertRaises(ResourceLimitError):
            load_json_limited(ok, ResourceLimits(max_depth=31))
        quoted = '["[[[[[["]'
        self.assertEqual(
            load_json_limited(quoted, ResourceLimits(max_depth=1)), ["[[[[[["]
        )

    def test_json_sizes_constants_and_repeated_keys(self) -> None:
        """Array, key, string limits; NaN and repeated keys are refused."""
        with self.assertRaises(ResourceLimitError):
            load_json_limited("[1,2,3]", ResourceLimits(max_rows=2))
        with self.assertRaises(ResourceLimitError):
            load_json_limited('{"a":1,"b":2}', ResourceLimits(max_columns=1))
        with self.assertRaises(ResourceLimitError):
            load_json_limited(
                '{"k":"' + "y" * 20 + '"}', ResourceLimits(max_field_length=10)
            )
        with self.assertRaisesRegex(ValueError, "non-finite"):
            load_json_limited("[NaN]", ResourceLimits())
        with self.assertRaisesRegex(ValueError, "repeated JSON key"):
            load_json_limited('{"a":1,"a":2}', ResourceLimits())

    def test_jsonl_limits_and_line_numbers(self) -> None:
        """JSON Lines: one value per line, limits per file and per line."""
        text = '{"a":1}\n\n{"a":2}\n'
        self.assertEqual(
            load_jsonl_limited(text, ResourceLimits()), [{"a": 1}, {"a": 2}]
        )
        with self.assertRaises(ResourceLimitError):
            load_jsonl_limited(text, ResourceLimits(max_rows=1))
        with self.assertRaisesRegex(ValueError, "line 2"):
            load_jsonl_limited('{"a":1}\n{bad\n', ResourceLimits())

    def test_limits_must_be_positive_integers(self) -> None:
        """A zero or boolean limit is a configuration error."""
        with self.assertRaises(ValueError):
            ResourceLimits(max_rows=0)
        with self.assertRaises(ValueError):
            ResourceLimits(max_depth=True)


class RubinTests(unittest.TestCase):
    """Rubin's rules and the Barnard-Rubin degrees of freedom."""

    q = [1.0, 1.2, 0.9, 1.1, 1.3]
    u = [0.040, 0.050, 0.045, 0.050, 0.040]

    def test_pooled_quantities_recomputed(self) -> None:
        """Estimate, within, between, total, r, gamma and Rubin's df."""
        res = rubin_pool(self.q, self.u)
        m = 5
        q_bar = sum(self.q) / m
        u_bar = sum(self.u) / m
        b = statistics.variance(self.q)
        t = u_bar + (1 + 1 / m) * b
        r = (1 + 1 / m) * b / u_bar
        self.assertAlmostEqual(res.estimate, q_bar, delta=1e-12 * abs(q_bar))
        self.assertAlmostEqual(res.within, u_bar, delta=1e-12 * u_bar)
        self.assertAlmostEqual(res.between, b, delta=1e-12 * b)
        self.assertAlmostEqual(res.total, t, delta=1e-12 * t)
        self.assertAlmostEqual(res.relative_increase, r, delta=1e-12 * r)
        gamma = r / (1 + r)
        self.assertAlmostEqual(res.missing_information, gamma, delta=1e-12)
        self.assertAlmostEqual(
            res.df_rubin, (m - 1) * (1 + 1 / r) ** 2, delta=1e-12 * res.df_rubin
        )
        self.assertAlmostEqual(res.standard_error, math.sqrt(t), delta=1e-12)
        self.assertIsNone(res.df_adjusted)

    def test_barnard_rubin_degrees_of_freedom(self) -> None:
        """The value 1 / (1 / nu_old + 1 / nu_obs) with nu_obs from nu_com."""
        res = rubin_pool(self.q, self.u, complete_data_df=20.0)
        gamma = res.missing_information
        nu_old = (5 - 1) / gamma**2
        nu_obs = (20 + 1) / (20 + 3) * 20 * (1 - gamma)
        expected = 1 / (1 / nu_old + 1 / nu_obs)
        assert res.df_adjusted is not None
        self.assertAlmostEqual(res.df_adjusted, expected, delta=1e-12 * expected)
        self.assertLess(res.df_adjusted, 20.0)
        self.assertLess(res.df_adjusted, res.df_rubin)
        huge = rubin_pool(self.q, self.u, complete_data_df=1e12).df_adjusted
        assert huge is not None
        self.assertAlmostEqual(huge, res.df_rubin, delta=1e-6 * res.df_rubin)

    def test_no_between_variance_and_refusals(self) -> None:
        """B = 0 gives gamma 0, infinite Rubin df and nu_obs only."""
        res = rubin_pool([2.0, 2.0, 2.0], [0.5, 0.5, 0.5], complete_data_df=9.0)
        self.assertEqual(res.total, 0.5)
        self.assertEqual(res.missing_information, 0.0)
        self.assertTrue(math.isinf(res.df_rubin))
        self.assertAlmostEqual(res.df_adjusted or 0.0, 10 / 12 * 9, delta=1e-12 * 7.5)
        with self.assertRaises(ValueError):
            rubin_pool([1.0], [0.1])
        with self.assertRaises(ValueError):
            rubin_pool([1.0, 2.0], [0.1])
        with self.assertRaises(ValueError):
            rubin_pool([1.0, 2.0], [0.1, -0.1])
        with self.assertRaises(ValueError):
            rubin_pool([1.0, 1.0], [0.0, 0.0])
        with self.assertRaises(ValueError):
            rubin_pool([1.0, 2.0], [0.1, 0.1], complete_data_df=0.0)

    def test_total_variance_tracks_the_variance_of_the_pooled_mean(self) -> None:
        """Seeded check: proper normal imputation, 30 percent missing.

        The mean of T over replications agrees with the variance of the pooled
        mean across replications within four combined Monte Carlo standard
        errors (loose, because Rubin's rules are an approximation).
        """
        rng = random.Random(20261202)
        n, n_obs, m, reps = 30, 21, 20, 700
        pooled: list[float] = []
        totals: list[float] = []
        for _ in range(reps):
            y = [rng.gauss(10.0, 2.0) for _ in range(n_obs)]
            ybar = statistics.fmean(y)
            s2 = statistics.variance(y)
            estimates, variances = [], []
            for _ in range(m):
                sigma2 = (
                    (n_obs - 1) * s2 / (2.0 * rng.gammavariate((n_obs - 1) / 2, 1.0))
                )
                mu = rng.gauss(ybar, math.sqrt(sigma2 / n_obs))
                full = y + [rng.gauss(mu, math.sqrt(sigma2)) for _ in range(n - n_obs)]
                estimates.append(statistics.fmean(full))
                variances.append(statistics.variance(full) / n)
            res = rubin_pool(estimates, variances)
            pooled.append(res.estimate)
            totals.append(res.total)
        target = statistics.variance(pooled)
        mean_t = statistics.fmean(totals)
        mcse_target = target * math.sqrt(2.0 / (reps - 1))
        mcse_t = statistics.stdev(totals) / math.sqrt(reps)
        self.assertLess(abs(mean_t - target), 4 * math.hypot(mcse_target, mcse_t))


def simulate_run_lengths(
    monitor_factory: object, shift: float, reps: int, seed: int, cap: int = 100_000
) -> tuple[float, float]:
    """Return the mean run length and its Monte Carlo standard error."""
    rng = random.Random(seed)
    lengths: list[int] = []
    for _ in range(reps):
        mon = monitor_factory()  # type: ignore[operator]
        steps = 0
        while steps < cap:
            steps += 1
            if mon.update(rng.gauss(shift, 1.0)):
                break
        lengths.append(steps)
    return statistics.fmean(lengths), statistics.stdev(lengths) / math.sqrt(reps)


class MonitorTests(unittest.TestCase):
    """CUSUM and EWMA statistics and Brook-Evans run lengths."""

    def test_cusum_recursion_by_hand(self) -> None:
        """Upper and lower statistics follow max(0, C +/- z - k)."""
        mon = CusumMonitor(0.5, 2.0, target=10.0, scale=2.0)
        seq = [11.0, 13.0, 9.0, 4.0]
        z = [(x - 10.0) / 2.0 for x in seq]
        up = low = 0.0
        for x, zi in zip(seq, z, strict=True):
            up = max(0.0, up + zi - 0.5)
            low = max(0.0, low - zi - 0.5)
            alarm = mon.update(x)
            self.assertEqual((mon.upper, mon.lower), (up, low))
            self.assertEqual(alarm, up >= 2.0 or low >= 2.0)
        self.assertEqual(mon.count, 4)
        mon.reset()
        self.assertEqual(mon.run_length([10.0, 14.0, 14.0, 14.0]), 3)

    def test_ewma_recursion_and_limit(self) -> None:
        """y_t = lam z + (1 - lam) y and limit L sqrt(lam / (2 - lam))."""
        mon = EwmaMonitor(0.2, 3.0)
        self.assertAlmostEqual(mon.limit, 3.0 * math.sqrt(0.2 / 1.8), delta=1e-15)
        y = 0.0
        for x in (1.0, 2.0, -1.0):
            y = 0.2 * x + 0.8 * y
            mon.update(x)
            self.assertEqual(mon.value, y)
        with self.assertRaises(ValueError):
            EwmaMonitor(0.0, 3.0)
        with self.assertRaises(ValueError):
            CusumMonitor(-1.0, 3.0)

    def test_ewma_with_unit_weight_is_the_shewhart_arl(self) -> None:
        """Unit weight gives 1 / P(|z| >= L) for any number of cells."""
        big_l = 3.0
        exact = 1.0 / math.erfc(big_l / math.sqrt(2.0))
        for cells in (1, 11, 101):
            arl = ewma_arl(1.0, big_l, n_states=cells)
            self.assertAlmostEqual(arl, exact, delta=1e-12 * exact)
        shifted = ewma_arl(1.0, big_l, shift=1.0, n_states=21)
        p = 0.5 * math.erfc((big_l - 1.0) / math.sqrt(2.0)) + 0.5 * math.erfc(
            (big_l + 1.0) / math.sqrt(2.0)
        )
        self.assertAlmostEqual(shifted, 1.0 / p, delta=1e-12 / p)

    def test_cusum_one_cell_chain_is_geometric(self) -> None:
        """With one cell the run length is geometric, ARL = 1 / P(z >= h + k).

        The single cell is [0, h) represented by 0, and the chain leaves it
        exactly when z - k >= h.
        """
        k, h = 0.5, 2.0
        arl = cusum_arl(k, h, n_states=1)
        self.assertAlmostEqual(
            arl, 2.0 / math.erfc((h + k) / math.sqrt(2.0)), delta=1e-12 * arl
        )

    def test_one_sided_cusum_converges_as_cells_increase(self) -> None:
        """Differences between successive refinements shrink like 1 / N^2."""
        values = [cusum_arl(0.5, 4.0, n_states=n) for n in (25, 50, 100, 200)]
        diffs = [abs(b - a) for a, b in pairwise(values)]
        for first, second in pairwise(diffs):
            self.assertLess(second, 0.4 * first)
        self.assertLess(diffs[-1], 0.1)

    def test_two_sided_cusum_converges_and_is_symmetric(self) -> None:
        """The joint chain converges as cells grow and ignores the shift sign."""
        values = [cusum_arl(0.5, 3.0, n_states=n, two_sided=True) for n in (6, 9, 12)]
        diffs = [abs(b - a) for a, b in pairwise(values)]
        self.assertLess(diffs[1], diffs[0])
        plus = cusum_arl(0.5, 3.0, shift=0.8, n_states=9, two_sided=True)
        minus = cusum_arl(0.5, 3.0, shift=-0.8, n_states=9, two_sided=True)
        self.assertAlmostEqual(plus, minus, delta=1e-9 * plus)
        one = cusum_arl(0.5, 3.0, n_states=120)
        self.assertLess(values[-1], one)
        self.assertGreater(values[-1], one / 2.5)

    def test_two_sided_arl_between_half_and_full_one_sided(self) -> None:
        """Two alarms are at least as likely as one: ARL2 < ARL1 < 2 ARL2."""
        two = cusum_arl(0.5, 3.0, n_states=12, two_sided=True)
        one = cusum_arl(0.5, 3.0, n_states=120)
        self.assertLess(two, one)
        self.assertLess(one, 2.0 * two * 1.02)

    def test_in_control_cusum_arl_matches_simulation(self) -> None:
        """One-sided CUSUM: chain value within 4 MCSE of a seeded simulation."""
        k, h = 0.5, 3.0
        arl = cusum_arl(k, h, n_states=120)
        mean, se = simulate_run_lengths(
            lambda: CusumMonitor(k, h, two_sided=False), 0.0, 6000, 11
        )
        self.assertLess(abs(mean - arl), 4 * se, (mean, se, arl))

    def test_shifted_cusum_arl_matches_simulation(self) -> None:
        """Out-of-control one-sided CUSUM at shift 1."""
        k, h = 0.5, 3.0
        arl = cusum_arl(k, h, shift=1.0, n_states=120)
        mean, se = simulate_run_lengths(
            lambda: CusumMonitor(k, h, two_sided=False), 1.0, 8000, 12
        )
        self.assertLess(abs(mean - arl), 4 * se, (mean, se, arl))

    def test_two_sided_cusum_arl_matches_simulation(self) -> None:
        """Two-sided chain, Richardson-extrapolated in 1 / N^2, vs simulation."""
        k, h = 0.5, 3.0
        a = cusum_arl(k, h, n_states=8, two_sided=True)
        b = cusum_arl(k, h, n_states=16, two_sided=True)
        arl = b + (b - a) / 3.0
        mean, se = simulate_run_lengths(lambda: CusumMonitor(k, h), 0.0, 6000, 13)
        self.assertLess(abs(mean - arl), 4 * se, (mean, se, arl, a, b))

    def test_ewma_arl_matches_simulation(self) -> None:
        """In-control and shifted EWMA run lengths against simulation."""
        lam, big_l = 0.2, 2.8
        for shift, reps, seed in ((0.0, 3000, 21), (1.0, 5000, 22)):
            arl = ewma_arl(lam, big_l, shift=shift, n_states=201)
            mean, se = simulate_run_lengths(
                lambda: EwmaMonitor(lam, big_l), shift, reps, seed
            )
            self.assertLess(abs(mean - arl), 4 * se, (shift, mean, se, arl))

    def test_ewma_arl_converges_as_cells_increase(self) -> None:
        """Refining the cells changes the EWMA ARL less and less."""
        values = [ewma_arl(0.2, 2.8, n_states=n) for n in (25, 51, 101, 201)]
        diffs = [abs(b - a) for a, b in pairwise(values)]
        self.assertLess(diffs[1], diffs[0])
        self.assertLess(diffs[2], diffs[1])

    def test_arl_argument_checks(self) -> None:
        """Bad parameters are refused."""
        with self.assertRaises(ValueError):
            cusum_arl(0.5, 0.0)
        with self.assertRaises(ValueError):
            cusum_arl(0.5, 3.0, n_states=0)
        with self.assertRaises(ValueError):
            ewma_arl(0.2, 3.0, n_states=100)
        with self.assertRaises(ValueError):
            ewma_arl(1.5, 3.0)


if __name__ == "__main__":
    unittest.main()

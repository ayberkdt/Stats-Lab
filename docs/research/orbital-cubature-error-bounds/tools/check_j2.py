"""Attribute the J2 excess of the directional orbit cubature line error.

Usage (from the repository root; NumPy, two to four minutes)::

    python docs/research/orbital-cubature-error-bounds/tools/check_j2.py
    python docs/research/orbital-cubature-error-bounds/tools/check_j2.py --output P

For the three J2 cases of the ADR-0395 benchmark (3 km and 1 km for 100
periods, 10 km for 20 periods), the line part of the directional rule is
evaluated with ``m`` Gauss-Hermite points along the whitened semi-major-axis
gradient and compared with ``m = 61``. Each mechanism candidate is isolated:

* the error normaliser: the two-body line function measured in the J2
  reference covariance (directional rule ``m = 31``, degree five, RK4 with J2)
  instead of the two-body covariance;
* secular J2 rates: two-body motion plus the first-order secular rates of the
  node, perigee and mean anomaly (closed form);
* osculating against mean semi-major axis: the direction from the gradient of
  the total energy including the J2 potential (3 km case);
* J2 short-period harmonics: the whitened harmonic amplitudes of the nominal J2
  orbit (windowed spectrum of 24 periods, nodal precession removed) in the
  triangle sum ``sum_k A_k |E_m(k D)|`` and in Theorem 1 of the note. The
  two-body triangle sum of ``check_bound.py`` is reported for comparison.

A last section scales J2 and the eccentricity and reports the raw harmonic
amplitudes (km) of the nominal orbit.

References:
    [EQ-MEAS-FUS-156], [EQ-AERO-ORBUQ-001]; the note
    ``docs/research/orbital-cubature-error-bounds/README.md``, section 9.

"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_bound as cb  # noqa: E402

from uncertis.measurement import directional_gaussian_rule  # noqa: E402

bench = cb.bench
CASES = ((3.0, 100), (1.0, 100), (10.0, 20))
LINE_M = (7, 11, 15, 19, 23, 31)
SPAN_PERIODS = 24
STEPS = 400


def initial(e: float = 0.01) -> np.ndarray:
    """Return the benchmark initial state for eccentricity ``e``."""
    return bench.elements_to_state(bench.A0, e, *cb.ANGLES, 0.0)


def cholesky_of_j2_covariance(sigma: float, periods: int) -> np.ndarray:
    """Return the Cholesky factor of the J2 reference covariance."""
    mean = initial()
    chol = np.diag([sigma] * 3 + [sigma * 1e-3] * 3)
    gvec = bench.whitened_direction(mean, chol)
    rule = directional_gaussian_rule(tuple(gvec), 31, 5)
    _, cov = bench.moments(
        rule.points, rule.weights, mean, chol, bench.rk4_j2, periods * bench.PERIOD
    )
    return np.linalg.cholesky(cov)


def line_errors(
    prop, direction: np.ndarray, sigma: float, periods: int, lref: np.ndarray
) -> list[float]:
    """Return line errors for ``LINE_M`` against ``m = 61`` in ``lref``."""
    mean = initial()
    chol = np.diag([sigma] * 3 + [sigma * 1e-3] * 3)
    rules = [cb.gauss_hermite(m) for m in (*LINE_M, 61)]
    nodes = np.concatenate([x for x, _ in rules])
    y = prop(mean[:, None] + chol @ np.outer(direction, nodes), periods * bench.PERIOD)
    means, start = [], 0
    for x, w in rules:
        means.append(y[:, start : start + len(x)] @ w)
        start += len(x)
    return [
        float(np.linalg.norm(np.linalg.solve(lref, mu - means[-1])))
        for mu in means[:-1]
    ]


def _elements(x: np.ndarray) -> tuple[np.ndarray, ...]:
    """Return ``a, e, i, raan, argp, M`` of states ``x`` (6, N)."""
    r, v = x[:3], x[3:]
    rn = np.linalg.norm(r, axis=0)
    a = 1.0 / (2.0 / rn - np.sum(v * v, axis=0) / bench.MU)
    h = np.cross(r.T, v.T).T
    hn = np.linalg.norm(h, axis=0)
    ev = np.cross(v.T, h.T).T / bench.MU - r / rn
    e = np.linalg.norm(ev, axis=0)
    inc = np.arccos(h[2] / hn)
    node = np.stack([-h[1], h[0], np.zeros_like(h[0])])
    raan = np.arctan2(node[1], node[0])
    argp = np.arctan2(
        np.sum(np.cross(node.T, ev.T).T * h, 0) / hn, np.sum(node * ev, 0)
    )
    nu = np.arctan2(np.sum(np.cross(ev.T, r.T).T * h, 0) / hn, np.sum(ev * r, 0))
    ecc = 2.0 * np.arctan(np.sqrt((1 - e) / (1 + e)) * np.tan(nu / 2))
    return a, e, inc, raan, argp, ecc - e * np.sin(ecc)


def secular_j2(x: np.ndarray, t: float) -> np.ndarray:
    """Propagate with two-body motion plus first-order secular J2 rates."""
    a, e, inc, raan, argp, m0 = _elements(x)
    n = np.sqrt(bench.MU / a**3)
    k = bench.J2 * (bench.RE / (a * (1 - e * e))) ** 2
    nbar = n * (1 + 0.75 * k * np.sqrt(1 - e * e) * (3 * np.cos(inc) ** 2 - 1))
    argp_rate = 0.75 * n * k * (5 * np.cos(inc) ** 2 - 1)
    raan_rate = -1.5 * n * k * np.cos(inc)
    return np.array(
        [
            bench.elements_to_state(
                a[j],
                e[j],
                inc[j],
                raan[j] + raan_rate[j] * t,
                argp[j] + argp_rate[j] * t,
                m0[j] + nbar[j] * t,
            )
            for j in range(x.shape[1])
        ]
    ).T


def energy(x: np.ndarray) -> float:
    """Return the specific energy including the J2 potential."""
    r, v = x[:3], x[3:]
    rn = float(np.linalg.norm(r))
    p2 = 1.5 * (r[2] / rn) ** 2 - 0.5
    return (
        float(v @ v) / 2
        - bench.MU / rn
        + bench.MU * bench.J2 * bench.RE**2 * p2 / rn**3
    )


def energy_direction(chol: np.ndarray) -> np.ndarray:
    """Return the unit whitened gradient of the total energy."""
    mean = initial()
    step = np.array([1e-3] * 3 + [1e-6] * 3)
    grad = np.zeros(6)
    for i in range(6):
        d = np.zeros(6)
        d[i] = step[i]
        grad[i] = (energy(mean + d) - energy(mean - d)) / (2 * step[i])
    g = chol.T @ grad
    return g / np.linalg.norm(g)


def _trajectory(x0: np.ndarray) -> np.ndarray:
    """Return RK4 samples of ``SPAN_PERIODS`` periods, ``STEPS`` per period."""
    h = bench.PERIOD / STEPS
    s = x0[:, None].copy()
    out = []
    for _ in range(SPAN_PERIODS * STEPS):
        out.append(s[:, 0].copy())
        k1 = bench._accel(s)
        k2 = bench._accel(s + 0.5 * h * k1)
        k3 = bench._accel(s + 0.5 * h * k2)
        k4 = bench._accel(s + h * k3)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.array(out).T


def spectrum(
    samples: np.ndarray, e: float, transform: np.ndarray, kmax: int = 8
) -> np.ndarray:
    """Return harmonic amplitudes ``|transform x_k|`` of a sampled orbit.

    Nodal precession is removed by a rotation about ``z``; a Gaussian window
    (standard deviation one twelfth of the span) suppresses leakage.

    """
    n = samples.shape[1]
    h = bench.PERIOD / STEPS
    tt = (np.arange(n) - n / 2) * h
    p = bench.A0 * (1 - e * e)
    n0 = math.sqrt(bench.MU / bench.A0**3)
    rate = -1.5 * n0 * bench.J2 * (bench.RE / p) ** 2 * math.cos(cb.ANGLES[0])
    c, s = np.cos(-rate * tt), np.sin(-rate * tt)
    x = samples.copy()
    for o in (0, 3):
        x[o], x[o + 1] = (
            c * samples[o] - s * samples[o + 1],
            s * samples[o] + c * (samples[o + 1]),
        )
    z = transform @ x
    w = np.exp(-0.5 * (tt / (n * h / 12)) ** 2)
    f = np.fft.rfft(z * w, axis=1) / w.sum()
    amps = []
    for k in range(1, kmax + 1):
        j = k * SPAN_PERIODS
        seg = np.linalg.norm(np.abs(f[:, j - 3 : j + 4]), axis=0)
        amps.append(2.0 * float(seg.max()))
    return np.array(amps)


def j2_drift(direction: np.ndarray, chol: np.ndarray, periods: int) -> float:
    """Return ``-d lambda_final / ds``, lambda = perigee argument + mean anomaly."""
    mean = initial()
    pts = mean[:, None] + chol @ np.outer(direction, [-0.5, 0.5])
    _, _, _, _, argp, m0 = _elements(bench.rk4_j2(pts, periods * bench.PERIOD))
    lam = argp + m0
    return float(-np.angle(np.exp(1j * (lam[1] - lam[0]))))


def attribution() -> list[dict]:
    """Return line errors per mechanism and the J2 harmonic model per case."""
    stored = json.loads(cb.STORED.read_text(encoding="utf-8"))
    rows = []
    for sigma, periods in CASES:
        case = cb.Case(sigma, sigma * 1e-3, periods, 0.01)
        lj2 = cholesky_of_j2_covariance(sigma, periods)
        t = periods * bench.PERIOD
        x_end = bench.rk4_j2(initial()[:, None], t)[:, 0]
        amp = spectrum(_trajectory(x_end), 0.01, np.linalg.inv(lj2))
        d_j2 = j2_drift(case.u, case.chol, periods)
        k = np.arange(1, len(amp) + 1)
        series = {
            "two_body_2b_cov": line_errors(
                bench.kepler, case.u, sigma, periods, case.lref
            ),
            "two_body_j2_cov": line_errors(bench.kepler, case.u, sigma, periods, lj2),
            "secular_j2_j2_cov": line_errors(secular_j2, case.u, sigma, periods, lj2),
            "j2_j2_cov": line_errors(bench.rk4_j2, case.u, sigma, periods, lj2),
        }
        if sigma == 3.0:
            series["j2_energy_direction_j2_cov"] = line_errors(
                bench.rk4_j2, energy_direction(case.chol), sigma, periods, lj2
            )
        res = next(
            r
            for r in stored["moments"]
            if r["dynamics"] == "j2"
            and r["sigma_position_km"] == sigma
            and r["periods"] == periods
        )
        stored_rows = {r["rule"]: r["mean_error"] for r in res["rules"]}
        for i, m in enumerate(LINE_M):
            row = {
                "sigma_position_km": sigma,
                "periods": periods,
                "drift_two_body": case.drift,
                "drift_j2": d_j2,
                "m": m,
            }
            row.update({name: values[i] for name, values in series.items()})
            beta = k * d_j2
            row["j2_harmonic_triangle"] = float(
                amp @ np.abs(cb.quadrature_error(beta, m))
            )
            row["j2_harmonic_bound"] = float(amp @ cb.bound_b(beta, m))
            row["two_body_triangle_2b_cov"] = case.line_model(m)[1]
            row["stored_j2"] = stored_rows.get(
                f"directional-{m}-5",
                stored_rows.get(f"directional-{m}-3", float("nan")),
            )
            rows.append(row)
        for kk, a in zip(k, amp, strict=True):
            rows.append(
                {
                    "sigma_position_km": sigma,
                    "periods": periods,
                    "harmonic": int(kk),
                    "j2_amplitude_j2_cov": float(a),
                }
            )
    return rows


def scaling() -> list[dict]:
    """Return raw position harmonic amplitudes (km) for scaled J2 and e."""
    rows = []
    j2 = bench.J2
    try:
        for e, scale in (
            (0.01, 0.0),
            (0.01, 0.25),
            (0.01, 1.0),
            (0.01, 4.0),
            (0.001, 0.0),
            (0.001, 1.0),
        ):
            bench.J2 = j2 * scale
            amp = spectrum(_trajectory(initial(e)), e, np.eye(6)[:3], kmax=6)
            row = {"e": e, "j2_scale": scale}
            row.update({f"k{k}_km": float(a) for k, a in enumerate(amp, start=1)})
            rows.append(row)
    finally:
        bench.J2 = j2
    return rows


def main() -> None:
    """Run the attribution and the scaling test; optionally write JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    out = {"attribution": attribution(), "scaling": scaling()}
    for name, rows in out.items():
        print(f"\n== {name} ==")
        for r in rows:
            print(
                " | ".join(
                    f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in r.items()
                )
            )
    if args.output is not None:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

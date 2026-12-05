"""Benchmark of directional positive cubature for orbit uncertainty propagation.

Usage (from the repository root; NumPy required)::

    python benchmarks/orbital_directional_cubature.py            # full, ~40 min
    python benchmarks/orbital_directional_cubature.py --smoke    # seconds, no file
    python benchmarks/orbital_directional_cubature.py --output PATH

A LEO state (``a = 7000`` km, ``e = 0.01``, ``i = 50`` deg, RAAN 30 deg,
argument of perigee 40 deg, mean anomaly 0) with a diagonal initial covariance
(``sigma_p`` km per position axis, ``sigma_v`` km/s per velocity axis) is
propagated for a whole number of periods, and the propagated mean and
covariance are computed with:

* ``positive-3/5/7``: ``uncertis.measurement.positive_gaussian_rule`` (degrees
  3, 5, 7 in six dimensions; 12, 44, 137 points);
* ``symmetric-7/9``: ``seventh_degree_rule`` and ``ninth_degree_rule`` (244,
  429 points);
* ``directional-m-k``: ``uncertis.measurement.directional_gaussian_rule`` along
  the whitened semi-major-axis gradient
  (``uncertis.engineering.aerospace.semi_major_axis_gradient``) with ``m`` Gauss-Hermite
  points and a positive degree-``k`` rule on the complement.

Errors are measured against a reference, ``directional-91-7`` (two-body) or
``directional-91-7`` with RK4 (J2); its convergence is checked against
``directional-61-7`` and against plain Monte Carlo. Mean error: the
Mahalanobis norm of the mean difference in the reference covariance; covariance
error: relative Frobenius norm.

Dynamics: two-body by Kepler's equation with f and g functions (closed form,
vectorized), and two-body plus J2 (``R_E = 6378.137`` km,
``J2 = 1.08262668e-3``) by classical RK4 with 400 steps per period; the step
check (400 against 800 steps per period on the mean orbit) is reported.

Collision probability (two-body): a deterministic secondary is placed at the
nominal time of closest approach with a chosen crossing angle and zero miss;
the hard-body radius is set so that the linear estimate is about 2e-3.
Compared: Monte Carlo (each sample's closest approach refined by Newton
steps on ``r.v = 0``), the linearized covariance (finite-difference state
transition matrix) in ``uncertis.engineering.aerospace.collision_probability``, and the
same Gaussian formula fed with the exactly propagated mean and covariance.

Nothing here is part of ``benchmarks/run.py``; timings describe one machine
and one run.

References:
    [EQ-MEAS-FUS-156], [EQ-AERO-ORBUQ-001], [EQ-AERO-PC-001], [EQ-AERO-PC-002].
    No source was read for the benchmark design.

"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from uncertis.engineering.aerospace import (  # noqa: E402
    collision_probability,
    plane_encounter,
    semi_major_axis_gradient,
)
from uncertis.measurement import (  # noqa: E402
    directional_gaussian_rule,
    ninth_degree_rule,
    positive_gaussian_rule,
    seventh_degree_rule,
)

MU = 398600.4418
RE = 6378.137
J2 = 1.08262668e-3
A0 = 7000.0
PERIOD = 2.0 * math.pi * math.sqrt(A0**3 / MU)
DEFAULT_OUTPUT = Path("benchmarks/results/orbital_directional_cubature.json")


def elements_to_state(a, e, i, raan, argp, m):
    """Return the Cartesian state (km, km/s) of classical elements (rad)."""
    ecc = m
    for _ in range(30):
        ecc = ecc - (ecc - e * math.sin(ecc) - m) / (1 - e * math.cos(ecc))
    nu = 2 * math.atan2(
        math.sqrt(1 + e) * math.sin(ecc / 2), math.sqrt(1 - e) * math.cos(ecc / 2)
    )
    p = a * (1 - e * e)
    r = p / (1 + e * math.cos(nu))
    rp = np.array([r * math.cos(nu), r * math.sin(nu), 0.0])
    vp = np.array(
        [-math.sqrt(MU / p) * math.sin(nu), math.sqrt(MU / p) * (e + math.cos(nu)), 0]
    )
    co, so, ci, si = math.cos(raan), math.sin(raan), math.cos(i), math.sin(i)
    cw, sw = math.cos(argp), math.sin(argp)
    rot = np.array(
        [
            [co * cw - so * sw * ci, -co * sw - so * cw * ci, so * si],
            [so * cw + co * sw * ci, -so * sw + co * cw * ci, -co * si],
            [sw * si, cw * si, ci],
        ]
    )
    return np.concatenate([rot @ rp, rot @ vp])


def kepler(x, t):
    """Propagate states ``x`` (6, N) by time ``t`` (scalar or (N,)) in two-body."""
    r, v = x[:3], x[3:]
    rn = np.linalg.norm(r, axis=0)
    a = 1.0 / (2.0 / rn - np.sum(v * v, axis=0) / MU)
    h = np.cross(r.T, v.T).T
    ev = np.cross(v.T, h.T).T / MU - r / rn
    e = np.linalg.norm(ev, axis=0)
    e0 = np.arctan2(np.sum(r * v, axis=0) / (e * np.sqrt(MU * a)), (1 - rn / a) / e)
    n = np.sqrt(MU / a**3)
    mean_anomaly = e0 - e * np.sin(e0) + n * t
    ecc = mean_anomaly.copy()
    for _ in range(50):
        ecc = ecc - (ecc - e * np.sin(ecc) - mean_anomaly) / (1 - e * np.cos(ecc))
    de = ecc - e0
    f = 1 - a / rn * (1 - np.cos(de))
    g = t - (de - np.sin(de)) / n
    rnew = f * r + g * v
    rnn = np.linalg.norm(rnew, axis=0)
    fd = -np.sqrt(MU * a) / (rn * rnn) * np.sin(de)
    gd = 1 - a / rnn * (1 - np.cos(de))
    return np.concatenate([rnew, fd * r + gd * v])


def _accel(s):
    """Two-body plus J2 derivative of states ``s`` (6, N)."""
    x, y, z = s[0], s[1], s[2]
    r2 = x * x + y * y + z * z
    r = np.sqrt(r2)
    k = -MU / (r2 * r)
    f = 1.5 * J2 * MU * RE**2 / (r2 * r2 * r)
    zz = 5 * z * z / r2
    return np.stack(
        [
            s[3],
            s[4],
            s[5],
            k * x + f * x * (zz - 1),
            k * y + f * y * (zz - 1),
            k * z + f * z * (zz - 3),
        ]
    )


def rk4_j2(x, t, steps_per_period=400):
    """Propagate states ``x`` (6, N) by time ``t`` with RK4 and J2."""
    nsteps = max(1, round(t / PERIOD * steps_per_period))
    h = t / nsteps
    s = x.copy()
    for _ in range(nsteps):
        k1 = _accel(s)
        k2 = _accel(s + 0.5 * h * k1)
        k3 = _accel(s + 0.5 * h * k2)
        k4 = _accel(s + h * k3)
        s = s + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


def moments(points, weights, mean, chol, prop, t):
    """Return the propagated mean and covariance of a rule for ``N(0, I)``."""
    z = np.asarray(points, float).T
    w = np.asarray(weights, float)
    y = prop(mean[:, None] + chol @ z, t)
    mu = y @ w
    d = y - mu[:, None]
    return mu, (d * w) @ d.T


def errors(mu, cov, mu_r, cov_r):
    """Return the Mahalanobis mean error and the relative covariance error."""
    lr = np.linalg.cholesky(cov_r)
    em = float(np.linalg.norm(np.linalg.solve(lr, mu - mu_r)))
    ec = float(np.linalg.norm(cov - cov_r) / np.linalg.norm(cov_r))
    return em, ec


def whitened_direction(mean, chol):
    """Return ``L' grad a`` (the unnormalized whitened direction)."""
    grad = np.array(semi_major_axis_gradient(tuple(mean[:3]), tuple(mean[3:]), MU))
    return chol.T @ grad


def moment_case(dynamics, sigma_p, sigma_v, periods, n_mc, seed, smoke):
    """Compare every rule on one propagation case."""
    mean = elements_to_state(A0, 0.01, *map(math.radians, (50, 30, 40)), 0.0)
    chol = np.diag([sigma_p] * 3 + [sigma_v] * 3)
    prop = kepler if dynamics == "two-body" else rk4_j2
    t = periods * PERIOD
    gvec = whitened_direction(mean, chol)
    sigma_a = float(np.linalg.norm(gvec))
    drift = 1.5 * math.sqrt(MU / A0**5) * sigma_a * t
    t0 = time.perf_counter()
    m_ref = 31 if smoke else 91
    ref_rule = directional_gaussian_rule(tuple(gvec), m_ref, 7)
    mu_r, cov_r = moments(ref_rule.points, ref_rule.weights, mean, chol, prop, t)
    chk = directional_gaussian_rule(tuple(gvec), 21 if smoke else 61, 7)
    ref_check = errors(
        *moments(chk.points, chk.weights, mean, chol, prop, t), mu_r, cov_r
    )
    rng = np.random.default_rng(seed)
    y = prop(mean[:, None] + chol @ rng.standard_normal((6, n_mc)), t)
    mc_check = errors(y.mean(axis=1), np.cov(y, bias=True), mu_r, cov_r)
    rules = {
        "positive-3": positive_gaussian_rule(6, 3),
        "positive-5": positive_gaussian_rule(6, 5),
        "positive-7": positive_gaussian_rule(6, 7),
        "symmetric-7": seventh_degree_rule(6),
        "symmetric-9": ninth_degree_rule(6),
    }
    combos = (
        ((7, 3), (15, 3)) if smoke else ((7, 3), (15, 3), (31, 3), (15, 5), (31, 5))
    )
    for m, k in combos:
        rules[f"directional-{m}-{k}"] = directional_gaussian_rule(tuple(gvec), m, k)
    rows = []
    for name, rule in rules.items():
        em, ec = errors(
            *moments(rule.points, rule.weights, mean, chol, prop, t), mu_r, cov_r
        )
        rows.append(
            {
                "rule": name,
                "points": len(rule.weights),
                "mean_error": em,
                "cov_error": ec,
            }
        )
    return {
        "dynamics": dynamics,
        "sigma_position_km": sigma_p,
        "sigma_velocity_km_s": sigma_v,
        "periods": periods,
        "drift_sd_rad": drift,
        "reference": f"directional-{m_ref}-7",
        "reference_vs_check": {"mean_error": ref_check[0], "cov_error": ref_check[1]},
        "monte_carlo": {
            "samples": n_mc,
            "mean_error": mc_check[0],
            "cov_error": mc_check[1],
            "mean_standard_error": math.sqrt(6 / n_mc),
        },
        "rules": rows,
        "seconds": time.perf_counter() - t0,
    }


def _rot(axis, angle):
    """Rotation matrix about a unit axis."""
    k = axis / np.linalg.norm(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def _gaussian_pc(rel, vel, cov3, radius):
    """Rectilinear 2-D Pc of a relative position (km) and covariance (km^2)."""
    w = vel / np.linalg.norm(vel)
    rp = rel - (rel @ w) * w
    if np.linalg.norm(rp) > 1e-12:
        e1 = rp / np.linalg.norm(rp)
    else:
        e1 = np.cross(w, [0.0, 0.0, 1.0])
        e1 /= np.linalg.norm(e1)
    basis = np.column_stack([e1, np.cross(w, e1)])
    c2 = basis.T @ cov3 @ basis * 1e6
    geo = plane_encounter(
        tuple(basis.T @ rp * 1e3), (0.5 * (c2 + c2.T)).tolist(), radius * 1e3
    )
    return collision_probability(geo).probability


def pc_case(sigma_p, sigma_v, periods, crossing_deg, n_mc, seed):
    """Monte Carlo, linear and exact-moment Gaussian Pc for one conjunction."""
    mean = elements_to_state(A0, 0.01, *map(math.radians, (50, 30, 40)), 0.0)
    chol = np.diag([sigma_p] * 3 + [sigma_v] * 3)
    cov0 = chol @ chol.T
    tstar = periods * PERIOD
    y = kepler(mean[:, None], tstar)[:, 0]
    r1, v1 = y[:3], y[3:]
    v2 = _rot(r1, math.radians(crossing_deg)) @ v1
    sec = np.concatenate([r1, v2])
    steps = np.array([1e-3] * 3 + [1e-6] * 3)
    cols = []
    for k in range(6):
        d = np.zeros(6)
        d[k] = steps[k]
        plus = kepler((mean + d)[:, None], tstar)[:, 0]
        minus = kepler((mean - d)[:, None], tstar)[:, 0]
        cols.append((plus - minus) / (2 * steps[k]))
    phi = np.column_stack(cols)
    c_lin = (phi @ cov0 @ phi.T)[:3, :3]
    unit = _gaussian_pc(np.zeros(3), v2 - v1, c_lin, 1e-3)
    radius = min(math.sqrt(2e-3 / unit) * 1e-3, 2.0)
    pc_lin = _gaussian_pc(np.zeros(3), v2 - v1, c_lin, radius)
    gvec = whitened_direction(mean, chol)
    rule = directional_gaussian_rule(tuple(gvec), 61, 7)
    mu, cov = moments(rule.points, rule.weights, mean, chol, kepler, tstar)
    pc_mom = _gaussian_pc(sec[:3] - mu[:3], sec[3:] - mu[3:], cov[:3, :3], radius)
    rng = np.random.default_rng(seed)
    hits, done = 0, 0
    while done < n_mc:
        size = min(250_000, n_mc - done)
        x0 = mean[:, None] + chol @ rng.standard_normal((6, size))
        t = np.full(size, tstar)
        for _ in range(4):
            p1 = kepler(x0, t)
            p2 = kepler(np.repeat(sec[:, None], size, axis=1), t - tstar)
            dr, dv = p2[:3] - p1[:3], p2[3:] - p1[3:]
            t = t - np.sum(dr * dv, axis=0) / np.sum(dv * dv, axis=0)
        p1 = kepler(x0, t)
        p2 = kepler(np.repeat(sec[:, None], size, axis=1), t - tstar)
        hits += int(np.sum(np.linalg.norm(p2[:3] - p1[:3], axis=0) < radius))
        done += size
    p = hits / done
    return {
        "sigma_position_km": sigma_p,
        "sigma_velocity_km_s": sigma_v,
        "periods": periods,
        "crossing_deg": crossing_deg,
        "hard_body_radius_m": radius * 1e3,
        "monte_carlo": {
            "pc": p,
            "standard_error": math.sqrt(p * (1 - p) / done),
            "samples": done,
            "hits": hits,
        },
        "linear_pc": pc_lin,
        "exact_moment_gaussian_pc": pc_mom,
    }


def main() -> None:
    """Run the benchmark and write the JSON results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    smoke = args.smoke
    step = float("nan")
    if not smoke:
        x0 = elements_to_state(A0, 0.01, *map(math.radians, (50, 30, 40)), 0.0)
        coarse = rk4_j2(x0[:, None], 20 * PERIOD, 400)
        fine = rk4_j2(x0[:, None], 20 * PERIOD, 800)
        step = float(np.abs(coarse - fine)[:3].max())
    if smoke:
        cases = [("two-body", 1.0, 1e-3, 20)]
        pcs = [(1.0, 1e-3, 5, 90.0)]
        n_mc, n_pc = 2_000, 20_000
    else:
        cases = [
            ("two-body", 1.0, 1e-3, 100),
            ("two-body", 1.0, 1e-3, 300),
            ("two-body", 10.0, 1e-2, 20),
            ("j2", 1.0, 1e-3, 100),
            ("j2", 10.0, 1e-2, 20),
            ("j2", 3.0, 3e-3, 100),
        ]
        pcs = [
            (1.0, 1e-3, 5, 90.0),
            (1.0, 1e-3, 50, 90.0),
            (1.0, 1e-3, 50, 175.0),
            (1.0, 1e-3, 50, 10.0),
            (10.0, 1e-2, 20, 175.0),
        ]
        n_mc, n_pc = 20_000, 1_000_000
    out = {
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "machine": platform.machine(),
            "system": platform.system(),
        },
        "rk4_step_check_km": float(step),
        "moments": [],
        "collision_probability": [],
    }
    for i, case in enumerate(cases):
        res = moment_case(*case, n_mc=n_mc, seed=100 + i, smoke=smoke)
        out["moments"].append(res)
        print(f"{case}: drift {res['drift_sd_rad']:.3f} rad", flush=True)
        for r in res["rules"]:
            print(
                f"   {r['rule']:>16} ({r['points']:>4}): mean {r['mean_error']:.1e}"
                f"  cov {r['cov_error']:.1e}",
                flush=True,
            )
    for i, case in enumerate(pcs):
        res = pc_case(*case, n_mc=n_pc, seed=200 + i)
        out["collision_probability"].append(res)
        mc = res["monte_carlo"]
        print(
            f"Pc {case}: MC {mc['pc']:.3e} +- {mc['standard_error']:.1e}, linear "
            f"{res['linear_pc']:.3e}, exact-moment Gaussian "
            f"{res['exact_moment_gaussian_pc']:.3e}",
            flush=True,
        )
    if not smoke:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

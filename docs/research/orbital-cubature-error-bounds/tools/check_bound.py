"""Check the a-priori error bound for directional orbit cubature (ADR-0398).

Usage (from the repository root; NumPy required, about ten seconds)::

    python docs/research/orbital-cubature-error-bounds/tools/check_bound.py
    python docs/research/orbital-cubature-error-bounds/tools/check_bound.py --output P

Sections (numbered as in ``docs/research/orbital-cubature-error-bounds/README.md``):

* ``lemmas``: numerical checks of the three ingredients of Theorem 1 (Indritz's
  inequality, ``Q_m[exp(x^2/4)] <= sqrt(2)``, and ``|E_m(beta)| <= b_m(beta)``).
* ``benchmark``: the harmonic line model, the closed-form line bound and the
  complement-floor estimate against the stored errors of
  ``benchmarks/results/orbital_directional_cubature.json``.
* ``line``: the same model against direct two-body line quadrature.
* ``harmonics``: the whitened Fourier amplitudes ``A_k`` of the nominal orbit.
* ``derivative``: Lemma 1 applied to the whole line function (it diverges).
* ``isotropic``: isotropic degree-``d`` rules against the line model with
  ``m = (d + 1) / 2``.
* ``eccentricity``: the predicted dependence on the eccentricity through
  ``rho(e)``, checked by direct two-body line quadrature.
* ``recommendation``: the smallest ``line_points`` that meets a tolerance.

Only two-body dynamics are evaluated (closed-form Kepler propagation of the
benchmark module); J2 cases are compared with their two-body counterparts and
the difference is reported, not modelled.

References:
    [EQ-MEAS-FUS-156], [EQ-AERO-ORBUQ-001]; Indritz (1961); the Gauss
    quadrature remainder and the Hermite-Genocchi formula (Davis and
    Rabinowitz 1984). Literature register: the README, section 7.

"""

from __future__ import annotations

import argparse
import json
import math
import sys
from functools import cache
from pathlib import Path

import numpy as np
from numpy.polynomial.hermite_e import hermegauss, hermeval

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

import orbital_directional_cubature as bench  # noqa: E402

from uncertis.measurement import directional_gaussian_rule  # noqa: E402

STORED = ROOT / "benchmarks" / "results" / "orbital_directional_cubature.json"
ANGLES = tuple(math.radians(v) for v in (50.0, 30.0, 40.0))
REFERENCE_M = 41
HARMONICS = 256


_HALF_LGAMMA = 0.5 * np.array([math.lgamma(k + 1.0) for k in range(4200)])


@cache
def gauss_hermite(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the probabilists' Gauss-Hermite rule with weights summing to one."""
    x, w = hermegauss(m)
    return x, w / w.sum()


def quadrature_error(beta: np.ndarray, m: int) -> np.ndarray:
    """Return ``E_m(beta) = Q_m[exp(i beta S)] - exp(-beta^2 / 2)`` (real)."""
    x, w = gauss_hermite(m)
    return np.cos(np.outer(beta, x)) @ w - np.exp(-0.5 * beta**2)


def bound_b1(beta: np.ndarray, m: int) -> np.ndarray:
    """Return ``m! beta^(2m) / (2m)!`` (Lemma 1)."""
    logc = math.lgamma(m + 1) - math.lgamma(2 * m + 1)
    return np.exp(logc + 2 * m * np.log(np.maximum(beta, 1e-300)))


def bound_b2(beta: np.ndarray, m: int) -> np.ndarray:
    """Return ``sqrt(2) exp(-beta^2/2) sum_(j>=2m) beta^j / sqrt(j!)`` (Lemma 3).

    Evaluated for ``beta <= 2 sqrt(2m + 1)`` only, where the sum is taken up to
    ``j_max = 2m + 4 beta_max^2 + 100``; beyond ``j >= 4 beta^2`` consecutive
    terms at least halve, so the tail is at most the last term, which is added.
    Larger ``beta`` returns ``inf`` (the other two bounds apply there).

    """
    out = np.full(beta.shape, np.inf)
    ok = beta <= 2.0 * math.sqrt(2.0 * m + 1.0)
    if not ok.any():
        return out
    b = beta[ok]
    j = np.arange(2 * m, 2 * m + int(4.0 * float(b.max()) ** 2) + 101)
    logt = j[None, :] * np.log(np.maximum(b, 1e-300))[:, None] - _HALF_LGAMMA[j]
    top = logt.max(axis=1)
    total = np.exp(logt - top[:, None]).sum(axis=1) + np.exp(logt[:, -1] - top)
    out[ok] = math.sqrt(2.0) * np.exp(-0.5 * b**2 + top + np.log(total))
    return out


def bound_b(beta: np.ndarray, m: int) -> np.ndarray:
    """Return ``b_m(beta)``, the minimum of the three bounds of Theorem 1."""
    trivial = 1.0 + np.exp(-0.5 * beta**2)
    return np.minimum(np.minimum(bound_b1(beta, m), bound_b2(beta, m)), trivial)


def strip_rho(e: float) -> float:
    """Return ``rho(e) = arccosh(1/e) - sqrt(1 - e^2)`` (Kepler singularity)."""
    return math.acosh(1.0 / e) - math.sqrt(1.0 - e * e)


def sma_hessian(x: np.ndarray) -> np.ndarray:
    """Return the Hessian of ``a(r, v) = 1 / (2/|r| - |v|^2/mu)`` (closed form)."""
    r, v = x[:3], x[3:]
    rn = float(np.linalg.norm(r))
    a = 1.0 / (2.0 / rn - float(v @ v) / bench.MU)
    gw = np.concatenate([-2.0 * r / rn**3, -2.0 * v / bench.MU])
    hw = np.zeros((6, 6))
    hw[:3, :3] = 2.0 * (3.0 * np.outer(r, r) / rn**5 - np.eye(3) / rn**3)
    hw[3:, 3:] = -2.0 * np.eye(3) / bench.MU
    return 2.0 * a**3 * np.outer(gw, gw) - a**2 * hw


def eccentricity_vector(x: np.ndarray) -> np.ndarray:
    """Return the eccentricity vector of a state (km, km/s)."""
    r, v = x[:3], x[3:]
    return np.cross(v, np.cross(r, v)) / bench.MU - r / np.linalg.norm(r)


class Case:
    """One two-body propagation case with its reference moments and harmonics."""

    def __init__(self, sigma_p: float, sigma_v: float, periods: float, e: float):
        """Set up the state, the direction, the reference and the harmonics."""
        self.e = e
        self.t = periods * bench.PERIOD
        self.mean = bench.elements_to_state(bench.A0, e, *ANGLES, 0.0)
        self.chol = np.diag([sigma_p] * 3 + [sigma_v] * 3)
        self.gvec = bench.whitened_direction(self.mean, self.chol)
        self.sigma_a = float(np.linalg.norm(self.gvec))
        self.u = self.gvec / self.sigma_a
        n0 = math.sqrt(bench.MU / bench.A0**3)
        self.drift = 1.5 * n0 / bench.A0 * self.sigma_a * self.t
        ref = directional_gaussian_rule(tuple(self.gvec), REFERENCE_M, 7)
        _, cov = bench.moments(
            ref.points, ref.weights, self.mean, self.chol, bench.kepler, self.t
        )
        self.lref = np.linalg.cholesky(cov)
        grid = 2.0 * math.pi * np.arange(HARMONICS) / HARMONICS
        orbit = np.array(
            [bench.elements_to_state(bench.A0, e, *ANGLES, mm) for mm in grid]
        ).T
        coeff = np.fft.fft(orbit, axis=1) / HARMONICS
        self.k = np.arange(1, HARMONICS // 2)
        self.white = np.linalg.solve(self.lref, coeff[:, 1 : HARMONICS // 2])
        self.amp = 2.0 * np.linalg.norm(self.white, axis=0)
        self.phase = (n0 * self.t) % (2.0 * math.pi)
        self.ref_line = self._line_mean(91)
        step = self.chol @ self.u * 1e-3
        de = eccentricity_vector(self.mean + step) - eccentricity_vector(
            self.mean - step
        )
        self.gamma_e = float(np.linalg.norm(de) / 2e-3 / e)

    def _line_mean(self, m: int) -> np.ndarray:
        """Return the ``m``-point Gauss-Hermite mean of the state on the line."""
        x, w = gauss_hermite(m)
        y = bench.kepler(self.mean[:, None] + self.chol @ np.outer(self.u, x), self.t)
        return y @ w

    def line_model(self, m: int) -> tuple[float, float, float]:
        """Return the model value, its triangle sum and the closed-form bound."""
        beta = self.k * self.drift
        b = bound_b(beta, m)
        err = np.where(b < 1e-15, 0.0, quadrature_error(beta, m))
        vec = 2.0 * np.real(self.white * np.exp(1j * self.k * self.phase)) @ err
        return (
            float(np.linalg.norm(vec)),
            float(self.amp @ np.abs(err)),
            float(self.amp @ b),
        )

    def line_direct(self, m: int) -> float:
        """Return the Mahalanobis error of ``m`` line points against ``m = 91``."""
        diff = self._line_mean(m) - self.ref_line
        return float(np.linalg.norm(np.linalg.solve(self.lref, diff)))

    def derivative_remainder(self, m: int) -> float:
        """Return ``m!/(2m)! sum_k A_k (k D)^(2m)``, Lemma 1 on the whole line."""
        return float(self.amp @ bound_b1(self.k * self.drift, m))

    def complement_floor(self, degree: int) -> float:
        """Return the leading complement error ``(sqrt 2 / 8) g(D) dQ / sigma_a^2``."""
        hess = self.chol.T @ sma_hessian(self.mean) @ self.chol
        proj = np.eye(6) - np.outer(self.u, self.u)
        hyy = proj @ hess @ proj
        rule = directional_gaussian_rule(tuple(self.gvec), 1, degree)
        z = np.array(rule.points)
        q = np.einsum("ni,ij,nj->n", z, hyy, z)
        exact = np.trace(hyy) ** 2 + 2.0 * np.trace(hyy @ hyy)
        dq = abs(float(np.asarray(rule.weights) @ (q * q)) - exact)
        d2 = self.drift**2
        g = math.exp(-0.5 * d2) * d2 / -math.expm1(-d2)
        return math.sqrt(2.0) / 8.0 * g * dq / self.sigma_a**2


def lemmas() -> dict[str, float]:
    """Check Indritz's inequality, the e^(x^2/4) bound and |E_m| <= b_m."""
    x = np.linspace(-40.0, 40.0, 16001)
    worst_indritz = 0.0
    for j in range(0, 121):
        coef = np.zeros(j + 1)
        coef[j] = 1.0
        he = hermeval(x, coef)
        ratio = np.max(np.abs(he) * np.exp(-0.25 * x**2 - 0.5 * math.lgamma(j + 1)))
        worst_indritz = max(worst_indritz, float(ratio))
    worst_exp = 0.0
    for m in range(1, 101):
        xs, ws = gauss_hermite(m)
        worst_exp = max(worst_exp, float(ws @ np.exp(0.25 * xs**2)))
    worst_ratio = 0.0
    beta = np.linspace(0.05, 30.0, 600)
    for m in range(1, 61):
        err = np.abs(quadrature_error(beta, m))
        b = bound_b(beta, m)
        mask = b > 1e-13
        worst_ratio = max(worst_ratio, float(np.max(err[mask] / b[mask])))
    return {
        "max_abs_He_j_exp_over_sqrt_factorial_j_le_120": worst_indritz,
        "max_Q_m_exp_x2_over_4_m_le_100": worst_exp,
        "sqrt_2": math.sqrt(2.0),
        "max_abs_E_m_over_b_m_m_le_60": worst_ratio,
    }


def benchmark(cases: dict[tuple[float, float, float], Case]) -> list[dict]:
    """Compare model, bound and floor with the stored benchmark errors."""
    stored = json.loads(STORED.read_text(encoding="utf-8"))
    rows = []
    for res in stored["moments"]:
        key = (res["sigma_position_km"], res["sigma_velocity_km_s"], res["periods"])
        case = cases[key]
        measured = {r["rule"]: r["mean_error"] for r in res["rules"]}
        floor3 = case.complement_floor(3)
        for m, k in ((7, 3), (15, 3), (31, 3), (15, 5), (31, 5)):
            model, tri, bound = case.line_model(m)
            floor = floor3 if k == 3 else float("nan")
            rows.append(
                {
                    "dynamics": res["dynamics"],
                    "sigma_position_km": key[0],
                    "periods": key[2],
                    "drift_sd_rad": case.drift,
                    "stored_drift_sd_rad": res["drift_sd_rad"],
                    "m": m,
                    "k": k,
                    "measured": measured[f"directional-{m}-{k}"],
                    "line_model": model,
                    "line_triangle": tri,
                    "line_bound": bound,
                    "complement_floor": floor,
                    "model_plus_floor": model + (floor if k == 3 else 0.0),
                }
            )
    return rows


def line_rows(cases: dict[tuple[float, float, float], Case]) -> list[dict]:
    """Compare the line model with direct two-body line quadrature."""
    rows = []
    for key, case in cases.items():
        for m in (5, 7, 9, 11, 13, 15, 19, 23):
            model, tri, bound = case.line_model(m)
            rows.append(
                {
                    "sigma_position_km": key[0],
                    "periods": key[2],
                    "drift_sd_rad": case.drift,
                    "gamma_e": case.gamma_e,
                    "m": m,
                    "direct": case.line_direct(m),
                    "line_model": model,
                    "line_triangle": tri,
                    "line_bound": bound,
                }
            )
    return rows


def harmonic_rows(cases: dict[tuple[float, float, float], Case]) -> list[dict]:
    """Return the whitened harmonic amplitudes ``A_k`` and their ratios."""
    rows = []
    for key, case in cases.items():
        for k in range(1, 8):
            rows.append(
                {
                    "sigma_position_km": key[0],
                    "periods": key[2],
                    "k": k,
                    "amplitude": float(case.amp[k - 1]),
                    "ratio_to_next": float(case.amp[k - 1] / case.amp[k]),
                    "exp_rho": math.exp(strip_rho(case.e)),
                }
            )
    return rows


def derivative_rows(cases: dict[tuple[float, float, float], Case]) -> list[dict]:
    """Compare Lemma 1 applied to the whole line with the harmonic bound."""
    rows = []
    for key in ((1.0, 1e-3, 100), (1.0, 1e-3, 300)):
        case = cases[key]
        for m in (5, 7, 15, 31, 61):
            rows.append(
                {
                    "sigma_position_km": key[0],
                    "periods": key[2],
                    "m": m,
                    "derivative_remainder": case.derivative_remainder(m),
                    "line_bound": case.line_model(m)[2],
                    "direct": case.line_direct(m),
                }
            )
    return rows


def isotropic(cases: dict[tuple[float, float, float], Case]) -> list[dict]:
    """Compare isotropic degree-d rules with the line model at m = (d + 1) / 2."""
    stored = json.loads(STORED.read_text(encoding="utf-8"))
    rows = []
    for res in stored["moments"]:
        key = (res["sigma_position_km"], res["sigma_velocity_km_s"], res["periods"])
        case = cases[key]
        for rule, degree in (
            ("positive-3", 3),
            ("positive-5", 5),
            ("positive-7", 7),
            ("symmetric-7", 7),
            ("symmetric-9", 9),
        ):
            measured = next(r for r in res["rules"] if r["rule"] == rule)
            rows.append(
                {
                    "dynamics": res["dynamics"],
                    "sigma_position_km": key[0],
                    "periods": key[2],
                    "rule": rule,
                    "measured": measured["mean_error"],
                    "line_model_m": (degree + 1) // 2,
                    "line_model": case.line_model((degree + 1) // 2)[0],
                }
            )
    return rows


def eccentricity() -> list[dict]:
    """Check the predicted eccentricity dependence on the 1 km, 300-period case."""
    rows = []
    for e in (0.001, 0.01, 0.1):
        case = Case(1.0, 1e-3, 300, e)
        for m in (7, 11, 15, 19, 23):
            model, _, bound = case.line_model(m)
            rows.append(
                {
                    "e": e,
                    "rho": strip_rho(e),
                    "drift_sd_rad": case.drift,
                    "gamma_e": case.gamma_e,
                    "m": m,
                    "direct": case.line_direct(m),
                    "line_model": model,
                    "line_bound": bound,
                }
            )
    return rows


def template_amplitudes(rho: float, scale: float = 10.0) -> np.ndarray:
    """Return ``A_1 = A_2 = scale``, ``A_k = scale exp(-rho (k - 2))`` for k >= 3."""
    k = np.arange(1, 129)
    return np.where(k <= 2, scale, scale * np.exp(-rho * (k - 2.0)))


def recommendation() -> list[dict]:
    """Return the smallest m <= 100 meeting a tolerance, from model and bound."""
    rows = []
    k = np.arange(1, 129)
    for e in (0.001, 0.01, 0.1):
        rho = strip_rho(e)
        amp = template_amplitudes(rho)
        for tol in (1e-6, 1e-8):
            for drift in (0.1, 0.25, 0.37, 0.5, 0.75, 1.0, 1.12, 1.5, 2.0, 3.0):
                beta = k * drift
                m_model = m_bound = None
                for m in range(1, 101):
                    b = bound_b(beta, m)
                    err = np.where(b < 1e-15, 0.0, np.abs(quadrature_error(beta, m)))
                    if m_model is None and amp @ err <= tol:
                        m_model = m
                    if m_bound is None and amp @ b <= tol:
                        m_bound = m
                    if m_model is not None and m_bound is not None:
                        break
                big_k = 2.0 + math.log(10.0 / tol) / rho
                rows.append(
                    {
                        "e": e,
                        "tol": tol,
                        "drift_sd_rad": drift,
                        "m_model": m_model,
                        "m_bound": m_bound,
                        "rule_of_thumb": math.ceil(0.5 * (big_k * drift) ** 2),
                    }
                )
    return rows


def _fmt(v: object) -> str:
    """Format one table cell."""
    if isinstance(v, float):
        return "nan" if math.isnan(v) else f"{v:.3g}" if abs(v) >= 1e-3 else f"{v:.2e}"
    return str(v)


def _print(title: str, rows: list[dict]) -> None:
    """Print rows as a plain table."""
    print(f"\n== {title} ==")
    if not rows:
        return
    keys = list(rows[0])
    print(" | ".join(keys))
    for r in rows:
        print(" | ".join(_fmt(r[c]) for c in keys))


def main() -> None:
    """Run every check and optionally write the results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    keys = [(1.0, 1e-3, 100), (1.0, 1e-3, 300), (10.0, 1e-2, 20), (3.0, 3e-3, 100)]
    cases = {key: Case(*key, 0.01) for key in keys}
    out = {
        "lemmas": lemmas(),
        "strip_rho_e_0_01": strip_rho(0.01),
        "benchmark": benchmark(cases),
        "line": line_rows(cases),
        "harmonics": harmonic_rows(cases),
        "derivative": derivative_rows(cases),
        "isotropic": isotropic(cases),
        "eccentricity": eccentricity(),
        "recommendation": recommendation(),
    }
    print("== lemmas ==")
    for name, value in out["lemmas"].items():
        print(f"{name}: {value:.6g}")
    for name in (
        "benchmark",
        "line",
        "harmonics",
        "derivative",
        "isotropic",
        "eccentricity",
        "recommendation",
    ):
        _print(name, out[name])
    if args.output is not None:
        args.output.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

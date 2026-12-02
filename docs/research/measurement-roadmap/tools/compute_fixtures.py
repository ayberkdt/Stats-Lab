"""Compute the oracle fixtures cited by the roadmap and check them independently.

Usage: python -I tools/compute_fixtures.py <roadmap_dir>

Writes data/fixtures.json. Every fixture records its inputs, the oracle
values, how they were obtained and an independent check (closed form against
simulation, two different algebraic routes, exact enumeration against an
approximation, or a published value). A fixture whose independent check fails
is written with "check": "FAILED" and the script exits with code 1.

Development-only oracle: uses numpy and scipy. The library under development
must not import this file; its tests copy the numbers with the fixture ID.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import integrate, optimize, special, stats

FIX: list[dict] = []
FAILED: list[str] = []


def r(x, n=10):
    """Round to n significant digits for the record (display only)."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [r(v, n) for v in np.asarray(x).tolist()]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    if x == 0 or not math.isfinite(x):
        return x
    return float(f"{x:.{n}g}")


# Printed values in a published source that independent computation does not reproduce. Each entry is a short
# statement; the fixture note gives the computation. build_docs.py reads this field, not keywords in the notes.
DISCREPANCY = {
    "FX-03-TN1900-E3": "the statement that conventional propagation also gives u = 1.11 mPa s (first order gives 1.03)",
    "FX-06-NIST-NESTED": "the level-1 standard deviations (0.974 times the RMS values the data file gives)",
    "FX-05-GUM5-EX1": "the final pH 7.0109, u = 0.0041 under the stated independence (0.0032), the swapped inputs of "
                      "1.10.2.2 and the resolution unit",
    "FX-03-GUM5-EX4": "y(H2O) 0.379 (computed 0.3887), u(CO2) 5 (computed 3.96) and three output correlations; no "
                      "matrix inside the rounding box of the printed correlations is singular",
    "FX-03-GUM5-EX7": "the 49 % contribution of Table 7.4 (48.3 % unrounded) and the GUF2 last digit",
    "FX-05-GUM5-EX9": "the printed WLS interval uses nu = 14 while formula (9.9) gives 13.3",
    "FX-06-GUM5-EX12": "likelihood (12.5) is the marginal law, not the joint likelihood of the fitted model; the posterior mode",
    "FX-03-GUM5-EX14": "clause 14.3.4 assigns the two largest linearization differences to the wrong sides",
    "FX-03-GUM5-EX15": "the Monte Carlo and GUF rows use different inputs (t scale s against s/sqrt(6))",
    "FX-03-GUM-H2": "u(X) = 0.295 in Table H.3 (approach 1 gives 0.2956; Table H.4 is reproduced exactly)",
    "FX-06-GUM-H5": "F = 2.25 computed from rounded standard deviations (2.262 unrounded)",
    "FX-03-GUM-H4": "the approach-1 relative uncertainty 1.93e-2 (computed 1.94e-2)",
    "FX-02-GUM-H6": "the text labels the variance (x z')^2/24 = 0.0122 with the value 0.11 of its square root",
    "FX-06-TN1900-E21": "the text names HUST-07 for the correlation 0.234; the data and the reproduction use HUST-09",
    "FX-13-TN1900-E19": "the Wald interval quoted as an odds reduction of 26 % to 163 % (the Wald interval on the log "
                        "odds ratio gives 3 % to 77 %)",
    "FX-03-GUM5-EX5": "equation (5.11) prints the coefficient 18 where (5.7) gives 10, so the idealized bound sqrt(3) "
                      "of 5.4.14 should be sqrt(5/3)",
    "FX-05-TN1900-E27": "the 95 % bootstrap interval 360-460 m/s (exact percentile interval 326-484 m/s); the 95 % "
                        "Fieller and profile-likelihood sets for v50 are unbounded",
    "FX-06-TN1900-E12": "the weighted-average u printed as 0.011 in the text (0.0073; Exhibit 19 gives 0.007), nu* "
                        "51.76 (computed 51.98), and the bootstrap u 0.01283 (0.0113 from the described construction)",
    "FX-06-TN1900-E10": "the interval 32.3-34.9 ng/g printed with the DerSimonian-Laird u = 0.75 is the REML interval "
                        "(u = 0.65); DerSimonian-Laird gives 32.1-35.1",
    "FX-03-TN1900-E4": "the printed airspeed 40.64 m/s follows from sqrt(Delta R T / p); the stated equation with the "
                       "factor 2 gives 57.48 m/s",
    "FX-03-TN1900-E26": "the angle standard deviations are printed in degrees but are the values in radians",
    "FX-03-TN1900-E8-E9": "E9 states the triangular volume SD as 0.7 mL; the result reproduces only with 0.07 mL",
    "FX-06-TN1900-E30": "the Monte Carlo step labels tau-hat = 0.019 as tau-hat^2; the printed interval reproduces with "
                        "tau-hat^2 = 0.00036",
    "FX-13-TN1900-E33": "the atomic weights 1.0079837 and 1.0079813 (computed 1.0079843 and 1.0079791); the procedure "
                        "swaps the 1H and 2H fraction labels",
    "FX-06-TN1900-E28": "the standard deviations of dimensionless relative errors are given in eV",
    "FX-03-JCGM102-RX": "NOTE 2 of 9.4.2.3 calls the correlation matrix of line 1 of Table 11 not positive definite; as "
                        "printed it is positive definite (line 2 and the three-decimal value 0.993 are not)",
    "FX-05-TN1900-E18": "the calibration-only u(c) = 0.12 umol/mol is inconsistent with the final 0.20 (computed 0.058)",
    "FX-05-GUM5-EX13": "JCGM 102 9.5.2.6 prints the sensitivity R0 theta^2 as 4.01 ohm C^2 instead of 4.01e4",
    "FX-05-GUM5-EX11": "the information criteria of Table 11.1 are about half of what the formulas of 11.3.9 give; the "
                       "Monte Carlo estimate 65.4 of 11.5.5 is repeated as 65.0 in 11.6.1",
}


def add(fid, wp, title, inputs, outputs, method, check, ok, evidence, note=""):
    entry = {
        "id": fid,
        "wp": wp,
        "title": title,
        "inputs": inputs,
        "outputs": outputs,
        "method": method,
        "independent_check": check,
        "check": "passed" if ok else "FAILED",
        "evidence": evidence,
    }
    if note:
        entry["note"] = note
    if fid in DISCREPANCY:
        entry["source_discrepancy"] = DISCREPANCY[fid]
    FIX.append(entry)
    if not ok:
        FAILED.append(fid)


RNG = np.random.default_rng(20261202)


def mc_mean_se(samples):
    samples = np.asarray(samples, float)
    return samples.mean(), samples.std(ddof=1) / math.sqrt(samples.size)


# ---------------------------------------------------------------- 02
def fx02():
    A = np.array([[1, 0, 1], [0, 1, 1]], float)  # z = x + b + e, sources (e1, e2, b)
    S = np.diag([1.0, 1.0, 4.0])
    cov = A @ S @ A.T
    d = np.array([1.0, -1.0])
    m = np.array([0.5, 0.5])
    vd, vm = d @ cov @ d, m @ cov @ m
    n = 400_000
    b = RNG.normal(0, 2, n)
    z = np.stack([b + RNG.normal(0, 1, n), b + RNG.normal(0, 1, n)])
    emp = np.cov(z)
    # MCSE of a sample covariance entry for Gaussian data: sqrt((s_ii s_jj + s_ij^2)/n)
    mcse = np.sqrt((np.outer(np.diag(cov), np.diag(cov)) + cov**2) / n)
    ok = np.all(np.abs(emp - cov) < 4 * mcse) and vd == 2 and vm == 4.5
    add("FX-02-SHARED-REF", "02", "Shared reference source: covariance, difference and mean",
        {"model": "z_i = x_i + b + e_i", "var_b": 4, "var_e": 1},
        {"cov": cov.tolist(), "var_difference": vd, "var_mean": vm, "var_mean_if_independent_assumed": 2.5},
        "linear propagation A Sigma_s A^T",
        f"Monte Carlo n={n}: empirical covariance {r(emp, 5)} within 4 MCSE of closed form", bool(ok), "analytic")

    # unit conversion: Pa -> kPa and degC -> K
    cov_pa = np.array([[250.0**2, 0.6 * 250 * 400], [0.6 * 250 * 400, 400.0**2]])
    D = np.diag([1e-3, 1e-3])
    cov_kpa = D @ cov_pa @ D.T
    add("FX-02-UNIT-COV", "02", "Covariance under a change of unit (scale only, offset excluded)",
        {"cov_Pa2": cov_pa.tolist(), "Pa_to_kPa": 1e-3, "degC_to_K": "x + 273.15", "example_mean_degC": 20,
         "example_variance_K2": 0.04},
        {"cov_kPa2": r(cov_kpa), "corr_unchanged": r(cov_kpa[0, 1] / math.sqrt(cov_kpa[0, 0] * cov_kpa[1, 1])),
         "degC_mean_20_to_K": 293.15, "degC_variance_0.04_to_K": 0.04},
        "D Sigma D^T with D = diag(scales)",
        "correlation 0.6 is invariant under positive scaling", abs(cov_kpa[0, 1] / math.sqrt(cov_kpa[0, 0] * cov_kpa[1, 1]) - 0.6) < 1e-12,
        "analytic")

    # meaningfulness counterexample
    A_ = np.array([1, 1, 5])
    B_ = np.array([2, 2, 2])
    f = {1: 1, 2: 2, 5: 3}
    Af = np.array([f[v] for v in A_])
    Bf = np.array([f[v] for v in B_])
    flip = (A_.mean() > B_.mean()) and (Af.mean() < Bf.mean())
    med_same = (np.median(A_) < np.median(B_)) == (np.median(Af) < np.median(Bf))
    add("FX-02-ORDINAL-FLIP", "02", "Mean order flips under a strictly increasing relabelling; median order does not",
        {"A": A_.tolist(), "B": B_.tolist(), "map": {"1": 1, "2": 2, "5": 3}},
        {"mean_A": r(A_.mean()), "mean_B": 2.0, "mean_A_mapped": r(Af.mean()), "mean_B_mapped": 2.0,
         "median_A": 1.0, "median_B": 2.0},
        "direct enumeration", "mean order reverses, median order preserved", bool(flip and med_same), "analytic")


# ---------------------------------------------------------------- 03
def fx03():
    mu, s = 1.0, 0.5
    mean2, var2 = mu**2 + s**2, 4 * mu**2 * s**2 + 2 * s**4
    x = RNG.normal(mu, s, 1_000_000)
    y = x**2
    m_hat, m_se = mc_mean_se(y)
    v_hat = y.var(ddof=1)
    v_se = math.sqrt((np.mean((y - y.mean()) ** 4) - v_hat**2) / y.size)
    ok = abs(m_hat - mean2) < 4 * m_se and abs(v_hat - var2) < 4 * v_se
    add("FX-03-SQUARE", "03", "y = x^2 with Gaussian x: exact moments vs first-order GUM",
        {"mu": mu, "sigma": s},
        {"mean_exact": mean2, "var_exact": var2, "mean_first_order": 1.0, "var_first_order": 1.0,
         "var_second_order_taylor": var2},
        "moments of a noncentral chi-square; second-order Taylor exact for a quadratic",
        f"MC 1e6: mean {r(m_hat, 6)} (MCSE {r(m_se, 2)}), var {r(v_hat, 6)} (MCSE {r(v_se, 2)})", bool(ok), "analytic")

    xv, ux = 4.0, 0.1
    yv = math.sqrt(xv)
    dydx = 1 / (2 * yv)
    sol = optimize.brentq(lambda t: t * t - xv, 0.1, 10)
    h = 1e-6
    fd = (math.sqrt(xv + h) - math.sqrt(xv - h)) / (2 * h)
    add("FX-03-IMPLICIT", "03", "Implicit model y^2 = x on the branch y > 0",
        {"x": xv, "u_x": ux}, {"y": yv, "dy_dx": dydx, "u_y": dydx * ux},
        "J = -F_y^{-1} F_x = 1/(2y)", f"root by bracketing {sol}, central difference {r(fd, 8)}",
        abs(sol - 2) < 1e-12 and abs(fd - 0.25) < 1e-8, "analytic")

    c2 = stats.chi2.ppf(0.95, 2)
    zbox = stats.norm.ppf((1 + math.sqrt(0.95)) / 2)
    n = 400_000
    Z = RNG.standard_normal((n, 2))
    cov_rect = np.mean(np.all(np.abs(Z) <= 1.959963985, axis=1))
    cov_ell = np.mean((Z**2).sum(1) <= c2)
    se = math.sqrt(0.95 * 0.05 / n)
    ok = abs(cov_rect - 0.9025) < 4 * math.sqrt(0.9025 * 0.0975 / n) and abs(cov_ell - 0.95) < 4 * se
    add("FX-03-JOINT", "03", "Joint coverage of marginal 95 % intervals vs 95 % ellipse (two independent N(0,1))",
        {"dimension": 2, "p": 0.95},
        {"rectangle_coverage": 0.9025, "chi2_2_095": r(c2), "box_halfwidth_for_joint_095": r(zbox)},
        "product of independent marginal probabilities; chi-square quantile",
        f"MC n={n}: rectangle {r(cov_rect, 5)}, ellipse {r(cov_ell, 5)}", bool(ok), "analytic")

    u1, nu1, u2 = 0.3, 4, 0.4
    uc = math.hypot(u1, u2)
    nueff = uc**4 / (u1**4 / nu1)
    k = stats.t.ppf(0.975, nueff)
    add("FX-03-WS", "03", "Welch-Satterthwaite effective degrees of freedom",
        {"u1": u1, "nu1": nu1, "u2": u2, "nu2": "infinite"},
        {"u_c": uc, "nu_eff": r(nueff), "k_95": r(k), "U_95": r(k * uc)},
        "nu_eff = u_c^4 / sum(u_i^4 / nu_i) (JCGM 100 G.4)",
        "uc = 0.5 exactly (3-4-5); nu_eff equals the exact rational 2500/81 and k is the t quantile at that value",
        abs(uc - 0.5) < 1e-15 and abs(nueff - 2500 / 81) < 1e-12, "analytic")

    a = 0.5
    add("FX-03-TYPEB", "03", "Standard uncertainty from a half-width a for common Type B distributions",
        {"a": a},
        {"rectangular": r(a / math.sqrt(3)), "triangular": r(a / math.sqrt(6)), "arcsine": r(a / math.sqrt(2)),
         "normal_k2": a / 2},
        "variance of the named distribution on [-a, a]",
        "scipy.stats uniform/triang/arcsine standard deviations",
        abs(stats.uniform(-a, 2 * a).std() - a / math.sqrt(3)) < 1e-12
        and abs(stats.triang(0.5, -a, 2 * a).std() - a / math.sqrt(6)) < 1e-12
        and abs(stats.arcsine(-a, 2 * a).std() - a / math.sqrt(2)) < 1e-12, "analytic")

    def round_unc(u, digits=2, mode="nearest"):
        e = math.floor(math.log10(abs(u))) - digits + 1
        q = u / 10**e
        q = math.ceil(q - 1e-9) if mode == "up" else round(q)
        return q * 10**e, -e

    u_n, dec = round_unc(0.0349)
    u_up, _ = round_unc(0.0341, mode="up")
    add("FX-03-ROUND", "03", "Display rounding of an uncertainty to two significant digits",
        {"u": 0.0349, "estimate": 12.34567, "u_roundup_case": 0.0341},
        {"u_display": round(u_n, dec), "decimals": dec, "estimate_display": round(12.34567, dec),
         "u_roundup_display": round(u_up, dec)},
        "two significant digits; estimate to the same decimal position (JCGM 100 7.2.6 to be read)",
        "round-up result never below the computed value", round(u_up, dec) >= 0.0341, "convention",
        note="Display only. Stored values keep full precision.")


def fx03b():
    # Type A from n repeated readings: GUM s/sqrt(n) vs scaled-shifted t (state-of-knowledge) standard deviation
    obs = np.array([10.03, 9.98, 10.05, 10.01, 9.96])
    n = obs.size
    s = obs.std(ddof=1)
    u_gum = s / math.sqrt(n)
    u_t = math.sqrt((n - 1) / (n - 3)) * u_gum
    t_sd = stats.t(df=n - 1, loc=obs.mean(), scale=u_gum).std()
    add("FX-03-TYPEA-T", "03", "Type A standard uncertainty: s/sqrt(n) vs the scaled and shifted t distribution",
        {"readings": obs.tolist()},
        {"mean": r(obs.mean()), "s": r(s), "u_GUM": r(u_gum), "u_t_state_of_knowledge": r(u_t),
         "ratio": r(u_t / u_gum)},
        "standard deviation of t_{n-1} scaled by s/sqrt(n): sqrt((n-1)/(n-3)) s/sqrt(n), n > 3",
        f"scipy t(df=4, loc=mean, scale=s/sqrt(n)).std() = {r(t_sd, 8)}", abs(t_sd - u_t) < 1e-12, "analytic",
        note="JCGM 101 6.4.9.2 (R05, read) assigns t_{n-1}(mean, s^2/n) to a series of indications; for n <= 3 the "
             "variance does not exist and the library must say so rather than return a number.")

    # Kragten finite-difference sensitivities vs analytic, y = x1 x2 / x3
    x = np.array([2.0, 3.0, 4.0])
    u = np.array([0.02, 0.06, 0.01])
    f = lambda v: v[0] * v[1] / v[2]
    grad = np.array([x[1] / x[2], x[0] / x[2], -x[0] * x[1] / x[2] ** 2])
    u_lpu = math.sqrt(np.sum((grad * u) ** 2))
    contrib = []
    for i in range(3):
        xp = x.copy()
        xp[i] += u[i]
        contrib.append(f(xp) - f(x))
    u_kr = math.sqrt(np.sum(np.square(contrib)))
    rel_gap = (u_kr - u_lpu) / u_lpu
    # independent: symmetric differences remove the first curvature term
    sym = []
    for i in range(3):
        xp, xm = x.copy(), x.copy()
        xp[i] += u[i]
        xm[i] -= u[i]
        sym.append((f(xp) - f(xm)) / 2)
    u_sym = math.sqrt(np.sum(np.square(sym)))
    add("FX-03-KRAGTEN", "03", "Kragten one-sided finite differences vs analytic sensitivities for y = x1 x2 / x3",
        {"x": x.tolist(), "u": u.tolist()},
        {"y": f(x), "u_LPU": r(u_lpu), "u_Kragten": r(u_kr), "relative_gap": r(rel_gap, 3), "u_symmetric": r(u_sym)},
        "u_c from analytic gradient", "symmetric differences agree with the analytic value to 1e-4 relative",
        abs(u_sym - u_lpu) / u_lpu < 1e-4, "analytic",
        note="The one-sided step of size u(x_i) has an O(u) bias; report the step convention.")


def fx03_tn1900():
    # NIST TN 1900 (R160) Example E2, pp. 29-31 of the document, read
    t = np.array([18.75, 28.25, 25.75, 28.00, 28.50, 20.75, 21.00, 22.75, 18.50, 27.25, 20.75,
                  26.50, 28.00, 23.25, 28.00, 21.75, 26.00, 26.50, 28.00, 33.25, 32.00, 29.50])
    n = t.size
    m, s = t.mean(), t.std(ddof=1)
    u = s / math.sqrt(n)
    k = stats.t.ppf(0.975, n - 1)
    walsh = np.sort([(t[i] + t[j]) / 2 for i in range(n) for j in range(i, n)])
    dist = np.zeros(n * (n + 1) // 2 + 1)
    dist[0] = 1
    for rk in range(1, n + 1):
        nxt = dist.copy()
        nxt[rk:] += dist[:-rk]
        dist = nxt
    cdf = np.cumsum(dist / 2**n)
    C = int(np.max(np.where(cdf <= 0.025)[0]))
    lo_w, hi_w = walsh[C], walsh[len(walsh) - 1 - C]
    pub = {"mean": 25.59, "s": 4.1, "u": 0.872, "k": 2.08, "lo": 23.8, "hi": 27.4, "w_lo": 23.6, "w_hi": 27.6}
    ok = (round(m, 2) == pub["mean"] and round(s, 1) == pub["s"] and round(u, 3) == pub["u"] and round(k, 2) == pub["k"]
          and round(m - k * u, 1) == pub["lo"] and round(m + k * u, 1) == pub["hi"]
          and round(lo_w, 1) == pub["w_lo"] and round(hi_w, 1) == pub["w_hi"])
    add("FX-03-TN1900-E2", "03", "NIST TN 1900 Example E2: Type A evaluation of 22 daily maximum temperatures",
        {"t_degC": t.tolist(), "readings": n},
        {"mean": r(m), "s": r(s), "u": r(u), "k_95": r(k), "interval_95": r([m - k * u, m + k * u]),
         "wilcoxon_interval_95": [float(lo_w), float(hi_w)], "signed_rank_critical_C": C},
        "Student t interval and the Wilcoxon signed-rank (Walsh average) interval",
        "printed values reproduced: mean 25.59, s 4.1, u 0.872, k 2.08, (23.8, 27.4), Wilcoxon (23.6, 27.6)",
        bool(ok), "published_value_reproduced")

    # Example E3, p. 31, read: falling-ball viscometer, Monte Carlo
    M = 2_000_000
    g = np.random.default_rng(31)
    muC = g.normal(4.63, 0.0463, M)
    PB, PC, PM = g.normal(2217, 0.5, M), g.normal(810, 0.5, M), g.normal(1180, 0.5, M)
    tC, tM = g.normal(36.6, 0.15 * 36.6, M), g.normal(61, 6.1, M)
    mu = muC * (PB - PM) / (PB - PC) * tM / tC
    q = np.quantile(mu, [0.025, 0.975])
    f = lambda v: v[0] * (v[1] - v[3]) / (v[1] - v[2]) * v[5] / v[4]
    x = np.array([4.63, 2217, 810, 1180, 36.6, 61.0])
    ux = np.array([0.0463, 0.5, 0.5, 0.5, 0.15 * 36.6, 6.1])
    grad = []
    for i in range(6):
        h = 1e-6 * abs(x[i])
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        grad.append((f(xp) - f(xm)) / (2 * h))
    u_lpu = math.sqrt(np.sum((np.array(grad) * ux) ** 2))
    batches = mu.reshape(20, -1)
    se = {"mean": batches.mean(1).std(ddof=1) / math.sqrt(20), "sd": batches.std(1).std(ddof=1) / math.sqrt(20),
          "lo": np.quantile(batches, 0.025, axis=1).std(ddof=1) / math.sqrt(20),
          "hi": np.quantile(batches, 0.975, axis=1).std(ddof=1) / math.sqrt(20)}
    close = lambda est, pub, mcse: abs(est - pub) <= 0.005 + 3 * mcse
    ok = (round(f(x), 2) == 5.69 and close(mu.mean(), 5.82, se["mean"]) and close(mu.std(), 1.11, se["sd"])
          and close(q[0], 4.05, se["lo"]) and close(q[1], 8.39, se["hi"]))
    add("FX-03-TN1900-E3", "03", "NIST TN 1900 Example E3: falling-ball viscometer, Monte Carlo versus plug-in",
        {"mu_C": 4.63, "rho_B": 2217, "rho_C": 810, "rho_M": 1180, "t_C": 36.6, "t_M": 61,
         "u_rel_mu_C": 0.01, "u_rho": 0.5, "u_rel_t_C": 0.15, "u_rel_t_M": 0.10, "draws": M},
        {"plug_in_estimate": r(f(x)), "mc_mean": r(mu.mean(), 5), "mc_median": r(np.median(mu), 5), "mc_sd": r(mu.std(), 5),
         "mc_interval_95": r(q, 5), "u_first_order": r(u_lpu, 5),
         "mcse": {k_: r(v_, 2) for k_, v_ in se.items()}},
        "Monte Carlo propagation (JCGM 101) and first-order propagation with central differences",
        "printed values reproduced within half a unit of the last printed digit plus 3 MCSE (20 batches): plug-in 5.69, "
        "Monte Carlo 5.82 and u 1.11, interval (4.05, 8.39)",
        bool(ok), "published_value_reproduced",
        note="One printed statement was NOT reproduced and must not be used as an oracle: the document says the "
             "conventional propagation formula also gives u = 1.11 mPa s, while first-order propagation gives 1.03 "
             "(GUM second order 1.10, Kragten steps 0.94 one-sided, 1.04 central). A modelling choice is also worth "
             "noting: the gamma surrogate proposed for further propagation has its median set to 5.82, the Monte Carlo "
             "mean, while the Monte Carlo median is 5.69.")


def fx03_jcgm():
    """JCGM 100:2008 H.1 and 7.2.6, JCGM 101:2008 7.9.2 and 9.5 (all read in the free BIPM PDFs)."""
    # --- GUM H.1 end-gauge calibration, first and second order -------------------------------------------
    lS_m, theta, alphaS = 0.05, -0.1, 11.5e-6
    u_lS = 75.0 / 3                                    # nm, H.1.3.1
    u_dbar, u_d1, u_d2 = 13 / math.sqrt(5), 10 / 2.57, 20 / 3   # nm, H.1.3.2
    u_d = math.sqrt(u_dbar**2 + u_d1**2 + u_d2**2)
    u_alphaS = 2e-6 / math.sqrt(3)                     # H.1.3.3
    u_theta = math.sqrt(0.2**2 + (0.5 / math.sqrt(2)) ** 2)   # H.1.3.4
    u_dalpha = 1e-6 / math.sqrt(3)                     # H.1.3.5
    u_dtheta = 0.05 / math.sqrt(3)                     # H.1.3.6
    lS_nm = lS_m * 1e9
    c_dalpha, c_dtheta = -lS_nm * theta, -lS_nm * alphaS
    terms = [u_lS, u_d, abs(c_dalpha) * u_dalpha, abs(c_dtheta) * u_dtheta]
    uc2 = sum(t * t for t in terms)
    so1 = lS_nm * u_dalpha * u_theta                   # second-order terms, H.1.7
    so2 = lS_nm * u_alphaS * u_dtheta
    uc_2nd = math.sqrt(uc2 + so1**2 + so2**2)
    nu = {"lS": 18, "d": 25.6, "dalpha": 50, "dtheta": 2}
    nu_d = u_d**4 / (u_dbar**4 / 24 + u_d1**4 / 5 + u_d2**4 / 8)
    nu_eff = uc2**2 / (terms[0] ** 4 / 18 + terms[1] ** 4 / nu_d + terms[2] ** 4 / 50 + terms[3] ** 4 / 2)
    l_mm = 50.000623 + 215e-6
    pub_ok = (round(u_lS) == 25 and round(u_d, 1) == 9.7 and round(terms[2], 1) == 2.9 and round(terms[3], 1) == 16.6
              and round(uc2) == 1002 and round(math.sqrt(uc2)) == 32 and round(so1, 1) == 11.7 and round(so2, 1) == 1.7
              and round(uc_2nd) == 34 and round(nu_d, 1) == 25.6 and int(nu_eff) == 16 and abs(l_mm - 50.000838) < 1e-9)
    # independent check of the second-order expression: Monte Carlo of the bilinear term lS*dalpha*theta
    n = 2_000_000
    g = np.random.default_rng(100)
    prod = lS_nm * g.uniform(-1e-6, 1e-6, n) * (g.normal(-0.1, 0.2, n) + 0.5 * np.sin(2 * np.pi * g.uniform(size=n)))
    # variance of the product of independent zero-mean dalpha and theta (mean -0.1): u(da)^2 (u(th)^2 + 0.1^2)
    v_expected = lS_nm**2 * u_dalpha**2 * (u_theta**2 + 0.1**2)
    mc_ok = abs(prod.var() - v_expected) / v_expected < 0.01
    add("FX-03-GUM-H1", "03", "GUM H.1 end-gauge calibration: first-order budget and the second-order terms",
        {"l_S_mm": 50.000623, "d_bar_nm": 215, "theta_degC": theta, "alpha_S_per_degC": alphaS,
         "U_lS_um_k3": 0.075, "s_d_nm_pooled": 13, "n_d": 5, "U_d1_um_95_nu5": 0.01, "U_d2_um_3sigma": 0.02,
         "alpha_S_halfwidth": 2e-6, "u_theta_bar": 0.2, "Delta_amplitude": 0.5, "dalpha_halfwidth": 1e-6,
         "dtheta_halfwidth": 0.05},
        {"u_lS_nm": r(u_lS), "u_d_nm": r(u_d, 4), "c_dalpha_u_nm": r(terms[2], 4), "c_dtheta_u_nm": r(terms[3], 4),
         "uc2_nm2": r(uc2, 5), "uc_nm": r(math.sqrt(uc2), 4), "second_order_dalpha_theta_nm": r(so1, 4),
         "second_order_alphaS_dtheta_nm": r(so2, 4), "uc_with_second_order_nm": r(uc_2nd, 4),
         "nu_eff_d": r(nu_d, 4), "nu_eff": r(nu_eff, 4), "nu_eff_reported_rounded_down": int(nu_eff), "l_mm": 50.000838},
        "JCGM 100 H.1.3 to H.1.7: law of propagation on model (H.3), Welch-Satterthwaite, and the quadratic terms "
        "of the note to 5.1.2 that Amendment 1 (2026) cites",
        "printed values reproduced: 25, 9.7, 2.9 and 16.6 nm, 1002 nm^2, 32 nm, second-order 11.7 and 1.7 nm, 34 nm, "
        "nu_eff(d) = 25.6, nu_eff = 16, l = 50.000838 mm; the bilinear-term variance is confirmed by Monte Carlo",
        bool(pub_ok and mc_ok), "published_value_reproduced",
        note="For the bilinear term lS dalpha theta the exact variance is lS^2 u(dalpha)^2 (u(theta)^2 + theta_hat^2): "
             "the first-order budget carries the theta_hat^2 part through c_dalpha = -lS theta_hat, and the quadratic "
             "term of the note to 5.1.2 adds the u(dalpha)^2 u(theta)^2 part. The Monte Carlo check confirms the sum.")

    # --- JCGM 101 9.5: the same problem by Monte Carlo (Table 11) -----------------------------------------
    M = 2_000_000
    g = np.random.default_rng(101)
    Ls = 50_000_623 + 25 * g.standard_t(18, M)
    D = 215 + 6 * g.standard_t(24, M)
    d1 = 4 * g.standard_t(5, M)
    d2 = 7 * g.standard_t(8, M)
    aS = g.uniform(9.5e-6, 13.5e-6, M)
    th0 = g.normal(-0.1, 0.2, M)
    Dl = -0.5 + 1.0 * (0.5 + 0.5 * np.sin(2 * np.pi * g.uniform(size=M)))

    def ctrap(a, b, d, size):
        a_s = (a - d) + 2 * d * g.uniform(size=size)
        b_s = (a + b) - a_s
        return a_s + (b_s - a_s) * g.uniform(size=size)

    da = ctrap(-1e-6, 1e-6, 0.1e-6, M)
    dt = ctrap(-0.05, 0.05, 0.025, M)
    dL = Ls + D + d1 + d2 - Ls * (da * (th0 + Dl) + aS * dt) - 50_000_000
    srt = np.sort(dL)
    k99 = int(round(0.99 * M))
    widths = srt[k99:] - srt[: M - k99]
    j = int(np.argmin(widths))
    lo99, hi99 = srt[j], srt[j + k99]
    batches = dL.reshape(20, -1)
    se_u = batches.std(1).std(ddof=1) / math.sqrt(20)
    ok = round(dL.mean()) == 838 and abs(dL.std() - 36) <= 0.5 + 3 * se_u and abs(lo99 - 745) <= 1.5 and abs(hi99 - 932) <= 1.5
    add("FX-03-JCGM101-GAUGE", "03", "JCGM 101 9.5 gauge block by Monte Carlo: u grows from 32 nm (GUF) to 36 nm (MCM)",
        {"model": "(37) of JCGM 101", "input_table": "JCGM 101 Table 10", "draws": M, "Ls": "t18(50000623, 25^2) nm", "D": "t24(215, 6^2) nm",
         "d1": "t5(0, 4^2) nm", "d2": "t8(0, 7^2) nm", "alpha_S": "R(9.5e-6, 13.5e-6)", "theta0": "N(-0.1, 0.2^2)",
         "Delta": "U(-0.5, 0.5)", "dalpha": "CTrap(-1e-6, 1e-6, 0.1e-6)", "dtheta": "CTrap(-0.05, 0.05, 0.025)"},
        {"mean_nm": r(dL.mean(), 5), "u_nm": r(dL.std(), 4), "shortest_99_nm": r([lo99, hi99], 5),
         "published_GUF": {"mean": 838, "u": 32, "interval": [745, 931]},
         "published_MCM": {"mean": 838, "u": 36, "interval": [745, 932]}},
        "JCGM 101 sampling rules 6.4.3.4 (CTrap), 6.4.9.5 (scaled t), arcsine and Gaussian draws; shortest interval",
        "Table 11 (JCGM 101 9.5.4) reproduced: mean 838 nm, u 36 nm within 0.5 nm + 3 MCSE, shortest 99 % interval "
        "[745, 932] nm within 1.5 nm", bool(ok), "published_value_reproduced",
        note="The 4 nm gap between 32 and 36 nm comes from the t-distributed inputs (their standard deviation is "
             "sigma sqrt(nu/(nu-2))) and the bilinear terms, not from a coding error.")

    # --- JCGM 101 7.9.2 numerical tolerance and JCGM 100 7.2.6 rounding examples -------------------------
    def tol(u, ndig):
        ell = math.floor(math.log10(abs(u))) - ndig + 1
        return 0.5 * 10.0**ell

    t1, t2, t3 = tol(0.00035, 2), tol(0.00035, 1), tol(2.0, 1)
    ok = abs(t1 - 0.000005) < 1e-15 and abs(t2 - 0.00005) < 1e-15 and abs(t3 - 0.5) < 1e-15
    add("FX-03-JCGM101-TOL", "03", "JCGM 101 7.9.2 numerical tolerance from the number of meaningful digits",
        {"cases": [[0.00035, 2], [0.00035, 1], [2.0, 1]]},
        {"delta_case1": t1, "delta_case2": t2, "delta_case3": t3, "initial_M_for_p_0.95": max(math.ceil(100 / 0.05), 10**4),
         "initial_M_for_p_0.99": max(math.ceil(100 / 0.01 - 1e-9), 10**4)},
        "delta = 0.5 10^l with u = c 10^l, c an ndig-digit integer; M = max(J, 1e4), J >= 100/(1 - p)",
        "examples 1-3 of JCGM 101 7.9.2 reproduced: 0.000005 g, 0.00005 g, 0.5 K", bool(ok), "published_value_reproduced")

    up_case = math.ceil(10.47 - 1e-12)
    ok = up_case == 11 and round(10.05762, 3) == 10.058
    add("FX-03-GUM-ROUNDING", "03", "JCGM 100 7.2.6 rounding examples",
        {"uc_mOhm": 10.47, "u_kHz": 28.05, "y_Ohm": 10.05762, "uc_y_mOhm": 27},
        {"uc_round_up_mOhm": up_case, "u_kHz_rounded_down": 28, "y_rounded_Ohm": 10.058},
        "two significant digits at most; optional rounding up; estimate rounded to the uncertainty's last digit",
        "printed examples reproduced: 10.47 mOhm may be rounded up to 11 mOhm, 28.05 kHz down to 28 kHz, "
        "10.05762 Ohm with 27 mOhm to 10.058 Ohm", bool(ok), "published_value_reproduced",
        note="The clause leaves round-up versus nearest to judgement ('common sense should prevail'); the library "
             "must expose the mode, not hard-code one.")


def fx03_gum5_ex7():
    """JCGM GUM-5:2026 Example 7 (read): second-order effects in the calibration of a weight."""
    import mpmath as mp
    mp.mp.dps = 40
    mu = {"mR": 100000.000, "dm": 1.234, "ra": 1.20, "rW": 8000.0, "rR": 8000.00}       # mg, mg, kg/m3 x3
    half = {"ra": 0.10, "rW": 1000.0, "rR": 0.05}
    u = {"mR": 0.050, "dm": 0.020, **{k: v / math.sqrt(3) for k, v in half.items()}}
    ra0 = 1.2
    names = ["mR", "dm", "ra", "rW", "rR"]

    def f(v):
        return (v["mR"] + v["dm"]) * (1 + (v["ra"] - ra0) * (1 / v["rW"] - 1 / v["rR"])) - 100000

    y1 = f(mu)
    u1 = math.sqrt(u["mR"] ** 2 + u["dm"] ** 2)          # only nonzero first derivatives are 1, 1
    M = mu["mR"] + mu["dm"]
    f_aW, f_aR = -M / mu["rW"] ** 2, M / mu["rR"] ** 2
    u2_analytic = math.sqrt(u1**2 + f_aW**2 * u["ra"] ** 2 * u["rW"] ** 2 + f_aR**2 * u["ra"] ** 2 * u["rR"] ** 2)

    # independent route: GUM 5.1.2 NOTE / GUM-5 (7.7) with all derivatives by high-precision central differences
    def fm(t):
        v = {k: mp.mpf(mu[k]) + mp.mpf(u[k]) * t[i] for i, k in enumerate(names)}
        return (v["mR"] + v["dm"]) * (1 + (v["ra"] - ra0) * (1 / v["rW"] - 1 / v["rR"])) - 100000

    h = mp.mpf("1e-6")
    N = 5
    e = [[mp.mpf(1) if i == j else mp.mpf(0) for i in range(N)] for j in range(N)]
    z = [mp.mpf(0)] * N
    add_ = lambda a, b, c=1: [a[i] + c * b[i] for i in range(N)]
    g = [(fm(add_(z, e[i], h)) - fm(add_(z, e[i], -h))) / (2 * h) for i in range(N)]   # derivative x u_i
    H = [[(fm(add_(add_(z, e[i], h), e[j], h)) - fm(add_(add_(z, e[i], h), e[j], -h)) - fm(add_(add_(z, e[i], -h), e[j], h))
           + fm(add_(add_(z, e[i], -h), e[j], -h))) / (4 * h * h) for j in range(N)] for i in range(N)]
    h3 = mp.mpf("1e-4")

    def d3(i, j):  # d^3 f / dt_i dt_j^2 (scaled), central differences
        def fj2(t):
            return (fm(add_(t, e[j], h3)) - 2 * fm(t) + fm(add_(t, e[j], -h3))) / (h3 * h3)
        return (fj2(add_(z, e[i], h3)) - fj2(add_(z, e[i], -h3))) / (2 * h3)

    var2 = sum(gi**2 for gi in g)
    for i in range(N):
        for j in range(N):
            var2 += mp.mpf("0.5") * H[i][j] ** 2 + g[i] * d3(i, j)
    u2_fd = float(mp.sqrt(var2))
    shift = float(sum(H[i][i] for i in range(N)) / 2)      # (7.6) mean correction in scaled variables

    # Monte Carlo (normal and rectangular inputs as in GUM-5 Table 7.1)
    n = 2_000_000
    gen = np.random.default_rng(7)
    v = {"mR": gen.normal(mu["mR"], u["mR"], n), "dm": gen.normal(mu["dm"], u["dm"], n)}
    for k in half:
        v[k] = gen.uniform(mu[k] - half[k], mu[k] + half[k], n)
    ym = (v["mR"] + v["dm"]) * (1 + (v["ra"] - ra0) * (1 / v["rW"] - 1 / v["rR"])) - 100000
    srt = np.sort(ym)
    k95 = int(round(0.95 * n))
    j = int(np.argmin(srt[k95:] - srt[: n - k95]))
    lo, hi = srt[j], srt[j + k95]
    zq = stats.norm.ppf(0.975)
    pub = {"y": 1.2340, "u1": 0.0539, "u_mcm": 0.0755, "u2": 0.0750, "lo1": 1.1285, "hi1": 1.3395,
           "lo2": 1.0870, "hi2": 1.3810, "lo_mcm": 1.0843, "hi_mcm": 1.3838}
    width_pub, centre_pub = pub["hi_mcm"] - pub["lo_mcm"], (pub["hi_mcm"] + pub["lo_mcm"]) / 2
    ok = (round(y1, 4) == pub["y"] and round(u1, 4) == pub["u1"] and abs(u2_analytic - pub["u2"]) <= 1e-4
          and abs(u2_fd - u2_analytic) < 1e-6 and abs(shift) < 1e-9
          and round(y1 - zq * u1, 4) == pub["lo1"] and round(y1 + zq * u1, 4) == pub["hi1"]
          and abs(y1 - zq * pub["u2"] - pub["lo2"]) < 5e-5 and abs(y1 + zq * pub["u2"] - pub["hi2"]) < 5e-5
          and abs(ym.std() - pub["u_mcm"]) < 5e-5 + 3 * ym.reshape(20, -1).std(1).std(ddof=1) / math.sqrt(20)
          and abs((hi - lo) - width_pub) < 0.0015
          and abs((hi + lo) / 2 - centre_pub) < 0.002)
    contrib2 = {"mR": u["mR"] ** 2 / u2_analytic**2, "dm": u["dm"] ** 2 / u2_analytic**2,
                "ra_rW": f_aW**2 * u["ra"] ** 2 * u["rW"] ** 2 / u2_analytic**2}
    add("FX-03-GUM5-EX7", "03", "GUM-5 Example 7: weight calibration where first-order GUF understates u by about 30 %",
        {"model": "dm = (mR + dmR)(1 + (rho_a - 1.2)(1/rho_W - 1/rho_R)) - 100000 mg", "m_Rc_mg": [100000.000, 0.050],
         "dm_Rc_mg": [1.234, 0.020], "rho_a_halfwidth": [1.20, 0.10], "rho_W_halfwidth": [8000, 1000],
         "rho_R_halfwidth": [8000.00, 0.05], "draws": n},
        {"estimate_mg": r(y1, 6), "u_GUF1_mg": r(u1, 4), "u_GUF2_mg": r(u2_analytic, 4), "u_GUF2_by_finite_differences": r(u2_fd, 6),
         "u_MCM_mg": r(ym.std(), 4), "interval_GUF1": r([y1 - zq * u1, y1 + zq * u1], 5),
         "interval_GUF2": r([y1 - zq * u2_analytic, y1 + zq * u2_analytic], 5), "interval_MCM_shortest": r([lo, hi], 5),
         "GUF2_relative_contributions_pct": {k_: r(100 * v_, 3) for k_, v_ in contrib2.items()},
         "second_order_mean_shift_mg": shift},
        "GUF1 (first order), GUF2 (GUM 5.1.2 NOTE = GUM-5 eq. 7.6-7.7) and Monte Carlo with rectangular densities",
        "GUM-5 Table 7.2 reproduced: estimate 1.2340 mg; u 0.0539 (GUF1), 0.0750 (GUF2), 0.0755 (MCM); intervals "
        "[1.1285, 1.3395], [1.0870, 1.3810], [1.0843, 1.3838]; GUF2 by analytic derivatives equals GUF2 by 40-digit "
        "finite differences including the linear-cubic terms; relative contributions computed as 44.5, 7.1 and 48.3 % "
        "(Table 7.4 prints 44, 7, 49; its 49 follows from the rounded c_ij, u(rho_a), u(rho_W) and u = 0.0750)",
        bool(ok), "published_value_reproduced",
        note="Two last-digit differences are explained, not hidden: GUF2 gives 0.07492 mg where the table prints 0.0750 "
             "(the printed GUF2 interval equals 1.2340 +- 1.96 x 0.0750, so the table used the rounded u); and the shortest "
             "95 % Monte Carlo window of this symmetric distribution has a noisy location on a flat optimum, so the "
             "check compares width (printed 0.2995) and centre (printed 1.2340), not endpoints. GUM-5 7.3.2 states that the second-order estimate (7.6) and variance (7.7) form a consistent pair and that "
             "combining the first-order estimate with (7.7) is inconsistent working. Here the mean shift is zero, so "
             "both pairings coincide; a test with nonzero shift must use the pair.")


def fx03_jcgm102_polar():
    """JCGM 102:2011 example 9.3 (read): Cartesian to polar, Tables 6 and 7."""
    ux = 0.010
    table = {  # x1, r : (y1, y2, u1, u2, r12) for MCM as printed
        (0.001, 0.0): (0.013, -0.001, 0.007, 1.744, 0.000), (0.010, 0.0): (0.015, 0.000, 0.008, 1.117, 0.000),
        (0.100, 0.0): (0.101, 0.000, 0.010, 0.101, 0.000), (0.001, 0.9): (0.012, -0.556, 0.008, 1.599, -0.070),
        (0.010, 0.9): (0.015, -0.343, 0.008, 0.903, 0.352), (0.100, 0.9): (0.101, -0.009, 0.010, 0.102, 0.882)}
    analytic_printed = {0.001: (0.013, 0.007), 0.010: (0.015, 0.008), 0.100: (0.101, 0.010)}
    g = np.random.default_rng(102)
    M = 4_000_000
    out, ok = {}, True
    for (x1, rr), pub in table.items():
        cov = np.array([[ux**2, rr * ux**2], [rr * ux**2, ux**2]])
        X = g.multivariate_normal([x1, 0.0], cov, M)
        R = np.hypot(X[:, 0], X[:, 1])
        Th = np.arctan2(X[:, 1], X[:, 0])
        est = (R.mean(), Th.mean(), R.std(), Th.std(), np.corrcoef(R, Th)[0, 1])
        se = (R.std() / math.sqrt(M), Th.std() / math.sqrt(M), R.std() / math.sqrt(2 * M), Th.std() / math.sqrt(2 * M), 1 / math.sqrt(M))
        case_ok = all(abs(e_ - p_) <= 0.0005 + 4 * s_ + (0.0015 if k_ == 1 and p_ == -0.001 else 0)
                      for k_, (e_, p_, s_) in enumerate(zip(est, pub, se)))
        guf = (x1, 0.0, ux, ux / x1, rr)
        key = f"x1={x1:g},r={rr:g}"
        out[key] = {"MCM": r(est, 4), "GUF": r(guf, 4)}
        if rr == 0.0:
            rice = stats.rice(b=x1 / ux, scale=ux)
            out[key]["analytic_R_mean_sd"] = r([rice.mean(), rice.std()], 4)
            case_ok &= round(rice.mean(), 3) == analytic_printed[x1][0] and round(rice.std(), 3) == analytic_printed[x1][1]
        ok &= case_ok
    add("FX-03-JCGM102-POLAR", "03", "JCGM 102 9.3: Cartesian to polar, where first order fails near the origin",
        {"model": "R = hypot(X1, X2), Theta = atan2(X2, X1)", "x2": 0.0, "u_x": ux, "x1_values": [0.001, 0.010, 0.100],
         "correlations": [0.0, 0.9], "draws_per_case": M},
        out,
        "Monte Carlo of the bivariate Gaussian input; GUF from the Jacobian at (x1, 0); analytic magnitude moments "
        "from the Rice distribution for zero covariance",
        "JCGM 102 Tables 6 and 7 reproduced: every printed MCM entry within 0.0005 + 4 MCSE (the printed y2 = -0.001 "
        "of case 1 is Monte Carlo noise around 0 and gets 0.0015 extra), and the analytic R mean and standard deviation "
        "for zero covariance from the Rice distribution",
        bool(ok), "published_value_reproduced",
        note="At x1 = 0.001 the GUF standard uncertainty of the angle is 10 rad against 1.744 analytically, and with "
             "r = 0.9 the angle is bimodal: ellipses and rectangles are not valid coverage regions there (JCGM 102 "
             "9.3.4.4). The library must report the failure of the Gaussian summary, not only the numbers.")


def fx03_gum5_ex6():
    """JCGM GUM-5:2026 Example 6 (read): Y = X1 + X2 + X3 + X4 with normal and rectangular inputs."""
    z = stats.norm.ppf(0.975)
    # case 2: four rectangulars with unit sd; analytic endpoint from the cubic B-spline
    e2 = 2 * math.sqrt(3) * (2 - (3 / 5) ** 0.25)
    # independent: numerical convolution on a fine grid
    h = 2e-4

    def rect(sd):  # centred, odd length, cell-averaged density of a rectangle with standard deviation sd
        a = sd * math.sqrt(3)
        k = int(round(a / h))
        arr = np.full(2 * k + 1, 1.0)
        arr[0] = arr[-1] = 0.5            # trapezoidal end cells
        return arr / (arr.sum() * h)

    def conv_quantile(sds, pr=0.975):
        dens = rect(sds[0])
        for sd in sds[1:]:
            dens = np.convolve(dens, rect(sd)) * h      # centred odd arrays stay centred at index (len-1)/2
        half = (len(dens) - 1) // 2
        x = (np.arange(len(dens)) - half) * h
        cdf = np.cumsum(dens) * h - 0.5 * dens * h
        return float(np.interp(pr, cdf, x))

    q2 = conv_quantile([1, 1, 1, 1])
    q3 = conv_quantile([1, 1, 1, 10])
    u3 = math.sqrt(3 + 100)
    gen = np.random.default_rng(6)
    M = 2_000_000
    s3 = (gen.uniform(-math.sqrt(3), math.sqrt(3), (M, 3)).sum(1) + gen.uniform(-10 * math.sqrt(3), 10 * math.sqrt(3), M))
    q3_mc = float(np.quantile(np.abs(s3), 0.95))
    d3 = abs(z * u3 - q3)
    ok = (round(2 * z, 2) == 3.92 and round(e2, 2) == 3.88 and abs(q2 - e2) < 2e-3 and round(u3, 1) == 10.1
          and round(z * u3, 1) == 19.9 and round(q3, 1) == 17.0 and abs(q3_mc - q3) < 0.05 and d3 > 0.5
          and abs(z * 2 - e2) <= 0.05 and abs(2 * math.sqrt(3) * (2 - 0.6**0.25) - e2) < 1e-12)
    add("FX-03-GUM5-EX6", "03", "GUM-5 Example 6: sum of four inputs, where the GUF interval fails for a dominant rectangle",
        {"model": "Y = X1 + X2 + X3 + X4", "case1": "four N(0, 1)", "case2": "four rectangulars with sd 1",
         "case3": "three rectangulars with sd 1, X4 rectangular with sd 10", "draws": M},
        {"case1_halfwidth": r(2 * z, 6), "case2_halfwidth_analytic": r(e2, 6), "case2_halfwidth_convolution": r(q2, 5),
         "case2_GUF_validation_d": r(abs(2 * z - e2), 4), "case3_u": r(u3, 5), "case3_GUF_halfwidth": r(z * u3, 5),
         "case3_halfwidth_convolution": r(q3, 5), "case3_halfwidth_monte_carlo": r(q3_mc, 5), "case3_GUF_validation_d": r(d3, 4)},
        "analytic B-spline endpoint (GUM-5 6.3.1), numerical convolution of rectangular densities, Monte Carlo",
        "GUM-5 Tables 6.1-6.3 reproduced: +-3.92 (normal), +-3.88 analytic for four rectangles (convolution agrees to 2e-3), "
        "u = 10.1 and GUF +-19.9 against +-17.0 for the dominant rectangle; the GUF-validation distance is 0.04 (case 2, "
        "below delta = 0.05) and 2.9 (case 3, above delta = 0.5) as printed; the same problem is JCGM 101 9.2, whose closed "
        "form 2 sqrt(3) [2 - (3/5)^(1/4)] = 3.87941 (9.2.3.2) equals the B-spline endpoint, and whose Tables 3 and 4 print "
        "the same intervals",
        bool(ok), "published_value_reproduced",
        note="Case 2 sits within 0.01 of the validation tolerance, which is why GUM-5 reports one adaptive Monte Carlo run "
             "validating the GUF and another not: a validation verdict near the threshold is itself random and the "
             "library must report the distance, not only the verdict.")


def fx03_gum5_ex3_ex14():
    """JCGM GUM-5:2026 Examples 3 and 14 (read): molar mass from atomic-weight intervals; decay correction."""
    # Example 3
    bounds = {"H": (1.00784, 1.00811, 12), "C": (12.0096, 12.0116, 6), "O": (15.99903, 15.99977, 6)}
    est = {k: (a + b) / 2 for k, (a, b, _) in bounds.items()}
    u = {k: (b - a) / (2 * math.sqrt(3)) for k, (a, b, _) in bounds.items()}
    Mr = sum(bounds[k][2] * est[k] for k in bounds)
    uMr = math.sqrt(sum((bounds[k][2] * u[k]) ** 2 for k in bounds))
    gen = np.random.default_rng(3)
    draws = sum(bounds[k][2] * gen.uniform(bounds[k][0], bounds[k][1], 1_000_000) for k in bounds)
    ok3 = (round(Mr, 4) == 180.1557 and round(uMr, 4) == 0.0038 and round(u["H"], 5) == 0.00008
           and round(u["C"], 5) == 0.00058 and round(u["O"], 5) == 0.00021 and abs(draws.std() - uMr) / uMr < 0.005)
    add("FX-03-GUM5-EX3", "03", "GUM-5 Example 3: relative molecular mass of glucose from standard atomic-weight intervals",
        {"intervals": {k: [a, b] for k, (a, b, _) in bounds.items()}, "coefficients": {"H": 12, "C": 6, "O": 6}},
        {"Mr": r(Mr, 8), "u_Mr": r(uMr, 4), "u_A": {k: r(v, 3) for k, v in u.items()}},
        "rectangular Type B evaluation of each interval (GUM 4.3.7) and exact linear propagation",
        "GUM-5 Tables 3.1-3.2 and 3.3.3-3.3.4 reproduced: 180.1557 and u = 0.0038; Monte Carlo of the rectangles agrees",
        bool(ok3), "published_value_reproduced")

    # Example 14
    A0, uA0, T, uT, dt = 11.450, 0.050, 32.9, 1.4, 2.73
    E = math.exp(-dt * math.log(2) / T)
    A1 = A0 * E
    cT = A1 * dt * math.log(2) / T**2
    uA1 = math.sqrt((E * uA0) ** 2 + (cT * uT) ** 2)
    rows = []
    for kk in (-3, -2, -1, 0, 1, 2, 3):
        Tk = T + kk * uT
        exact = A0 * math.exp(-dt * math.log(2) / Tk)
        lin = A1 + cT * (Tk - T)
        rows.append((round(Tk, 1), lin, exact, lin - exact))
    pub_rows = [(28.7, 10.731, 10.719, 0.011), (30.1, 10.757, 10.752, 0.005), (31.5, 10.784, 10.782, 0.001),
                (32.9, 10.810, 10.810, 0.000), (34.3, 10.836, 10.835, 0.001), (35.7, 10.863, 10.859, 0.004),
                (37.1, 10.889, 10.881, 0.009)]
    rows_ok = all(abs(a[1] - b[1]) <= 6e-4 and abs(a[2] - b[2]) <= 6e-4 and abs(a[3] - b[3]) <= 1.1e-3
                  for a, b in zip(rows, pub_rows))
    g2 = np.random.default_rng(14)
    mc = gen.normal(A0, uA0, 1_000_000) * np.exp(-dt * math.log(2) / g2.normal(T, uT, 1_000_000))
    uE_rel = math.log(2) * (uT / T) * (dt / T)
    ok14 = (round(E, 5) == 0.94411 and round(A1, 3) == 10.810 and round(cT, 6) == 0.018898 and round(uA1, 3) == 0.054
            and rows_ok and abs(mc.std() - uA1) / uA1 < 0.01 and rows[0][3] > rows[-1][3])
    add("FX-03-GUM5-EX14", "03", "GUM-5 Example 14: decay-corrected activity and a linearization check",
        {"A0_kBq": [A0, uA0], "T_half_a": [T, uT], "dt_a": dt},
        {"E": r(E, 6), "A1_kBq": r(A1, 6), "c_T": r(cT, 6), "u_A1_kBq": r(uA1, 4), "relative_u_of_E": r(uE_rel, 4),
         "linearization_table": [[a, r(b_, 6), r(c_, 6), r(d_, 4)] for a, b_, c_, d_ in rows], "mc_sd": r(mc.std(), 4)},
        "exact and linearized model at T_half + k u(T_half), k = -3..3 (GUM-5 Table 14.1); Monte Carlo",
        "GUM-5 14.3.2 and Table 14.1 reproduced: E = 0.94411, A1 = 10.810 kBq, c = 0.018898, u = 0.054 kBq and all seven "
        "rows; Monte Carlo standard deviation agrees with LPU within 1 %",
        bool(ok14), "published_value_reproduced",
        note="Clause 14.3.4 attributes the largest difference 0.011 kBq to T_half + 3u and 0.009 kBq to T_half - 3u; "
             "its own Table 14.1 (and the computation) place 0.011 at T_half - 3u = 28.7 a and 0.009 at "
             "T_half + 3u = 37.1 a. The relative uncertainty of the decay correction, ln2 (u_T/T)(dt/T) = 0.0024 here, "
             "is the nonlinearity indicator GUM-5 suggests; about 1 % is its threshold for checking LPU.")


def fx03_gum5_ex15():
    """JCGM GUM-5:2026 Example 15 (read): breaking force of steel wire rope (destructive test)."""
    F = np.array([10006, 10007, 10005, 10008, 10003, 10005.0])
    m, sd = F.mean(), F.std(ddof=1)
    us = sd / math.sqrt(F.size)
    widths = (6.8, 8.2, 8.7, 10.2)
    u_guf = math.sqrt(us**2 + sum((w / math.sqrt(3)) ** 2 for w in widths))
    nu_eff = 5 * (u_guf / us) ** 4
    g = np.random.default_rng(15)
    M = 4_000_000
    rect = sum(g.uniform(-w, w, M) for w in widths)
    t5 = g.standard_t(5, M)
    out = {}
    for name, scale in (("mean_sd_0.715", us), ("sample_sd_1.751", sd)):
        y = m + scale * t5 - rect
        q = np.quantile(y, [0.025, 0.975])
        out[name] = {"mean": r(y.mean(), 7), "sd": r(y.std(), 4), "interval": r(q, 7), "half_width": r((q[1] - q[0]) / 2, 4)}
    pub_mcm = {"sd": 10.1, "lo": 9986.0, "hi": 10025.3, "U": 19.6}
    sample = out["sample_sd_1.751"]
    sd_analytic = math.sqrt(sd**2 * 5 / 3 + sum(w**2 / 3 for w in widths))
    sample["sd_analytic"] = r(sd_analytic, 5)
    ok = (round(m, 1) == 10005.7 and round(sd, 1) == 1.8 and round(us, 1) == 0.7 and round(u_guf, 1) == 9.9
          and round(1.96 * u_guf, 1) == 19.4 and nu_eff > 1e5
          and round(sd_analytic, 1) == pub_mcm["sd"] and abs(sample["sd"] - sd_analytic) < 0.02
          and abs(sample["interval"][0] - pub_mcm["lo"]) < 0.1
          and abs(sample["interval"][1] - pub_mcm["hi"]) < 0.1 and round(sample["half_width"], 1) == pub_mcm["U"]
          and round(out["mean_sd_0.715"]["sd"], 1) == 9.9)
    add("FX-03-GUM5-EX15", "03", "GUM-5 Example 15: destructive breaking-force test, GUF and MCM using different inputs",
        {"F_kN": F.tolist(), "rectangle_semi_widths_kN": list(widths), "t_dof": 5, "draws": M},
        {"F_mean": r(m, 7), "s": r(sd, 4), "s_mean": r(us, 4), "u_GUF": r(u_guf, 4), "U_GUF_k1.96": r(1.96 * u_guf, 4),
         "nu_eff": r(nu_eff, 4), "MCM_with_scale": out},
        "GUF of (15.3)-(15.4); Monte Carlo with a t5 input for F and rectangular corrections, for two choices of the t scale",
        "GUM-5 15.3-15.5 reproduced: mean 10005.7 kN, s = 1.8, s/sqrt(6) = 0.7, GUF u = 9.9 and U = 19.4 kN, nu_eff > 1e5; "
        "the printed Monte Carlo results (sd 10.1, interval [9986.0, 10025.3], U = 19.6) reproduce only when the t scale "
        "is the sample standard deviation 1.75 rather than the 0.7 used by the GUF, which gives sd 9.9 and U = 19.2",
        bool(ok), "published_value_reproduced",
        note="The GUF and the Monte Carlo evaluations in this example are not of the same model: the GUF propagates the "
             "uncertainty of the mean of six specimens, the Monte Carlo run the spread of a single specimen. Which one is "
             "right depends on whether the measurand is the breaking force of one piece or the mean of the coil "
             "(definitional uncertainty, 02); the comparison in 15.6.1 is therefore not a validation of one by the other.")


def fx03_gum_h2():
    """JCGM 100:2008 H.2 (read): simultaneous resistance and reactance, Tables H.2-H.5."""
    V = np.array([5.007, 4.994, 5.005, 4.990, 4.999])
    I = np.array([19.663, 19.639, 19.640, 19.685, 19.678]) * 1e-3
    ph = np.array([1.0456, 1.0438, 1.0468, 1.0428, 1.0433])
    X = np.stack([V, I, ph])
    n = V.size
    xm = X.mean(1)
    C = np.cov(X) / n                       # covariance of the means
    f = lambda v, i, p_: np.array([v / i * np.cos(p_), v / i * np.sin(p_), v / i])
    y1 = f(*xm)
    J = np.zeros((3, 3))
    for k in range(3):
        h = 1e-7 * abs(xm[k])
        e = np.zeros(3)
        e[k] = h
        J[:, k] = (f(*(xm + e)) - f(*(xm - e))) / (2 * h)
    Uy = J @ C @ J.T
    uy = np.sqrt(np.diag(Uy))
    Ry = Uy / np.outer(uy, uy)
    Uy0 = J @ np.diag(np.diag(C)) @ J.T
    uy0 = np.sqrt(np.diag(Uy0))
    Ry0 = Uy0 / np.outer(uy0, uy0)
    ind = f(V, I, ph)                        # approach 2
    y2 = ind.mean(1)
    U2 = np.cov(ind) / n
    u2 = np.sqrt(np.diag(U2))
    R2 = U2 / np.outer(u2, u2)
    rin = np.corrcoef(X)
    pub_in = {"r_VI": -0.36, "r_Vphi": 0.86, "r_Iphi": -0.65}
    ok = (round(xm[0], 4) == 4.9990 and round(xm[1] * 1e3, 4) == 19.6610 and round(xm[2], 5) == 1.04446
          and round(rin[0, 1], 2) == pub_in["r_VI"] and round(rin[0, 2], 2) == pub_in["r_Vphi"] and round(rin[1, 2], 2) == pub_in["r_Iphi"]
          and all(round(a, 3) == b for a, b in zip(y2, (127.732, 219.847, 254.260)))
          and all(round(a, 3) == b for a, b in zip(u2, (0.071, 0.295, 0.236)))
          and round(uy[0], 3) == 0.071 and round(uy[1], 3) == 0.296 and round(uy[2], 3) == 0.236
          and round(Ry[0, 1], 3) == -0.588 and round(Ry[0, 2], 3) == -0.485 and round(Ry[1, 2], 3) == 0.993
          and round(R2[0, 1], 3) == -0.588 and round(R2[0, 2], 3) == -0.485 and round(R2[1, 2], 3) == 0.993
          and all(round(a, 3) == b for a, b in zip(uy0, (0.195, 0.201, 0.204)))
          and round(Ry0[0, 1], 3) == 0.056 and round(Ry0[0, 2], 3) == 0.527 and round(Ry0[1, 2], 3) == 0.878)
    add("FX-03-GUM-H2", "03", "GUM H.2: correlated inputs make u(R) 0.071 ohm instead of 0.195 ohm",
        {"V_volt": V.tolist(), "I_mA": (I * 1e3).tolist(), "phi_rad": ph.tolist(), "sets": n},
        {"input_correlations": r([rin[0, 1], rin[0, 2], rin[1, 2]], 4),
         "approach1_estimates_ohm": r(y1, 7), "approach1_u_ohm": r(uy, 6), "approach1_corr_RX_RZ_XZ": r([Ry[0, 1], Ry[0, 2], Ry[1, 2]], 4),
         "approach2_estimates_ohm": r(y2, 7), "approach2_u_ohm": r(u2, 6), "approach2_corr_RX_RZ_XZ": r([R2[0, 1], R2[0, 2], R2[1, 2]], 4),
         "zero_correlation_u_ohm": r(uy0, 4), "zero_correlation_corr_RX_RZ_XZ": r([Ry0[0, 1], Ry0[0, 2], Ry0[1, 2]], 4)},
        "approach 1: law of propagation with the observed input covariance of the means (H.9); approach 2: statistics "
        "of the five per-set results; and the same propagation with input correlations set to zero (H.11)",
        "JCGM 100 Tables H.2 to H.5 reproduced: means and input correlations; approach 2 (Table H.4) gives R, X, Z "
        "127.732, 219.847, 254.260 ohm with u 0.071, 0.295, 0.236 to the printed digits; approach 1 (Table H.3) gives "
        "the same estimates and correlations -0.588, -0.485, 0.993, and u(X) = 0.2956, printed 0.295; with zero input "
        "correlations u becomes 0.195, 0.201, 0.204 and the correlations 0.056, 0.527, 0.878",
        bool(ok), "published_value_reproduced",
        note="Approach 2 reproduces Table H.4 exactly (u(X) = 0.295489). Approach 1 gives u(X) = 0.295582, which rounds "
             "to 0.296; Table H.3 prints 0.295, the same numbers as Table H.4, so H.3 probably repeats the approach-2 "
             "values. The two approaches agree here only up to second-order terms (H.10); the approach-1 estimates are "
             "evaluated at the means and differ from the means of the per-set values in the fourth decimal. Ignoring "
             "the observed input correlations nearly triples u(R).")


def fx03_gum5_ex4():
    """JCGM GUM-5:2026 Example 4 (read): gravimetric CO2/N2 mixture, multivariate LPU with singular covariances."""
    comps = ["Ar", "CH4", "CO", "CO2", "H2", "H2O", "N2", "O2"]
    nu = np.array([[0, 0, 0, 0, 1], [4, 1, 0, 0, 0], [0, 1, 0, 1, 0], [0, 1, 0, 2, 0], [2, 0, 0, 0, 0],
                   [2, 0, 0, 1, 0], [0, 0, 2, 0, 0], [0, 0, 0, 2, 0]], float)            # H, C, N, O, Ar
    Abounds = np.array([[1.00784, 1.00811], [12.0096, 12.0116], [14.00643, 14.00728], [15.99903, 15.99977], [39.792, 39.963]])
    A = Abounds.mean(1)
    uA = (Abounds[:, 1] - Abounds[:, 0]) / math.sqrt(12)
    r_ = np.array([-152.0243, 93.4951, 717.2740])
    ur = np.array([0.0005, 0.0008, 0.0007])
    # impurities in umol/mol; the major component is 1e6 minus their sum (GUM-5 4.3)
    imp1 = {"CH4": (0.10, 0.06), "CO": (0.5, 0.3), "H2O": (1.9, 0.1), "N2": (4.3, 2.1), "O2": (5.3, 2.6)}
    imp2 = {"Ar": (5.0, 3.0), "CH4": (0.008, 0.005), "CO": (0.015, 0.009), "CO2": (0.010, 0.006), "H2": (0.025, 0.015),
            "H2O": (0.010, 0.006), "O2": (0.005, 0.003)}
    k1, k2 = list(imp1), list(imp2)
    a0 = np.concatenate([r_, A, [imp1[k][0] for k in k1], [imp2[k][0] for k in k2]])
    ua = np.concatenate([ur, uA, [imp1[k][1] for k in k1], [imp2[k][1] for k in k2]])

    def model(a):
        rr, AA = a[:3], a[3:8]
        x1 = dict(zip(k1, a[8:8 + len(k1)]))
        x2 = dict(zip(k2, a[8 + len(k1):]))
        X1 = np.array([x1.get(c, 0.0) for c in comps]) * 1e-6
        X2 = np.array([x2.get(c, 0.0) for c in comps]) * 1e-6
        X1[comps.index("CO2")] = 1 - X1.sum()
        X2[comps.index("N2")] = 1 - X2.sum()
        m = np.array([rr[1] - rr[0], rr[2] - rr[1]])
        M = nu @ AA
        MP = np.array([X1 @ M, X2 @ M])
        n_k = m[0] * X1 / MP[0] + m[1] * X2 / MP[1]
        return n_k / n_k.sum() * 1e6, M

    y0, M0 = model(a0)
    Jy = np.zeros((8, a0.size))
    JM = np.zeros((8, a0.size))
    for i in range(a0.size):
        h = 1e-3 * ua[i]
        ap, am = a0.copy(), a0.copy()
        ap[i] += h
        am[i] -= h
        yp, Mp = model(ap)
        ym, Mm = model(am)
        Jy[:, i] = (yp - ym) / (2 * h)
        JM[:, i] = (Mp - Mm) / (2 * h)
    Ua = np.diag(ua**2)
    Uy = Jy @ Ua @ Jy.T
    uy = np.sqrt(np.diag(Uy))
    Ry = Uy / np.outer(uy, uy)
    UM = JM @ Ua @ JM.T
    uM = np.sqrt(np.diag(UM))
    with np.errstate(invalid="ignore", divide="ignore"):
        RM = np.where(np.outer(uM, uM) > 0, UM / np.outer(uM, uM), 0.0)
    eig = np.linalg.eigvalsh(Uy)
    # where y(H2O) comes from: the two parent-gas terms of the mixture
    a_no_n2_water = a0.copy()
    a_no_n2_water[8 + len(k1) + k2.index("H2O")] = 0.0
    h2o_from_co2_gas = model(a_no_n2_water)[0][comps.index("H2O")]
    # contributions |J u| to u(CO2), by input block
    contrib = np.abs(Jy[comps.index("CO2")]) * ua
    blocks = {"masses": contrib[:3], "atomic_weights_H_C_N_O_Ar": contrib[3:8], "impurities": contrib[8:]}
    contrib_u_co2 = {k: r(float(np.sqrt((v**2).sum())), 4) for k, v in blocks.items()}
    contrib_u_co2["by_element"] = dict(zip(["H", "C", "N", "O", "Ar"], r(contrib[3:8], 4)))
    # model-free check of the printed correlation matrix of 4.3.6.9: every matrix within the rounding box (+-0.005,
    # printed zeros included) must be singular for a complete composition. The smallest eigenvalue over the box is
    # min over unit v of v^T R v - 0.005((sum |v_i|)^2 - 1). Since (sum |v_i|)^2 = max over sign vectors s of (s.v)^2,
    # this equals the minimum over the 128 sign patterns of lambda_min(R + 0.005 I - 0.005 s s^T): exact, no search.
    Rp = np.eye(8)
    for (ca, cb), v in {("Ar", "CO2"): 0.04, ("Ar", "N2"): -0.50, ("CO", "CO2"): -0.01, ("CO2", "N2"): -0.86,
                        ("CO2", "O2"): -0.08, ("N2", "O2"): -0.02}.items():
        i_, j_ = comps.index(ca), comps.index(cb)
        Rp[i_, j_] = Rp[j_, i_] = v
    lam_printed = float(np.linalg.eigvalsh(Rp)[0])
    lam_box = min(float(np.linalg.eigvalsh(Rp + 0.005 * np.eye(8) - 0.005 * np.outer(sv, sv))[0])
                  for sv in (np.array([1.0] + [1.0 - 2 * ((k >> b) & 1) for b in range(7)]) for k in range(128)))

    def lam_with_ArN2(v):
        Rq = Rp.copy()
        Rq[0, 6] = Rq[6, 0] = v
        return float(np.linalg.eigvalsh(Rq)[0])

    r_ArN2_singular = optimize.brentq(lam_with_ArN2, -0.70, -0.50)
    # Monte Carlo check of two key correlations
    g = np.random.default_rng(4)
    S = np.array([model(a0 + ua * z)[0] for z in g.standard_normal((40_000, a0.size))])
    rmc = np.corrcoef(S.T)
    pub_y = {"Ar": (4.0, 2.4), "CH4": (0.026, 0.013), "CO": (0.112, 0.061), "CO2": (200345, 5), "H2": (0.020, 0.012),
             "H2O": (0.379, 0.021), "N2": (799649, 5), "O2": (1.07, 0.52)}
    dec = {"Ar": 1, "CH4": 3, "CO": 3, "CO2": 0, "H2": 3, "H2O": 3, "N2": 0, "O2": 2}
    not_repro = {("y", "H2O"), ("u", "CO2")}
    ok_y = all((("y", c) in not_repro or abs(round(y0[i], dec[c]) - pub_y[c][0]) < 1e-9)
               and (("u", c) in not_repro or abs(round(uy[i], dec[c]) - pub_y[c][1]) < 1e-9)
               for i, c in enumerate(comps))
    pub_r = {("CO2", "N2"): -0.86, ("N2", "O2"): -0.02, ("CO", "CO2"): -0.01}
    ok_r = all(abs(round(Ry[comps.index(a), comps.index(b)], 2) - v) <= 0.01 + 1e-9 for (a, b), v in pub_r.items())
    pub_M = {("CH4", "CO"): 0.825, ("CH4", "CO2"): 0.707, ("CH4", "H2"): 0.475, ("CH4", "H2O"): 0.280, ("CO", "CO2"): 0.960,
             ("CO", "O2"): 0.347, ("CO2", "H2O"): 0.481, ("CO2", "O2"): 0.595, ("H2", "H2O"): 0.589, ("H2O", "O2"): 0.808}
    ok_M = all(abs(round(RM[comps.index(a), comps.index(b)], 3) - v) <= 1e-3 + 1e-9 for (a, b), v in pub_M.items())
    ok_sing = eig[0] < 1e-9 * eig[-1]
    ok_mc = abs(rmc[comps.index("CO2"), comps.index("N2")] - Ry[3, 6]) < 0.02 and abs(rmc[0, 6] - Ry[0, 6]) < 0.02
    ok_box = lam_printed > 0.015 and 0 < lam_box <= lam_printed and r_ArN2_singular < -0.505
    ok = ok_y and ok_r and ok_M and ok_sing and ok_mc and ok_box
    add("FX-03-GUM5-EX4", "03", "GUM-5 Example 4: gravimetric gas mixture, multivariate LPU with singular composition covariances",
        {"components": comps, "masses_r_g": r_.tolist(), "u_r_g": ur.tolist(), "atomic_weight_intervals": Abounds.tolist(),
         "impurities_CO2_gas_umol": imp1, "impurities_N2_gas_umol": imp2},
        {"y_umol_per_mol": dict(zip(comps, r(y0, 9))), "u_y": dict(zip(comps, r(uy, 4))),
         "corr_Ar_N2": r(Ry[0, 6], 4), "corr_CO2_N2": r(Ry[3, 6], 4), "molar_masses": dict(zip(comps, r(M0, 8))),
         "corr_M_CO_CO2": r(RM[2, 3], 4), "smallest_to_largest_eigenvalue_Uy": r(eig[0] / eig[-1], 3),
         "monte_carlo_corr_CO2_N2": r(rmc[3, 6], 3), "y_H2O_from_CO2_gas": r(h2o_from_co2_gas, 5),
         "y_H2O_from_N2_gas": r(y0[comps.index("H2O")] - h2o_from_co2_gas, 4), "u_CO2_contributions": contrib_u_co2,
         "printed_R_smallest_eigenvalue": r(lam_printed, 4), "printed_R_box_smallest_eigenvalue": r(lam_box, 3),
         "r_Ar_N2_needed_for_singular_printed_R": r(r_ArN2_singular, 4)},
        "ISO 6142-1 model (GUM-5 eq. 4.1) with the input blocks of 4.3; Jacobian by central differences at steps of "
        "1e-3 standard uncertainties; major components by mass balance (eq. 4.3)",
        "GUM-5 Tables 4.4-4.6 and the correlation matrices of 4.3.4.6 and 4.3.6.9 reproduced: all molar masses, their "
        "uncertainties and ten correlations to three decimals; seven of eight amount fractions and seven of eight "
        "standard uncertainties to the printed digits; three of the six printed non-zero output correlations within 0.01 "
        "(r(CO2, N2) computes to -0.854 against the printed -0.86); "
        "a singular output covariance; Monte Carlo agrees on the largest correlations. Printed values NOT reproduced: "
        "y(H2O) 0.379 (computed 0.3887), u(CO2) 5 (computed 3.96), r(Ar, N2) -0.50 (computed -0.55), r(CO2, O2) -0.08 "
        "(computed -0.10) and r(Ar, CO2) 0.04 (computed 0.05)", bool(ok), "published_value_reproduced",
        note="y(H2O) computes to 0.3887 (CO2 gas 0.3807 plus N2 gas 0.0080); the printed 0.379 may be a digit error "
             "for 0.389. u(CO2) computes to 3.96 and prints as 4, not 5; it is dominated by the atomic weights of C and "
             "N. The printed correlation matrix of 4.3.6.9 is positive definite (smallest eigenvalue 0.018), and stays "
             "so for every matrix inside its rounding box (exact minimum about 0.008), while a complete "
             "composition has a singular covariance; with the other printed entries fixed, r(Ar, N2) would have to be "
             "about -0.537 for singularity, and the model gives -0.55. GUM-5 4.3.6.7 attributes the apparent "
             "non-singularity to round-off; rounding to two decimals alone cannot produce it. In Table 4.3 the Ar and "
             "H2 rows sit in the nitrogen-gas column (lost in text extraction; 4.2.5 names argon as the dominant "
             "uncertainty of the nitrogen gas, and the nitrogen-gas mass balance 999 994.927 matches the printed "
             "999 994.9). The printed CO2-gas purity 999 988.0 differs from its mass balance 999 987.9; the fixture "
             "uses the mass balance. The singular output covariance is the test that the library neither repairs nor "
             "rejects a valid PSD matrix (02 B, 03 A).")


def fx03_gum5_ex16():
    """JCGM GUM-5:2026 Example 16 (read): comparison loss dY = X1^2 + X2^2, Tables 16.1 and 16.2."""
    u = 0.005
    g = np.random.default_rng(16)
    M = 2_000_000
    table = {  # (x1, r): (mean_A, u_A, mcm_interval) in 1e-6, as printed
        (0.0, 0.0): (50, 50, (0, 150)), (0.010, 0.0): (150, 112, (0, 367)), (0.050, 0.0): (2550, 502, (1590, 3543)),
        (0.0, 0.9): (50, 67, (0, 185)), (0.010, 0.9): (150, 121, (13, 398)), (0.050, 0.9): (2550, 505, (1628, 3555))}
    out, ok = {}, True
    for (x1, rr), (mA, uA, iv) in table.items():
        mean = x1**2 + 2 * u**2
        var = 2 * u**4 * (2 + 2 * rr**2) + 4 * x1**2 * u**2
        cov = np.array([[u**2, rr * u**2], [rr * u**2, u**2]])
        X = g.multivariate_normal([x1, 0.0], cov, M)
        dY = (X**2).sum(1)
        srt = np.sort(dY)
        k = int(round(0.95 * M))
        j = int(np.argmin(srt[k:] - srt[: M - k]))
        lo, hi = srt[j] * 1e6, srt[j + k] * 1e6
        guf1 = (x1**2 * 1e6, 2 * abs(x1) * u * 1e6)
        guf2 = ((x1**2 + 2 * u**2) * 1e6, math.sqrt(4 * x1**2 * u**2 + 4 * u**4) * 1e6)
        key = f"x1={x1:g},r={rr:g}"
        out[key] = {"mean_analytic": r(mean * 1e6, 6), "u_analytic": r(math.sqrt(var) * 1e6, 5), "mcm_mean": r(dY.mean() * 1e6, 5),
                    "mcm_u": r(dY.std() * 1e6, 5), "mcm_shortest_95": [r(lo, 4), r(hi, 4)], "GUF1": r(guf1, 5), "GUF2_uncorrelated": r(guf2, 5)}
        ok &= round(mean * 1e6) == mA and round(math.sqrt(var) * 1e6) == uA
        ok &= abs((hi - lo) - (iv[1] - iv[0])) <= 4 and abs((hi + lo) / 2 - (iv[1] + iv[0]) / 2) <= 8
    exact_upper = -2 * u**2 * math.log(0.05) * 1e6
    ok &= round(exact_upper) == 150
    # JCGM 101 Table 8 (read): its G2 intervals centre the second-order u on the FIRST-order estimate x1^2
    g2_101 = {}
    for x1, pr in ((0.0, (-98, 98)), (0.010, (-119, 319)), (0.050, (1515, 3485))):
        u2 = math.sqrt(4 * x1**2 * u**2 + 4 * u**4) * 1e6
        iv1 = (x1**2 * 1e6 - 1.96 * u2, x1**2 * 1e6 + 1.96 * u2)
        iv2 = ((x1**2 + 2 * u**2) * 1e6 - 1.96 * u2, (x1**2 + 2 * u**2) * 1e6 + 1.96 * u2)
        g2_101[f"x1={x1:g}"] = {"first_order_centre": r(list(iv1), 5), "second_order_centre": r(list(iv2), 5), "printed": list(pr)}
        ok &= [round(v) for v in iv1] == list(pr)
    add("FX-03-GUM5-EX16", "03", "GUM-5 Example 16: comparison loss X1^2 + X2^2, where first order gives zero at the matched point",
        {"model": "dY = X1^2 + X2^2", "u_x": u, "x2": 0.0, "x1_values": [0.0, 0.010, 0.050], "correlations": [0.0, 0.9], "draws": M},
        {**out, "exact_shortest_upper_x1_0_r_0": r(exact_upper, 6), "JCGM101_table8_G2": g2_101},
        "exact moments of a quadratic form in correlated Gaussians, Var = 2 tr((Sigma)^2) + 4 mu^T Sigma mu; Monte Carlo "
        "shortest intervals; chi-square-2 endpoint 2 u^2 ln 20 at the origin",
        "GUM-5 Tables 16.1 and 16.2 reproduced: analytic estimates and uncertainties (50/50, 150/112, 2550/502 for r = 0; "
        "50/67, 150/121, 2550/505 for r = 0.9, in 1e-6) and the Monte Carlo shortest intervals (width within 4e-6, "
        "centre within 8e-6: the location of a shortest window is noisy on a nearly flat optimum); JCGM 101 Table 8 (9.4) "
        "gives the same analytic, first-order and Monte Carlo estimates, uncertainties and intervals (and Table 9 equals "
        "Table 16.2), while its G2 intervals [-98, 98], [-119, 319], [1515, 3485] are reproduced as the first-order "
        "estimate +- 1.96 times the second-order u",
        bool(ok), "published_value_reproduced",
        note="At x1 = x2 = 0 first-order propagation returns estimate 0 and uncertainty 0 (GUM-5 16.3.2.1); GUF2 gets the "
             "moments right but its symmetric interval [-48, 148] includes infeasible negative values. A software test "
             "that only probes inputs away from zero will not reveal the failure (GUM-5 16.3.5). JCGM 101 centres its G2 "
             "intervals on the first-order estimate (0, 100, 2500) while GUM-5 centres them on the second-order "
             "estimate (50, 150, 2550): the combination of a first-order estimate with a second-order variance is what "
             "GUM-5 7.3.2 calls inconsistent (FX-03-GUM5-EX7). The library pairs estimate and variance of the same order.")


def fx03_gum5_ex8():
    """JCGM GUM-5:2026 Example 8 (read): gauge block, model (8.8), Tables 8.1 and 8.2; where the 32 -> 36 nm gap comes from."""
    from scipy import stats
    Lsh, Lnom = 50_000_623.0, 50_000_000.0
    sig = {"Ls": (25.0, 18), "D": (13 / math.sqrt(5), 24), "d1": (10 / 2.57, 5), "d2": (20 / 3, 8)}
    u_aS = 2e-6 / math.sqrt(3)
    u_th0, u_Dl = 0.2, 0.5 / math.sqrt(2)
    u_da_ct = math.sqrt((2e-6) ** 2 / 12 + (0.1e-6) ** 2 / 9)       # JCGM 101 eq. (4)
    u_dt_ct = math.sqrt(0.1**2 / 12 + 0.025**2 / 9)
    theta_hat, aS_hat = -0.1, 11.5e-6

    def guf(u_da, u_dt, t_sd):
        terms = {k: (v[0] * (math.sqrt(v[1] / (v[1] - 2)) if t_sd else 1.0), v[1]) for k, v in sig.items()}
        terms["da"] = (Lsh * abs(theta_hat) * u_da, 50)
        terms["dt"] = (Lsh * aS_hat * u_dt, 2)
        uc2 = sum(t[0] ** 2 for t in terms.values())
        nu = uc2**2 / sum(t[0] ** 4 / t[1] for t in terms.values())
        return math.sqrt(uc2), nu

    uA, nuA = guf(0.58e-6, 0.029, False)                            # JCGM 100 H.1 standard uncertainties
    tq = stats.t.ppf(0.995, math.floor(nuA))
    ivA = (838 - tq * uA, 838 + tq * uA)
    uB, nuB = guf(u_da_ct, u_dt_ct, False)                          # CTrap variances of Table 8.1
    uC, _ = guf(u_da_ct, u_dt_ct, True)                             # + t-distribution standard deviations
    varLs = sig["Ls"][0] ** 2 * 18 / 16
    varB = u_da_ct**2 * (theta_hat**2 + u_th0**2 + u_Dl**2) + (aS_hat**2 + u_aS**2) * u_dt_ct**2
    var_exact = varLs * (1 + varB) + Lsh**2 * varB + sum(v[0] ** 2 * v[1] / (v[1] - 2) for k, v in sig.items() if k != "Ls")
    uD = math.sqrt(var_exact)                                        # + bilinear terms: exact variance of (8.8)

    M = 2_000_000
    g = np.random.default_rng(8)
    Ls = Lsh + 25 * g.standard_t(18, M)
    D = 215 + 5.8 * g.standard_t(24, M)
    d1 = 3.9 * g.standard_t(5, M)
    d2 = 6.7 * g.standard_t(8, M)
    aS = g.uniform(9.5e-6, 13.5e-6, M)
    th0 = g.normal(-0.1, 0.2, M)
    Dl = 0.5 * np.sin(2 * np.pi * g.uniform(size=M))

    def ctrap(a, b, d):
        a_s = (a - d) + 2 * d * g.uniform(size=M)
        return a_s + ((a + b) - 2 * a_s) * g.uniform(size=M)

    da = ctrap(-1e-6, 1e-6, 0.1e-6)
    dt = ctrap(-0.05, 0.05, 0.025)
    dL = Ls + D + d1 + d2 - Ls * (da * (th0 + Dl) + aS * dt) - Lnom
    srt = np.sort(dL)
    k99 = int(round(0.99 * M))
    j = int(np.argmin(srt[k99:] - srt[: M - k99]))
    lo, hi = srt[j], srt[j + k99]
    se_u = dL.reshape(20, -1).std(1).std(ddof=1) / math.sqrt(20)
    # the uncertainty of the exact model with Table 8.1 printed scales (5.8, 3.9, 6.7) rather than 13/sqrt5 etc.
    var_exact_printed = varLs * (1 + varB) + Lsh**2 * varB + 5.8**2 * 24 / 22 + 3.9**2 * 5 / 3 + 6.7**2 * 8 / 6
    ok_guf = round(uA) == 32 and math.floor(nuA) == 16 and round(ivA[0]) == 745 and round(ivA[1]) == 931
    ok_scales = round(sig["D"][0], 1) == 5.8 and round(sig["d1"][0], 1) == 3.9 and round(sig["d2"][0], 1) == 6.7
    ok_mcm = round(dL.mean()) == 838 and round(dL.std()) == 36 and abs(lo - 745) <= 1.5 and abs(hi - 932) <= 1.5
    ok_exact = abs(dL.std() - math.sqrt(var_exact_printed)) <= 3 * se_u + 0.02
    ok = ok_guf and ok_scales and ok_mcm and ok_exact
    add("FX-03-GUM5-EX8", "03", "GUM-5 Example 8: gauge block, and a decomposition of the 32 nm (GUF) to 36 nm (MCM) gap",
        {"model": "(8.8): dL = Ls + D + d1 + d2 - Ls[da(theta0 + Delta) + alphaS dtheta] - Lnom", "input_table": "GUM-5 Table 8.1",
         "D": "t24(215, 5.8^2) nm", "d1": "t5(0, 3.9^2) nm", "d2": "t8(0, 6.7^2) nm", "dalpha": "CTrap(-1e-6, 1e-6, 0.1e-6)",
         "dtheta": "CTrap(-0.05, 0.05, 0.025)", "draws": M},
        {"GUF_H1_inputs": {"u_nm": r(uA, 5), "nu_eff": r(nuA, 4), "shortest_99_nm": r(list(ivA), 5)},
         "GUF_CTrap_variances": {"u_nm": r(uB, 5), "nu_eff": r(nuB, 4), "u_dtheta": r(u_dt_ct, 5), "u_dalpha": r(u_da_ct, 5)},
         "GUF_plus_t_standard_deviations_u_nm": r(uC, 5), "exact_variance_u_nm": r(uD, 5),
         "exact_variance_printed_scales_u_nm": r(math.sqrt(var_exact_printed), 5),
         "MCM": {"mean_nm": r(dL.mean(), 5), "u_nm": r(dL.std(), 4), "mcse_u": r(se_u, 2), "shortest_99_nm": r([lo, hi], 5)},
         "published": {"GUF": [838, 32, [745, 931]], "MCM": [838, 36, [745, 932]], "nu": 16}},
        "first-order propagation with Welch-Satterthwaite (rounded down) and a scaled t; JCGM 101 eq. (4) CTrap variance "
        "(b - a)^2/12 + d^2/9; exact variance of model (8.8) for independent inputs; Monte Carlo with shortest interval",
        "GUM-5 Table 8.2 reproduced: GUF 838 nm, 32 nm, nu = 16, [745, 931] nm; MCM 838 nm, 36 nm, [745, 932] nm "
        "within 1.5 nm; the scales 5.8, 3.9 and 6.7 nm follow from 13/sqrt(5), 10/2.57 and 20/3; the exact variance "
        "of (8.8) equals the Monte Carlo variance within 3 MCSE", bool(ok), "published_value_reproduced",
        note="The GUF row uses the JCGM 100 H.1 standard uncertainties (u(dtheta) = 0.029 C), while the MCM row samples "
             "the CTrap of Table 8.1, whose standard deviation is 0.0300 C; with the CTrap variances the GUF gives "
             "32.0 nm and nu = 15. The gap then builds up as 31.7 (H.1 inputs), 32.0 (CTrap variances), 33.6 (t standard "
             "deviations sigma sqrt(nu/(nu - 2))) and 35.7 nm (bilinear terms, the exact variance); the increments are "
             "sequential and depend on the order. At 1.3e6 trials the upper 99 % endpoint has a run-to-run standard "
             "deviation of about 0.5 nm, so the printed "
             "932 and a computed 931.3 agree.")


def fx03_gum5_ex2():
    """JCGM GUM-5:2026 Example 2 (read): benzo[a]pyrene by internal standard; a bivariate t with one degree of freedom."""
    f, uf, mI, um, AE, AI = 0.616, 0.017, 0.2455, 0.0036, 85114.0, 917546.0
    S = np.array([[548861202.0, -1220621757.0], [-1220621757.0, 11877338582.0]])   # 2.4.2.3, nu = n - N = 1
    n_rep = 3
    uAE, uAI, cA = math.sqrt(S[0, 0] / 2 / n_rep), math.sqrt(S[1, 1] / 2 / n_rep), S[0, 1] / 2 / n_rep
    cfm = -3.3e-5
    mE = f * AE / AI * mI
    c = np.array([mE / f, mE / mI, mE / AE, -mE / AI])
    u = np.array([uf, um, uAE, uAI])
    nu = np.array([9, np.inf, 2, 2])
    terms = (c * u) ** 2
    cov_terms = np.array([2 * c[0] * c[1] * cfm, 2 * c[2] * c[3] * cA])
    u2 = terms.sum() + cov_terms.sum()
    nu_ws = u2**2 / np.sum(terms**2 / nu)
    R = np.eye(4)
    R[0, 1] = R[1, 0] = cfm / (uf * um)
    R[2, 3] = R[3, 2] = cA / (uAE * uAI)
    nu_r = u2**2 / sum(R[i, j] ** 2 * terms[i] * terms[j] / nu[i] for i in range(4) for j in range(4) if np.isfinite(nu[i]))
    k_r = stats.t.ppf(0.975, nu_r)
    guf_iv = (mE - k_r * math.sqrt(u2), mE + k_r * math.sqrt(u2))
    # Table 2.2 as printed is computed from the rounded factors (these checks test the source's own arithmetic)
    rounded_terms = [(2.28e-2 * 1.7e-2) ** 2, (5.71e-2 * 3.6e-3) ** 2, (1.65e-7 * 9.6e3) ** 2, (1.53e-8 * 4.4e4) ** 2]
    # MCM: bivariate normal for (f, mISE), bivariate t with 1 degree of freedom and scale S/n for the mean areas,
    # negative draws rejected (JCGM 101 9.4.2.1.1 note)
    g = np.random.default_rng(2)
    M = 4_000_000
    FM = g.multivariate_normal([f, mI], [[uf**2, cfm], [cfm, um**2]], M)
    Z = g.standard_normal((M, 2)) @ np.linalg.cholesky(S / n_rep).T
    A = np.array([AE, AI]) + Z / np.sqrt(g.chisquare(1, M))[:, None]
    keep = (FM > 0).all(1) & (A > 0).all(1)
    y = FM[keep, 0] * A[keep, 0] / A[keep, 1] * FM[keep, 1]
    srt = np.sort(y)
    m = srt.size
    k95 = int(round(0.95 * m))
    j = int(np.argmin(srt[k95:] - srt[: m - k95]))
    lo, hi = srt[j], srt[j + k95]
    batch_sd = y[: (m // 10) * 10].reshape(10, -1).std(1)
    ok = (round(uAE) == 9564 and round(uAI) == 44492 and round(cA / 1e8, 2) == -2.03
          and round(mE, 3) == 0.014 and round(math.sqrt(u2), 3) == 0.002 and round(u2 * 1e6, 1) == 4.1
          and round(terms.sum() * 1e6, 1) == 3.1 and round(R[0, 1], 2) == -0.54 and round(R[2, 3], 2) == -0.48
          and round(nu_ws, 1) == 5.2 and round(nu_r, 1) == 4.8 and round(stats.t.ppf(0.975, nu_ws), 1) == 2.5
          and round(k_r, 1) == 2.6 and round(guf_iv[0], 3) == 0.009 and round(guf_iv[1], 3) == 0.019
          and all(abs(t / pt - 1) < 0.005 for t, pt in zip(rounded_terms, (1.50e-7, 4.23e-8, 2.50e-6, 4.53e-7)))
          and round(c[0] * c[1] * 1e3, 2) == 1.30 and round(c[2] * c[3] * 1e15, 2) == -2.52
          and round(cov_terms[0] * 1e8, 2) == -8.59 and round(2 * 2.52e-15 * 2.03e8 * 1e6, 2) == 1.02
          and 0.9 < keep.mean() < 0.95 and round(float(np.median(y)), 3) == 0.014 and lo < 1e-3 and round(hi, 3) == 0.032
          and batch_sd.max() > 3 * batch_sd.min())
    add("FX-03-GUM5-EX2", "03", "GUM-5 Example 2: benzo[a]pyrene, where the Monte Carlo mean and SD do not exist but the interval does",
        {"model": "mE = f AE / AISE mISE", "f": [f, uf, 9], "mISE_ng": [mI, um], "AE": AE, "AISE": AI, "cov_f_mISE": cfm,
         "S_areas": S.tolist(), "replicates": n_rep, "draws": M},
        {"mE_ng": r(mE, 6), "u_from_S": r([uAE, uAI], 6), "cov_areas_from_S": r(cA, 6), "sensitivities": r(c, 4),
         "variance_terms": r(terms, 4), "covariance_terms": r(cov_terms, 4), "u2": r(u2, 4), "u2_without_covariance": r(terms.sum(), 4),
         "u_ng": r(math.sqrt(u2), 4), "r_f_mISE": r(R[0, 1], 4), "r_AE_AISE": r(R[2, 3], 4), "nu_eff": r(nu_ws, 4),
         "nu_eff_correlated": r(nu_r, 4), "k_correlated": r(k_r, 4), "U_ng": r(k_r * math.sqrt(u2), 4),
         "GUF_95_ng": r(list(guf_iv), 4), "MCM_retained_fraction": r(keep.mean(), 4), "MCM_median_ng": r(float(np.median(y)), 4),
         "MCM_shortest_95_ng": r([lo, hi], 4), "MCM_batch_sd_range_ng": r([batch_sd.min(), batch_sd.max()], 3),
         "interval_width_ratio_MCM_to_GUF": r((hi - lo) / (guf_iv[1] - guf_iv[0]), 3)},
        "first-order propagation with the two input covariances; Welch-Satterthwaite and its correlated generalization "
        "(GUM-5 eq. 2.3); Monte Carlo with a bivariate normal and a bivariate t (nu = n - N = 1, JCGM 102 5.3.2), rejecting "
        "negative draws; shortest interval",
        "GUM-5 Tables 2.1-2.3 reproduced: u(AE) = 9564, u(AISE) = 44 492 and the covariance -2.03e8 follow from the S matrix "
        "of 2.4.2.3; mE = 0.014 ng, u = 0.002 ng, u^2 = 4.1e-6 (3.1e-6 without covariances), r = -0.54 and -0.48, nu_eff "
        "5.2 and 4.8, k = 2.5 and 2.6, GUF interval [0.009, 0.019]; the Table 2.2 terms from the rounded factors; MCM "
        "keeps about 93 % of draws, median 0.014 ng, shortest interval [about 0, 0.032] ng", bool(ok), "published_value_reproduced",
        note="The areas enter the GUF with 2 degrees of freedom each, but the Monte Carlo with a bivariate t of 1 degree "
             "of freedom (nu = n - N for N = 2 quantities from n = 3 joint indications): the two methods do not use the "
             "same state of knowledge. With nu = 1 the output has no mean or standard deviation; the batch standard "
             "deviations of ten Monte Carlo batches scatter by more than a factor of three, so a library must not report "
             "them, while quantiles and the shortest interval are stable. The printed U = 0.0052 ng is 2.6 x 0.0020 from "
             "rounded factors (unrounded 0.0052544, which is 0.0053 at two digits), and the printed ratio 3.2 of the "
             "interval widths uses the rounded "
             "endpoints (unrounded 3.05). Covariances raise u^2 by 30 % (the text says the uncorrelated value is some "
             "25 % smaller; it is 23 % smaller).")


def fx03_gum5_ex5():
    """JCGM GUM-5:2026 Example 5 (read): greenhouse-gas inventory, repeated activity data as one quantity."""
    A = np.array([56317.0920] * 3 + [67.1856] * 3)
    UA = np.array([38.6, 1.6, 1.6, 50.7, 1.6, 1.6]) / 100
    F = np.array([2.0438e-2, 3.5368e-6, 3.0984e-6, 1.9127e-2, 4.8654e-5, 3.3578e-7])
    UF = np.array([2.7, 80.0, 216.3, 2.0, 80.0, 216.3]) / 100
    sc = np.array([11 / 3, 25, 298, 11 / 3, 25, 298])
    printed_sE = np.array([4220.2623, 4.9795, 51.9987, 4.7120, 0.0817, 0.0067])
    printed_u = np.array([833.1844, 2.0329, 57.3860, 1.2198, 0.0334, 0.0074])
    k = 1.96                                            # the relative expanded uncertainties are for 95 %
    uA, uF = UA / k * A, UF / k * F
    sE = sc * A * F
    ui = sc * np.sqrt(A**2 * uF**2 + F**2 * uA**2)
    uind2 = float((ui**2).sum())
    extra = 2 * sc[1] * F[1] * sc[2] * F[2] * uA[1] ** 2 + 2 * sc[4] * F[4] * sc[5] * F[5] * uA[4] ** 2   # (5.9)
    ucor2 = uind2 + extra
    # direct check of (5.7): reparametrized model with A2 = A3 and A5 = A6
    ucor2_direct = float(sum(sc[i] ** 2 * (A[i] ** 2 * uF[i] ** 2 + F[i] ** 2 * uA[i] ** 2) for i in (0, 3))
                         + sum(A[i] ** 2 * (sc[i] ** 2 * uF[i] ** 2 + sc[i + 1] ** 2 * uF[i + 1] ** 2)
                               + (sc[i] * F[i] + sc[i + 1] * F[i + 1]) ** 2 * uA[i] ** 2 for i in (1, 4)))
    F1_implied = printed_sE[0] / sc[0] / A[0]
    lam_printed = lambda ra, rf: (rf**2 + 3 * ra**2) / (rf**2 + ra**2)              # (5.12) as printed
    # (5.7) with six equal terms merges only the pairs (2,3) and (5,6): 6 s^2 A^2 uF^2 + 10 F^2 s^2 uA^2, not 18
    Av, Fv, uAv, uFv = 2.0, 3.0, 0.7, 0.4
    cor_57 = 2 * (Av**2 * uFv**2 + Fv**2 * uAv**2) + 2 * (Av**2 * 2 * uFv**2 + (2 * Fv) ** 2 * uAv**2)
    coef_uA = (cor_57 - 6 * Av**2 * uFv**2) / (Fv**2 * uAv**2)
    lam = lambda ra, rf: (6 * rf**2 + coef_uA * ra**2) / (6 * rf**2 + 6 * ra**2)
    U_from_inputs = k * math.sqrt(uind2)
    ok = (np.allclose(ui, printed_u, atol=1e-4, rtol=0) and round(math.sqrt(uind2), 2) == 835.16
          and round(math.sqrt(ucor2), 2) == 835.16 and extra > 0 and abs(ucor2 - ucor2_direct) < 1e-6
          and round(printed_sE.sum(), 4) == 4282.0409
          and all(abs(sE - printed_sE) <= sE * 0.5 * 10.0 ** (np.floor(np.log10(F)) - 4) / F + 5e-5 + 1e-9)
          and round(F1_implied, 6) == 2.0438e-2 and abs(coef_uA - 10) < 1e-9 and abs(lam(1.0, 0.0) - 5 / 3) < 1e-12
          and abs(lam(0.0, 1.0) - 1) < 1e-12 and abs(lam_printed(1.0, 0.0) - 3) < 1e-12)
    add("FX-03-GUM5-EX5", "03", "GUM-5 Example 5: greenhouse-gas inventory; repeated activity data are one quantity",
        {"model": "E = sum s_i A_i F_i", "A_TJ": A.tolist(), "Urel_A": UA.tolist(), "F_kt_per_TJ": F.tolist(), "Urel_F": UF.tolist(),
         "s": ["11/3", 25, 298, "11/3", 25, 298], "coverage_factor": k},
        {"u_i_kt": r(ui, 6), "u_ind_kt": r(math.sqrt(uind2), 8), "u_cor_kt": r(math.sqrt(ucor2), 8),
         "u_cor_minus_u_ind_kt": r(math.sqrt(ucor2) - math.sqrt(uind2), 3), "E_total_table_5_2_kt": r(printed_sE.sum(), 8),
         "E1_from_table_5_1_kt": r(sE[0], 8), "F1_implied_by_table_5_2": r(F1_implied, 6),
         "U95_from_inputs_kt": r(U_from_inputs, 5), "coefficient_uA_from_5_7": r(coef_uA, 6),
         "lambda_max_from_5_7": r(lam(1.0, 0.0), 6), "u_factor_max_from_5_7": r(math.sqrt(lam(1.0, 0.0)), 4),
         "lambda_max_printed_5_12": 3.0},
        "first-order propagation (5.5) with u = Urel x value / 1.96; the reparametrized model (5.7) with A2 = A3 and "
        "A5 = A6, checked against the closed-form difference (5.9); limits of the variance ratio (5.12)",
        "GUM-5 5.4.6-5.4.14 reproduced: all six budget entries of Table 5.3 to four decimals, u_ind = 835.16 kt, "
        "u_cor = 835.16 kt with u_cor > u_ind by the amount (5.9) gives, the total 4282.0409 kt of Table 5.2, every "
        "row of Table 5.2 within the rounding of the five-digit emission factors, and the ratio lambda between 1 and 5/3 for the pair structure of (5.7)", bool(ok), "published_value_reproduced",
        note="The coverage factor is 1.96: with k = 2 the budget gives 818.46 kt. The first row of Table 5.2 (4220.2623 "
             "kt) implies F1 = 2.043750e-2, which rounds to the printed 2.0438e-2; computing from the printed F1 gives "
             "4220.3653 kt, 0.1 kt more. The inventory's reported expanded uncertainty 1635 kt is close to, but not, "
             "the 1636.9 kt these inputs give, and the example does not say how it was obtained. Repeated inputs with "
             "identical values and uncertainties are a signal that they may be one quantity; the library should flag "
             "them and ask, not silently treat them as independent (02 B). The correlation changes nothing here "
             "because one term (CO2 from gas oil) dominates. Equation (5.11) is said to follow from (5.7) but prints "
             "the coefficient 18; with six equal terms (5.7) merges only two pairs and gives 10, so the idealized "
             "variance ratio is at most 5/3 (u factor 1.29), not 3 (u factor 1.73) as (5.12) and 5.4.14 state. For a "
             "merged pair the ratio is at most 2 in general (Cauchy-Schwarz).")


def fx05_gum5_ex11():
    """JCGM GUM-5:2026 Example 11 (read): tumour-section area from a parametric Fourier fit; order selection."""
    m = 38
    tab = np.array([[1, 0.96, 38, 39, 46], [2, 0.63, 23, 25, 34], [3, 0.60, 25, 30, 40], [4, 0.43, 23, 31, 41],
                    [5, 0.43, 27, 39, 48], [6, 0.39, 30, 48, 55], [7, 0.40, 33, 59, 62], [8, 0.39, 37, 73, 68],
                    [9, 0.40, 41, 90, 76], [10, 0.41, 45, 112, 83], [11, 0.43, 49, 141, 90], [12, 0.44, 52, 180, 97],
                    [13, 0.44, 56, 236, 104], [14, 0.40, 59, 325, 110], [15, 0.37, 63, 485, 117]])

    def stated(n, rmsr):                    # 11.3.8-11.3.9: 2m data, 4n + 2 parameters
        chi = rmsr**2 * (2 * m - 4 * n - 2)
        pp, N = 4 * n + 2, 2 * m
        return chi + 2 * pp, chi + 2 * pp + 2 * pp * (pp + 1) / (N - pp - 1), chi + pp * math.log(N)

    def per_coordinate(n, rmsr):            # reconstruction: half the chi-square, 38 points
        h = rmsr**2 * (2 * m - 4 * n - 2) / 2
        aic = h + 2 * (2 * n + 1)
        return aic, aic + 2 * (2 * n + 2) * (2 * n + 3) / (m - 2 * n - 3), h + (2 * n + 2) * math.log(m)

    st = np.array([stated(int(rw[0]), rw[1]) for rw in tab])
    argmin_stated = [int(tab[np.argmin(st[:, k]), 0]) for k in range(3)]
    argmin_printed = [int(tab[np.argmin(tab[:, 2 + k]), 0]) for k in range(3)]
    n_consistent = 0
    for rw in tab:
        vals = [per_coordinate(int(rw[0]), rw[1] + d) for d in (-0.005, 0.005)]
        for k in range(3):
            lo, hi = min(v[k] for v in vals), max(v[k] for v in vals)
            n_consistent += int(lo - 1.0 <= rw[2 + k] <= hi + 0.5)          # truncated or rounded
    # crude approach of 11.5.1 / 11.6.1: inner and outer pixel areas as rectangle limits
    crude_mean, crude_u = (47 + 85) / 2, (85 - 47) / (2 * math.sqrt(3))
    # orientation of the area formula (11.4): counterclockwise ellipse x = a cos, y = b sin
    a_e, b_e = 3.0, 2.0
    tt = np.linspace(0, 1, 2001)[:-1]
    xs, ys = a_e * np.cos(2 * np.pi * tt), b_e * np.sin(2 * np.pi * tt)
    X = np.column_stack([np.ones_like(tt), np.cos(2 * np.pi * tt), np.sin(2 * np.pi * tt)])
    bx = np.linalg.lstsq(X, xs, rcond=None)[0]
    cy = np.linalg.lstsq(X, ys, rcond=None)[0]
    area_11_4 = math.pi * 1 * (bx[2] * cy[1] - bx[1] * cy[2])
    shoelace = 0.5 * float(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
    ok = (argmin_printed == [2, 2, 2] and argmin_stated == [2, 2, 2] and n_consistent == 45
          and abs(st[0, 0] - 76.5) < 0.1 and crude_mean == 66 and round(crude_u) == 11
          and abs(area_11_4 + math.pi * a_e * b_e) < 1e-9 and abs(shoelace - math.pi * a_e * b_e) < 1e-3)
    add("FX-05-GUM5-EX11", "05", "GUM-5 Example 11: Fourier-curve area; the information criteria of Table 11.1 and their convention",
        {"points": m, "table_11_1_n_RMSR_AIC_AICc_BIC": tab.tolist(), "crude_limits": [47, 85], "ellipse_axes": [a_e, b_e]},
        {"stated_formula_criteria_n1": r(list(st[0]), 4), "argmin_stated_formulas": argmin_stated, "argmin_printed": argmin_printed,
         "printed_entries_consistent_with_per_coordinate_convention": n_consistent, "crude_estimate": crude_mean,
         "crude_u": r(crude_u, 4), "area_formula_11_4_ccw_ellipse": r(area_11_4, 6), "shoelace_ccw_ellipse": r(shoelace, 6)},
        "chi-square from the printed RMSR, chi2 = RMSR^2 (2m - 4n - 2); AIC, AICc and BIC with the substitutions of "
        "11.3.9; a per-coordinate reconstruction; rectangle from the inner and outer pixel areas; formula (11.4) and "
        "the shoelace formula on an ellipse",
        "all three printed criteria and the stated formulas select n = 2; the crude result 66 and u = 11 of 11.6.1 "
        "reproduced; the 45 criteria of Table 11.1 lie within truncation or rounding of an ad hoc per-coordinate "
        "reconstruction (which does not fit Table 11.2)", bool(ok),
        "published_value_reproduced",
        note="The coordinates are given only in figure 11.1, so the Fourier fits and the Monte Carlo result (65.4, u = 1.6) "
             "are not reproduced. The printed AIC and BIC of Table 11.1 are about half of what the formulas of 11.3.9 "
             "give with the printed RMSR (AIC 76.5 instead of 38 for n = 1); for AICc the ratio rises from 0.50 to 0.67. "
             "An ad hoc reconstruction (half the chi-square on 38 points, 2n + 1 parameters in AIC and 2n + 2 in AICc "
             "and BIC) fits Table 11.1, but on Table 11.2 (m = 113) it matches only if m is replaced by about 56, so it "
             "is not a convention GUM-5 applied and the library must not adopt it. The "
             "selection n = 2 is the same either way, and GUM-5 overrides it with the RMSR plateau (n = 6) on grounds "
             "of fit to the outline. Clause 11.5.5 gives the Monte Carlo estimate 65.4 and 11.6.1 repeats it as 65.0. "
             "Formula (11.4) returns minus the area for a counterclockwise boundary, so the library must fix the "
             "orientation or take the absolute value.")


def fx03_jcgm101_mass():
    """JCGM 101:2008 9.3 (read): mass calibration with buoyancy; first-order LPU understates u by 40 %."""
    mR, umR, dm, udm = 100_000.000, 0.050, 1.234, 0.020          # mg
    rho_a, ha, rho_W, hW, rho_R, hR = 1.20, 0.10, 8000.0, 1000.0, 8000.0, 50.0
    rho_a0, m_nom = 1.2, 100_000.0
    ua, uW, uR = ha / math.sqrt(3), hW / math.sqrt(3), hR / math.sqrt(3)
    S0 = mR + dm
    u1 = math.sqrt(umR**2 + udm**2)                                # first order: the model is additive
    # quadratic terms of the note to GUM 5.1.2: only the mixed second derivatives in rho_a are non-zero
    so_W = S0 / rho_W**2 * ua * uW
    so_R = S0 / rho_R**2 * ua * uR
    u2 = math.sqrt(u1**2 + so_W**2 + so_R**2)
    # exact variance: dm = S (1 + D G) - m_nom with D = rho_a - rho_a0, G = 1/rho_W - 1/rho_R, independent
    EinvW = math.log((rho_W + hW) / (rho_W - hW)) / (2 * hW)
    EinvR = math.log((rho_R + hR) / (rho_R - hR)) / (2 * hR)
    Einv2W = 1 / ((rho_W - hW) * (rho_W + hW))
    Einv2R = 1 / ((rho_R - hR) * (rho_R + hR))
    EG2 = Einv2W - 2 * EinvW * EinvR + Einv2R
    varC = ua**2 * EG2                                             # E[D] = 0, so E[C] = 0
    var_exact = u1**2 * (1 + varC) + S0**2 * varC
    M = 2_000_000
    g = np.random.default_rng(1013)
    S = g.normal(mR, umR, M) + g.normal(dm, udm, M)
    ra = g.uniform(rho_a - ha, rho_a + ha, M)
    rW = g.uniform(rho_W - hW, rho_W + hW, M)
    rR = g.uniform(rho_R - hR, rho_R + hR, M)
    y = S * (1 + (ra - rho_a0) * (1 / rW - 1 / rR)) - m_nom
    srt = np.sort(y)
    k95 = int(round(0.95 * M))
    j = int(np.argmin(srt[k95:] - srt[: M - k95]))
    lo, hi = srt[j], srt[j + k95]
    se_u = y.reshape(20, -1).std(1).std(ddof=1) / math.sqrt(20)
    z = stats.norm.ppf(0.975)
    iv1, iv2 = (dm - z * u1, dm + z * u1), (dm - z * u2, dm + z * u2)
    iv2p = (dm - z * round(u2, 4), dm + z * round(u2, 4))            # Table 6 forms the GUF2 interval from u = 0.0750
    d1 = (abs(round(iv1[0], 4) - 1.0834), abs(round(iv1[1], 4) - 1.3825))       # as printed: from rounded endpoints
    d2 = (abs(round(iv2p[0], 4) - 1.0834), abs(round(iv2p[1], 4) - 1.3825))
    q_sym = np.quantile(y, [0.025, 0.975])
    ok = (round(u1, 4) == 0.0539 and round(u2, 4) == 0.0750 and [round(v, 4) for v in iv1] == [1.1285, 1.3395]
          and [round(v, 4) for v in iv2p] == [1.0870, 1.3810] and [round(v, 4) for v in iv2] == [1.0871, 1.3809] and [round(v, 4) for v in d1] == [0.0451, 0.0430]
          and [round(v, 4) for v in d2] == [0.0036, 0.0015] and abs(y.mean() - dm) < 4 * y.std() / math.sqrt(M)
          and abs(y.std() - 0.0754) < 3e-4 and abs(y.std() - math.sqrt(var_exact)) < 3 * se_u + 1e-5
          and abs((hi - lo) - (1.3825 - 1.0834)) < 1.5e-3 and abs((hi + lo) / 2 - dm) < 3e-3)
    add("FX-03-JCGM101-MASS", "03", "JCGM 101 9.3 mass calibration: first-order u is 0.0539 mg, the exact u 0.0755 mg (printed MCM 0.0754)",
        {"model": "(24): dm = (mRc + dmRc)[1 + (rho_a - rho_a0)(1/rho_W - 1/rho_R)] - m_nom", "input_table": "JCGM 101 Table 5",
         "mRc_mg": [mR, umR], "dmRc_mg": [dm, udm], "rho_a": "R(1.10, 1.30)", "rho_W": "R(7000, 9000)", "rho_R": "R(7950, 8050)",
         "draws": M},
        {"u_GUF1_mg": r(u1, 6), "second_order_terms_mg": r([so_W, so_R], 4), "u_GUF2_mg": r(u2, 6), "u_exact_mg": r(math.sqrt(var_exact), 6),
         "MCM": {"mean_mg": r(y.mean(), 6), "u_mg": r(y.std(), 5), "mcse_u": r(se_u, 2), "shortest_95_mg": r([lo, hi], 6),
                 "symmetric_95_mg": r(list(q_sym), 6)},
         "GUF1_95_mg": r(list(iv1), 6), "GUF2_95_mg": r(list(iv2), 6), "d_GUF1": r(list(d1), 4), "d_GUF2": r(list(d2), 4),
         "ratio_MCM_to_GUF1": r(y.std() / u1, 3)},
        "first-order LPU (all sensitivities of the density terms vanish at the estimates); quadratic terms of the note "
        "to GUM 5.1.2; exact variance from the moments of 1/rho for rectangular densities; Monte Carlo with shortest "
        "interval; validation distances of JCGM 101 8.2 against the printed Monte Carlo interval",
        "JCGM 101 Table 6 reproduced: GUF1 u = 0.0539 mg and [1.1285, 1.3395] mg, GUF2 u = 0.0750 mg and [1.0870, 1.3810] mg, "
        "validation distances 0.0451/0.0430 (fails at delta = 0.005) and 0.0036/0.0015 (passes); Monte Carlo mean 1.2341 mg "
        "and u 0.0754 mg; the width 0.2991 mg of the shortest interval within 0.0015 mg and its centre within 0.003 mg of "
        "the estimate; the exact variance equals the Monte Carlo "
        "variance within 3 MCSE", bool(ok), "published_value_reproduced",
        note="All first-order sensitivities to the three densities are zero at the estimates (JCGM 101 Table 7), so the "
             "first-order budget sees an additive model; the bilinear term S (rho_a - rho_a0)(1/rho_W) contributes "
             "0.052 mg through the product of the air-density and weight-density uncertainties. This is the case GUM-5 "
             "5.6.3 cites as LPU understating u by some 40 %. The output distribution is symmetric about 1.234 mg, so "
             "the shortest interval sits on a flat optimum and its location is noisy (the printed one is centred at "
             "1.2330 mg); test its width and centre, not the endpoints. The printed GUF2 interval [1.0870, 1.3810] uses "
             "the rounded u = 0.0750; the unrounded 0.07496 gives [1.0871, 1.3809].")


def fx03_gum_h4():
    """JCGM 100:2008 H.4 (read): radon activity by liquid scintillation; ratio of means versus mean of ratios."""
    lam, T0, n = 1.25894e-4, 60.0, 6
    tS = np.array([243.74, 984.53, 1723.87, 2463.17, 3217.56, 3956.83])
    CS = np.array([15380, 14978, 14394, 13254, 12516, 11058.0])
    CB = np.array([4054, 3922, 4200, 3830, 3956, 3980.0])
    tx = np.array([367.37, 1107.66, 1846.99, 2586.28, 3340.68, 4079.94])
    Cx = np.array([41432, 38706, 35860, 32238, 29640, 26356.0])
    Rx = (Cx - CB) * np.exp(lam * tx) / T0
    RS = (CS - CB) * np.exp(lam * tS) / T0
    R = Rx / RS
    mx_, sx = Rx.mean(), Rx.std(ddof=1) / math.sqrt(n)
    mS_, sS = RS.mean(), RS.std(ddof=1) / math.sqrt(n)
    rxs = float(np.corrcoef(Rx, RS)[0, 1])
    ratio = mx_ / mS_
    urel_ratio = math.sqrt((sx / mx_) ** 2 + (sS / mS_) ** 2 - 2 * rxs * (sx / mx_) * (sS / mS_))
    urel_ratio_ignoring_r = math.sqrt((sx / mx_) ** 2 + (sS / mS_) ** 2)
    Rbar, urel_R = R.mean(), R.std(ddof=1) / math.sqrt(n) / R.mean()
    AS, uAS, mS, umS, mx, umx = 0.1368, 0.0018, 5.0192, 0.0050, 5.0571, 0.0010
    base = (uAS / AS) ** 2 + (umS / mS) ** 2 + (umx / mx) ** 2
    A1, ur1 = AS * mS / mx * ratio, math.sqrt(base + urel_ratio**2)
    A2, ur2 = AS * mS / mx * Rbar, math.sqrt(base + urel_R**2)
    pub_Rx = [652.46, 666.48, 665.80, 655.68, 651.87, 623.31]
    pub_RS = [194.65, 208.58, 211.08, 214.17, 213.92, 194.13]
    pub_R = [3.3520, 3.1953, 3.1543, 3.0615, 3.0473, 3.2107]
    pois_x = np.sqrt(Cx + CB) * np.exp(lam * tx) / T0
    pois_S = np.sqrt(CS + CB) * np.exp(lam * tS) / T0
    ok = (all(round(a, 2) == b for a, b in zip(Rx, pub_Rx)) and all(round(a, 2) == b for a, b in zip(RS, pub_RS))
          and all(round(a, 4) == b for a, b in zip(R, pub_R)) and round(mx_, 2) == 652.60 and round(sx, 2) == 6.42
          and round(mS_, 2) == 206.09 and round(sS, 2) == 3.79 and round(rxs, 3) == 0.646 and round(Rbar, 3) == 3.170
          and round(Rbar * urel_R, 3) == 0.046 and round(ratio, 3) == 3.167 and round(ratio * urel_ratio, 3) == 0.045
          and round(urel_ratio * 100, 2) == 1.42 and round(urel_R * 100, 2) == 1.44
          and round(AS * mS / mx * 3.167, 4) == 0.4300 and round(A1 * ur1, 4) == 0.0083
          and round(A2, 4) == 0.4304 and round(ur2 * 100, 2) == 1.95 and round(A2 * ur2, 4) == 0.0084)
    add("FX-03-GUM-H4", "03", "GUM H.4 radon activity: the ratio of correlated means needs r = 0.646; the mean ratio does not",
        {"lambda_per_min": lam, "T0_min": T0, "t_S": tS.tolist(), "C_S": CS.tolist(), "C_B": CB.tolist(), "t_x": tx.tolist(),
         "C_x": Cx.tolist(), "A_S": [AS, uAS], "m_S_g": [mS, umS], "m_x_g": [mx, umx]},
        {"R_x": r(Rx, 6), "R_S": r(RS, 6), "R": r(R, 5), "mean_R_x": r(mx_, 6), "s_mean_R_x": r(sx, 4), "mean_R_S": r(mS_, 6),
         "s_mean_R_S": r(sS, 4), "r_Rx_RS": r(rxs, 4), "ratio_of_means": r(ratio, 6), "urel_ratio": r(urel_ratio, 4),
         "urel_ratio_ignoring_correlation": r(urel_ratio_ignoring_r, 4), "mean_ratio": r(Rbar, 6), "urel_mean_ratio": r(urel_R, 4),
         "A_x_approach1": r(A1, 6), "urel_approach1": r(ur1, 4), "A_x_approach2": r(A2, 6), "urel_approach2": r(ur2, 4),
         "u_approach2": r(A2 * ur2, 4), "single_cycle_sd_over_poisson": r([Rx.std(ddof=1) / pois_x.mean(), RS.std(ddof=1) / pois_S.mean()], 3)},
        "decay- and background-corrected rates (H.21); means, standard deviations of the means and their correlation; "
        "approach 1: ratio of means with the correlation term (H.22b); approach 2: mean of the per-cycle ratios (H.23b)",
        "JCGM 100 Table H.8 and H.4.3 reproduced: all 18 per-cycle values, means 652.60 and 206.09 with 6.42 and 3.79, "
        "r = 0.646, mean ratio 3.170 (0.046), ratio of means 3.167 (0.045, 1.42 %); A_x = 0.4300 Bq/g with "
        "u = 0.0083 Bq/g (approach 1) and 0.4304 Bq/g with relative 1.95 % and u = 0.0084 Bq/g (approach 2)",
        bool(ok), "published_value_reproduced",
        note="Ignoring the correlation r = 0.646 would give 2.09 % instead of 1.42 % for the ratio, which is the point of "
             "approach 1. The printed approach-1 relative uncertainty 1.93e-2 computes to 1.94e-2 (also from the "
             "rounded components), and the printed 0.4300 uses the rounded ratio 3.167 (unrounded 0.429946, which rounds "
             "to 0.4299). The single-"
             "cycle scatter is 3.7 (sample) and 3.2 (standard) times the Poisson counting spread, against the text's "
             "two to three times; either way the counting statistics understate the observed variability, which "
             "already contains them. The printed decay factors 1.01563 and 1.01570 follow from lambda rounded to "
             "1.26e-4; the stated 1.25894e-4 gives 1.01562 and 1.01569.")


def fx02_gum_h6():
    """JCGM 100:2008 H.6 (read): Rockwell C hardness, a quantity defined by its measurement method."""
    d_bar, sp, delta, szS, m, sz, n, x, uS = 36.0, 0.45, 0.1, 0.10, 6, 0.11, 6, 1.5e-2, 0.5   # Rockwell scale units
    terms = {"repeatability": sp**2 / 5, "resolution": delta**2 / 12, "standard_machine_comparison": szS**2 / m,
             "calibration_machine_comparison": sz**2 / n, "transfer_block": (x * d_bar) ** 2 / 24, "national_standard": uS**2}
    uc2 = sum(terms.values())
    H = (100 * 0.002 - d_bar * 0.002) / 0.002
    ok = (round(uc2, 3) == 0.307 and round(math.sqrt(uc2), 2) == 0.55 and round(math.sqrt(uc2) * 0.002, 4) == 0.0011
          and round(H, 1) == 64.0 and round(math.sqrt(terms["repeatability"]), 2) == 0.20
          and round(math.sqrt(terms["transfer_block"]), 2) == 0.11 and round(terms["transfer_block"], 4) == 0.0122)
    add("FX-02-GUM-H6", "02", "GUM H.6 Rockwell C hardness: a method-defined quantity whose largest component is the definition itself",
        {"d_bar_scale_units": d_bar, "s_p": sp, "resolution": delta, "s_av_standard": [szS, m], "s_av_calibration": [sz, n],
         "x": x, "u_DeltaS": uS, "scale_unit_mm": 0.002},
        {"variance_terms": {k: r(v, 4) for k, v in terms.items()}, "uc2": r(uc2, 5), "uc": r(math.sqrt(uc2), 4),
         "uc_mm": r(math.sqrt(uc2) * 0.002, 3), "HRC": r(H, 4), "share_national_standard": r(terms["national_standard"] / uc2, 3)},
        "additive model (H.33a) with unit sensitivities; variance terms of (H.35)-(H.38)",
        "JCGM 100 H.6.5 reproduced: u_c^2 = 0.307 and u_c = 0.55 Rockwell units (0.0011 mm), hardness 64.0 HRC, "
        "repeatability component 0.20 and transfer-block component 0.11", bool(ok), "published_value_reproduced",
        note="The text writes (x z')^2/24 = 0.11 Rockwell scale unit; 0.11 is the standard uncertainty, the variance is "
             "0.0122. The component u(Delta_S) = 0.5, the national machine together with the incomplete definition of "
             "hardness, carries 81 % of the variance. GUM gives no split between the two; the component includes the "
             "definitional uncertainty of VIM 2.27, and no repetition on the user's machine reduces it (02, method-defined quantities).")


def fx10_tn1900_e20():
    """NIST TN 1900 E20 (read): thermal bath readings as an ARMA(1,2) series; exact Gaussian likelihood."""
    from scipy import linalg
    dev = [0.1024, 0.1054, 0.1026, 0.1042, 0.1026, 0.1039, 0.1065, 0.1052, 0.1067, 0.1072, 0.1054, 0.1049, 0.1082, 0.1039,
           0.1052, 0.1085, 0.1088, 0.1075, 0.1085, 0.1098, 0.1070, 0.1060, 0.1067, 0.1065, 0.1072, 0.1062, 0.1085, 0.1062,
           0.1034, 0.1049, 0.1044, 0.1057, 0.1060, 0.1082, 0.1052, 0.1060, 0.1057, 0.1072, 0.1072, 0.1077, 0.1103, 0.1090,
           0.1077, 0.1082, 0.1067, 0.1098, 0.1057, 0.1060, 0.1019, 0.1021, 0.0993, 0.1014, 0.0965, 0.1014, 0.0996, 0.0993,
           0.1003, 0.1006, 0.1026, 0.1014, 0.1039, 0.1044, 0.1024, 0.1037, 0.1060, 0.1024, 0.1039, 0.1070, 0.1054, 0.1065,
           0.1072, 0.1065, 0.1085, 0.1080, 0.1093, 0.1090, 0.1128, 0.1080, 0.1108, 0.1085, 0.1080, 0.1100, 0.1065, 0.1062,
           0.1057, 0.1052, 0.1057, 0.1034, 0.1037, 0.1009, 0.1009, 0.1044, 0.1021, 0.1021, 0.1029, 0.1037, 0.1049, 0.1082,
           0.1044, 0.1067]
    y = 50 + np.array(dev)
    n = y.size
    one = np.ones(n)

    def acov(phi, t1, t2):                       # autocovariances per unit innovation variance, from psi weights
        J = 3000
        psi = np.zeros(J)
        psi[0] = 1.0
        for j in range(1, J):
            psi[j] = phi * psi[j - 1] + (t1 if j == 1 else 0.0) + (t2 if j == 2 else 0.0)
        return np.array([psi[: J - h] @ psi[h:] for h in range(n)])

    def profile(par):
        phi, t1, t2 = par
        if abs(phi) >= 0.999:
            return None
        try:
            c = linalg.cho_factor(linalg.toeplitz(acov(phi, t1, t2)))
        except linalg.LinAlgError:
            return None
        g1 = linalg.cho_solve(c, one)
        mu = (one @ linalg.cho_solve(c, y)) / (one @ g1)
        res = y - mu
        s2 = (res @ linalg.cho_solve(c, res)) / n
        return mu, s2, one @ g1, 2 * np.log(np.diag(c[0])).sum()

    def nll(par):
        pr = profile(par)
        return 1e10 if pr is None else 0.5 * (n * math.log(pr[1]) + pr[3])

    best = min((optimize.minimize(nll, st, method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 5000})
                for st in ((0.85, -0.5, 0.3), (0.5, 0.0, 0.0))), key=lambda rr: rr.fun)
    phi, t1, t2 = best.x
    mu, s2, info, _ = profile(best.x)
    u_mu = math.sqrt(s2 / info)
    u_naive = y.std(ddof=1) / math.sqrt(n)
    u_longrun = math.sqrt(s2) * abs(1 + t1 + t2) / (1 - phi) / math.sqrt(n)
    ok = (round(mu, 4) == 50.1054 and round(phi, 4) == 0.8574 and round(t1, 4) == -0.5114 and round(t2, 4) == 0.3369
          and round(math.sqrt(s2), 3) == 0.002 and round(u_mu, 3) == 0.001 and 2.5 < u_mu / u_naive < 3.5
          and abs(u_longrun - u_mu) < 0.15 * u_mu)
    add("FX-10-TN1900-E20", "10", "TN 1900 E20 thermal bath: autocorrelation makes u(mean) about three times the naive value",
        {"readings_degC_minus_50": dev, "interval_min": 1, "model": "ARMA(1,2) with constant mean, Gaussian innovations"},
        {"mu": r(mu, 7), "phi": r(phi, 4), "theta1": r(t1, 4), "theta2": r(t2, 4), "sigma": r(math.sqrt(s2), 3),
         "u_mu": r(u_mu, 3), "u_naive": r(u_naive, 3), "ratio": r(u_mu / u_naive, 3), "u_long_run_approx": r(u_longrun, 3)},
        "exact Gaussian likelihood of ARMA(1,2) with the 100 x 100 Toeplitz covariance from psi weights; mean and "
        "innovation variance profiled; u(mu) from generalized least squares at the estimate; long-run variance check",
        "TN 1900 E20 reproduced with code independent of R arima: mu = 50.1054 C, phi = 0.8574, theta = -0.5114 and "
        "0.3369, sigma = 0.002 C, u(mu) = 0.001 C, about three times the naive s/sqrt(n); the long-run-variance "
        "approximation sigma |1 + theta1 + theta2| / ((1 - phi) sqrt(n)) agrees within 15 %", bool(ok),
        "published_value_reproduced",
        note="u(mu) here is conditional on the ARMA parameters; their own uncertainty adds a little. The order (1, 2) was "
             "chosen by AICc in TN 1900, so the reported u depends on a model-selection step that the library must "
             "record (05 B). An independent-sample formula on autocorrelated readings understates u by a factor of 3.3.")


def fx06_tn1900_e21():
    """NIST TN 1900 E21 (read): Newtonian constant of gravitation, random-effects MLE with correlated lab effects."""
    labs = ["NIST-82", "TRD-96", "LANL-97", "UWash-00", "BIPM-01", "UWup-02", "MSL-03", "HUST-05", "UZur-06", "HUST-09",
            "JILA-10", "BIPM-13", "ROSI-14", "UCI-14"]
    x = np.array([6.672482, 6.672900, 6.673984, 6.674255, 6.675590, 6.674220, 6.673870, 6.672220, 6.674252, 6.673490,
                  6.672340, 6.675540, 6.671910, 6.674350])
    u = np.array([0.000428, 0.000500, 0.000695, 0.000092, 0.000270, 0.000980, 0.000270, 0.000870, 0.000124, 0.000180,
                  0.000140, 0.000160, 0.000990, 0.000126])
    n = x.size
    Cr = np.eye(n)
    for a, b, rho in (("NIST-82", "LANL-97", 0.351), ("HUST-05", "HUST-09", 0.234)):
        i, j = labs.index(a), labs.index(b)
        Cr[i, j] = Cr[j, i] = rho

    def fit(Cm):
        def nll(pp):
            S = pp[1] ** 2 * Cm + np.diag(u**2)
            res = x - pp[0]
            return 0.5 * (np.linalg.slogdet(S)[1] + res @ np.linalg.solve(S, res))
        best = min((optimize.minimize(nll, (m0, t0), method="Nelder-Mead",
                                      options={"xatol": 1e-12, "fatol": 1e-14, "maxiter": 20000})
                    for m0 in (6.6735, 6.674) for t0 in (0.0005, 0.001, 0.002)), key=lambda rr: rr.fun)
        hh = 1e-7
        H = np.zeros((2, 2))
        for a in range(2):
            for b in range(2):
                ea, eb = np.eye(2)[a] * hh, np.eye(2)[b] * hh
                H[a, b] = (nll(best.x + ea + eb) - nll(best.x + ea - eb) - nll(best.x - ea + eb) + nll(best.x - ea - eb)) / (4 * hh * hh)
        return best.x[0], abs(best.x[1]), math.sqrt(np.linalg.inv(H)[0, 0])

    mu_c, tau_c, u_c = fit(Cr)
    mu_0, tau_0, u_0 = fit(np.eye(n))
    w = 1 / u**2
    wm = (w * x).sum() / w.sum()
    chi2 = (w * (x - wm) ** 2).sum()
    tau2_dl = max(0.0, (chi2 - (n - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    ws = 1 / (u**2 + tau2_dl)
    dl = (ws * x).sum() / ws.sum()
    ok = (round(mu_c, 5) == 6.67381 and round(u_c, 5) == 0.00031 and round(tau_c, 7) == 0.0010215
          and round(tau_c / np.median(u), 1) == 3.8 and abs(wm - 6.67408) < 5e-6)
    add("FX-06-TN1900-E21", "06", "TN 1900 E21 Newtonian constant: random-effects MLE gives 6.67381 with tau = 3.8 times the median u",
        {"labs": labs, "G_1e-11": x.tolist(), "u_1e-11": u.tolist(), "lab_effect_correlations": {"NIST-82/LANL-97": 0.351, "HUST-05/HUST-09": 0.234}},
        {"MLE_mu": r(mu_c, 7), "MLE_tau": r(tau_c, 5), "MLE_u_mu": r(u_c, 3), "tau_over_median_u": r(tau_c / np.median(u), 3),
         "MLE_without_correlations": r([mu_0, tau_0, u_0], 6), "weighted_mean": r(wm, 7), "weighted_mean_u": r(1 / math.sqrt(w.sum()), 3),
         "birge_ratio": r(math.sqrt(chi2 / (n - 1)), 3), "factor_to_reach_u_0.00031": r(0.00031 * math.sqrt(w.sum()), 3),
         "DerSimonian_Laird": r([dl, math.sqrt(tau2_dl), 1 / math.sqrt(ws.sum())], 6)},
        "Gaussian random-effects likelihood with covariance tau^2 C + diag(u^2), maximized numerically; u(mu) from the "
        "observed information; inverse-variance weighted mean, Birge ratio and DerSimonian-Laird for comparison",
        "TN 1900 E21 reproduced: MLE 6.67381 with u = 0.00031 and tau = 0.0010215 (3.8 times the median u_j); the "
        "inverse-variance weighted mean 6.67408 equals the CODATA 2014 value to the printed digits", bool(ok),
        "published_value_reproduced",
        note="The text attaches the correlation 0.234 to HUST-05 and HUST-07, but Exhibit 35 lists HUST-05 and HUST-09; "
             "the printed estimates reproduce with HUST-09 (with only the NIST/LANL correlation the fit gives 6.67379 and "
             "tau = 0.0010253). The weighted mean has u = 0.000049, and CODATA's 0.00031 "
             "corresponds to multiplying it by about 6.3, more than the Birge ratio 4.96. Random effects and expanded "
             "uncertainties give the same u here but different estimates (6.67381 against 6.67408). The uncorrelated "
             "weighted mean 6.6740765 lies 1.5e-6 from a rounding boundary; with the two correlations placed on the "
             "measurement errors (generalized least squares) it is 6.6740856, so the match with CODATA's 6.67408 is not "
             "a reproduction of CODATA's procedure.")


def fx05_tn1900_e17():
    """NIST TN 1900 E17 (read): errors-in-variables analysis function through the origin (ISO 6143 example B.2.2)."""
    x = np.array([0.0015, 0.1888, 1.9900, 3.7960, 5.6770, 7.1180, 9.2100, 10.9000])
    ux = np.array([0.00090, 0.00045, 0.00400, 0.03900, 0.01250, 0.01250, 0.02000, 0.02500])
    rr = np.array([60, 7786, 81700, 156200, 233300, 293000, 380600, 449700.0])
    ur = np.array([35.0, 135.7, 36.7, 223.2, 137.2, 245.5, 125.1, 321.8])

    def S_prof(beta, xx, rv):                      # true responses profiled out in closed form
        return float(np.sum((xx - beta * rv) ** 2 / (ux**2 + beta**2 * ur**2)))

    def fit(xx, rv):
        b0 = float(np.sum(xx * rv / ux**2) / np.sum(rv**2 / ux**2))
        res = optimize.minimize_scalar(lambda b: S_prof(b, xx, rv), bounds=(0.9 * b0, 1.1 * b0), method="bounded",
                                       options={"xatol": 1e-16})
        return res.x, res.fun

    beta, Smin = fit(x, rr)
    rho = (rr / ur**2 + beta * x / ux**2) / (1 / ur**2 + beta**2 / ux**2)
    xi = beta * rho
    g = np.random.default_rng(17)
    K = 10_000
    bs = np.array([fit(xi + ux * g.standard_normal(8), rho + ur * g.standard_normal(8))[0] for _ in range(K)])
    q = np.quantile(bs, [0.025, 0.975])
    xi0 = {r0: (beta * r0, float(np.std(bs * r0, ddof=1))) for r0 in (70_000, 370_000)}
    pub_xi = [0.0015, 0.1888, 1.9845, 3.7937, 5.6669, 7.1165, 9.2430, 10.9200]
    pub_rho = [61, 7774, 81711, 156202, 233329, 293014, 380569, 449619]
    ok = (round(beta * 1e5, 6) == 2.428724 and round(Smin, 5) == 6.16515
          and all(round(a, 4) == b for a, b in zip(xi, pub_xi)) and all(abs(a - b) <= 0.5 for a, b in zip(rho, pub_rho))
          and abs(bs.std(ddof=1) - 2.3389e-8) < 0.05 * 2.3389e-8 and abs(q[0] - 2.4242e-5) < 3e-9 and abs(q[1] - 2.4334e-5) < 3e-9
          and round(xi0[70_000][0], 4) == 1.7001 and round(xi0[370_000][0], 4) == 8.9863
          and abs(xi0[70_000][1] - 0.0016) < 0.05 * 0.0016 + 5e-5 and abs(xi0[370_000][1] - 0.0087) < 0.05 * 0.0087)
    add("FX-05-TN1900-E17", "05", "TN 1900 E17 gas analysis: errors-in-variables slope through the origin and its Monte Carlo uncertainty",
        {"x_umol_per_mol": x.tolist(), "u_x": ux.tolist(), "r": rr.tolist(), "u_r": ur.tolist(), "replicates": K},
        {"beta": r(beta, 7), "S_min": r(Smin, 6), "xi_hat": r(xi, 5), "rho_hat": r(rho, 7), "u_beta_MC": r(bs.std(ddof=1), 4),
         "beta_95_MC": r(list(q), 5), "xi0_r70000": r(list(xi0[70_000]), 4), "xi0_r370000": r(list(xi0[370_000]), 4)},
        "minimize S(beta) = sum (x_j - beta r_j)^2 / (u(x_j)^2 + beta^2 u(r_j)^2), the closed-form profile of the ISO "
        "criterion over the true responses; parametric Monte Carlo around the fitted true values",
        "TN 1900 E17 reproduced: beta = 2.428724e-5, S = 6.16515, all 16 fitted true values of Exhibit 26 (responses within 0.5), u(beta) = "
        "2.3389e-8 within 5 %, the 95 % interval [2.4242e-5, 2.4334e-5], and the predictions 1.7001 and 8.9863 umol/mol "
        "with u 0.0016 and 0.0087 within 5 % (Monte Carlo)", bool(ok), "published_value_reproduced",
        note="Profiling the true responses out turns the 9-parameter problem of TN 1900 into a one-dimensional "
             "minimization, which is the independent route here. TN 1900 notes that S is smaller than the value in "
             "ISO 6143 and that the prediction uncertainties are smaller than ISO's; the model drops the intercept "
             "because its uncertainty is three times its estimate.")


def fx05_tn1900_e7():
    """NIST TN 1900 E7 (read): thermistor calibration by a cubic, inverted by root selection in the calibrated range."""
    T = np.array([20.91, 25.42, 30.50, 34.96, 40.23, 34.93, 30.05, 25.03, 20.87, 16.41, 16.40, 39.34])
    I = np.array([20.85, 25.52, 30.70, 35.22, 40.47, 35.18, 30.25, 25.10, 20.81, 16.23, 16.22, 39.56])
    n = T.size

    def ols(deg):
        X = np.vander(T, deg + 1, increasing=True)
        b = np.linalg.lstsq(X, I, rcond=None)[0]
        res = I - X @ b
        return b, float(res @ res), X

    b, rss3, X = ols(3)
    s_res = math.sqrt(rss3 / (n - 4))
    se = np.sqrt(np.diag(s_res**2 * np.linalg.inv(X.T @ X)))
    pvals = 2 * stats.t.sf(np.abs(b / se), n - 4)
    rss2, rss4 = ols(2)[1], ols(4)[1]
    p_2to3 = stats.f.sf((rss2 - rss3) / (rss3 / (n - 4)), 1, n - 4)
    p_3to4 = stats.f.sf((rss3 - rss4) / (rss4 / (n - 5)), 1, n - 5)
    roots = np.sort(np.roots([b[3], b[2], b[1], b[0] - 27.68]).real)
    roots_printed_coef = np.sort(np.roots([-4.404e-5, 0.002773, 0.9722, -0.2785 - 27.68]).real)
    in_range = [float(x) for x in roots if 16 <= x <= 40]
    ok = (round(b[0], 4) == -0.2785 and round(b[1], 4) == 0.9722 and round(b[2], 6) == 0.002773
          and round(b[3] * 1e5, 3) == -4.404 and round(s_res, 3) == 0.012 and round(math.sqrt(s_res**2 + 0.01**2), 3) == 0.016
          and pvals[0] > 0.05 and all(pvals[1:] < 0.05) and p_2to3 < 0.05 and p_3to4 > 0.05
          and len(in_range) == 1 and round(in_range[0], 2) == 27.54
          and [round(x, 2) for x in roots_printed_coef] == [-135.14, 27.54, 170.57] and round(s_res / 0.0015) == 8)
    add("FX-05-TN1900-E7", "05", "TN 1900 E7 thermistor: cubic calibration function and its inversion by root selection",
        {"T_PRT_degC": T.tolist(), "I_thermistor_degC": I.tolist(), "u_PRT": 0.0015, "u_cable": 0.01, "I_new": 27.68},
        {"coefficients": r(b, 5), "s_residual": r(s_res, 4), "sigma_with_cable": r(math.sqrt(s_res**2 + 0.01**2), 4),
         "p_values": r(pvals, 3), "p_degree_2_to_3": r(p_2to3, 3), "p_degree_3_to_4": r(p_3to4, 3),
         "roots_at_27.68": r(roots, 6), "roots_from_printed_coefficients": r(roots_printed_coef, 6), "T_new": r(in_range[0], 6)},
        "ordinary least squares cubic of indication on reference temperature; t tests of coefficients; nested F tests "
        "for the degree; inversion by the real root inside the calibrated range",
        "TN 1900 E7 reproduced: coefficients -0.2785, 0.9722, 0.002773, -4.404e-5; residual SD 0.012 C and 0.016 C with "
        "the cable term; only the intercept is not significant; F tests keep degree 3 over 2 and reject degree 4; for "
        "I = 27.68 C the roots -135.14, 27.54 and 170.57 C and the in-range root 27.54 C; thermistor errors about 8 times "
        "the PRT uncertainty", bool(ok), "published_value_reproduced",
        note="The printed roots come from the rounded coefficients; the unrounded fit gives 170.58 for the third root. "
             "Root selection by the calibrated range is part of the analysis function and must fail explicitly when no "
             "root, or more than one, lies in the range (05 C5).")


def fx16_tn1900_e14():
    """NIST TN 1900 E14 (read): Weibull characteristic strength of alumina; MLE, profile interval, bootstrap mean."""
    sx = np.array([265, 272, 283, 309, 311, 320, 323, 324, 326, 334, 337, 351, 361, 366, 375, 380, 384, 389, 390, 390, 391,
                   392, 396, 396, 396, 396, 398, 403, 404, 429, 430, 435.0])
    m = sx.size

    def mle(v):
        lv = np.log(v)
        f = lambda a: np.sum(v**a * lv) / np.sum(v**a) - 1 / a - lv.mean()
        a = optimize.brentq(f, 0.5, 100.0)
        return a, (np.mean(v**a)) ** (1 / a)

    def loglik(a, sc, v=sx):
        return m * math.log(a) - m * a * math.log(sc) + (a - 1) * np.log(v).sum() - np.sum((v / sc) ** a)

    a_hat, s_hat = mle(sx)
    hh = np.array([1e-4 * a_hat, 1e-4 * s_hat])
    H = np.zeros((2, 2))
    th = np.array([a_hat, s_hat])
    for i in range(2):
        for j in range(2):
            ei, ej = np.eye(2)[i] * hh[i], np.eye(2)[j] * hh[j]
            H[i, j] = -(loglik(*(th + ei + ej)) - loglik(*(th + ei - ej)) - loglik(*(th - ei + ej)) + loglik(*(th - ei - ej))) / (4 * hh[i] * hh[j])
    cov = np.linalg.inv(H)
    ua, us = math.sqrt(cov[0, 0]), math.sqrt(cov[1, 1])
    rho = cov[0, 1] / (ua * us)
    lmax = loglik(a_hat, s_hat)
    crit = stats.chi2.ppf(0.95, 1) / 2

    def prof(sc):                                   # profile log-likelihood over the shape at fixed scale
        res = optimize.minimize_scalar(lambda a: -loglik(a, sc), bounds=(1, 40), method="bounded")
        return -res.fun

    lo = optimize.brentq(lambda sc: lmax - prof(sc) - crit, s_hat - 40, s_hat)
    hi = optimize.brentq(lambda sc: lmax - prof(sc) - crit, s_hat, s_hat + 40)
    eta = s_hat * math.gamma(1 + 1 / a_hat)
    dg = np.array([s_hat * math.gamma(1 + 1 / a_hat) * (-1 / a_hat**2) * special.digamma(1 + 1 / a_hat), math.gamma(1 + 1 / a_hat)])
    u_eta = math.sqrt(dg @ cov @ dg)
    g = np.random.default_rng(14)
    K = 10_000
    etas = np.empty(K)
    for k in range(K):
        ak, sk = mle(s_hat * g.weibull(a_hat, m))
        etas[k] = sk * math.gamma(1 + 1 / ak)
    q = np.quantile(etas, [0.025, 0.975])
    ok = (round(a_hat, 1) == 10.1 and round(s_hat) == 383 and round(ua, 1) == 1.4 and round(us, 1) == 7.1
          and round(lo) == 369 and round(hi) == 398 and round(eta) == 365 and round(rho, 2) == 0.31 and round(u_eta) == 8
          and round(etas.mean()) == 365 and abs(q[0] - 349) <= 1.5 and abs(q[1] - 379) <= 1.5)
    add("FX-16-TN1900-E14", "16", "TN 1900 E14 alumina: Weibull characteristic strength 383 MPa and mean strength 365 MPa",
        {"rupture_stress_MPa": sx.tolist(), "bootstrap_replicates": K},
        {"shape": r(a_hat, 5), "scale_MPa": r(s_hat, 6), "u_shape": r(ua, 3), "u_scale": r(us, 3), "corr": r(rho, 3),
         "profile_95_scale": r([lo, hi], 5), "wald_95_scale": r([s_hat - 1.96 * us, s_hat + 1.96 * us], 5),
         "mean_strength": r(eta, 5), "u_mean_delta": r(u_eta, 3), "bootstrap_mean": r(etas.mean(), 5),
         "bootstrap_95": r(list(q), 5)},
        "Weibull maximum likelihood (shape from the profile score equation, scale in closed form); observed information; "
        "profile-likelihood interval for the scale; delta method and parametric bootstrap for the mean strength",
        "TN 1900 E14 reproduced: shape 10.1, scale 383 MPa, u = 1.4 and 7.1 MPa, correlation 0.31, interval 369-398 MPa "
        "(profile likelihood; Wald gives 370-397), mean strength 365 MPa with u about 8 MPa, bootstrap mean 365 MPa and "
        "95 % interval 349-379 MPa within 1.5 MPa", bool(ok), "published_value_reproduced",
        note="The printed interval 369-398 MPa is the profile-likelihood interval (bbmle's confint); the symmetric Wald "
             "interval is 370-397 MPa. The two measurands, characteristic strength and mean strength, differ by 18 MPa: "
             "the library must state which one a reported strength is.")


def fx09_tn1900_e22():
    """NIST TN 1900 E22 (read): copper in wholemeal flour; one gross outlier, Huber M-estimate versus the mean."""
    x = np.array([2.9, 3.1, 3.4, 3.4, 3.7, 3.7, 2.8, 2.5, 2.4, 2.4, 2.7, 2.2, 5.28, 3.37, 3.03, 3.03, 28.95, 3.77, 3.4,
                  2.2, 3.5, 3.6, 3.7, 3.7])
    n = x.size
    mad = 1.4826 * float(np.median(np.abs(x - np.median(x))))
    k = 1.5
    mu = float(np.median(x))
    for _ in range(500):                       # Huber location with the scale fixed at the MAD
        mu_new = float(np.mean(np.clip(x, mu - k * mad, mu + k * mad)))
        if abs(mu_new - mu) < 1e-13:
            break
        mu = mu_new
    rr = (x - mu) / mad
    se = mad * math.sqrt(np.mean(np.clip(rr, -k, k) ** 2)) / np.mean(np.abs(rr) <= k) / math.sqrt(n)
    ad = stats.anderson(x, "norm")
    x_wo = np.delete(x, np.argmax(x))
    ok = (round(mu, 2) == 3.21 and round(se, 2) == 0.14 and round(x.mean(), 2) == 4.28 and round(x.std(ddof=1), 1) == 5.3
          and round(x.std(ddof=1) / math.sqrt(n), 2) == 1.08 and ad.statistic > ad.critical_values[-1])
    add("FX-09-TN1900-E22", "09", "TN 1900 E22 copper in flour: one value of 28.95 moves the mean to 4.28; Huber gives 3.21",
        {"copper_ug_per_g": x.tolist(), "huber_k": k, "scale": "MAD x 1.4826"},
        {"mean": r(x.mean(), 5), "sd": r(x.std(ddof=1), 4), "se_mean": r(x.std(ddof=1) / math.sqrt(n), 4), "mad": r(mad, 5),
         "huber": r(mu, 5), "huber_se": r(se, 3), "anderson_darling": r(ad.statistic, 4), "ad_critical_1pct": r(ad.critical_values[-1], 3),
         "mean_without_max": r(x_wo.mean(), 5), "se_without_max": r(x_wo.std(ddof=1) / math.sqrt(n - 1), 3)},
        "Huber M-estimator of location (k = 1.5, MAD scale, iterated from the median) with its asymptotic standard error "
        "s sqrt(mean psi^2) / mean psi' / sqrt(n); Anderson-Darling normality test",
        "TN 1900 E22 reproduced: Huber estimate 3.21 ug/g with u = 0.14 ug/g; mean 4.28 ug/g, s = 5.3 and s/sqrt(m) = 1.08 "
        "ug/g; the Anderson-Darling test rejects Gaussian shape at 1 %", bool(ok), "published_value_reproduced",
        note="The Bayesian Student-t analysis of TN 1900 (posterior mean 3.22, sd 0.15) is not reproduced here. Dropping "
             "the largest value gives a mean of 3.21 ug/g with standard error 0.14, the same as the Huber result, but the "
             "deletion is a decision that must be recorded; the robust estimate keeps the record and down-weights it "
             "(09 C4).")


def fx13_tn1900_e19():
    """NIST TN 1900 E19 (read): thrombolysis trial; log odds ratio, Gaussian likelihood and an informative prior."""
    dE, sE, dL, sL = 13, 150, 23, 125
    e = math.log((dE / sE) / (dL / sL))
    u = math.sqrt(1 / dE + 1 / dL + 1 / sE + 1 / sL)
    p_one = stats.norm.cdf(e / u)
    e0 = math.log(1 - 0.4) / 2                      # prior: central 95 % between log(0.6) and 0
    u0 = -math.log(1 - 0.4) / 2 / stats.norm.ppf(0.975)
    w, w0 = 1 / u**2, 1 / u0**2
    pm, ps = (e * w + e0 * w0) / (w + w0), 1 / math.sqrt(w + w0)
    z = stats.norm.ppf(0.975)
    cred = (1 - math.exp(pm + z * ps), 1 - math.exp(pm - z * ps))
    wald = (1 - math.exp(e + z * u), 1 - math.exp(e - z * u))
    ok = (round((dE / sE) / (dL / sL), 3) == 0.471 and round(e, 3) == -0.753 and round(u, 2) == 0.37 and round(e / u, 2) == -2.05
          and round(p_one, 2) == 0.02 and round(1 - math.exp(e), 2) == 0.53 and round(e0, 3) == -0.255 and round(u0, 2) == 0.13
          and round(pm, 2) == -0.31 and round(ps, 3) == 0.123 and round(1 - math.exp(pm), 2) == 0.27
          and round(cred[0], 2) == 0.07 and round(cred[1], 2) == 0.42)
    add("FX-13-TN1900-E19", "13", "TN 1900 E19 thrombolysis: a 53 % odds reduction shrinks to 27 % under a sceptical prior",
        {"home_deaths_survivors": [dE, sE], "hospital_deaths_survivors": [dL, sL], "prior_95_reduction": [0.0, 0.4]},
        {"odds_ratio": r((dE / sE) / (dL / sL), 4), "log_or": r(e, 4), "u_log_or": r(u, 4), "z": r(e / u, 4), "p_one_sided": r(p_one, 3),
         "prior_mean": r(e0, 4), "prior_sd": r(u0, 4), "posterior_mean": r(pm, 4), "posterior_sd": r(ps, 4),
         "posterior_reduction": r(1 - math.exp(pm), 3), "credible_95_reduction": r(list(cred), 3), "wald_95_reduction": r(list(wald), 3)},
        "log odds ratio with the Woolf variance; conjugate Gaussian prior and likelihood on the log scale",
        "TN 1900 E19 reproduced: OR 0.471, log OR -0.753 with u = 0.37, z = -2.05 (one-sided 2 %), reduction 53 %; prior "
        "-0.255 with sd 0.13; posterior -0.31 with sd 0.123, reduction 27 % and 95 % credible reduction 7 % to 42 %",
        bool(ok), "published_value_reproduced",
        note="The text quotes the Wald interval for the reduction in the odds of death as 26 % to 163 %, computed with "
             "epitools; the Wald interval on the log odds ratio gives a reduction of 3 % to 77 % (an increase of 3 % to 336 % "
             "for the late group), and read as a reduction a value above 100 % is impossible, so the printed range is "
             "not reproduced. The prior carries about eight times the weight of the data (prior sd 0.13 against "
             "likelihood sd 0.37), so the posterior sd 0.123 is barely below the prior's and the report must show "
             "prior, likelihood and posterior together (13 A2).")


def fx06_tn1900_e23():
    """NIST TN 1900 E23 (read): tritium half-life consensus; DerSimonian-Laird, Knapp-Hartung, Monte Carlo with finite dof."""
    T = np.array([4419, 4551, 4530, 4479, 4596, 4496, 4474, 4501, 4498, 4521, 4485, 4497, 4504.0])
    u = np.array([183, 54, 27, 11, 66, 16, 11, 9, 11, 11, 12, 11, 9.0])
    n = T.size

    def dl_many(Tm, um):                         # vectorized DerSimonian-Laird over rows
        w = 1 / um**2
        mw = (w * Tm).sum(-1) / w.sum(-1)
        Q = (w * (Tm - mw[..., None]) ** 2).sum(-1)
        t2 = np.maximum(0.0, (Q - (n - 1)) / (w.sum(-1) - (w**2).sum(-1) / w.sum(-1)))
        ws = 1 / (um**2 + t2[..., None])
        return (ws * Tm).sum(-1) / ws.sum(-1), t2, Q, ws

    mu, t2, Q, ws = dl_many(T, u)
    mu, t2, Q = float(mu), float(t2), float(Q)
    se_kh = math.sqrt((ws * (T - mu) ** 2).sum() / (n - 1) / ws.sum())
    se_dl = 1 / math.sqrt(ws.sum())
    I2 = (Q - (n - 1)) / Q
    sig = float(np.median(u))
    ratios = u**2 / sig**2
    nu_eff = 2 / (1.4826 * np.median(np.abs(ratios - np.median(ratios)))) ** 2

    def mc(nu, K, seed):
        g = np.random.default_rng(seed)
        c1, c2 = g.chisquare(n - 1, K), g.chisquare(n * nu, K)
        tau2k = np.maximum(0, ((nu + 1) * t2 + sig**2) * c1 / ((n - 1) * (nu + 1)) - sig**2 * c2 / (n * (nu + 1) * nu))
        sjk = np.sqrt(nu * u**2 / g.chisquare(nu, (K, n)))
        Tk = mu + np.sqrt(tau2k[:, None] + sjk**2) * g.standard_normal((K, n))
        return float(dl_many(Tk, sjk)[0].std())

    u_mc8, u_mc1 = mc(8, 200_000, 23), mc(1, 200_000, 230)
    mcse = u_mc8 / math.sqrt(2 * 200_000)
    ok = (round(mu) == 4497 and round(se_kh) == 5 and round(se_kh, 3) == 4.851 and round(math.sqrt(t2)) == 10
          and round(I2, 2) == 0.35 and round(nu_eff) == 8 and abs(u_mc8 - 4.991) < 4 * mcse + 0.005 and round(u_mc1) == 6)
    add("FX-06-TN1900-E23", "06", "TN 1900 E23 tritium half-life: consensus 4497 d; finite-dof Monte Carlo raises u from 4.85 to 4.99 d",
        {"T_day": T.tolist(), "u_day": u.tolist(), "monte_carlo_replicates": 200_000},
        {"DL_mean": r(mu, 7), "tau": r(math.sqrt(t2), 4), "Q": r(Q, 5), "I2": r(I2, 4), "se_DL": r(se_dl, 4), "se_KH": r(se_kh, 4),
         "nu_eff": r(nu_eff, 3), "u_MC_nu8": r(u_mc8, 4), "u_MC_nu1": r(u_mc1, 3)},
        "DerSimonian-Laird with the Knapp-Hartung standard error; effective dof of the u_j from the robust variance of "
        "u_j^2 / median(u)^2; parametric Monte Carlo with the Searle representation of tau^2 and chi-square u_j",
        "TN 1900 E23 reproduced: consensus 4497 day, Knapp-Hartung u = 4.851 day (rma 4.852), tau = 10 day, I^2 = 35 %, "
        "effective dof 8, Monte Carlo u = 4.99 day against the printed 4.991, and 6 day if the dof were 1", bool(ok),
        "published_value_reproduced",
        note="The Knapp-Hartung u (4.851) and the plain DerSimonian-Laird u (4.790) differ in the second digit; the report "
             "names which one it gives. The Monte Carlo step treats the stated u_j as estimates with about 8 degrees of "
             "freedom, which TN 1900 derives from the spread of the u_j themselves, an assumption the library records.")


def fx06_tn1900_e24():
    """NIST TN 1900 E24 (read): leukocyte differential count; multinomial counts plus between-examiner scatter."""
    cnt = np.array([63, 18, 8, 4, 1, 1, 5])
    cbe = np.array([0.066, 0.325, 0.55, 0.688, 2.632, 1.325, 0.696])
    ube = cnt * cbe
    g = np.random.default_rng(24)
    K = 1_000_000
    xk = g.multinomial(100, cnt / 100, K)
    sk = np.maximum(0, xk + ube * g.standard_normal((K, 7)))
    yk = np.round(100 * sk / sk.sum(1, keepdims=True))
    lo, hi = np.percentile(yk, [2.5, 97.5], axis=0)
    U = (hi - lo) / 2
    p_lym_29 = float(np.mean(yk[:, 1] <= 29))
    pub_U = [14.0, 12.5, 8.5, 5.0, 3.0, 2.0, 6.5]
    pub_lo = [49, 5, 0, 0, 0, 0, 0]
    pub_hi = [77, 29, 17, 10, 6, 4, 13]
    ok = (all(abs(a - b) <= 0.5 for a, b in zip(U, pub_U)) and all(abs(a - b) <= 1 for a, b in zip(lo, pub_lo))
          and all(abs(a - b) <= 1 for a, b in zip(hi, pub_hi)) and round(63 * 0.066, 2) == 4.16
          and round(math.hypot(3.13, 4.16), 2) == 5.21 and abs(p_lym_29 - 0.975) < 0.001)
    add("FX-06-TN1900-E24", "06", "TN 1900 E24 leukocytes: counts that sum to 100 and cannot go negative, plus examiner scatter",
        {"counts": cnt.tolist(), "between_examiner_cv": cbe.tolist(), "replicates": K},
        {"u_BE": r(ube, 4), "U95": r(U, 3), "ci_low": r(lo, 3), "ci_high": r(hi, 3), "P_lymphocytes_le_29": r(p_lym_29, 4),
         "rss_neutrophils_printed_inputs": r(math.hypot(3.13, 4.16), 4)},
        "Monte Carlo: multinomial counts of 100, Gaussian between-examiner errors, truncation at zero, renormalization "
        "to 100 and rounding; half the 2.5-97.5 percentile range",
        "TN 1900 Exhibit 38 reproduced: U95 = 14.0, 12.5, 8.5, 5.0, 3.0, 2.0, 6.5 and the 95 % intervals (endpoints within "
        "one count); u_BE = 4.16 and the root-sum-square 5.21 for neutrophils", bool(ok), "published_value_reproduced",
        note="The lymphocyte upper endpoint sits on a probability boundary: P(count <= 29) is about 0.975, so the 97.5th "
             "percentile flips between 29 and 30 with the percentile definition and the seed. The printed interval "
             "(5, 29) with U95 = 12.5 mixes the two sides of the boundary: U95 = 12.5 corresponds to (5, 30). Test "
             "such endpoints with a tolerance of one count. u_M = 3.13 (Sison-Glaz) and the root-sum-square 5.21 are "
             "checked as printed arithmetic, not recomputed. For the "
             "single basophil (u_M = 2.13, u_BE = 2.632) a symmetric Gaussian would put 38 % of the probability below "
             "zero, which "
             "is why the constrained Monte Carlo is used.")


def fx05_tn1900_e25():
    """NIST TN 1900 E25 (read): Student's yeast counts; Poisson model with Jeffreys prior."""
    k = np.arange(13)
    f = np.array([0, 20, 43, 53, 86, 70, 54, 37, 18, 10, 5, 2, 2])
    m, tot = int(f.sum()), int((k * f).sum())
    xb = tot / m
    var_n = float(((k - xb) ** 2 * f).sum() / m)
    a = tot + 0.5
    post_mean, post_sd = a / m, math.sqrt(a) / m
    ci = stats.gamma.ppf([0.025, 0.975], a, scale=1 / m)
    # chi-square goodness of fit with classes pooled to expected counts >= 5
    pk = stats.poisson.pmf(k, xb)
    pk[-1] = 1 - pk[:-1].sum()
    exp_ = m * pk
    obs = f.astype(float)
    grp_o, grp_e, acc_o, acc_e = [], [], 0.0, 0.0
    for o, e_ in zip(obs, exp_):
        acc_o += o
        acc_e += e_
        if acc_e >= 5:
            grp_o.append(acc_o)
            grp_e.append(acc_e)
            acc_o = acc_e = 0.0
    grp_o[-1] += acc_o
    grp_e[-1] += acc_e
    chi2 = float(sum((o - e_) ** 2 / e_ for o, e_ in zip(grp_o, grp_e)))
    dof = len(grp_o) - 2
    p_gof = float(stats.chi2.sf(chi2, dof))
    ok = (m == 400 and round(xb, 2) == 4.68 and round(var_n, 2) == 4.46 and round(post_mean, 2) == 4.68
          and round(post_sd, 2) == 0.11 and [round(v, 2) for v in ci] == [4.47, 4.90] and p_gof > 0.05)
    add("FX-05-TN1900-E25", "05", "TN 1900 E25 yeast cells: Poisson mean 4.68 with a Jeffreys-prior gamma posterior",
        {"cells": k.tolist(), "regions": f.tolist()},
        {"mean": r(xb, 5), "variance_n_denominator": r(var_n, 4), "posterior_mean": r(post_mean, 5), "posterior_sd": r(post_sd, 4),
         "ci95": r(list(ci), 4), "chi2": r(chi2, 4), "dof": dof, "p_gof": r(p_gof, 3)},
        "gamma posterior with shape s + 1/2 and rate m from the Poisson likelihood and the Jeffreys prior 1/sqrt(lambda); "
        "chi-square goodness of fit with pooled classes",
        "TN 1900 E25 reproduced: 400 regions, mean 4.68, variance 4.46 (with denominator m), posterior mean 4.68 with "
        "u = 0.11 and 95 % interval 4.47 to 4.90; the Poisson fit is not rejected", bool(ok), "published_value_reproduced",
        note="The printed sample variance 4.46 uses the denominator m; with m - 1 it is 4.47. The posterior is exact "
             "and needs no Monte Carlo, which makes it a clean regression test for count-data uncertainty (05 E).")


def fx05_tn1900_e27():
    """NIST TN 1900 E27 (read): ballistic limit v50 = -alpha/beta from 15 shots; the 95 % ratio set is unbounded."""
    v = np.array([374.5, 415, 407, 387.5, 372.5, 399.5, 391, 408.5, 427, 446, 441, 422, 432, 451, 443])
    y = np.array([0, 1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1.0])
    X = np.column_stack([np.ones_like(v), v - 410.0])          # centred at 410 m/s for conditioning

    def fit(yy, it=100):
        b = np.zeros(2)
        H = np.eye(2)
        for _ in range(it):
            pp = 1 / (1 + np.exp(-np.clip(X @ b, -500, 500)))
            H = X.T @ ((pp * (1 - pp))[:, None] * X)
            try:
                step = np.linalg.solve(H, X.T @ (yy - pp))
            except np.linalg.LinAlgError:
                break
            b = b + step
            if np.max(np.abs(step)) < 1e-10:
                break
        return b, H

    b, H = fit(y)
    cov = np.linalg.inv(H)
    a_c, beta = b
    alpha = a_c - 410 * beta
    v50 = 410 - a_c / beta
    grad = np.array([-1 / beta, a_c / beta**2])
    u_delta = math.sqrt(grad @ cov @ grad)
    z_beta = beta / math.sqrt(cov[1, 1])
    z = stats.norm.ppf(0.975)
    fieller_A = beta**2 - z**2 * cov[1, 1]                  # < 0: the 95 % Fieller set is unbounded

    def ll(eta):
        return float(np.sum(y * eta - np.logaddexp(0, eta)))

    lmax = ll(X @ b)
    lr_flat = lmax - ll(np.full(v.size, math.log(8 / 7)))   # v50 -> infinity: the slope tends to 0
    crit = stats.chi2.ppf(0.95, 1) / 2

    def prof_drop(v0):                                       # profile over the slope with logit = beta (v - v0)
        res = optimize.minimize_scalar(lambda bb: -ll(bb * (v - v0)), bounds=(-1, 1), method="bounded",
                                       options={"xatol": 1e-12})
        return lmax + res.fun

    max_drop = max(prof_drop(v0) for v0 in np.linspace(0, 1000, 1001))
    # the parametric bootstrap has only 2^15 outcome patterns: enumerate them with their probabilities (exact)
    p_hat = 1 / (1 + np.exp(-(X @ b)))
    pats = ((np.arange(2**15)[:, None] >> np.arange(15)) & 1).astype(float)
    wts = np.prod(np.where(pats == 1, p_hat, 1 - p_hat), axis=1)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        vs = np.array([410 - bb[0] / bb[1] for bb in (fit(pt)[0] for pt in pats)])
    fin = np.isfinite(vs)
    vs, wts = vs[fin], wts[fin] / wts[fin].sum()

    def wq(vals, w, qq):
        o = np.argsort(vals)
        cw = np.cumsum(w[o])
        return float(vals[o][np.searchsorted(cw, qq)])

    med = wq(vs, wts, 0.5)
    mad = 1.4826 * wq(np.abs(vs - med), wts, 0.5)
    q = np.array([wq(vs, wts, 0.025), wq(vs, wts, 0.975)])
    frac_360_460 = float(wts[(vs >= 360) & (vs <= 460)].sum())
    frac_outside_data = float(wts[(vs < v.min()) | (vs > v.max())].sum())
    K = int(fin.sum())
    ok = (round(alpha, 1) == -14.5 and round(beta, 5) == 0.03534 and round(v50) == 410 and round(u_delta) == 16
          and round(mad) == 17 and abs(z_beta) < z and fieller_A < 0 and lr_flat < crit and max_drop < crit
          and q[0] < 360 and q[1] > 460)
    add("FX-05-TN1900-E27", "05", "TN 1900 E27 ballistic limit: v50 = 410 m/s; the 95 % Fieller and profile-likelihood sets are unbounded",
        {"velocity_m_s": v.tolist(), "penetration": y.astype(int).tolist(), "bootstrap_replicates": K},
        {"alpha": r(alpha, 5), "beta": r(beta, 5), "v50": r(v50, 6), "u_delta": r(u_delta, 4), "z_beta": r(z_beta, 4),
         "fieller_A": r(fieller_A, 4), "lr_drop_as_v50_to_infinity": r(lr_flat, 4), "max_lr_drop_v50_0_to_1000": r(max_drop, 4), "lr_critical": r(crit, 4),
         "bootstrap_mad": r(mad, 4), "bootstrap_percentile_95": r(list(q), 4), "fraction_in_360_460": r(frac_360_460, 3),
         "fraction_outside_data_range": r(frac_outside_data, 3)},
        "logistic regression by Newton-Raphson; delta method for -alpha/beta; Fieller quadratic; profile likelihood of "
        "v50 as the slope tends to zero; parametric bootstrap evaluated exactly over all 2^15 outcome patterns, with the "
        "robust scale 1.4826 MAD",
        "TN 1900 E27 reproduced: alpha = -14.5, beta = 0.03534 s/m, v50 = 410 m/s, u(v50) = 16 m/s by the delta method and "
        "16.74 m/s from the exact bootstrap MAD (printed 17); the slope has z = 1.45, so the 95 % Fieller set and the 95 % profile-likelihood "
        "set for v50 are both unbounded", bool(ok), "published_value_reproduced",
        note="The printed 95 % bootstrap interval 360 to 460 m/s is not reproduced: the exact percentile interval of the "
             "same parametric bootstrap is 326 to 484 m/s, 11 % of its probability lies outside the tested velocities, "
             "and 360 to 460 holds 92 %. A sampled bootstrap with 10 000 draws moves the upper endpoint between about "
             "477 and 492 m/s, which is why the fixture enumerates. The profile log-likelihood drop for v50 stays below "
             "its 95 % threshold 1.92 (likelihood-ratio statistic below 3.84) for every v50 from 0 to 1000 m/s and "
             "tends to 1.24 as v50 goes to infinity, so the 95 % profile-likelihood set does not bound "
             "the ballistic limit; the delta-method u = 16 m/s describes the curvature at the estimate, not a "
             "confidence statement. This is the Gleser-Hwang situation of 05 C3 in a real test.")


def fx06_tn1900_e12():
    """NIST TN 1900 E12 (read): tin standard solution; two results combined six ways (Exhibit 19)."""
    Wa, ua, na, WI, uI, nI = 10.00007, 0.01000477, 24, 10.02239, 0.01057182, 28
    x, uu = np.array([Wa, WI]), np.array([ua, uI])
    ave, u_ave = x.mean(), 0.5 * math.hypot(ua, uI)
    w = 1 / uu**2
    wave, u_w = float((w * x).sum() / w.sum()), 1 / math.sqrt(w.sum())
    nu_star = (ua**2 + uI**2) ** 2 / (ua**4 / na + uI**4 / nI)
    k_gum = stats.t.ppf(0.975, nu_star)
    g = np.random.default_rng(12)
    K = 2_000_000
    aS = (Wa + ua * g.standard_t(na, K) * math.sqrt((na - 2) / na) + WI + uI * g.standard_t(nI, K) * math.sqrt((nI - 2) / nI)) / 2
    q_mc = np.quantile(aS, [0.025, 0.975])
    Q = float((w * (x - wave) ** 2).sum())
    t2 = max(0.0, (Q - 1) / (w.sum() - (w**2).sum() / w.sum()))
    ws = 1 / (uu**2 + t2)
    mu = float((ws * x).sum() / ws.sum())
    u_kh = math.sqrt(float((ws * (x - mu) ** 2).sum()) / ws.sum())
    t1 = stats.t.ppf(0.975, 1)
    # parametric bootstrap as described: lognormal tau^2 with the printed mean and standard error
    m2, s2 = 0.0001431618, 0.0003522682
    sig2 = math.log(1 + s2**2 / m2**2)
    Kb = 200_000
    tau2 = np.exp(math.log(m2) - sig2 / 2 + math.sqrt(sig2) * g.standard_normal(Kb))
    sa = np.sqrt(na * ua**2 / g.chisquare(na, Kb))
    sI = np.sqrt(nI * uI**2 / g.chisquare(nI, Kb))
    X = np.stack([mu + np.sqrt(tau2) * g.standard_normal(Kb) + sa * g.standard_normal(Kb),
                  mu + np.sqrt(tau2) * g.standard_normal(Kb) + sI * g.standard_normal(Kb)], 1)
    U = np.stack([sa, sI], 1)
    Wk = 1 / U**2
    wmk = (Wk * X).sum(1) / Wk.sum(1)
    Qk = (Wk * (X - wmk[:, None]) ** 2).sum(1)
    t2k = np.maximum(0, (Qk - 1) / (Wk.sum(1) - (Wk**2).sum(1) / Wk.sum(1)))
    Wsk = 1 / (U**2 + t2k[:, None])
    muk = (Wsk * X).sum(1) / Wsk.sum(1)
    qb = np.quantile(muk, [0.025, 0.975])
    ok = (round(ave, 3) == 10.011 and round(u_ave, 3) == 0.007 and [round(ave - 2 * u_ave, 3), round(ave + 2 * u_ave, 3)] == [9.997, 10.026]
          and round(wave, 3) == 10.011 and round(u_w, 3) == 0.007 and [round(wave - 2 * u_w, 3), round(wave + 2 * u_w, 3)] == [9.996, 10.025]
          and abs(nu_star - 51.76) < 0.5 and [round(ave - k_gum * u_ave, 3), round(ave + k_gum * u_ave, 3)] == [9.997, 10.026]
          and round(aS.std(), 3) == 0.007 and [round(v, 3) for v in q_mc] == [9.997, 10.026]
          and round(mu, 3) == 10.011 and abs(t2 - 0.0001431618) < 1e-12 and round(u_kh, 3) == 0.011
          and [round(mu - t1 * u_kh, 3), round(mu + t1 * u_kh, 3)] == [9.869, 10.153])
    add("FX-06-TN1900-E12", "06", "TN 1900 E12 tin solution: two results, six combinations, from u = 0.007 to an interval ten times wider",
        {"gravimetry": [Wa, ua, na], "ICP_OES": [WI, uI, nI], "tau2_and_se_from_rma": [m2, s2]},
        {"average": [r(ave, 7), r(u_ave, 4)], "weighted_average": [r(wave, 7), r(u_w, 4)], "nu_star": r(nu_star, 4),
         "GUM_95": r([ave - k_gum * u_ave, ave + k_gum * u_ave], 6), "MC_t_inputs": [r(aS.std(), 4), r(list(q_mc), 6)],
         "DL": r(mu, 7), "tau2": r(t2, 7), "u_KH": r(u_kh, 4), "DL_KH_95_t1": r([mu - t1 * u_kh, mu + t1 * u_kh], 6),
         "bootstrap_as_described": [r(muk.std(), 4), r(list(qb), 6)]},
        "average, inverse-variance weighted average, Welch-Satterthwaite coverage factor, Monte Carlo with scaled t "
        "inputs, DerSimonian-Laird with Knapp-Hartung and a t interval on one degree of freedom, parametric bootstrap",
        "TN 1900 E12 and Exhibit 19 reproduced for AVE, WAVE, GUM, GUM-S1 and DL: 10.011 mg/g with u = 0.007 and intervals "
        "(9.997, 10.026) or (9.996, 10.025); tau^2 = 0.0001431618; Knapp-Hartung u = 0.011 and interval (9.869, 10.153)",
        bool(ok), "published_value_reproduced",
        note="Three printed details do not reproduce. The text gives the weighted-average u as 0.011 mg/g, but 1/sqrt(sum w) "
             "= 0.0073 and Exhibit 19 prints 0.007. The Welch-Satterthwaite dof computes to 51.98 against the printed "
             "51.76 (the coverage interval is unaffected). The bootstrap as described (lognormal tau^2 "
             "with the printed mean and standard error, chi-square u_j) gives u = 0.0113 and (9.989, 10.033), not "
             "0.01283 and (9.986, 10.036); any law for tau^2 with mean tau-hat^2 gives about 0.0113, and the printed value "
             "needs tau^2 near 1.5 tau-hat^2. For two results the Knapp-Hartung factor is exactly 1, so the adjustment "
             "changes only the quantile (t1 = 12.71), not u. With only two results the Knapp-Hartung interval uses t on one degree of "
             "freedom and is about ten times wider than the others: the choice of model, not the data, sets the "
             "uncertainty.")


def fx03_tn1900_e11():
    """NIST TN 1900 E11 (read): microwave step attenuator; a linear model with a bimodal output distribution."""
    obs = np.array([30.033, 30.058, 30.018, 30.052])
    Ls, uLs = obs.mean(), obs.std(ddof=1) / 2
    M = 4_000_000
    g = np.random.default_rng(11)

    def arcsine(sd, size):                      # U-shaped on (-a, a) with a = sd sqrt(2)
        return sd * math.sqrt(2) * np.sin(2 * np.pi * g.uniform(size=size))

    def rect(sd, size):
        return g.uniform(-sd * math.sqrt(3), sd * math.sqrt(3), size)

    LX = (Ls + 0.0091 * math.sqrt(1 / 3) * g.standard_t(3, M) + 0.0030 + rect(0.0025, M) + arcsine(0.0014, M)
          + arcsine(0.0200, M) + arcsine(0.003 / math.sqrt(2), M) + rect(0.0003, M) - rect(0.0003, M)
          + g.normal(0, 0.0020, M) - g.normal(0, 0.0020, M))
    mean, sd = float(LX.mean()), float(LX.std())
    q = np.quantile(LX, [0.025, 0.975])
    cov2 = float(np.mean(np.abs(LX - mean) <= 2 * sd))
    cov1 = float(np.mean(np.abs(LX - mean) <= sd))
    share_M = 0.02**2 / sd**2
    # shortest 68 % region from a fine histogram: take the highest-density bins until 68 % of the mass
    hist, edges = np.histogram(LX, bins=400, range=(29.95, 30.15))
    kern = np.exp(-0.5 * (np.arange(-12, 13) / 4.0) ** 2)
    hist = np.convolve(hist, kern / kern.sum(), mode="same")   # light Gaussian smoothing (sd 4 bins = 0.002 dB)
    order = np.argsort(hist)[::-1]
    keep = np.zeros(hist.size, bool)
    keep[order[: np.searchsorted(np.cumsum(hist[order]), 0.68 * M) + 1]] = True    # mass outside the range is in the tails
    runs = int(np.sum(np.diff(np.concatenate([[0], keep.astype(int), [0]])) == 1))
    mean_bin = int(np.searchsorted(edges, mean) - 1)
    ok = (abs(Ls - 30.0402) < 6e-5 and round(uLs, 4) == 0.0091 and round(mean, 3) == 30.043 and abs(sd - 0.0224) < 0.0003
          and [round(v, 3) for v in q] == [30.006, 30.081] and abs(cov2 - 0.985) < 0.001 and round(cov1, 2) == 0.61
          and round(share_M, 2) == 0.79 and runs == 2 and not keep[mean_bin]
          and round(0.003 / math.sqrt(2), 4) == 0.0021 and round(0.003 / math.sqrt(3), 4) == 0.0017)
    add("FX-03-TN1900-E11", "03", "TN 1900 E11 microwave attenuator: a sum of nine inputs whose shortest 68 % region excludes the mean",
        {"L_S_observations_dB": obs.tolist(), "inputs": "Exhibit 16: t3, rectangular, arcsine (U-shaped) and Gaussian", "draws": M},
        {"L_S": r(Ls, 6), "u_L_S": r(uLs, 4), "mean": r(mean, 6), "u": r(sd, 4), "ci95": r(list(q), 6), "coverage_pm_2u": r(cov2, 3),
         "coverage_pm_u": r(cov1, 3), "share_mismatch": r(share_M, 3), "shortest_68_components": runs,
         "mean_in_shortest_68": bool(keep[mean_bin]), "arcsine_sd_pm_0.003": r(0.003 / math.sqrt(2), 4)},
        "Monte Carlo of the linear model with the distributions of Exhibit 16; highest-density 68 % region from a "
        "400-bin histogram on the fixed range 29.95-30.15 dB, smoothed with a Gaussian kernel of 0.002 dB",
        "TN 1900 E11 reproduced: L_S = 30.0402 dB with u = 0.0091 dB; L_X = 30.043 dB with u = 0.0224 dB, 95 % interval "
        "30.006 to 30.081 dB; the +-2u interval covers 98.5 % (printed 99 %) and +-u only 61 %; the mismatch term is 79 % of the variance; "
        "the shortest 68 % region is two disjoint intervals that exclude the mean", bool(ok), "published_value_reproduced",
        note="TN 1900 notes that the EA guide lists 0.0017 dB for the leakage term, which matches a rectangular "
             "distribution on +-0.003 dB, while the U-shaped distribution the guide prescribes has 0.0021 dB; both "
             "numbers are confirmed here. The +-2u coverage is 0.985 (2e7 draws give 0.98484), which the text rounds "
             "up to 99 %. A linear model with a dominant U-shaped input is not Gaussian at any sample "
             "size: a library that reports mean +- k u by default misstates the 68 % coverage (03 C).")


def fx06_tn1900_e10():
    """NIST TN 1900 E10 (read): CCQM-K25 PCB 28; DerSimonian-Laird versus REML for six laboratories."""
    labs = ["IRMM", "KRISS", "NARL", "NIST", "NMIJ", "NRC"]
    x = np.array([34.30, 32.90, 34.53, 32.42, 31.90, 35.80])
    u = np.array([1.03, 0.69, 0.83, 0.29, 0.40, 0.38])
    n = x.size
    w = 1 / u**2
    wm = float((w * x).sum() / w.sum())
    Q = float((w * (x - wm) ** 2).sum())
    t2_dl = max(0.0, (Q - (n - 1)) / (w.sum() - (w**2).sum() / w.sum()))

    def summary(t2):
        ws = 1 / (u**2 + t2)
        mu = float((ws * x).sum() / ws.sum())
        return mu, 1 / math.sqrt(ws.sum())

    def reml(t2):
        ws = 1 / (u**2 + t2)
        mu = (ws * x).sum() / ws.sum()
        return 0.5 * (np.log(u**2 + t2).sum() + math.log(ws.sum()) + (ws * (x - mu) ** 2).sum())

    t2_reml = optimize.minimize_scalar(reml, bounds=(0, 50), method="bounded", options={"xatol": 1e-12}).x
    mu_dl, se_dl = summary(t2_dl)
    mu_re, se_re = summary(t2_reml)
    z = stats.norm.ppf(0.975)
    ok = (round(mu_dl, 1) == 33.6 and abs(se_dl - 0.7450) < 5e-5 and round(math.sqrt(t2_dl) / np.median(u)) == 3
          and [round(mu_re - z * se_re, 1), round(mu_re + z * se_re, 1)] == [32.3, 34.9]
          and [round(mu_dl - z * se_dl, 1), round(mu_dl + z * se_dl, 1)] == [32.1, 35.1])
    add("FX-06-TN1900-E10", "06", "TN 1900 E10 PCB 28: consensus 33.6 ng/g; the printed interval belongs to REML, the printed u to DL",
        {"labs": labs, "W_ng_g": x.tolist(), "u_ng_g": u.tolist(), "dof": [60, 4, 18, 2, 13, 60]},
        {"DL_mu": r(mu_dl, 5), "DL_tau": r(math.sqrt(t2_dl), 4), "DL_u": r(se_dl, 4), "DL_95": r([mu_dl - z * se_dl, mu_dl + z * se_dl], 5),
         "tau_over_median_u": r(math.sqrt(t2_dl) / np.median(u), 3), "REML_mu": r(mu_re, 5), "REML_tau": r(math.sqrt(t2_reml), 4),
         "REML_u": r(se_re, 4), "REML_95": r([mu_re - z * se_re, mu_re + z * se_re], 5), "Q": r(Q, 5)},
        "DerSimonian-Laird moment estimator and restricted maximum likelihood for the random-effects model; normal "
        "95 % intervals",
        "TN 1900 E10 reproduced: consensus 33.6 ng/g with u = 0.75 ng/g (DerSimonian-Laird) and tau about three times the "
        "median u_j; the printed interval 32.3 to 34.9 ng/g is the REML interval (u = 0.65), while DerSimonian-Laird gives "
        "32.1 to 35.1 ng/g", bool(ok), "published_value_reproduced",
        note="The text reports u = 0.75 from the DerSimonian-Laird fit (0.744998, i.e. 0.7450 at four decimals and "
             "0.75 only by rounding twice) together with the interval 32.3-34.9, which among DL, REML, ML, PM and their "
             "z, t and +-2u intervals matches only a REML fit; the DL interval 32.1-35.1 is the one the text attributes to the bootstrap. The Bayesian "
             "result (u = 0.99, interval 31.5-35.5, half-Cauchy priors on tau and the sigma_j) is not reproduced here. "
             "The estimator must be named with the interval (06 E3).")


def fx03_tn1900_e4():
    """NIST TN 1900 E4 (read): Pitot-tube airspeed; the printed numbers drop the factor 2 of the stated equation."""
    D, p_, T, Rs = 1993.0, 101400.0, 292.8, 287.058
    uD, up, uT = 25 / 2, 2100 / 2, 0.11 / 2
    urel = 0.5 * math.sqrt((uD / D) ** 2 + (up / p_) ** 2 + (uT / T) ** 2)
    v1 = math.sqrt(D * Rs * T / p_)                  # reproduces the printed results
    v2 = math.sqrt(2 * D * Rs * T / p_)              # the stated measurement equation
    g = np.random.default_rng(4)
    M = 1_000_000
    vs = np.sqrt((D + uD * g.standard_normal(M)) * Rs * (T + uT * g.standard_normal(M)) / (p_ + up * g.standard_normal(M)))
    q = np.quantile(vs, [0.025, 0.975])
    ok = (round(v1, 2) == 40.64 and round(v1 * urel, 2) == 0.25 and [round(v1 - 2 * v1 * urel, 2), round(v1 + 2 * v1 * urel, 2)] == [40.15, 41.14]
          and [round(x, 2) for x in q] == [40.17, 41.13] and round(v2, 2) == 57.48)
    add("FX-03-TN1900-E4", "03", "TN 1900 E4 Pitot tube: 40.64 m/s with u = 0.25 m/s, from v = sqrt(Delta R T / p) without the factor 2",
        {"Delta_Pa": D, "p_Pa": p_, "T_K": T, "R_s": Rs, "U95": {"Delta": 25, "p": 2100, "T": 0.11}},
        {"v_printed_form": r(v1, 6), "u": r(v1 * urel, 4), "relative_u": r(urel, 4), "pm2u": r([v1 - 2 * v1 * urel, v1 + 2 * v1 * urel], 5),
         "MC_95": r(list(q), 5), "v_stated_equation": r(v2, 6), "u_stated_equation": r(v2 * urel, 4),
         "Delta_needed_for_40.64_with_factor_2": r(40.64**2 * p_ / (2 * Rs * T), 4)},
        "first-order propagation of relative uncertainties for a power-law model; Monte Carlo with Gaussian inputs",
        "TN 1900 E4 reproduced, but only as v = sqrt(Delta R_s T / p): 40.64 m/s, u = 0.25 m/s, v +- 2u from 40.15 to 41.14 "
        "m/s and Monte Carlo 40.17 to 41.13 m/s", bool(ok), "published_value_reproduced",
        note="The stated measurement equation v = sqrt(2 Delta R_s T / p) gives 57.48 m/s (u = 0.35 m/s) with the printed "
             "inputs; the printed 40.64 m/s needs either no factor 2 or Delta = 0.996 kPa. The relative uncertainty, "
             "0.61 %, is the same either way, which is why an uncertainty test that checks only relative values would "
             "not catch the inconsistency; a fixture must test the estimate too.")


def fx03_tn1900_e26():
    """NIST TN 1900 E26 (read): refractive index of a glass prism at minimum deviation."""
    dlt = np.array([38.661169, 38.661051, 38.660990, 38.660779, 38.661075, 38.661153])
    apx = np.array([60.007314, 60.007169, 60.007367, 60.006969, 60.006972, 60.006586, 60.007172, 60.007017,
                    60.006533, 60.006242, 60.006358, 60.006308, 60.006369, 60.006297, 60.005806, 60.006333])
    nA, unA = 1.0002643, 5e-7
    A, Dm = math.radians(apx.mean()), math.radians(dlt.mean())
    sa, sd = math.radians(apx.std(ddof=1)), math.radians(dlt.std(ddof=1))
    uA, uD = sa / 4, sd / math.sqrt(6)
    f = lambda a_, d_, n_: n_ * np.sin((a_ + d_) / 2) / np.sin(a_ / 2)
    nG = float(f(A, Dm, nA))
    h = 1e-9
    cA = (f(A + h, Dm, nA) - f(A - h, Dm, nA)) / (2 * h)
    cD = (f(A, Dm + h, nA) - f(A, Dm - h, nA)) / (2 * h)
    u1 = math.sqrt((cA * uA) ** 2 + (cD * uD) ** 2 + (nG / nA * unA) ** 2)
    g = np.random.default_rng(26)
    M = 1_000_000
    nGs = f(A - uA * g.standard_t(15, M), Dm - uD * g.standard_t(5, M), nA + unA * g.standard_normal(M))
    q = np.quantile(nGs, [0.025, 0.975])
    # TN 1900's convention in E11-E13: t rescaled to unit variance, so the inputs keep the standard uncertainties
    nGr = f(A - uA * g.standard_t(15, M) * math.sqrt(13 / 15), Dm - uD * g.standard_t(5, M) * math.sqrt(3 / 5),
            nA + unA * g.standard_normal(M))
    qr = np.quantile(nGr, [0.025, 0.975])
    sw_a, sw_d = stats.shapiro(apx).pvalue, stats.shapiro(dlt).pvalue
    ok = (round(nG, 6) == 1.517287 and round(u1, 6) == 0.000002 and round(float(nGs.std()), 6) == 0.000002
          and round(sa, 7) == 8.1e-6 and round(sd, 7) == 2.5e-6 and sw_a > 0.05 and sw_d > 0.05
          and [round(x, 6) for x in qr] == [1.517284, 1.517290] and q[1] - q[0] > qr[1] - qr[0])
    add("FX-03-TN1900-E26", "03", "TN 1900 E26 refractive index: n_G = 1.517287 with u = 0.000002",
        {"min_deviation_deg": dlt.tolist(), "apex_deg": apx.tolist(), "n_air": [nA, unA]},
        {"n_G": r(nG, 8), "u_first_order": r(u1, 3), "u_MC": r(float(nGs.std()), 3), "MC_95_literal_t": r(list(q), 8), "MC_95_rescaled_t": r(list(qr), 8),
         "s_apex_rad": r(sa, 3), "s_apex_deg": r(apx.std(ddof=1), 3), "s_dev_rad": r(sd, 3), "s_dev_deg": r(dlt.std(ddof=1), 3),
         "shapiro_p": r([sw_a, sw_d], 3)},
        "minimum-deviation equation; first-order propagation with central-difference sensitivities; Monte Carlo with "
        "scaled t inputs (15 and 5 degrees of freedom) and a Gaussian air index; Shapiro-Wilk tests",
        "TN 1900 E26 reproduced: n_G = 1.517287, u = 0.000002 by both methods, the 95 % interval (1.517284, 1.517290) "
        "to the printed digits with t inputs rescaled to the standard uncertainties, both replicate sets compatible "
        "with Gaussian shape", bool(ok), "published_value_reproduced",
        note="TN 1900 gives the standard deviations of the angles as 0.000 008 1 and 0.000 002 5 degrees; these are the "
             "values in radians (0.00046 and 0.00014 degrees). Read literally (unscaled t times s/sqrt(n)), the Monte "
             "Carlo interval is (1.5172833, 1.5172905); with t rescaled to unit variance, as TN 1900 does in E11 to E13, "
             "it is the printed (1.517284, 1.517290).")


def fx02_tn1900_e1():
    """NIST TN 1900 E1 (read): weighing by differences; the repeated reference weighing cancels the shared masses."""
    cP, cE, cR1, cR2 = 53.768, 3.436, 3.428, 3.476
    u_cont, uB, uR, uL, uT = 0.005, 1e-4, 1e-4, 2e-4, 3e-4
    bal2 = uB**2 + uR**2 + uL**2 + uT**2
    u_single = math.sqrt(u_cont**2 + bal2)
    u_diff = math.sqrt(2 * bal2)                         # same container and weight: their masses cancel
    u_diff_wrong = math.sqrt(2 * (u_cont**2 + bal2))     # treating the two reference weighings as unrelated
    mP = cP - cE - (cR2 - cR1)
    u_m = math.sqrt(2 * u_single**2 + u_diff**2)
    u_m_wrong = math.sqrt(2 * u_single**2 + u_diff_wrong**2)
    g = np.random.default_rng(1)
    M = 1_000_000
    y = (cP + u_single * g.standard_normal(M)) - (cE + u_single * g.standard_normal(M)) - (cR2 - cR1 + u_diff * g.standard_normal(M))
    ok = (round(mP, 3) == 50.284 and round(u_single, 6) == 0.005015 and round(u_diff, 7) == 0.0005477
          and round(u_m, 4) == 0.0071 and [round(mP - 1.96 * u_m, 3), round(mP + 1.96 * u_m, 3)] == [50.270, 50.298]
          and abs(y.std() - u_m) < 5 * u_m / math.sqrt(2 * M))
    add("FX-02-TN1900-E1", "02", "TN 1900 E1 weighing: 50.284 g with u = 0.0071 g; the repeated reference weighing shares its masses",
        {"c_P": cP, "c_E": cE, "c_R1": cR1, "c_R2": cR2, "u_container": u_cont, "u_balance": [uB, uR, uL, uT]},
        {"m_P": r(mP, 6), "u_single_weighing": r(u_single, 6), "u_reference_difference": r(u_diff, 6), "u_m_P": r(u_m, 5),
         "ci95": r([mP - 1.96 * u_m, mP + 1.96 * u_m], 6), "u_MC": r(float(y.std()), 5),
         "u_if_reference_masses_did_not_cancel": r(u_m_wrong, 5)},
        "exact variance of a linear combination of uncorrelated inputs; the difference of two weighings of one "
        "container carries only the balance terms; Monte Carlo check",
        "TN 1900 E1 reproduced: m_P = 50.284 g, u(c_P) = u(c_E) = 0.005015 g, u(c_R2 - c_R1) = 0.0005477 g, u(m_P) = "
        "0.0071 g and the interval 50.270 to 50.298 g", bool(ok), "published_value_reproduced",
        note="Entering the two reference weighings as independent, each with the container uncertainty, would give "
             "u = 0.0100 g instead of 0.0071 g. The source graph of 02 B represents the reference container and its "
             "weight once, so the cancellation follows from the structure rather than from a hand-made rule.")


def fx03_tn1900_e13():
    """NIST TN 1900 E13 (read): thermal expansion coefficient; same u, different intervals for Gaussian and t3 inputs."""
    L0, L1, T0, T1 = 1.4999, 1.5021, 288.15, 373.10
    uL0, uL1, uT0, uT1 = 1e-4, 2e-4, 0.02, 0.05
    f = lambda l0, l1, t0, t1: (l1 - l0) / (l0 * (t1 - t0))
    a_hat = f(L0, L1, T0, T1)
    h = 1e-7
    grads = [(f(L0 + h, L1, T0, T1) - f(L0 - h, L1, T0, T1)) / (2 * h), (f(L0, L1 + h, T0, T1) - f(L0, L1 - h, T0, T1)) / (2 * h),
             (f(L0, L1, T0 + h, T1) - f(L0, L1, T0 - h, T1)) / (2 * h), (f(L0, L1, T0, T1 + h) - f(L0, L1, T0, T1 - h)) / (2 * h)]
    u1 = math.sqrt(sum((gi * ui) ** 2 for gi, ui in zip(grads, (uL0, uL1, uT0, uT1))))
    M = 2_000_000
    g = np.random.default_rng(13)
    out = {}
    for name, draw in (("gaussian", lambda: g.standard_normal(M)), ("t3", lambda: g.standard_t(3, M) / math.sqrt(3))):
        a = f(L0 + uL0 * draw(), L1 + uL1 * draw(), T0 + uT0 * draw(), T1 + uT1 * draw())
        out[name] = {"sd": float(a.std()), "q95": np.quantile(a, [0.025, 0.975]), "q99": np.quantile(a, [0.005, 0.995])}
    pub = {"gaussian": ((1.38, 2.07), (1.27, 2.18)), "t3": ((1.40, 2.05), (1.15, 2.30))}
    ok = round(a_hat * 1e5, 2) == 1.73 and round(u1 * 1e5, 2) == 0.18
    for k_ in pub:
        ok &= abs(out[k_]["sd"] - u1) < 0.03 * u1        # the printed 0.18e-5 is u; sample SDs of t3 output are noisy
        ok &= all(abs(x * 1e5 - y) <= 0.015 for x, y in zip(out[k_]["q95"], pub[k_][0]))
        ok &= all(abs(x * 1e5 - y) <= 0.015 for x, y in zip(out[k_]["q99"], pub[k_][1]))
    w95 = {k_: float(np.diff(out[k_]["q95"])[0]) for k_ in out}
    w99 = {k_: float(np.diff(out[k_]["q99"])[0]) for k_ in out}
    ok &= w95["t3"] < w95["gaussian"] and w99["t3"] > w99["gaussian"]
    add("FX-03-TN1900-E13", "03", "TN 1900 E13 thermal expansion: t3 inputs keep u but shorten the 95 % and lengthen the 99 % interval",
        {"L0_m": [L0, uL0], "L1_m": [L1, uL1], "T0_K": [T0, uT0], "T1_K": [T1, uT1], "draws": M},
        {"alpha": r(a_hat, 5), "u_first_order": r(u1, 4),
         **{f"{k_}_sd": r(out[k_]["sd"], 4) for k_ in out}, **{f"{k_}_95": r(list(out[k_]["q95"]), 4) for k_ in out},
         **{f"{k_}_99": r(list(out[k_]["q99"]), 4) for k_ in out}},
        "first-order propagation; Monte Carlo with Gaussian inputs and with t3 inputs scaled to the same standard deviations",
        "TN 1900 E13 reproduced: alpha = 1.73e-5 /K with u = 0.18e-5 /K; Gaussian inputs give 95 % (1.38, 2.07) and 99 % "
        "(1.27, 2.18), t3 inputs give 95 % (1.40, 2.05) and 99 % (1.15, 2.30), all in 1e-5 /K within 0.015e-5", bool(ok),
        "published_value_reproduced",
        note="With the same standard uncertainties, t3 inputs make the output more peaked and heavier-tailed: the 95 % "
             "interval shrinks and the 99 % interval grows. Both input sets have u = 1.7555e-6 by construction; the "
             "Monte Carlo SD of the t3 case scatters by about 2 % between seeds and is not an oracle. A coverage factor "
             "derived from u alone cannot capture this; "
             "the input distributions must be recorded with the result (03 C).")


def fx03_tn1900_e8_e9():
    """NIST TN 1900 E8 and E9 (read): exact trapezoid for Mr(CO2); cadmium standard and a volume-uncertainty typo."""
    # E8: Mr = Ar(C) + 2 Ar(O), uniform on the standard atomic-weight intervals
    aC, bC, aO, bO = 12.0096, 12.0116, 15.99903, 15.99977
    mC, mO = (aC + bC) / 2, (aO + bO) / 2
    hC, h2O = (bC - aC) / 2, (bO - aO)                      # half-widths of Ar(C) and of 2 Ar(O)
    Mr = mC + 2 * mO
    uMr = math.sqrt(hC**2 / 3 + h2O**2 / 3)
    # symmetric trapezoid: plateau half-width |hC - h2O|, support half-width hC + h2O; central 95 % half-width
    hi_, lo_ = hC + h2O, abs(hC - h2O)
    cdf_tail = lambda x: (hi_ - x) ** 2 / (8 * hC * h2O)  # mass beyond x in one tail, for lo_ <= x <= hi_
    x95 = optimize.brentq(lambda x: cdf_tail(x) - 0.025, lo_, hi_)
    # E9: c = 1000 m P / V
    m_, um, P, uP, V, uV = 100.28, 0.05, 0.9999, 0.000058, 100.0, 0.07
    c = 1000 * m_ * P / V
    uc = c * math.sqrt((um / m_) ** 2 + (uP / P) ** 2 + (uV / V) ** 2)
    g = np.random.default_rng(9)
    M = 1_000_000

    def tri(sd, size):                                      # symmetric triangular with given SD: half-width sd sqrt(6)
        a = sd * math.sqrt(6)
        return a * (g.uniform(size=size) - g.uniform(size=size))

    cs = 1000 * (m_ + um * g.standard_normal(M)) * g.uniform(0.9998, 1.0, M) / (V + tri(0.07, M))
    q = np.quantile(cs, [0.025, 0.975])
    cs_typo = 1000 * (m_ + um * g.standard_normal(M)) * g.uniform(0.9998, 1.0, M) / (V + tri(0.7, M))
    q_typo = np.quantile(cs_typo, [0.025, 0.975])
    ok = (round(Mr, 4) == 44.0094 and round(math.sqrt(0.0006**2 + 4 * 0.0002**2), 6) == 0.000721 and round(uMr, 6) == 0.000718 and [round(Mr - x95, 4), round(Mr + x95, 4)] == [44.0080, 44.0108]
          and round(c, 1) == 1002.7 and round(uc, 1) == 0.9 and [round(x, 1) for x in q] == [1001.0, 1004.4]
          and q_typo[1] - q_typo[0] > 20)
    add("FX-03-TN1900-E8-E9", "03", "TN 1900 E8 and E9: exact trapezoid for Mr(CO2), and a cadmium standard whose stated triangular SD is a typo",
        {"Ar_C": [aC, bC], "Ar_O": [aO, bO], "m_mg": [m_, um], "P": [P, uP], "P_uniform": [0.9998, 1.0], "V_mL": [V, uV], "draws": M},
        {"Mr_CO2": r(Mr, 7), "u_Mr": r(uMr, 4), "shortest_95_Mr": r([Mr - x95, Mr + x95], 7), "c_Cd": r(c, 6), "u_c": r(uc, 3),
         "MC_95_c": r(list(q), 6), "MC_95_c_if_sd_V_0.7": r(list(q_typo), 5)},
        "sum of two independent uniform variables (symmetric trapezoid) with the exact central interval; relative "
        "first-order propagation and Monte Carlo for a product-quotient model",
        "TN 1900 E8 reproduced: Mr(CO2) = 44.0094 with u = 0.000721 (from the rounded components; exact 0.000718) and the exact shortest 95 % interval [44.0080, 44.0108]; "
        "E9 reproduced: c = 1002.7 mg/L, u = 0.9 mg/L, Monte Carlo 95 % interval 1001.0 to 1004.4 mg/L", bool(ok),
        "published_value_reproduced",
        note="E9 describes the volume as triangular with standard deviation 0.7 mL, after giving u(V) = 0.07 mL; the printed "
             "interval reproduces only with 0.07 mL (0.7 mL would widen it to about 989 to 1016 mg/L). E8 ignores the "
             "small correlation between Ar(C) and Ar(O) induced by the 12C normalization, as the text says.")


def fx03_tn1900_e15():
    """NIST TN 1900 E15 (read): reflection coefficient of a power splitter from polar S-parameters (bivariate output)."""
    P = {"S22": (0.24776, 0.00337, 4.88683, 0.01392), "S12": (0.49935, 0.00340, 4.78595, 0.00835),
         "S23": (0.24971, 0.00170, 4.85989, 0.00842), "S13": (0.49952, 0.00340, 4.79054, 0.00835)}
    keys = list(P)
    x0 = np.array([c for k in keys for c in (P[k][0], P[k][2])])
    ux = np.array([c for k in keys for c in (P[k][1], P[k][3])])

    def gam(x):
        S = {k: x[2 * i] * np.exp(1j * x[2 * i + 1]) for i, k in enumerate(keys)}
        G = S["S22"] - S["S12"] * S["S23"] / S["S13"]
        return np.array([G.real, G.imag])

    y0 = gam(x0)
    J = np.zeros((2, 8))
    for i in range(8):
        e = np.zeros(8)
        e[i] = 1e-7
        J[:, i] = (gam(x0 + e) - gam(x0 - e)) / 2e-7
    Uy = J @ np.diag(ux**2) @ J.T
    r_lpu = Uy[0, 1] / math.sqrt(Uy[0, 0] * Uy[1, 1])
    g = np.random.default_rng(15)
    M = 2_000_000
    Gs = gam(x0[:, None] + ux[:, None] * g.standard_normal((8, M)))
    mre, mim = float(Gs[0].mean()), float(Gs[1].mean())
    sre, sim = float(Gs[0].std()), float(Gs[1].std())
    rmc = float(np.corrcoef(Gs)[0, 1])
    mag = np.hypot(Gs[0], Gs[1])
    ok = (round(mre, 4) == 0.0074 and round(sre, 4) == 0.0050 and round(mim, 4) == 0.0031 and round(sim, 4) == 0.0045
          and abs(rmc - 0.0323) < 0.003 and abs(math.sqrt(Uy[0, 0]) - sre) < 0.02 * sre and abs(math.sqrt(Uy[1, 1]) - sim) < 0.02 * sim)
    add("FX-03-TN1900-E15", "03", "TN 1900 E15 reflection coefficient: complex output, Re 0.0074 and Im 0.0031 with u 0.0050 and 0.0045",
        {"S_parameters_polar": P, "draws": M},
        {"plug_in": r(list(y0), 5), "MC_mean": r([mre, mim], 5), "MC_u": r([sre, sim], 4), "MC_corr": r(rmc, 3),
         "LPU_u": r([math.sqrt(Uy[0, 0]), math.sqrt(Uy[1, 1])], 4), "LPU_corr": r(r_lpu, 3),
         "magnitude_mean": r(float(mag.mean()), 4), "magnitude_plug_in": r(float(np.hypot(*y0)), 4)},
        "Monte Carlo with independent Gaussian moduli and arguments; first-order bivariate propagation with a "
        "numerical Jacobian over the eight polar inputs",
        "TN 1900 E15 reproduced: Re(Gamma) = 0.0074 with u = 0.0050, Im(Gamma) = 0.0031 with u = 0.0045, correlation "
        "0.0329 against the printed 0.0323 (within Monte Carlo noise); first-order propagation agrees within 2 %",
        bool(ok), "published_value_reproduced",
        note="The magnitude |Gamma| = 0.0081 is less than twice its standard uncertainty (Monte Carlo SD 0.0043), so a "
             "polar summary of Gamma (magnitude and phase) is biased and its phase poorly determined (circular SD about "
             "0.7 rad), as in JCGM 102 example 9.3 (FX-03-JCGM102-POLAR): "
             "the Monte Carlo mean magnitude is 0.0096 against the plug-in 0.0081. The first-order correlation 0.0321 is "
             "closer to the printed 0.0323 than this Monte Carlo run. Report Cartesian components with their covariance in such cases (03 C).")


def fx05_tn1900_e16():
    """NIST TN 1900 E16 (read): oxygen triple-isotope slope by Deming regression and a pairs bootstrap."""
    d17 = np.array([5.24, 6.02, 3.92, 4.29, 5.66, 7.32, 2.52, 5.34, 2.57, 6.11, 1.23, 0.97, 1.10, 5.23, 1.45, 3.42, 2.85,
                    3.32, 7.13, 5.17, 6.87, 5.65, 6.57, 2.50])
    d18 = np.array([10.09, 11.56, 7.54, 8.31, 10.86, 14.11, 4.92, 10.30, 5.01, 11.77, 2.37, 2.02, 2.19, 10.08, 2.74, 6.58,
                    5.49, 6.40, 13.67, 9.96, 13.19, 10.83, 12.49, 4.75])
    x, y = np.log1p(d18 / 1000), np.log1p(d17 / 1000)

    def deming(xx, yy):                         # equal error variances (lambda = 1), vectorized over rows
        xm, ym = xx.mean(-1, keepdims=True), yy.mean(-1, keepdims=True)
        sxx = ((xx - xm) ** 2).sum(-1)
        syy = ((yy - ym) ** 2).sum(-1)
        sxy = ((xx - xm) * (yy - ym)).sum(-1)
        return (syy - sxx + np.sqrt((syy - sxx) ** 2 + 4 * sxy**2)) / (2 * sxy)

    b = float(deming(x, y))
    b_ols = float(((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum())
    g = np.random.default_rng(16)
    K = 100_000
    idx = g.integers(0, x.size, (K, x.size))
    bs = deming(x[idx], y[idx])
    q = np.quantile(bs, [0.025, 0.975])
    ok = (round(b, 4) == 0.5253 and f"{b_ols:.4g}" == f"{b:.4g}" and abs(bs.std() - 0.0018) < 0.0002
          and abs(q[0] - 0.5219) < 0.0004 and abs(q[1] - 0.5289) < 0.0004)
    add("FX-05-TN1900-E16", "05", "TN 1900 E16 oxygen isotopes: Deming slope 0.5253 with bootstrap u = 0.0018",
        {"delta17O_permil": d17.tolist(), "delta18O_permil": d18.tolist(), "transform": "log(1 + delta)", "bootstrap": K},
        {"deming_slope": r(b, 6), "ols_slope": r(b_ols, 6), "bootstrap_u": r(float(bs.std()), 3), "bootstrap_95": r(list(q), 5)},
        "Deming regression with equal error variances on log(1 + delta); nonparametric pairs bootstrap",
        "TN 1900 E16 reproduced: Deming slope 0.5253, OLS slope equal to four significant digits, bootstrap u = 0.0018 and "
        "95 % interval 0.5219 to 0.5289 (within 0.0004)", bool(ok), "published_value_reproduced",
        note="Here OLS and Deming agree because the points lie close to a line; attenuation would appear with noisier "
             "data (13 A1, FX-13-ATTENUATION). The expected equilibrium slope 0.53 lies outside the 95 % interval.")


def fx06_tn1900_e30():
    """NIST TN 1900 E30 (read): mass of the W boson from six collaborations; DL with Knapp-Hartung and Monte Carlo."""
    x = np.array([80.440, 80.336, 80.270, 80.415, 80.387, 80.375])
    u = np.array([0.051, 0.067, 0.055, 0.052, 0.019, 0.023])
    n = x.size

    def dl(X, U):
        W = 1 / U**2
        wm = (W * X).sum(-1) / W.sum(-1)
        Q = (W * (X - wm[..., None]) ** 2).sum(-1)
        t2 = np.maximum(0, (Q - (n - 1)) / (W.sum(-1) - (W**2).sum(-1) / W.sum(-1)))
        Ws = 1 / (U**2 + t2[..., None])
        return (Ws * X).sum(-1) / Ws.sum(-1), t2, Ws

    mu, t2, ws = dl(x, u)
    mu, t2 = float(mu), float(t2)
    u_kh = math.sqrt(float((ws * (x - mu) ** 2).sum()) / (n - 1) / ws.sum())
    t5 = stats.t.ppf(0.975, n - 1)
    nu = 2 * float(np.median(u)) ** 4 / float(np.var(u**2, ddof=1))
    g = np.random.default_rng(30)
    K = 200_000

    def mc(mean_t2):
        s2 = 0.00104
        sig2 = math.log(1 + s2**2 / mean_t2**2)
        tk = np.exp(math.log(mean_t2) - sig2 / 2 + math.sqrt(sig2) * g.standard_normal(K))
        U = np.sqrt(nu * u**2 / g.chisquare(nu, (K, n)))
        X = mu + np.sqrt(tk)[:, None] * g.standard_normal((K, n)) + U * g.standard_normal((K, n))
        m = dl(X, U)[0]
        return float(m.std()), np.quantile(m, [0.025, 0.975])

    sd_mc, q_mc = mc(t2)
    sd_lit, q_lit = mc(0.019)                         # the value printed as tau^2 in the Monte Carlo step
    kg = mu * 1.782662e-27
    ok = (round(math.sqrt(t2), 3) == 0.019 and round(mu, 3) == 80.378 and round(u_kh, 3) == 0.018
          and [round(mu - t5 * u_kh, 3), round(mu + t5 * u_kh, 3)] == [80.333, 80.424] and round(nu, 2) == 5.64
          and round(kg * 1e25, 4) == 1.4329 and round(kg / 1.67262192e-27) == 86 and round(sd_mc, 3) == 0.018
          and abs(q_mc[0] - 80.343) < 0.002 and abs(q_mc[1] - 80.414) < 0.002 and sd_lit > 0.05)
    add("FX-06-TN1900-E30", "06", "TN 1900 E30 W boson mass: DL consensus 80.378 GeV/c^2 with u = 0.018",
        {"collaborations": ["ALEPH", "DELPHI", "L3", "OPAL", "CDF", "D0"], "m_GeV": x.tolist(), "u_GeV": u.tolist(), "se_tau2": 0.00104},
        {"DL_mu": r(mu, 7), "tau": r(math.sqrt(t2), 4), "tau2": r(t2, 4), "u_KH": r(u_kh, 4), "KH_95_t5": r([mu - t5 * u_kh, mu + t5 * u_kh], 6),
         "nu_eff": r(nu, 4), "mass_kg": r(kg, 5), "ratio_to_proton": r(kg / 1.67262192e-27, 4), "MC_u": r(sd_mc, 3),
         "MC_95": r(list(q_mc), 6), "MC_u_if_tau2_0.019": r(sd_lit, 3)},
        "DerSimonian-Laird with the Knapp-Hartung standard error and t on five degrees of freedom; effective dof of the "
        "u_j as 2 median(u)^4 / var(u^2); Monte Carlo with lognormal tau^2 and chi-square u_j",
        "TN 1900 E30 reproduced: tau = 0.019, consensus 80.378 GeV/c^2 with u = 0.018 and interval 80.333 to 80.424, "
        "nu = 5.64, 1.4329e-25 kg (86 proton masses), Monte Carlo u = 0.018 and interval 80.343 to 80.414 (within 0.002)",
        bool(ok), "published_value_reproduced",
        note="The Monte Carlo step gives the lognormal mean as tau-hat^2 = 0.019 GeV/c^2; 0.019 is tau-hat (tau-hat^2 = "
             "0.00036), and only that reading reproduces the printed interval (with 0.019 as the variance, u would be "
             "0.061). The printed u(tau^2) = 0.00104 is likewise a standard error on the variance scale, and both are given "
             "in GeV/c^2 instead of (GeV/c^2)^2. The Particle Data Group value, 80.385 with u = 0.015, uses a different "
             "combination.")


def fx13_tn1900_e33():
    """NIST TN 1900 E33 (read): atomic weight of hydrogen in orange juice and tap water from delta-2H values."""
    m1, m2, um = 1.0078250322, 2.0141017781, 3e-10
    x1v, ux = 0.99984426, 2.5e-8                    # amount fraction of 1H in VSMOW (the text labels it 2H)
    dlt = {"orange_juice": 16.2e-3, "tap_water": -16.8e-3}
    ud = 1.7e-3
    g = np.random.default_rng(33)
    M = 2_000_000

    def ar(d, x1, mm1, mm2):
        R = (1 + d) * (1 - x1) / x1                 # R(2H/1H) in the material
        x2 = R / (1 + R)
        return (1 - x2) * mm1 + x2 * mm2

    res = {}
    for k_, d in dlt.items():
        a0 = ar(d, x1v, m1, m2)
        ds = d + ud * math.sqrt(3) * g.uniform(-1, 1, M)
        xs = x1v + ux * g.standard_normal(M)
        a = ar(ds, xs, m1 + um * math.sqrt(3) * g.uniform(-1, 1, M), m2 + um * math.sqrt(3) * g.uniform(-1, 1, M))
        res[k_] = (a0, float(a.mean()), float(a.std()))
    # the procedure as literally written: the VSMOW value 0.99984426 entered as x(2H) and the fractions crossed in step 9
    lit = {}
    for k_, d in dlt.items():
        R = (1 + d) * x1v / (1 - x1v)
        x2m = R / (1 + R)
        lit[k_] = x2m * m1 + (1 - x2m) * m2
    diff = res["orange_juice"][1] - res["tap_water"][1]
    z = diff / math.hypot(res["orange_juice"][2], res["tap_water"][2])
    ok = (round(res["orange_juice"][2], 7) == 3e-7 and round(res["tap_water"][2], 7) == 3e-7 and diff > 0 and z > 5.7
          and abs(res["orange_juice"][1] - 1.0079837) > 5e-7 and abs(res["tap_water"][1] - 1.0079813) > 1e-6
          and lit["orange_juice"] < lit["tap_water"] and round((1.0079837 - 1.0079813) / (math.sqrt(2) * 3e-7), 1) == 5.7)
    add("FX-13-TN1900-E33", "13", "TN 1900 E33 hydrogen: the atomic weights differ, but by 5.2e-6, not the printed 2.4e-6",
        {"m_1H_Da": m1, "m_2H_Da": m2, "x_1H_VSMOW": [x1v, ux], "delta2H": dlt, "u_delta": ud, "draws": M},
        {"orange_juice": r(list(res["orange_juice"]), 8), "tap_water": r(list(res["tap_water"]), 8), "difference": r(diff, 3),
         "z": r(z, 3), "literal_procedure": r(list(lit.values()), 8), "printed": [1.0079837, 1.0079813], "printed_z": 5.7},
        "atomic weight from the delta-2H value relative to VSMOW, Monte Carlo with uniform delta and atomic masses and a "
        "Gaussian VSMOW fraction; the literal procedure with the swapped labels for comparison",
        "TN 1900 E33: u = 0.0000003 for both materials reproduced, and the printed z = 5.7 follows from the printed "
        "estimates; the estimates themselves are not reproduced (computed 1.0079843 and 1.0079791, difference 5.2e-6, "
        "z about 14)", bool(ok), "secondary_example",
        note="Only u (one digit) and the arithmetic of the printed z reproduce, hence the class secondary_example. Steps "
             "2-3 of the procedure assign the VSMOW value 0.999 844 26 to the amount fraction of 2H, which is the "
             "fraction of 1H; step 9's crossed masses compensate that label, but step 4 then applies delta to the "
             "1H/2H ratio, which mirrors each value about the VSMOW value 1.0079817 and reverses the two materials. Computed correctly from the stated inputs, the atomic "
             "weights are 1.0079843 (orange juice) and 1.0079791 (tap water). Neither reading reproduces the printed "
             "1.0079837 and 1.0079813. The conclusion that the difference is highly significant holds, more strongly.")


def fx06_tn1900_e31():
    """NIST TN 1900 E31 (read): milk fat by two methods; Bland-Altman limits and the trend-adjusted conversion."""
    T = np.array([0.96, 1.16, 0.97, 1.01, 1.25, 1.22, 1.46, 1.66, 1.75, 1.72, 1.67, 1.67, 1.93, 1.99, 2.01, 2.28, 2.15,
                  2.29, 2.45, 2.40, 2.79, 2.77, 2.64, 2.73, 2.67, 2.61, 3.01, 2.93, 3.18, 3.18, 3.19, 3.12, 3.33, 3.51,
                  3.66, 3.95, 4.20, 4.05, 4.30, 4.74, 4.71, 4.71, 4.74, 5.23, 6.21])
    G = np.array([0.85, 1.00, 1.00, 1.00, 1.20, 1.20, 1.38, 1.65, 1.68, 1.70, 1.70, 1.70, 1.88, 2.00, 2.05, 2.17, 2.20,
                  2.28, 2.43, 2.55, 2.60, 2.65, 2.67, 2.70, 2.70, 2.70, 3.00, 3.02, 3.03, 3.11, 3.15, 3.15, 3.40, 3.42,
                  3.62, 3.95, 4.27, 4.30, 4.35, 4.75, 4.79, 4.80, 4.80, 5.42, 6.20])
    n = T.size
    d, a = T - G, (T + G) / 2
    loa = (d.mean() - 2 * d.std(ddof=1), d.mean() + 2 * d.std(ddof=1))
    p_t = float(stats.ttest_rel(T, G).pvalue)
    beta, alpha = np.polyfit(a, d, 1)               # D = alpha + beta A
    res = d - (alpha + beta * a)
    s_res = math.sqrt(float(res @ res) / (n - 2))
    k = 1 - beta / 2                                 # solve T - G = alpha + beta (T + G)/2 for T
    aT, bT, sT = alpha / k, (1 + beta / 2) / k, s_res / k
    ok = (round(float(np.corrcoef(T, G)[0, 1]), 3) == 0.998 and abs(d.mean()) < 0.005 and [round(x, 2) for x in loa] == [-0.17, 0.17]
          and p_t > 0.05 and round(aT, 4) == 0.0779 and round(bT, 4) == 0.9721 and round(sT, 4) == 0.0792 and beta < 0)
    add("FX-06-TN1900-E31", "06", "TN 1900 E31 milk fat: r = 0.998 and no mean difference, yet a proportional bias of 2.8 %",
        {"Trig_cg_mL": T.tolist(), "Gerber_cg_mL": G.tolist()},
        {"correlation": r(float(np.corrcoef(T, G)[0, 1]), 4), "mean_difference": r(float(d.mean()), 3), "limits_of_agreement": r(list(loa), 4),
         "paired_t_p": r(p_t, 3), "trend_slope": r(beta, 4), "trend_intercept": r(alpha, 4), "conversion_intercept": r(aT, 4),
         "conversion_slope": r(bT, 4), "conversion_sd": r(sT, 4)},
        "Bland-Altman mean difference and limits (mean +- 2 SD); paired t test; regression of the difference on the mean, "
        "solved for the conversion Trig = a + b Gerber",
        "TN 1900 E31 reproduced: correlation 0.998, mean difference -0.0002 and limits -0.17 to 0.17 cg/mL, paired t test "
        "not significant, conversion Trig = 0.0779 + 0.9721 Gerber with standard uncertainty 0.0792 cg/mL", bool(ok),
        "published_value_reproduced",
        note="The conversion follows from regressing the difference on the mean, D = alpha + beta A, and solving for "
             "Trig: a = alpha/(1 - beta/2), b = (1 + beta/2)/(1 - beta/2), s = s_res/(1 - beta/2). Correlation and a "
             "non-significant mean difference both miss the trend; the agreement report includes the trend test (06 C2).")


def fx06_tn1900_e28():
    """NIST TN 1900 E28 (read): relative errors of three density-functional approximations; two-way mixed model."""
    E = np.array([[0.02019569, -0.03183248, 0.02024823], [0.05340336, 0.00976185, 0.05467029],
                  [0.05203850, 0.01599646, 0.05566630], [0.04773201, 0.01470489, 0.06270221],
                  [0.02748393, -0.00244948, 0.06102522], [-0.03315584, -0.06014852, 0.06543755]])
    I, J = E.shape
    gm, ri, cj = E.mean(), E.mean(1), E.mean(0)
    res = E - ri[:, None] - cj[None, :] + gm
    mse = float((res**2).sum() / ((I - 1) * (J - 1)))
    msa = float(I * ((cj - gm) ** 2).sum() / (J - 1))
    tau2 = (msa - mse) / I                           # balanced design: REML equals the ANOVA estimator when positive

    def reml_nll(par):                               # independent check: REML for fixed elements, random methods
        t2, s2 = np.exp(par)
        y = E.T.reshape(-1)                          # ordered by method, then element
        X = np.kron(np.ones((J, 1)), np.eye(I))
        Z = np.kron(np.eye(J), np.ones((I, 1)))
        V = t2 * Z @ Z.T + s2 * np.eye(I * J)
        Vi = np.linalg.inv(V)
        XtViX = X.T @ Vi @ X
        b = np.linalg.solve(XtViX, X.T @ Vi @ y)
        rr = y - X @ b
        return 0.5 * (np.linalg.slogdet(V)[1] + np.linalg.slogdet(XtViX)[1] + rr @ Vi @ rr)

    opt = optimize.minimize(reml_nll, np.log([tau2, mse]), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-14})
    t2_r, s2_r = np.exp(opt.x)
    ok = (round(math.sqrt(tau2), 2) == 0.03 and round(math.sqrt(mse), 3) == 0.021
          and abs(math.sqrt(t2_r) - math.sqrt(tau2)) < 1e-5 and abs(math.sqrt(s2_r) - math.sqrt(mse)) < 1e-5)
    add("FX-06-TN1900-E28", "06", "TN 1900 E28 ionization energies: spread between approximations 0.030, within 0.021 (relative errors)",
        {"relative_errors": E.tolist(), "rows": ["Be", "Mg", "Ca", "Sr", "Ba", "Ra"], "columns": ["LDA", "LSD", "RLDA"]},
        {"tau_methods": r(math.sqrt(tau2), 4), "sigma_within": r(math.sqrt(mse), 4), "MS_methods": r(msa, 4), "MS_residual": r(mse, 4),
         "REML_tau": r(math.sqrt(t2_r), 4), "REML_sigma": r(math.sqrt(s2_r), 4)},
        "two-way layout with fixed element effects and random approximation effects; ANOVA estimators, checked by a "
        "direct REML optimization",
        "TN 1900 E28 reproduced: standard deviation between approximations 0.03 and within-element residual standard "
        "deviation 0.021", bool(ok), "published_value_reproduced",
        note="The data are relative errors (E_c - E)/E and dimensionless, but the text gives both standard deviations in "
             "eV. With three approximations tau rests on two degrees of freedom, so its uncertainty is large (a "
             "Satterthwaite interval for tau runs from about 0.015 to 0.25); the text only says that tau and sigma do "
             "not differ significantly.")


def fx03_jcgm102_additive():
    """JCGM 102:2011 9.2 (read): bivariate additive model with a common input; coverage factors of joint regions."""
    M = 2_000_000
    g = np.random.default_rng(102)
    pub = {"case1": (2.45, 2.21), "case2": (2.38, 2.15), "case3": (2.28, 1.87)}
    out, ok = {}, True
    for case, (sd3, rect) in {"case1": (1.0, False), "case2": (1.0, True), "case3": (3.0, True)}.items():
        x1, x2 = g.standard_normal(M), g.standard_normal(M)
        x3 = g.uniform(-sd3 * math.sqrt(3), sd3 * math.sqrt(3), M) if rect else sd3 * g.standard_normal(M)
        Y = np.stack([x1 + x3, x2 + x3])
        U = np.cov(Y)
        uy = np.sqrt(np.diag(U))
        dev = Y - Y.mean(1, keepdims=True)
        d2 = np.einsum("im,ij,jm->m", dev, np.linalg.inv(U), dev)
        kp = float(np.sqrt(np.quantile(d2, 0.95)))
        kq = float(np.quantile(np.max(np.abs(dev) / uy[:, None], axis=0), 0.95))
        rr = float(U[0, 1] / (uy[0] * uy[1]))
        out[case] = {"u": r(list(uy), 4), "r": r(rr, 3), "kp": r(kp, 4), "kq": r(kq, 4)}
        ok &= abs(kp - pub[case][0]) <= 0.006 and abs(kq - pub[case][1]) <= 0.006
    kp_guf = math.sqrt(stats.chi2.ppf(0.95, 2))
    kq_guf = stats.norm.ppf(1 - 0.05 / 4)                   # JCGM 102 6.5.2.3 b): q = (1 + p)/2, a Bonferroni bound
    kq_sidak = stats.norm.ppf((1 + math.sqrt(0.95)) / 2)     # NOTE 2: valid only for independent Y1, Y2
    kq_table2 = {m_: round(float(stats.norm.ppf(1 - 0.05 / (2 * m_))), 2) for m_ in (2, 4, 50)}
    mvn9 = stats.multivariate_normal(mean=[0, 0], cov=[[1, 0.9], [0.9, 1]])
    box9 = lambda k: mvn9.cdf([k, k]) - mvn9.cdf([-k, k]) - mvn9.cdf([k, -k]) + mvn9.cdf([-k, -k])
    kq_gauss_r09 = optimize.brentq(lambda k: box9(k) - 0.95, 1.5, 3.0)
    # exact kq for case 1: bivariate normal with r = 0.5
    mvn = stats.multivariate_normal(mean=[0, 0], cov=[[1, 0.5], [0.5, 1]])
    box = lambda k: mvn.cdf([k, k]) - mvn.cdf([-k, k]) - mvn.cdf([k, -k]) + mvn.cdf([-k, -k])
    kq_exact1 = optimize.brentq(lambda k: box(k) - 0.95, 1.5, 3.0)
    ok &= (round(kp_guf, 2) == 2.45 and round(kq_guf, 2) == 2.24 and kq_table2 == {2: 2.24, 4: 2.50, 50: 3.29}
           and round(kq_exact1, 2) == 2.21 and abs(out["case1"]["kq"] - kq_exact1) < 0.006 and kq_gauss_r09 > out["case3"]["kq"])
    add("FX-03-JCGM102-ADDITIVE", "03", "JCGM 102 9.2: a dominant rectangular common input shrinks the joint coverage factors to 2.28/1.87",
        {"model": "Y1 = X1 + X3, Y2 = X2 + X3", "cases": {"case1": "all standard Gaussian", "case2": "X3 rectangular, sd 1",
                                                       "case3": "X3 rectangular, sd 3"}, "draws": M},
        {**out, "kp_GUF": r(kp_guf, 4), "kq_GUF_bonferroni": r(kq_guf, 5), "kq_if_independent": r(kq_sidak, 5),
         "kq_exact_case1": r(kq_exact1, 5), "kq_gaussian_r0.9": r(kq_gauss_r09, 4), "table2_check": kq_table2},
        "Monte Carlo: kp as the 95 % quantile of the Mahalanobis distance with the Monte Carlo covariance, kq as the 95 % "
        "quantile of max_i |y_i - mean_i| / u(y_i); exact bivariate-normal box probability for case 1",
        "JCGM 102 Tables 3-5 reproduced: kp = 2.45, 2.38, 2.28 and kq = 2.21, 2.15, 1.87 (Monte Carlo, within 0.006); GUF "
        "kp = 2.45 and the Bonferroni kq = 2.24, which also reproduces Table 2 (2.24, 2.50, 3.29 for m = 2, 4, 50); the "
        "exact case-1 kq is 2.21", bool(ok), "published_value_reproduced",
        note="The GUF kq = 2.24 is the Bonferroni bound of JCGM 102 6.5.2.3 b), valid for any dependence; the "
             "independence value of NOTE 2 would be 2.2365, and the exact Gaussian value with r = 0.5 is 2.21. The Gaussian "
             "kp is 2.45 for any correlation, so its fall to 2.38 and 2.28 comes from the rectangular common input. For kq, "
             "correlation alone (Gaussian, r = 0.9) gives 2.11 and the rectangular shape takes it to 1.87. Joint regions "
             "must be computed from the joint distribution (03 C, FX-03-JOINT).")


def fx03_jcgm102_rx():
    """JCGM 102:2011 9.4 (read): R, X, Z from six joint indications; GUF, alternative GUF and multivariate-t MCM."""
    X = np.array([[5.007, 19.663e-3, 1.0456], [4.994, 19.639e-3, 1.0438], [5.005, 19.640e-3, 1.0468],
                  [4.990, 19.685e-3, 1.0428], [4.999, 19.678e-3, 1.0433], [4.999, 19.661e-3, 1.0445]])
    X_printed6 = X.copy()
    X[5] = X[:5].mean(0)                             # set 6 is defined as the average of sets 1-5 (printed rounded)
    n, N = X.shape
    xb = X.mean(0)
    Dv = X - xb
    Mss = Dv.T @ Dv
    Ux = Mss / (n * (n - 1))
    f = lambda v, i, ph: np.array([v / i * np.cos(ph), v / i * np.sin(ph), v / i])
    V, I, P = xb
    C = np.array([[np.cos(P) / I, -V * np.cos(P) / I**2, -V * np.sin(P) / I],
                  [np.sin(P) / I, -V * np.sin(P) / I**2, V * np.cos(P) / I], [1 / I, -V / I**2, 0]])
    Uy = C @ Ux @ C.T
    uy = np.sqrt(np.diag(Uy))
    Ry = Uy / np.outer(uy, uy)
    u_alt = uy * math.sqrt((n - 1) / (n - N - 2))       # covariance of the multivariate t with nu = n - N = 3
    g = np.random.default_rng(1024)
    K = 2_000_000
    nu = n - N
    L = np.linalg.cholesky(Mss / (n * (n - N)))
    xs = xb + (g.standard_normal((K, 3)) @ L.T) / np.sqrt(g.chisquare(nu, K) / nu)[:, None]
    Ys = f(xs[:, 0], xs[:, 1], xs[:, 2])
    u_mc = Ys.std(1)
    Rp = np.array([[1, -0.588, -0.485], [-0.588, 1, 1 - 0.749e-2], [-0.485, 1 - 0.749e-2, 1]])
    Rmc = np.array([[1, -0.587, -0.482], [-0.587, 1, 1 - 0.770e-2], [-0.482, 1 - 0.770e-2, 1]])   # Table 11, MCM row
    eig_mc = float(np.linalg.eigvalsh(Rmc)[0])
    R3 = Rp.copy()
    R3[1, 2] = R3[2, 1] = 0.993
    eig_p, eig_3 = float(np.linalg.eigvalsh(Rp)[0]), float(np.linalg.eigvalsh(R3)[0])
    ok = ([round(v, 3) for v in f(*xb)] == [127.732, 219.847, 254.260] and [round(v, 3) for v in uy] == [0.058, 0.241, 0.193]
          and round(Ry[0, 1], 3) == -0.588 and round(Ry[0, 2], 3) == -0.485 and round((1 - Ry[1, 2]) * 100, 3) == 0.749
          and [round(v, 3) for v in u_alt] == [0.130, 0.540, 0.431] and all(abs(a / b - 1) < 0.35 for a, b in zip(u_mc, u_alt))
          and eig_p > 0 and eig_3 < 0 and eig_mc < 0 and np.linalg.eigvalsh(Uy)[0] < 1e-12 * np.linalg.eigvalsh(Uy)[-1])
    add("FX-03-JCGM102-RX", "03", "JCGM 102 9.4: R, X, Z with a multivariate t on 3 degrees of freedom; u grows by sqrt(5)",
        {"sets_V_I_phi": X.tolist(), "n": n, "N": N},
        {"y": r(list(f(*xb)), 7), "u_GUF": r(list(uy), 4), "r_RX_RZ": r([Ry[0, 1], Ry[0, 2]], 4), "one_minus_r_XZ": r(1 - Ry[1, 2], 4),
         "u_alt_GUF": r(list(u_alt), 4), "u_MCM": r(list(u_mc), 4), "min_eig_printed_R": r(eig_p, 3), "min_eig_R_rounded_0.993": r(eig_3, 3), "min_eig_printed_MCM_R": r(eig_mc, 3),
         "R_with_rounded_set6": r(float(f(*X_printed6.mean(0))[0]), 7)},
        "GUF with the covariance of the means M / (n (n - 1)); alternative GUF with the multivariate-t covariance factor "
        "(n - 1)/(n - N - 2); Monte Carlo from the multivariate t with nu = n - N (JCGM 102 5.3.2)",
        "JCGM 102 Table 11 reproduced: R, X, Z = 127.732, 219.847, 254.260 ohm; GUF u = 0.058, 0.241, 0.193 with r = -0.588, "
        "-0.485 and 1 - r(X,Z) = 0.749e-2; alternative GUF 0.130, 0.540, 0.431 (the oracle); the Monte Carlo run is reported "
        "only: with a t3 input single runs usually agree within a few percent but occasionally differ by a factor of two",
        bool(ok), "published_value_reproduced",
        note="NOTE 2 of 9.4.2.3 says the correlation matrix in line 1 of Table 11 is, owing to rounding, neither singular "
             "nor positive definite. With the printed 1 - r(X,Z) = 0.749e-2 line 1 is positive definite (smallest eigenvalue "
             "3.0e-5); line 2 (MCM) as printed is indefinite (-2.9e-5), and so is line 1 with r(X,Z) rounded to 0.993, "
             "the value GUM Table H.3 prints (-4.5e-4). The rounding box contains the exactly singular matrix, so rounding "
             "can produce either, unlike GUM-5 Example 4 (FX-03-GUM5-EX4). The Monte Carlo standard deviations of a "
             "t3-driven output converge slowly (infinite fourth moment): they are not an oracle. "
             "Set 6 is used as the exact average of sets 1-5, as the text defines it; its printed rounded values shift R "
             "by 0.0015 ohm (127.7307).")


def fx04_quant_averaging():
    """Averaging quantized readings: bias and variance of a rounding quantizer as functions of the input noise."""
    x, step = 0.3, 1.0
    ks = np.arange(-40, 41)
    out = {}
    for sd in (0.0, 0.1, 0.25, 0.5, 1.0):
        if sd == 0:
            pk = (ks == round(x)).astype(float)
        else:
            pk = stats.norm.cdf((ks + 0.5 - x) / sd) - stats.norm.cdf((ks - 0.5 - x) / sd)
        mean = float((ks * pk).sum())
        var = float(((ks - mean) ** 2 * pk).sum())
        out[f"sd_{sd:g}"] = {"bias": r(mean - x, 6), "var": r(var, 6), "var_model_sd2_plus_1_12": r(sd**2 + step**2 / 12, 6)}
    g = np.random.default_rng(404)
    M = 2_000_000
    mc = {sd: np.round(x + sd * g.standard_normal(M)) for sd in (0.25, 0.5)}
    ok = (out["sd_0"]["bias"] == -0.3 and out["sd_0"]["var"] == 0.0 and abs(out["sd_0.1"]["bias"]) > 0.25
          and abs(out["sd_0.5"]["bias"]) < 3e-3 and abs(out["sd_1"]["bias"]) < 1e-8
          and abs(out["sd_0.5"]["var"] - out["sd_0.5"]["var_model_sd2_plus_1_12"]) < 3e-3
          and abs(out["sd_1"]["var"] - out["sd_1"]["var_model_sd2_plus_1_12"]) < 1e-6
          and all(abs(float(mc[sd].mean()) - x - out[f"sd_{sd:g}"]["bias"]) < 5 * float(mc[sd].std()) / math.sqrt(M) for sd in mc))
    add("FX-04-QUANT-AVERAGING", "04", "Averaging quantized readings: without noise averaging does not reduce the error; noise of one step removes the bias",
        {"input": x, "step": step, "quantizer": "round to nearest integer", "noise_sd": [0, 0.1, 0.25, 0.5, 1.0]},
        out,
        "exact bin probabilities of a rounding quantizer with Gaussian input noise; mean and variance summed over bins "
        "(bias and var are per single quantized reading; the mean of n independent readings keeps the bias and has "
        "variance var/n); Monte Carlo check at noise 0.25 and 0.5",
        "with no noise every reading is 0, so the mean of any number of readings is biased by -0.3 and has zero "
        "variance; noise 0.1 step leaves most of the bias (-0.277); noise 0.5 step reduces it to -0.002 with variance "
        "within 0.003 of sigma^2 + step^2/12; noise 1 step removes it below 1e-8 and the variance rule is exact to 1e-6", bool(ok), "analytic",
        note="The step^2/12 rule and the reduction of u by averaging hold only when the input noise spans the "
             "quantization step; for a nearly constant undithered signal the library must report the resolution "
             "bound and the possible bias, not s/sqrt(n) (04, Quantizer).")


def fx15_shared_standard():
    """A traceability DAG: two instruments calibrated against one laboratory reference, itself traced to a national one."""
    uN, uL1, uA, uB = 0.010, 0.015, 0.020, 0.025       # national, lab-reference calibration, instrument calibrations
    uL = math.hypot(uN, uL1)                          # lab reference relative to the SI realization
    var_A, var_B = uL**2 + uA**2, uL**2 + uB**2
    cov_AB = uL**2
    r_AB = cov_AB / math.sqrt(var_A * var_B)
    u_diff = math.sqrt(var_A + var_B - 2 * cov_AB)    # the shared chain cancels
    u_diff_naive = math.sqrt(var_A + var_B)
    u_mean = 0.5 * math.sqrt(var_A + var_B + 2 * cov_AB)
    u_mean_naive = 0.5 * math.sqrt(var_A + var_B)
    g = np.random.default_rng(15)
    M = 2_000_000
    eN, e1 = uN * g.standard_normal(M), uL1 * g.standard_normal(M)   # each shared source sampled once
    A = eN + e1 + uA * g.standard_normal(M)
    B = eN + e1 + uB * g.standard_normal(M)
    tol = 6 / math.sqrt(M)
    ok = (abs(float(np.corrcoef(A, B)[0, 1]) - r_AB) < tol and abs(float((A - B).std()) / u_diff - 1) < tol
          and abs(float(((A + B) / 2).std()) / u_mean - 1) < tol)
    add("FX-15-SHARED-STANDARD", "15", "Two instruments traced to one reference: the chain cancels in their difference, not in their mean",
        {"u_national": uN, "u_lab_reference_calibration": uL1, "u_instrument_A": uA, "u_instrument_B": uB},
        {"u_lab_reference": r(uL, 6), "corr_AB": r(r_AB, 6), "u_difference": r(u_diff, 6), "u_difference_if_independent": r(u_diff_naive, 6),
         "u_mean": r(u_mean, 6), "u_mean_if_independent": r(u_mean_naive, 6)},
        "covariance of a calibration DAG with shared upstream sources; Monte Carlo that samples each shared source once",
        "the correlation, u of the difference and u of the mean agree with a Monte Carlo of the DAG within 6/sqrt(M)", bool(ok), "analytic",
        note="Treating the two calibrated instruments as independent overstates u of their difference (0.0409 instead of "
             "0.0320) and understates u of their mean (0.0205 instead of 0.0241). The traceability graph must carry the "
             "shared sources (15 A, 02 B).")


def fx16_lab_baselines():
    """Analytic baselines for laboratories 3 and 4 of 16: static tilt from gravity, and a 2-DOF modal model."""
    # --- Lab 3: roll and pitch from a static accelerometer, isotropic noise sigma on each axis
    gval, sig = 9.80665, 0.01
    g = np.random.default_rng(1603)
    M = 1_000_000
    tilt = {}
    for pitch_deg in (0.0, 60.0, 80.0, 90.0):
        th, ph = math.radians(pitch_deg), math.radians(20.0)
        a0 = gval * np.array([-math.sin(th), math.cos(th) * math.sin(ph), math.cos(th) * math.cos(ph)])
        a = a0[:, None] + sig * g.standard_normal((3, M))
        roll = np.arctan2(a[1], a[2])
        pitch = np.arctan2(-a[0], np.hypot(a[1], a[2]))
        tilt[f"pitch_{pitch_deg:g}"] = {"u_pitch_MC": r(float(pitch.std()), 4), "u_roll_MC": r(float(roll.std()), 4),
                                        "u_pitch_analytic": r(sig / gval, 4), "u_roll_analytic": r(sig / (gval * math.cos(th)), 4)}
    tilt["pitch_90"].pop("u_roll_analytic")
    tilt["pitch_90"].pop("u_roll_MC")
    ok3 = all(abs(v["u_pitch_MC"] / v["u_pitch_analytic"] - 1) < 0.01 and abs(v["u_roll_MC"] / v["u_roll_analytic"] - 1) < 0.01
              for k_, v in tilt.items() if k_ != "pitch_90")
    ok3 &= abs(tilt["pitch_90"]["u_pitch_MC"] / tilt["pitch_90"]["u_pitch_analytic"] - math.sqrt(2 - math.pi / 2)) < 0.01
    # --- Lab 4: fixed-free chain m1 = m2 = 1, k1 = k2 = 1; omega^2 = (3 -+ sqrt 5)/2
    lam, phi = np.linalg.eigh(np.array([[2.0, -1.0], [-1.0, 1.0]]))   # unit masses: K phi = lambda phi
    omega = np.sqrt(lam)
    # first-order sensitivities d lambda_r / d k_i = phi_r^T dK/dk_i phi_r (unit masses, orthonormal phi)
    dK = [np.array([[1.0, 0.0], [0.0, 0.0]]), np.array([[1.0, -1.0], [-1.0, 1.0]])]
    uk = 0.01                                                         # 1 % relative, independent stiffnesses
    u_om = []
    for rr in range(2):
        dl = np.array([phi[:, rr] @ dKi @ phi[:, rr] for dKi in dK])
        u_lam = math.sqrt(float(((dl * uk) ** 2).sum()))
        u_om.append(u_lam / (2 * omega[rr]))
    ks = 1 + uk * g.standard_normal((2, 200_000))
    om_mc = np.array([np.sqrt(np.linalg.eigvalsh(np.array([[a_ + b_, -b_], [-b_, b_]]))) for a_, b_ in ks.T])
    ok4 = (abs(lam[0] - (3 - math.sqrt(5)) / 2) < 1e-12 and abs(lam[1] - (3 + math.sqrt(5)) / 2) < 1e-12
           and abs(omega[1] / omega[0] - ((1 + math.sqrt(5)) / 2) ** 2) < 1e-9
           and all(abs(float(om_mc[:, i].std()) / u_om[i] - 1) < 0.02 for i in range(2)))
    add("FX-16-LAB-BASELINES", "16", "Lab baselines: tilt from gravity (roll diverges near 90 degrees) and a 2-DOF chain at the golden ratio",
        {"g": gval, "accelerometer_noise_per_axis": sig, "roll_deg": 20.0, "pitch_deg": [0, 60, 80],
         "chain": "fixed-free, m1 = m2 = 1, k1 = k2 = 1, u(k)/k = 1 % independent"},
        {"tilt": tilt, "eigenvalues": r(list(lam), 10), "omega": r(list(omega), 10), "omega_ratio": r(float(omega[1] / omega[0]), 10),
         "u_omega_first_order": r(u_om, 4), "u_omega_MC": r([float(om_mc[:, 0].std()), float(om_mc[:, 1].std())], 4)},
        "atan2 tilt formulas with isotropic accelerometer noise (first-order u(pitch) = sigma/g, u(roll) = sigma/(g cos "
        "pitch)), checked by Monte Carlo; 2-DOF eigenproblem in closed form, first-order eigenvalue sensitivities "
        "phi^T dK phi, checked by Monte Carlo",
        "tilt uncertainties agree with Monte Carlo within 1 % at pitch 0, 60 and 80 degrees, and at 90 degrees u(pitch) "
        "falls to the Rayleigh value sqrt(2 - pi/2) sigma/g; eigenvalues (3 -+ sqrt 5)/2 "
        "and frequency ratio golden-ratio squared exact; first-order frequency uncertainties agree with Monte Carlo "
        "within 2 %", bool(ok3 and ok4), "analytic",
        note="Roll is undefined at pitch 90 degrees and its uncertainty grows as 1/cos(pitch): at 80 degrees it is 5.8 "
             "times the level value. For the chain, omega = 0.618 and 1.618 rad/s (ratio 2.618 = golden ratio squared) "
             "with orthonormal mode shapes; the sign of each mode shape is a convention that the library fixes (16 F).")


def fx16_lab25_baselines():
    """Analytic baselines for laboratories 2 and 5 of 16: thermal step through a lagging sensor; correlated pixels."""
    from scipy import integrate
    # --- Lab 2: one thermal node (C dT/dt = Q - G T) read by a first-order sensor (tau_s dTs/dt = T - Ts)
    C, G, Q, tau_s = 500.0, 5.0, 50.0, 10.0            # J/K, W/K, W, s; node time constant tau = C/G = 100 s
    tau = C / G
    T_inf = Q / G
    T_node = lambda t: T_inf * (1 - np.exp(-t / tau))
    T_sens = lambda t: T_inf * (1 - (tau * np.exp(-t / tau) - tau_s * np.exp(-t / tau_s)) / (tau - tau_s))
    rhs = lambda t, y: [(Q - G * y[0]) / C, (y[0] - y[1]) / tau_s]
    ts = np.array([10.0, 50.0, 100.0, 300.0])
    errs = []
    for rtol in (1e-6, 1e-9, 1e-12):
        sol = integrate.solve_ivp(rhs, (0, 300), [0.0, 0.0], t_eval=ts, rtol=rtol, atol=rtol * 1e-3, method="DOP853")
        errs.append(float(np.max(np.abs(sol.y[1] - T_sens(ts)))))
    lag = T_node(ts) - T_sens(ts)
    t_peak = math.log(tau / tau_s) * tau * tau_s / (tau - tau_s)
    lag_peak = float(T_node(t_peak) - T_sens(t_peak))
    energy_in = Q * 300.0
    energy_stored_and_lost = C * T_node(300.0) + G * integrate.quad(T_node, 0, 300)[0]
    ok2 = errs[-1] < 1e-8 and errs[0] > errs[-1] and abs(energy_in - energy_stored_and_lost) < 1e-6 * energy_in
    # --- Lab 5: mean of N pixels with common, structured (exponential correlation) and independent errors
    N, Lc, s_c, s_s, s_r = 10, 2.0, 0.10, 0.20, 0.30
    idx = np.arange(N)
    Rs = np.exp(-np.abs(idx[:, None] - idx[None, :]) / Lc)
    Cov = s_c**2 * np.ones((N, N)) + s_s**2 * Rs + s_r**2 * np.eye(N)
    u_mean = math.sqrt(float(Cov.sum()) / N**2)
    u_naive = math.sqrt((s_c**2 + s_s**2 + s_r**2) / N)
    g = np.random.default_rng(1605)
    M = 400_000
    X = (s_c * g.standard_normal((M, 1)) + s_s * g.standard_normal((M, N)) @ np.linalg.cholesky(Rs).T
         + s_r * g.standard_normal((M, N)))
    u_mc = float(X.mean(1).std())
    ok5 = abs(u_mc / u_mean - 1) < 4 / math.sqrt(2 * M)
    add("FX-16-LAB25-BASELINES", "16", "Lab baselines: sensor lag after a heater step; a pixel average with common and structured errors",
        {"thermal": {"C_J_per_K": C, "G_W_per_K": G, "Q_W": Q, "tau_sensor_s": tau_s, "t_eval_s": ts.tolist(),
                     "ode": "solve_ivp DOP853 on (0, 300) s from rest, rtol 1e-6, 1e-9, 1e-12 with atol = rtol * 1e-3"},
         "pixels": {"N": N, "layout": "one row of N pixels", "structured_correlation": "exp(-|i - j| / corr_length)",
                    "corr_length": Lc, "sd_common": s_c, "sd_structured": s_s, "sd_independent": s_r}},
        {"T_node_K": r(list(T_node(ts)), 6), "T_sensor_K": r(list(T_sens(ts)), 6), "sensor_lag_K": r(list(lag), 4), "lag_peak_time_s": r(t_peak, 4), "lag_peak_K": r(lag_peak, 4),
         "ode_max_error_by_rtol": r(errs, 2), "energy_balance_J": r([energy_in, energy_stored_and_lost], 8),
         "u_area_mean": r(u_mean, 5), "u_area_mean_if_independent": r(u_naive, 5), "u_area_mean_MC": r(u_mc, 5)},
        "closed-form step response of a node and a first-order sensor, checked against an adaptive ODE solver at three "
        "tolerances and by the energy balance; covariance of an area mean, checked by Monte Carlo",
        "the analytic sensor reading matches the ODE solution to better than 1e-8 K at the tightest tolerance, the error "
        "falls with the tolerance, and the closed-form node solution conserves energy; the area-mean uncertainty agrees with "
        "Monte Carlo within 4 standard errors",
        bool(ok2 and ok5), "analytic",
        note="A sensor read as if instantaneous is 0.60 K low at 10 s, 0.67 K low at 50 s and 0.41 K low at 100 s after "
             "the step (tau_s = 10 s); the lag equals tau_s dTs/dt and peaks at 0.77 K at t = 25.6 s, when node and sensor "
             "rise at the same rate. "
             "For the pixel mean, treating all errors as independent gives u = 0.118 against the correct 0.1795: the "
             "common and structured terms do not average away (16 G, FIDUCEO R19, R155).")


def fx05_tn1900_e18():
    """NIST TN 1900 E18 (read): SO2 in nitrogen; Guenther-Possolo criterion with finite-dof ratio uncertainties."""
    data = [(60.139, 0.020, [1.2089772, 1.2075386, 1.2030812, 1.2029003, 1.2045783, 1.2051815, 1.2099296, 1.2047862, 1.2072764, 1.2061604]),
            (55.120, 0.018, [1.1051102, 1.1060079, 1.1028368, 1.1047117, 1.1085506, 1.1063356, 1.1040592, 1.1028799, 1.1025448, 1.1023260]),
            (50.184, 0.016, [1.0050900, 1.0046148, 1.0039825, 1.0033240, 1.0058559, 1.0078670, 1.0049105, 1.0035410, 1.0067675, 1.0005778]),
            (44.685, 0.016, [0.8968898, 0.8964397, 0.8958959, 0.8941153, 0.8924992, 0.8958868, 0.8933692, 0.8968200, 0.8950815, 0.8957939]),
            (39.862, 0.015, [0.7958206, 0.7958588, 0.7953195, 0.7944788, 0.7939727, 0.7986906, 0.7981194, 0.7953721, 0.8006621, 0.7970862])]
    c = np.array([d[0] for d in data])
    uc = np.array([d[1] for d in data])
    rb = np.array([np.mean(d[2]) for d in data])
    ur = np.array([np.std(d[2], ddof=1) / math.sqrt(10) for d in data])
    nu = 9
    r05 = np.array([0.9902957, 0.9905144, 0.9951852, 0.9927100, 0.9911975, 0.9921821, 0.9917024, 0.9909091, 0.9917382,
                    0.9934188, 0.9895879, 0.9926954, 0.9912304, 0.9926593, 0.9885518, 0.9922330, 0.9919730, 0.9915597,
                    0.9916772, 0.9944420, 0.9911971])

    def fit(cc, rr, uu, start):
        def S(par):
            rho = par[2:]
            return float(np.sum((cc - (par[0] + par[1] * rho)) ** 2 / (2 * uc**2)
                                + (nu + 1) / 2 * np.log(1 + (rr - rho) ** 2 / (nu * uu**2))))
        return optimize.minimize(S, start, method="BFGS", options={"gtol": 1e-8}).x[:2]

    b1o, b0o = np.polyfit(rb, c, 1)
    b0, b1 = fit(c, rb, ur, np.r_[b0o, b1o, rb])
    q1, q3 = np.percentile(r05, [25, 75])
    out = (r05 < q1 - 1.5 * (q3 - q1)) | (r05 > q3 + 1.5 * (q3 - q1))     # boxplot rule
    keep = r05[~out]
    c_hat = float(np.mean(b0 + b1 * keep))
    g = np.random.default_rng(18)
    K = 800
    coef = []
    for _ in range(K):
        ck = c + uc * g.standard_normal(5)
        urk = ur * np.sqrt(nu / g.chisquare(nu, 5))
        rk = rb + urk * g.standard_normal(5)
        coef.append(fit(ck, rk, urk, np.r_[b0, b1, rk]))
    coef = np.array(coef)
    cs = coef[:, :1] + coef[:, 1:2] * keep[None, :]
    u_cal = float(cs.std())
    x = cs + 0.19 * g.standard_normal(cs.shape)
    u_tot = float(x.std())
    half = float(np.quantile(np.abs(x - c_hat), 0.95))
    ok = (int(out.sum()) == 2 and round(c_hat, 2) == 49.52 and round(u_tot, 2) == 0.20
          and abs(c_hat - half - 49.13) < 0.01 and abs(c_hat + half - 49.91) < 0.01 and round(half, 1) == 0.4
          and round(math.hypot(u_cal, 0.19), 2) == 0.20 and round(math.hypot(0.12, 0.19), 2) != 0.20
          and abs(half / u_tot - 1.96) < 0.06)
    add("FX-05-TN1900-E18", "05", "TN 1900 E18 SO2 standard: c = 49.52 with u = 0.20 umol/mol; the printed calibration-only u 0.12 does not fit",
        {"PSM_c_u_ratios": [[d[0], d[1], d[2]] for d in data], "C05_ratios": r05.tolist(), "dof_ratio_u": nu,
         "u_stability": 0.19, "replicates": K},
        {"beta": r([b0, b1], 6), "outliers_removed": r(r05[out].tolist(), 8), "c_C05": r(c_hat, 6), "u_calibration_part": r(u_cal, 3),
         "u_total": r(u_tot, 4), "symmetric_95": r([c_hat - half, c_hat + half], 5), "u_if_calibration_part_0.12": r(math.hypot(0.12, 0.19), 4)},
        "Guenther-Possolo criterion (Gaussian amount fractions, Student-t log term for ratios with 9 dof) minimized by "
        "BFGS; boxplot rule for the two outlying ratios; Monte Carlo with chi-square perturbed u(r_i) and a Gaussian "
        "stability term",
        "TN 1900 E18 reproduced: the boxplot rule removes exactly two of the 21 ratios; c = 49.52 umol/mol, u = 0.20 umol/mol, "
        "symmetric 95 % interval 49.13 to 49.91 within 0.01 (Monte Carlo, K = 800; half-width 0.39, printed U = 0.40) "
        "and effective k = 2", bool(ok), "published_value_reproduced",
        note="Step 4 prints u(c) = 0.12 umol/mol for the calibration part alone; combined with the stability term 0.19 that "
             "would give 0.22, not the printed final 0.20. The computation gives 0.058 for the calibration part, which is "
             "consistent with 0.20: a total that rounds to 0.20 allows a calibration part of 0.044 to 0.077 only, and the "
             "printed interval (half-width 0.39) also implies about 0.20. Exhibit 31 shows the coefficients in an "
             "orthonormal-polynomial basis (beta0 + beta1 mean(r) = 49.994 and beta1 |r - mean(r)| = 16.135 here; the "
             "fit in ratio units gives intercept 0.31 and slope 49.6). Step 3 writes p0 + p1 c_j where p0 + p1 r_j is "
             "meant.")


# ---------------------------------------------------------------- 04
def fx04():
    edges = np.array([-np.inf, -1.5, -0.5, 0.5, 1.5, np.inf])  # codes -2..2, unit step, saturating
    mu, sig = 1.2, 0.6
    p = np.diff(stats.norm.cdf((edges - mu) / sig))
    q = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        val, _ = integrate.quad(lambda t: stats.norm.pdf(t, mu, sig), lo, hi)
        q.append(val)
    # Fisher information about mu: analog vs quantized
    dens = stats.norm.pdf((edges - mu) / sig) / sig
    dens[~np.isfinite(edges)] = 0.0
    dp = -(np.diff(dens))  # d p_k / d mu = (phi(l) - phi(u))/sigma
    I_q = np.sum(dp**2 / p)
    I_a = 1 / sig**2
    ok = abs(p.sum() - 1) < 1e-14 and np.allclose(p, q, atol=1e-10) and I_q <= I_a
    add("FX-04-ADC", "04", "Saturating 5-code quantizer: code probabilities and information loss",
        {"step": 1.0, "codes": [-2, -1, 0, 1, 2], "inner_edges": [-1.5, -0.5, 0.5, 1.5], "mu": mu, "sigma": sig},
        {"p_codes": r(p), "fisher_quantized": r(I_q), "fisher_analog": r(I_a), "information_ratio": r(I_q / I_a),
         "uniform_noise_approx_var": r(1 / 12)},
        "Phi differences with saturated tails; I = sum (dp/dmu)^2 / p",
        "adaptive quadrature of the density per bin; data-processing inequality I_q <= I_a", bool(ok), "analytic")


# ---------------------------------------------------------------- 05
def york(x, y, wx, wy, rxy=None, b0=None, tol=1e-15, it=200):
    x, y, wx, wy = map(np.asarray, (x, y, wx, wy))
    rxy = np.zeros_like(x) if rxy is None else np.asarray(rxy)
    alpha = np.sqrt(wx * wy)
    b = np.polyfit(x, y, 1)[0] if b0 is None else b0
    for _ in range(it):
        W = wx * wy / (wx + b * b * wy - 2 * b * rxy * alpha)
        xb, yb = np.sum(W * x) / W.sum(), np.sum(W * y) / W.sum()
        U, V = x - xb, y - yb
        beta = W * (U / wy + b * V / wx - (b * U + V) * rxy / alpha)
        b_new = np.sum(W * beta * V) / np.sum(W * beta * U)
        if abs(b_new - b) < tol * abs(b_new):
            b = b_new
            break
        b = b_new
    W = wx * wy / (wx + b * b * wy - 2 * b * rxy * alpha)
    xb, yb = np.sum(W * x) / W.sum(), np.sum(W * y) / W.sum()
    U, V = x - xb, y - yb
    beta = W * (U / wy + b * V / wx - (b * U + V) * rxy / alpha)
    a = yb - b * xb
    xsm = xb + beta
    xbar_small = np.sum(W * xsm) / W.sum()
    u = xsm - xbar_small
    sb = math.sqrt(1 / np.sum(W * u * u))
    sa = math.sqrt(1 / W.sum() + xbar_small**2 * sb**2)
    S = np.sum(W * (y - b * x - a) ** 2)
    return a, b, sa, sb, S


def york_direct(x, y, wx, wy):
    """Independent route: minimise the York objective by profile over the slope."""
    x, y, wx, wy = map(np.asarray, (x, y, wx, wy))

    def S(b):
        W = wx * wy / (wx + b * b * wy)
        a = (np.sum(W * y) - b * np.sum(W * x)) / W.sum()
        return np.sum(W * (y - a - b * x) ** 2)

    res = optimize.minimize_scalar(S, bracket=(-1.0, -0.4, 0.0), tol=1e-14)
    b = res.x
    W = wx * wy / (wx + b * b * wy)
    a = (np.sum(W * y) - b * np.sum(W * x)) / W.sum()
    return a, b, res.fun


def fx05():
    x = [0.0, 0.9, 1.8, 2.6, 3.3, 4.4, 5.2, 6.1, 6.5, 7.4]
    y = [5.9, 5.4, 4.4, 4.6, 3.5, 3.7, 2.8, 2.8, 2.4, 1.5]
    wx = [1000, 1000, 500, 800, 200, 80, 60, 20, 1.8, 1]
    wy = [1, 1.8, 4, 8, 20, 20, 70, 70, 100, 500]
    a, b, sa, sb, S = york(x, y, wx, wy)
    a2, b2, S2 = york_direct(x, y, wx, wy)
    ols = np.polyfit(x, y, 1)
    scale = math.sqrt(S / (len(x) - 2))
    # Cantrell (2008) Table 2, p. 5479, read 2026-12-02: Williamson-York slope -0.48053 (s.e. 0.0706),
    # intercept 5.4799 (s.e. 0.359); standard least squares y-x slope -0.53958, intercept 5.7612.
    pub = {"slope": -0.48053, "intercept": 5.4799, "se_slope_scaled": 0.0706, "se_intercept_scaled": 0.359,
           "ols_slope": -0.53958, "ols_intercept": 5.7612}
    ok_pub = (abs(round(b, 5) - pub["slope"]) < 1e-9 and abs(round(a, 4) - pub["intercept"]) < 1e-9
              and abs(round(sb * scale, 4) - pub["se_slope_scaled"]) < 1e-9
              and abs(round(sa * scale, 3) - pub["se_intercept_scaled"]) < 1e-9
              and abs(round(ols[0], 5) - pub["ols_slope"]) < 1e-9 and abs(round(ols[1], 4) - pub["ols_intercept"]) < 1e-9)
    ok = abs(b - b2) < 1e-7 and abs(a - a2) < 1e-6 and abs(S - S2) < 1e-6 and ok_pub
    add("FX-05-YORK-PEARSON", "05", "York straight line on Pearson's data with York's weights",
        {"x": x, "y": y, "w_x": wx, "w_y": wy, "r_xy": 0},
        {"intercept": r(a, 8), "slope": r(b, 8), "u_intercept": r(sa, 6), "u_slope": r(sb, 6),
         "chi2_S": r(S, 8), "reduced_chi2": r(S / 8, 6), "u_slope_scaled_by_sqrt_S_over_n_minus_2": r(sb * scale, 6),
         "u_intercept_scaled_by_sqrt_S_over_n_minus_2": r(sa * scale, 6),
         "ols_slope": r(ols[0], 8), "ols_intercept": r(ols[1], 8)},
        "York et al. (2004) iteration with standard errors from the same paper's eqs.",
        "direct numerical minimisation of the York objective gives the same a, b, S; slope, intercept, scaled standard "
        "errors and the OLS line reproduce Cantrell (2008, R56) Table 2 to the printed digits",
        bool(ok), "published_value_reproduced",
        note="Convention trap: R56 Table 2 prints standard errors multiplied by sqrt(S/(n-2)) (its eq. 6); the "
             "unscaled York values are 0.0580 and 0.2950. The library must name which one it returns.")

    # Deming on a fixed dataset; checks against limit to OLS and axis exchange
    xd = np.array([1.0, 2.1, 2.9, 4.2, 5.1, 5.8, 7.2, 7.9])
    yd = np.array([1.3, 2.0, 3.2, 3.9, 5.3, 5.9, 6.8, 8.1])

    def deming(xv, yv, lam):
        mx, my = xv.mean(), yv.mean()
        sxx, syy, sxy = np.mean((xv - mx) ** 2), np.mean((yv - my) ** 2), np.mean((xv - mx) * (yv - my))
        disc = math.sqrt((syy - lam * sxx) ** 2 + 4 * lam * sxy**2)
        if syy - lam * sxx >= 0:
            bb = (syy - lam * sxx + disc) / (2 * sxy)
        else:  # conjugate form avoids cancellation when lambda * sxx dominates
            bb = 2 * lam * sxy / (lam * sxx - syy + disc)
        return my - bb * mx, bb

    a1, b1 = deming(xd, yd, 1.0)
    a_big, b_big = deming(xd, yd, 1e12)
    ols_d = np.polyfit(xd, yd, 1)
    a_sw, b_sw = deming(yd, xd, 1.0)  # lambda=1 is symmetric: slope of swapped fit = 1/b
    # orthogonal regression = first principal axis when lambda = 1
    C = np.cov(np.stack([xd, yd]))
    w, V = np.linalg.eigh(C)
    b_pca = V[1, 1] / V[0, 1]
    ok = abs(b_big - ols_d[0]) < 1e-6 and abs(b_sw - 1 / b1) < 1e-12 and abs(b_pca - b1) < 1e-12
    add("FX-05-DEMING", "05", "Deming slope with variance ratio lambda = 1 and its error-free-x limit",
        {"x": xd.tolist(), "y": yd.tolist(), "lambda": 1.0,
         "lambda_definition": "var(y error) / var(x error); lambda -> inf means an error-free x"},
        {"slope": r(b1), "intercept": r(a1), "slope_lambda_to_inf": r(b_big), "ols_slope": r(ols_d[0])},
        "closed-form Deming slope",
        "lambda=1 equals first principal axis; swapped axes give the reciprocal slope; lambda -> inf gives OLS",
        bool(ok), "independent_numeric")

    # inverse prediction with coefficient covariance
    aa, bb_, z = 2.0, 1.0, 7.0  # z = a x + b  -> x = (z - b)/a
    Vab = np.array([[0.01, -0.004], [-0.004, 0.0064]])  # cov(a, b)
    uz = 0.05
    xhat = (z - bb_) / aa
    g = np.array([1 / aa, -1 / aa, -(z - bb_) / aa**2])  # wrt z, b, a
    Vfull = np.zeros((3, 3))
    Vfull[0, 0] = uz**2
    Vfull[1, 1] = Vab[1, 1]
    Vfull[2, 2] = Vab[0, 0]
    Vfull[1, 2] = Vfull[2, 1] = Vab[0, 1]
    ux = math.sqrt(g @ Vfull @ g)
    n = 1_000_000
    ab = RNG.multivariate_normal([aa, bb_], Vab, n)
    zz = RNG.normal(z, uz, n)
    xs = (zz - ab[:, 1]) / ab[:, 0]
    sd = xs.std(ddof=1)
    # first order is exact only in the small-uncertainty limit: check there, report the full-size gap
    sc = 0.1
    ab_s = RNG.multivariate_normal([aa, bb_], Vab * sc**2, n)
    xs_s = (RNG.normal(z, uz * sc, n) - ab_s[:, 1]) / ab_s[:, 0]
    sd_s = xs_s.std(ddof=1)
    ok = abs(sd_s - ux * sc) / (ux * sc) < 0.002
    add("FX-05-INVERSE", "05", "Linear inverse prediction x = (z - b)/a with correlated coefficients",
        {"a": aa, "b": bb_, "z": z, "cov_ab": Vab.tolist(), "u_z": uz,
         "monte_carlo_model": "(a, b) jointly Gaussian, z Gaussian and independent of (a, b), 1e6 draws"},
        {"x": xhat, "u_x_first_order": r(ux), "gradient_z_b_a": r(g), "u_x_monte_carlo_full_size": r(sd, 4),
         "first_order_relative_gap_full_size": r((sd - ux) / ux, 2)},
        "first-order propagation with cov(a, b)",
        f"MC 1e6 with all uncertainties scaled by 0.1: sd {r(sd_s, 6)} vs {r(ux * sc, 6)} (within 0.2 %); at full size "
        f"MC gives {r(sd, 5)}, i.e. first order is low by about 1 %", bool(ok), "analytic",
        note="Use the full-size gap as a test that the library reports nonlinearity rather than hiding it.")

    # Fieller: slope near zero gives an unbounded set
    def fieller(num, den, v11, v22, v12, tq):
        A = den**2 - tq**2 * v22
        B = -2 * (num * den - tq**2 * v12)
        Cc = num**2 - tq**2 * v11
        disc = B * B - 4 * A * Cc
        if A > 0 and disc > 0:
            return "bounded", sorted([(-B - math.sqrt(disc)) / (2 * A), (-B + math.sqrt(disc)) / (2 * A)])
        if A < 0 and disc > 0:
            return "two_rays", sorted([(-B - math.sqrt(disc)) / (2 * A), (-B + math.sqrt(disc)) / (2 * A)])
        if A < 0 and disc <= 0:
            return "whole_line", None
        if A == 0:
            # linear inequality B x + C <= 0 with B != 0: a single ray through the root
            return "single_ray", [-Cc / B]
        return "degenerate", None

    tq = stats.norm.ppf(0.975)
    k1 = fieller(6.0, 2.0, 0.05**2 + 0.0064, 0.01, 0.004, tq)
    k2 = fieller(6.0, 0.15, 0.25, 0.01, 0.0, tq)
    k3 = fieller(0.1, 0.05, 0.25, 0.01, 0.0, tq)
    k4 = fieller(6.0, 2.0, 0.25, (2.0 / tq) ** 2, 0.0, tq)
    # the point estimate num/den always belongs to the set for a valid covariance
    rng_f = np.random.default_rng(7)
    never_empty = True
    for _ in range(2000):
        num_, den_ = rng_f.normal(0, 2, 2)
        L_ = rng_f.normal(size=(2, 2))
        V_ = L_ @ L_.T
        x0 = num_ / den_
        never_empty &= (num_ - x0 * den_) ** 2 <= tq**2 * (V_[0, 0] - 2 * x0 * V_[0, 1] + x0**2 * V_[1, 1]) + 1e-9
    ok = k1[0] == "bounded" and k2[0] == "two_rays" and k3[0] == "whole_line" and k4[0] == "single_ray" and never_empty
    add("FX-05-FIELLER", "05", "Fieller sets for a ratio: bounded, two rays, whole line",
        {"z_quantile": r(tq), "cases": [[6.0, 2.0, 0.0089, 0.01, 0.004], [6.0, 0.15, 0.25, 0.01, 0.0], [0.1, 0.05, 0.25, 0.01, 0.0]]},
        {"case1": [k1[0], r(k1[1])], "case2": [k2[0], r(k2[1])], "case3": [k3[0], None], "case4": [k4[0], r(k4[1])]},
        "quadratic inequality (num - x den)^2 <= t^2 (v11 - 2 x v12 + x^2 v22)",
        "leading coefficient A = den^2 - t^2 v22: A > 0 bounded, A = 0 single ray, A < 0 two rays or whole line; "
        "the point estimate satisfies the inequality in 2000 random valid cases, so the set is never empty",
        bool(ok), "analytic",
        note="case1 inputs: num = z - b with u_z^2 + var(b), den = a; covariance sign follows num = z - b.")

    # detection capability, known variance
    s0, slope, al, be = 1.0, 2.0, 0.05, 0.05
    yC = stats.norm.ppf(1 - al) * s0
    xD = (stats.norm.ppf(1 - al) + stats.norm.ppf(1 - be)) * s0 / slope
    n = 2_000_000
    fp = np.mean(RNG.normal(0, s0, n) > yC)
    det = np.mean(RNG.normal(slope * xD, s0, n) > yC)
    se = math.sqrt(0.05 * 0.95 / n)
    ok = abs(fp - 0.05) < 4 * se and abs(det - 0.95) < 4 * se
    add("FX-05-LOD-NORMAL", "05", "Critical value and minimum detectable value, known blank SD",
        {"s0": s0, "slope": slope, "alpha": al, "beta": be},
        {"y_C": r(yC), "x_D": r(xD), "net_x_C": r(yC / slope)},
        "Currie decision level and detection limit, known variance",
        f"simulation n={n}: false-positive {r(fp, 5)}, detection {r(det, 5)}", bool(ok), "analytic")

    # Poisson critical count
    mb, al = 10.0, 0.05
    c = int(stats.poisson.ppf(1 - al, mb))
    while stats.poisson.sf(c, mb) > al:
        c += 1
    while c > 0 and stats.poisson.sf(c - 1, mb) <= al:
        c -= 1
    actual = stats.poisson.sf(c, mb)
    normal_c = mb + stats.norm.ppf(1 - al) * math.sqrt(mb)
    actual_normal = stats.poisson.sf(math.floor(normal_c), mb)
    enum = sum(math.exp(-mb) * mb**k / math.factorial(k) for k in range(c + 1))
    # second case where the normal rule is anti-conservative
    mb2 = 4.0
    c2 = next(cc for cc in range(100) if stats.poisson.sf(cc, mb2) <= al)
    n2 = mb2 + stats.norm.ppf(1 - al) * math.sqrt(mb2)
    ok = abs((1 - enum) - actual) < 1e-12 and actual <= al and stats.poisson.sf(math.floor(n2), mb2) > al
    add("FX-05-LOD-POISSON", "05", "Exact Poisson critical count for a known background mean",
        {"background_mean": mb, "alpha": al, "decision": "detect if N > c"},
        {"c": c, "actual_false_positive": r(actual), "normal_approx_threshold": r(normal_c),
         "actual_false_positive_of_normal_rule": r(actual_normal),
         "case_mean_4_c": c2, "case_mean_4_actual_false_positive": r(stats.poisson.sf(c2, mb2)),
         "case_mean_4_normal_threshold": r(n2),
         "case_mean_4_normal_rule_false_positive": r(stats.poisson.sf(math.floor(n2), mb2))},
        "smallest c with P(N > c | background) <= alpha",
        "direct summation of the Poisson pmf; at background mean 4 the normal rule exceeds alpha", bool(ok), "analytic")


def fx05_gum5_ex9():
    """JCGM GUM-5:2026 Example 9 (read): torque sensor, zero-intercept line, OLS/WLS with LPU versus Bayes."""
    x = np.array([0.101, 0.201, 0.305, 0.501, 1.001, 3.000, 4.001, 5.007])
    y = np.array([0.0950, 0.1966, 0.3016, 0.4983, 1.0083, 3.0266, 4.0466, 5.0666])
    sd = np.array([0.0055, 0.0052, 0.0041, 0.0041, 0.0098, 0.0082, 0.0121, 0.0379])
    n = np.array([6, 6, 6, 6, 6, 6, 6, 3])
    uy = sd / np.sqrt(n)
    nu = n - 1

    def lpu(nW):
        b = np.sum(nW * x * y) / np.sum(nW * x**2)
        ui = nW * x * uy / np.sum(nW * x**2)            # contributions (9.8)
        u = math.sqrt(np.sum(ui**2))
        nueff = u**4 / np.sum(ui**4 / nu)
        k = stats.t.ppf(0.975, nueff)
        return b, u, nueff, (b - k * u, b + k * u)

    ols = lpu(n * 1.0)                                   # W_i = 1
    wls = lpu(1 / uy**2)                                 # n_i W_i = 1/u^2

    grid = np.linspace(0.995, 1.025, 300_001)

    def posterior(prior_sd, a):
        b_ = 2 * sd**2 if a > 0 else np.zeros_like(sd)
        logp = stats.norm.logpdf(grid, 1.0, prior_sd)
        for i in range(len(x)):
            dfi = nu[i] + 2 * a
            scale = math.sqrt(((nu[i]) * sd[i] ** 2 + 2 * b_[i]) / (n[i] * x[i] ** 2 * dfi))
            logp = logp + stats.t.logpdf(grid, dfi, loc=y[i] / x[i], scale=scale)
        w = np.exp(logp - logp.max())
        w /= np.trapezoid(w, grid)
        mean = np.trapezoid(grid * w, grid)
        sdv = math.sqrt(np.trapezoid((grid - mean) ** 2 * w, grid))
        cdf = np.cumsum(w) * (grid[1] - grid[0])
        lo, hi = np.interp(0.025, cdf, grid), np.interp(0.975, cdf, grid)
        return mean, sdv, (lo, hi)

    ni = posterior(100.0, 0)
    inf = posterior(0.1, 3)
    pub = {"OLS": (1.0107, 0.0015, 1.0055, 1.0158), "WLS": (1.0085, 0.0008, 1.0069, 1.0101),
           "NI": (1.0092, 0.0011, 1.0070, 1.0112), "Inf": (1.0091, 0.0009, 1.0073, 1.0108)}
    got = {"OLS": (ols[0], ols[1], *ols[3]), "WLS": (wls[0], wls[1], *wls[3]), "NI": (ni[0], ni[1], *ni[2]),
           "Inf": (inf[0], inf[1], *inf[2])}
    tol = 1.5e-4
    match = {k: all(abs(g_ - p_) <= tol for g_, p_ in zip(got[k], pub[k])) for k in pub}
    k14 = stats.t.ppf(0.975, 14)
    wls_nu14 = (wls[0] - k14 * wls[1], wls[0] + k14 * wls[1])
    ok = (all(match.values()) and round(ols[2], 1) == 2.7 and 13.0 < wls[2] < 13.5
          and round(wls[3][0], 4) == 1.0068 and round(wls_nu14[0], 4) == 1.0069 and round(wls_nu14[1], 4) == 1.0101)
    add("FX-05-GUM5-EX9", "05", "GUM-5 Example 9: torque sensor calibration, OLS and WLS with LPU versus Bayesian posteriors",
        {"x_Nm": x.tolist(), "ybar_Nm": y.tolist(), "s_Nm": sd.tolist(), "n": n.tolist(), "model": "Y = beta x",
         "informative_prior": {"beta": [1, 0.1], "a_i": 3, "b_i": "2 s_i^2"}, "vague_prior_sd": 100},
        {"OLS": {"beta": r(ols[0], 6), "u": r(ols[1], 4), "nu_eff": r(ols[2], 3), "interval": r(ols[3], 6)},
         "WLS": {"beta": r(wls[0], 6), "u": r(wls[1], 4), "nu_eff": r(wls[2], 3), "interval": r(wls[3], 6),
                 "interval_with_nu_14": r(wls_nu14, 6)},
         "NI_Bayes": {"mean": r(ni[0], 6), "sd": r(ni[1], 4), "interval": r(ni[2], 6)},
         "Inf_Bayes": {"mean": r(inf[0], 6), "sd": r(inf[1], 4), "interval": r(inf[2], 6)},
         "match_to_1.5e-4": match},
        "GUM-5 (9.7)-(9.9) for OLS and WLS; marginal posterior (9.17) as a product of scaled t densities, by quadrature",
        "GUM-5 Table 9.3 reproduced within 1.5e-4 for all four methods (estimate, u, interval) and the OLS nu_eff 2.7; the "
        "printed WLS nu_eff = 14 is NOT reproduced (13.3 from s_i, 13.2 from the rounded u(y_i) of Table 9.2)",
        bool(ok), "published_value_reproduced",
        note="Formula (9.9) gives nu_eff = 13.3, but the printed WLS interval [1.0069, 1.0101] was computed with nu = 14: "
             "with 13.3 the lower end rounds to 1.0068. Test the WLS endpoints with nu = 14 and nu_eff separately with "
             "13.3. The four answers "
             "differ by more than their stated uncertainties (OLS 1.0107 vs WLS 1.0085): the choice of "
             "estimator is part of the measurement model, which the library must record. GUM-5 itself warns that "
             "taking prior variance guesses from the observed data, as in this illustration, is not recommended practice.")


def fx05_gum5_ex1():
    """JCGM GUM-5:2026 Example 1 (read): pH by two-point and three-step linear interpolation."""
    def interp(x0, x1, y1, x2, y2):
        return y1 + (y2 - y1) / (x2 - x1) * (x0 - x1)

    EX, ES1, ES2 = -1.875, 6.15, -26.35
    p1_25, p2_25, p1_20, p2_20 = 6.8640, 7.4157, 6.8796, 7.4323
    u = {"EX": 0.0250, "ES1": 0.0289, "ES2": 0.0289, "pH": 0.0051}
    # 1.8: single temperature, formula (1.17)
    ph25 = interp(EX, ES1, p1_25, ES2, p2_25)
    b = (p2_25 - p1_25) / (ES2 - ES1)
    q = (EX - ES1) / (ES2 - ES1)
    u2 = (b**2 * (1 - q) ** 2 * u["ES1"] ** 2 + (1 - q) ** 2 * u["pH"] ** 2 + b**2 * q**2 * u["ES2"] ** 2
          + q**2 * u["pH"] ** 2 + b**2 * u["EX"] ** 2)
    u18 = math.sqrt(u2)
    # 1.9: three-step interpolation at TX = 23.7 between 25 and 20 degC
    TX, uT = 23.7, 0.0058
    ph20 = interp(EX, ES1, p1_20, ES2, p2_20)
    phX = interp(TX, 25.0, ph25, 20.0, ph20)
    s1_237 = interp(TX, 25.0, p1_25, 20.0, p1_20)

    def model(v):
        a25 = interp(v[1], v[2], v[4], v[3], v[5])
        a20 = interp(v[1], v[2], v[6], v[3], v[7])
        return interp(v[0], 25.0, a25, 20.0, a20)

    x = np.array([TX, EX, ES1, ES2, p1_25, p2_25, p1_20, p2_20])
    ux = np.array([uT, 0.025, 0.029, 0.029, 0.0051, 0.0051, 0.0051, 0.0051])
    grad = []
    for i in range(8):
        h = 1e-6 * max(1.0, abs(x[i]))
        xp, xm = x.copy(), x.copy()
        xp[i] += h
        xm[i] -= h
        grad.append((model(xp) - model(xm)) / (2 * h))
    u19 = math.sqrt(np.sum((np.array(grad) * ux) ** 2))
    Cc = np.diag(ux**2)
    for i_, j_ in ((4, 6), (5, 7)):          # same certified solution at 25 and 20 degC fully correlated
        Cc[i_, j_] = Cc[j_, i_] = 0.0051**2
    u19_corr = math.sqrt(np.array(grad) @ Cc @ np.array(grad))
    gvec = np.array(grad)

    def u_common(rr):
        C_ = np.diag(ux**2)
        for i_ in range(4, 8):
            for j_ in range(4, 8):
                if i_ != j_:
                    C_[i_, j_] = rr * 0.0051**2
        return math.sqrt(gvec @ C_ @ gvec)

    r_band = [rr for rr in np.linspace(0, 1, 1001) if round(u_common(rr), 4) == 0.0041]
    u_all_four = u_common(1.0)
    ux_noph, ux_noE = ux.copy(), ux.copy()
    ux_noph[4:] = 0
    ux_noE[1:4] = 0
    u_zero_ph = math.sqrt(np.sum((gvec * ux_noph) ** 2))
    u_zero_E = math.sqrt(np.sum((gvec * ux_noE) ** 2))
    u18_zero_E = math.sqrt((1 - q) ** 2 + q**2) * u["pH"]        # 1.8 data, potentials exact
    gen = np.random.default_rng(1)
    V = x[None, :] + ux[None, :] * gen.standard_normal((1_000_000, 8))
    a25 = V[:, 4] + (V[:, 5] - V[:, 4]) / (V[:, 3] - V[:, 2]) * (V[:, 1] - V[:, 2])
    a20 = V[:, 6] + (V[:, 7] - V[:, 6]) / (V[:, 3] - V[:, 2]) * (V[:, 1] - V[:, 2])
    mc = a25 + (a20 - a25) / (20.0 - 25.0) * (V[:, 0] - 25.0)
    res_u_if_volts_mV = 0.5 / math.sqrt(3)       # 0.0005 V / sqrt(3) expressed in mV
    ok = (round(ph25, 4) == 7.0002 and round(u18, 4) == 0.0041 and round(ph20, 4) == 7.0161 and round(phX, 4) == 7.0043
          and round(s1_237, 4) == 6.8681 and round(u19_corr, 4) == 0.0041 and round(mc.mean(), 4) == round(phX, 4)
          and abs(mc.std() - u19) < 2e-5 and abs(u19 - 0.0032) < 5e-5)
    add("FX-05-GUM5-EX1", "05", "GUM-5 Example 1: pH by bracketing two-point calibration and three-step interpolation",
        {"E_X_mV": EX, "E_S1_mV": ES1, "E_S2_mV": ES2, "pH_S1_25": p1_25, "pH_S2_25": p2_25, "pH_S1_20": p1_20,
         "pH_S2_20": p2_20, "T_X_degC": TX, "u_T": uT, "u_E_mV": [0.025, 0.029], "u_pH": 0.0051, "repeats": 4},
        {"pH_X_25": r(ph25, 6), "u_pH_X_25": r(u18, 4), "slope_b_per_mV": r(b, 6), "q": r(q, 6),
         "pH_X_20": r(ph20, 6), "pH_S1_at_23.7": r(s1_237, 6), "pH_X_23.7": r(phX, 6),
         "u_pH_X_23.7_independent": r(u19, 4), "u_pH_X_23.7_certificate_values_correlated": r(u19_corr, 4),
         "common_correlation_range_giving_0.0041": [r(min(r_band), 3), r(max(r_band), 3)],
         "u_all_four_certificate_values_fully_correlated": r(u_all_four, 4),
         "u_1.9_with_pH_standard_uncertainties_zero": r(u_zero_ph, 4), "u_1.9_with_potential_uncertainties_zero": r(u_zero_E, 4),
         "u_1.8_with_potential_uncertainties_zero": r(u18_zero_E, 4),
         "mc_mean": r(mc.mean(), 6), "mc_sd": r(mc.std(), 4), "resolution_u_mV_if_display_in_volts": r(res_u_if_volts_mV, 3)},
        "GUM-5 (1.3), (1.6) and (1.17); three-step interpolation of 1.6 by LPU and by Monte Carlo",
        "printed values reproduced: 7.0002 and u = 0.0041 (1.8); 7.0161 and 7.0043 (1.9); 6.8681 (1.10.1.1). The printed "
        "u = 0.0041 of 1.9 does not follow from the independence stated in 1.7.1 (LPU and Monte Carlo give 0.0032); it is "
        "matched by several correlation readings (each solution fully correlated across temperature, or one common "
        "correlation of about 0.4), while full correlation of all four certificate values gives 0.0051",
        bool(ok), "published_value_reproduced",
        note="Four printed statements are inconsistent: (1) u(pH_X) = 0.0041 in 1.9 does not follow from the "
             "independence assumed in 1.7.1 and the Monte Carlo agreement claimed in 1.10.1.2 (both give 0.0032); "
             "(2) 1.10.2.2 says zeroing the pH-standard uncertainties in the 1.9 example gives 0.0040; computation gives "
             "0.0006 on the 1.9 model, and 0.0040 appears only when the potential uncertainties are zeroed on the 1.8 data "
             "(0.00404), so its advice to repeat potential readings rests on swapped inputs; together with (3) these "
             "suggest the 1.9 results were carried over from 1.8; "
             "(3) the closing sentence of 1.9 gives pH_X = 7.0109, while the "
             "interpolation steps printed just before it give 7.0043, which is what the model produces; (4) 1.10.2 "
             "computes a resolution uncertainty 0.000 29 V for a display in volts and calls it one hundredth of the "
             "potential uncertainties, but 0.29 mV is about ten times the 0.025-0.029 mV potential uncertainties; the "
             "statement holds only if the display resolution is in mV.")


def fx05_gum5_ex13():
    """JCGM GUM-5:2026 Example 13 (read): resistance thermometer, implicit univariate and multivariate models."""
    R0, A, B, RS = 99.99610, 0.0039096, -6.0e-7, 99.99947
    u4 = np.array([0.00050, 0.0000027, 1.1e-7, 0.00010])
    corr4 = np.eye(4)
    corr4[0, 1] = corr4[1, 0] = -0.155
    corr4[0, 2] = corr4[2, 0] = 0.092
    corr4[1, 2] = corr4[2, 1] = -0.959
    W = np.array([1.0000053, 1.0150054, 1.0300055, 1.0450056, 1.0600056, 1.0780057, 1.0900058, 1.1050059, 1.1200060, 1.0780057])
    uW = 0.0000050
    m = W.size

    def solve_t(w):  # Newton on the implicit model (13.5)
        t = (w * RS / R0 - 1) / A
        for _ in range(50):
            h = (1 + A * t + B * t * t) * R0 - w * RS
            t -= h / ((A + 2 * B * t) * R0)
        return t

    t = np.array([solve_t(w) for w in W])
    Ux = np.zeros((4 + m, 4 + m))
    Ux[:4, :4] = np.outer(u4, u4) * corr4
    Ux[4:, 4:] = np.eye(m) * uW**2
    Cy = np.diag((A + 2 * B * t) * R0)
    Cx = np.zeros((m, 4 + m))
    Cx[:, 0] = 1 + A * t + B * t**2
    Cx[:, 1] = R0 * t
    Cx[:, 2] = R0 * t**2
    Cx[:, 3] = -W
    Cx[:, 4:] = -RS * np.eye(m)
    J = -np.linalg.solve(Cy, Cx)          # dt/dX
    Uy = J @ Ux @ J.T
    uy = np.sqrt(np.diag(Uy))
    Ry = Uy / np.outer(uy, uy)
    # independent route: explicit quadratic root and central differences
    def t_explicit(x):
        r0, a, b, rs = x[:4]
        w = x[4:]
        c = 1 - w * rs / r0
        # conjugate form of (-a + sqrt(a^2 - 4bc)) / (2b): avoids the cancellation GUM-5 13.2.5 warns about
        return 2 * c / (-a - np.sqrt(a * a - 4 * b * c))
    x0 = np.concatenate([[R0, A, B, RS], W])
    Jfd = np.zeros_like(J)
    for i in range(4 + m):
        hstep = 1e-6 * max(abs(x0[i]), 1e-9)
        xp, xm = x0.copy(), x0.copy()
        xp[i] += hstep
        xm[i] -= hstep
        Jfd[:, i] = (t_explicit(xp) - t_explicit(xm)) / (2 * hstep)
    Uy_fd = Jfd @ Ux @ Jfd.T
    pub_t = [0.0100, 3.8491, 7.6928, 11.5410, 15.3938, 20.0232, 23.1131, 26.9797, 30.8509, 20.0232]
    pub_u = [0.0018, 0.0027, 0.0040, 0.0046, 0.0047, 0.0045, 0.0046, 0.0060, 0.0089, 0.0045]
    upper = [[0.252, 0.127, 0.079, 0.059, 0.054, 0.056, 0.054, 0.050, 0.054],
             [0.815, 0.800, 0.755, 0.580, 0.312, -0.092, -0.358, 0.580],
             [0.902, 0.868, 0.691, 0.400, -0.057, -0.365, 0.691],
             [0.909, 0.766, 0.495, 0.040, -0.281, 0.766],
             [0.847, 0.629, 0.208, -0.115, 0.847],
             [0.841, 0.549, 0.264, 0.918],
             [0.812, 0.613, 0.841],
             [0.909, 0.549],
             [0.264]]
    pub_r = {(i, i + 1 + k): v for i, row in enumerate(upper) for k, v in enumerate(row)}
    ok = (all(round(a_, 4) == b_ for a_, b_ in zip(t, pub_t)) and all(round(a_, 4) == b_ for a_, b_ in zip(uy, pub_u))
          and all(abs(round(Ry[i, j], 3) - v) <= 1e-3 + 1e-12 for (i, j), v in pub_r.items())
          and np.allclose(Uy, Uy_fd, rtol=1e-5, atol=1e-14))
    # JCGM 102 9.5.2 (read): the same thermometer, one temperature from r = 1.0780057 with u(r) = 5.0e-6
    r1, ur1, uRS = 1.0780057, 5.0e-6, 0.00010
    th1 = optimize.brentq(lambda x: (1 + A * x + B * x * x) * R0 - r1 * RS, 0, 40)
    cy1 = (A + 2 * B * th1) * R0
    cx1 = np.array([1 + A * th1 + B * th1**2, R0 * th1, R0 * th1**2, -r1, -RS])
    ux1 = np.array([0.00050, 0.0000027, 1.1e-7, uRS, ur1])
    Cc = np.array([[1, -0.155, 0.092, 0, 0], [-0.155, 1, -0.959, 0, 0], [0.092, -0.959, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1.0]])
    Ux1 = Cc * np.outer(ux1, ux1)
    u_th1 = math.sqrt(float(cx1 @ Ux1 @ cx1)) / abs(cy1)
    cx_typo = cx1.copy()
    cx_typo[2] = 4.01
    u_th1_typo = math.sqrt(float(cx_typo @ Ux1 @ cx_typo)) / abs(cy1)
    ok = (ok and round(th1, 4) == 20.0232 and round(cy1, 3) == 0.389 and round(u_th1, 4) == 0.0045
          and round(cx1[2] / 1e4, 2) == 4.01 and round(u_th1_typo, 4) != 0.0045)
    add("FX-05-GUM5-EX13", "05", "GUM-5 Example 13: platinum resistance thermometer, implicit model, ten correlated temperatures",
        {"R0_ohm": [R0, 0.00050], "A_per_degC": [A, 0.0000027], "B_per_degC2": [B, 1.1e-7], "RS_ohm": [RS, 0.00010],
         "corr_R0_A_B": [[1, -0.155, 0.092], [-0.155, 1, -0.959], [0.092, -0.959, 1]], "W": W.tolist(), "u_W": uW},
        {"t_degC": r(t, 6), "u_t_degC": r(uy, 4), "corr_t6_t10": r(Ry[5, 9], 4), "corr_t2_t9": r(Ry[1, 8], 4),
         "corr_matrix": r(Ry, 4), "sensitivity_Cy_single": r(Cy[5, 5], 4),
         "JCGM102_single": {"theta": r(th1, 7), "c_y": r(cy1, 4), "C_x": r(list(cx1), 4), "u_theta": r(u_th1, 4),
                            "u_theta_if_C_x3_were_4.01": r(u_th1_typo, 4)}},
        "implicit LPU of JCGM 102 (C_y U_y C_y^T = C_x U_x C_x^T) with Newton solution of (13.5)",
        "GUM-5 Tables 13.4 and 13.5 reproduced: all ten temperatures and standard uncertainties to four decimals and "
        "all 45 printed correlation coefficients to three decimals; the covariance agrees with central differences of "
        "the explicit quadratic root in its cancellation-free conjugate form; the single-temperature case of GUM-5 13.2, "
        "first published as JCGM 102 9.5.2, reproduced: theta = 20.0232 C, c_y = 0.389, u = 0.0045 C", bool(ok), "published_value_reproduced",
        note="t6 and t10 come from identical ratios with independent errors, yet their estimates correlate at 0.918 "
             "through the shared calibration coefficients: the shared-source rule of 02 B in an official example. "
             "Correlations change sign across the range because A and B are correlated at -0.959. JCGM 102 9.5.2.6 prints the "
             "third sensitivity coefficient as 4.01 ohm C^2; R0 theta^2 is 4.01e4, GUM-5 13.2.7 (which republishes the same "
             "example) prints 4.009e4, and only that value gives the printed u = 0.0045 C (4.01 would give 0.0138 C).")


def fx05_gum_h3():
    """JCGM 100:2008 H.3 (read): least-squares calibration of a thermometer and a predicted correction."""
    t = np.array([21.521, 22.012, 22.512, 23.003, 23.507, 23.999, 24.513, 25.002, 25.503, 26.010, 26.511])
    b = np.array([-0.171, -0.169, -0.166, -0.159, -0.164, -0.165, -0.156, -0.157, -0.159, -0.161, -0.160])
    t0 = 20.0
    th = t - t0
    n = t.size
    D = n * np.sum(th**2) - np.sum(th) ** 2
    y1 = (np.sum(b) * np.sum(th**2) - np.sum(b * th) * np.sum(th)) / D
    y2 = (n * np.sum(b * th) - np.sum(b) * np.sum(th)) / D
    res = b - (y1 + y2 * th)
    s2 = np.sum(res**2) / (n - 2)
    sy1, sy2 = math.sqrt(s2 * np.sum(th**2) / D), math.sqrt(s2 * n / D)
    r12 = -np.sum(th) / math.sqrt(n * np.sum(th**2))
    # independent route: QR least squares with the covariance s^2 (X^T X)^-1
    Xd = np.column_stack([np.ones(n), th])
    beta, *_ = np.linalg.lstsq(Xd, b, rcond=None)
    cov = s2 * np.linalg.inv(Xd.T @ Xd)
    tmin = t0 - sy1 * r12 / sy2
    b30 = y1 + y2 * (30 - t0)
    u30 = math.sqrt(sy1**2 + (30 - t0) ** 2 * sy2**2 + 2 * (30 - t0) * sy1 * sy2 * r12)
    pred_pub = [-0.1679, -0.1668, -0.1657, -0.1646, -0.1635, -0.1625, -0.1614, -0.1603, -0.1592, -0.1581, -0.1570]
    pred = y1 + y2 * th
    ok = (round(y1, 4) == -0.1712 and round(sy1, 4) == 0.0029 and round(y2, 5) == 0.00218 and round(sy2, 5) == 0.00067
          and round(r12, 3) == -0.930 and round(math.sqrt(s2), 4) == 0.0035 and round(tmin, 4) == 24.0085
          and round(b30, 4) == -0.1494 and round(u30, 4) == 0.0041 and round(u30**2 * 1e6, 1) == 17.1
          and np.allclose(beta, [y1, y2], atol=1e-13) and abs(cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]) - r12) < 1e-12
          and all(abs(a - c) <= 0.6e-4 for a, c in zip(pred, pred_pub)))
    add("FX-05-GUM-H3", "05", "GUM H.3: thermometer calibration by least squares and a correction predicted outside the range",
        {"t_degC": t.tolist(), "b_degC": b.tolist(), "t0": t0, "readings": n, "prediction_temperature": 30},
        {"y1": r(y1, 6), "u_y1": r(sy1, 4), "y2": r(y2, 6), "u_y2": r(sy2, 4), "r_y1_y2": r(r12, 4), "s": r(math.sqrt(s2), 4),
         "t_min": r(tmin, 6), "b_at_30": r(b30, 6), "u_b_at_30": r(u30, 4), "dof": n - 2, "predicted": r(pred, 5)},
        "GUM (H.13a)-(H.13g) and (H.15)",
        "JCGM 100 H.3.3-H.3.4 and Table H.6 reproduced: y1 = -0.1712 (0.0029), y2 = 0.00218 (0.00067), r = -0.930, "
        "s = 0.0035, t_min = 24.0085 degC, b(30 degC) = -0.1494 with u = 0.0041 (variance 17.1e-6); QR least squares "
        "gives the same coefficients and correlation", bool(ok), "published_value_reproduced",
        note="The prediction at 30 degC lies outside the calibrated 21-27 degC range: the library must flag extrapolation "
             "while still returning the value and its uncertainty, as the GUM does. Centring at t_bar = 24.0085 degC "
             "removes the coefficient correlation (H.3.5).")


# ---------------------------------------------------------------- 06
def anova_two_way(Y):
    """Y[p, o, r]: crossed random part x operator with replicates."""
    p, o, rr = Y.shape
    gm = Y.mean()
    mp, mo, mpo = Y.mean((1, 2)), Y.mean((0, 2)), Y.mean(2)
    SSP = o * rr * np.sum((mp - gm) ** 2)
    SSO = p * rr * np.sum((mo - gm) ** 2)
    SSPO = rr * np.sum((mpo - mp[:, None] - mo[None, :] + gm) ** 2)
    SSE = np.sum((Y - mpo[:, :, None]) ** 2)
    df = {"P": p - 1, "O": o - 1, "PO": (p - 1) * (o - 1), "E": p * o * (rr - 1)}
    MS = {"P": SSP / df["P"], "O": SSO / df["O"], "PO": SSPO / df["PO"], "E": SSE / df["E"]}
    comp = {
        "repeatability": MS["E"],
        "interaction": (MS["PO"] - MS["E"]) / rr,
        "operator": (MS["O"] - MS["PO"]) / (p * rr),
        "part": (MS["P"] - MS["PO"]) / (o * rr),
    }
    return {"SS": {"P": SSP, "O": SSO, "PO": SSPO, "E": SSE}, "df": df, "MS": MS, "components": comp}


def projection_ss(Y):
    """Independent route: sums of squares from orthogonal projections of the design matrix."""
    p, o, rr = Y.shape
    yv = Y.reshape(-1)
    idx = np.array(list(itertools.product(range(p), range(o), range(rr))))
    one = np.ones((yv.size, 1))
    Pm = np.eye(p)[idx[:, 0]]
    Om = np.eye(o)[idx[:, 1]]
    POm = np.eye(p * o)[idx[:, 0] * o + idx[:, 1]]

    def proj(X):
        U, sv, _ = np.linalg.svd(X, full_matrices=False)
        U = U[:, sv > 1e-10 * sv.max()]
        return U @ U.T

    H0, HP, HPO_add = proj(one), proj(np.hstack([one, Pm])), proj(np.hstack([one, Pm, Om]))
    HFull = proj(POm)
    return {
        "P": yv @ (HP - H0) @ yv,
        "O": yv @ (HPO_add - HP) @ yv,
        "PO": yv @ (HFull - HPO_add) @ yv,
        "E": yv @ (np.eye(yv.size) - HFull) @ yv,
    }


def fx06():
    # deterministic gauge study: 5 parts x 3 operators x 2 replicates
    Y = np.array([
        [[10.1, 10.3], [10.4, 10.2], [10.0, 10.1]],
        [[12.2, 12.0], [12.5, 12.6], [12.1, 12.2]],
        [[9.4, 9.6], [9.9, 9.8], [9.5, 9.3]],
        [[11.0, 11.2], [11.4, 11.3], [10.9, 11.1]],
        [[13.1, 12.9], [13.4, 13.3], [13.0, 13.2]],
    ])
    res = anova_two_way(Y)
    ss2 = projection_ss(Y)
    ok = all(abs(res["SS"][k] - ss2[k]) < 1e-9 for k in ss2)
    comp = res["components"]
    grr = comp["repeatability"] + max(comp["interaction"], 0) + comp["operator"]
    total = grr + comp["part"]
    add("FX-06-GRR-BALANCED", "06", "Crossed gauge R&R: ANOVA table and method-of-moments components",
        {"Y_part_operator_replicate": Y.tolist(), "parts": 5, "operators": 3, "replicates": 2},
        {"SS": {k: r(v) for k, v in res["SS"].items()}, "df": res["df"], "MS": {k: r(v) for k, v in res["MS"].items()},
         "components_unconstrained": {k: r(v) for k, v in comp.items()},
         "grr_variance_interaction_truncated_at_0": r(grr), "pct_contribution_grr": r(100 * grr / total),
         "pct_study_variation_grr": r(100 * math.sqrt(grr / total)),
         "ndc_1.41_convention": r(1.41 * math.sqrt(comp["part"] / grr))},
        "balanced two-way random-effects EMS estimators",
        "sums of squares recomputed from orthogonal projection matrices of the design", bool(ok), "independent_numeric",
        note="The interaction component is negative here on purpose; report it raw and state the truncation. "
             "ndc uses the 1.41 multiplier convention of the AIAG manual (R181, to be read).")

    # Shrout & Fleiss (1979) Table 2 data: 6 targets x 4 judges
    X = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], float)
    n, k = X.shape
    gm = X.mean()
    SSR = k * np.sum((X.mean(1) - gm) ** 2)
    SSC = n * np.sum((X.mean(0) - gm) ** 2)
    SST = np.sum((X - gm) ** 2)
    SSE = SST - SSR - SSC
    BMS, JMS = SSR / (n - 1), SSC / (k - 1)
    EMS = SSE / ((n - 1) * (k - 1))
    WMS = (SSC + SSE) / (n * (k - 1))
    icc = {
        "ICC(1,1)": (BMS - WMS) / (BMS + (k - 1) * WMS),
        "ICC(2,1)": (BMS - EMS) / (BMS + (k - 1) * EMS + k * (JMS - EMS) / n),
        "ICC(3,1)": (BMS - EMS) / (BMS + (k - 1) * EMS),
        "ICC(1,k)": (BMS - WMS) / BMS,
        "ICC(2,k)": (BMS - EMS) / (BMS + (JMS - EMS) / n),
        "ICC(3,k)": (BMS - EMS) / BMS,
    }
    published = {"ICC(1,1)": 0.17, "ICC(2,1)": 0.29, "ICC(3,1)": 0.71, "ICC(1,k)": 0.44, "ICC(2,k)": 0.62, "ICC(3,k)": 0.91}
    ok_pub = all(abs(round(icc[key], 2) - published[key]) < 1e-9 for key in published)
    # Cronbach alpha with judges as items equals ICC(3,k)
    item_var = X.var(0, ddof=1).sum()
    tot_var = X.sum(1).var(ddof=1)
    alpha = k / (k - 1) * (1 - item_var / tot_var)
    ok = ok_pub and abs(alpha - icc["ICC(3,k)"]) < 1e-12
    add("FX-06-ICC-SF1979", "06", "Shrout-Fleiss intraclass correlations on their 6 x 4 example",
        {"ratings_targets_by_judges": X.tolist(), "targets": 6, "judges": 4},
        {"BMS": r(BMS), "JMS": r(JMS), "EMS": r(EMS), "WMS": r(WMS), **{kk: r(v) for kk, v in icc.items()},
         "cronbach_alpha_judges_as_items": r(alpha)},
        "Shrout and Fleiss (1979) formulas from the two-way ANOVA mean squares",
        "two-decimal values match the values commonly quoted from R45 Table 4 (0.17, 0.29, 0.71, 0.44, 0.62, 0.91); "
        "Cronbach alpha equals ICC(3,k) exactly", bool(ok), "secondary_example",
        note="Published values were recalled, not read; the reproduction confirms internal consistency. "
             "Read R45 Tables 2 and 4 to upgrade to relevant_full_text_read.")

    # Cohen kappa, weighted kappa and the Fleiss-Cohen identity
    T = np.array([[20, 5, 1], [4, 15, 6], [1, 4, 19]], float)  # rater A rows, rater B cols, ordinal 3 categories
    N = T.sum()
    P = T / N
    pr, pc = P.sum(1), P.sum(0)
    po, pe = np.trace(P), pr @ pc
    kappa = (po - pe) / (1 - pe)
    cats = np.arange(3)
    Wl = 1 - np.abs(cats[:, None] - cats[None, :]) / 2
    Wq = 1 - (cats[:, None] - cats[None, :]) ** 2 / 4

    def wk(W):
        return (np.sum(W * P) - np.sum(W * np.outer(pr, pc))) / (1 - np.sum(W * np.outer(pr, pc)))

    kl, kq = wk(Wl), wk(Wq)
    # expand to paired scores and compute a consistency-type ICC with the Fleiss-Cohen form
    pairs = np.array([(i, j) for i in range(3) for j in range(3) for _ in range(int(T[i, j]))], float)
    a_, b_ = pairs[:, 0], pairs[:, 1]
    # Fleiss & Cohen (1973): quadratic weighted kappa equals ICC where rater means are fixed and
    # variances use divisor n; equivalent to Lin's CCC on the integer scores
    sxy = np.mean((a_ - a_.mean()) * (b_ - b_.mean()))
    ccc = 2 * sxy / (a_.var() + b_.var() + (a_.mean() - b_.mean()) ** 2)
    ok = abs(kq - ccc) < 1e-12
    add("FX-06-KAPPA", "06", "Cohen kappa, linear and quadratic weighted kappa on a 3 x 3 table",
        {"table_raterA_rows_raterB_cols": T.tolist(), "categories": 3},
        {"p_o": r(po), "p_e": r(pe), "kappa": r(kappa), "kappa_linear": r(kl), "kappa_quadratic": r(kq),
         "ccc_of_integer_scores": r(ccc)},
        "Cohen (1960, 1968) formulas",
        "quadratic weighted kappa equals the concordance correlation of the integer scores (divisor n), "
        "the population form of the Fleiss-Cohen (1973) identity", bool(ok), "independent_numeric",
        note="Verify in R81 which ICC form the identity uses before naming it in the docstring.")

    # Fleiss kappa: widely reproduced worked example (secondary source)
    F = np.array([[0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
                  [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7]], float)
    nr = F.sum(1)[0]
    pj = F.sum(0) / F.sum()
    Pi = (np.sum(F**2, 1) - nr) / (nr * (nr - 1))
    kf = (Pi.mean() - np.sum(pj**2)) / (1 - np.sum(pj**2))
    # independent route: pairwise agreement counted by explicit enumeration of rater pairs
    agree = 0
    total_pairs = 0
    for row in F.astype(int):
        labels = np.repeat(np.arange(5), row)
        for i, j in itertools.combinations(range(len(labels)), 2):
            agree += labels[i] == labels[j]
            total_pairs += 1
    ok = abs(agree / total_pairs - Pi.mean()) < 1e-12 and abs(round(kf, 3) - 0.210) < 1e-9
    add("FX-06-FLEISS", "06", "Fleiss kappa, 10 subjects x 14 raters x 5 categories",
        {"counts": F.tolist(), "subjects": 10, "raters": 14, "categories": 5},
        {"P_bar": r(Pi.mean()), "P_e": r(np.sum(pj**2)), "kappa": r(kf)},
        "Fleiss (1971) estimator", "mean pairwise agreement by explicit pair enumeration; kappa 0.210 as in the "
        "commonly reproduced worked example", bool(ok), "secondary_example",
        note="The table is a widely reproduced teaching example, not taken from R43; treat it as a regression fixture.")

    # Krippendorff alpha: canonical reliability-data example
    nan = np.nan
    D = np.array([
        [1, 2, 3, 3, 2, 1, 4, 1, 2, nan, nan, nan],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, nan, 3],
        [nan, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, nan],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, nan],
    ])

    def kalpha(data, metric):
        vals = np.unique(data[~np.isnan(data)])
        idx = {v: i for i, v in enumerate(vals)}
        o = np.zeros((len(vals), len(vals)))
        for u in range(data.shape[1]):
            col = data[:, u][~np.isnan(data[:, u])]
            m = len(col)
            if m < 2:
                continue
            for i, j in itertools.permutations(range(m), 2):
                o[idx[col[i]], idx[col[j]]] += 1 / (m - 1)
        nc = o.sum(1)
        ntot = nc.sum()

        def delta(c, k):
            vc, vk = vals[c], vals[k]
            if metric == "nominal":
                return 0.0 if c == k else 1.0
            if metric == "interval":
                return (vc - vk) ** 2
            if metric == "ratio":
                return ((vc - vk) / (vc + vk)) ** 2
            if metric == "ordinal":
                lo, hi = min(c, k), max(c, k)
                return (nc[lo:hi + 1].sum() - (nc[lo] + nc[hi]) / 2) ** 2
            raise ValueError(metric)

        L = len(vals)
        Do = sum(o[c, k] * delta(c, k) for c in range(L) for k in range(L))
        De = sum(nc[c] * nc[k] * delta(c, k) for c in range(L) for k in range(L)) / (ntot - 1)
        return 1 - Do / De

    alphas = {m: kalpha(D, m) for m in ("nominal", "ordinal", "interval", "ratio")}
    expected = {"nominal": 0.743, "ordinal": 0.815, "interval": 0.849, "ratio": 0.797}
    match = {m: abs(round(alphas[m], 3) - expected[m]) < 1e-9 for m in expected}
    add("FX-06-KRIPPENDORFF", "06", "Krippendorff alpha on the 4-observer, 12-unit example with missing values",
        {"reliability_data_observers_by_units": [[None if np.isnan(v) else v for v in row] for row in D], "observers": 4, "units": 12},
        {m: r(v) for m, v in alphas.items()},
        "coincidence-matrix computation (Krippendorff)",
        f"three-decimal match with the values recalled from Krippendorff's computing notes: {match}",
        all(match.values()), "secondary_example",
        note="Recalled values 0.743/0.815/0.849/0.797; read R44a or the computing note before citing the page.")

    # Lin CCC with a constant bias
    xa = np.array([10.0, 12.0, 9.5, 11.0, 13.0, 10.5])
    ya_same = xa.copy()
    ya_bias = xa + 1.0
    def ccc_f(u, v):
        return 2 * np.mean((u - u.mean()) * (v - v.mean())) / (u.var() + v.var() + (u.mean() - v.mean()) ** 2)
    pear = np.corrcoef(xa, ya_bias)[0, 1]
    c_bias = ccc_f(xa, ya_bias)
    expect_bias = 2 * xa.var() / (2 * xa.var() + 1.0)
    ok = abs(ccc_f(xa, ya_same) - 1) < 1e-15 and abs(pear - 1) < 1e-12 and abs(c_bias - expect_bias) < 1e-12
    add("FX-06-CCC-BIAS", "06", "Perfect correlation, constant bias: Pearson 1, concordance below 1",
        {"x": xa.tolist(), "y": "x + 1.0"},
        {"pearson": r(pear), "ccc": r(c_bias), "ccc_identical": 1.0, "bland_altman_mean_difference": 1.0,
         "bland_altman_sd_difference": 0.0},
        "Lin (1989) moment estimator with divisor n",
        "closed form 2 s_x^2 / (2 s_x^2 + bias^2)", bool(ok), "analytic")

    # proficiency testing scores and consensus
    xl = np.array([10.12, 10.31, 9.95, 10.48, 10.05, 10.62])
    ul = np.array([0.05, 0.08, 0.06, 0.10, 0.05, 0.09])
    w = 1 / ul**2
    mw = np.sum(w * xl) / w.sum()
    Q = np.sum(w * (xl - mw) ** 2)
    nlab = len(xl)
    tau2_dl = max(0.0, (Q - (nlab - 1)) / (w.sum() - np.sum(w**2) / w.sum()))

    def q_of(t2):
        ww = 1 / (ul**2 + t2)
        m = np.sum(ww * xl) / ww.sum()
        return np.sum(ww * (xl - m) ** 2) - (nlab - 1)

    tau2_pm = optimize.brentq(q_of, 0, 10) if q_of(0) > 0 else 0.0
    w_dl = 1 / (ul**2 + tau2_dl)
    mu_dl = np.sum(w_dl * xl) / w_dl.sum()
    w_pm = 1 / (ul**2 + tau2_pm)
    mu_pm = np.sum(w_pm * xl) / w_pm.sum()
    birge = math.sqrt(Q / (nlab - 1))
    # REML by direct maximisation (independent route to a third estimate)
    def neg_reml(t2):
        v = ul**2 + t2
        ww = 1 / v
        m = np.sum(ww * xl) / ww.sum()
        return 0.5 * (np.sum(np.log(v)) + math.log(ww.sum()) + np.sum(ww * (xl - m) ** 2))
    tau2_reml = optimize.minimize_scalar(neg_reml, bounds=(0, 5), method="bounded", options={"xatol": 1e-12}).x
    # independent checks: REML stationarity by central difference; DL from its algebraic definition with
    # the method-of-moments identity E[Q] = (n - 1) + tau^2 (S1 - S2/S1)
    h = 1e-7
    reml_grad = (neg_reml(tau2_reml + h) - neg_reml(tau2_reml - h)) / (2 * h)
    S1, S2 = w.sum(), np.sum(w**2)
    dl_alt = (Q - (nlab - 1)) / (S1 - S2 / S1)
    ok = (abs(q_of(tau2_pm)) < 1e-9 and tau2_dl > 0 and tau2_pm > 0 and abs(reml_grad) < 1e-5
          and abs(dl_alt - tau2_dl) < 1e-15)
    x_pt, u_pt, sigma_pt = 10.20, 0.04, 0.20
    xi, ui = 10.48, 0.10
    zsc = (xi - x_pt) / sigma_pt
    zeta = (xi - x_pt) / math.hypot(ui, u_pt)
    En = (xi - x_pt) / math.hypot(2 * ui, 2 * u_pt)
    add("FX-06-PT-CONSENSUS", "06", "Proficiency-testing scores and random-effects consensus values",
        {"x": xl.tolist(), "u": ul.tolist(), "laboratories": 6, "score_case": {"x": xi, "u_x": ui, "x_pt": x_pt, "u_pt": u_pt,
                                                          "sigma_pt": sigma_pt, "k": 2}},
        {"weighted_mean_tau0": r(mw), "Q": r(Q), "birge_ratio": r(birge), "tau2_DL": r(tau2_dl), "mu_DL": r(mu_dl),
         "tau2_PM": r(tau2_pm), "mu_PM": r(mu_pm), "tau2_REML": r(tau2_reml, 6),
         "z": r(zsc), "zeta": r(zeta), "E_n": r(En)},
        "DerSimonian-Laird moments; Paule-Mandel root of Q(tau^2) = n - 1; REML by 1-D maximisation",
        "Paule-Mandel root satisfies the generalized Q equation to 1e-9; the REML value is a stationary point of the "
        "restricted likelihood (central-difference gradient below 1e-5); DL equals its moment identity",
        bool(ok), "independent_numeric",
        note="Scores assume the assigned value is independent of the participant; with a consensus that includes the "
             "participant the denominators gain a covariance term (06 E).")

    # generalizability theory one-facet p x r
    sp, sr, spr = 0.50, 0.05, 0.20
    def g_coef(nr):
        return sp / (sp + spr / nr)
    def phi(nr):
        return sp / (sp + (sr + spr) / nr)
    nmin = next(nr for nr in range(1, 100) if g_coef(nr) >= 0.9)
    sb = lambda rho, m: m * rho / (1 + (m - 1) * rho)
    ok = abs(g_coef(4) - sb(g_coef(1), 4)) < 1e-12
    add("FX-06-GTHEORY", "06", "One-facet p x r D-study: generalizability and dependability",
        {"sigma2_p": sp, "sigma2_r": sr, "sigma2_pr_e": spr},
        {"E_rho2_n1": r(g_coef(1)), "E_rho2_n4": r(g_coef(4)), "Phi_n1": r(phi(1)), "Phi_n4": r(phi(4)),
         "min_raters_for_E_rho2_0.9": nmin},
        "relative and absolute error variances divided by n'_r",
        "E rho^2 over n raters follows the Spearman-Brown projection of the single-rater value", bool(ok), "analytic")


def fx06_nist_nested(root):
    """NIST/SEMATECH e-Handbook case study 2.6.1 (R11), resistivity probes; page mpc612.htm read."""
    import hashlib
    path = root / "data" / "external" / "nist" / "MPC61.DAT"
    lines = path.read_text(encoding="latin-1").splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith("-----")) + 1
    rows = np.array([[float(v) for v in ln.split()] for ln in lines[start:] if ln.strip()])
    run, wafer, probe, avg, sd = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 7], rows[:, 8]
    sel = probe == 2362
    J = 6
    # level 1: pooled repeatability from per-day standard deviations of J = 6 repetitions
    l1 = {}
    for rn in (1, 2):
        m = sel & (run == rn)
        l1[rn] = (math.sqrt(np.mean(sd[m] ** 2)), int(m.sum()) * (J - 1))
    l1p = math.sqrt(np.mean(sd[sel] ** 2))
    # level 2: standard deviation of the K = 6 day averages per wafer and run, pooled
    wafers = sorted(set(wafer[sel]))
    l2 = {}
    run_avg = {}
    for rn in (1, 2):
        sds = []
        for w in wafers:
            m = sel & (run == rn) & (wafer == w)
            sds.append(avg[m].std(ddof=1))
            run_avg[(w, rn)] = avg[m].mean()
        l2[rn] = math.sqrt(np.mean(np.square(sds)))
    l2p = math.sqrt((l2[1] ** 2 + l2[2] ** 2) / 2)
    # level 3: standard deviation of the two run averages per wafer, pooled over wafers
    l3 = math.sqrt(np.mean([((run_avg[(w, 1)] - run_avg[(w, 2)]) / math.sqrt(2)) ** 2 for w in wafers]))
    # probe bias of 2362 relative to the wafer mean over all probes, per run
    bias = {}
    for rn in (1, 2):
        for w in wafers:
            means = {pr: avg[(run == rn) & (wafer == w) & (probe == pr)].mean() for pr in sorted(set(probe))}
            bias[(int(w), rn)] = means[2362.0] - np.mean(list(means.values()))
    printed_l1 = {"run1": 0.0658, "run2": 0.0758, "pooled": 0.0710}
    pub_l2 = {(138, 1): 0.0359, (139, 1): 0.0472, (140, 1): 0.0273, (141, 1): 0.0232, (142, 1): 0.0274,
              (138, 2): 0.0453, (139, 2): 0.0215, (140, 2): 0.0276, (141, 2): 0.0537, (142, 2): 0.0370}
    pub_bias = {(138, 1): -0.0372, (138, 2): -0.0507, (139, 1): -0.0094, (139, 2): -0.0657, (140, 1): -0.0261,
                (140, 2): -0.0398, (141, 1): -0.0252, (141, 2): -0.0534, (142, 1): -0.0383, (142, 2): -0.0469}
    l2_each = {(int(w), rn): avg[sel & (run == rn) & (wafer == w)].std(ddof=1) for w in wafers for rn in (1, 2)}
    pub = {"l2_run1": 0.0333, "l2_run2": 0.0388, "l2": 0.0362,
           "l3": 0.0197, "bias_138_1": -0.0372, "bias_139_2": -0.0657, "bias_142_2": -0.0469}
    got = {"l2_run1": l2[1], "l2_run2": l2[2], "l2": l2p, "l3": l3,
           "bias_138_1": bias[(138, 1)], "bias_139_2": bias[(139, 2)], "bias_142_2": bias[(142, 2)]}
    ok = (all(abs(round(got[k], 4) - pub[k]) <= 1e-4 + 1e-12 for k in pub)
          and all(abs(l2_each[k] - v) <= 0.6e-4 for k, v in pub_l2.items())
          and all(abs(bias[k] - v) <= 0.6e-4 for k, v in pub_bias.items()))
    add("FX-06-NIST-NESTED", "06", "NIST resistivity gauge study: three-level nested repeatability, reproducibility, stability",
        {"file": "data/external/nist/MPC61.DAT", "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
         "probe": 2362, "wafers": 5, "days": 6, "runs": 2, "repetitions": J,
         "source": "https://www.itl.nist.gov/div898/handbook/datasets/MPC61.DAT"},
        {"level1_run1_computed": r(l1[1][0], 4), "level1_run2_computed": r(l1[2][0], 4),
         "level1_pooled_computed": r(l1p, 4), "level1_printed_not_reproduced": printed_l1, "level1_df": 300,
         "level2_run1": r(l2[1], 4), "level2_run2": r(l2[2], 4), "level2_pooled": r(l2p, 4), "level2_df": 50,
         "level3_pooled": r(l3, 4), "level3_df": 5,
         "bias_2362": {f"{w}_run{rn}": r(v, 3) for (w, rn), v in sorted(bias.items())}},
        "pooled standard deviations per level of the nested design (handbook 2.4.4 tabular method)",
        "printed values of handbook page mpc612.htm reproduced to four decimals: all ten per-wafer level-2 standard "
        "deviations and all ten probe-2362 biases; pooled level 2 0.0333/0.0388/0.0362, "
        "level 3 0.0197, and the probe-2362 biases -0.0372, -0.0657, -0.0469. The printed level-1 values "
        "0.0658/0.0758/0.0710 were NOT reproduced from the data file (root-mean-square pooling gives "
        "0.0675/0.0779/0.0729; the mean of the standard deviations gives 0.0638 for run 1)",
        bool(ok), "published_value_reproduced",
        note="Do not use the printed level-1 values as an oracle: the page omits the intermediate steps and no standard "
             "pooling rule reproduces them; they are a nearly constant 0.974 times the root-mean-square values, which "
             "suggests a different standard-deviation definition. All ten level-2 standard deviations and all ten probe "
             "biases reproduce. Level-2 and level-3 standard deviations are of averages and still contain the lower-level variance "
             "(divided by J and by K); the handbook's uncertainty section converts them. A REML fit of the nested "
             "random-effects model is the independent route the repository should add.")


def fx06_gum5_ex12():
    """JCGM GUM-5:2026 Example 12 (read): between-bottle homogeneity, negative ANOVA component, Bayesian model."""
    Y = np.array([
        [0.424577, 0.425167, 0.425379, 0.424522, 0.424805], [0.425572, 0.425411, 0.423638, 0.425301, 0.424527],
        [0.424152, 0.425517, 0.425638, 0.424207, 0.425135], [0.426320, 0.424672, 0.425211, 0.425533, 0.425864],
        [0.424855, 0.425079, 0.425413, 0.424729, 0.424725], [0.425104, 0.424773, 0.426424, 0.424266, 0.424632],
        [0.425750, 0.424917, 0.424779, 0.425086, 0.425318], [0.425547, 0.426483, 0.424631, 0.425968, 0.424620],
        [0.426326, 0.424646, 0.425205, 0.426302, 0.425020], [0.425968, 0.424069, 0.425988, 0.425489, 0.423936]])
    k, n = Y.shape
    gm = Y.mean()
    ybar = Y.mean(1)
    SSB = n * np.sum((ybar - gm) ** 2)
    SSW = np.sum((Y - ybar[:, None]) ** 2)
    MSB, MSW = SSB / (k - 1), SSW / (k * (n - 1))
    tau2_mom = (MSB - MSW) / n
    # Bayesian hierarchical model of the Stan code: theta_i ~ N(mu, tau^2), y_ij ~ N(theta_i, sigma^2),
    # mu ~ N(mu0, (0.025 mu0)^2), tau ~ half-Cauchy(0, 0.0015 mu0), sigma ~ half-Cauchy(0, 0.0020 mu0)
    mu0 = 0.4250
    s_mu, t0, s0 = 0.025 * mu0, 0.0015 * mu0, 0.0020 * mu0
    tau = np.linspace(0, 0.0025, 2501)[:, None]
    sig = np.linspace(0.0002, 0.0016, 1401)[None, :]
    v = tau**2 + sig**2 / n
    d = ybar - mu0
    S1, S2 = d.sum(), np.sum(d**2)
    logdet = (k - 1) * np.log(v) + np.log(v + k * s_mu**2)
    quad = (S2 - s_mu**2 / (v + k * s_mu**2) * S1**2) / v
    loglik = -0.5 * (logdet + quad) - (k * (n - 1)) * np.log(sig) - SSW / (2 * sig**2)
    logprior = -np.log1p((tau / t0) ** 2) - np.log1p((sig / s0) ** 2)
    lp = loglik + logprior
    w = np.exp(lp - lp.max())
    w /= w.sum()
    pt = w.sum(1)
    ps = w.sum(0)
    tg, sg = tau[:, 0], sig[0, :]
    ct, cs = np.cumsum(pt), np.cumsum(ps)
    q = lambda c, g_, pr: float(np.interp(pr, c, g_))
    tau_mean, tau_sd = float(np.sum(tg * pt)), float(math.sqrt(np.sum((tg - np.sum(tg * pt)) ** 2 * pt)))
    sig_mean, sig_sd = float(np.sum(sg * ps)), float(math.sqrt(np.sum((sg - np.sum(sg * ps)) ** 2 * ps)))
    tau_mode = float(tg[np.argmax(pt)])

    def hpd(g_, pr, mass=0.95):
        order = np.argsort(pr)[::-1]
        keep = order[: np.searchsorted(np.cumsum(pr[order]), mass) + 1]
        return float(g_[keep].min()), float(g_[keep].max())

    hpd_t, hpd_s = hpd(tg / gm, pt), hpd(sg / gm, ps)
    pub = {"SSB": 2.92e-6, "MSB": 3.25e-7, "SSW": 1.96e-5, "MSW": 4.90e-7, "tau_mean": 0.00014, "tau_sd": 0.00011,
           "tau_q": (0.00001, 0.00040), "sig_mean": 0.00069, "sig_sd": 0.00007, "sig_q": (0.00056, 0.00085),
           "tau_median_umol": 1.1, "tau_mean_umol": 1.4, "hpd_t": (0.0000, 0.0008), "hpd_s": (0.0013, 0.0020)}
    anova_ok = (float(f"{SSB:.3g}") == pub["SSB"] and float(f"{MSB:.3g}") == pub["MSB"] and float(f"{SSW:.3g}") == pub["SSW"]
                and float(f"{MSW:.3g}") == pub["MSW"] and tau2_mom < 0)
    bayes = {"tau_mean": tau_mean, "tau_sd": tau_sd, "tau_q025": q(ct, tg, 0.025), "tau_q975": q(ct, tg, 0.975),
             "sig_mean": sig_mean, "sig_sd": sig_sd, "sig_q025": q(cs, sg, 0.025), "sig_q975": q(cs, sg, 0.975),
             "tau_median": q(ct, tg, 0.5), "tau_mode": tau_mode}
    bayes_ok = (abs(tau_mean - 0.00014) <= 1.5e-5 and abs(tau_sd - 0.00011) <= 1.5e-5 and abs(sig_mean - 0.00069) <= 1.5e-5
                and abs(sig_sd - 0.00007) <= 1.5e-5 and abs(bayes["sig_q025"] - 0.00056) <= 1.5e-5
                and abs(bayes["sig_q975"] - 0.00085) <= 1.5e-5 and abs(bayes["tau_q975"] - 0.00040) <= 2e-5
                and abs(hpd_s[0] - 0.0013) <= 1e-4 and abs(hpd_s[1] - 0.0020) <= 1e-4 and hpd_t[0] < 5e-5
                and abs(hpd_t[1] - 0.0008) <= 1e-4)
    add("FX-06-GUM5-EX12", "06", "GUM-5 Example 12: between-bottle homogeneity where the ANOVA component is negative",
        {"data_cmol_per_mol": Y.tolist(), "bottles": k, "replicates": n,
         "priors": {"mu": "N(0.4250, (0.025 x 0.4250)^2)", "tau": "half-Cauchy(0, 0.0015 x 0.4250)",
                    "sigma": "half-Cauchy(0, 0.0020 x 0.4250)"}},
        {"SS_between": r(SSB, 4), "MS_between": r(MSB, 4), "SS_within": r(SSW, 4), "MS_within": r(MSW, 4),
         "tau2_method_of_moments": r(tau2_mom, 4), **{k_: r(v_, 3) for k_, v_ in bayes.items()},
         "hpd95_tau_over_mu": r(hpd_t, 2), "hpd95_sigma_over_mu": r(hpd_s, 2)},
        "one-way ANOVA; posterior of the hierarchical model of the Stan code by a 2-D grid over (tau, sigma) "
        "with mu integrated analytically",
        "GUM-5 Table 12.2 (SS, MS, negative between component) and the Stan summary of 12.4.5 (tau mean 0.00014, sd "
        "0.00011, 97.5 % 0.00040; sigma mean 0.00069, sd 0.00007, interval [0.00056, 0.00085]) and Table 12.3 HPD "
        "intervals reproduced within the printed digits",
        bool(anova_ok and bayes_ok), "published_value_reproduced",
        note="GUM-5 equation (12.5) writes the likelihood as y_ij ~ N(mu, tau^2 + sigma^2), the marginal law of one "
             "observation; it ignores the within-bottle correlation and is not the joint likelihood. The Stan code in "
             "12.4.2 (theta_i ~ N(mu, tau^2), y_ij ~ N(theta_i, sigma^2)) is the model actually fitted and is the one "
             "used here. The printed 2.5 % quantile of tau (0.00001) is an MCMC tail estimate at a boundary; the grid "
             "gives 4.3e-6 and the fixture does not test it. The posterior of tau is sensitive to the Cauchy scale (GUM-5 12.4.6). The printed posterior mode "
             "0.3 umol/mol comes from an R function that tabulates exact repeats among continuous MCMC draws, which "
             "is not a mode estimator; the grid posterior of tau peaks at 0.")


def fx06_gum_h5():
    """JCGM 100:2008 H.5 (read): Zener voltage standard, balanced one-stage nested ANOVA (summary data of Table H.9)."""
    Vbar = np.array([10.000172, 10.000116, 10.000013, 10.000144, 10.000106, 10.000031, 10.000060, 10.000125,
                     10.000163, 10.000041])
    sj = np.array([60, 77, 111, 101, 67, 93, 80, 73, 88, 86]) * 1e-6
    J, K = 10, 5
    grand = Vbar.mean()
    s_means = Vbar.std(ddof=1)
    sa2 = K * s_means**2
    sb2 = np.mean(sj**2)
    F = sa2 / sb2
    f95, f975 = stats.f.ppf(0.95, J - 1, J * (K - 1)), stats.f.ppf(0.975, J - 1, J * (K - 1))
    pooled = math.sqrt(((J - 1) * sa2 + J * (K - 1) * sb2) / (J * K - 1) / (J * K))
    sB = math.sqrt((sa2 - sb2) / K)
    u_between = s_means / math.sqrt(J)
    # independent: expected mean squares of the one-way random model with the same summary statistics
    MSB, MSW = sa2, sb2
    sB_ems = math.sqrt(max(MSB - MSW, 0) / K)
    ok = (round(grand, 6) == 10.000097 and round(s_means * 1e6) == 57 and round(math.sqrt(sa2) * 1e6) == 128
          and round(math.sqrt(sb2) * 1e6) == 85 and abs(F - 2.25) < 0.015 and round(5 * 57**2 / 85**2, 2) == 2.25 and round(f95, 2) == 2.12 and round(f975, 2) == 2.45
          and round(pooled * 1e6) == 13 and round(sB * 1e6) == 43 and round(u_between * 1e6) == 18 and abs(sB_ems - sB) < 1e-15)
    add("FX-06-GUM-H5", "06", "GUM H.5: between-day effect in a Zener standard decides between u = 13 and 18 microvolt",
        {"daily_means_V": Vbar.tolist(), "daily_sd_uV": (sj * 1e6).tolist(), "days": J, "repeats_per_day": K},
        {"grand_mean_V": r(grand, 9), "s_daily_means_uV": r(s_means * 1e6, 4), "s_a_uV": r(math.sqrt(sa2) * 1e6, 4),
         "s_b_uV": r(math.sqrt(sb2) * 1e6, 4), "F": r(F, 4), "F_crit_0.95": r(f95, 4), "F_crit_0.975": r(f975, 4),
         "u_if_no_between_day_uV": r(pooled * 1e6, 4), "dof_no_between_day": J * K - 1,
         "s_between_day_uV": r(sB * 1e6, 4), "u_with_between_day_uV": r(u_between * 1e6, 4), "dof_with_between_day": J - 1},
        "balanced one-stage nested ANOVA from the daily summaries (GUM H.25-H.32)",
        "JCGM 100 H.5.2 and Table H.9 reproduced: mean 10.000097 V, s_a = 128, s_b = 85 uV, F = 2.25 against 2.12 and "
        "2.45, between-day s_B = 43 uV, u = 13 uV (49 df) without and 18 uV (9 df) with the between-day effect",
        bool(ok), "published_value_reproduced",
        note="The printed F = 2.25 is computed from the rounded 57 and 85 uV (5 x 57^2 / 85^2 = 2.248); unrounded data give "
             "2.262, with the same conclusion. The F test is significant at 5 % but not at 2.5 %; the GUM calls rejecting the between-day effect imprudent. "
             "The library must report both evaluations and the test, not choose silently.")


# ---------------------------------------------------------------- 07
def fx07():
    # 2^(4-1) with D = ABC
    base = np.array(list(itertools.product([-1, 1], repeat=3)))
    D = base.prod(1)
    X = np.column_stack([base, D])
    names = "ABCD"
    words = {}
    for k in range(1, 5):
        for comb in itertools.combinations(range(4), k):
            words["".join(names[i] for i in comb)] = X[:, list(comb)].prod(1)
    aliases = {}
    for w, col in words.items():
        aliases[w] = sorted(v for v, c2 in words.items() if v != w and np.array_equal(col, c2))
    defining = [w for w, col in words.items() if np.all(col == 1)]
    ok = defining == ["ABCD"] and aliases["A"] == ["BCD"] and aliases["AB"] == ["CD"]
    add("FX-07-FRAC-2-4-1", "07", "2^(4-1) design with D = ABC: defining relation and aliases",
        {"generator": "D = ABC"},
        {"defining_relation": "I = ABCD", "resolution": 4,
         "alias_pairs": {"A": "BCD", "B": "ACD", "C": "ABD", "D": "ABC", "AB": "CD", "AC": "BD", "AD": "BC"}},
        "GF(2) word multiplication", "enumeration of all 15 effect columns on the 8 runs", bool(ok), "analytic")

    # Plackett-Burman 12 runs from the cyclic generator
    gen = np.array([1, 1, -1, 1, 1, 1, -1, -1, -1, 1, -1])
    rows = [np.roll(gen, k) for k in range(11)] + [-np.ones(11, int)]
    PB = np.array(rows)
    G = PB.T @ PB
    ok = np.array_equal(G, 12 * np.eye(11, dtype=int))
    # partial aliasing of a two-factor interaction with main effects: correlations +-1/3
    inter = PB[:, 0] * PB[:, 1]
    corr = PB[:, 2:].T @ inter / 12
    add("FX-07-PB12", "07", "12-run Plackett-Burman design from its cyclic generator",
        {"generator_row": gen.tolist(), "construction": "11 cyclic shifts plus a row of -1", "runs": 12, "factors": 11},
        {"columns_orthogonal": bool(ok), "AB_correlation_with_other_main_effects": sorted(set(r(corr, 6)))},
        "cyclic construction (R101)", "X^T X = 12 I checked; interaction columns correlate +-1/3 with main effects",
        bool(ok and np.allclose(np.abs(corr), 1 / 3, atol=1e-12)), "analytic",
        note="Confirm the generator row against R101 before using it as the published table.")

    # definitive screening design from a conference matrix of order 6 (Paley, q = 5)
    q = 5
    chi = {0: 0}
    for a in range(1, q):
        chi[a] = 1 if a in {(b * b) % q for b in range(1, q)} else -1
    Qm = np.array([[chi[(j - i) % q] for j in range(q)] for i in range(q)])
    C = np.zeros((6, 6), int)
    C[0, 1:] = 1
    C[1:, 0] = 1
    C[1:, 1:] = Qm
    ok_conf = np.array_equal(C.T @ C, 5 * np.eye(6, dtype=int)) and np.all(np.diag(C) == 0)
    DSD = np.vstack([C, -C, np.zeros((1, 6), int)])
    me = DSD.T @ DSD
    sq = DSD**2
    me_vs_quad = DSD.T @ sq
    me_vs_2fi = np.array([[DSD[:, a] @ (DSD[:, b] * DSD[:, c]) for b, c in itertools.combinations(range(6), 2)]
                          for a in range(6)])
    ok = ok_conf and np.allclose(me - np.diag(np.diag(me)), 0) and np.all(me_vs_quad == 0) and np.all(me_vs_2fi == 0)
    add("FX-07-DSD-6", "07", "Six-factor definitive screening design from a conference matrix",
        {"construction": "rows of C, -C and a centre run; C a symmetric conference matrix of order 6 (Paley, q = 5)"},
        {"runs": 13, "conference_CtC": "5 I", "main_effects_mutually_orthogonal": True,
         "main_effects_orthogonal_to_quadratic": True, "main_effects_orthogonal_to_two_factor_interactions": True,
         "design": DSD.tolist()},
        "foldover of a conference matrix (R106)", "orthogonality checked by exhaustive inner products", bool(ok), "analytic")

    k = 3
    alpha_rot = (2**k) ** 0.25
    bb = [p for p in itertools.product([-1, 0, 1], repeat=3) if sum(abs(v) for v in p) == 2]
    add("FX-07-CCD-BBD", "07", "Central composite and Box-Behnken point counts for three factors",
        {"k": k},
        {"ccd_factorial": 8, "ccd_axial": 6, "alpha_rotatable": r(alpha_rot), "alpha_face_centred": 1,
         "bbd_edge_points": len(bb)},
        "alpha = F^(1/4) for rotatability with F factorial points", "enumeration", len(bb) == 12, "analytic")

    # Lenth PSE on a constructed effect vector (15 contrasts of a 2^4 design)
    c = np.array([21.5, -9.8, 1.2, -0.6, 0.9, 1.5, -1.1, 0.4, -0.3, 0.8, -1.4, 0.2, 0.7, -0.5, 1.0])
    s0 = 1.5 * np.median(np.abs(c))
    pse = 1.5 * np.median(np.abs(c)[np.abs(c) < 2.5 * s0])
    m = len(c)
    d = m / 3
    me_ = stats.t.ppf(0.975, d) * pse
    gamma = (1 + 0.95 ** (1 / m)) / 2
    sme = stats.t.ppf(gamma, d) * pse
    active = [i for i in range(m) if abs(c[i]) > sme]
    add("FX-07-LENTH", "07", "Lenth pseudo standard error, margin of error and simultaneous margin",
        {"contrasts": c.tolist()},
        {"s0": r(s0), "PSE": r(pse), "df": d, "ME": r(me_), "SME": r(sme), "gamma": r(gamma), "active_by_SME": active},
        "s0 = 1.5 median|c|; PSE = 1.5 median(|c| : |c| < 2.5 s0); ME = t_{0.975,m/3} PSE; "
        "SME = t_{gamma,m/3} PSE, gamma = (1 + 0.95^(1/m))/2",
        "the two planted effects (indices 0, 1) and only those exceed SME", active == [0, 1], "convention",
        note="Constants 1.5, 2.5, m/3 and gamma are recalled from R52; read the paper before coding them.")


def fx07_nist_eddy():
    """NIST/SEMATECH e-Handbook 5.6.1 (R15, read): eddy current probe sensitivity, 2^3 full factorial."""
    y = np.array([1.70, 4.57, 0.55, 3.39, 1.51, 4.59, 0.67, 4.29])
    X1 = np.array([-1, 1, -1, 1, -1, 1, -1, 1])
    X2 = np.array([-1, -1, 1, 1, -1, -1, 1, 1])
    X3 = np.array([-1, -1, -1, -1, 1, 1, 1, 1])
    cols = {"Mean": np.ones(8), "X1": X1, "X2": X2, "X3": X3, "X1*X2": X1 * X2, "X1*X3": X1 * X3,
            "X2*X3": X2 * X3, "X1*X2*X3": X1 * X2 * X3}
    Xm = np.column_stack(list(cols.values())).astype(float)
    coef = np.linalg.lstsq(Xm, y, rcond=None)[0]
    coef_contrast = Xm.T @ y / 8                       # independent route: orthogonal contrasts
    est = dict(zip(cols, coef))
    pub = {"Mean": 2.65875, "X1": 1.55125, "X2": -0.43375, "X3": 0.10625, "X1*X2": 0.06375, "X1*X3": 0.12375,
           "X2*X3": 0.14875, "X1*X2*X3": 0.07125}
    order = ["X1", "X2", "X2*X3", "X1*X3", "X3", "X1*X2*X3"]
    rsd = [float(np.std(y, ddof=1))]
    for k in range(1, len(order) + 1):
        terms = ["Mean"] + order[:k]
        A = np.column_stack([cols[t] for t in terms]).astype(float)
        res = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        rsd.append(math.sqrt(res @ res / (8 - len(terms))))
    pub_rsd = [1.74106, 0.57272, 0.30429, 0.26737, 0.23341, 0.19121, 0.18031]
    ok = (all(abs(est[k] - v) < 5e-6 for k, v in pub.items()) and np.allclose(coef, coef_contrast, atol=1e-12)
          and all(abs(a - b) < 5e-6 for a, b in zip(rsd, pub_rsd)))
    add("FX-07-NIST-EDDY", "07", "NIST eddy current probe 2^3 factorial: coefficients, effects and residual SD sequence",
        {"y_ohm": y.tolist(), "X1_turns": [90, 180], "X2_winding_distance": [0.38, 1.14], "X3_wire_gauge": [40, 48],
         "runs": 8},
        {"coefficients": {k: r(v, 6) for k, v in est.items()},
         "effects_high_minus_low": {k: r(2 * v, 6) for k, v in est.items() if k != "Mean"},
         "residual_sd_sequence": r(rsd, 6)},
        "least squares on the full coded model; residual SD as terms are added by decreasing magnitude",
        "NIST handbook 5.6.1.5 and 5.6.1.6 reproduced: all eight coefficients to five decimals (also equal to the "
        "orthogonal contrasts X^T y / 8) and the residual standard deviations 1.74106 down to 0.18031",
        bool(ok), "published_value_reproduced",
        note="The handbook table is headed 'Effect Estimate' but lists regression coefficients; the high-minus-low "
             "effect is twice the coefficient (X1: 3.1025 ohm). The library must name which one it reports.")


# ---------------------------------------------------------------- 08
def fx08():
    # one-way ANOVA power by the noncentral F; check by simulation
    kgr, n, delta_means, sigma = 3, 10, np.array([0.0, 0.5, 1.0]), 1.0
    lam = n * np.sum((delta_means - delta_means.mean()) ** 2) / sigma**2
    df1, df2 = kgr - 1, kgr * (n - 1)
    fcrit = stats.f.ppf(0.95, df1, df2)
    power = stats.ncf.sf(fcrit, df1, df2, lam)
    reps = 100_000
    Y = RNG.normal(delta_means[None, :, None], sigma, (reps, kgr, n))
    gm = Y.mean((1, 2))
    mg = Y.mean(2)
    ssb = n * np.sum((mg - gm[:, None]) ** 2, 1)
    ssw = np.sum((Y - mg[:, :, None]) ** 2, (1, 2))
    Fst = (ssb / df1) / (ssw / df2)
    p_sim = np.mean(Fst > fcrit)
    se = math.sqrt(power * (1 - power) / reps)
    add("FX-08-ANOVA-POWER", "08", "One-way ANOVA power from the noncentral F distribution",
        {"groups": kgr, "n_per_group": n, "means": delta_means.tolist(), "sigma": sigma, "alpha": 0.05},
        {"noncentrality": r(lam), "F_crit": r(fcrit), "power": r(power)},
        "lambda = n sum (mu_i - mu_bar)^2 / sigma^2", f"simulation {reps}: {r(p_sim, 5)} (MCSE {r(se, 2)})",
        abs(p_sim - power) < 4 * se, "analytic")

    sig, ub = 1.0, 0.2
    def n_needed(target):
        if target**2 <= ub**2:
            return None
        return math.ceil(sig**2 / (target**2 - ub**2))
    add("FX-08-SHARED-FLOOR", "08", "Precision floor from a shared calibration bias",
        {"sigma": sig, "u_b": ub, "targets_u": [0.25, 0.20]},
        {"n_for_u_0.25": n_needed(0.25), "n_for_u_0.20": n_needed(0.20), "var_mean_n_infinite": ub**2},
        "var(mean) = sigma^2 / n + u_b^2", "u = 0.20 equals the floor: infeasible for every n", n_needed(0.20) is None,
        "analytic")

    m_, rho_, ncl, reps_ = 5, 0.1, 20, 200_000
    b_ = RNG.normal(0, math.sqrt(rho_), (reps_, ncl, 1))
    e_ = RNG.normal(0, math.sqrt(1 - rho_), (reps_, ncl, m_))
    var_mean = (b_ + e_).mean((1, 2)).var(ddof=1)
    deff_mc = var_mean / (1 / (ncl * m_))
    add("FX-08-DESIGN-EFFECT", "08", "Design effect of equicorrelated clusters",
        {"m": 5, "rho": 0.1, "observations": 100}, {"deff": 1.4, "effective_n_from_100_obs": r(100 / 1.4)},
        "1 + (m - 1) rho", f"simulation of 20 clusters of 5, {reps_} replicates: variance ratio {r(deff_mc, 4)}",
        abs(deff_mc - 1.4) < 4 * 1.4 * math.sqrt(2 / reps_), "analytic")

    # group sequential boundaries, K = 5 equally spaced looks, two-sided alpha = 0.05
    K = 5
    t = np.arange(1, K + 1) / K
    cov = np.minimum.outer(t, t) / np.sqrt(np.outer(t, t))

    def cross_prob(bounds, nodes=1201):
        # recursive integration of the score process S_k (sum of k unit normals): continue while
        # |S_k| < b_k sqrt(k); Simpson weights on grids that end exactly at the boundaries
        # (scipy's multivariate-normal cdf has an absolute error near 1e-5, too coarse for 6 digits)
        def simpson(L):
            x = np.linspace(-L, L, nodes)
            w = np.ones(nodes)
            w[1:-1:2], w[2:-1:2] = 4, 2
            return x, w * (x[1] - x[0]) / 3
        lim = [b * math.sqrt(k + 1) for k, b in enumerate(np.asarray(bounds, float))]
        x, w = simpson(lim[0])
        f = stats.norm.pdf(x)
        for k in range(1, K):
            y, wy = simpson(lim[k])
            f = stats.norm.pdf(y[:, None] - x[None, :]) @ (f * w)
            x, w = y, wy
        return 1 - float(f @ w)

    poc = optimize.brentq(lambda c_: cross_prob(np.full(K, c_)) - 0.05, 2.0, 3.0, xtol=1e-10)
    obf = optimize.brentq(lambda c_: cross_prob(c_ / np.sqrt(t)) - 0.05, 1.5, 2.5, xtol=1e-10)
    grid_gap = abs(optimize.brentq(lambda c_: cross_prob(np.full(K, c_), 2401) - 0.05, 2.0, 3.0, xtol=1e-10) - poc)
    # independent check by simulation of the score process
    sims = 400_000
    incr = RNG.standard_normal((sims, K))
    S = np.cumsum(incr, 1) / np.sqrt(np.arange(1, K + 1))
    rej_p = np.mean(np.any(np.abs(S) > poc, 1))
    rej_o = np.mean(np.any(np.abs(S) > obf / np.sqrt(t), 1))
    naive = np.mean(np.any(np.abs(S) > 1.959963985, 1))
    naive_exact = cross_prob(np.full(K, 1.959963985))
    se = math.sqrt(0.05 * 0.95 / sims)
    ok = (abs(rej_p - 0.05) < 4 * se and abs(rej_o - 0.05) < 4 * se and abs(round(poc, 3) - 2.413) < 2e-3
          and abs(round(obf, 3) - 2.040) < 2e-3 and abs(naive - naive_exact) < 4 * math.sqrt(naive_exact * (1 - naive_exact) / sims)
          and grid_gap < 1e-7)
    add("FX-08-GROUP-SEQ", "08", "Pocock and O'Brien-Fleming boundaries, five looks, two-sided 0.05; naive peeking",
        {"looks": K, "alpha_two_sided": 0.05, "information_fractions": t.tolist()},
        {"pocock_constant": r(poc, 6), "obf_final_constant": r(obf, 6), "obf_boundaries": r(obf / np.sqrt(t), 6),
         "type_I_naive_1.96_each_look_exact": r(naive_exact, 4), "type_I_naive_simulated": r(naive, 4)},
        "crossing probability of the standardized score process by recursive Simpson integration (1201 nodes per look; "
        "2401 nodes change the Pocock constant by less than 1e-7)",
        f"simulation {sims}: Pocock {r(rej_p, 4)}, OBF {r(rej_o, 4)}; constants agree with the commonly tabulated "
        "2.413 and 2.040 to three decimals", bool(ok), "independent_numeric",
        note="The constants are computed by recursive numerical integration and confirmed by simulation (two routes); the "
             "tabulated 2.413 and 2.040 were recalled, not read in R112-R114, and serve only as a cross-check. The naive rate "
             "0.1417 is exact by multivariate-normal integration and confirmed by simulation.")

    # TOST power, known sigma
    Delta, se_d, true_d, zq = 0.5, 0.15, 0.1, stats.norm.ppf(0.95)
    p_tost = max(0.0, stats.norm.cdf((Delta - true_d) / se_d - zq) - stats.norm.cdf((-Delta - true_d) / se_d + zq))
    est = RNG.normal(true_d, se_d, 1_000_000)
    p_sim = np.mean((est - zq * se_d > -Delta) & (est + zq * se_d < Delta))
    add("FX-08-TOST-POWER", "08", "Power of two one-sided tests with known standard error",
        {"margin": Delta, "se": se_d, "true_difference": true_d, "alpha": 0.05},
        {"power": r(p_tost)},
        "P(-Delta + z se < d_hat < Delta - z se)",
        f"simulation 1e6: {r(p_sim, 5)}", abs(p_sim - p_tost) < 4 * math.sqrt(p_tost * (1 - p_tost) / 1e6), "analytic")


def fx09():
    # linear interpolation at t = 0.25 between two correlated samples, plus a shared calibration term
    s1, s2, rho, ucal = 0.4, 0.3, 0.5, 0.2
    S = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]]) + ucal**2
    w = 0.25
    A = np.array([[1 - w, w]])
    v = (A @ S @ A.T)[0, 0]
    n = 1_000_000
    L = np.linalg.cholesky(S)
    Z = RNG.standard_normal((n, 2)) @ L.T
    vi = ((1 - w) * Z[:, 0] + w * Z[:, 1]).var(ddof=1)
    se = v * math.sqrt(2 / n)
    add("FX-09-INTERP-COV", "09", "Variance of a linearly interpolated value from correlated samples with a shared term",
        {"sd_1": s1, "sd_2": s2, "rho": rho, "u_shared_calibration": ucal, "weight_on_second": w},
        {"variance_interpolated": r(v), "shared_part": r(ucal**2), "variance_if_independent_and_no_shared": r((1 - w) ** 2 * s1**2 + w**2 * s2**2)},
        "A Sigma A^T with A = [1 - w, w]", f"MC 1e6: {r(vi, 6)} (MCSE {r(se, 2)})", abs(vi - v) < 4 * se, "analytic",
        note="The shared calibration variance passes through interpolation unchanged; resampling cannot average it away.")

    nan = np.nan
    D = np.array([[1, 1, nan], [2, 2, nan], [3, 3, nan],
                  [nan, 1, 1], [nan, 2, 2], [nan, 3, 3],
                  [1, nan, 3], [2, nan, 2], [3, nan, 1]], float)
    C = np.eye(3)
    for i, j in itertools.combinations(range(3), 2):
        ok_rows = ~np.isnan(D[:, i]) & ~np.isnan(D[:, j])
        C[i, j] = C[j, i] = np.corrcoef(D[ok_rows, i], D[ok_rows, j])[0, 1]
    eig = np.linalg.eigvalsh(C)
    add("FX-09-PAIRWISE-NONPSD", "09", "Pairwise deletion produces a correlation matrix that is not positive semidefinite",
        {"data_rows": [[None if np.isnan(x) else x for x in row] for row in D], "variables": 3, "rows": 9},
        {"r12": r(C[0, 1]), "r23": r(C[1, 2]), "r13": r(C[0, 2]), "eigenvalues": r(eig), "min_eigenvalue": r(eig.min())},
        "pairwise-complete Pearson correlations", "eigenvalues of [[1, 1, -1], [1, 1, 1], [-1, 1, 1]] are -1, 2, 2",
        bool(np.allclose(sorted(eig), [-1, 2, 2])), "analytic",
        note="The library must detect this and refuse to treat the matrix as a covariance without explicit remediation.")


def fx08_nist_samplesize():
    """NIST/SEMATECH e-Handbook 7.2.2.2 and 7.2.4.2 (R11 family, read): sample-size examples."""
    a, b = 0.05, 0.10
    n_z = (stats.norm.ppf(1 - a) + stats.norm.ppf(1 - b)) ** 2           # shift of one standard deviation
    n_t1 = (stats.t.ppf(1 - a, 8) + stats.t.ppf(1 - b, 8)) ** 2           # one iteration with 8 df
    n = math.ceil(n_z)
    history = [n]
    for _ in range(20):                                                   # iterate to a fixed point
        n_new = math.ceil((stats.t.ppf(1 - a, n - 1) + stats.t.ppf(1 - b, n - 1)) ** 2)
        history.append(n_new)
        if n_new == n:
            break
        n = n_new
    power_exact = stats.nct.sf(stats.t.ppf(1 - a, n - 1), n - 1, math.sqrt(n) * 1.0)
    # proportion defective, one-sided
    p0, p1 = 0.10, 0.20
    d = p1 - p0
    n_prop = ((stats.norm.ppf(0.95) * math.sqrt(p0 * (1 - p0)) + stats.norm.ppf(0.90) * math.sqrt(p1 * (1 - p1))) / d) ** 2
    n_prop_cc = math.ceil(n_prop) + 1 / d
    # exact binomial check of the normal-approximation answer at n = 102
    nn = math.ceil(n_prop)
    crit = int(stats.binom.ppf(0.95, nn, p0))
    while stats.binom.sf(crit, nn, p0) > 0.05:
        crit += 1
    power_binom = stats.binom.sf(crit, nn, p1)

    def exact_power(n_, randomized=False):
        c = int(stats.binom.ppf(0.95, n_, p0))
        while stats.binom.sf(c, n_, p0) > 0.05:
            c += 1
        pw = stats.binom.sf(c, n_, p1)
        if randomized:                    # reject at X = c with the probability that makes the size exactly 0.05
            gam = (0.05 - stats.binom.sf(c, n_, p0)) / stats.binom.pmf(c, n_, p0)
            pw += gam * stats.binom.pmf(c, n_, p1)
        return pw

    power_rand = exact_power(nn, True)
    power_cc = exact_power(112)
    power_path = {n_: r(exact_power(n_), 4) for n_ in (102, 109, 110, 112, 115)}
    n_first = next(n_ for n_ in range(20, 400) if exact_power(n_) >= 0.9)
    ok = (power_rand < 0.90 and power_cc < 0.90 and power_path[110] > 0.90 and power_path[112] < 0.90 and abs(n_z - 8.567) < 0.01 and math.ceil(n_z) == 9 and abs(n_t1 - 10.6) < 0.05 and math.ceil(n_t1) == 11
          and history[-1] == 11 and math.ceil(n_prop) == 102 and round(n_prop_cc) == 112
          and abs((1.645 + 1.282) ** 2 - 8.567) < 5e-4 and power_binom < 0.90)
    add("FX-08-NIST-SAMPLESIZE", "08", "NIST handbook sample-size examples: z, iterated t, and proportion defective",
        {"alpha": a, "beta": b, "shift_in_sd": 1.0, "p0": p0, "p1": p1, "sided": "one"},
        {"N_z": r(n_z, 5), "N_t_one_iteration_df8": r(n_t1, 4), "t_iteration_history": history,
         "power_exact_noncentral_t_at_N": r(power_exact, 4), "N_proportion": r(n_prop, 5),
         "N_proportion_continuity_corrected": r(n_prop_cc, 5), "exact_binomial_power_at_102": r(power_binom, 4),
         "randomized_exact_power_at_102": r(power_rand, 4), "exact_power_at_112": r(power_cc, 4),
         "exact_power_path": power_path, "smallest_n_exact_power_0.9": n_first},
        "normal and t sample-size formulas of handbook 7.2.2.2; proportion formula and continuity correction of 7.2.4.2",
        "printed values reproduced: 8.567 -> 9, one t iteration 10.6 -> 11 (the iteration is already at its fixed point 11), "
        "102 and 112 with continuity correction; exact noncentral-t power at n = 11 and exact binomial power at n = 102 "
        "are reported as the independent checks of the approximations", bool(ok), "published_value_reproduced",
        note="The printed 8.567 uses the rounded quantiles 1.645 and 1.282; exact quantiles give 8.5638. The proportion "
             "formula gives 101.22, which the handbook rounds up to 102; at n = 102 the exact binomial power is 0.8901, "
             "slightly below the 0.90 target, so the normal approximation is not conservative here. The page source of 7.2.4.2 carries a stale hidden comment ('approximately 77', from an older formula); the "
             "displayed text gives 102. Exact checks: the t-based n = 11 has noncentral-t power above 0.9, and the "
             "normal-approximation n = 102 for proportions gives an exact binomial power that the library should report "
             "next to the approximate n.")


# ---------------------------------------------------------------- 10
def fx10():
    N = 64
    n = np.arange(N)
    x = 3 * np.cos(2 * np.pi * 5 * n / N) + 1.0
    X = np.array([np.sum(x * np.exp(-2j * np.pi * k * n / N)) for k in range(N)])
    Xf = np.fft.fft(x)
    pars = np.sum(np.abs(x) ** 2) - np.sum(np.abs(Xf) ** 2) / N
    ok = np.allclose(X, Xf, atol=1e-9) and abs(pars) < 1e-9 and abs(Xf[5] - 96) < 1e-9 and abs(Xf[0] - 64) < 1e-9
    w = np.hanning(N + 1)[:-1]  # periodic Hann
    cg = w.sum() / N
    enbw = N * np.sum(w**2) / w.sum() ** 2
    add("FX-10-DFT", "10", "DFT convention, Parseval and periodic Hann window constants",
        {"N": N, "signal": "1 + 3 cos(2 pi 5 n / N)", "convention": "X_k = sum x_n exp(-2 pi i k n / N)"},
        {"X_0": 64.0, "X_5": 96.0, "parseval_residual": r(pars, 3), "hann_coherent_gain": r(cg), "hann_enbw_bins": r(enbw)},
        "direct O(N^2) sum", "numpy FFT equals the direct sum; Hann coherent gain 0.5 and ENBW 1.5 bins",
        bool(ok and abs(cg - 0.5) < 1e-12 and abs(enbw - 1.5) < 1e-12), "analytic")

    # one-sided PSD of white noise and its integral
    fs, sig, Nw = 100.0, 0.3, 4096
    noise = RNG.normal(0, sig, (200, Nw))
    P = np.abs(np.fft.rfft(noise, axis=1)) ** 2 / (fs * Nw)
    P[:, 1:-1] *= 2
    level = P[:, 1:-1].mean()
    integral = (P.mean(0).sum()) * fs / Nw
    add("FX-10-PSD-WHITE", "10", "One-sided PSD level of white noise and Parseval in physical units",
        {"fs_Hz": fs, "sigma": sig, "N": Nw, "segments": 200},
        {"psd_level_expected_units2_per_Hz": r(2 * sig**2 / fs), "variance": r(sig**2)},
        "one-sided density 2 sigma^2 / fs", f"periodogram average {r(level, 5)}; integral {r(integral, 5)}",
        abs(level - 2 * sig**2 / fs) / (2 * sig**2 / fs) < 0.01 and abs(integral - sig**2) / sig**2 < 0.01, "analytic")

    # overlapping Allan variance of white rate noise
    sig2, Na = 1.0, 2**16
    y = RNG.normal(0, 1, Na)
    out = {}
    for m in (1, 4, 16, 64):
        cs = np.concatenate([[0], np.cumsum(y)])
        avg = (cs[m:] - cs[:-m]) / m
        d = avg[m:] - avg[:-m]
        out[m] = 0.5 * np.mean(d**2)
    ok = all(abs(out[m] - sig2 / m) / (sig2 / m) < 0.1 for m in out)
    add("FX-10-ALLAN-WHITE", "10", "Overlapping Allan variance of white rate noise equals sigma^2 / m",
        {"sigma2": sig2, "samples": Na, "m": [1, 4, 16, 64]},
        {"expected": {str(m): sig2 / m for m in out}},
        "AVAR(m) = 0.5 E[(ybar_{k+m} - ybar_k)^2]",
        f"single realisation: {({str(m): r(v, 4) for m, v in out.items()})}; within 10 % (overlapping estimates are correlated)",
        bool(ok), "analytic")

    tau, dt = 0.5, 0.1
    a = math.exp(-dt / tau)
    z = [0.0]
    for _ in range(10):
        z.append(a * z[-1] + (1 - a) * 1.0)
    exact = [1 - math.exp(-k * dt / tau) for k in range(11)]
    add("FX-10-ZOH-FIRST-ORDER", "10", "Exact zero-order-hold discretisation of a first-order sensor (unit step)",
        {"tau": tau, "dt": dt, "z_0": 0.0, "input": "unit step, x_k = 1 for k >= 0"},
        {"a": r(a), "z_10": r(z[-1]), "continuous_at_1s": r(exact[-1])},
        "z_{k+1} = exp(-dt/tau) z_k + (1 - exp(-dt/tau)) x_k",
        "equals the continuous step response at the sample instants for a held step", np.allclose(z, exact, atol=1e-15),
        "analytic")


def fx10_sp1065():
    """NIST SP 1065 (Riley 2008, R32) Tables 29-31 (read): NBS and 1000-point frequency-stability test suites."""
    def phase(y):
        return np.concatenate([[0.0], np.cumsum(y)])

    def adev(y, m):
        M = len(y) // m
        yb = y[: M * m].reshape(M, m).mean(1)
        return math.sqrt(0.5 * np.mean(np.diff(yb) ** 2))

    def oadev(y, m):
        x = phase(y)
        N = len(x)
        d = x[2 * m:] - 2 * x[m:N - m] + x[:N - 2 * m]
        return math.sqrt(np.sum(d**2) / (2 * m * m * (N - 2 * m)))

    def mdev(y, m):
        x = phase(y)
        N = len(x)
        d = x[2 * m:] - 2 * x[m:N - m] + x[:N - 2 * m]
        sums = np.array([d[j:j + m].sum() for j in range(N - 3 * m + 1)])
        return math.sqrt(np.sum(sums**2) / (2 * m**4 * (N - 3 * m + 1)))

    def hdev(y, m):
        M = len(y) // m
        yb = y[: M * m].reshape(M, m).mean(1)
        d = yb[2:] - 2 * yb[1:-1] + yb[:-2]
        return math.sqrt(np.sum(d**2) / (6 * (M - 2)))

    def ohdev(y, m):
        x = phase(y)
        N = len(x)
        d = x[3 * m:] - 3 * x[2 * m:N - m] + 3 * x[m:N - 2 * m] - x[:N - 3 * m]
        return math.sqrt(np.sum(d**2) / (6 * m * m * (N - 3 * m)))

    def totdev(y, m):
        x = phase(y)
        N = len(x)
        xs = np.concatenate([2 * x[0] - x[1:N - 1][::-1], x, 2 * x[-1] - x[-2:0:-1]])
        off = N - 2
        sq = sum((xs[i + off - m] - 2 * xs[i + off] + xs[i + off + m]) ** 2 for i in range(1, N - 1))
        return math.sqrt(sq / (2 * m * m * (N - 2)))

    def stats_at(y, m):
        md = mdev(y, m)
        return {"ADEV": adev(y, m), "OADEV": oadev(y, m), "MDEV": md, "TDEV": m / math.sqrt(3) * md,
                "HDEV": hdev(y, m), "OHDEV": ohdev(y, m), "TOTDEV": totdev(y, m)}

    nbs = np.array([892, 809, 823, 798, 671, 644, 883, 903, 677], float)
    seq = [1234567890]
    for _ in range(999):
        seq.append((16807 * seq[-1]) % 2147483647)       # SP 1065 eq. (73)
    y1000 = np.array(seq) / 2147483647.0
    pub = {
        ("NBS", 1): {"ADEV": 91.22945, "OADEV": 91.22945, "MDEV": 91.22945, "TDEV": 52.67135, "HDEV": 70.80607, "OHDEV": 70.80607, "TOTDEV": 91.22945},
        ("NBS", 2): {"ADEV": 115.8082, "OADEV": 85.95287, "MDEV": 74.78849, "TDEV": 86.35831, "HDEV": 116.7980, "OHDEV": 85.61487, "TOTDEV": 93.90379},
        ("1000", 1): {"ADEV": 2.922319e-01, "OADEV": 2.922319e-01, "MDEV": 2.922319e-01, "TDEV": 1.687202e-01, "HDEV": 2.943883e-01, "OHDEV": 2.943883e-01, "TOTDEV": 2.922319e-01},
        ("1000", 10): {"ADEV": 9.965736e-02, "OADEV": 9.159953e-02, "MDEV": 6.172376e-02, "TDEV": 3.563623e-01, "HDEV": 1.052754e-01, "OHDEV": 9.581083e-02, "TOTDEV": 9.134743e-02},
        ("1000", 100): {"ADEV": 3.897804e-02, "OADEV": 3.241343e-02, "MDEV": 2.170921e-02, "TDEV": 1.253382e+00, "HDEV": 3.910861e-02, "OHDEV": 3.237638e-02, "TOTDEV": 3.406530e-02},
    }
    out, worst = {}, 0.0
    for (suite, m), vals in pub.items():
        got = stats_at(nbs if suite == "NBS" else y1000, m)
        out[f"{suite}_m{m}"] = {k: r(v, 8) for k, v in got.items()}
        for k, v in vals.items():
            worst = max(worst, abs(got[k] - v) / abs(v))
    ok = (worst < 5e-7 and seq[1:4] == [395529916, 1209410747, 633705974] and abs(y1000.mean() - 0.4897745) < 5e-8
          and abs(y1000.std(ddof=1) - 0.2884664) < 5e-8 and abs(nbs.std(ddof=1) - 100.9770) < 5e-5)
    add("FX-10-SP1065-SUITES", "10", "NIST SP 1065 frequency-stability test suites: seven Allan-family deviations",
        {"nbs_frequency_data": nbs.tolist(), "suite_1000": "n_{i+1} = 16807 n_i mod 2147483647, n_0 = 1234567890, y_i = n_i / 2147483647, i = 0..999",
         "tau0": 1, "averaging_factors": {"NBS": [1, 2], "1000": [1, 10, 100]}},
        {**out, "max_relative_deviation_from_printed": r(worst, 3)},
        "non-overlapping, overlapping and modified Allan; time deviation tau/sqrt(3) MDEV; non-overlapping and overlapping "
        "Hadamard; total deviation with reflected phase extension (SP 1065 definitions)",
        "SP 1065 Tables 30 and 31 reproduced: all 35 printed deviations to the printed seven significant digits (largest "
        "relative difference below 5e-7); generator check values 395529916, 1209410747, 633705974; mean 0.4897745 and "
        "standard deviation 0.2884664 of the 1000-point set",
        bool(ok), "published_value_reproduced",
        note="The 1000-point set starts with n_0 (the seed itself), not n_1; with n_1..n_1000 the mean is 0.4893973 and "
             "nothing matches. Overlapping and non-overlapping estimators agree at averaging factor 1 and differ at 10 "
             "and 100, which is the test that an implementation does not silently use the wrong one.")


# ---------------------------------------------------------------- 11
def fx11():
    P1 = np.diag([1.0, 4.0])
    P2 = np.diag([4.0, 1.0])
    def ci(wt):
        return np.linalg.inv(wt * np.linalg.inv(P1) + (1 - wt) * np.linalg.inv(P2))
    res = optimize.minimize_scalar(lambda wt: np.trace(ci(wt)), bounds=(0, 1), method="bounded", options={"xatol": 1e-10})
    Pci = ci(res.x)
    Pkf = np.linalg.inv(np.linalg.inv(P1) + np.linalg.inv(P2))
    add("FX-11-COV-INTERSECTION", "11", "Covariance intersection vs independent fusion",
        {"P1": P1.tolist(), "P2": P2.tolist(), "objective": "trace"},
        {"omega": r(res.x, 6), "P_CI": r(Pci, 6), "P_if_independent": r(Pkf, 6)},
        "P^-1 = w P1^-1 + (1 - w) P2^-1", "symmetry gives w = 0.5 and P = 1.6 I; independent fusion would claim 0.8 I",
        abs(res.x - 0.5) < 1e-6 and np.allclose(Pci, 1.6 * np.eye(2), atol=1e-6), "analytic")


def fx11_more():
    """Steady-state Kalman filter for a random walk observed in white noise; offset-intercept confounding."""
    q, rr = 0.04, 1.0
    P_prior = (q + math.sqrt(q * q + 4 * q * rr)) / 2
    K = P_prior / (P_prior + rr)
    P_post = (1 - K) * P_prior
    P = 1.0
    for _ in range(500):                                  # Riccati iteration
        Pp = P + q
        P = Pp * rr / (Pp + rr)
    n = 200_000
    g = np.random.default_rng(11)
    x = np.cumsum(g.normal(0, math.sqrt(q), n))
    z = x + g.normal(0, math.sqrt(rr), n)
    xh, err = 0.0, np.empty(n)
    for k in range(n):
        xh = xh + K * (z[k] - xh)
        err[k] = x[k] - xh
    v_emp = err[1000:].var()
    se = P_post * math.sqrt(2 / (n / 50))                 # conservative MCSE allowing for autocorrelation
    ok = abs(P - P_post) < 1e-12 and abs(v_emp - P_post) < 4 * se
    add("FX-11-KF-STEADY", "11", "Steady-state Kalman filter for a random walk in white noise",
        {"process_noise_q": q, "measurement_noise_r": rr, "steps": n},
        {"P_prior": r(P_prior), "gain": r(K), "P_posterior": r(P_post), "empirical_error_variance": r(v_emp, 4)},
        "closed-form root of P^2 - qP - qr = 0 for the prior variance",
        "Riccati iteration converges to the same posterior variance; the simulated filter error variance agrees",
        bool(ok), "analytic")

    # offset b and physical intercept c enter only through their sum unless an anchor measures b
    J_no = np.array([[1.0, 1.0]] * 5)                    # z_i = c + b + e_i
    J_anchor = np.vstack([J_no, [[0.0, 1.0]]])           # anchor: z_cal = b + e
    sv_no = np.linalg.svd(J_no, compute_uv=False)
    sv_an = np.linalg.svd(J_anchor, compute_uv=False)
    null = np.linalg.svd(J_no)[2][-1]
    ok2 = sv_no[-1] < 1e-12 and sv_an[-1] > 0.5 and abs(abs(null[0]) - abs(null[1])) < 1e-12
    add("FX-11-OFFSET-CONFOUNDING", "11", "Sensor offset and physical intercept are identifiable only with an anchor",
        {"model": "z_i = c + b + e_i (five readings); anchor z_cal = b + e"},
        {"singular_values_without_anchor": r(sv_no, 6), "singular_values_with_anchor": r(sv_an, 6),
         "null_direction": r(np.abs(null), 6)},
        "Jacobian rank and null space", "rank 1 without the anchor (null direction (1, -1)/sqrt 2); rank 2 with it",
        bool(ok2), "analytic")


# ---------------------------------------------------------------- 12
def fx12():
    v, rr = 4.0, 1.0
    eig = 0.5 * math.log(1 + v / rr)
    # MC check of EIG = E[log p(z|theta) - log p(z)]
    n = 1_000_000
    th = RNG.normal(0, math.sqrt(v), n)
    z = th + RNG.normal(0, math.sqrt(rr), n)
    ll = stats.norm.logpdf(z, th, math.sqrt(rr)) - stats.norm.logpdf(z, 0, math.sqrt(v + rr))
    m, se = mc_mean_se(ll)
    add("FX-12-EIG-SCALAR", "12", "Expected information gain of one Gaussian reading",
        {"prior_var": v, "noise_var": rr}, {"EIG_nats": r(eig)},
        "0.5 log(1 + v / r)", f"MC 1e6: {r(m, 6)} (MCSE {r(se, 2)})", abs(m - eig) < 4 * se, "analytic")

    # shared offset: n repeats with common offset variance s_b2 (nuisance), information about theta
    sb2 = 0.5
    def eig_n(nrep):
        # z_i = theta + b + e_i ; sufficient statistic mean with var r/n + sb2
        return 0.5 * math.log(1 + v / (rr / nrep + sb2))
    lim = 0.5 * math.log(1 + v / sb2)
    # independent route via log-determinants of the joint covariance
    def eig_logdet(nrep):
        Sz = v * np.ones((nrep, nrep)) + sb2 * np.ones((nrep, nrep)) + rr * np.eye(nrep)
        Sz_given = sb2 * np.ones((nrep, nrep)) + rr * np.eye(nrep)
        return 0.5 * (np.linalg.slogdet(Sz)[1] - np.linalg.slogdet(Sz_given)[1])
    ok = all(abs(eig_n(k) - eig_logdet(k)) < 1e-12 for k in (1, 2, 5, 20))
    add("FX-12-EIG-SHARED-OFFSET", "12", "Information saturation from a shared offset",
        {"prior_var": v, "noise_var": rr, "offset_var": sb2},
        {"EIG_n1": r(eig_n(1)), "EIG_n5": r(eig_n(5)), "EIG_n20": r(eig_n(20)), "EIG_limit": r(lim)},
        "0.5 ln(1 + prior_var / (noise_var/n + offset_var)) in nats", "joint log-determinant formula for n = 1, 2, 5, 20",
        bool(ok), "analytic")

    # Fisher information with parameter-dependent variance: z ~ N(theta, theta^2 c)
    th0, c = 2.0, 0.25
    I_formula = (1 / (c * th0**2)) + 0.5 * (2 / th0) ** 2
    zs = RNG.normal(th0, math.sqrt(c) * th0, 2_000_000)
    score = -1 / th0 + (zs - th0) / (c * th0**2) + (zs - th0) ** 2 / (c * th0**3)
    I_mc = np.mean(score**2)
    se = (score**2).std(ddof=1) / math.sqrt(zs.size)
    add("FX-12-FISHER-HETERO", "12", "Fisher information when the variance depends on the parameter",
        {"model": "z ~ N(theta, c theta^2)", "theta": th0, "c": c},
        {"I_mean_term": r(1 / (c * th0**2)), "I_variance_term": r(0.5 * (2 / th0) ** 2), "I_total": r(I_formula)},
        "mu'^T R^-1 mu' + 0.5 tr(R^-1 R' R^-1 R')", f"E[score^2] by MC 2e6: {r(I_mc, 5)} (MCSE {r(se, 2)})",
        abs(I_mc - I_formula) < 4 * se, "analytic")


def fx13():
    # regression dilution from measurement error in x, and the SIMEX extrapolation on the same model
    beta, vx, vu = 2.0, 1.0, 0.25
    lam = vx / (vx + vu)
    n = 400_000
    x = RNG.normal(0, math.sqrt(vx), n)
    w = x + RNG.normal(0, math.sqrt(vu), n)
    y = beta * x + RNG.normal(0, 0.5, n)
    naive = np.cov(w, y)[0, 1] / w.var(ddof=1)
    # SIMEX with quadratic extrapolant on the analytic curve b(z) = beta vx / (vx + (1 + z) vu)
    zs = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    bz = beta * vx / (vx + (1 + zs) * vu)
    coef = np.polyfit(zs, bz, 2)
    simex_quad = np.polyval(coef, -1.0)
    # independent route: normal equations of the quadratic fit solved exactly by hand-built Vandermonde
    Vm = np.vander(zs, 3)
    simex_alt = np.array([1.0, -1.0, 1.0]) @ np.linalg.solve(Vm.T @ Vm, Vm.T @ bz)
    ok = abs(naive - beta * lam) < 0.01 and abs(simex_alt - simex_quad) < 1e-10
    add("FX-13-ATTENUATION", "13", "Regression dilution from error in the regressor and SIMEX extrapolation",
        {"beta": beta, "var_x": vx, "var_u": vu, "simex_lambdas": zs.tolist()},
        {"reliability_ratio": r(lam), "naive_slope_expected": r(beta * lam), "simex_quadratic_at_minus_1": r(simex_quad),
         "simex_exact_at_minus_1": beta},
        "E[naive slope] = beta var_x / (var_x + var_u); SIMEX extrapolates b(zeta) to zeta = -1",
        f"MC 4e5 naive slope {r(naive, 5)}; the quadratic extrapolant recomputed from its normal equations "
        "gives the same value, which recovers part of the bias, not all of it", bool(ok),
        "analytic", note="The quadratic SIMEX extrapolant is approximate; the exact extrapolant here is rational.")

    d, se, margin = 0.1, 0.3, 0.5
    p_two = 2 * stats.norm.sf(abs(d) / se)
    lo, hi = d - stats.norm.ppf(0.95) * se, d + stats.norm.ppf(0.95) * se
    equivalent = lo > -margin and hi < margin
    add("FX-13-NOT-EQUIVALENT", "13", "A large p-value is not evidence of equivalence",
        {"difference": d, "se": se, "margin": margin, "alpha": 0.05},
        {"p_two_sided": r(p_two), "tost_90pct_ci": r([lo, hi]), "equivalent": bool(equivalent)},
        "two-sided z test; TOST via the 90 % interval inside (-margin, margin)",
        "interval endpoint 0.593 exceeds the margin 0.5 although p = 0.74", (not equivalent) and p_two > 0.7, "analytic")


def parse_strd(path):
    lines = path.read_text(encoding="ascii").splitlines()
    cert, sds = [], []
    for ln in lines:
        m = re.match(r"\s+B(\d+)\s+(\S+)\s+(\S+)", ln)
        if m and len(cert) == int(m.group(1)):
            cert.append(float(m.group(2)))
            sds.append(float(m.group(3)))
    rsd = next(float(ln.split()[-1]) for ln in (x.rstrip() for x in lines) if "Standard Deviation" in ln and "Residual" not in ln
               and re.search(r"Deviation\s+\S+$", ln))
    rng_line = next(ln for ln in lines if re.search(r"Data\s+\(lines \d+ to \d+\)", ln))
    first, last = map(int, re.search(r"lines (\d+) to (\d+)", rng_line).groups())
    data = np.array([[float(v) for v in ln.split()] for ln in lines[first - 1:last] if ln.strip()])
    return np.array(cert), np.array(sds), rsd, data


def lre(est, cert):
    est, cert = np.asarray(est), np.asarray(cert)
    with np.errstate(divide="ignore"):
        rel = np.abs(est - cert) / np.abs(cert)
        return np.where(rel == 0, 15.0, np.minimum(15.0, -np.log10(rel)))


def fx_strd(root):
    import hashlib
    cases = {"Norris": ("05", "straight-line calibration of ozone monitors", lambda x: np.column_stack([np.ones_like(x), x])),
             "Pontius": ("05", "quadratic load-cell calibration", lambda x: np.column_stack([np.ones_like(x), x, x**2])),
             "Longley": ("13", "ill-conditioned macroeconomic regression", None)}
    for name, (wp, what, design) in cases.items():
        path = root / "data" / "external" / "strd" / f"{name}.dat"
        cert, sds, rsd, data = parse_strd(path)
        y = data[:, 0]
        X = design(data[:, 1]) if design else np.column_stack([np.ones(len(y)), data[:, 1:]])
        # route 1: QR on column-scaled design; route 2: SVD least squares
        scale = np.abs(X).max(0)
        Q, R = np.linalg.qr(X / scale)
        b_qr = np.linalg.solve(R, Q.T @ y) / scale
        b_svd = np.linalg.lstsq(X / scale, y, rcond=None)[0] / scale
        resid = y - X @ b_qr
        rsd_hat = math.sqrt(resid @ resid / (len(y) - X.shape[1]))
        l_qr, l_svd = lre(b_qr, cert), lre(b_svd, cert)
        thresh = 9.0 if name != "Longley" else 7.0
        ok = l_qr.min() >= thresh and l_svd.min() >= thresh and lre(rsd_hat, rsd) >= thresh - 1
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        add(f"FX-{wp}-STRD-{name.upper()}", wp, f"NIST StRD {name}: {what}",
            {"file": f"data/external/strd/{name}.dat", "sha256": digest, "observations": int(len(y)),
             "parameters": int(len(cert)), "source": "https://www.itl.nist.gov/div898/strd/lls/data/LINKS/DATA/" + name + ".dat"},
            {"certified_estimates": cert.tolist(), "certified_sd": sds.tolist(), "certified_residual_sd": rsd,
             "min_LRE_QR_scaled": r(l_qr.min(), 3), "min_LRE_SVD_scaled": r(l_svd.min(), 3)},
            "certified values printed in the dataset file (read)",
            f"two least-squares routes (QR and SVD on a column-scaled design) reach at least {thresh:g} correct digits "
            f"(log relative error) for every parameter", bool(ok), "published_value_reproduced",
            note="Repository tests should require an LRE threshold justified by the problem's condition number, as in the "
                 "StRD guidance; record the achieved LRE. Confirm redistribution terms on the StRD site before copying the "
                 "files into the repository; otherwise download them in a test fixture step.")


def fx12_designs():
    """Analytic optimal designs: D-optimal quadratic regression and c-optimal straight-line calibration."""
    f = lambda x: np.array([1.0, x, x * x])
    pts, w = np.array([-1.0, 0.0, 1.0]), np.array([1, 1, 1]) / 3
    M = sum(wi * np.outer(f(xi), f(xi)) for xi, wi in zip(pts, w))
    Minv = np.linalg.inv(M)
    xs = np.linspace(-1, 1, 20001)
    d = np.array([f(x) @ Minv @ f(x) for x in xs])
    # independent check: a multiplicative weight algorithm on a fine grid converges to the same design
    grid = np.linspace(-1, 1, 201)
    F = np.stack([f(x) for x in grid])
    wt = np.full(grid.size, 1 / grid.size)
    for _ in range(20000):
        Mg = F.T @ (wt[:, None] * F)
        dg = np.einsum("ij,jk,ik->i", F, np.linalg.inv(Mg), F)
        wt *= dg / 3
    mass = {float(x): float(round(wt[np.abs(grid - x) <= 0.021].sum(), 4)) for x in (-1.0, 0.0, 1.0)}
    ok_d = (abs(np.linalg.det(M) - 4 / 27) < 1e-12 and abs(d.max() - 3) < 1e-9
            and all(abs(v - 1 / 3) < 2e-3 for v in mass.values()) and sum(mass.values()) > 0.995)
    add("FX-12-DOPT-QUADRATIC", "12", "D-optimal design for quadratic regression on [-1, 1] and its equivalence-theorem certificate",
        {"model": "E y = b0 + b1 x + b2 x^2", "region": [-1, 1]},
        {"support": [-1, 0, 1], "weights": [1 / 3, 1 / 3, 1 / 3], "det_M": r(4 / 27), "max_sensitivity": r(d.max()),
         "multiplicative_algorithm_mass": mass},
        "Kiefer-Wolfowitz: d(x) = f(x)^T M^-1 f(x) <= p with equality at the support",
        "maximum of the sensitivity function equals p = 3 at -1, 0, 1; a multiplicative weight algorithm on a 201-point "
        "grid puts mass 1/3 within 0.02 of each support point after 20000 iterations (it converges slowly near the support)", bool(ok_d), "analytic")

    # c-optimal calibration design for predicting at x0 = 0.6 on [-1, 1]
    x0 = 0.6
    def var_factor(wplus):
        m1 = wplus - (1 - wplus)
        Mc = np.array([[1, m1], [m1, 1]])
        g = np.array([1, x0])
        return g @ np.linalg.inv(Mc) @ g
    v_equal = var_factor(0.5)
    wc = (1 + x0) / 2
    v_copt = var_factor(wc)
    det_c = 1 - (2 * wc - 1) ** 2
    res = optimize.minimize_scalar(lambda wp: var_factor(wp), bounds=(0.01, 0.99), method="bounded", options={"xatol": 1e-10})
    ok_c = (abs(v_equal - 1.36) < 1e-12 and abs(v_copt - 1.0) < 1e-12 and abs(det_c - 0.64) < 1e-12
            and abs(res.x - wc) < 1e-6 and res.fun > 1.0 - 1e-9)
    add("FX-12-COPT-CALIBRATION", "12", "c-optimal straight-line design for one prediction point: masses (1 +- x0)/2",
        {"region": [-1, 1], "x0": x0, "design_family": "masses at -1 and +1"},
        {"variance_factor_equal_weights": r(v_equal), "variance_factor_c_optimal": r(v_copt, 6),
         "c_optimal_mass_at_plus_1": r(wc), "det_M_c_optimal": r(det_c, 6),
         "numerical_minimizer_mass_at_plus_1": r(res.x, 6), "numerical_minimum_over_end_point_designs": r(res.fun, 9)},
        "variance of the predicted mean (1, x0) M^-1 (1, x0)^T for two-point designs at -1 and +1, which equals "
        "(1 - 2 m1 x0 + x0^2)/(1 - m1^2) with m1 = 2 w - 1; at m1 = x0 it is exactly 1",
        "equal weights give 1.36; the c-optimal masses (1 +- x0)/2 give exactly 1, the lower bound e1^T M e1 = 1 that "
        "holds for every design; bounded minimization over w in (0.01, 0.99) finds the same mass", bool(ok_c), "analytic",
        note="At the c-optimal masses M stays non-singular (det 0.64), so both coefficients remain estimable; the "
             "one-point design at x0 is also c-optimal but singular. A real calibration needs interior points for a "
             "lack-of-fit check (05 D).")


def fx13_bands_09_clock():
    """Pointwise versus simultaneous bands for a Gaussian curve; clock offset and drift from anchors."""
    m = 50
    tgrid = np.linspace(0, 1, m)
    C = np.exp(-((tgrid[:, None] - tgrid[None, :]) ** 2) / (2 * 0.1**2)) + 1e-10 * np.eye(m)
    L = np.linalg.cholesky(C)
    g = np.random.default_rng(13)
    cal = (g.standard_normal((200_000, m)) @ L.T)
    c_sim = float(np.quantile(np.abs(cal).max(1), 0.95))          # calibration sample for the simultaneous constant
    val = (g.standard_normal((200_000, m)) @ L.T)                  # independent validation sample
    z = stats.norm.ppf(0.975)
    joint_pointwise = float(np.mean(np.all(np.abs(val) <= z, axis=1)))
    joint_sim = float(np.mean(np.all(np.abs(val) <= c_sim, axis=1)))
    se = math.sqrt(0.95 * 0.05 / 200_000)
    se_comb = math.sqrt(2) * se          # calibration quantile and validation coverage are equally noisy
    ok13 = joint_pointwise < 0.9 and abs(joint_sim - 0.95) < 3 * se_comb and c_sim > z
    add("FX-13-SIMULTANEOUS-BAND", "13", "Pointwise 95 % bands under-cover a whole curve; a max-statistic band does not",
        {"points": m, "grid": "linspace(0, 1, 50)", "covariance": "exp(-(t - t')^2 / (2 * 0.1^2)), unit variance",
         "draws": 200_000, "rng": "numpy default_rng(13); calibration and validation samples drawn in sequence"},
        {"pointwise_constant": r(z), "simultaneous_constant": r(c_sim, 4), "joint_coverage_pointwise": r(joint_pointwise, 4),
         "joint_coverage_simultaneous": r(joint_sim, 4), "combined_mcse": r(se_comb, 2),
         "deviation_in_combined_mcse": r((joint_sim - 0.95) / se_comb, 2)},
        "max |Z(t)| quantile from one simulated sample, evaluated on an independent sample",
        "the simultaneous constant calibrated on one sample covers 95 % of independent curves within 3 combined MCSE "
        "(calibration and validation samples of equal size, so sqrt(2) times the binomial MCSE); the pointwise "
        "constant 1.96 covers far fewer", bool(ok13), "analytic")

    # clock alignment: device time = (1 + drift) * reference time + offset, anchors with timing noise
    t_ref = np.linspace(0, 3600, 13)
    offset, drift, sig = 0.250, 20e-6, 0.002
    dev = (1 + drift) * t_ref + offset + g.normal(0, sig, t_ref.size)
    X = np.column_stack([np.ones_like(t_ref), t_ref])
    beta, *_ = np.linalg.lstsq(X, dev, rcond=None)
    cov = sig**2 * np.linalg.inv(X.T @ X)
    # independent check: repeated-experiment coverage of the 95 % interval for the drift
    hits, reps = 0, 4000
    for _ in range(reps):
        d2 = (1 + drift) * t_ref + offset + g.normal(0, sig, t_ref.size)
        b2 = np.linalg.lstsq(X, d2, rcond=None)[0]
        hits += abs((b2[1] - 1) - drift) <= 1.96 * math.sqrt(cov[1, 1])
    cov_rate = hits / reps
    ok09 = abs(cov_rate - 0.95) < 4 * math.sqrt(0.95 * 0.05 / reps)
    add("FX-09-CLOCK-ALIGN", "09", "Clock offset and drift from synchronization anchors with their covariance",
        {"anchors_s": t_ref.tolist(), "true_offset_s": offset, "true_drift": drift, "timing_noise_s": sig,
         "coverage_replications": reps, "interval": "drift +- 1.96 u_drift with the timing noise known (z interval)"},
        {"u_offset_s": r(math.sqrt(cov[0, 0]), 4), "u_drift": r(math.sqrt(cov[1, 1]), 4),
         "corr_offset_drift": r(cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]), 4), "interval_coverage_drift": r(cov_rate, 4),
         "coverage_mcse": r(math.sqrt(0.95 * 0.05 / reps), 2)},
        "ordinary least squares on anchor pairs with known timing noise; u_offset is the intercept at the first anchor "
        "(t = 0)", "95 % drift intervals cover the true drift in repeated experiments within 4 MCSE", bool(ok09), "analytic",
        note="Offset and drift estimates are correlated unless the time origin is centred on the anchors; aligned "
             "timestamps inherit that covariance.")


# ---------------------------------------------------------------- 14
def fx14():
    p_nc = stats.norm.cdf(-1)
    add("FX-14-SPECIFIC-RISK", "14", "Specific nonconformity probability for a normal posterior and a lower limit",
        {"mean": 505, "sd": 5, "lower_limit": 500}, {"P_nonconforming": r(p_nc)},
        "Phi((L - mean)/sd)", "quadrature of the normal density below 500",
        abs(integrate.quad(lambda q: stats.norm.pdf(q, 505, 5), -np.inf, 500)[0] - p_nc) < 1e-10, "analytic")

    # global risks: process N(10, 1), tolerance [8, 12], measurement sd 0.25, acceptance [8 + g, 12 - g]
    mu0, s0, um, TL, TU = 10.0, 1.0, 0.25, 8.0, 12.0
    def risks(g):
        AL, AU = TL + g, TU - g
        def acc_prob(q):
            return stats.norm.cdf((AU - q) / um) - stats.norm.cdf((AL - q) / um)
        f = lambda q: stats.norm.pdf(q, mu0, s0)
        cons = integrate.quad(lambda q: f(q) * acc_prob(q), -np.inf, TL)[0] + integrate.quad(lambda q: f(q) * acc_prob(q), TU, np.inf)[0]
        prod = integrate.quad(lambda q: f(q) * (1 - acc_prob(q)), TL, TU)[0]
        return cons, prod
    c0, p0 = risks(0.0)
    cg, pg = risks(2 * um)
    # independent MC
    n = 4_000_000
    q = RNG.normal(mu0, s0, n)
    ymeas = q + RNG.normal(0, um, n)
    conf = (q >= TL) & (q <= TU)
    acc = (ymeas >= TL) & (ymeas <= TU)
    c_mc, p_mc = np.mean(acc & ~conf), np.mean(~acc & conf)
    se_c = math.sqrt(c0 * (1 - c0) / n)
    se_p = math.sqrt(p0 * (1 - p0) / n)
    ok = abs(c_mc - c0) < 4 * se_c and abs(p_mc - p0) < 4 * se_p and cg < c0 and pg > p0
    add("FX-14-GLOBAL-RISK", "14", "Global consumer and producer risk with and without a guard band",
        {"process": "N(10, 1)", "tolerance": [TL, TU], "u_measurement": um, "guard_band": "w = 2 u, acceptance [8.5, 11.5]"},
        {"consumer_risk_w0": r(c0), "producer_risk_w0": r(p0), "consumer_risk_w2u": r(cg), "producer_risk_w2u": r(pg),
         "conditional_consumer_risk_w0": r(c0 / (c0 + integrate.quad(lambda qq: stats.norm.pdf(qq, mu0, s0) * (stats.norm.cdf((TU - qq) / um) - stats.norm.cdf((TL - qq) / um)), TL, TU)[0]))},
        "joint probabilities P(accept and q outside) and P(reject and q inside) by quadrature",
        f"MC 4e6: consumer {r(c_mc, 4)}, producer {r(p_mc, 4)}; guard band lowers consumer and raises producer risk",
        bool(ok), "analytic",
        note="Conditional risk divides by P(accept); store numerator and denominator separately.")

    # EVPI and EVSI, conjugate normal, accept/reject with linear loss
    m0, v0, L, s2 = 0.3, 1.0, 0.0, 0.5   # accept pays q, reject pays 0: value of accepting is E[q]
    sd0 = math.sqrt(v0)
    evpi = sd0 * stats.norm.pdf(m0 / sd0) - m0 * stats.norm.cdf(-m0 / sd0) if m0 > 0 else None
    # E[max(q, 0)] - max(E q, 0)
    emax = m0 * stats.norm.cdf(m0 / sd0) + sd0 * stats.norm.pdf(m0 / sd0)
    evpi = emax - max(m0, 0)
    # one observation with noise variance s2: preposterior sd of the posterior mean
    sp = math.sqrt(v0**2 / (v0 + s2))
    emax_s = m0 * stats.norm.cdf(m0 / sp) + sp * stats.norm.pdf(m0 / sp)
    evsi = emax_s - max(m0, 0)
    qs = RNG.normal(m0, sd0, 2_000_000)
    evpi_mc = np.mean(np.maximum(qs, 0)) - max(m0, 0)
    zz = qs + RNG.normal(0, math.sqrt(s2), qs.size)
    post_mean = (m0 * s2 + zz * v0) / (v0 + s2)
    evsi_mc = np.mean(np.maximum(post_mean, 0)) - max(m0, 0)
    ok = 0 <= evsi <= evpi and abs(evpi_mc - evpi) < 0.002 and abs(evsi_mc - evsi) < 0.002
    add("FX-14-EVPI-EVSI", "14", "EVPI and EVSI for accept/reject with value q, conjugate normal",
        {"prior_mean": m0, "prior_var": v0, "observation_noise_var": s2, "actions": "accept (value q) or reject (0)"},
        {"EVPI": r(evpi), "EVSI_one_obs": r(evsi), "preposterior_sd": r(sp)},
        "E[max(m, 0)] for normal m minus max(E m, 0)",
        f"MC 2e6: EVPI {r(evpi_mc, 5)}, EVSI {r(evsi_mc, 5)}; 0 <= EVSI <= EVPI", bool(ok), "analytic")


def fx14b():
    # calibration versus repeats: decision accept (value theta) / reject (0); z_i = theta + b + e_i
    m0, v0, se2, sb2, vc = 0.3, 1.0, 1.0, 0.5, 0.05
    cost_rep, cost_cal = 0.002, 0.010

    def evsi(r_eff):
        sp = math.sqrt(v0**2 / (v0 + r_eff))
        return m0 * stats.norm.cdf(m0 / sp) + sp * stats.norm.pdf(m0 / sp) - max(m0, 0)

    rA = se2 / 10 + sb2
    rB = se2 / 2 + sb2 * vc / (sb2 + vc)
    eA, eB = evsi(rA), evsi(rB)
    netA, netB = eA - 10 * cost_rep, eB - (2 * cost_rep + cost_cal)
    # independent: simulate the preposterior decision value for option B with the full model
    n = 2_000_000
    th = RNG.normal(m0, math.sqrt(v0), n)
    b = RNG.normal(0, math.sqrt(sb2), n)
    zbar = th + b + RNG.normal(0, math.sqrt(se2 / 2), n)
    cal = b + RNG.normal(0, math.sqrt(vc), n)
    bhat = cal * sb2 / (sb2 + vc)
    y = zbar - bhat  # theta + residual offset + noise; residual var sb2 vc/(sb2+vc)
    post = (m0 * rB + y * v0) / (v0 + rB)
    eB_mc = np.mean(np.maximum(post, 0) * 1.0) - max(m0, 0)
    ok = abs(eB_mc - eB) < 0.002 and eB > eA and netB > netA
    add("FX-14-CAL-VS-REPEATS", "14", "One independent calibration plus two repeats beats ten repeats under a shared offset",
        {"prior_mean": m0, "prior_var": v0, "repeat_noise_var": se2, "shared_offset_var": sb2, "calibration_noise_var": vc,
         "cost_per_repeat": cost_rep, "cost_per_calibration": cost_cal, "option_A": "10 repeats", "option_B": "2 repeats + 1 calibration"},
        {"r_eff_A": r(rA), "r_eff_B": r(rB), "EVSI_A": r(eA), "EVSI_B": r(eB), "net_A": r(netA), "net_B": r(netB)},
        "normal preposterior EVSI with effective noise variance r_eff",
        f"MC 2e6 for option B: EVSI {r(eB_mc, 5)}; B dominates A in EVSI and net value", bool(ok), "analytic",
        note="Repeats cannot reduce the shared offset; this is the decision-theoretic form of the precision floor of 08.")


def fx14_jcgm106():
    """JCGM 106:2012 examples of 7.3, 7.4, 9.5.3 and 9.5.4 (read in the free BIPM PDF)."""
    Phi = stats.norm.cdf
    zener = Phi((-5.40 - (-5.47)) / 0.05)
    container = Phi((509.7 - 490) / 8.6)
    oil = Phi((16.3 - 13.6) / 1.8) - Phi((12.5 - 13.6) / 1.8)
    # resistors: process N(1500, 0.12^2), tolerance [1499.8, 1500.2], u_m = 0.04, acceptance [1499.82, 1500.18]
    y0, u0, um, TL, TU, AL, AU = 1500.0, 0.12, 0.04, 1499.8, 1500.2, 1499.82, 1500.18
    F = lambda z: Phi((AU - y0 - u0 * z) / um) - Phi((AL - y0 - u0 * z) / um)
    zl, zu = (TL - y0) / u0, (TU - y0) / u0
    RC = integrate.quad(lambda z: F(z) * stats.norm.pdf(z), -np.inf, zl)[0] + integrate.quad(lambda z: F(z) * stats.norm.pdf(z), zu, np.inf)[0]
    RP = integrate.quad(lambda z: (1 - F(z)) * stats.norm.pdf(z), zl, zu)[0]
    pconf = Phi(zu) - Phi(zl)
    accepted = 1 - RP - (1 - pconf) + RC  # P(accept) = P(conform) - RP + RC
    # independent Monte Carlo of the resistor inspection
    n = 4_000_000
    g = np.random.default_rng(106)
    y = g.normal(y0, u0, n)
    ym = y + g.normal(0, um, n)
    conf = (y >= TL) & (y <= TU)
    acc = (ym >= AL) & (ym <= AU)
    rc_mc, rp_mc = np.mean(acc & ~conf), np.mean(~acc & conf)
    # ball bearings: gamma(4, 4) prior, T = 2, u_m = 0.25, A = T - 2 r u_m; solve R_C(r) = 0.001
    prior = stats.gamma(a=4, scale=1 / 4)
    p_nc = prior.sf(2.0)

    def RC_r(r_):
        A = 2.0 - 2 * r_ * 0.25
        return integrate.quad(lambda e: (Phi((A - e) / 0.25) - Phi(-e / 0.25)) * prior.pdf(e), 2.0, np.inf)[0]

    r_star = optimize.brentq(lambda r_: RC_r(r_) - 0.001, -1, 2)
    A_star = 2.0 - 2 * r_star * 0.25
    RP_star = integrate.quad(lambda e: (1 - Phi((A_star - e) / 0.25)) * prior.pdf(e), 0, 2.0)[0]
    ok = (round(zener, 2) == 0.92 and round(container, 2) == 0.99 and round(oil, 2) == 0.66
          and round(RC, 2) == 0.01 and round(RP, 2) == 0.07 and round(pconf, 2) == 0.90
          and abs(rc_mc - RC) < 4 * math.sqrt(RC / n) and abs(rp_mc - RP) < 4 * math.sqrt(RP / n)
          and round(p_nc, 3) == 0.042 and abs(r_star - 0.65) < 0.02 and round(A_star, 1) == 1.7)
    add("FX-14-JCGM106", "14", "JCGM 106 worked examples: specific conformance probabilities and global risks",
        {"zener": {"y": -5.47, "u": 0.05, "upper_limit": -5.40}, "container": {"y": 509.7, "u": 8.6, "lower_limit": 490},
         "oil": {"y": 13.6, "u": 1.8, "limits": [12.5, 16.3]},
         "resistors": {"process": [1500, 0.12], "u_m": 0.04, "tolerance": [1499.8, 1500.2], "acceptance": [1499.82, 1500.18]},
         "bearings": {"prior": "gamma(4, 4)", "T": 2, "u_m": 0.25, "target_RC": 0.001}},
        {"p_c_zener": r(zener, 5), "p_c_container": r(container, 5), "p_c_oil": r(oil, 5),
         "resistor_p_conform": r(pconf, 5), "resistor_RC": r(RC, 5), "resistor_RP": r(RP, 5),
         "resistor_P_accept": r(accepted, 5), "bearing_p_nonconforming": r(p_nc, 5),
         "bearing_r_for_RC_0.001": r(r_star, 4), "bearing_A_um": r(A_star, 4), "bearing_RP_at_r": r(RP_star, 4)},
        "conformance probabilities (JCGM 106 expressions 10, 11) and global risks (9.5.2, A.15-A.17) by quadrature",
        "printed values reproduced: 0.92, 0.99, 0.66 (the text rounds Phi(1.5) - Phi(-0.6) as 0.93 - 0.27), "
        "resistors p_c 0.90, R_C 0.01, R_P 0.07 (Monte Carlo 4e6 agrees), bearings non-conformance 0.042, "
        "r about 0.65 and A = 1.7 um for R_C = 0.1 %", bool(ok), "published_value_reproduced",
        note="JCGM 106 rounds z = -0.611 to -0.6 in its working; the unrounded value 0.6626 gives the same printed "
             "0.66. Of the bearings that fail inspection at r = 0.6563, most conform: the producer risk 0.0755 is a joint "
             "probability, and the conditional probability of conformity given rejection is about 0.64.")


def fx14_gum5_ex10():
    """JCGM GUM-5:2026 Example 10 (read): air quality (TSPM) conformity with a lognormal prior."""
    mu, sg, rel = -2.325, 0.434, 0.07
    TU = 0.2

    def P(rho, rh):
        return stats.lognorm.pdf(rho, s=sg, scale=math.exp(mu)) * stats.norm.pdf(rh, rho, rel * rh)

    r_ = np.linspace(1e-5, 1.2, 6001)
    R, H = np.meshgrid(r_, r_, indexing="ij")
    J = P(R, H)
    d = r_[1] - r_[0]
    Z = J.sum() * d * d

    def risks(AU):
        return J[(R >= TU) & (H <= AU)].sum() * d * d / Z, J[(R <= TU) & (H >= AU)].sum() * d * d / Z

    out = {f"AU_{a}": r(risks(a), 4) for a in (0.17, 0.2, 0.22)}
    au_p01 = optimize.brentq(lambda a: risks(a)[1] - 0.001, 0.2, 0.25, xtol=1e-5)

    def spec(rh, consumer):
        num = integrate.quad(lambda x: P(x, rh), TU, np.inf)[0] if consumer else integrate.quad(lambda x: P(x, rh), 0, TU)[0]
        return num / integrate.quad(lambda x: P(x, rh), 0, np.inf)[0]

    sc, sp = spec(0.190, True), spec(0.225, False)
    # independent route for AU = TU: nested adaptive quadrature over the measured value
    inner_all = lambda rh: integrate.quad(lambda x: P(x, rh), 0, np.inf, limit=200)[0]
    Zq = integrate.quad(inner_all, 1e-6, 2.0, limit=200)[0]
    cq = integrate.quad(lambda rh: integrate.quad(lambda x: P(x, rh), TU, np.inf, limit=200)[0], 1e-6, TU, limit=200)[0] / Zq
    c2, p2 = risks(0.2)
    ok = (round(100 * c2, 1) == 0.5 and round(100 * p2, 1) == 0.9 and abs(cq - c2) < 2e-5
          and round(100 * risks(0.17)[0], 3) == 0.002 and round(100 * risks(0.17)[1], 1) == 5.8
          and round(100 * risks(0.22)[0], 1) == 1.7 and round(100 * sp) == 11)
    add("FX-14-GUM5-EX10", "14", "GUM-5 Example 10: air-quality conformity with a lognormal population prior",
        {"prior": "lognormal(mu = -2.325, sigma = 0.434) mg/m3", "likelihood": "N(rho, (0.07 rho_hat)^2)", "T_U": TU},
        {**out, "AU_for_producer_risk_0.001": r(au_p01, 4), "specific_consumer_risk_rho_hat_0.190": r(sc, 4),
         "specific_producer_risk_rho_hat_0.225": r(sp, 4), "consumer_risk_AU_0.2_by_nested_quadrature": r(cq, 4)},
        "joint density of prior and likelihood normalized as in the GUM-5 R code; global risks by 2-D grid; specific "
        "risks by 1-D quadrature",
        "GUM-5 10.6.3 and 10.7.2 reproduced: 0.5 % and 0.9 % at A_U = T_U (confirmed by nested quadrature), 0.002 % and "
        "5.8 % at A_U = 0.17, consumer 1.7 % at A_U = 0.22, specific producer risk about 11 % at 0.225 mg/m3",
        bool(ok), "published_value_reproduced",
        note="At A_U = 0.22 the producer risk is 0.0011, still above 0.1 %; the text's 'at least 0.22' is a necessary bound, "
             "the limit that gives exactly 0.1 % is about 0.221. The likelihood's standard deviation is proportional to "
             "the measured value, so the 'joint density' of the R code is not a normalized generative model in the "
             "measured value; it is normalized numerically by the constant C.")


# ---------------------------------------------------------------- 15
def fx15():
    b0, sb, drift, sd_drift, tol = 0.0, 0.05, 0.02, 0.01, 0.3   # per month
    def p_oot(tm):
        mean = b0 + drift * tm
        var = sb**2 + (sd_drift * tm) ** 2
        s = math.sqrt(var)
        return stats.norm.sf((tol - mean) / s) + stats.norm.cdf((-tol - mean) / s)
    months = [3, 6, 9, 12, 18]
    pr = {str(t): r(p_oot(t), 6) for t in months}
    longest = max(t for t in range(1, 61) if p_oot(t) <= 0.05)
    n = 1_000_000
    bb = RNG.normal(b0, sb, n)
    dd = RNG.normal(drift, sd_drift, n)
    dev = bb + dd * 12
    pmc = np.mean(np.abs(dev) > tol)
    ok = abs(pmc - p_oot(12)) < 4 * math.sqrt(p_oot(12) * (1 - p_oot(12)) / n)
    add("FX-15-DRIFT-OOT", "15", "Out-of-tolerance probability under uncertain linear drift",
        {"initial_bias_sd": sb, "drift_mean_per_month": drift, "drift_sd_per_month": sd_drift, "tolerance": tol},
        {"P_oot_by_month": pr, "longest_interval_with_P_oot_le_0.05_months": longest},
        "deviation ~ N(b0 + d t, s_b^2 + s_d^2 t^2)", f"MC at 12 months: {r(pmc, 5)}", bool(ok), "analytic")


def main() -> int:
    root = Path(sys.argv[1])
    for f in (fx02, fx03, fx03b, fx03_tn1900, fx03_jcgm, fx03_gum5_ex7, fx03_jcgm102_polar, fx03_gum5_ex6, fx03_gum5_ex3_ex14, fx03_gum5_ex15, fx03_gum_h2, fx03_gum5_ex4, fx03_gum5_ex16, fx03_gum5_ex8, fx03_gum5_ex2, fx03_gum5_ex5, fx05_gum5_ex11, fx03_jcgm101_mass, fx03_gum_h4, fx02_gum_h6, fx10_tn1900_e20, fx06_tn1900_e21, fx05_tn1900_e17, fx05_tn1900_e7, fx16_tn1900_e14, fx09_tn1900_e22, fx13_tn1900_e19, fx06_tn1900_e23, fx06_tn1900_e24, fx05_tn1900_e25, fx05_tn1900_e27, fx06_tn1900_e12, fx03_tn1900_e11, fx06_tn1900_e10, fx03_tn1900_e4, fx03_tn1900_e26, fx02_tn1900_e1, fx03_tn1900_e13, fx03_tn1900_e8_e9, fx03_tn1900_e15, fx05_tn1900_e16, fx06_tn1900_e30, fx13_tn1900_e33, fx06_tn1900_e31, fx06_tn1900_e28, fx03_jcgm102_additive, fx03_jcgm102_rx, fx04_quant_averaging, fx15_shared_standard, fx16_lab_baselines, fx16_lab25_baselines, fx05_tn1900_e18, fx04, fx05, fx05_gum5_ex9, fx05_gum5_ex1, fx05_gum5_ex13, fx05_gum_h3, fx06, fx07, fx07_nist_eddy, fx08, fx08_nist_samplesize, fx09, fx10, fx10_sp1065, fx11, fx11_more, fx12, fx12_designs, fx13, fx13_bands_09_clock, fx14, fx14b, fx14_jcgm106, fx14_gum5_ex10, fx15):
        f()
    fx_strd(root)
    fx06_nist_nested(root)
    fx06_gum5_ex12()
    fx06_gum_h5()
    ids = [x["id"] for x in FIX]
    assert len(ids) == len(set(ids)), "duplicate fixture id"
    out = {"generator": "tools/compute_fixtures.py", "seed": 20261202, "numpy": np.__version__,
           "scipy": __import__("scipy").__version__, "fixtures": FIX}
    (root / "data" / "fixtures.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for x in FIX:
        print(f"{x['id']:28s} {x['check']:7s} {x['evidence']}")
    print("fixtures:", len(FIX), "failed:", FAILED)
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())

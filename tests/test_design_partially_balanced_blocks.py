"""Tests for group divisible designs and inter-block recovery.

The roadmap names no stored fixture for these tools, so no test name carries
an ``FX-`` identifier. Every expected number is recomputed here by a route
independent of the code under test:

* the concurrences of the constructed designs are counted with
  ``collections.Counter`` and compared with the parameters written by hand
  (``b = n^2``, ``r = n``, ``k = m``, ``lambda_1 = 0``, ``lambda_2 = 1`` of
  the transversal design; the difference multiset of a base block for the
  cyclic one);
* the information matrix is compared with the Schur complement written
  again here from dense block and treatment dummy matrices, with the
  closed form ``r I - (r I + lambda_1 A_1 + lambda_2 A_2) / k`` and with the
  eigenvalue relations on explicit eigenvectors; the efficiency factors with
  hand values; the average efficiency with an exact rational trace of the
  inverse;
* the intra-block effects are compared with a least-squares fit of block and
  treatment dummies by Householder QR, and with
  :func:`uncertis.measurement.design.analyze_bibd` when the two concurrences are equal;
* the combined estimate, its covariance and the REML objective are compared
  with a dense generalized least-squares solve written here with its own
  Gaussian elimination (no call to the code under test), and the REML
  estimate with a fine scan of the dense objective;
* the comparison of variances is a seeded simulation judged against its
  Monte Carlo standard error and against the exact variances, never an
  expected value.

References:
    [EQ-MEAS-DOE-070], [EQ-MEAS-DOE-071], [EQ-MEAS-DOE-072],
    [EQ-MEAS-DOE-073], [EQ-MEAS-DOE-074], [EQ-MEAS-DOE-075],
    [EQ-MEAS-DOE-076].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections import Counter
from fractions import Fraction

from uncertis.measurement.design import (
    GroupDivisibleDesign,
    all_subsets_bibd,
    analyze_bibd,
    analyze_ibd_combined,
    analyze_ibd_intrablock,
    check_group_divisible,
    cyclic_group_divisible,
    ibd_concurrence_matrix,
    ibd_recovery_study,
    ibd_reml_objective,
    transversal_group_divisible,
)
from uncertis.numerics.linalg import householder_qr

# ----------------------------------------------------------------------
# Independent dense helpers (no call to the code under test)
# ----------------------------------------------------------------------


def gauss_solve(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve ``a x = b`` by Gaussian elimination with partial pivoting.

    Args:
        a: Square matrix.
        b: Right-hand side.

    Returns:
        The solution.

    References:
        [EQ-MEAS-DOE-074]. No mathematical equation of the package is used.

    """
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][j] * x[j] for j in range(i + 1, n))) / m[i][i]
    return x


def gauss_logdet(a: list[list[float]]) -> float:
    """Return ``log |det a|`` of a matrix with a positive determinant.

    Args:
        a: Square matrix.

    Returns:
        The logarithm of the determinant by elimination.

    References:
        [EQ-MEAS-DOE-075]. No mathematical equation of the package is used.

    """
    n = len(a)
    m = [row[:] for row in a]
    total = 0.0
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[piv] = m[piv], m[col]
        total += math.log(abs(m[col][col]))
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n):
                m[r][c] -= f * m[col][c]
    return total


def exact_inverse(a: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the exact inverse by Gauss-Jordan elimination.

    Args:
        a: Invertible rational matrix.

    Returns:
        The inverse.

    References:
        [EQ-MEAS-DOE-071]. No mathematical equation of the package is used.

    """
    n = len(a)
    m = [row[:] + [Fraction(int(i == j)) for j in range(n)] for i, row in enumerate(a)]
    for col in range(n):
        piv = next(r for r in range(col, n) if m[r][col] != 0)
        m[col], m[piv] = m[piv], m[col]
        pv = m[col][col]
        m[col] = [x / pv for x in m[col]]
        for r in range(n):
            if r != col and m[r][col] != 0:
                f = m[r][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    return [row[n:] for row in m]


def dense_design(
    blocks: list[list[int]], v: int
) -> tuple[list[list[float]], list[int]]:
    """Return the matrix ``[1, treatment dummies]`` and the block of each run.

    Args:
        blocks: Treatments of each block.
        v: Number of treatments; the last one is the reference.

    Returns:
        The ``n x v`` matrix and the block index of each row.

    References:
        [EQ-MEAS-DOE-074]. No mathematical equation of the package is used.

    """
    x: list[list[float]] = []
    blk: list[int] = []
    for j, block in enumerate(blocks):
        for t in block:
            x.append([1.0] + [1.0 if t == c else 0.0 for c in range(v - 1)])
            blk.append(j)
    return x, blk


def dense_gls(
    blocks: list[list[int]], y_flat: list[float], v: int, rho: float
) -> dict[str, object]:
    """Solve the generalized least-squares problem with the full ``V``.

    ``V0 = I + rho Z Z'`` is formed as an ``n x n`` matrix and used in
    ``beta = (X' V0^-1 X)^-1 X' V0^-1 y``.

    Args:
        blocks: Treatments of each block.
        y_flat: Responses in block order.
        v: Number of treatments.
        rho: Block variance ratio.

    Returns:
        The coefficients, the centred effects, the covariance factor of the
        centred effects, the weighted residual sum of squares and the REML
        objective.

    References:
        [EQ-MEAS-DOE-074], [EQ-MEAS-DOE-075].

    """
    x, blk = dense_design(blocks, v)
    n = len(y_flat)
    v0 = [
        [
            (1.0 if i == k else 0.0) + (rho if blk[i] == blk[k] else 0.0)
            for k in range(n)
        ]
        for i in range(n)
    ]
    vx = [gauss_solve(v0, [x[i][a] for i in range(n)]) for a in range(v)]
    vy = gauss_solve(v0, y_flat)
    m = [
        [sum(x[i][a] * vx[c][i] for i in range(n)) for c in range(v)] for a in range(v)
    ]
    rhs = [sum(x[i][a] * vy[i] for i in range(n)) for a in range(v)]
    beta = gauss_solve(m, rhs)
    r2 = sum(y_flat[i] * vy[i] for i in range(n)) - sum(
        rhs[a] * beta[a] for a in range(v)
    )
    minv = [gauss_solve(m, [float(i == j) for i in range(v)]) for j in range(v)]
    bt = beta[1:]
    mean_b = sum(bt) / v
    eff = [b - mean_b for b in bt] + [-mean_b]
    h = [
        [(1.0 if i == j else 0.0) - 1.0 / v for j in range(v - 1)] for i in range(v - 1)
    ]
    h.append([-1.0 / v] * (v - 1))
    cov = [
        [
            sum(
                h[i][a] * minv[a + 1][c + 1] * h[j][c]
                for a in range(v - 1)
                for c in range(v - 1)
            )
            for j in range(v)
        ]
        for i in range(v)
    ]
    objective = (n - v) * math.log(r2 / (n - v)) + gauss_logdet(v0) + gauss_logdet(m)
    return {"beta": beta, "effects": eff, "cov": cov, "r2": r2, "objective": objective}


def simulate(
    blocks: list[list[int]], tau: list[float], sb: float, seed: int
) -> list[list[float]]:
    """Simulate responses ``tau + block effect + error``.

    Args:
        blocks: Treatments of each block.
        tau: Treatment effects.
        sb: Standard deviation of the block effects.
        seed: Seed of the generator.

    Returns:
        Responses aligned with the blocks.

    References:
        [EQ-MEAS-DOE-074]. No mathematical equation of the package is used.

    """
    g = random.Random(seed)
    out = []
    for block in blocks:
        shift = g.gauss(0.0, sb) if sb > 0 else 0.0
        out.append([tau[t] + shift + g.gauss(0.0, 1.0) for t in block])
    return out


UNBALANCED = [
    [0, 1],
    [1, 2, 3],
    [2, 3, 4],
    [0, 4],
    [0, 1, 2, 3],
    [1, 4],
    [0, 2, 4],
    [3, 4],
    [1, 2],
    [0, 3, 4],
]
TAU6 = [0.0, 0.5, 1.0, -0.3, 0.2, 0.1]


class GroupDivisibleConstructionTests(unittest.TestCase):
    """Counting checks of the constructions (EQ-MEAS-DOE-070, -072)."""

    def test_transversal_parameters_by_counting(self) -> None:
        """Counted concurrences equal ``(0, 1)`` and ``b = n^2, r = n, k = m``."""
        for n, m in [(3, 2), (3, 3), (5, 3), (5, 4), (7, 3), (7, 7)]:
            design = transversal_group_divisible(n, m)
            conc: Counter[tuple[int, int]] = Counter()
            reps: Counter[int] = Counter()
            for block in design.blocks:
                self.assertEqual(len(block), m)
                reps.update(block)
                conc.update(itertools.combinations(block, 2))
            self.assertEqual(len(design.blocks), n * n)
            self.assertEqual(set(reps.values()), {n})
            for i, j in itertools.combinations(range(m * n), 2):
                same = i // n == j // n
                self.assertEqual(conc[(i, j)], 0 if same else 1, (n, m, i, j))
            p = design.parameters
            self.assertEqual(
                (p.v, p.b, p.r, p.k, p.m, p.n, p.lambda1, p.lambda2),
                (m * n, n * n, n, m, m, n, 0, 1),
            )

    def test_cyclic_v6_matches_difference_multiset(self) -> None:
        """Base block (0, 1, 3) mod 6 gives ``lambda = (2, 1)`` like its differences."""
        design = cyclic_group_divisible(3, 2, [(0, 1, 3)])
        diffs = Counter((a - b) % 6 for a in (0, 1, 3) for b in (0, 1, 3) if a != b)
        # groups are residues mod 3: first associates differ by 0 mod 3, i.e. d = 3
        self.assertEqual(diffs[3], 2)
        self.assertEqual({diffs[d] for d in (1, 2, 4, 5)}, {1})
        p = design.parameters
        self.assertEqual((p.v, p.b, p.r, p.k), (6, 6, 3, 3))
        self.assertEqual((p.lambda1, p.lambda2), (2, 1))
        conc: Counter[tuple[int, int]] = Counter()
        for block in design.blocks:
            conc.update(itertools.combinations(block, 2))
        self.assertEqual(conc[(0, 3)], 2)
        self.assertEqual(conc[(0, 1)], 1)
        self.assertEqual(design.groups, (0, 1, 2, 0, 1, 2))

    def test_cyclic_v8_and_two_base_blocks(self) -> None:
        """Order 8 with groups mod 4 has ``(0, 1)``; two base blocks add the counts."""
        d8 = cyclic_group_divisible(4, 2, [(0, 1, 3)])
        self.assertEqual((d8.parameters.lambda1, d8.parameters.lambda2), (0, 1))
        d12 = cyclic_group_divisible(3, 2, [(0, 1, 3), (0, 1, 4)])
        self.assertEqual((d12.parameters.lambda1, d12.parameters.lambda2), (4, 2))
        self.assertEqual((d12.parameters.b, d12.parameters.r), (12, 6))

    def test_refusals(self) -> None:
        """A base block with unequal difference counts, a non-prime order, bad input."""
        with self.assertRaises(ValueError):
            cyclic_group_divisible(3, 2, [(0, 1, 2)])
        with self.assertRaises(ValueError):
            transversal_group_divisible(4, 3)
        with self.assertRaises(ValueError):
            transversal_group_divisible(3, 4)
        with self.assertRaises(ValueError):
            cyclic_group_divisible(3, 2, [(0, 6, 1)])
        design = cyclic_group_divisible(3, 2, [(0, 1, 3)])
        broken = check_group_divisible(design.blocks[:-1], design.groups)
        self.assertFalse(broken.is_group_divisible)
        self.assertTrue(broken.violations)
        with self.assertRaises(ValueError):
            GroupDivisibleDesign(6, design.groups, design.blocks[:-1])
        with self.assertRaises(ValueError):
            ibd_concurrence_matrix([[0, 0, 1]])
        with self.assertRaises(ValueError):
            ibd_concurrence_matrix([[0, 1], []])


class InformationAndEfficiencyTests(unittest.TestCase):
    """Information matrix and efficiency factors (EQ-MEAS-DOE-070, -071)."""

    def designs(self) -> list[GroupDivisibleDesign]:
        """Return the designs used.

        Returns:
            Transversal and cyclic designs.

        References:
            [EQ-MEAS-DOE-072]. No mathematical equation is evaluated.

        """
        return [
            transversal_group_divisible(5, 3),
            transversal_group_divisible(5, 4),
            cyclic_group_divisible(3, 2, [(0, 1, 3)]),
            cyclic_group_divisible(3, 2, [(0, 1, 3), (0, 1, 4)]),
            cyclic_group_divisible(4, 2, [(0, 1, 3)]),
        ]

    def test_information_closed_form_and_dummy_matrices(self) -> None:
        """``C`` equals ``r I - (r I + l1 A1 + l2 A2) / k`` and ``T' M T`` to 1e-12."""
        for design in self.designs():
            p = design.parameters
            c = design.information_matrix
            conc = design.concurrence_matrix
            for i in range(p.v):
                for j in range(p.v):
                    if i == j:
                        n_ij, expected = p.r, p.r - p.r / p.k
                    elif design.groups[i] == design.groups[j]:
                        expected = -p.lambda1 / p.k
                        n_ij = p.lambda1
                    else:
                        expected = -p.lambda2 / p.k
                        n_ij = p.lambda2
                    self.assertEqual(conc[i][j], n_ij)
                    self.assertAlmostEqual(c[i][j], expected, delta=1e-12)
            # T' M T with M = I - blockmean projector, from dummy matrices
            blocks = [list(b) for b in design.blocks]
            t_rows = [
                [1.0 if t == c_ else 0.0 for c_ in range(p.v)]
                for b in blocks
                for t in b
            ]
            blk = [j for j, b in enumerate(blocks) for _ in b]
            n = len(t_rows)
            sizes = Counter(blk)
            dense = [[0.0] * p.v for _ in range(p.v)]
            for a in range(p.v):
                for c_ in range(p.v):
                    s = sum(t_rows[i][a] * t_rows[i][c_] for i in range(n))
                    for j in range(len(blocks)):
                        sa = sum(t_rows[i][a] for i in range(n) if blk[i] == j)
                        sc = sum(t_rows[i][c_] for i in range(n) if blk[i] == j)
                        s -= sa * sc / sizes[j]
                    dense[a][c_] = s
            worst = max(
                abs(dense[a][c_] - c[a][c_]) for a in range(p.v) for c_ in range(p.v)
            )
            self.assertLess(worst, 1e-12)

    def test_eigenvalues_on_explicit_vectors_and_efficiencies(self) -> None:
        """``C u = eps u`` on within-group and between-group vectors; hand factors."""
        for design in self.designs():
            p = design.parameters
            c = design.information_matrix
            eff = design.efficiency
            members: dict[int, list[int]] = {}
            for t, g in enumerate(design.groups):
                members.setdefault(g, []).append(t)
            groups = sorted(members)
            # within-group contrast: +1 and -1 on two members of group 0
            u = [0.0] * p.v
            u[members[groups[0]][0]], u[members[groups[0]][1]] = 1.0, -1.0
            cu = [sum(c[i][j] * u[j] for j in range(p.v)) for i in range(p.v)]
            for i in range(p.v):
                self.assertAlmostEqual(
                    cu[i], p.r * eff.within_group * u[i], delta=1e-12
                )
            # between-group contrast: +1 on group 0, -1 on group 1, constant in groups
            w = [0.0] * p.v
            for t in members[groups[0]]:
                w[t] = 1.0
            for t in members[groups[1]]:
                w[t] = -1.0
            cw = [sum(c[i][j] * w[j] for j in range(p.v)) for i in range(p.v)]
            for i in range(p.v):
                self.assertAlmostEqual(
                    cw[i], p.r * eff.between_groups * w[i], delta=1e-12
                )
            self.assertAlmostEqual(sum(c[0]), 0.0, delta=1e-12)
            self.assertEqual(eff.within_multiplicity, p.m * (p.n - 1))
            self.assertEqual(eff.between_multiplicity, p.m - 1)
        v6 = cyclic_group_divisible(3, 2, [(0, 1, 3)]).efficiency
        self.assertAlmostEqual(v6.within_group, 8 / 9, delta=1e-15)
        self.assertAlmostEqual(v6.between_groups, 2 / 3, delta=1e-15)
        t53 = transversal_group_divisible(5, 3).efficiency
        self.assertAlmostEqual(t53.within_group, 2 / 3, delta=1e-15)
        self.assertAlmostEqual(t53.between_groups, 1.0, delta=1e-15)

    def test_average_efficiency_equals_exact_trace(self) -> None:
        """The harmonic mean equals ``(v - 1) / (r tr C^+)`` with an exact inverse."""
        for design in self.designs():
            p = design.parameters
            c_exact = [
                [
                    Fraction(p.r if i == j else 0)
                    - Fraction(design.concurrence_matrix[i][j], p.k)
                    for j in range(p.v)
                ]
                for i in range(p.v)
            ]
            shifted = [[x + Fraction(1, p.v) for x in row] for row in c_exact]
            inv = exact_inverse(shifted)
            trace = sum(inv[i][i] - Fraction(1, p.v) for i in range(p.v))
            expected = (p.v - 1) / (p.r * float(trace))
            self.assertAlmostEqual(design.efficiency.average, expected, delta=1e-12)

    def test_equal_concurrences_reduce_to_balanced_design(self) -> None:
        """With ``lambda_1 = lambda_2`` both factors equal ``lambda v / (r k)``."""
        bibd = all_subsets_bibd(6, 3)
        groups = (0, 0, 1, 1, 2, 2)
        design = GroupDivisibleDesign(6, groups, bibd.blocks)
        p = design.parameters
        self.assertEqual((p.lambda1, p.lambda2), (4, 4))
        self.assertTrue(design.is_balanced)
        target = 4 * 6 / (p.r * p.k)
        self.assertAlmostEqual(design.efficiency.within_group, target, delta=1e-15)
        self.assertAlmostEqual(design.efficiency.between_groups, target, delta=1e-15)
        self.assertAlmostEqual(design.efficiency.average, target, delta=1e-15)
        c = design.information_matrix
        for i in range(6):
            for j in range(6):
                balanced = (4 * 6 / 3) * ((1.0 if i == j else 0.0) - 1 / 6)
                self.assertAlmostEqual(c[i][j], balanced, delta=1e-12)
        self.assertFalse(transversal_group_divisible(3, 3).is_balanced)


class IntrablockTests(unittest.TestCase):
    """Intra-block estimates (EQ-MEAS-DOE-073)."""

    def test_effects_equal_dummy_least_squares_to_1e_10(self) -> None:
        """Effects match a Householder QR fit of block and treatment dummies."""
        cases = [
            (cyclic_group_divisible(3, 2, [(0, 1, 3), (0, 1, 4)]).blocks, 6),
            (transversal_group_divisible(5, 3).blocks, 15),
            (tuple(tuple(b) for b in UNBALANCED), 5),
        ]
        for case_no, (blocks, v) in enumerate(cases):
            blist = [list(b) for b in blocks]
            y = simulate(blist, [0.1 * t for t in range(v)], 1.0, 100 + case_no)
            fit = analyze_ibd_intrablock(blist, y, range(v))
            rows = []
            for j, block in enumerate(blist):
                for t in block:
                    rows.append(
                        tuple(
                            [1.0 if j == jj else 0.0 for jj in range(len(blist))]
                            + [1.0 if t == c else 0.0 for c in range(v - 1)]
                        )
                    )
            flat = tuple(value for row in y for value in row)
            beta = householder_qr(tuple(rows)).solve(flat)
            coef = list(beta[len(blist) :]) + [0.0]
            centred = [x - sum(coef) / v for x in coef]
            worst = max(abs(a - b) for a, b in zip(centred, fit.effects, strict=True))
            self.assertLess(worst, 1e-10, case_no)
            self.assertAlmostEqual(sum(fit.effects), 0.0, delta=1e-12)
            self.assertEqual(fit.df_error, len(flat) - len(blist) - v + 1)

    def test_equal_concurrences_equal_analyze_bibd(self) -> None:
        """For a balanced design the results equal those of ``analyze_bibd``."""
        bibd = all_subsets_bibd(6, 3)
        blocks = [[str(t) for t in b] for b in bibd.blocks]
        index = [[int(t) for t in b] for b in blocks]
        y = simulate(index, TAU6, 1.0, 5)
        reference = analyze_bibd(blocks, y)
        fit = analyze_ibd_intrablock(blocks, y, reference.treatments)
        for a, b in zip(fit.effects, reference.treatment_effects, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-12)
        self.assertAlmostEqual(fit.ss_treatments, reference.ss_treatments, delta=1e-10)
        self.assertAlmostEqual(fit.ss_error, reference.ss_error, delta=1e-10)
        self.assertAlmostEqual(fit.ms_error, reference.ms_error, delta=1e-12)
        self.assertAlmostEqual(fit.p_value, reference.p_value, delta=1e-12)
        self.assertAlmostEqual(
            fit.se_difference("0", "1"), reference.se_difference, delta=1e-12
        )

    def test_variance_factor_equals_closed_form_of_gd_spectrum(self) -> None:
        """``Var(tau_0 - tau_1) / sigma^2`` equals the spectral value 7/16 for v = 6."""
        design = cyclic_group_divisible(3, 2, [(0, 1, 3), (0, 1, 4)])
        blist = [list(b) for b in design.blocks]
        fit = analyze_ibd_intrablock(blist, simulate(blist, TAU6, 1.0, 1), range(6))
        # e_0 - e_1 = a + b with the within-group part
        # a = ((e_0 - e_3) - (e_1 - e_4)) / 2 and the group-constant part
        # b = ((e_0 + e_3) - (e_1 + e_4)) / 2, both of squared norm 1, so the
        # factor is 1 / (r E1) + 1 / (r E2) = 3/16 + 1/4.
        p = design.parameters
        eff = design.efficiency
        w = 1.0 / (p.r * eff.within_group)
        bt = 1.0 / (p.r * eff.between_groups)
        self.assertAlmostEqual(fit.variance_factor(0, 1), w + bt, delta=1e-12)
        self.assertAlmostEqual(w + bt, 7 / 16, delta=1e-12)

    def test_refusals(self) -> None:
        """Disconnected treatments, shape errors and no error degrees of freedom."""
        with self.assertRaises(ValueError):
            analyze_ibd_intrablock([[0, 1], [0, 1], [2, 3], [2, 3]], [[1, 2]] * 4)
        with self.assertRaises(ValueError):
            analyze_ibd_intrablock([[0, 1], [1, 2]], [[1.0, 2.0], [3.0]])
        with self.assertRaises(ValueError):
            analyze_ibd_intrablock([[0, 1], [1, 2]], [[1.0, 2.0]] * 2)


class CombinedEstimateTests(unittest.TestCase):
    """Combined estimator and REML (EQ-MEAS-DOE-074, -075)."""

    def test_equals_dense_gls_at_estimated_and_fixed_ratios(self) -> None:
        """Effects, covariance and objective equal the dense solve to 1e-10."""
        cases = [
            (
                [
                    list(b)
                    for b in cyclic_group_divisible(3, 2, [(0, 1, 3), (0, 1, 4)]).blocks
                ],
                6,
            ),
            ([list(b) for b in transversal_group_divisible(5, 3).blocks], 15),
            (UNBALANCED, 5),
        ]
        for case_no, (blocks, v) in enumerate(cases):
            y = simulate(blocks, [0.2 * t for t in range(v)], 1.0, 40 + case_no)
            flat = [value for row in y for value in row]
            fit = analyze_ibd_combined(blocks, y, treatments=range(v))
            self.assertEqual(fit.method, "reml")
            dense = dense_gls(blocks, flat, v, fit.block_variance_ratio)
            worst = max(
                abs(a - b)
                for a, b in zip(fit.effects, dense["effects"], strict=True)  # type: ignore[arg-type]
            )
            self.assertLess(worst, 1e-10, case_no)
            n = len(flat)
            self.assertAlmostEqual(fit.sigma2, dense["r2"] / (n - v), delta=1e-10)  # type: ignore[operator]
            cov_gap = max(
                abs(fit.covariance_factor[i][j] - dense["cov"][i][j])  # type: ignore[index]
                for i in range(v)
                for j in range(v)
            )
            self.assertLess(cov_gap, 1e-10, case_no)
            for rho in (0.0, 0.37, 4.0):
                fixed = analyze_ibd_combined(
                    blocks, y, block_variance_ratio=rho, treatments=range(v)
                )
                d = dense_gls(blocks, flat, v, rho)
                gap = max(
                    abs(a - b)
                    for a, b in zip(fixed.effects, d["effects"], strict=True)  # type: ignore[arg-type]
                )
                self.assertLess(gap, 1e-10, (case_no, rho))
                obj = ibd_reml_objective(blocks, y, rho, range(v))
                self.assertAlmostEqual(obj / d["objective"], 1.0, delta=1e-10)  # type: ignore[operator]
                self.assertEqual(fixed.method, "fixed")

    def test_reml_estimate_is_the_minimizer_of_the_dense_objective(self) -> None:
        """No point of a fine scan of the dense objective is below the estimate."""
        blocks = [
            list(b) for b in cyclic_group_divisible(3, 2, [(0, 1, 3), (0, 1, 4)]).blocks
        ]
        for seed in (3, 12):
            y = simulate(blocks, TAU6, 1.0, seed)
            flat = [value for row in y for value in row]
            fit = analyze_ibd_combined(blocks, y, treatments=range(6))
            best = dense_gls(blocks, flat, 6, fit.block_variance_ratio)["objective"]
            grid = [0.0] + [10 ** (-3 + 0.15 * i) for i in range(41)]
            scan = [dense_gls(blocks, flat, 6, r)["objective"] for r in grid]
            self.assertLessEqual(best, min(scan) + 1e-9, seed)  # type: ignore[operator]
            if fit.boundary == "interior":
                rho = fit.block_variance_ratio
                h = 1e-4 * max(rho, 1e-2)
                for r in (rho - h, rho + h):
                    value = dense_gls(blocks, flat, 6, r)["objective"]
                    self.assertGreaterEqual(value, best - 1e-9)  # type: ignore[operator]

    def test_boundary_and_interior_outcomes_occur(self) -> None:
        """Seeds with no block effect reach the zero boundary, others do not."""
        blocks = [
            list(b) for b in cyclic_group_divisible(3, 2, [(0, 1, 3), (0, 1, 4)]).blocks
        ]
        labels = Counter(
            analyze_ibd_combined(
                blocks, simulate(blocks, TAU6, sb, 200 + s), treatments=range(6)
            ).boundary
            for sb in (0.0, 3.0)
            for s in range(12)
        )
        self.assertGreater(labels["zero"], 0)
        self.assertGreater(labels["interior"], 0)

    def test_reml_ratio_differs_from_the_two_strata_moment_estimate(self) -> None:
        """In a balanced design REML is not the Yates-type moment estimate.

        The moment ratio is ``(k s_inter / s_intra - 1) / k`` with ``s_inter``
        the residual mean square of the block means regressed on the incidence
        columns (``b - v`` degrees of freedom) and ``s_intra`` the intra-block
        error mean square; both come from dense least squares written here.
        """
        bibd = all_subsets_bibd(6, 3)
        blocks = [list(b) for b in bibd.blocks]
        y = simulate(blocks, TAU6, 1.0, 3)
        rows = tuple(
            tuple([1.0] + [1.0 / 3.0 if t in b else 0.0 for t in range(5)])
            for b in blocks
        )
        ybar = tuple(sum(r) / 3.0 for r in y)
        beta = householder_qr(rows).solve(ybar)
        res = sum(
            (ybar[j] - sum(rows[j][a] * beta[a] for a in range(6))) ** 2
            for j in range(len(blocks))
        )
        s_inter = 3.0 * res / (len(blocks) - 6)
        s_intra = analyze_ibd_intrablock(blocks, y, range(6)).ms_error
        moment = max((s_inter / s_intra - 1.0) / 3.0, 0.0)
        reml = analyze_ibd_combined(blocks, y, treatments=range(6))
        self.assertEqual(reml.boundary, "interior")
        self.assertAlmostEqual(moment, 1.4350878, delta=1e-6)
        self.assertAlmostEqual(reml.block_variance_ratio, 1.1169280, delta=1e-5)
        self.assertGreater(abs(reml.block_variance_ratio - moment), 1e-3)

    def test_large_block_variance_reproduces_intra_block_estimate(self) -> None:
        """The difference from the intra-block effects shrinks like ``1 / rho``."""
        blocks = [
            list(b) for b in cyclic_group_divisible(3, 2, [(0, 1, 3), (0, 1, 4)]).blocks
        ]
        y = simulate(blocks, TAU6, 1.0, 9)
        intra = analyze_ibd_intrablock(blocks, y, range(6))
        gaps = []
        for rho in (1e4, 1e6, 1e8):
            fit = analyze_ibd_combined(
                blocks, y, block_variance_ratio=rho, treatments=range(6)
            )
            gaps.append(
                max(abs(a - b) for a, b in zip(fit.effects, intra.effects, strict=True))
            )
        self.assertLess(gaps[0], 1e-2)
        self.assertLess(gaps[1], 1e-4)
        self.assertLess(gaps[2], 1e-6)
        self.assertLess(gaps[2], gaps[1] / 50)
        self.assertLess(gaps[1], gaps[0] / 50)
        # the combined variance factor tends to the intra-block C^+ factor
        big = analyze_ibd_combined(
            blocks, y, block_variance_ratio=1e8, treatments=range(6)
        )
        self.assertAlmostEqual(
            big.variance_factor(0, 1), intra.variance_factor(0, 1), delta=1e-6
        )

    def test_zero_ratio_is_the_pooled_fit_and_ratio_one_matches_dense(self) -> None:
        """At ratio zero the fit equals ordinary least squares without blocks."""
        blocks = UNBALANCED
        y = simulate(blocks, [0.0, 0.3, 0.6, 0.1, 0.4], 1.0, 77)
        flat = [value for row in y for value in row]
        fit = analyze_ibd_combined(
            blocks, y, block_variance_ratio=0.0, treatments=range(5)
        )
        means = {t: [] for t in range(5)}  # type: ignore[var-annotated]
        for block, row in zip(blocks, y, strict=True):
            for t, value in zip(block, row, strict=True):
                means[t].append(value)
        # the pooled fit is ordinary least squares on treatment dummies, which
        # in an unbalanced layout is the treatment mean
        raw = [sum(means[t]) / len(means[t]) for t in range(5)]
        centred = [x - sum(raw) / 5 for x in raw]
        for a, b in zip(fit.effects, centred, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-12)
        self.assertAlmostEqual(
            fit.sigma2,
            sum((v - raw[t]) ** 2 for t, vs in means.items() for v in vs)
            / (len(flat) - 5),
            delta=1e-12,
        )

    def test_disconnected_design_is_estimable_through_blocks(self) -> None:
        """Two disconnected components are linked by the inter-block information."""
        blocks = [[0, 1], [0, 1], [0, 1], [2, 3], [2, 3], [2, 3], [0, 1], [2, 3]]
        y = simulate(blocks, [0.0, 0.5, 1.0, 1.5], 1.0, 8)
        flat = [value for row in y for value in row]
        with self.assertRaises(ValueError):
            analyze_ibd_intrablock(blocks, y)
        fit = analyze_ibd_combined(blocks, y, treatments=range(4))
        d = dense_gls(blocks, flat, 4, fit.block_variance_ratio)
        gap = max(abs(a - b) for a, b in zip(fit.effects, d["effects"], strict=True))  # type: ignore[arg-type]
        self.assertLess(gap, 1e-10)

    def test_refusals(self) -> None:
        """Block variance not estimable with ``b <= v``; invalid ratios."""
        design = cyclic_group_divisible(3, 2, [(0, 1, 3)])  # b = v = 6
        blocks = [list(b) for b in design.blocks]
        y = simulate(blocks, [0.0] * 6, 1.0, 2)
        with self.assertRaises(ValueError):
            analyze_ibd_combined(blocks, y, treatments=range(6))
        fixed = analyze_ibd_combined(
            blocks, y, block_variance_ratio=0.5, treatments=range(6)
        )
        self.assertEqual(fixed.boundary, "fixed")
        with self.assertRaises(ValueError):
            analyze_ibd_combined(
                blocks, y, block_variance_ratio=-1.0, treatments=range(6)
            )
        with self.assertRaises(ValueError):
            ibd_reml_objective(blocks, y, math.nan, range(6))
        with self.assertRaises(ValueError):
            analyze_ibd_combined(blocks, y[:-1], treatments=range(6))


class RecoveryStudyTests(unittest.TestCase):
    """Seeded comparison of variances (EQ-MEAS-DOE-076)."""

    def test_intra_variance_matches_theory_and_combined_is_smaller(self) -> None:
        """Intra variance is within 3 MCSE of the exact one; combined is lower."""
        blocks = [
            list(b) for b in cyclic_group_divisible(3, 2, [(0, 1, 3), (0, 1, 4)]).blocks
        ]
        study = ibd_recovery_study(
            blocks,
            TAU6,
            sigma=1.0,
            block_sigma=0.7,
            contrast=[1, -1, 0, 0, 0, 0],
            replications=160,
            seed=20261203,
            treatments=range(6),
        )
        self.assertAlmostEqual(study.theory_intra, 7 / 16, delta=1e-12)
        self.assertLess(study.theory_known_ratio, study.theory_intra)
        self.assertLess(
            abs(study.intra_variance - study.theory_intra), 3 * study.intra_mcse
        )
        self.assertLess(study.combined_variance, study.intra_variance)
        self.assertGreater(study.paired_difference, 0.0)
        self.assertLess(
            abs(study.intra_mean_error), 3 * math.sqrt(study.intra_variance / 160)
        )
        self.assertLess(
            abs(study.combined_mean_error), 3 * math.sqrt(study.combined_variance / 160)
        )

    def test_no_block_effect_gives_the_larger_gain(self) -> None:
        """With no block variance the pooled-like estimate is better by the theory."""
        blocks = [
            list(b) for b in cyclic_group_divisible(3, 2, [(0, 1, 3), (0, 1, 4)]).blocks
        ]
        study = ibd_recovery_study(
            blocks,
            TAU6,
            sigma=1.0,
            block_sigma=0.0,
            contrast=[1, -1, 0, 0, 0, 0],
            replications=160,
            seed=20261204,
            treatments=range(6),
        )
        self.assertAlmostEqual(study.theory_known_ratio, 1 / 3, delta=1e-12)
        self.assertLess(study.combined_variance, study.intra_variance)
        self.assertGreater(study.zero_ratio_count, 20)

    def test_study_refusals(self) -> None:
        """Invalid contrasts, scales and counts are refused."""
        blocks = [
            list(b) for b in cyclic_group_divisible(3, 2, [(0, 1, 3), (0, 1, 4)]).blocks
        ]
        common = {"sigma": 1.0, "block_sigma": 1.0, "replications": 5, "seed": 1}
        with self.assertRaises(ValueError):
            ibd_recovery_study(blocks, TAU6, contrast=[1, 0, 0, 0, 0, 0], **common)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            ibd_recovery_study(
                blocks,
                TAU6,
                contrast=[1, -1, 0, 0, 0, 0],
                sigma=0.0,
                block_sigma=1.0,
                replications=5,
                seed=1,
            )
        with self.assertRaises(ValueError):
            ibd_recovery_study(
                blocks,
                TAU6,
                contrast=[1, -1, 0, 0, 0, 0],
                sigma=1.0,
                block_sigma=1.0,
                replications=1,
                seed=1,
            )


if __name__ == "__main__":
    unittest.main()

"""Positive-weight Gaussian cubature of degree five and seven with few points.

The fully symmetric rules of
:mod:`uncertis.measurement.estimation.cubature_fifth_degree` (``2 n^2 + 1`` points),
:mod:`uncertis.measurement.estimation.cubature_seventh_degree` and
:mod:`uncertis.measurement.estimation.cubature_ninth_degree`, and the Smolyak grid of
:mod:`uncertis.uq.sparse_grid.posteriors`, have negative weights from a small
dimension on. A rule with a negative weight can return a negative variance or
an indefinite covariance for a smooth map. This module builds rules for
``N(0, I_n)`` whose weights are all positive, exact for every polynomial of
total degree at most five or seven, with a number of points that grows
polynomially in ``n`` [EQ-MEAS-FUS-152], [EQ-MEAS-FUS-153], and the Gaussian
expectation and propagation with them [EQ-MEAS-FUS-155].

Why the rules look as they do (the obstructions, [EQ-MEAS-FUS-154]).

* Support bound. Let a rule with non-negative weights reproduce the moments
  of degree ``2 m`` of ``N(0, I_n)`` and let every node have at most ``s``
  non-zero coordinates. On the support of a node the power-mean inequality
  gives ``(sum_i x_i^2)^m <= s^(m - 1) sum_i x_i^(2 m)``; summed with the
  weights, the left side is ``E (chi^2_n)^m = n (n + 2) ... (n + 2 m - 2)``
  and the right side ``s^(m - 1) n (2 m - 1)!!``. Hence
  ``s^(m - 1) >= (n + 2)(n + 4) ... (n + 2 m - 2) / (2 m - 1)!!``. For
  ``m = 2`` this is ``s >= (n + 2) / 3``, proved in Lean
  (``formal/StatsLabFormal/PositiveRuleSparsity.lean``, ``dense_node_needed``);
  the case ``m >= 3`` is the same argument on paper. A Smolyak grid of level
  ``L`` built from Gauss rules has nodes with at most ``L`` non-zero
  coordinates, and the stored fifth- and seventh-degree rules at most two and
  three, so they cannot have non-negative weights once the bound exceeds
  that support: at degree five from ``n = 5`` (the stored rule's axis weight
  ``(4 - n) / (2 (n + 2)^2)`` changes sign exactly there), at degree seven
  (``L = 3``) from ``n = 9``. Positive rules need dense nodes.
* Symmetry bound. A node set closed under sign changes and permutations that
  carries a non-negative rule exact for the fourth moments has at least
  ``2^n + 2 n`` points for ``n >= 3``, and Stroud's rule 5-3 attains it (Lean:
  ``PositiveRuleSymmetric.card_ge``, ``PositiveRuleSymmetricOptimal.min_card_eq``).
  Full symmetry therefore costs exponentially many points; the rules here
  keep the symmetric moment structure but replace each sign orbit by a
  subset.
* Which subsets keep the moments. On the cube points ``rho s``,
  ``s in {-1, 1}^n``, a monomial ``x^alpha`` equals ``rho^|alpha| chi_T(s)``
  with ``T`` the set of odd exponents. The average of ``chi_T`` over a sign
  set ``S`` is zero for every ``1 <= |T| <= t`` exactly when ``S`` is an
  orthogonal array of strength ``t``. The rows of a binary linear code whose
  generator columns are ``(1, v_i)`` form such an array, closed under
  ``s -> -s``, when no even number ``<= t`` of the ``v_i`` sums to zero
  (derived here). With ``t = 4`` the odd ``|T|`` vanish by the symmetry
  ``s -> -s``, so every ``|T| <= 5`` vanishes; with ``t = 6``, every
  ``|T| <= 7``.

The rules (derived here, [EQ-MEAS-FUS-152], [EQ-MEAS-FUS-153]).

* Degree five: Stroud's two orbits, the ``2 n`` axis points
  ``+-r_1 e_i`` with ``r_1^2 = (n + 2) / 2`` and weight
  ``4 / (n + 2)^2`` each, and the cube ``r_2 S`` with
  ``r_2^2 = (n + 2) / (n - 2)`` and total weight ``((n - 2) / (n + 2))^2``
  spread equally over the rows of a strength-4 array ``S``. The columns
  ``v_i`` are a Sidon set of ``F_2^r`` (no two pairs with equal sums), found
  by a seeded greedy search and stored, so ``|S| = 2^(r + 1)``. For
  ``n = 3, 4, 5`` the array is the whole cube (Stroud's rule). The point
  counts are 14, 24, 42, 44, 78, 144, 146, 276, 278 and 280 for ``n = 3 ..
  12``, and ``2^(r + 1) + 2 n`` in general (1064 at ``n = 20``). The method
  (an orthogonal array in place of a sign orbit) is Victoir's (2004, §5.1)
  and Kuperberg's (Theorem 3.1 in arXiv:math/0402047v2;
  ``2^k + 2 n`` points with ``k`` from extended BCH codes, which gives 76,
  274, 280 and 1064 at ``n = 6, 9, 12, 20``); the counts above use the
  largest Sidon sets the search found instead of BCH codes, which is fewer
  for ``6 <= n <= 11``. They are not claimed to be the fewest for an
  orthogonal-array rule.
* Degree seven: a union of orbits with equal non-zero magnitude ``u`` on
  ``k`` coordinates: the origin, the axis (``k = 1``, ``2 n`` points), all
  pairs (``k = 2``, ``2 n (n - 1)`` points), all triples (``k = 3``,
  ``8 C(n, 3)`` points), the blocks of a 3-design (a Hadamard 3-design with
  ``2 (n - 1)`` blocks of size ``n / 2`` when ``n - 1`` is a prime
  ``= 3 mod 4``, or a Steiner quadruple system for ``n = 8, 10, 16, 20``),
  and the cube. On a block the signs are the rows of a strength-6 array
  restricted to the block. For such a union the moment of an even monomial
  with ``m`` distinct variables and degree ``2 j`` is
  ``sum W u^(2 j) k (k - 1) ... (k - m + 1) / (n (n - 1) ... (n - m + 1))``
  over the orbits (``W`` the orbit's total weight), because a 3-design
  covers every set of at most three coordinates equally often; every
  partition of ``j <= 3`` is fixed by ``(j, m)``, so seven equations remain:
  mass, ``x^2``, ``x^4``, ``x^2 y^2``, ``x^6``, ``x^4 y^2``, ``x^2 y^2 z^2``
  with targets 1, 1, 3, 1, 15, 3, 1. The orbit kinds, radii and weights of
  each stored rule were chosen offline by a search for the fewest points
  among positive solutions whose nodes lie within radius 6
  (``formal/scripts/build_positive_gaussian_rules.py``) and are stored with
  17 digits; the rule re-evaluates the seven equations
  (``PositiveRule.residual``). Some dimensions use the rule of a larger
  stored dimension with the extra coordinates dropped instead, where that has
  fewer distinct points than the rule the search found for the dimension
  itself: the marginal of ``N(0, I_N)`` is ``N(0, I_n)``, so the projected
  rule is exact and positive.

Exactness, not accuracy. Positive weights give a convex combination: a
non-negative integrand has a non-negative estimate, a propagated covariance
is positive semidefinite, and ``sum |w_i| = 1`` bounds the amplification of
noise in the integrand. Exactness is for polynomials only; for a
non-polynomial integrand a rule with more points or a higher degree can be
more or less accurate (``docs/research/positive-gaussian-cubature``).

Not provided: degree nine (no positive rule was found among the orbit
families above; ``docs/research/positive-gaussian-cubature``), rules above
``n = 31`` (degree five) or ``n = 20`` (degree seven), and filters or
smoothers on these rules.

References:
    [EQ-MEAS-FUS-152], [EQ-MEAS-FUS-153], [EQ-MEAS-FUS-154],
    [EQ-MEAS-FUS-155], [REF-KUPERBERG-2006], [REF-VICTOIR-2004].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method, source
from uncertis.measurement.estimation._shared import vec as _vector
from uncertis.measurement.estimation.cubature_seventh_degree import _checked
from uncertis.measurement.estimation.unscented_smoother import _moments
from uncertis.numerics.linalg import cholesky_semidefinite
from uncertis.numerics.linalg.dense import Matrix, Vector

__all__ = [
    "PositiveCubatureMoments",
    "PositiveRule",
    "positive_cubature_expectation",
    "positive_cubature_transform",
    "positive_gaussian_rule",
    "positive_rule_min_support",
]

_MAX_DIMENSION = {3: 10**6, 5: 31, 7: 20}

# Degree five: dimension -> (r, Sidon columns v_i in F_2^r). Dimensions 3..5
# use the whole cube.
_SIGNS5: dict[int, tuple[int, tuple[int, ...]]] = {
    6: (4, (10, 14, 5, 9, 3, 11)),  # 44 points
    7: (5, (3, 7, 29, 20, 19, 5, 6)),  # 78 points
    8: (6, (29, 28, 24, 33, 35, 60, 23, 11)),  # 144 points
    9: (6, (29, 28, 24, 33, 35, 60, 23, 11, 27)),  # 146 points
    10: (7, (48, 43, 108, 72, 29, 14, 54, 23, 124, 94)),  # 276 points
    11: (7, (48, 43, 108, 72, 29, 14, 54, 23, 124, 94, 3)),  # 278 points
    12: (7, (48, 43, 108, 72, 29, 14, 54, 23, 124, 94, 3, 110)),  # 280 points
    13: (8, (1, 88, 132, 233, 162, 185, 237, 238, 164, 59, 144, 97, 214)),  # 538 points
    14: (
        8,
        (1, 88, 132, 233, 162, 185, 237, 238, 164, 59, 144, 97, 214, 13),
    ),  # 540 points
    15: (
        8,
        (1, 88, 132, 233, 162, 185, 237, 238, 164, 59, 144, 97, 214, 13, 172),
    ),  # 542 points
    16: (
        8,
        (233, 254, 66, 183, 15, 211, 234, 222, 119, 187, 176, 159, 17, 101, 153, 10),
    ),  # 544 points
    17: (
        8,
        (
            233,
            254,
            66,
            183,
            15,
            211,
            234,
            222,
            119,
            187,
            176,
            159,
            17,
            101,
            153,
            10,
            125,
        ),
    ),  # 546 points
    18: (
        8,
        (
            233,
            254,
            66,
            183,
            15,
            211,
            234,
            222,
            119,
            187,
            176,
            159,
            17,
            101,
            153,
            10,
            125,
            115,
        ),
    ),  # 548 points
    19: (
        9,
        (
            370,
            26,
            153,
            116,
            366,
            378,
            331,
            67,
            475,
            208,
            232,
            369,
            165,
            502,
            131,
            125,
            506,
            446,
            90,
        ),
    ),  # 1062 points
    20: (
        9,
        (
            370,
            26,
            153,
            116,
            366,
            378,
            331,
            67,
            475,
            208,
            232,
            369,
            165,
            502,
            131,
            125,
            506,
            446,
            90,
            58,
        ),
    ),  # 1064 points
    21: (
        9,
        (
            370,
            26,
            153,
            116,
            366,
            378,
            331,
            67,
            475,
            208,
            232,
            369,
            165,
            502,
            131,
            125,
            506,
            446,
            90,
            58,
            353,
        ),
    ),  # 1066 points
    22: (
        9,
        (
            370,
            26,
            153,
            116,
            366,
            378,
            331,
            67,
            475,
            208,
            232,
            369,
            165,
            502,
            131,
            125,
            506,
            446,
            90,
            58,
            353,
            428,
        ),
    ),  # 1068 points
    23: (
        9,
        (
            380,
            27,
            60,
            15,
            330,
            322,
            252,
            70,
            403,
            48,
            492,
            246,
            340,
            177,
            144,
            337,
            179,
            258,
            400,
            145,
            122,
            364,
            164,
        ),
    ),  # 1070 points
    24: (
        9,
        (
            435,
            406,
            222,
            349,
            141,
            482,
            501,
            323,
            381,
            442,
            12,
            51,
            275,
            444,
            314,
            77,
            470,
            486,
            298,
            414,
            14,
            9,
            148,
            328,
        ),
    ),  # 1072 points
    25: (
        10,
        (
            782,
            399,
            921,
            800,
            451,
            968,
            558,
            368,
            339,
            270,
            304,
            992,
            628,
            524,
            236,
            591,
            590,
            372,
            975,
            875,
            551,
            147,
            255,
            54,
            6,
        ),
    ),  # 2098 points
    26: (
        10,
        (
            782,
            399,
            921,
            800,
            451,
            968,
            558,
            368,
            339,
            270,
            304,
            992,
            628,
            524,
            236,
            591,
            590,
            372,
            975,
            875,
            551,
            147,
            255,
            54,
            6,
            977,
        ),
    ),  # 2100 points
    27: (
        10,
        (
            782,
            399,
            921,
            800,
            451,
            968,
            558,
            368,
            339,
            270,
            304,
            992,
            628,
            524,
            236,
            591,
            590,
            372,
            975,
            875,
            551,
            147,
            255,
            54,
            6,
            977,
            854,
        ),
    ),  # 2102 points
    28: (
        10,
        (
            782,
            399,
            921,
            800,
            451,
            968,
            558,
            368,
            339,
            270,
            304,
            992,
            628,
            524,
            236,
            591,
            590,
            372,
            975,
            875,
            551,
            147,
            255,
            54,
            6,
            977,
            854,
            356,
        ),
    ),  # 2104 points
    29: (
        10,
        (
            782,
            399,
            921,
            800,
            451,
            968,
            558,
            368,
            339,
            270,
            304,
            992,
            628,
            524,
            236,
            591,
            590,
            372,
            975,
            875,
            551,
            147,
            255,
            54,
            6,
            977,
            854,
            356,
            58,
        ),
    ),  # 2106 points
    30: (
        10,
        (
            782,
            399,
            921,
            800,
            451,
            968,
            558,
            368,
            339,
            270,
            304,
            992,
            628,
            524,
            236,
            591,
            590,
            372,
            975,
            875,
            551,
            147,
            255,
            54,
            6,
            977,
            854,
            356,
            58,
            902,
        ),
    ),  # 2108 points
    31: (
        10,
        (
            606,
            1010,
            227,
            429,
            231,
            410,
            2,
            616,
            238,
            829,
            145,
            928,
            553,
            442,
            260,
            454,
            49,
            943,
            1001,
            63,
            111,
            933,
            531,
            587,
            870,
            500,
            164,
            365,
            858,
            643,
            157,
        ),
    ),  # 2110 points
}

# Degree seven: dimension -> (strength-6 columns or None for the whole cube,
# design name or None, orbits (kind, total weight, magnitude)).
_RULE7: dict[
    int,
    tuple[
        tuple[int, tuple[int, ...]] | None,
        str | None,
        tuple[tuple[str, float, float], ...],
    ],
] = {
    3: (
        None,
        None,
        (
            ("origin", 0.3124789719865489, 0.0),
            ("axis", 0.17421078092343684, 2.3587090382021034),
            ("pair", 0.006234563275988151, 3.1421303833875864),
            ("cube", 0.5070756838140261, 1.1198362860638005),
        ),
    ),  # 27 points
    4: (
        None,
        None,
        (
            ("origin", 0.2499999999999999, 0.0),
            ("axis", 0.245281306081172, 2.2520650012209886),
            ("pair", 0.014156081756483913, 3.0763780026417025),
            ("cube", 0.4905626121623442, 1.126032500610494),
        ),
    ),  # 49 points
    5: (
        None,
        None,
        (
            ("origin", 0.17283950617283933, 0.0),
            ("axis", 0.32921810699588505, 2.1213203435596424),
            ("pair", 0.027434842249657046, 3.0000000000000004),
            ("cube", 0.4705075445816186, 1.1338934190276817),
        ),
    ),  # 83 points
    6: (
        None,
        None,
        (
            ("origin", 0.06746372082819099, 0.0),
            ("axis", 0.4380870700123416, 1.9488352857880813),
            ("pair", 0.04973129924746413, 2.906800602515277),
            ("cube", 0.4447179099120034, 1.144596894737778),
        ),
    ),  # 137 points
    7: (
        None,
        None,
        (
            ("axis", 0.13396985788368407, 2.1703019294146526),
            ("pair", 0.4780819228974338, 1.4399191685606136),
            ("cube", 0.32130919152173204, 1.2083130754222522),
            ("pair", 0.06663902769715015, 2.8763601043162175),
        ),
    ),  # 310 points
    8: (
        (6, (29, 28, 24, 33, 35, 60, 23, 48)),
        None,
        (
            ("pair", 0.6392827491570691, 1.6068691245000628),
            ("cube", 0.29629629629629645, 1.224744871391589),
            ("pair", 0.0644209545466346, 2.9786770673025034),
        ),
    ),  # 352 points
    10: (
        (8, (1, 88, 132, 233, 162, 185, 237, 238, 164, 196)),
        "sqs",
        (
            ("origin", 0.030400100913632683, 0.0),
            ("axis", 0.12585961677523766, 2.8444854894678855),
            ("cube", 0.6292980838761881, 0.8995052918017412),
            ("sqs", 0.21444219843494158, 2.1295440311900524),
        ),
    ),  # 1013 points
    12: (
        (9, (338, 315, 133, 401, 78, 53, 455, 373, 467, 71, 358, 348)),
        "hadamard",
        (
            ("origin", 0.03469592995152072, 0.0),
            ("pair", 0.20862408435769444, 2.6103370162424415),
            ("cube", 0.6183447705332744, 0.90214152901055),
            ("hadamard", 0.1383352151575104, 1.9381829971324274),
        ),
    ),  # 2697 points
    16: (
        (
            10,
            (
                782,
                399,
                921,
                800,
                451,
                968,
                558,
                368,
                339,
                270,
                304,
                524,
                236,
                511,
                742,
                1017,
            ),
        ),
        "sqs",
        (
            ("axis", 0.06695561864267002, 2.9334832626445753),
            ("cube", 0.5772842728340134, 0.8791054667831072),
            ("sqs", 0.277105214334484, 2.3499593354724944),
            ("cube", 0.07865489418883247, 1.311473028015603),
        ),
    ),  # 6368 points
    20: (
        (
            11,
            (
                1855,
                2018,
                1202,
                121,
                1489,
                151,
                1191,
                516,
                1416,
                1496,
                963,
                1949,
                1521,
                1113,
                543,
                732,
                1411,
                1604,
                1127,
                295,
            ),
        ),
        "sqs",
        (
            ("cube", 0.5361602799209884, 0.8535238556108524),
            ("sqs", 0.32986111111111127, 2.449489742783178),
            ("cube", 0.13397860896790034, 1.2625678884972789),
        ),
    ),  # 12752 points
}

# Degree seven, dimensions without a stored rule of their own: the stored
# dimension whose rule, with the extra coordinates dropped, has the fewest
# distinct points.
_PROJECT7: dict[int, int] = {
    9: 10,
    11: 12,
    13: 16,
    14: 16,
    15: 16,
    17: 20,
    18: 20,
    19: 20,
}

# A Steiner quadruple system on ten points (30 blocks).
_SQS10: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3),
    (0, 1, 4, 5),
    (0, 1, 6, 7),
    (0, 1, 8, 9),
    (0, 2, 4, 6),
    (0, 2, 5, 8),
    (0, 2, 7, 9),
    (0, 3, 4, 9),
    (0, 3, 5, 7),
    (0, 3, 6, 8),
    (0, 4, 7, 8),
    (0, 5, 6, 9),
    (1, 2, 4, 7),
    (1, 2, 5, 9),
    (1, 2, 6, 8),
    (1, 3, 4, 8),
    (1, 3, 5, 6),
    (1, 3, 7, 9),
    (1, 4, 6, 9),
    (1, 5, 7, 8),
    (2, 3, 4, 5),
    (2, 3, 6, 9),
    (2, 3, 7, 8),
    (2, 4, 8, 9),
    (2, 5, 6, 7),
    (3, 4, 6, 7),
    (3, 5, 8, 9),
    (4, 5, 6, 8),
    (4, 5, 7, 9),
    (6, 7, 8, 9),
)

_KIND_SUPPORT = {"origin": 0, "axis": 1, "pair": 2, "triple": 3}


@dataclass(frozen=True)
class PositiveRule:
    """Unit points and positive weights of a rule for ``N(0, I_n)``.

    Attributes:
        points: The points.
        weights: Their weights, all positive, summing to one.
        degree: The polynomial degree of exactness (three, five or seven).
        construction: A short description of the orbits used.
        residual: The largest relative residual of the symmetric moment
            equations on the stored orbit parameters (zero where the rule is
            exact by a closed form).
        max_radius: The largest Euclidean norm of a point.

    References:
        [EQ-MEAS-FUS-152], [EQ-MEAS-FUS-153].

    """

    points: tuple[Vector, ...]
    weights: Vector
    degree: int
    construction: str
    residual: float
    max_radius: float


@dataclass(frozen=True)
class PositiveCubatureMoments:
    """Moments of a nonlinear image of a Gaussian by a positive rule.

    Attributes:
        mean: ``sum_i w_i f(X_i)``.
        covariance: ``sum_i w_i (f(X_i) - mean)(f(X_i) - mean)'``; positive
            semidefinite because every weight is positive.
        cross_covariance: ``sum_i w_i (X_i - m)(f(X_i) - mean)'``.
        points: Number of evaluations of ``f``.

    References:
        [EQ-MEAS-FUS-155].

    """

    mean: Vector
    covariance: Matrix
    cross_covariance: Matrix
    points: int


@_equation("EQ-MEAS-FUS-154")
def _double_factorial(k: int) -> int:
    """Return ``k!!`` for ``k >= -1``.

    Args:
        k: An integer at least -1.

    Returns:
        ``k (k - 2) ...``, one for ``k <= 0``.

    References:
        [EQ-MEAS-FUS-154]. No mathematical equation is evaluated.

    """
    return math.prod(range(k, 0, -2)) if k > 0 else 1


@_equation("EQ-MEAS-FUS-154")
@scientific_method(
    "uncertis.positive_rule_min_support", operation="measurement.cubature.support_bound"
)
def positive_rule_min_support(dimension: int, degree: int) -> int:
    """Return the fewest non-zero coordinates the densest node must have.

    Any rule with non-negative weights that is exact for the moments of
    degree ``2 m`` of ``N(0, I_n)``, ``m = degree // 2``, has a node with at
    least ``s`` non-zero coordinates, where ``s`` is the least integer with
    ``s^(m - 1) >= (n + 2)(n + 4) ... (n + 2 m - 2) / (2 m - 1)!!``. A rule
    whose nodes all have fewer non-zero coordinates (a Smolyak grid of level
    ``L`` has at most ``L``) must have a negative weight.

    Args:
        dimension: ``n``, at least one.
        degree: The degree of exactness, at least two.

    Returns:
        The bound ``s`` (one when ``degree < 4``).

    Raises:
        ValueError: If ``dimension < 1`` or ``degree < 2``.

    Equation:
        [EQ-MEAS-FUS-154].

    References:
        [EQ-MEAS-FUS-154]; ``m = 2`` proved in Lean (module docstring).

    """
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError("dimension must be an integer of at least one")
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 2:
        raise ValueError("degree must be an integer of at least two")
    m = degree // 2
    if m < 2:
        return 1
    numerator = math.prod(dimension + 2 * i for i in range(1, m))
    denominator = _double_factorial(2 * m - 1)
    s = 1
    while s ** (m - 1) * denominator < numerator:
        s += 1
    return s


@_equation("EQ-MEAS-FUS-152")
def _code_rows(
    dimension: int, code: tuple[int, tuple[int, ...]] | None
) -> list[Vector]:
    """Return the sign rows of the code with generator columns ``(1, v_i)``.

    Args:
        dimension: ``n``.
        code: ``(r, (v_1, ..., v_n))`` with ``v_i`` integers below ``2^r``,
            or ``None`` for the whole cube ``{-1, 1}^n``.

    Returns:
        The distinct rows ``s_i = (-1)^(c_0 + <c', v_i>)`` over all
        ``c = (c_0, c')`` in ``F_2^(r + 1)``, sorted.

    References:
        [EQ-MEAS-FUS-152]. No mathematical equation is evaluated.

    """
    if code is None:
        return sorted(set(itertools.product((1.0, -1.0), repeat=dimension)))
    r, cols = code
    rows = set()
    for c0 in (0, 1):
        for cr in range(1 << r):
            rows.add(
                tuple(-1.0 if (c0 + (cr & v).bit_count()) % 2 else 1.0 for v in cols)
            )
    return sorted(rows)


@_equation("EQ-MEAS-FUS-152")
def _no_even_zero_sum(cols: Sequence[int], strength: int) -> bool:
    """Check that no even number ``<= strength`` of the columns sums to zero.

    Args:
        cols: The vectors ``v_i`` as integers (bit vectors).
        strength: The orthogonal-array strength ``t`` required.

    Returns:
        True when the code rows form an orthogonal array of strength
        ``t`` closed under negation (module docstring).

    References:
        [EQ-MEAS-FUS-152]. No mathematical equation is evaluated.

    """
    for size in range(2, strength + 1, 2):
        for subset in itertools.combinations(cols, size):
            acc = 0
            for v in subset:
                acc ^= v
            if acc == 0:
                return False
    return True


@_equation("EQ-MEAS-FUS-153")
def _paley_blocks(dimension: int) -> list[tuple[int, ...]]:
    """Return the Hadamard 3-design of the Paley matrix of order ``n``.

    Args:
        dimension: ``n`` with ``n - 1`` a prime congruent to 3 mod 4.

    Returns:
        ``2 (n - 1)`` blocks of size ``n / 2``: for each row but the first of
        the normalized Paley Hadamard matrix, the columns of ``+1`` and of
        ``-1``; every three coordinates lie together in ``n / 4 - 1`` blocks.

    References:
        [EQ-MEAS-FUS-153]. No mathematical equation is evaluated.

    """
    q = dimension - 1
    squares = {(x * x) % q for x in range(1, q)}

    def chi(x: int) -> int:
        """Return the quadratic character of ``x`` modulo ``q``.

        Args:
            x: An integer.

        Returns:
            0 for a multiple of ``q``, 1 for a non-zero square, -1 otherwise.

        References:
            [EQ-MEAS-FUS-153]. Classical number theory.

        """
        x %= q
        return 0 if x == 0 else (1 if x in squares else -1)

    h = [[1] * dimension for _ in range(dimension)]
    for i in range(1, dimension):
        h[i][0] = -1
        for j in range(1, dimension):
            h[i][j] = chi(j - i) + (1 if i == j else 0)
    top = h[0][:]
    h = [[h[i][j] * top[j] for j in range(dimension)] for i in range(dimension)]
    h = [[h[i][j] * h[i][0] for j in range(dimension)] for i in range(dimension)]
    blocks = []
    for i in range(1, dimension):
        blocks.append(tuple(j for j in range(dimension) if h[i][j] == 1))
        blocks.append(tuple(j for j in range(dimension) if h[i][j] == -1))
    return blocks


@_equation("EQ-MEAS-FUS-153")
def _one_factorization(v: int) -> list[list[tuple[int, int]]]:
    """Return the round-robin one-factorization of the complete graph ``K_v``.

    Args:
        v: An even number of vertices.

    Returns:
        ``v - 1`` perfect matchings that partition the edges.

    References:
        [EQ-MEAS-FUS-153]. No mathematical equation is evaluated.

    """
    factors = []
    for r in range(v - 1):
        f = [(v - 1, r)]
        for i in range(1, v // 2):
            f.append(((r + i) % (v - 1), (r - i) % (v - 1)))
        factors.append(f)
    return factors


@_equation("EQ-MEAS-FUS-153")
def _double(blocks: Sequence[Sequence[int]], v: int) -> list[tuple[int, ...]]:
    """Return the doubled Steiner quadruple system on ``2 v`` points.

    Args:
        blocks: A Steiner quadruple system on ``0 .. v - 1``.
        v: Its number of points (even).

    Returns:
        The blocks on ``0 .. 2 v - 1``: each block on either copy, and
        ``{a, b, c + v, e + v}`` for edges ``{a, b}`` and ``{c, e}`` of one
        factor of a one-factorization of ``K_v``.

    References:
        [EQ-MEAS-FUS-153]. No mathematical equation is evaluated.

    """
    out = [tuple(sorted(b)) for b in blocks]
    out += [tuple(sorted(x + v for x in b)) for b in blocks]
    for factor in _one_factorization(v):
        for a, b in factor:
            for c, e in factor:
                out.append(tuple(sorted((a, b, c + v, e + v))))
    return out


@_equation("EQ-MEAS-FUS-153")
def _sqs8() -> list[tuple[int, ...]]:
    """Return the Steiner quadruple system on eight points (planes of AG(3, 2)).

    Returns:
        The 14 four-subsets of ``0 .. 7`` whose bitwise XOR is zero.

    References:
        [EQ-MEAS-FUS-153]. No mathematical equation is evaluated.

    """
    return [
        b for b in itertools.combinations(range(8), 4) if b[0] ^ b[1] ^ b[2] ^ b[3] == 0
    ]


@_equation("EQ-MEAS-FUS-153")
def _design(name: str, dimension: int) -> list[tuple[int, ...]]:
    """Return the blocks of a stored 3-design.

    Args:
        name: ``"hadamard"`` or ``"sqs"``.
        dimension: ``n``.

    Returns:
        The blocks.

    Raises:
        ValueError: If the design is not available in this dimension.

    References:
        [EQ-MEAS-FUS-153]. No mathematical equation is evaluated.

    """
    if name == "hadamard":
        return _paley_blocks(dimension)
    if name == "sqs":
        if dimension == 8:
            return _sqs8()
        if dimension == 10:
            return [tuple(b) for b in _SQS10]
        if dimension == 16:
            return _double(_sqs8(), 8)
        if dimension == 20:
            return _double(_SQS10, 10)
    raise ValueError(f"no stored {name} design in dimension {dimension}")


@_equation("EQ-MEAS-FUS-153")
def _block_points(
    dimension: int, blocks: Sequence[Sequence[int]], signs: Sequence[Vector]
) -> list[Vector]:
    """Return the unit points of an orbit carried by blocks.

    Args:
        dimension: ``n``.
        blocks: Supports.
        signs: Sign rows of length ``n``; on each block their distinct
            restrictions are used.

    Returns:
        One point per block and distinct restricted sign pattern, with
        entries ``+-1`` on the block and zero elsewhere.

    References:
        [EQ-MEAS-FUS-153]. No mathematical equation is evaluated.

    """
    points = []
    for block in blocks:
        patterns = sorted({tuple(s[j] for j in block) for s in signs})
        for pat in patterns:
            x = [0.0] * dimension
            for j, sj in zip(block, pat, strict=True):
                x[j] = sj
            points.append(tuple(x))
    return points


@_equation("EQ-MEAS-FUS-153")
def _class_residual(
    dimension: int, orbits: Sequence[tuple[str, float, float, int]]
) -> float:
    """Return the largest relative residual of the seven degree-seven equations.

    Args:
        dimension: ``n``.
        orbits: ``(kind, total weight, magnitude, support size)`` per orbit.

    Returns:
        ``max |sum W u^(2 j) k^(m) / n^(m) - target| / target`` over the
        classes ``(j, m)`` of the module docstring (``k^(m)`` the falling
        factorial).

    References:
        [EQ-MEAS-FUS-153].

    """
    classes = {
        (0, 0): 1.0,
        (1, 1): 1.0,
        (2, 1): 3.0,
        (2, 2): 1.0,
        (3, 1): 15.0,
        (3, 2): 3.0,
        (3, 3): 1.0,
    }
    worst = 0.0
    for (j, m), target in classes.items():
        if m > dimension:
            continue
        total = math.fsum(
            w * u ** (2 * j) * math.perm(k, m) / math.perm(dimension, m)
            for _, w, u, k in orbits
            if m <= k
        )
        worst = max(worst, abs(total - target) / target)
    return worst


@_equation("EQ-MEAS-FUS-152")
def _tensor_gauss_hermite(
    dimension: int, nodes: int
) -> tuple[list[Vector], list[float]]:
    """Return the tensor Gauss-Hermite rule with ``nodes`` points per axis.

    Args:
        dimension: ``n`` (one or two here).
        nodes: Three or four.

    Returns:
        Points and positive weights of the product rule, exact to degree
        ``2 nodes - 1`` in each coordinate.

    References:
        [EQ-MEAS-FUS-152]. Closed-form Gauss-Hermite nodes (classical).

    """
    xs: tuple[float, ...]
    ws: tuple[float, ...]
    if nodes == 3:
        xs = (-math.sqrt(3.0), 0.0, math.sqrt(3.0))
        ws = (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
    else:
        a, b = math.sqrt(3.0 - math.sqrt(6.0)), math.sqrt(3.0 + math.sqrt(6.0))
        wa = 1.0 / (4.0 * (3.0 - math.sqrt(6.0)))
        wb = 1.0 / (4.0 * (3.0 + math.sqrt(6.0)))
        xs, ws = (-b, -a, a, b), (wb, wa, wa, wb)
    points: list[Vector] = []
    weights: list[float] = []
    for idx in itertools.product(range(nodes), repeat=dimension):
        points.append(tuple(xs[i] for i in idx))
        weights.append(math.prod(ws[i] for i in idx))
    return points, weights


@_equation("EQ-MEAS-FUS-152")
def _finish(
    points: list[Vector],
    weights: list[float],
    degree: int,
    construction: str,
    residual: float,
) -> PositiveRule:
    """Merge equal points and wrap a rule.

    Args:
        points: Points (possibly repeated).
        weights: Their weights.
        degree: Degree of exactness.
        construction: Description.
        residual: Residual of the defining equations.

    Returns:
        The rule with distinct points in sorted order.

    References:
        [EQ-MEAS-FUS-152]. No mathematical equation is evaluated.

    """
    merged: dict[Vector, float] = {}
    for p, w in zip(points, weights, strict=True):
        merged[p] = merged.get(p, 0.0) + w
    keys = sorted(merged)
    radius = max(math.sqrt(math.fsum(c * c for c in p)) for p in keys)
    return PositiveRule(
        tuple(keys),
        tuple(merged[k] for k in keys),
        degree,
        construction,
        residual,
        radius,
    )


@_equation("EQ-MEAS-FUS-152")
def _rule5(n: int) -> PositiveRule:
    """Build the degree-five rule (module docstring).

    Args:
        n: Dimension, ``1 <= n <= 31``.

    Returns:
        The rule.

    References:
        [EQ-MEAS-FUS-152].

    """
    if n <= 2:
        pts, ws = _tensor_gauss_hermite(n, 3)
        return _finish(pts, ws, 5, f"tensor Gauss-Hermite 3^{n}", 0.0)
    r1 = math.sqrt((n + 2.0) / 2.0)
    r2 = math.sqrt((n + 2.0) / (n - 2.0))
    w1 = 4.0 / (n + 2.0) ** 2
    cube_mass = ((n - 2.0) / (n + 2.0)) ** 2
    code = _SIGNS5.get(n)
    signs = _code_rows(n, code)
    points: list[Vector] = []
    weights: list[float] = []
    for sign in (1.0, -1.0):
        for i in range(n):
            points.append(tuple(sign * r1 if j == i else 0.0 for j in range(n)))
            weights.append(w1)
    for s in signs:
        points.append(tuple(r2 * c for c in s))
        weights.append(cube_mass / len(signs))
    kind = "whole cube" if code is None else f"strength-4 array of {len(signs)} rows"
    return _finish(points, weights, 5, f"Stroud 5-3 axis orbit + {kind}", 0.0)


@_equation("EQ-MEAS-FUS-153")
def _rule7_stored(n: int) -> PositiveRule:
    """Build the stored degree-seven rule of dimension ``n``.

    Args:
        n: A dimension with an entry in the stored table.

    Returns:
        The rule.

    References:
        [EQ-MEAS-FUS-153].

    """
    code, design, orbits = _RULE7[n]
    signs = _code_rows(n, code)
    points: list[Vector] = []
    weights: list[float] = []
    summary = []
    for kind, total, u in orbits:
        if kind == "origin":
            unit = [(0.0,) * n]
            k = 0
        elif kind == "axis":
            unit = _block_points(n, [(i,) for i in range(n)], signs)
            k = 1
        elif kind in ("pair", "triple"):
            k = _KIND_SUPPORT[kind]
            unit = _block_points(n, list(itertools.combinations(range(n), k)), signs)
        elif kind == "cube":
            unit = list(signs)
            k = n
        else:
            blocks = _design(kind, n)
            unit = _block_points(n, blocks, signs)
            k = len(blocks[0])
        for x in unit:
            points.append(tuple(u * c for c in x))
            weights.append(total / len(unit))
        summary.append((kind, total, u, k))
    residual = _class_residual(n, summary)
    text = " + ".join(f"{kind}" for kind, _, _, _ in summary)
    return _finish(points, weights, 7, text, residual)


@_equation("EQ-MEAS-FUS-153")
def _rule7(n: int) -> PositiveRule:
    """Build the degree-seven rule (stored, projected or tensor).

    Args:
        n: Dimension, ``1 <= n <= 20``.

    Returns:
        The rule.

    References:
        [EQ-MEAS-FUS-153].

    """
    if n <= 2:
        pts, ws = _tensor_gauss_hermite(n, 4)
        return _finish(pts, ws, 7, f"tensor Gauss-Hermite 4^{n}", 0.0)
    if n in _RULE7:
        return _rule7_stored(n)
    big = _PROJECT7[n]
    base = _rule7_stored(big)
    return _finish(
        [p[:n] for p in base.points],
        list(base.weights),
        7,
        f"projection of the n = {big} rule ({base.construction})",
        base.residual,
    )


@cache
@_equation("EQ-MEAS-FUS-152")
@_equation("EQ-MEAS-FUS-153")
def _rule(dimension: int, degree: int) -> PositiveRule:
    """Return the rule (cached).

    Args:
        dimension: ``n``.
        degree: Three, five or seven.

    Returns:
        The rule.

    References:
        [EQ-MEAS-FUS-152], [EQ-MEAS-FUS-153].

    """
    if degree == 3:
        r = math.sqrt(float(dimension))
        pts = [
            tuple(s * r if j == i else 0.0 for j in range(dimension))
            for s in (1.0, -1.0)
            for i in range(dimension)
        ]
        return _finish(pts, [1.0 / (2 * dimension)] * len(pts), 3, "axis orbit", 0.0)
    if degree == 5:
        return _rule5(dimension)
    return _rule7(dimension)


@_equation("EQ-MEAS-FUS-152")
@_equation("EQ-MEAS-FUS-153")
@source(
    "REF-KUPERBERG-2006",
    where="arXiv:math/0402047v2, Theorem 3.1",
    review="equation_read",
    relation="background",
    note="Degree-five Gaussian rule obtained by thinning a Stroud sign orbit.",
)
@source(
    "REF-VICTOIR-2004",
    where="Section 5.1 (Gaussian measure), with Section 2.3",
    review="equation_read",
    relation="background",
    note="Orthogonal arrays for a degree-five Gaussian sign orbit.",
)
@scientific_method("uncertis.positive_gaussian_rule", operation="uq.gaussian.rule")
def positive_gaussian_rule(dimension: int, degree: int = 5) -> PositiveRule:
    """Return a positive-weight rule for ``N(0, I_n)`` exact to a degree.

    Args:
        dimension: ``n``; up to 31 for degree five and 20 for degree seven.
        degree: Three, five or seven.

    Returns:
        Points and weights; every weight is positive and they sum to one.
        The rule integrates every polynomial of total degree at most
        ``degree`` exactly (to rounding).

    Raises:
        ValueError: If the degree is not 3, 5 or 7, or the dimension is out
            of range.

    Equation:
        [EQ-MEAS-FUS-152], [EQ-MEAS-FUS-153].

    References:
        [EQ-MEAS-FUS-152], [EQ-MEAS-FUS-153]; derived here (module docstring).

    """
    if isinstance(degree, bool) or degree not in _MAX_DIMENSION:
        raise ValueError("degree must be 3, 5 or 7")
    if isinstance(dimension, bool) or not isinstance(dimension, int):
        raise ValueError("dimension must be an integer")
    if not 1 <= dimension <= _MAX_DIMENSION[degree]:
        raise ValueError(
            f"dimension must lie between 1 and {_MAX_DIMENSION[degree]}"
            f" for degree {degree}"
        )
    return _rule(dimension, degree)


@_equation("EQ-MEAS-FUS-155")
def _place(mean: Vector, covariance: Matrix, rule: PositiveRule) -> list[Vector]:
    """Return the points ``m + L xi`` with ``P = L L'``.

    Args:
        mean: Mean ``m``.
        covariance: Positive-semidefinite covariance ``P``.
        rule: The unit rule of the same dimension.

    Returns:
        The transformed points (lower Cholesky factor).

    Raises:
        ValueError: If the covariance is not positive semidefinite.

    References:
        [EQ-MEAS-FUS-155].

    """
    factor = cholesky_semidefinite(covariance)
    n = len(mean)
    return [
        tuple(
            mean[i] + math.fsum(factor[i][j] * xi[j] for j in range(i + 1))
            for i in range(n)
        )
        for xi in rule.points
    ]


@_equation("EQ-MEAS-FUS-155")
@scientific_method(
    "uncertis.positive_cubature_expectation", operation="uq.gaussian.expectation"
)
def positive_cubature_expectation(
    g: Callable[[Vector], Sequence[float]],
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    degree: int = 5,
) -> Vector:
    """Approximate ``E[g(x)]``, ``x ~ N(mean, covariance)``, with a positive rule.

    Args:
        g: Vector-valued function of the state.
        mean: Mean ``m``.
        covariance: Positive-semidefinite covariance ``P``.
        degree: Three, five or seven.

    Returns:
        ``sum_i w_i g(m + L xi_i)``, exact for polynomials of degree at most
        ``degree``; a convex combination of the values of ``g``.

    Raises:
        ValueError: If shapes disagree, a value is not finite, ``P`` is not
            positive semidefinite, the dimension or degree is out of range,
            or ``g`` returns vectors of unequal length.

    Equation:
        [EQ-MEAS-FUS-155].

    References:
        [EQ-MEAS-FUS-155].

    """
    m, p = _checked(mean, covariance)
    rule = positive_gaussian_rule(len(m), degree)
    images = [_vector(g(x), "g(x)") for x in _place(m, p, rule)]
    width = len(images[0])
    if any(len(v) != width for v in images):
        raise ValueError("g must return vectors of one length")
    return tuple(
        math.fsum(w * v[j] for w, v in zip(rule.weights, images, strict=True))
        for j in range(width)
    )


@_equation("EQ-MEAS-FUS-091")
@_equation("EQ-MEAS-FUS-155")
@scientific_method(
    "uncertis.positive_cubature_transform", operation="uq.gaussian.moments"
)
def positive_cubature_transform(
    f: Callable[[Vector], Sequence[float]],
    mean: Sequence[float],
    covariance: Sequence[Sequence[float]],
    degree: int = 5,
) -> PositiveCubatureMoments:
    """Propagate ``N(mean, covariance)`` through ``f`` with a positive rule.

    Args:
        f: Vector-valued map.
        mean: Mean ``m``.
        covariance: Positive-semidefinite covariance ``P``.
        degree: Three, five or seven.

    Returns:
        The image mean, the image covariance (positive semidefinite), the
        cross-covariance and the number of evaluations. On a linear map the
        moments are ``A m``, ``A P A'`` and ``P A'``.

    Raises:
        ValueError: If shapes disagree, a value is not finite, ``P`` is not
            positive semidefinite, the dimension or degree is out of range,
            or ``f`` returns vectors of unequal length.

    Equation:
        [EQ-MEAS-FUS-155].

    References:
        [EQ-MEAS-FUS-155]; the moment form of [EQ-MEAS-FUS-091].

    """
    m, p = _checked(mean, covariance)
    rule = positive_gaussian_rule(len(m), degree)
    points = _place(m, p, rule)
    images = [_vector(f(x), "f(x)") for x in points]
    if any(len(v) != len(images[0]) for v in images):
        raise ValueError("f must return vectors of one length")
    mu, spread, cross = _moments(points, images, m, rule.weights, rule.weights)
    return PositiveCubatureMoments(mu, spread, cross, len(points))

"""Write formal/StatsLabFormal/CubaturePlane.lean with sympy-generated certificates.

Every exactness identity of a concrete rule is a polynomial identity in the
surds of the rule.  It is reduced modulo the defining relations of the surds
(sympy, lex order); the remainder must be zero (asserted), and the quotients
are written as the coefficients of a `linear_combination`, which Lean then
checks with `ring`.  sympy is only a certificate generator: nothing it says is
trusted, because Lean re-checks every identity.

    PYTHONIOENCODING=utf-8 python formal/scripts/gen_cubature_plane.py
"""

# ruff: noqa: E501 -- the long lines are templates of generated Lean source.

import pathlib

import sympy as sp

u, v, e, x10 = sp.symbols("u v e x10")
SYM = {
    "u": "(Real.sqrt 33)",
    "v": "(Real.sqrt 3)",
    "e": "(Real.sqrt (60 + 24 * Real.sqrt 3))",
    "x10": "(Real.sqrt 10)",
}
PAIRS = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (4, 0)]
DF = {0: 1, 1: 1, 2: 3, 3: 15, 4: 105, 5: 945}


def lean(expr):
    """Return a sympy expression as Lean source."""
    expr = sp.expand(expr)
    if expr == 0:
        return "0"
    s = sp.sstr(expr).replace("**", "^")
    # replace longest symbol names first
    for name in sorted(SYM, key=len, reverse=True):
        s = __import__("re").sub(rf"\b{name}\b", SYM[name], s)
    return s


def certificate(g, rels, gens, hyps):
    """Return the linear_combination certificate of an identity."""
    q, rem = sp.reduced(sp.expand(g), rels, *gens, order="lex")
    assert rem == 0, rem
    terms = [
        f"({lean(qi)}) * {h}"
        for qi, h in zip(q, hyps, strict=False)
        if sp.expand(qi) != 0
    ]
    return (
        ("linear_combination " + " + ".join(terms)) if terms else "linear_combination"
    )


def E(w0, wa, A, wb, B, wc, C, wm, R, S, k, j):
    """Return the reduced moment sum of the plane rule."""

    def z(m):
        return 1 if m == 0 else 0

    return (
        w0 * z(k) * z(j)
        + 2 * wa * (A**k * z(j) + z(k) * A**j)
        + 2 * wb * (B**k * z(j) + z(k) * B**j)
        + 4 * wc * C ** (k + j)
        + 4 * wm * (R**k * S**j + S**k * R**j)
    )


RULES = {
    "T6": dict(
        vals=(
            sp.Rational(1, 4),
            sp.Rational(53, 768) - 29 * u / 2816,
            (9 + u) / 2,
            sp.Rational(53, 768) + 29 * u / 2816,
            (9 - u) / 2,
            sp.Rational(3, 64),
            2,
            sp.Rational(1, 768),
            6 + 2 * v,
            6 - 2 * v,
        ),
        rels=[u**2 - 33, v**2 - 3],
        gens=(u, v),
        hyps=["hu", "hv"],
    ),
    "S20": dict(
        vals=(
            0,
            sp.Rational(1, 48),
            6,
            sp.Rational(59, 624) + 17 * v / 312,
            4 * v - 6,
            sp.Rational(5, 39) - 2 * v / 39,
            (3 + v) / 2,
            sp.Rational(1, 312) - v / 624,
            (12 + 2 * v + e) / 2,
            (12 + 2 * v - e) / 2,
        ),
        rels=[e**2 - 60 - 24 * v, v**2 - 3],
        gens=(e, v),
        hyps=["he", "hv"],
    ),
}

out = []
for name, rule in RULES.items():
    args = "w0 wa A wb B wc C wm R S"
    for k, j in PAIRS:
        g = E(*rule["vals"], k, j) - DF[k] * DF[j]
        cert = certificate(g, rule["rels"], rule["gens"], rule["hyps"])
        out.append(f"""lemma {name}.E_{k}_{j} : E {name}.w0 {name}.wa {name}.A {name}.wb {name}.B {name}.wc {name}.C
    {name}.wm {name}.R {name}.S {k} {j} = gm (2 * {k}) * gm (2 * {j}) := by
  surd_facts
  rw [{f"gm_two_mul_{k}" if k == j else f"gm_two_mul_{k}, gm_two_mul_{j}"}]
  simp only [E, {name}.w0, {name}.wa, {name}.A, {name}.wb, {name}.B, {name}.wc, {name}.C, {name}.wm,
    {name}.R, {name}.S]
  {cert}
""")
    val = sp.expand(E(*rule["vals"], 5, 0))
    _, rem = sp.reduced(val, rule["rels"], *rule["gens"], order="lex")
    cert = certificate(val - rem, rule["rels"], rule["gens"], rule["hyps"])
    out.append(f"""lemma {name}.E_5_0 : E {name}.w0 {name}.wa {name}.A {name}.wb {name}.B {name}.wc {name}.C
    {name}.wm {name}.R {name}.S 5 0 = {lean(rem)} := by
  surd_facts
  simp only [E, {name}.w0, {name}.wa, {name}.A, {name}.wb, {name}.B, {name}.wc, {name}.C, {name}.wm,
    {name}.R, {name}.S]
  {cert}
""")

# one-dimensional five-point rule: even moments
w1 = (7 + 2 * x10) / 60
w2 = (7 - 2 * x10) / 60
for k in range(6):
    val = (
        sp.Rational(8, 15) * (1 if k == 0 else 0)
        + 2 * w1 * (5 - x10) ** k
        + 2 * w2 * (5 + x10) ** k
    )
    if k <= 4:
        target = DF[k]
        cert = certificate(val - target, [x10**2 - 10], (x10,), ["h10"])
        rhs = f"gm (2 * {k})"
        pre = f"rw [gm_two_mul_{k}]\n  "
    else:
        _, rem = sp.reduced(sp.expand(val), [x10**2 - 10], x10)
        cert = certificate(val - rem, [x10**2 - 10], (x10,), ["h10"])
        rhs = lean(rem)
        pre = ""
    out.append(f"""lemma GH5.even_{k} : 8 / 15 * 0 ^ {k} + 2 * ((7 + 2 * Real.sqrt 10) / 60) * (5 - Real.sqrt 10) ^ {k}
    + 2 * ((7 - 2 * Real.sqrt 10) / 60) * (5 + Real.sqrt 10) ^ {k} = {rhs} := by
  surd_facts
  {pre}{cert}
""")

template = (
    pathlib.Path(__file__)
    .with_name("CubaturePlane.template.lean")
    .read_text(encoding="utf-8")
)
target = pathlib.Path(__file__).parents[1] / "StatsLabFormal" / "CubaturePlane.lean"
target.write_text(
    template.replace("-- @@CERTIFICATES@@", "\n".join(out)),
    encoding="utf-8",
    newline="\n",
)
print("wrote", target, len(out), "certificate lemmas")

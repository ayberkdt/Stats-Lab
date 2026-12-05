# ADR-0343: Derivative products and a strict policy at kinks

- Status: Accepted (experimental APIs)
- Date: 2026-12-04

## Context

Forward mode (`numerics.Dual`, `jacobian`, `hessian`, `gradient`) and reverse
mode (`numerics.autodiff.reverse`: `vector_jacobian_product`,
`hessian_vector_product`, `reverse_gradient`) are in place. Two things were
missing for workflows that differentiate large models:

- There was no forward-mode Jacobian-vector product. `jacobian` seeds one
  tangent entry per input, so a product `J v` needed an `n`-entry tangent per
  operation and a full Jacobian that was then multiplied by `v`.
- At a kink the two modes return the convention "derivative 0"
  (`abs(0)`, `hypot` at the origin), which is an element of the subdifferential
  and is passed on as a gradient without any sign that it is a convention.
  `tests/test_reverse_autodiff.py::test_kink_conventions` asserts the
  convention and must keep passing as the default.

No source was read for this change. The directional derivative along a line,
the dot identity and the subdifferentials of `abs` and of the Euclidean norm
are classical and were not read; the equation records say so. The existing
reference keys cited by the neighbouring records are reused and were not
re-read in this change.

## Decision

1. **New module `numerics.autodiff.products`** (standard library only,
   experimental although the package is labelled stable: the stability table
   in `core.stability` holds one label per top-level package and no
   per-module entries, so the label is stated in the module docstring as in
   the other experimental modules). Public names exported from
   `uncertis.numerics`: `jacobian_vector_product`, `value_and_vjp`,
   `value_and_hvp`, `DerivativeProduct`, `strict_kinks` [EQ-AD-PROD-001,
   EQ-AD-PROD-002].
2. **`jacobian_vector_product(function, x, direction)`** calls the function
   once with the single-tangent seeds `x_i + v_i eps` and reads the tangent of
   each output: no Jacobian and no tape.
3. **`value_and_vjp` and `value_and_hvp`** are thin wrappers that call the
   existing `vector_jacobian_product` and `hessian_vector_product` unchanged;
   a wrapper around the user function keeps the outputs of the one recording,
   so the value comes without a second evaluation and the evaluation count is
   measured, not assumed.
4. **`DerivativeProduct`** is a frozen dataclass with `kind`, `method`,
   `value`, `product`, `function_evaluations` and `backward_sweeps`.
5. **`strict_kinks()`** is a context manager over a `contextvars.ContextVar`
   (private module `numerics.autodiff._kink_policy`). Under it `abs` at exactly 0 and
   `hypot` at all-zero coordinates raise `NonDifferentiableError` in
   `Dual` and `ReverseVariable` (also inside the forward-over-reverse
   Hessian-vector product). The variable is reset with its token in a
   `finally` block, so the previous policy returns after an exception and
   blocks nest. It is context-local: another thread keeps the default.
   The check runs only inside the branch that handles the exact kink value
   (`primal == 0.0`); a NaN argument is not a kink and does not raise. In the
   forward `hypot` the check sits in the `else` of the existing
   `!= 0` test, so no added work runs for a non-kink value. The
   `contextvars` rules apply as usual: a thread started inside the block
   starts with an empty context, an `asyncio` task created inside it
   inherits the policy, a generator suspended inside the block keeps it on in
   the caller, and leaving the block from a different context raises
   `ValueError` and leaves it on.
6. **The error class moves, its identity does not.** `Dual` (in `autodiff`)
   must raise the class that `reverse_autodiff` defined, and `reverse_autodiff`
   imports `autodiff`, so the class was moved to `numerics.autodiff._kink_policy` and
   `reverse_autodiff` imports it under the same name. `__module__` is set to
   `uncertis.numerics.autodiff.reverse`, so its public path, `isinstance`
   checks and pickles are unchanged. Its docstring now also names the strict
   kink case, which changes the first line in the generated API reference.
7. **Kink primitives found.** A search of `autodiff.py` and
   `reverse_autodiff.py` found two: `abs` (and `admath.fabs`, which calls it)
   and `hypot`. The modules have no `max`, `min`, `sign` or clipping
   function, so ties of those do not exist here; `if v > 0` on a variable
   selects a branch and differentiates the branch taken, which the policy
   cannot see, and the module docstring says so. Python's built-in `max` and
   `min` work on the variables through comparisons and return a tie
   convention silently (`max(x, -x)` at 0 gives derivative 1); they are not
   detected, as are branches. `v ** 0` has the exact derivative 0 and `atan2`
   at the origin already fails. `0.0 ** v` at `v = 0` is discontinuous (0 for
   `v > 0`, 1 at 0) and both modes return 0 there; it is a convention that
   the strict policy does **not** refuse (decision: it is not treated as a
   kink primitive).
8. **No change** to `GradientEvaluator`, to the defaults of any driver, or to
   any numerical output or seed stream.

## Consequences

- A caller who wants kinks reported wraps the call in `strict_kinks()`;
  nothing else changes. Samplers that map `ValueError` to "outside the
  support" would treat a strict kink as outside the support, as for `sqrt(0)`.
- `strict_kinks` is context-local by design: a worker thread that should be
  strict must enter the context itself (a context variable is not copied to a
  new thread, except in builds where threads inherit the context).
- Not provided: batched products (several directions), a derivative-provider
  protocol for `GradientEvaluator`, one-sided derivative policies, and
  detection of non-smoothness that is a branch on a comparison.

## Verification evidence

`tests/test_derivative_products.py` (AF-04 and the checks below). Numbers come
from the commands run for this change.

- AF-04, exact (Fraction products of the hand-derived Jacobian and Hessian):
  `F(2, 0) = (4, 3)`, `J v = (-8, -1)`, `J' w = (16, 22)`, `w' (J v) =
  v' (J' w) = -28`, gradient `(4, 6)`, `H v = (-4, -5)`; equality is exact.
- Dot test (20 random `v`, `w`, map `R^4 -> R^3` with `sin`, `exp`, `log`) and
  closed-form Jacobian products agree to 1e-13; Hessian-vector products of a
  scalar function of `R^3` agree with the closed-form Hessian to 1e-12, and
  `u' (H v) = v' (H u)` to 1e-12.
- Taylor ladder: the remainder `||F(x + h v) - F(x) - h J v||` over
  `h = 1e-1 .. 1e-4` (13 steps) has least-squares slope 1.99991 (accepted
  range 1.8 to 2.2); the remainder falls from 5.85e-3 at `h = 1e-1` to
  5.85e-9 at `h = 1e-4`. Below 1e-7 the roundoff floor appears (5.9e-15 at
  1e-7, 3.2e-16 at 1e-8), which is why the fit stops at 1e-4. With the
  Hessian-vector product the second-order remainder over `h = 1e-1 .. 1e-3`
  has slope 3.00306 (accepted 2.8 to 3.2).
- Strict policy: `abs` at 0 and `hypot` at the origin raise in `derivative`,
  `gradient`, `reverse_gradient`, the three products and the Hessian-vector
  product; outside the context the same calls return the convention 0
  (`reverse_gradient` of `abs(x0) + x1^2` at `(0, 3)` is `(0.0, 6.0)`); away
  from a kink the results inside and outside are equal; the policy is
  restored after an exception and after nesting; a thread running while
  another is strict sees the default, a thread started inside the block sees
  the default (skipped on interpreters that copy the context into new
  threads), an `asyncio` task created inside the block inherits strict mode,
  and a strict block in a worker is not visible in the main thread. A NaN
  argument gives the same result inside and outside the block. The nested
  forward drivers `hessian` and `value_gradient_and_hessian` also raise.
  `backward_sweeps` is 0 for a scalar function with a constant output and 1
  otherwise. `NonDifferentiableError` and an instance survive a pickle round
  trip, and the Hessian-vector recording carries one tangent per input
  (n = 1000).
- Large analogue `n = 1000` (`F_i = x_i x_{i+1} + sin x_i`): the function is
  called once, every seed carries a tangent of length 1 (1000 entries in
  total, where the Jacobian route needs `n * n = 10^6`), and the product
  matches the closed form to 1e-13. The vector-Jacobian and Hessian-vector
  products make one call and one sweep each.
- Overhead of the strict check (best of 15 repeats of 200000 calls, three
  alternating runs, base commit extracted with `git archive` against this
  tree): `abs` of a dual at 0, base 989 to 1336 ns against 1358 to 1462 ns
  here, which is the added cost of one function call and one `ContextVar.get`
  (68 to 92 ns measured alone); `abs` of a dual not at 0, base 621 to 935 ns
  against 533 to 822 ns (no added code on that path, the spread is machine
  noise). A 1000-term function (`abs` and `hypot` per term), best of 60 and
  40 repeats, three alternating runs: forward 13.5 to 18.9 ms at the base
  against 13.9 to 19.5 ms here; reverse 14.3 to 19.6 ms against 13.2 to
  16.8 ms; the differences are inside the run-to-run noise of this machine
  (about 30%), so no overhead is claimed beyond the per-kink cost above.
- `python -m pytest tests/test_documentation_contract.py
  tests/test_architecture.py tests/test_stability.py -q -p no:cacheprovider`
  and the existing `tests.test_reverse_autodiff` and `tests.test_autodiff`
  (including `test_kink_conventions`) pass.

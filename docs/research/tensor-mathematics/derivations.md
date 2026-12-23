# Derivations

The records of the [equation registry](../../equation-registry.md) state formulas. This
file shows why they hold where the argument is not in a textbook, or where the library
relies on a detail. `|.|` is the Euclidean (Frobenius) norm, `|.|_2` the spectral norm.

## 1. The error of a truncation is a sum of squares

Let `T` be a table and `M` its unfolding with the first index as row. With an orthonormal
basis `U` of some columns, the first step replaces `M` by `U U'M`. The rest of the
algorithm works on `U'M`, a table with one index less, and ends with some `N` instead of
`U'M`. The result is `U N`, and

`M - U N = (1 - U U') M + U (U'M - N)`.

The columns of the first part are orthogonal to the range of `U`, those of the second lie
in it. So `|M - U N|^2 = |(1 - U U')M|^2 + |U'M - N|^2`, because `U` preserves norms.
The first term is the sum of the squared singular values that were dropped. The second
is the squared error of the same algorithm for a smaller table. By induction the squared
error is the sum of all squared singular values that were dropped at all bonds.

Two consequences are used. The error is known without a comparison with `T`. And the
allowed square `e^2 |T|^2` can be spent like a budget: a bond may take the remaining
budget divided by the number of remaining bonds, and what it does not use is left to the
others. The sum never exceeds the budget.

For a given train the same holds if the cores behind the current bond have orthonormal
rows: then the singular values of the current core are those of the unfolding of the
whole table.

## 2. A bound of a norm from the blocks of the cores

Let `N(.)` be a norm of matrices with `N(A x B) <= N(A) N(B)` for Kronecker products; the
spectral norm and the largest sums of absolute values in rows or columns have this
property with equality. A matrix in train form is

`A = sum over a_1, ..., a_(d-1) of A_1[., .][1, a_1] x A_2[., .][a_1, a_2] x ... x A_d[., .][a_(d-1), 1]`,

so by the triangle inequality `N(A) <= sum prod_k N_k[a_(k-1), a_k]` with
`N_k[a, b] = N(A_k[., .][a, b])`. The right side is the product of the small matrices
`N_k`. For a Kronecker sum with cores `[[1, 0], [A_k, 1]]` it is `sum_k N(A_k)`, which is
the spectral norm itself if all `A_k` are positive semidefinite.

`|A|_2 <= |A'A|_F^(1/2)` holds because the squared singular values of `A` are the
singular values of `A'A`, and the largest one is at most the root of the sum of squares.
`|A|_2^2 <= |A|_1 |A|_inf` is the bound of the spectral radius of `A'A` by its largest row
sum.

## 3. What the small systems inherit

With `P` the matrix that maps the entries of one core to the table, `P'P = 1`. For a
symmetric matrix the values `v'P'A P v = (P v)'A (P v)` with `|v| = 1` are values of the
same form for `A`, so all eigenvalues of `P'A P` lie between the smallest and the largest
one of `A`. For a matrix with `x'A x > 0` the small matrix has the same property and is
regular: `P'A P v = 0` would give `v'P'A P v = 0`. For a matrix that is only regular it
can be singular; an example is `A = [[0, 1], [1, 0]]` with `P = [1, 0]'`, where
`P'A P = 0`. This is why `structure="general"` solves the normal equations.

## 4. Partial traces find the axes of a sum and of a product

Let `B = B_1 x 1 x 1 + 1 x B_2 x 1 + 1 x 1 x B_3` with symmetric parts of the sizes `p`,
`q`, `r`. The partial trace over the last two indices is
`q r B_1 + (r tr B_2 + q tr B_3) 1`, which has the eigenvectors of `B_1`; likewise for the
others. In the basis of all three `B` is diagonal, so that its diagonal is all of it. For
`B = B_1 x B_2 x B_3` the partial trace is `tr(B_2) tr(B_3) B_1`, with the same
conclusion, unless a trace is zero. For a positive definite `B` every diagonal entry in
any orthonormal basis is `u'B u > 0`.

## 5. The error of an exponential sum for `1/x`

For `x > 0` the substitution `t = e^s` in `1/x = integral_0^inf e^(-x t) dt` gives
`1/x = integral f(s) ds` with `f(s) = exp(s - x e^s)`.

*Trapezoidal rule.* By Poisson's formula `h sum_k f(k h) = sum_m F(m/h)` with
`F(y) = integral f(s) e^(-2 pi i y s) ds`. With `u = x e^s`,
`F(y) = x^(-1) x^(2 pi i y) Gamma(1 - 2 pi i y)`. The term `m = 0` is `1/x`. The others have
the absolute value `x^(-1) |Gamma(1 + 2 pi i m/h)|`, and
`|Gamma(1 + i z)|^2 = pi z / sinh(pi z)`. So the error relative to `1/x` is at most
`a(h) = 2 sum_(m >= 1) (y_m / sinh y_m)^(1/2)`, `y_m = 2 pi^2 m/h`, for every `x`.

*Large nodes.* For `s >= s_1 >= 0` and `x >= 1` the function `f` decreases, because
`f'/f = 1 - x e^s <= 0`. So the sum over the nodes above `s_1` is at most
`integral_(s_1)^inf f ds = exp(-x e^(s_1)) / x`. Relative to `1/x` this is at most
`exp(-e^(s_1))`.

*Small nodes.* They have the weights `w_i = h t_i` and the exponents `t_i = e^(s_i)`,
which form geometric series below `t_0 = e^(s_0)`:
`sum w_i t_i^(j-1) = h t_0^j / (e^(j h) - 1)`. They are replaced by one term with the same
total weight `W` and the mean exponent `b`. Taylor's formula at `b` for `g(t) = e^(-x t)`
with `0 <= g'' <= x^2` gives
`0 <= sum w_i g(t_i) - W g(b) <= (x^2 / 2) sum w_i (t_i - b)^2 = (x^2/2) v`,
`v = sum w_i t_i^2 - (sum w_i t_i)^2 / W`. Relative to `1/x` this is `x^3 v / 2`, which is
largest at `x = q`.

The three parts are added. The step, the first and the last node are chosen so that they
take one half and twice one quarter of the tolerance.

## 6. From the scalar to the matrix, without the condition number

In the eigenbasis `V` of a Kronecker sum `A` is diagonal with the entries `l`, and the sum
of exponentials `B` has the entries `S(l / c) / c` with the smallest eigenvalue `c`. For
`A x = b` the coefficients of `x - B b = (1 - B A) x` are those of `x` times
`1 - (l / c) S(l / c)`, which section 5 bounds by `e`. With mass matrices `V'M V = 1`, so
that the Euclidean norm of the coefficients is `(x'M x)^(1/2)`.

The bound does not contain the condition number because it compares with `x`, not with
`b`. A residual gives less: a small residual allows an error that is larger by the
condition number.

## 7. Exact scalar products

A float is `m 2^e` with an integer `m`. For a core with the smallest exponent `e_k` all
entries are integers times `2^(e_k)`. The recursion of the scalar product,
`S_k = sum_i G_k[i]' S_(k-1) H_k[i]`, uses products and sums of integers only, so that
`<a, b> = n 2^(sum of all e_k)` with an exact integer `n`. The three products in
`|a - b|^2 = <a, a> - 2 <a, b> + <b, b>` are brought to one exponent; their cancellation
costs nothing. For `n 2^E` with even `E` and `n` shifted to at least 130 bits, the integer
root `ceil(sqrt n)` rounded up to 53 bits is at least the root and at most `1 + 2^(-51)`
times as large.

# Derivations

The formulas of the branch on information theory and geometry that are not copied from a
book, each with the steps that lead to it. Keys of the form `EQ-...` point to the
[equation registry](../../equation-registry.md). Logarithms are natural.

## 1. Bounds of the capacity (EQ-INFO-CAP-001)

For any law `q` of the outputs `sum_x p(x) D(W_x || q) = I(p, W) + D(pW || q)`. So
`I(p, W) <= sum_x p(x) D(W_x || q) <= max_x D(W_x || q)`. The right side does not contain `p`,
therefore `C <= max_x D(W_x || q)`. With a budget every allowed `p` satisfies
`sum_x p(x) s (B - c(x)) >= 0` for `s >= 0`; adding this to the middle term gives the bound
with a price. At the optimum both sides agree, because the conditions of Karush, Kuhn and
Tucker say `D(W_x || q) + s (B - c(x)) = C` for all `x` that are used and `<= C` for the
others. In the code `p` and `s` come from floating-point iterations. The two sides are then
computed with intervals, and the row sums are divided out as intervals too. The result is a
proof for the channel whose rows are the given numbers divided by their sums.

Costs are counted from the cheapest input and in units of the rest of the budget. The
statement `E c <= B` is checked with these differences, so that no digits are lost for budgets
that are only a little larger than the smallest cost.

## 2. Codes of finite length (EQ-INFO-CAP-002)

Draw `M` words independently from `p^n` and decide for the word with the largest likelihood.
For a sent word `x` and a received `y` an error needs another word `x'` with
`W(y|x') >= W(y|x)`. For `0 <= rho <= 1` and `a = 1 / (1 + rho)`:

`P(error | x, y) <= [(M - 1) sum_(x') p(x') (W(y|x') / W(y|x))^a]^rho`.

The mean over `x` and `y` is `(M - 1)^rho sum_y [sum_x p(x) W(y|x)^a]^(1 + rho)`. For
independent uses the sum is a power, which gives `(M - 1)^rho exp(-n E_0(rho, p))`. At least
one code is not worse than the mean. The bound holds for every `rho`, so the code searches the
best one in floating point and evaluates the bound once with intervals.

For the other direction let `V` be the message and `V'` the decision, with the error `e`. The
inequality of Fano gives `H(V | V') <= h(e) + e log M`. So
`log M = H(V) <= I(V; V') + h(e) + e log M <= n C + h(e) + e log M`, and
`log M <= (n C + h(e)) / (1 - e)` with the proved upper bound of `C`.

## 3. Best levels for two inputs (EQ-INFO-CAP-003)

Let `r(y) = P(1|y)`. The information that is lost by a map to levels is
`sum_y P(y) D(P(.|y) || P(.|level of y))`. For a fixed set of level laws every `y` is best sent
to the level with the smallest divergence. For two inputs `D(r || c) - D(r || c')` is a linear
function of `r`, so the values of `r` that prefer `c` to `c'` are a half line. Each level
therefore takes an interval of `r`, that is neighbours in the sorted order. The best cut into
intervals follows from dynamic programming. Values with equal `r` lose nothing when they are
put together, so their order does not matter.

## 4. Bounds of the rate for a given error (EQ-INFO-RD-001)

Let `K(y|x)` have the mean error `D' <= D`, the output law `q` and `I = I(p, K)`. Let `u`, `s`
satisfy `sum_x p(x) exp(u_x - s d(x, y)) <= 1` for all `y`. Then

`sum_x p(x) u_x - s D' - I = sum_(x, y) p(x) K(y|x) log[exp(u_x - s d(x, y)) q(y) / K(y|x)]`
`<= log sum_(x, y) p(x) q(y) exp(u_x - s d(x, y)) <= log sum_y q(y) = 0`

by the inequality of Jensen. So `I >= sum p u - s D' >= sum p u - s D`. In the code every `u`
is lowered by the logarithm of the largest sum over `x`, computed with intervals, which makes
the condition true for the numbers that are used.

A pair with an infinite error has `exp(-s d) = 0` for every `s`. The upper bound is evaluated
for a law `K` that has no weight on such pairs and whose mean error is not above `D`.

## 5. Histogram with the shortest description (EQ-INFO-NML-002)

A histogram with `K` bins on `E` cells is described in two steps. First its inner edges: there
are `binom(E - 1, K - 1)` choices, all with the same length. Then the cell of every value: a
cell in a bin with `n_k` of `n` values and `e_k` cells has the probability `n_k / (n e_k)`. The
shortest code that is fair to all data adds `log C(n, K)`. The sum is `L`. The data part is a sum over
the bins, and the other parts depend on `K` only. So for every `K` the best edges follow from
dynamic programming, and the best `K` from a comparison of the sums.

Edges that are not at a cell with data on one side can be moved without a change of the
counts. The cost of a bin with fixed counts is monotone in its width, so only edges next to
occupied cells can be best. The program uses this to skip the others.

## 6. Evidence against independence (EQ-INFO-CTW-003)

Let the symbols be independent with the law `p`. `P_w` is the law of a sequence: the sum of
`P_w(x, j)` over `j` is `P_w(x)`, because this holds for every tree and every law in the mean.
So `M_n = P_w(x_1 ... x_n) / prod_t p(x_t)` is a nonnegative martingale with the mean one, and
`P(sup_n M_n >= 1 / a) <= a` by the inequality of Ville. The largest likelihood is at least
`prod_t p(x_t)`, hence `E_n <= M_n` for all `n`. The first `D` symbols are given in both parts.

## 7. Least information with given pairs (EQ-INFO-MULTI-003)

Let `Q` be a law with the pairs `P(s, y)` and `P(s, z)`, and let `l`, `m` satisfy
`sum_s exp(l(s, y) + m(s, z)) <= 1`. Then

`sum P(s, y) l + sum P(s, z) m + H_Q(S | Y, Z) = sum Q(s, y, z) log[exp(l + m) / Q(s | y, z)]`
`<= sum_(y, z) Q(y, z) log sum_s exp(l(s, y) + m(s, z)) <= 0`.

So `I_Q(S; Y, Z) = H(S) - H_Q(S | Y, Z) >= H(S) + sum P l + sum P m`. This proves the lower
bound for all `Q` at once. The best `l`, `m` solve a geometric program with one limit for each
pair `(y, z)`. Its multipliers are `Q(y, z)`, and the shares of the terms are `Q(s | y, z)`.

The numbers of a target can be shifted, `l(s, .) + a` and `m(s, .) - a`, without a change of
the limits or the value. One number for each target is therefore set to zero. Pairs with a
probability below `1e-15` are left out of the program. Afterwards they get such a low number
that their terms add at most `1e-15` to a sum. The largest sum is computed and all `l` are
lowered by its logarithm, so the bound does not depend on the accuracy of the program.

For the upper bound the law from the multipliers must have the pairs exactly. A few rounds of
scaling bring the sums close. Then the law is multiplied by the largest number `<= 1` for which
no sum is too large, and the missing amounts `a_y`, `b_z` of a target, which have the same
total `r`, are added as `a_y b_z / r`.

## 8. Entropy from counts (EQ-INFO-SAMPLE-004)

`-log p = sum_(v >= 1) (1 - p)^v / v`, so `H = sum_(v >= 1) 1/v sum_k p_k (1 - p_k)^v`. For
`v <= n - 1` the number

`Z_v = sum_k n_k / n prod_(j = 1 ... v) (1 - (n_k - 1) / (n - j))`

is the probability that a random observation of the sample differs from `v` other ones drawn
without replacement. Its mean is `sum_k p_k (1 - p_k)^v`. The sum over `v` of
`1/v prod_j (n - n_k + 1 - j) / (n - j)` from `1` to `n - n_k` is `psi(n) - psi(n_k)`. (For
`n_k = n` both are zero. The step from `n_k` to `n_k - 1` adds `1 / (n_k - 1)` on both sides.)
So `H_1 = sum_(v = 1 ... n - 1) Z_v / v`, and its mean is `H` without the terms from `v = n` on.

For the shares `H_0 = log n - 1/n sum_k f(n_k)` with `f(m) = m log m`. If one observation is
changed, one count goes from `a` to `a - 1` and another one from `b` to `b + 1`. The changes
of `f` lie between zero and `f(n) - f(n - 1)`, because `f` is convex. So `H_0` changes by at
most `c = [f(n) - f(n - 1)] / n`, and the inequality of McDiarmid gives the statement about
the deviation from the mean. The mean itself lies between `H - log(1 + (K - 1) / n)` and `H`:
`E D(shares || p) <= log(1 + E chi^2) = log(1 + (K - 1) / n)` by the inequality of Jensen.

## 9. Two laws that look alike (EQ-INFO-LIMIT-001, EQ-INFO-LIMIT-003)

The best test decides for the larger of `a p` and `b q`, so `P_e = integral min(a p, b q)`.
From `min(x, y) <= x^s y^(1 - s)` follow the upper bounds. For the lower one let
`m = min(a p, b q)` and `M = max(a p, b q)`, with `integral M = 1 - P_e`. By the inequality of
Cauchy and Schwarz `(sqrt(a b) r)^2 = (integral sqrt(m M))^2 <= P_e (1 - P_e)`. Solving for the
smaller root gives the bound. For `n` observations `r` becomes `r^n`.

For an estimator `T` and two laws `p_0`, `p_1` of the data the mean of both squared errors is
at least the smallest value of `1/2 [p_0 (T - g_0)^2 + p_1 (T - g_1)^2]` at every point, that is
`(g_1 - g_0)^2 / 2 integral p_0 p_1 / (p_0 + p_1)`. Again by Cauchy and Schwarz
`r^2 <= integral p_0 p_1 / (p_0 + p_1) integral (p_0 + p_1)`, so the integral is at least
`r^2 / 2`. The larger of both errors is at least their mean, `(g_1 - g_0)^2 r^2 / 4`.

## 10. Conditions that contradict each other (EQ-INFO-PROJECT-003)

If a law `q` on the states has the means `t`, then `sum_x q(x) sum_i l_i (f_i(x) - t_i) = 0` for
every `l`. This is impossible if the inner sum is negative for all states. Conversely, if `t`
is not in the convex hull of the points `f(x)`, a separating plane gives such an `l`. The
largest value of `sum_i l_i t_i - log Z(l)` is then infinite, and the search for the
multipliers runs along such a direction until the check succeeds.

If `t` lies on the boundary of the hull, the inner sum is at most zero for some `l`, and only
the states with the value zero can have a positive probability. A linear program finds the
largest set of states that can be excluded in this way: maximize `sum_x s_x` with
`sum_i l_i (f_i(x) - t_i) <= -s_x`, `0 <= s_x <= 1`. The problem on the other states has a
solution with positive probabilities, and Newton's method finds it.

## 11. Least information for control (EQ-CTL-INFO-002, EQ-CTL-INFO-003)

Let `P` be the covariance of the state given all readings up to now, for the stationary loop. Before the next reading the covariance
is `A P A' + W`, whatever the input was. A reading can only lower it: `P <= A P A' + W`. Its information is
`1/2 log det(A P A' + W) - 1/2 log det P`. The cost of any controller that acts on the readings is at least that of `u = -K z` with
the conditional mean `z`, and this is `trace(S W) + trace(T P)`. The first part is paid even with exact knowledge, because the noise acts
before anybody can react.

With `det(A P A' + W) = det W det P det(P^-1 + A'W^-1 A)` the information is
`f(P) = 1/2 log det W + 1/2 log det(P^-1 + A'W^-1 A)`. The map `P -> (P^-1 + G)^-1` is concave for positive matrices, and
`-log det` is convex and falls, so `f` is convex. Both limits are linear in `P`. So the problem is convex, and

`f(P) >= f(P_0) + <grad f(P_0), P - P_0>`.

For allowed `P` the numbers `<L, A P A' + W - P>` and `s (D - <T, P>)` are nonnegative, with `D = J - trace(S W)`. Subtract them on the
right side. The terms with `P` add up to `<grad f(P_0) - A'L A + L + s T, P>`, which is nonnegative by assumption. What remains is
the bound.

The multipliers come from the central path. At a point of the path with the sharpness `t` they are `L = M^-1 / t` and
`s = 1 / (t r)`, where `M` and `r` are what is left in the two limits. Then the matrix in the assumption is zero, and the bound is `(n + 1) / t`
below the value. `M` is nearly singular in every direction that is not measured. It is therefore carried along with its own steps
and not computed as a difference, and `L` is corrected with the next Newton step. The sign of the matrix is made safe by
taking the tangent at `(1 + e) P_0` with the smallest `e` from a short list that works.

The last formula of the registry: by the inequality of Minkowski
`det(A P A' + W)^(1/n) >= |det A|^(2/n) det(P)^(1/n) + det(W)^(1/n)`, and `det(P)^(1/n) <= trace(T P) / (n det(T)^(1/n)) <= D / (n det(T)^(1/n))` by the
inequality between the two means.

A design that reaches `P`: a reading with `C'C = P^-1 - (A P A' + W)^-1` changes the inverse of the covariance from the
second matrix to the first one.

# Open questions

## A longer period never costs less

*Conjecture.* For a fixed shape `g(τ / P)` the least fuel `J*(P)` does not fall when `P` grows.

Stretching the time by `a` is the same as a problem with growth `a` and noise `a`, so the conjecture
says that `a^(-1/2)` times the least cost of that problem does not fall with `a`.

*Evidence.* 60 random shapes of five families (exponentials of Fourier sums, step functions, narrow
windows, lopsided ramps, several peaks) at 14 periods from 0.15 to 12 growth times: the smallest
relative rise between neighbouring periods was +0.0012. The earlier study had 12 shapes at five
periods. The search script was run outside the repository, on an approximate solver.

*What is known.* The limits agree with it: `b / max g` for fast and `b × mean(1/g)` for slow change,
and the first is the smaller one. The quick ceiling rises with the period, since the envelope falls.
The least cost is monotone in the noise, but not in the growth, and that blocks the simple proof.

*Status.* Open. Nothing else depends on it.

## Others

- A floor for all six coordinates that depends on the required accuracy.
- Boundedness of the central coordinates under the rule with a part across.
- The best rule for chances at regular times; the form of a cut to a band is assumed.
- A program for two growing modes from Theorem 9, and how close it comes to the least fuel.
- Whether the disc for growing oscillations is contained in the results of Christensen, Thomsen and
  Trottner.
- Uniqueness and smoothness of the solution of the periodic problem are not needed for the
  certificates and were not studied.

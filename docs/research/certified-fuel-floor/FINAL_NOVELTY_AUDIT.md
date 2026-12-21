# Novelty audit

State of 21 December 2026, branch `codex/jgcd-publication`; the two closed papers were read on
22 December 2026. This record replaces the open points of
LITERATURE_AND_NOVELTY_AUDIT.md, whose matrix stays valid where nothing is said here. "Not
found" is not a proof that something does not exist.

## What was read, and what was not

| Source | Read | Result |
| --- | --- | --- |
| Gustafson and Scheeres, JGCD 2009, 10.2514/1.38570 | Read in full on 22 December 2026, from a copy the user obtained | Same method as the ACC version of 2008 and chapter 2 of Gustafson's thesis, read earlier. See below |
| Renault and Scheeres, JGCD 2003, 10.2514/2.5110, and the conference version, AIAA 2002-4725 | Both read in full on 22 December 2026 | Mean velocity change of three families of rules; no bound over all rules. See below |
| Howell and Pernicka, JGCD 1993, 10.2514/3.11440 | Read in full on 22 December 2026 | Target points with a weighted quadratic cost, simulated with random errors; no bound |
| Christensen, Thomsen and Trottner, 10.1137/23M1618570, arXiv 2311.06639 | Read in full in the source of arXiv | See the disc below |
| Calvia, Cannerozzi and Ferrari, arXiv 2510.11158 | Searched in full | The controlled state is one-dimensional. The authors call the truly multidimensional case open |
| Brown, Smith and Sun 2010 | Skimmed in full, section 2 read | Bounds by duality with penalties, finite horizon |
| Wang and Boyd 2009 | First pages | Lower bounds for the long-run mean cost by a quadratic value function |
| Haugh and Lim 2012; Kuhn, Wiesemann and Georghiou 2011; Pennanen and Perkkiö, arXiv 2205.02045 | Abstracts | Duality for linear-quadratic control; primal and dual decision rules; the general dual of convex stochastic optimization |
| Bismut 1973; Rockafellar and Wets 1976; Rogers 2007 | **Not read** | Known as the sources of convex duality in stochastic control |
| Ramponi, Chatterjee, Milias-Argeitis, Hokayem and Lygeros, arXiv 0907.1436 | Abstract | Bounded controls keep the variance of a marginally stable system bounded |
| Shrivastava and Oguri, arXiv 2610.12906 | Searched in full | Robust periodic feedback on a halo orbit with errors of execution; a quadratic cost, bounded from above; no floor over rules |

### Gustafson and Scheeres 2009

The deviation follows `x' = A(t) x + B u` with a Gaussian estimate and without process noise: all
uncertainty is taken to be the error of the state estimate (p. 878). The control minimises
`(1/2) ∫ u'u` over an interval, and the length of the interval is chosen for the least mean energy
per time (eq. 1). The velocity change enters through the Cauchy-Schwarz inequality only, as an
upper bound of their own rule (eqs. 25 to 28). On halo orbit A of the Sun-Earth Hill problem a Monte
Carlo run gives 73.2 % of that bound (p. 887). New against the ACC version: for a fixed determinant
of the covariance there is a best split between position and velocity error. Halo orbits appear
as a numerical example. A lower bound over all controllers, a deferral of corrections and a rule
with a threshold do not appear.

### Renault and Scheeres 2003, and the conference version of 2002

The problem is a libration point of the Hill problem and of the restricted problem, linear and
constant in time. The state estimate has a Gaussian error; errors of execution are left out (p. 758).
Three families of rules are compared: two corrections that return to the point at a fixed spacing,
targeting of the stable manifold, and a discrete linear quadratic regulator. For each family the
mean `|ΔV|` is given in closed form by a complete elliptic integral (appendix, eq. A19), and the
spacing is chosen for the least mean per time. For the regulator the mean is bounded from above by
`sqrt(tr(K P K'))` (p. 764). In every family the best spacing lies near the growth time `1/λ`, and
the regulator is the cheapest. For the Earth-Moon points with 10 km and 1 cm/s of error the cost is
about 3 m/s per month (p. 758). Halo orbits are left to later work (p. 768). A lower bound over all
rules, a deferral of corrections and a rule with a threshold do not appear. The conference version
has the same content.

### Howell and Pernicka 1993

Corrections at the times of tracking minimise a weighted quadratic cost of the velocity change and
of the deviations at two future target points (eq. 3). The weights and the target times are tuned
by simulation of Sun-Earth L1 halo and Lissajous orbits with Gaussian errors of injection, tracking
and execution. The paper reports simulated costs and states no bound.

### The disc of ADR-0610 and Christensen, Thomsen and Trottner

They give the long-run cost of reflection in a bounded domain `D` for a drift `-∇V`:
`J(D) = [∫_D f e^(-V) + κ ∫_∂D e^(-V)] / ∫_D e^(-V)`. Nothing excludes `f = 0` and an outward drift.
With `V = -|x|²/2` in the plane and a disc of radius `R` this is

    J = R / (1 - e^(-R²)),   least at e^(R²) = 1 + 2 R²,   R = 1.120906,   J = 1.566974,

which is the formula of ADR-0610 without rotation. Their ball example treats Brownian motion with the
running cost `|x|` only. So the value of the disc is **a special case of their formula**. Not
contained there: a rotation of the drift, which is no gradient, and the statement that no
other adapted rule is cheaper.

## Classification

| Result | Class | Reason |
| --- | --- | --- |
| Least fuel `2 b D(b) = 1`, `b = 0.924`, constant coefficients | New derivation of a known result | Follows by substitution from known formulas for one-dimensional singular control with a mean cost (Alvarez). The case without a running cost lies outside their stated assumptions |
| The floor for the whole period and all adapted rules, for an unstable orbit | Novel aerospace application | The dual programme is known. No source with this bound for station keeping was found, also not in the two closed papers read on 22 December 2026 |
| The same floor in discrete time, with the whole proof in Lean (`floor`, `ceiling`) | Novel aerospace application | The argument is standard verification. New are the reduction to corrections after fixes and the formal proof |
| End-to-end verified bounds for one halo orbit | Novel aerospace application | The parts (interval Newton, enclosed flows, ball arithmetic) are known. No verified bound of station-keeping fuel was found |
| Deferral: only the best later response counts | Potentially novel mathematical theorem, small | Not found. A specialist would derive it quickly; present it as a lemma |
| Smallest impulse: equal Dawson values at trigger and target | Potentially novel mathematical theorem | Trigger and target under a *fixed cost* are known (Helmes, Stockbridge and Zhu). The version with a smallest size was not found |
| Fixed cost, constant coefficients | New derivation of a known result | As above, for a linear unstable drift |
| Periodic impulse control with given chances | Novel aerospace application | A quasi-variational inequality in discrete time is a standard tool |
| Fuel against accuracy in one coordinate | New derivation of a known result | Singular control with a quadratic running cost |
| Disc for a growing spiral, value | Confirmed equivalent to existing theory for `ω = 0` | See above |
| Disc for a growing spiral, floor over all rules and `ω ≠ 0` | Novelty unresolved | Not covered by the source; other sources unread |
| Dual floor for all six coordinates, `E|u| + α E|r|²` | Novel aerospace application | Weak duality is known in general form (Bismut; Rockafellar and Wets; Pennanen and Perkkiö). The feasible family for a fuel cost with a long-run mean and its training were not found |
| Part of a correction across the growing mode | Novel aerospace application | Elementary inequality; the use was not found |
| Bounded mean size of the neutral coordinates | New derivation of a known result | Compare Ramponi et al.; here the corrections are a share of the fuel of another coordinate |

No result is called a discovery. The label "potentially novel" stands until a specialist has looked
and the sources of the dual and of ergodic singular control have been read.

## Gate A, literature part

**Partially passed.** The central question, a bound over all controllers for station keeping, was
not found in anything read. The two papers in which it was most likely to be found, Renault and
Scheeres 2003 and Gustafson and Scheeres 2009, were read on 22 December 2026 and do not contain it.
The gate stays partially passed because the mathematical sources named above are unread.

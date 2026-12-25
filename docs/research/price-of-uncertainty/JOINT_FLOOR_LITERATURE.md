# Has the joint floor of tracking and fuel been published?

State of 25 December 2026. Read before any claim that the result is new.

**Claim.** An error grows as `dx = l x dt + c du` and is seen only through observations with a
chosen information rate. Then every causal rule for tracking and burning that keeps the ship has
`fuel * sqrt(information) >= 1.5526 l^1.5 / c`. Fuel is the total of `|du|` per time, information the
mean reciprocal variance per time. Without process noise; see the section "Joint floor" in
[README.md](README.md).

**Answer so far.** This bound was not found, nor any other lower bound on fuel and information
together for a growing error. The parts are known one by one. The works named as the main risks in the
first version of this note have since been read and do not contain it either. That something was not
found does not prove that it does not exist.

## Works read

"Full" means the whole text including the appendix. Most were read by reading agents, and the model and
cost of each were then compared with the text itself. The first seven were read in their open version,
which can differ from the printed one, the others in the printed one (Tanaka et al. in the accepted
manuscript). The supplement of Abel, Eberly and Panageas with the proofs was not read.

| Work | Read | Growing error | Cost of control | Cost of observing | What it proves |
| --- | --- | --- | --- | --- | --- |
| REF-KNOCHENHAUER-MERKEL-ZHANG-2024 | Full | No; the drift does not depend on the state | Quadratic, discounted | Strictly convex in the rate | The problem reduces to a deterministic one for the variance; best rule for the rate |
| REF-ALVAREZ-LIPPI-PACIELLO-2011 | Full (draft of May 2010) | No; random walk with drift | Fixed amount per change, and a quadratic loss | Fixed amount per exact observation | Best time to the next review as a function of the state; how the two frequencies depend on the two costs |
| REF-WU-ARAPOSTATHIS-2005 | Full | Allowed, discrete time | Quadratic | Fixed amount per query, by sensor | Observing and control separate; for a scalar state the best query is a threshold on the variance |
| REF-LE-NY-FERON-DAHLEH-2011 | Full (preprint of 2008) | Allowed | None | Amount per time of observing | Lower bound for estimation error plus observing, reached by fast switching; closed form for scalar states |
| REF-PACELLI-THEODOROU-2026 | Full | Not excluded | Any non-negative cost | Budget of mutual information | Lower bound on the cost for every causal rule |
| REF-LI-LIU-XIONG-2026 | Full | Yes, discrete time | None | None; the needed rate is the result | At least `log2` of the growth in bits per step is needed to keep the state bounded |
| REF-FEDERICO-FERRARI-RODOSTHENOUS-2023 | Full | No; constant unknown drift | Total variation, and a holding cost that must grow | None | Best rule reflects at two moving edges |
| REF-ABEL-EBERLY-PANAGEAS-2013 | Main text | No; a portfolio with random returns | Proportional to the transfer, and a fixed part | Loss of utility per exact observation | With a small fixed part the times between observations become constant; no bound, optimum only by its form and numbers |
| REF-TANAKA-MOHAJERIN-ESFAHANI-MITTER-2018 | Full | Allowed, discrete time | Quadratic, bounded by a number | Rate of directed information, to be least | Least information over every causal policy for a given quadratic cost, by a semidefinite programme; without a limit on the cost it is the sum of `log` of the growth factors |
| REF-WU-ARAPOSTATHIS-2008 | Full | Allowed, discrete time | Quadratic | Amount per query, by sensor | As the version of 2005, with full proofs; the long-run optimum is a bound for every admissible policy |
| REF-ATHANS-1972 | Full | Not excluded, not treated | None | Amount per time, one sensor at a time | Best switching between sensors for one prediction, computed in advance |
| REF-COOPER-NAHI-1971 | Full | Allowed, discrete time; one example | Quadratic | Fixed amount per observation | Dynamic programme for an approximate cost over a finite time |
| REF-MEIER-PESCHON-DRESSLER-1967 | Full | Allowed, discrete time; one example | Quadratic | Any cost of the measurement setting | For quadratic costs the plan of the measurements is fixed in advance and separate from the control |
| REF-KUSHNER-1964 | Full | Treated, discrete time | Quadratic | Fixed number of observations | Best times of the observations, fixed in advance |

## What is known and what is not

1. *Choosing how much to observe.* Known since the 1960s and 1970s. The variance follows a
   deterministic equation, and this is also the first step of our argument.
2. *Observing and a cost of control together.* Known for quadratic costs, where the two problems
   separate (Meier, Peschon and Dressler 1967; Wu and Arapostathis 2008). With a cost of `|du|` they do not separate in this way: how large the best burn is depends
   on the variance.
3. *Paying for observing and for acting.* Known in economics, with fixed costs and an error that does
   not grow. There the two frequencies also depend on each other. Nearest in spirit, other problem.
4. *A bound for every rule with a budget of information.* Tanaka, Mohajerin Esfahani and Mitter solve the
   quadratic counterpart of our question: the least information for a given quadratic cost, over every
   causal policy, also for a growing error. This is the **nearest work** and should be cited first. What
   differs is the cost of the control (`|du|` instead of a square), the measure of information (mean
   reciprocal variance instead of bits) and the closed form. Pacelli and Theodorou have one. With fuel as
   the only cost it says nothing: without a cost of the state, using no fuel is the best open-loop
   plan, and their bound is then at most zero (our reading of their Eq. (4)).
5. *Information needed by a growing error.* Known in bits. It does not say how much fuel is used.
6. *Total variation with unknown quantities.* Known, but the observations are free.

What we did not find is the combination: a growing error, a cost of `|du|`, a price for observing, and
a number that no rule can go below.

## Risks

- Works that cite Tanaka et al. or Abel et al. were not searched. A version of the first with a linear
  cost of control would be the most dangerous find.
- The search was made in English, with a general search engine and the bibliographies above. No
  citation index was searched forward.

## Wording that the search supports

"We are not aware of a lower bound on fuel and tracking information together for an unstable mode. For
quadratic costs the trade-off between control and information is known (Tanaka et al. 2018)."
Not supported: "the first", "no such result exists".

## A by-product for the first paper

Bather and Chernoff [REF-BATHER-CHERNOFF-1967] was read in full as well. Their edge for a ship on its way to a target tends
to one standard deviation of the noise still to come, and the edge of this folder is 1.307 of them. Both
are the peak of `a F((l+1)/2, 3/2, -a^2/2)`, their equation (8.2), with `l = 2` when the price of a
correction grows as one over the time left, and `l = 1`, the Dawson function, when it grows exponentially
(checked numerically: 1.000000 and 1.306930). So a threshold in units of the uncertainty is **known**.

# Literature and novelty

State of 21 December 2026. "Full" means that the relevant chapter or the whole paper was read,
"part" that sections were read, "abstract" that nothing else was open. What was not found is not
taken as proof that it does not exist. Gate 1 therefore stays at "partially passed" for novelty.

## Novelty matrix

| Reference | Problem | Dynamics | Objective | Admissible policies | Proven result | Relationship to this work | Remaining novelty |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Farquhar 1968, ch. 4 (full) | Holding a libration point | Linear, constant | Mean square of the control | Linear feedback | Optimal linear gains | Same instability, other cost | Floor for the velocity change over all rules |
| Breakwell 1973 (full) | Holding a halo orbit | Linear, periodic | Mean square of the control, with a weight | Linear feedback with a Kalman filter | Spectral factorisation | Same | Same |
| Breakwell, Kamel and Ratner 1974 (full) | Same | Same | Position deviation and control acceleration, quadratic | Periodic gains and a periodic bias, with a filter | Average acceleration and settling time | Same | Floor |
| Gustafson and Scheeres, ACC 2008 (full); Gustafson 2010, ch. 2 (full) | Time between updates | Linear, unstable; halo as an example | Mean of the integral of `u²` per time | Continuous linear feedback, one update per interval | Best interval near the growth time; an upper bound of the velocity change by Cauchy-Schwarz | Closest question. Their bound is from above, for their rule | Floor over all rules, periodic coefficients, band |
| Gustafson and Scheeres, JGCD 2009 (full) | Same | Same | Same | Same | Same; also a best split of position and velocity error | Same as the two works above | Floor over all rules |
| Renault and Scheeres, 2002 (full) | Placing of statistical corrections | Unstable, constant | Velocity change per time | Impulses at fixed intervals | Numerical best interval near the growth time | Same cost, one family of rules | Floor over all rules; 1.52 as the price of a schedule |
| Renault and Scheeres, JGCD 2003 (full) | Same, later version | Hill and restricted problem at L1 and L2 | Mean velocity change per time, in closed form | Return to the point, stable manifold, linear quadratic regulator | Best spacing near `1/λ`; the regulator is the cheapest; an upper bound for it | Same cost, three families of rules; contains no earlier floor | Floor over all rules; periodic orbits |
| Scheeres 2003, book chapter (full) | Navigation near unstable orbits | Linear; one unstable degree of freedom worked out | Mean velocity change per time | Return to the path; removal of the growing part every `T` | Best interval `T = 1/λ` without process noise; an upper bound of a correction's mean | Source of the rule of thumb | Floor over all rules |
| Simo et al. 1987 (full) | Halo station keeping | Floquet modes | Size of the correction | Removal of the unstable mode above a threshold | Gain functions along the orbit; corrections should not wait where growth over gain increases | Same coordinate, response, band and deterministic deferral | Floor; the stochastic deferral |
| Howell and Pernicka 1993 (full) | Target points | Sun-Earth L1 halo and Lissajous | Weighted sum of squares | One correction to two targets | Simulated costs with random errors | Baseline | - |
| Farres et al. 2022 (part) | Direction and size along the orbit | Halo | Size of one correction | Single corrections | Geometry of the response | Same `c(t)` | Random problem over time |
| Elobaid et al. 2022 (full) | Predictive control | Elliptic problem with radiation pressure | Quadratic | Sampled control | Feasible tracking | Baseline type | Floor |
| Vega, Manchester and Lo 2024 (full) | Corrections in a convex programme | Three-body problem | Sum of absolute components | Impulses, two solutions per revolution | Global optimum of each convex programme, not of the policy | Closest cost in new work | A bound of the policy; navigation errors |
| Alvarez 2018 (part) | Singular control, mean cost | One-dimensional, constant in time | Running cost and proportional cost | All adapted | Best barriers | Gives `2 b D(b) = 1` as the best symmetric barrier | Zero running cost is excluded there |
| Kurtz and Stockbridge 2017 (part) | Singular control as a linear programme | Constant in time | Mean cost, with limits | All adapted | Equivalence to the programme | The certificate is a dual solution | Periodic time, exact check |
| Helmes, Stockbridge and Zhu 2018, 2026 (part) | Fixed and proportional cost | One-dimensional, constant in time | Mean cost with a running cost | Impulses | Best trigger and target | Same method as Theorem 7 | Closed form for the unstable linear drift; smallest impulse |
| Liang and Zervos 2020 (part) | Singular control, mean cost | One-dimensional | Running reward | All adapted | Best barriers | Method | - |
| Christensen, Thomsen and Trottner 2023 (part) | Reflection in several dimensions | Reversible | Running cost | Reflection | Best domain; a ball in an example | The spiral of ADR-0610 is of this kind | The ball formula there could not be read and may contain ours |
| Lempa and Saarinen 2019 (abstract) | Singular control at random times | One-dimensional, constant in time | Running reward | Corrections at Poisson times | Best rule pushes to a threshold | Close to the regular chances of OPERATIONAL_CONTROL_THEORY.md | Regular times, unstable drift; should be read for the form of the best rule |
| Berntorp, Di Cairano and Weiss 2025; Elango and Weiss 2026; Nunes, Bras and Batista 2026 (part) | Navigation and corrections on halo and near-rectilinear orbits | Three-body and ephemeris models | Velocity change of given rules | One method each | Simulated results | Realistic error levels, orbits still missing here | Floor |
| Weerasinghe 2007, Jack and Zervos 2006, Menaldi, Robin and Taksar 1992, Menaldi and Robin 2013, Karatzas 1983, Taksar 1985 (settings and assumptions) | Ergodic singular and impulse control | Stable drift (Weerasinghe; Menaldi, Robin and Taksar; Menaldi and Robin), Brownian motion (Karatzas; Taksar), general drift with a growing running cost (Jack and Zervos) | Running cost and proportional cost | All adapted | Optimal bands, Abelian limits | Method; the unstable drift without running cost is excluded | Weerasinghe 2002 unread |

Open copies of recent works: Elobaid [arXiv 2202.10755](https://arxiv.org/abs/2202.10755), Vega
[2405.20458](https://arxiv.org/abs/2405.20458), Alvarez [1803.03464](https://arxiv.org/abs/1803.03464),
Kurtz and Stockbridge [1707.09209](https://arxiv.org/abs/1707.09209), Helmes, Stockbridge and Zhu
[1702.01041](https://arxiv.org/abs/1702.01041) and [2601.09646](https://arxiv.org/abs/2601.09646), Liang and
Zervos [2008.05576](https://arxiv.org/abs/2008.05576), Christensen, Thomsen and Trottner
[2311.06639](https://arxiv.org/abs/2311.06639), Lempa and Saarinen
[1909.05047](https://arxiv.org/abs/1909.05047), Berntorp [2512.01182](https://arxiv.org/abs/2512.01182), Elango
[2603.09183](https://arxiv.org/abs/2603.09183), Nunes [2604.15028](https://arxiv.org/abs/2604.15028). Breakwell
1973 is NTRS 19740009424. The entries used by the program are in `docs/references.md`.

## The six questions

1. *An earlier lower bound over all controllers for station keeping?* Not found in any source
   read, also not in Renault and Scheeres 2003 and Gustafson and Scheeres 2009 (read on
   22 December 2026). Both bound their own rules from above only.
2. *Deferral of corrections elsewhere?* Yes, in deterministic form: Simó et al. 1987 compare
   the growth with the gain and conclude that corrections should not wait on the orbits studied.
   Not found for the stochastic problem over all rules, nor in singular or impulse control.
3. *Does the envelope follow from known theory?* Partly. Given the dual programme the envelope is
   the usual transform by the best later time, and a specialist would find it at once. The
   equality of the two problems, and its failure under limits of the deviation, is short to
   prove. It should be presented as a lemma.
4. *Is the front of fuel against accuracy new?* It is a Lagrange form of singular control with
   the running cost `A x²`. The formula was not found; the method is known.
5. *Is the spiral a special case of radial control?* The value of the disc without rotation is: it
   follows from the formula of Christensen, Thomsen and Trottner (FINAL_NOVELTY_AUDIT.md). The
   floor over all rules and the rotation are not covered there.
6. *Difference to Gustafson and Scheeres?* They minimise a quadratic energy in a class of
   linear feedbacks with updates at fixed intervals. Here it is the velocity change over all
   adapted rules. The rule of thumb, one correction per growth time (Scheeres 2003, eq. 115),
   costs 1.54 times the floor here and the best schedule 1.52 times; see FINAL_NOVELTY_AUDIT.md
   for the computation and the difference between process noise and an error of estimate.

## What may be claimed

- With confidence: the exact check of certificates for the periodic problem and its numbers.
- With the label "potentially novel; literature verification incomplete": the floor for
  periodic orbits, the smallest-impulse window, the part of a correction that is free for the
  growing mode.
- As an extension, citing Simó et al. 1987: the deferral lemma with its limits.
- Not as new: singular control with a mean cost, linear programmes for it, trigger and target
  under a fixed cost, Floquet coordinates.

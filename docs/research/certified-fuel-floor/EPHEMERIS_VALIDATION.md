# One halo orbit in an ephemeris model

Program `benchmarks/station_keeping_ephemeris.py`, record
`benchmarks/results/station_keeping_ephemeris.json`. Ephemeris: DE440s of JPL, constants from
`gm_de440.tpc`. Start on 1 January 2026, 400 days (27 revolutions).

## Three different things

| Number | Value, m/s per year | What it is |
| --- | --- | --- |
| Proved bound, restricted three-body problem | 0.7469 to 0.7493, hourly corrections | Theorem for the model, checked by ball arithmetic. **Not a statement about this chapter's model** |
| Least fuel of the linear problem along the ephemeris trajectory, growing mode | 0.742 hourly; 0.851 daily; 0.852 daily, 1 mm/s; 1.104 daily, 10 mm/s | Dynamic programme with coefficients that do not repeat. Local and linear, ordinary floating point, no proof |
| Fuel flown in the full equations | 1.006 ± 0.011 at 3.4 km RMS, least fuel of four settings | Empirical, 100 ships, one trajectory |

The first two agree within 1 % (0.747 and 0.742) although the trajectory is no periodic orbit. So for this halo
orbit the periodic approximation gives the right size of the fuel. This is an observation and no
theorem. The same computation from five starts, 0, 97, 194, 1461 and 3000 days after 1 January 2026, gave 0.7414 to 0.7429
hourly and 0.8517 to 0.8539 daily with 1 mm/s (`station_keeping_ephemeris_epochs.json`).

## Model

- Moon-centred equations with point masses of the Moon, the Earth, the Sun and Jupiter.
- Oblateness of the Moon, `J2 = 2.0321e-4`, with a fixed pole. Higher terms of its gravity
  field are left out: at 50,000 km and more the `J2` term itself is below 1e-6 of the attraction of the Moon.
- Pressure of sunlight on a sphere, 0.01 m²/kg, reflectivity 1.3, no shadows.
- Classical Runge-Kutta method with 20 minutes per step, positions of the bodies from cubic
  splines through half-hourly values.

**Reference.** The halo orbit of the restricted problem, put into the true and breathing frame of the
Earth and the Moon, is the first guess. Multiple shooting with one node per day closes the gaps with
the least change of all nodes: 526 km, 225 km, 7.4 km, 46 m, 0.1 mm, 7e-11 km after five corrections. The largest
distance from the guess is 7161 km. The trajectory belongs to the model in which the ships fly. The difference
between the two models is therefore **not** treated as noise.

**Errors.** Navigation every hour, 1 km and 1 cm/s per axis; random acceleration of 1e-7 m/s², new every hour;
engine: 0.33 mm/s, 0.5 % and 0.17° (one standard deviation); smallest impulse 1 mm/s; one chance per 24 h.
Error of the model: the reflectivity of each ship is wrong by 10 % (one standard deviation), a constant
bias that the filter does not know. The first and the last 30 days are not counted.

## Flights

| Rule | Setting | Fuel, m/s per year | P95 | RMS, km | Corrections per year | Lost |
| --- | --- | --- | --- | --- | --- | --- |
| Periodic impulse rule with a part across | share 0.4 | 1.006 ± 0.011 | 1.17 | 3.4 | 232 | 0 of 100 |
| Same | share 0.8 | 1.172 ± 0.013 | 1.36 | 1.9 | 232 | 0 of 100 |
| Linear quadratic | weight 1e4 | 1.094 ± 0.011 | 1.29 | 2.3 | 317 | 0 of 100 |
| Linear quadratic | weight 1e6 | 1.023 ± 0.012 | 1.22 | 7.0 | 290 | 0 of 100 |

± is one standard error. Lost means farther than 5000 km from the reference. No loss in 100 flights
bounds the probability of a loss in 340 counted days by 3.0 % (one-sided, 95 %).

The impulse rule at 0.4 is twice as accurate as the regulator at 1e6. Its fuel is lower by 0.017, about one standard error of the
difference if the two were independent. The record has no paired differences, so that the fuel is lower is not shown. Between the
settings 0.8 and 1e4 neither is better in both numbers. All results were flown with the same random numbers. The shares and weights
come from the linear study; the four settings were flown and all are listed, which is a choice among four.

## Refinement

| Steps per hour | Error of the position after a day |
| --- | --- |
| 1 | 9.1 mm |
| 3 (used) | 0.11 mm |
| 6 | 0.007 mm |

## What was not done

- One orbit. The flights use one epoch; only the linear number was computed for five.
- No shadows, no attitude, no momentum unloading, no manoeuvre that fails, no outage of tracking.
- The filter knows the transition matrices of the reference and is linear.
- 100 ships are few for the tail: the P95 is uncertain by several per cent and no P99 is given.
- No near-rectilinear orbit. There the linear theory is known to fail with the full navigation errors
  (ADR-0609), so this orbit would be the harder and more useful test.

# ADR-0670: Regions that a controller can keep

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0657, ADR-0619

## Context

`verify_safety` answers for given starts and a finite time, `largest_invariant_region` for linear systems, and `find_barrier` for polynomials and starts that were chosen before.
The question of a designer is often the other way round: from which states can a controller with limited inputs still keep the limits, and which states are lost? For
nonlinear systems this set is known in closed form only in simple cases. The usual way, a differential equation on a grid, gives an approximation without a statement about its error.
ADR-0657 named this gap, and the comparison of the ways to prove safety showed it again.

## Decision

1. `safe_region` divides the box of all states within the limits into cells and gives every cell one of the answers safe, lost or undecided. The first two are proofs, with all
   rounding errors inside.
2. **Safe means kept by a real controller**: it chooses among the given inputs every `period` and may hold one for several periods. The limits are kept also between two decisions,
   for all unknown forces of given sizes, for ever.
3. **Lost means lost for every controller**, however fast it switches between the inputs or mixes them, if the forces act in the worst way. The set of all mixtures is
   bounded by the convex hull of the rates of change. So a lost state stays lost for a faster controller.
4. The motion of a cell is not integrated for each cell. The verified flow of ADR-0619 gives polynomials of the start for a large part of the box, and a cell needs a few products.
   The parts are made smaller only where cells without an answer need it.
5. Unknown forces and mixtures of inputs are bounded for each state on its own, by a linear system that dominates the difference of two solutions. A bound in one common norm would
   move the position as much as the speed.
6. The grid is refined by halving. An answer for a cell holds for its parts, so only the cells near the border are looked at again.
7. `SafeRegion.allowed` returns the inputs that are proved to lead to safe states. With it any other controller can be guarded.
8. `arrival_times` answers a second question with the same boxes: the least time to a target, with a lower bound for all controllers and an upper bound whose inputs are returned.
9. States that wrap, regions to keep out of, systems without inputs and inputs that are names instead of numbers are covered. State changes at an instant are not.

## Measurements

- 120 random problems from six systems with a known answer, 20 each, two of the systems with unknown forces in half of the cases, one with three states: 349,000 cells with an
  answer, none of them wrong at its corners or in the middle. 1,200 closed loops of 40 decisions with random allowed inputs and random forces, integrated by another program: no limit was
  passed by more than `1e-9` of its range.
- Share of undecided cells with 512 cells per state: cart 1.4 %, car beside a wall 1.5 %, pendulum at the top with pushes 1.4 %, stock with interest 2.4 %, a basin with one state
  0.8 %. With three states and 64 cells 7.5 %. The targets were 5 % and 20 %.
- Pole with a weak motor and gusts: the undecided share halves with the width of the cells, from 31 % with 32 cells to 1.9 % with 512. The time grows from 2 to 74 seconds.
- Oscillator of Van der Pol without inputs, 256 cells: between 35.6 and 40.5 % of the box is the basin of its equilibrium, 28 seconds.
- Car in the plane with a disc to avoid, three states, 32 cells each: 74 % safe, 10 % lost, 19 seconds.
- A mixture of inputs is bounded by slopes in the input. With the difference of two enclosures the position of a car got five times the room, and 13.6 % in place of 16.1 % of the
  states were found to be lost (exact 18.2 %).
- Least times of a cart and of a boat in a current, 1,000 random states: both bounds hold in all cases, and the returned inputs were never slower than the upper bound. With 64 cells the gap is
  about half of the time, with 128 cells about 30 %.

## Consequences

- **The bounds of the least time are wide.** Every decision rounds to whole cells. For a sharp time use `solve_by_collocation`; the bounds say how much could be gained at most.
- The work grows with the number of cells near the border, so three states take minutes and four are hardly possible.
- A field whose solutions grow without bound within one period costs most of the time, because small parts are tried again and again.
- Limits that a state follows without any room, such as a store of fuel that a controller has to spend to stand still, give empty safe sets: a controller that acts at fixed times
  cannot hit such a state exactly.
- Not covered: jumps of the state, inputs with a continuous range in the safe direction (the given values are used), forces that depend on the state.

## Alternatives

- **An equation of Hamilton and Jacobi on a grid** gives a sharper picture for the same number of cells and no proof. Its solution jumps at the border of the set.
- **Barrier functions** are proved for all states at once but need polynomials and a region that is chosen before. For the oscillator of the comparison they found a disc, and the cells found the
  whole region.
- **Boxes for every cell from `verified_flow`** need about fifty times as long for each cell, 1.9 in place of 0.04 milliseconds.

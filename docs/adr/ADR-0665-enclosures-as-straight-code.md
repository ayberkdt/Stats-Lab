# ADR-0665: Enclosures as straight code

- Status: Accepted
- Date: 2026-12-25
- Builds on: ADR-0619

## Context

The number of parts of a set in space needs some ten thousand cells, and a cell took 0.3 to 1 millisecond. Only a small part of
this was arithmetic. The rest was spent on objects, on finding the method of an operand, and on functions such as `sin` whose end
points had been evaluated before. The first version of the campaign for ADR-0663 would have taken hours and left most sets undecided.

## Decision

1. `compiled_enclosure` turns a recorded program into one Python function on pairs of floats. It performs the operations of the
   interval class with the same rounding. The results must be equal bit by bit, and a test holds them to it.
2. The text of the function contains numbers of operations and names from a fixed list only. Constants are passed as objects.
3. The first eight calls run through the class, because the translation takes about as long as twenty evaluations.
4. The bounds of elementary functions at a double are remembered, 16384 per function.
5. Searches that evaluate one formula on many boxes use it: parts of sets, features of functions, effective properties, zeros of
   systems and proved minima. Their results do not change.
6. No compiled language and no NumPy. The accuracy of vectorized elementary functions is not documented well enough for a proof.

## Measurements

- Value and three slopes of a bent shell in space: 271 microseconds before, 43 after.
- Parts, tunnels and cavities of the same shell: 97 seconds before, 16 after, and 8 with a better choice of the side that is divided.
- Effective property of a smooth medium on 128 x 128 cells: 13.6 seconds before, 5.6 after.
- Proved minimum of a function with 760 local minima in two variables: 1.46 seconds before, 0.28 after. For easy functions with a few
  boxes there is no difference.

## Consequences

- One more place that has to follow the rounding rules of the interval class. The test with random formulas fails if they differ.
- Taylor models and affine forms are not translated. They spend their time in arithmetic on many coefficients.

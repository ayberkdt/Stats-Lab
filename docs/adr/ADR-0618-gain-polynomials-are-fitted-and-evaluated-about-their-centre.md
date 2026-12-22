# ADR-0618: Gain polynomials are fitted and evaluated about their centre

- Status: Accepted
- Date: 2026-12-22
- Closes: ADR-0501 item 45

## Context

`cubic_gain_fit` formed the columns `x`, `x^2`, `x^3` at the references. For
references near `2^10` with a spread of a few units these columns are almost
parallel, and the fit was refused as "not spanning the design". The design does
span it: a cubic of `x` is a cubic of `x - m`.

`quadratic_gain_fit` already centred its design. Its *prediction* used the
coefficients about zero, whose terms cancel. At references near `2^26` it was
wrong by 0.062, near `2^30` by 2.6, for readings of order one.

## Decision

1. The cubic design is built about the mid-range of each quantity, in columns
   that span the same model. For a cube without its square the column is
   `(x - m)^3 + 3 m (x - m)^2`, so no term is added that the caller did not
   state.
2. The coefficients about zero, which are the documented result, are computed
   from the centred ones in rational arithmetic and rounded once.
3. Prediction, slope and inverse prediction of both fits use the centred model.
   A fit whose coefficients were replaced by hand is evaluated with the new ones.
4. The default start of the inverse prediction is the linear inverse about the
   centre. About zero it can lie far outside the calibrated range.

## Consequences

- The rank check no longer depends on where the references lie. `min_pivot` has
  another value than before for references that are not centred at zero.
- Where a reading has several roots, the default start and with it the returned
  root can differ from before. The others are still in `alternatives`.
- The coefficients about zero remain large and cancel when a user evaluates them
  by hand. `predict` does not.

## Verification

- `tests/test_assurance_gain_fits_moved_references.py`: four choices of terms at
  six offsets up to `2^40` against least squares in rational arithmetic:
  coefficients, prediction, inverse prediction and its uncertainty.

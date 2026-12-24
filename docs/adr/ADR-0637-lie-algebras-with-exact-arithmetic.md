# ADR-0637: Lie algebras with exact arithmetic

- Status: Accepted
- Date: 2026-12-24
- Builds on: ADR-0621, ADR-0635

## Context

The library integrated equations on groups of matrices and had a bracket of vector fields,
but no Lie algebra as an object. Questions such as "which motions can these generators
produce", "is there a distance that does not depend on the frame" or "what is the leading
error of this splitting" had no answer inside the library. All of them are questions about
ranks or about coefficients of brackets.

With floating-point numbers a rank is a decision about a tolerance. A wrong decision
changes the answer from one structure to another without a warning.

## Decision

1. `LieAlgebra` keeps the structure constants as fractions and checks the identity of Jacobi
   when it is built. Floats are accepted with their exact binary value.
2. Subspaces are kept in reduced row echelon form. The form is unique, so equal subspaces have
   equal bases.
3. Series, center, radical, nilradical, Levi factor, derivations, invariant forms and invariant
   polynomials are computed with fractions only. No function of this group has a tolerance.
4. Roots need eigenvalues. The Cartan subalgebra is found and checked exactly; then the entries
   of the Cartan matrix must be within `1e-5` of integers, and the number of roots of the
   resulting system must fit the exact dimension. Otherwise the call raises an error.
5. Series of brackets are written in the basis of Lyndon words, where the coefficients are
   unique. They come from the logarithm in the algebra of words, with fractions, up to 14
   letters.
6. A truncated product comes with a bound of the rest. The bound uses the solution of a scalar
   differential equation as majorant; the constants are proved by a test with interval
   arithmetic. The result is called proved for vectors of fractions and bounded for floats.
   Where the majorant does not converge the call refuses.
7. Splitting methods are analysed with the same series: order and leading brackets.

Left out on purpose: names of real forms, representations beyond their dimensions, algebras of
infinite dimension, and coefficients in number fields other than the rational numbers.

## Measurements

- 21 algebras of dimension three and four from the classification of Mubarakzyanov and 33
  classical ones have the dimensions, types and signatures of the tables. The exceptional
  algebra `G2`, built from the cross product in seven dimensions, is recognized.
- The structure stays the same in 50 random changes of the basis in the tests.
- All coefficients up to ten letters agree exactly with logarithms of triangular matrices of
  size 11 in fractions; products of five factors with three letters as well.
- The series with ten letters takes 0.12 s, the one with twelve 0.7 s.
- `so(8)` with 28 dimensions is classified in 1.8 s.

## Consequences

- The cost of the exact algorithms grows quickly; some hundred dimensions are the practical
  limit.
- Structure constants that are irrational in every basis cannot be used.
- The bound of the series needs `m (|X| + |Y|) < 2.17`. For longer vectors the group operations
  of ADR-0638 are the right tool.

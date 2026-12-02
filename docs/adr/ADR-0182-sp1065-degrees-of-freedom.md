# ADR-0182: SP 1065 degrees of freedom of stability variances

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

ADR-0167 gives chi-square intervals of the modified, Hadamard and total
deviations with degrees of freedom matched to the first two moments of the
variance estimate. It states that these are not the NIST SP 1065 values,
because the handbook had not been read. The handbook has since been read from
its printed pages (Section 5.2.11 on pp. 23 to 24, Table 5 on p. 40, Tables 6
to 8 on p. 41, Table 9 on p. 42). Work package 10 asks for the printed
formulae as an additional option.

## Decision

1. **New module `measurement.allan_edf` (layer 5)**, standard library only:
   - `total_variance_edf`: `b (T / tau) - c` with Table 7 or the
     three-decimal coefficients of p. 24, and for white and flicker PM noise
     the overlapping Allan value of Table 5 plus 2 (p. 24) [EQ-MEAS-SIG-026];
   - `modified_total_variance_edf`: Table 8 [EQ-MEAS-SIG-027];
   - `sp1065_edf` and `Sp1065Edf`: a named dispatcher over `oavar`,
     `totvar`, `mtot` that records the rule and page that produced the value.
2. **The caller chooses.** `deviation_edf` and `deviation_interval` are
   unchanged; the SP 1065 value is passed through `edf=`, which the result
   labels `supplied`. Nothing is substituted silently.
3. **Only what the text states exactly.** `T / tau` is an input because the
   text says only "the length of the data record". A non-positive result is
   refused. `avar`, `mvar`, `tvar`, `hvar`, `theo1` and unknown noise types
   raise `ValueError`.
4. **Not implemented:** Greenhall's full algorithm (named on p. 38, plotted in
   Figures 17 to 19, steps not printed); the MVAR/TVAR rule of p. 41 that
   reuses it; the Hadamard limiting form `1/edf = (1/p)(a0 - a1/p)` with
   Table 6, because `p` is not defined and the small-`m` summation is not
   given; Theo1 (Table 9). Thomson's adaptive weighting is not implemented:
   neither the roadmap nor a source read here defines it.

## Consequences

- Intervals of the overlapping Allan, total and modified total deviations can
  use the handbook's degrees of freedom; the modified Allan, time and Hadamard
  deviations still use the moment-matched value or a caller-supplied one.
- The handbook prints no worked degrees-of-freedom value, so the tests check
  the formulae against their printed coefficients and the intervals against
  the known variance of the 1000-point suite.

## Verification evidence

`tests/test_measurement_allan_edf.py` (10 tests):

- Table 7, p. 24 text and Table 8 coefficients recomputed at relative 1e-12;
  white PM total variance equals the Table 5 formula plus 2.
- FX-10-SP1065-SUITES (1000-point set, `m = 10`, white FM, true deviation
  `sqrt(1/120) = 0.0912871`): total deviation 0.091347433 with 150 degrees of
  freedom has the 95 % interval [0.0820765, 0.102998]; overlapping deviation
  0.091599534 with 146.177 (Table 5, `N = 1001`) has [0.0821949, 0.103454];
  both contain the true value.
- White FM, `n = 60`, `m = 4`: moment-matched 19.1251 against Table 5 19.0753.

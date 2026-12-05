# ADR-0194: Greenhall-Riley degrees of freedom for stability variances

- Status: Accepted (experimental APIs)
- Date: 2026-12-02

## Context

ADR-0182 added the SP 1065 degrees of freedom of the overlapping Allan, total
and modified total variances and recorded that Greenhall's general algorithm
for the Allan, modified Allan, time and Hadamard variances is named there but
not printed. The algorithm is printed in full, with its coefficient tables,
in Greenhall and Riley, "Uncertainty of stability variances based on finite
differences" (35th PTTI Meeting, 2003, published 2004), Sections 2 to 4 and
the Appendix. NIST publication 1436 gives tabulated degrees of freedom of the
modified Allan and time variances from two other theoretical routes and from
simulation. Both texts were read for this decision; the paper's equations and
tables were confirmed on page images because the text extraction loses Greek
letters and fractions. Only these two sources were read: Greenhall (1991,
1997), Walter (1994) and the SP 1065 text beyond ADR-0182 were not.

## Decision

1. **New module `measurement.signal.greenhall_edf` (layer 5)**, standard library
   only, without edits to `measurement.allan_edf`:
   - `greenhall_sw`, `greenhall_sx`, `greenhall_sz`: Eqs. (7) to (9)
     [EQ-MEAS-SIG-040];
   - `greenhall_riley_edf(alpha, d, m, n_phase, modified=, overlapped=,
     version=, j_max=)` returning `GreenhallEdf` with `M`, `J` and the branch
     used: the simplified version (Eq. (13)) [EQ-MEAS-SIG-041] and the full
     version with Cases 1 to 3 and Tables 1 to 3 [EQ-MEAS-SIG-042] and the
     white-PM closed form of Case 4 [EQ-MEAS-SIG-043];
   - `stability_variance_edf(kind, ...)` for `d1var`, `avar`, `hvar`, `mvar`,
     `tvar`, `mhvar`; `tvar` has the degrees of freedom of `mvar` because
     `2 (E V)^2 / var V` does not change under a constant factor
     [EQ-MEAS-SIG-044].
   The main function is not named `greenhall_edf` so that the package
   attribute does not hide the submodule.
2. **Everything as printed.** `J_max = 100` is the paper's suggestion and a
   parameter. Table cells the paper leaves empty (`alpha + 2 d <= 1`) are
   refused. The caption of Table 3 reads "FLFM (alpha = 1)"; the table is
   used for flicker PM (`alpha = 1`), which Section 3.6.3 names and the
   asymptote `s_z(0) ~ b0 + b1 ln m` confirms numerically.
3. **The caller chooses the noise type**, as the paper requires (p. 279 of the
   proceedings, discussion); no identification step is added here.
4. **Not implemented:** total, modified total and Theo1 variances (the paper
   excludes them), trend removal and the older Greenhall (1991) recipes.
5. **Nothing is substituted silently.** The result is passed to
   `allan_confidence_interval` or `deviation_interval` through `edf=` by the
   caller, as for the SP 1065 values.

## Consequences

- The modified Allan, time, Hadamard and modified Hadamard deviations get
  degrees of freedom from a published algorithm, for both estimators.
- For noises other than white PM the values differ from NIST 1436 and from the
  SP 1065 Table 5 formulae at small averaging factors. The paper reports this
  (p. 274): it models the phase as the first difference of a power-law
  process, where earlier work used a pure power-law spectrum. These
  differences are documented, not removed.
- The table-limited forms are accurate to "a few percent" by the paper's
  statement; the test suite measures at most 2 % against the truncated sum.

## Verification evidence

`tests/test_measurement_greenhall_edf.py` (27 tests, 173 subtests, about 13 s):

- Greenhall and Riley p. 274 (overlapped Allan, white FM, `N = 1025`):
  800.813, 553.685, 170.016, 88.492, 44.442, 21.801, 9.830, 4.003, 1 for
  `m` = 1, 2, 8, 16, 32, 64, 128, 256, 512 against the printed 801, 554,
  170.0, 88.5, 44.4, 21.8, 9.83, 4.00, 1, all within half a unit of the last
  printed digit. For `m = 4` the algorithm gives 313.4749 and the paper
  prints 314, which is 0.525 away and is not reproduced; the test records
  this instead of widening the tolerance silently. Neither the finite
  `F = m` nor `F = inf` value (354.406) gives 314 and the summation limit
  does not change the value.
- NIST 1436 Table 4 (modified Allan, white PM), 45 rows `N` = 5 to 1025:
  within half a unit of the printed digits with `j_max = 1000` (the entry
  2.854 needs 1e-4 more: 2.8535); with the
  default 100 three rows come from the table or reduced-sum forms and differ
  by at most 3.2e-4 relative (7.4164 against 7.414 at `N = 513`, `m = 64`).
  Table 1 of that publication (white PM 526.4, 477.4, ..., 2.85) agrees as
  well.
- NIST 1436 Tables 1, 5 to 8, `N = 1025`, flicker PM, white, flicker and
  random-walk FM: within 1 % for `m >= 16`; at `m = 1` the paper's model
  gives 650.73, 800.81, 916.75, 780.60 against 589.9, 682.2, 829.4, 1023.
- Independent routes: white PM from the covariance matrix of the filtered
  phase samples for `d` = 1, 2, 3, `m` = 2, 3, 4, both strides, modified and
  unmodified (144 cases, relative 1e-9); nonoverlapped white-FM Allan variance
  `2 M^2 / (3 M - 1)` from the lag-1 correlation -1/2 (relative 1e-12);
  the sum to `d` of Case 4 equals `a0 - a1 / r` (1e-12).
- Table consistency: the 15 pairs of Table 1 and the nine pairs of Table 2
  with `alpha <= 0` equal `2 int_0^(d+1) s_z^2 dt / s_z^2(0)` and
  `2 int_0^(d+1) t s_z^2 dt / s_z^2(0)` to 5e-4; Table 3 equals the
  asymptote of `s_z(0, m, 1, d)` to 2e-4 at `m` = 100 to 10000; the full and
  truncated sums differ by at most 2 % at `m` = 64 and 200.
- Comparison with SP 1065 Table 5 (`allan_edf`): the printed old row of the
  paper agrees with the formula to 0.5 % for `m <= 32`; the new algorithm
  differs from it by 17.5 % at `m = 1` and by 22 to 29 % for flicker PM at
  `m` = 8 to 64.

# Changes in version 2 of the roadmap

Each change answers a finding from a review of version 1 against the repository at `d6513315fb02cd89e92cb7ba90927c6d9eb70625`.

| Area | Change | Reason |
|---|---|---|
| 00 | Slice 0 added before the full first campaign (renamed Slice 1) | The original first slice needed parts of nine work packages and had no small acceptance point |
| 00 | ADR-0146 to ADR-0165 reserved; topology ADR first | Parallel work earlier collided on ADR numbers |
| 00 | Rule against copying preparation wording into repository prose | Repository docs describe methods only |
| 00, 09, 15 | HDF5/NetCDF/Parquet adapters and DCC XML/signatures moved to P2 | Far from the statistical core; would delay P0 |
| 01 B0 | Actual layer map and the placement it forces | `stats.timeseries` and `engineering.aerospace` are layer 7, so a lower measurement package cannot reuse their Allan and CUSUM code; the shared observation protocol must sit at layer 2 or lower |
| 02 | Scale type and meaningfulness | Representational measurement theory was absent; scale type also selects agreement metrics |
| 03 F | Reporting and rounding; source status of the 2026 amendment and GUM-5 | Display rules were unspecified; GUM-5 could not be confirmed |
| 05 E | Detection and quantification capability (ISO 11843, Currie) | A calibration curve without detection capability is incomplete; only censored likelihoods existed |
| 06 E | Proficiency testing scores and consensus with dark uncertainty | Only E_n was mentioned; ISO 13528 and consensus estimators were missing |
| 06 F | Attribute agreement and reliability coefficients | 06 covered continuous systems only; kappa, alpha, omega and CCC were absent |
| 06 G | Generalizability theory | Links variance components to how many raters, repeats and occasions a procedure needs |
| 07 | Lenth pseudo standard error | Unreplicated factorial screening had no analysis method |
| 12, 14 | Names of existing design, propagation and decision code to extend | Prevent parallel reimplementation |
| 17 | Benchmarks M17-M20 | Cover the new sections |
| 19 | R04 confirmed in ISO catalogue; R09 GUM-5 marked unverified; R35-R52 added as metadata-only targets | Ledger honesty |

Mathematics in version 1 that was checked and left unchanged: the shared-reference covariance and its difference/mean variances, the second-order moments of `y = x^2`, the crossed gauge R&R expected-mean-square estimators, the Deming slope, the `2^(3-1)` alias set, the Gaussian Fisher information with parameter-dependent covariance, the scalar EIG, the linear inverse-prediction derivatives, the zero-order-hold first-order sensor, `Phi(-1)` and the joint coverage `0.95^2`.

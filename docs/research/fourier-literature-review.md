# Fourier and spectral computing: literature review

Status: 2026-12-08. This review precedes the general-length Fourier transform
package and the stages that build on it. It records, source by source, what
was read, what was only located, and what is known only at second hand, so
that no later text cites a statement that nobody checked.

## How to read the classes

Each source carries one of three classes.

- **Read.** The text of the source, or of the named part of it, was read for
  this review. Where the text was obtained as an extraction of a web page or
  of an HTML rendering and not from the typeset original, the entry says so;
  wording taken from an extraction is paraphrase, never a verbatim quotation.
- **Bibliographic.** The record (authors, title, venue, volume, pages, year,
  identifier) was confirmed on a publisher page or in an index record
  (Crossref, OpenAlex, arXiv listing). The text was **not** read. Nothing in
  this repository may attribute a specific statement, theorem number,
  constant or operation count to such a source.
- **Unverified.** The source is known only from a secondary mention (a
  bibliography on another page, a catalogue listing, a search result). The
  record itself may be wrong.

Consequences for the code and its documentation:

- The identities implemented in `uncertis.numerics.transforms` are stated in
  `docs/equation-registry.md` (`EQ-NUM-FFT-001` to `EQ-NUM-FFT-009`, and for
  the second stage `EQ-NUM-CONV-001` to `EQ-NUM-CONV-005`, `EQ-NUM-CORR-001`
  to `EQ-NUM-CORR-003`, `EQ-NUM-CIRC-001`, `EQ-NUM-CIRC-002`,
  `EQ-NUM-TOEP-001` and `EQ-NUM-TOEP-002`) in a
  form that can be checked by substitution, and the implementation is tested
  against the defining sum in exact integer arithmetic. The sources below are
  cited for attribution of the ideas. A citation of a *Bibliographic* source
  is a pointer to where the idea is published, not a claim that the
  implementation follows that text.
- No result of this work is claimed to be new. Where a later stage believes
  it has a new result, a dedicated search has to be added to this file first.

## 1. Fast Fourier transform algorithms

| Source | Record | Class | Use here |
| --- | --- | --- | --- |
| Cooley and Tukey, "An algorithm for the machine calculation of complex Fourier series" | Math. Comp. 19(90), 297–301, 1965, doi:10.1090/S0025-5718-1965-0178586-1 | Bibliographic | Attribution of the divide-and-combine transform for composite lengths. Whether the paper itself treats mixed radices, and its operation count, were not read. |
| Gentleman and Sande, "Fast Fourier transforms: for fun and profit" | AFIPS Fall Joint Computer Conference 1966, first page 563, doi:10.1145/1464291.1464352; volume and last page not confirmed | Bibliographic | Named as the usual source of the decimation-in-frequency form and of an early rounding-error comparison; neither was read. |
| Singleton, "An algorithm for computing the mixed radix fast Fourier transform" | IEEE Trans. Audio Electroacoust. 17(2), 93–103, 1969, doi:10.1109/TAU.1969.1162042 | Bibliographic | Attribution of the mixed-radix transform. |
| Temperton, "Self-sorting mixed-radix fast Fourier transforms" | J. Comput. Phys. 52(1), 1–23, 1983, doi:10.1016/0021-9991(83)90013-X | Bibliographic | Attribution of mixed-radix stage organisation. The implementation here uses a separate reordering pass and is not the self-sorting scheme. |
| Bluestein, "A linear filtering approach to the computation of discrete Fourier transform" | IEEE Trans. Audio Electroacoust. 18(4), 451–455, 1970, doi:10.1109/TAU.1970.1162132 | Bibliographic | Attribution of the transform of any length as a convolution with a chirp. The identity `k n = (k^2 + n^2 - (k - n)^2) / 2` used in `EQ-NUM-FFT-005` is elementary and is verified there by substitution; its form in the 1970 paper was not read. |
| Rabiner, Schafer and Rader, "The chirp z-transform algorithm" | IEEE Trans. Audio Electroacoust. 17(2), 86–92, 1969, doi:10.1109/TAU.1969.1162034 | Bibliographic | Attribution of the same construction on a general contour; relevant to a later zoom transform. |
| Rader, "Discrete Fourier transforms when the number of data samples is prime" | Proc. IEEE 56(6), 1107–1108, 1968, doi:10.1109/PROC.1968.6477 | Bibliographic | The prime-length alternative to the chirp transform. Not implemented; see section 9. |
| Frigo and Johnson, "The design and implementation of FFTW3" | Proc. IEEE 93(2), 216–231, 2005, doi:10.1109/JPROC.2004.840301 | Bibliographic | Attribution of planning: choosing among algorithms for a length before transforming. The text could not be obtained in readable form; nothing about FFTW's planner, its treatment of prime sizes or of real data is asserted here. |
| Johnson and Frigo, "A modified split-radix FFT with fewer arithmetic operations" | IEEE Trans. Signal Process. 55(1), 111–119, 2007, doi:10.1109/TSP.2006.882087 | Bibliographic | Background on operation counts; not used. |
| FFTW project, accuracy notes (`fftw.org/accuracy/comments.html`) | Project documentation | Read (page extraction) | States, for transforms of the Cooley–Tukey family, error growth of order `log N` in the worst case and `sqrt(log N)` on average, on the condition that the roots of unity are accurate. Used as the reason to compute roots individually and to test with a budget that grows with `log N`. |
| PocketFFT, C++ version, README (`github.com/mreineck/pocketfft`) | Software documentation, BSD 3-clause | Read (page extraction) | Describes a design derived from FFTPACK: Bluestein for large prime factors, dedicated passes for small radices, and roots of unity from angles reduced to `[0, pi/4]`. The same reduction is used here, for the same stated reason; no code was consulted. |
| NumPy, `numpy.fft` reference and 1.17.0 release notes | Software documentation | Read (page extraction) | The three normalisation modes `backward`, `ortho`, `forward`, adopted here with the same meaning; the 1.17 notes state the change of backend to pocketfft and the use of Bluestein for prime lengths. |
| Swarztrauber, "Vectorizing the FFTs", in *Parallel Computations* | Academic Press, 1982 | Unverified | Named in FFTPACK documentation as its description; title wording and pages not confirmed. |
| PocketFFT, C version | Software | Unverified | Could not be reached; its relation to the C++ version is not asserted. |

## 1a. Convolution and correlation by transforms

| Source | Record | Class | Use here |
| --- | --- | --- | --- |
| Stockham, "High-speed convolution and correlation" | Proceedings of the Spring Joint Computer Conference (AFIPS '66 Spring), first page 229, 1966, doi:10.1145/1464182.1464209; last page not confirmed | Bibliographic | Attribution of convolution and correlation by transforms and of convolving a long record in sections. The identities used are derived in `EQ-NUM-CONV-002` and `EQ-NUM-CONV-003` and checked against exact sums. |

## 2. Rounding error and summation

| Source | Record | Class | Use here |
| --- | --- | --- | --- |
| Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., chapter 24, "The fast Fourier transform and applications" | SIAM, 2002, pp. 451–457, doi:10.1137/1.9780898718027.ch24 | Bibliographic | The standard reference for a normwise error bound of the radix-2 transform. The chapter was not read: no theorem number or constant from it is quoted, and the test budgets of this package are stated as thresholds chosen here, not as consequences of a theorem. |
| Schatzman, "Accuracy of the discrete Fourier transform and the fast Fourier transform" | SIAM J. Sci. Comput. 17(5), 1150–1166, 1996, doi:10.1137/S1064827593247023 | Bibliographic (abstract in the index record read) | The abstract states that the accuracy of a fast transform depends on the accuracy of its roots of unity and that common recursions for them are unstable. This is the reason no recursion is used for the roots. The analysis itself was not read. |
| Tasche and Zeuner, "Improved roundoff error analysis for precomputed twiddle factors" | J. Comput. Anal. Appl. 4(1), 1–18, 2002, doi:10.1023/A:1012991330474 | Bibliographic | Background; not used. |
| Kahan, "Further remarks on reducing truncation errors" | Comm. ACM 8(1), 40, 1965, doi:10.1145/363707.363723 | Bibliographic | Background on compensated summation. |
| Neumaier, "Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen" | ZAMM 54(1), 39–51, 1974, doi:10.1002/zamm.19740540106 | Bibliographic | Background on compensated summation. |
| Ogita, Rump and Oishi, "Accurate sum and dot product" | SIAM J. Sci. Comput. 26(6), 1955–1988, 2005, doi:10.1137/030601818 | Bibliographic | Background; a compensated dot product is a possible later refinement of the direct reference. |

The direct reference transform sums with `math.fsum`. Its documentation
(`REF-PYTHON-MATH`, read for this review) promises an accurate sum that
avoids loss of precision by tracking intermediate partial sums, under
IEEE-754 arithmetic with round-half-even, and notes that a build whose C
library adds in extended precision may be off in the last bit. It does not
use the words "correctly rounded", and neither does this library. No
compensated-summation paper is relied on.

## 3. Lower bounds and transforms below `N log N`

| Source | Record | Class | Use here |
| --- | --- | --- | --- |
| "The logarithmic exponent of finite Fourier transforms" | Preprint dated 24 November 2026 in the public repository `openai/math`; no arXiv listing was found | Read: README and abstract only (page extraction). The theorems and proofs were not read; the accompanying Lean development was not checked. | The summary claims that the least number of two-input linear gates computing the Fourier transform of a finite abelian group of order `N` is `N (log N)^(1/2 + o(1))`, over a field containing the needed roots of unity in which `N` is invertible. See the note below. |
| Morgenstern, "Note on a lower bound on the linear complexity of the fast Fourier transform" | J. ACM 20(2), 305–306, 1973, doi:10.1145/321752.321761 | Bibliographic | Background. |
| Papadimitriou, "Optimality of the fast Fourier transform" | J. ACM 26(1), 95–102, 1979, doi:10.1145/322108.322118 | Bibliographic | Background. |
| Ailon, "A lower bound for Fourier transform computation in a linear model over 2x2 unitary gates using matrix entropy" | arXiv:1305.4745, 2013; journal venue not confirmed | Bibliographic (abstract read) | Background. |
| Alman and Rao, "Faster Walsh–Hadamard and discrete Fourier transforms from matrix non-rigidity" | arXiv:2211.06459, 2022, revised 2023; venue not confirmed | Bibliographic (abstract read) | Background on constant-factor improvements of the operation count. |
| Commentary on the 2026 preprint | Web articles | Unverified | One article was read and repeats the claim; it is not a source for the mathematics. |

Note on the 2026 preprint. What was read supports only this much: a recent
preprint, not found in a journal or on arXiv at the date of this review,
states an asymptotic count of linear gates in an algebraic circuit model. The
precise model, the constants, the range of `N` in which the construction is
smaller than a classical transform, and its behaviour in floating-point
arithmetic are not known to this review. No implementation is attempted and
no claim is made here that a transform of this kind is or is not practical.
A later study of it has to start by reading the paper itself.

## 4. Non-uniform transforms and unevenly sampled spectra

| Source | Record | Class | Use here |
| --- | --- | --- | --- |
| Barnett, Magland and af Klinteberg, "A parallel nonuniform fast Fourier transform library based on an 'exponential of semicircle' kernel" | SIAM J. Sci. Comput. 41(5), C479–C504, 2019, doi:10.1137/18M120885X; arXiv:1808.06736 | Read: arXiv HTML v2, sections 1, 1.2, 3, 3.1.1, 3.3, 4.1, 4.2 (extraction; the last fifth of the text was not read) | Definitions of the type 1, 2 and 3 transforms without a scale factor; the kernel `exp(beta (sqrt(1 - z^2) - 1))`; width from tolerance `w = ceil(log10(1 / eps)) + 1`; `beta = 2.30 w` at upsampling 2; the kernel's transform by quadrature. Input for a later non-uniform stage. |
| FINUFFT documentation, "Mathematical definitions of transforms", and licence file | Software documentation; Apache License 2.0 | Read (page extraction) | Sign and scale conventions; the warning that type 1 is not the inverse of type 2 for non-uniform points. The library is not a dependency and is not installed. |
| Barnett, "Aliasing error of the exp(beta sqrt(1 - z^2)) kernel in the nonuniform fast Fourier transform" | Appl. Comput. Harmon. Anal. 51, 1–16, doi:10.1016/j.acha.2020.10.002; arXiv:2001.09405 | Bibliographic (abstract read) | Existence of a proved aliasing bound for types 1 and 2 in one dimension. |
| Dutt and Rokhlin, "Fast Fourier transforms for nonequispaced data" | SIAM J. Sci. Comput. 14(6), 1368–1393, 1993, doi:10.1137/0914081 | Bibliographic | Attribution. |
| Greengard and Lee, "Accelerating the nonuniform fast Fourier transform" | SIAM Rev. 46(3), 443–454, 2004, doi:10.1137/S003614450343200X | Bibliographic | Attribution. |
| Keiner, Kunis and Potts, "Using NFFT 3" | ACM Trans. Math. Softw. 36(4), 2009, doi:10.1145/1555386.1555388 | Bibliographic | Attribution. |
| Lomb, "Least-squares frequency analysis of unequally spaced data" | Astrophys. Space Sci. 39(2), 447–462, 1976, doi:10.1007/BF00648343 | Bibliographic | The existing periodogram for uneven sampling. |
| Scargle, "Studies in astronomical time series analysis. II" | Astrophys. J. 263, 835, 1982, doi:10.1086/160554 | Bibliographic | As above. |
| Press and Rybicki, "Fast algorithm for spectral analysis of unevenly sampled data" | Astrophys. J. 338, 277, 1989, doi:10.1086/167197 | Bibliographic | The fast evaluation by extirpolation and an FFT; candidate for a later stage. |
| VanderPlas, "Understanding the Lomb–Scargle periodogram" | Astrophys. J. Suppl. 236(1), 16, 2018, doi:10.3847/1538-4365/aab766 | Bibliographic (abstract read) | Background. |

## 5. Circulant embedding and random fields

| Source | Record | Class | Use here |
| --- | --- | --- | --- |
| Graham, Kuo, Nuyens, Scheichl and Sloan, "Analysis of circulant embedding methods for sampling stationary random fields" | SIAM J. Numer. Anal. 56(3), 1871–1895, 2018, doi:10.1137/17M1149730; arXiv:1710.00751 | Read: arXiv HTML, section 2.3 (extraction) | For Matérn covariances with smoothness at least 1/2 the embedding is positive definite once the enclosing cube is large enough, the required size growing logarithmically as the mesh is refined; the constants are not explicit. A later sampler therefore has to test the eigenvalues it computes and may not assume positivity. |
| Wood and Chan, "Simulation of stationary Gaussian processes in [0,1]^d" | J. Comput. Graph. Stat. 3(4), 409–432, 1994, doi:10.1080/10618600.1994.10474655 | Bibliographic | Attribution. |
| Dietrich and Newsam, "Fast and exact simulation of stationary Gaussian processes through circulant embedding of the covariance matrix" | SIAM J. Sci. Comput. 18(4), 1088–1107, 1997, doi:10.1137/S1064827592240555 | Bibliographic | Attribution. |
| Davies and Harte, "Tests for Hurst effect" | Biometrika 74(1), 95–101, 1987, doi:10.1093/biomet/74.1.95 | Bibliographic | Attribution. |
| Shinozuka and Deodatis, "Simulation of stochastic processes by spectral representation" | Appl. Mech. Rev. 44(4), 191–204, 1991, doi:10.1115/1.3119501 | Bibliographic | Attribution of the spectral representation method. |

## 6. Toeplitz and circulant linear algebra

| Source | Record | Class | Use here |
| --- | --- | --- | --- |
| Levinson, "The Wiener (root mean square) error criterion in filter design and prediction" | Stud. Appl. Math. (J. Math. Phys.) 25, 261–278, 1946, doi:10.1002/sapm1946251261 | Bibliographic | The recursion already used by the Toeplitz solver in this library. |
| Durbin, "The fitting of time-series models" | Rev. Inst. Int. Stat. 28(3), first page 233, 1960, doi:10.2307/1401322 | Bibliographic | As above. |
| Trench, "An algorithm for the inversion of finite Toeplitz matrices" | J. SIAM 12(3), 515–522, 1964, doi:10.1137/0112045 | Bibliographic | Background. |
| Strang, "A proposal for Toeplitz matrix calculations" | Stud. Appl. Math. 74(2), 171–176, 1986, doi:10.1002/sapm1986742171 | Bibliographic | Attribution of the circulant approximation that copies the central diagonals (`strang_circulant`). The definition used is the one stated in the Chan and Ng survey below; it is written out in `EQ-NUM-TOEP-002`. |
| T. Chan, "An optimal circulant preconditioner for Toeplitz systems" | SIAM J. Sci. Stat. Comput. 9(4), 766–771, 1988, doi:10.1137/0909051 | Bibliographic | Attribution of the circulant matrix nearest in the Frobenius norm (`chan_circulant`). The formula is the one stated in the Chan and Ng survey below; its optimality is checked in rational arithmetic by the tests. |
| R. Chan and Strang, "Toeplitz equations by conjugate gradients with circulant preconditioner" | SIAM J. Sci. Stat. Comput. 10(1), 104–119, 1989, doi:10.1137/0910009 | Bibliographic | As above. |
| Chan and Ng, "Conjugate gradient methods for Toeplitz systems" | SIAM Rev. 38(3), 427–482, 1996, doi:10.1137/S0036144594276474 | Read in part: a text extraction of the preprint (Australian National University technical report TR-CS-95-07), not of the published article | The definitions of the two circulant approximations and the norm each minimizes. Its theorems on the clustering of the preconditioned spectrum are not restated or relied on; iteration counts are measured. |
| Gray, "Toeplitz and circulant matrices: a review" | Found. Trends Commun. Inf. Theory 2(3), 155–239; year 2005 in the index record | Bibliographic | The text could not be obtained in readable form; statements about circulant eigenvalues and asymptotic equivalence are not taken from it. |
| Ubaru, Chen and Saad, "Fast estimation of tr(f(A)) via stochastic Lanczos quadrature" | SIAM J. Matrix Anal. Appl. 38(4), 1075–1099, 2017, doi:10.1137/16M1104974 | Bibliographic | The trace estimator already in the library, which a fast Toeplitz product would serve. |
| Chan and Jin, *An Introduction to Iterative Toeplitz Solvers* | SIAM, 2007 | Unverified | Catalogue listings only. |
| Davis, *Circulant Matrices* | Wiley, 1979 | Unverified | Catalogue listings only. |

## 7. Density estimation and characteristic functions

| Source | Record | Class | Use here |
| --- | --- | --- | --- |
| Silverman, "Algorithm AS 176: kernel density estimation using the fast Fourier transform" | Appl. Stat. 31(1), first page 93, 1982, doi:10.2307/2347084 | Bibliographic | Attribution of binned density estimation by a transform. |
| Wand, "Fast computation of multivariate kernel estimators" | J. Comput. Graph. Stat. 3(4), 433–445, 1994, doi:10.1080/10618600.1994.10474656 | Bibliographic | Attribution of linear binning. |
| Gil-Pelaez, "Note on the inversion theorem" | Biometrika 38(3–4), 481–482, 1951, doi:10.1093/biomet/38.3-4.481 | Bibliographic | The inversion formula for distribution functions. |
| Imhof, "Computing the distribution of quadratic forms in normal variables" | Biometrika 48(3–4), 419–426, 1961, doi:10.1093/biomet/48.3-4.419 | Bibliographic | The inversion already used in the unit-root code of this library. |
| Davies, "Numerical inversion of a characteristic function" | Biometrika 60(2), 415–417, 1973, doi:10.1093/biomet/60.2.415 | Bibliographic | Attribution. |
| Davies, "Algorithm AS 155" | Appl. Stat. 29(3), first page 323, 1980, doi:10.2307/2346911 | Bibliographic | Attribution. |
| Abate and Whitt, "The Fourier-series method for inverting transforms of probability distributions" | Queueing Syst. 10(1–2), 5–87, 1992, doi:10.1007/BF01158520 | Bibliographic | Attribution; to be read before an inversion on a grid is designed, for its discretisation and truncation errors. |
| Carr and Madan, "Option valuation using the fast Fourier transform" | J. Comput. Finance 2(4), 61–73, 1999, doi:10.21314/JCF.1999.043 | Bibliographic | Attribution of inversion on a grid by a transform. |
| Witkovský, "Numerical inversion of a characteristic function: an alternative tool to form the probability distribution of output quantity in linear measurement models" | Acta IMEKO 5(3), 32–44, 2016, doi:10.21014/acta_imeko.v5i3.382 | Bibliographic | The open text could not be obtained in readable form; its method is not described here. |

## 8. Spectral methods, effective sample size, sensitivity analysis

| Source | Record | Class | Use here |
| --- | --- | --- | --- |
| Vehtari, Gelman, Simpson, Carpenter and Bürkner, "Rank-normalization, folding, and localization: an improved R-hat for assessing convergence of MCMC" | Bayesian Anal. 16(2), 667–718, doi:10.1214/20-BA1221; arXiv:1903.08008 | Read: arXiv HTML v5, section 3.2 (extraction) | The effective sample size from paired autocorrelations with a positive, monotone truncation, and the remark that all lags can be obtained with a fast transform. A later stage that computes autocovariances by a transform has to reproduce the present estimates to rounding. |
| Geyer, "Practical Markov chain Monte Carlo" | Stat. Sci. 7(4), 473–483, 1992, doi:10.1214/ss/1177011137 | Bibliographic | The initial-sequence estimators. |
| Sokal, "Monte Carlo methods in statistical mechanics: foundations and new algorithms" | 1997 | Unverified | Search listing only. |
| Whittle, "Estimation and information in stationary time series" | Ark. Mat. 2(5), 423–434, 1953, doi:10.1007/BF02590998 | Bibliographic | Frequency-domain likelihood; background for frequency-domain information. |
| Cukier, Fortuin, Shuler, Petschek and Schaibly, "Study of the sensitivity of coupled reaction systems to uncertainties in rate coefficients. I" | J. Chem. Phys. 59(8), 3873–3878, 1973, doi:10.1063/1.1680571 | Bibliographic | The Fourier amplitude sensitivity test. |
| Saltelli, Tarantola and Chan, "A quantitative model-independent method for global sensitivity analysis of model output" | Technometrics 41(1), 39–56, 1999, doi:10.1080/00401706.1999.10485594 | Bibliographic | The extended test. |
| Tarantola, Gatelli and Mara, "Random balance designs for the estimation of first order global sensitivity indices" | Reliab. Eng. Syst. Saf. 91(6), 717–727, doi:10.1016/j.ress.2005.06.003 | Bibliographic | Random balance designs. |
| Trefethen, *Spectral Methods in MATLAB* | SIAM, 2000, doi:10.1137/1.9780898719598 | Bibliographic | Spectral differentiation. |
| Canuto, Hussaini, Quarteroni and Zang, *Spectral Methods: Fundamentals in Single Domains* | Springer, 2006, doi:10.1007/978-3-540-30726-6 | Bibliographic | As above. |
| Orszag, "On the elimination of aliasing in finite-difference schemes by filtering high-wavenumber components" | J. Atmos. Sci. 28(6), 1074, 1971 | Bibliographic | Dealiasing. |
| Makhoul, "A fast cosine transform in one and two dimensions" | IEEE Trans. Acoust. Speech Signal Process. 28(1), 27–34, 1980, doi:10.1109/TASSP.1980.1163351 | Bibliographic | Cosine transforms through a complex transform. |
| Ahmed, Natarajan and Rao, "Discrete cosine transform" | IEEE Trans. Comput. C-23(1), 90–93, 1974, doi:10.1109/T-C.1974.223784 | Bibliographic | As above. |
| Boyd, *Chebyshev and Fourier Spectral Methods*, 2nd ed. | Dover, 2001 | Unverified | Catalogue listings only. |

## 9. What the first stage takes from the literature, and what it leaves

Taken, with the class of the supporting source:

- the three normalisation modes and their names (NumPy documentation, read);
- individually computed roots of unity with the angle reduced to an octant
  (PocketFFT README, read; Schatzman's abstract, read in the index record);
- a test budget that grows with `log N` (FFTW accuracy notes, read);
- mixed-radix stages, the chirp transform for lengths with large prime
  factors, and a plan chosen per length (bibliographic attributions; the
  identities are in the equation registry and are checked exactly).

Left for later, with the reason:

- Rader's prime-length transform: an alternative to the chirp transform
  whose only possible advantage is speed, which cannot be decided without
  timings on a quiet machine.
- Split-radix and operation-count refinements: same reason.
- Every application of sections 4 to 8: each needs its own source read before
  design, as marked in the tables.

## 9a. What the second stage takes from the literature, and what it leaves

Taken, with the class of the supporting source:

- convolution and correlation by transforms, and in sections (Stockham,
  bibliographic; the identities are in the equation registry and are checked
  against exact sums);
- the two circulant approximations of a Toeplitz matrix (Strang and T. Chan,
  bibliographic; the definitions from the preprint of the Chan and Ng
  survey, read in part);
- the lag convention of a cross-correlation and the sample autocovariance
  (textbook definitions; the texts registered for them were not reopened).

Left, with the reason:

- every theorem on the spectrum of a preconditioned Toeplitz matrix: the
  survey was read for its definitions only, so the library states iteration
  counts that it measured and no rate;
- R. Chan's and Strang's 1989 analysis, Gray's review, and the monographs
  of section 6: not read;
- circulant embedding of a Toeplitz covariance (section 5): not implemented,
  and its sources are still to be read before it is designed.

## 10. Records that differ from common citations

- Rabiner, Schafer and Rader (1969): the registered identifier ends in
  `1162034`.
- Barnett, "Aliasing error ...": the index record gives the year 2020 and
  pages 1–16 of volume 51.
- Gray's review: the index record gives the year 2005.
- Vehtari et al.: the index record gives 2020; the issue is often cited as
  2021.
- Tarantola, Gatelli and Mara: the index record gives 2005 for the online
  publication; the issue is often cited as 2006.
- Levinson (1946): the index lists the venue under its later name, *Studies
  in Applied Mathematics*.
- Imhof (1961): two identifiers resolve to the same paper; the one given
  above is the publisher's.
- Last pages not confirmed: Gentleman and Sande (1966), Silverman (1982),
  Durbin (1960), Davies (1980), Scargle (1982), Press and Rybicki (1989).

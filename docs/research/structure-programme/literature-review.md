# Literature review for the structure-exploiting computation programme

Date: 2026-12-08.

## Method and limits

1. A list of candidate sources was written down for each infrastructure.
2. Each candidate was looked up in the Crossref database by title and author;
   the identifier below is the one Crossref returned for a record whose
   title, venue, volume and pages match. Sources without such a record are
   listed as "no Crossref record" with what was found instead.
3. For stage A, an attempt was made to open each primary source. The column
   "Opened" says what was reached: `part` (some pages of the full text),
   `abstract`, `software` (a repository page, not the paper), or `no`.

The consequence for this programme: where a source was not opened, nothing is
asserted about its content beyond the bibliographic record and the role the
source has in the field as commonly described. The algorithms of stage A were
written from the definitions and are checked against references that do not
depend on any source: exact rational arithmetic, arbitrary-precision
differentiation, analytic derivatives and validators written from the
definitions. An equation record cites a source as read only when the row
below says `part`, and then only for the pages named.

Sources opened in part were read through a text or page-image extraction; a
quotation taken that way is provisional and none is reproduced here.

## Differential algebra, Taylor series arithmetic, uncertainty propagation

| Source | Identifier | Opened | Role |
|---|---|---|---|
| M. Berz, *Modern Map Methods in Particle Beam Physics*, Advances in Imaging and Electron Physics 108, Academic Press, 1999 | doi:10.1016/S1076-5670(08)X7018-1 (book record) | no | Standard monograph on the differential algebra of truncated power series and on Taylor models |
| M. Berz, "Differential algebraic description of beam dynamics to very high orders", *Particle Accelerators* 24, 1989 | no Crossref record for the journal article (data as recalled); the 1988 report of the same title is doi:10.2172/6876262 | part (a 1990 preprint of related content, eight pages: the definition of the truncated algebra and of its derivation) | Origin of the method in beam physics |
| K. Makino and M. Berz, "Taylor models and other validated functional inclusion methods", *International Journal of Pure and Applied Mathematics* 6(3), 2003 | no Crossref record; the data are as recalled | no | Definition of Taylor models with interval remainders |
| K. Makino and M. Berz, "COSY INFINITY Version 9", *Nuclear Instruments and Methods in Physics Research A* 558(1), 346-350, 2006 | doi:10.1016/j.nima.2005.11.109 | no | Reference implementation; not installed here |
| A. Griewank and A. Walther, *Evaluating Derivatives*, 2nd edition, SIAM, 2008 ([REF-GRIEWANK-WALTHER-2008]) | doi:10.1137/1.9780898717761 | no | Propagation of Taylor coefficients, sparsity and compression in automatic differentiation |
| A. Griewank, J. Utke and A. Walther, "Evaluating higher derivative tensors by forward propagation of univariate Taylor series", *Mathematics of Computation* 69(231), 1117-1130, 2000 | doi:10.1090/S0025-5718-00-01120-0 | no | Alternative to multivariate series: interpolation from univariate ones |
| R. D. Neidinger, "Efficient recurrence relations for univariate and multivariate Taylor series coefficients", *Conference Publications* (AIMS), 2013 | doi:10.3934/proc.2013.2013.587 | no | Recurrences for elementary functions of series |
| R. P. Brent and H. T. Kung, "Fast algorithms for manipulating formal power series", *Journal of the ACM* 25(4), 581-595, 1978 | doi:10.1145/322092.322099 | abstract | Asymptotically fast composition and reversion (not used here) |
| A. Jorba and M. Zou, "A software package for the numerical integration of ODEs by means of high-order Taylor methods", *Experimental Mathematics* 14(1), 99-117, 2005 | doi:10.1080/10586458.2005.10128904 | no | Taylor integration with order and step control |
| L. Isserlis, "On a formula for the product-moment coefficient of any order of a normal frequency distribution in any number of variables", *Biometrika* 12(1-2), 134-139, 1918 | doi:10.1093/biomet/12.1-2.134 | no | Moments of Gaussian monomials |
| R. S. Park and D. J. Scheeres, "Nonlinear mapping of Gaussian statistics: theory and applications to spacecraft trajectory design", *Journal of Guidance, Control, and Dynamics* 29(6), 1367-1375, 2006 | doi:10.2514/1.20177 | no | State transition tensors |
| M. Valli, R. Armellin, P. Di Lizia and M. Lavagna, "Nonlinear mapping of uncertainties in celestial mechanics", *Journal of Guidance, Control, and Dynamics* 36(1), 48-63, 2013 | doi:10.2514/1.58068 | no | Moments from polynomial flow maps |
| A. Wittig, P. Di Lizia, R. Armellin, K. Makino, F. Bernelli-Zazzera and M. Berz, "Propagation of large uncertainty sets in orbital dynamics by automatic domain splitting", *Celestial Mechanics and Dynamical Astronomy* 122(3), 239-261, 2015 | doi:10.1007/s10569-015-9618-3 | no | Automatic domain splitting |
| M. Losacco, A. Fossa and R. Armellin, "Low-order automatic domain splitting approach for nonlinear uncertainty mapping", *Journal of Guidance, Control, and Dynamics* 47(2), 291-310, 2024 | doi:10.2514/1.G007271 | no | Splitting at low order |
| R. Armellin, P. Di Lizia, F. Bernelli-Zazzera and M. Berz, "Asteroid close encounters characterization using differential algebra: the case of Apophis", *Celestial Mechanics and Dynamical Astronomy* 107(4), 451-470, 2010 | doi:10.1007/s10569-010-9283-5 | no | Application |
| P. Di Lizia, R. Armellin and M. Lavagna, "Application of high order expansions of two-point boundary value problems to astrodynamics", *Celestial Mechanics and Dynamical Astronomy* 102(4), 355-375, 2008 | doi:10.1007/s10569-008-9170-5 | no | Application |
| M. Massari, P. Di Lizia, F. Cavenago and A. Wittig, "Differential Algebra software library with automatic code generation for space embedded applications", AIAA Information Systems, 2018 | doi:10.2514/6.2018-0398 | no | The DACE library; its repository states the Apache 2.0 licence (repository page, read as software documentation); not installed here |
| R. E. Moore, R. B. Kearfott and M. J. Cloud, *Introduction to Interval Analysis*, SIAM, 2009 | doi:10.1137/1.9780898717716 | no | Interval arithmetic for remainder bounds |

## Sparsity, coloring, compressed derivatives

| Source | Identifier | Opened | Role |
|---|---|---|---|
| A. H. Gebremedhin, F. Manne and A. Pothen, "What color is your Jacobian? Graph coloring for computing derivatives", *SIAM Review* 47(4), 629-705, 2005 | doi:10.1137/S0036144504444711 | part (pages 629-631, 633-634, 637, 645-647, 658-660, 671, 677, 690-691) | Definitions used in stage A: structurally orthogonal partition (Definition 3.2), the partial distance-2 characterization (Lemma 3.4, Theorem 3.5), star coloring (Definition 4.5), acyclic coloring (Definition 6.3), the greedy bound (Corollary 11.2). The sections on bidirectional algorithms were not read |
| A. R. Curtis, M. J. D. Powell and J. K. Reid, "On the estimation of sparse Jacobian matrices", *IMA Journal of Applied Mathematics* 13(1), 117-119, 1974 | doi:10.1093/imamat/13.1.117 | abstract | First use of column grouping |
| T. F. Coleman and J. J. Moré, "Estimation of sparse Jacobian matrices and graph coloring problems", *SIAM Journal on Numerical Analysis* 20(1), 187-209, 1983 | doi:10.1137/0720013 | no | Coloring model of column grouping |
| T. F. Coleman and J. J. Moré, "Estimation of sparse Hessian matrices and graph coloring problems", *Mathematical Programming* 28(3), 243-270, 1984 | doi:10.1007/BF02612334 | no | Coloring model for symmetric matrices |
| M. J. D. Powell and Ph. L. Toint, "On the estimation of sparse Hessian matrices", *SIAM Journal on Numerical Analysis* 16(6), 1060-1074, 1979 | doi:10.1137/0716078 | no | Substitution methods |
| S. T. McCormick, "Optimal approximation of sparse Hessians and its equivalence to a graph coloring problem", *Mathematical Programming* 26(2), 153-171, 1983 | doi:10.1007/BF02592052 | no | Distance-2 model for Hessians |
| A. H. Gebremedhin, A. Tarafdar, F. Manne and A. Pothen, "New acyclic and star coloring algorithms with application to computing Hessians", *SIAM Journal on Scientific Computing* 29(3), 1042-1072, 2007 | doi:10.1137/050639879 | part (two pages) | Star and acyclic coloring algorithms |
| A. H. Gebremedhin, A. Tarafdar, A. Pothen and A. Walther, "Efficient computation of sparse Hessians using coloring and automatic differentiation", *INFORMS Journal on Computing* 21(2), 209-223, 2009 | doi:10.1287/ijoc.1080.0286 | part (an author copy: the recovery routines) | Recovery from star and acyclic colorings |
| A. H. Gebremedhin, D. Nguyen, M. M. A. Patwary and A. Pothen, "ColPack: software for graph coloring and related problems in scientific computing", *ACM Transactions on Mathematical Software* 40(1), 1-31, 2013 | doi:10.1145/2513109.2513110 | software | Established implementation; its repository carries a BSD 3-clause licence file while a project page names another licence, so the licence would have to be settled before any use; not installed here |
| D. Brélaz, "New methods to color the vertices of a graph", *Communications of the ACM* 22(4), 251-256, 1979 | doi:10.1145/359094.359101 | no | Saturation-degree ordering |
| D. W. Matula and L. L. Beck, "Smallest-last ordering and clustering and graph coloring algorithms", *Journal of the ACM* 30(3), 417-427, 1983 | doi:10.1145/2402.322385 | no | Smallest-last ordering |
| D. J. A. Welsh and M. B. Powell, "An upper bound for the chromatic number of a graph and its application to timetabling problems", *The Computer Journal* 10(1), 85-86, 1967 | doi:10.1093/comjnl/10.1.85 | no | Largest-first ordering |
| T. F. Coleman and A. Verma, "The efficient computation of sparse Jacobian matrices using automatic differentiation", *SIAM Journal on Scientific Computing* 19(4), 1210-1233, 1998 | doi:10.1137/S1064827595295349 | no | Bidirectional compression |
| A. K. M. S. Hossain and T. Steihaug, "Computing a sparse Jacobian matrix by rows and columns", *Optimization Methods and Software* 10(1), 33-48, 1998 | doi:10.1080/10556789808805700 | no | Bidirectional compression |
| A. Walther, "Computing sparse Hessians with automatic differentiation", *ACM Transactions on Mathematical Software* 34(1), 1-15, 2008 | doi:10.1145/1322436.1322439 | no | Hessian sparsity detection |
| A. Hill and G. Dalle, "Sparser, better, faster, stronger: sparsity detection for efficient automatic differentiation", 2025 | arXiv:2501.17737 (no Crossref record) | part (main body of version 2; the appendix with the second-order rules was not read) | Operator-overloading sparsity detection; local and global patterns |
| A. Montoison, G. Dalle and A. Gebremedhin, "Revisiting sparse matrix coloring and bicoloring", 2025 | arXiv:2505.07308 (no Crossref record) | part | Current treatment of coloring and bicoloring |

## State-space Gaussian processes and semiseparable matrices

None of these was opened; identifiers are from Crossref.

| Source | Identifier |
|---|---|
| J. Hartikainen and S. Särkkä, "Kalman filtering and smoothing solutions to temporal Gaussian process regression models", IEEE MLSP, 2010 | doi:10.1109/MLSP.2010.5589113 |
| S. Särkkä, A. Solin and J. Hartikainen, "Spatiotemporal learning via infinite-dimensional Bayesian filtering and smoothing", *IEEE Signal Processing Magazine* 30(4), 51-61, 2013 | doi:10.1109/MSP.2013.2246292 |
| S. Särkkä and A. Solin, *Applied Stochastic Differential Equations*, Cambridge University Press, 2019 | doi:10.1017/9781108186735 |
| A. Solin and S. Särkkä, "Explicit link between periodic covariance functions and state space models", AISTATS, 2014 | no Crossref record; the data are as recalled |
| C. F. Van Loan, "Computing integrals involving the matrix exponential", *IEEE Transactions on Automatic Control* 23(3), 395-404, 1978 | doi:10.1109/TAC.1978.1101743 |
| D. Foreman-Mackey, E. Agol, S. Ambikasaran and R. Angus, "Fast and scalable Gaussian process modeling with applications to astronomical time series", *The Astronomical Journal* 154(6), 220, 2017 | doi:10.3847/1538-3881/aa9332 |
| D. Foreman-Mackey, "Scalable backpropagation for Gaussian processes using celerite", *Research Notes of the AAS* 2(1), 31, 2018 | doi:10.3847/2515-5172/aaaf6c |
| Y. Eidelman and I. Gohberg, "On a new class of structured matrices", *Integral Equations and Operator Theory* 34(3), 293-324, 1999 | doi:10.1007/BF01300581 |
| R. Vandebril, M. Van Barel and N. Mastronardi, *Matrix Computations and Semiseparable Matrices*, Volume 1, 2008 | no Crossref record for the book; the data are as recalled |

## Tensor trains

None of these was opened; identifiers are from Crossref.

| Source | Identifier |
|---|---|
| I. V. Oseledets, "Tensor-train decomposition", *SIAM Journal on Scientific Computing* 33(5), 2295-2317, 2011 | doi:10.1137/090752286 |
| I. Oseledets and E. Tyrtyshnikov, "TT-cross approximation for multidimensional arrays", *Linear Algebra and its Applications* 432(1), 70-88, 2010 | doi:10.1016/j.laa.2009.07.024 |
| S. A. Goreinov, E. E. Tyrtyshnikov and N. L. Zamarashkin, "A theory of pseudoskeleton approximations", *Linear Algebra and its Applications* 261, 1-21, 1997 | doi:10.1016/S0024-3795(96)00301-1 |
| S. V. Dolgov and D. V. Savostyanov, "Alternating minimal energy methods for linear systems in higher dimensions", *SIAM Journal on Scientific Computing* 36(5), A2248-A2271, 2014 | doi:10.1137/140953289 |
| S. Dolgov, K. Anaya-Izquierdo, C. Fox and R. Scheichl, "Approximation and sampling of multivariate probability distributions in the tensor train decomposition", *Statistics and Computing* 30(3), 603-625, 2020 | doi:10.1007/s11222-019-09910-z |
| A. Gorodetsky, S. Karaman and Y. Marzouk, "A continuous analogue of the tensor-train decomposition", *Computer Methods in Applied Mechanics and Engineering* 347, 2019 | doi:10.1016/j.cma.2018.12.015 |
| B. N. Khoromskij, "O(d log N)-quantics approximation of N-d tensors in high-dimensional numerical modeling", *Constructive Approximation* 34(2), 257-280, 2011 | doi:10.1007/s00365-011-9131-1 |

## Hierarchical matrices and fast multipole methods

None of these was opened; identifiers are from Crossref.

| Source | Identifier |
|---|---|
| W. Hackbusch, "A sparse matrix arithmetic based on H-matrices. Part I", *Computing* 62(2), 89-108, 1999 | doi:10.1007/s006070050015 |
| W. Hackbusch, *Hierarchical Matrices: Algorithms and Analysis*, Springer, 2015 | doi:10.1007/978-3-662-47324-5 |
| S. Börm, *Efficient Numerical Methods for Non-local Operators*, EMS, 2010 | doi:10.4171/091 |
| M. Bebendorf, "Approximation of boundary element matrices", *Numerische Mathematik* 86(4), 565-589, 2000 | doi:10.1007/PL00005410 |
| S. Chandrasekaran, M. Gu and T. Pals, "A fast ULV decomposition solver for hierarchically semiseparable representations", *SIAM Journal on Matrix Analysis and Applications* 28(3), 2006 | doi:10.1137/S0895479803436652 |
| S. Ambikasaran and E. Darve, "An O(N log N) fast direct solver for partial hierarchically semi-separable matrices", *Journal of Scientific Computing* 57(3), 477-501, 2013 | doi:10.1007/s10915-013-9714-z |
| S. Ambikasaran, D. Foreman-Mackey, L. Greengard, D. W. Hogg and M. O'Neil, "Fast direct methods for Gaussian processes", *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 2016 | doi:10.1109/TPAMI.2015.2448083 |
| L. Greengard and V. Rokhlin, "A fast algorithm for particle simulations", *Journal of Computational Physics* 73(2), 325-348, 1987 | doi:10.1016/0021-9991(87)90140-9 |
| L. Ying, G. Biros and D. Zorin, "A kernel-independent adaptive fast multipole algorithm in two and three dimensions", *Journal of Computational Physics* 196(2), 591-626, 2004 | doi:10.1016/j.jcp.2003.11.021 |

## Factor graphs and incremental inference

None of these was opened; identifiers are from Crossref.

| Source | Identifier |
|---|---|
| F. R. Kschischang, B. J. Frey and H.-A. Loeliger, "Factor graphs and the sum-product algorithm", *IEEE Transactions on Information Theory* 47(2), 498-519, 2001 | doi:10.1109/18.910572 |
| F. Dellaert and M. Kaess, "Square Root SAM", *The International Journal of Robotics Research* 25(12), 2006 | doi:10.1177/0278364906072768 |
| M. Kaess, A. Ranganathan and F. Dellaert, "iSAM: incremental smoothing and mapping", *IEEE Transactions on Robotics* 24(6), 1365-1378, 2008 | doi:10.1109/TRO.2008.2006706 |
| M. Kaess, H. Johannsson, R. Roberts, V. Ila, J. J. Leonard and F. Dellaert, "iSAM2: incremental smoothing and mapping using the Bayes tree", *The International Journal of Robotics Research* 31(2), 216-235, 2012 | doi:10.1177/0278364911430419 |
| F. Dellaert and M. Kaess, "Factor graphs for robot perception", *Foundations and Trends in Robotics* 6(1-2), 1-139, 2017 | doi:10.1561/2300000043 |

## Established methods and open problems

Established, in the sense that the literature above treats them as settled
and that stage A can verify them against exact references:

- The arithmetic of truncated power series: it is the quotient of a
  polynomial ring by a monomial ideal, so every identity of the ring holds
  after truncation and can be checked in rational arithmetic.
- Direct recovery of a Jacobian from products with a seed matrix built from
  a structurally orthogonal column partition, and its equivalence with a
  coloring of the column intersection graph.
- Direct recovery of a symmetric matrix from a star coloring and recovery by
  substitution from an acyclic coloring.
- That finding a coloring with the fewest colors is hard in general, so the
  orderings used are heuristics with the bound "maximum degree plus one" and
  no optimality claim.

Not established here, and treated as open in the ledger:

- A bound, rather than an indicator, for the error of a propagated moment
  computed from a truncated flow map.
- A rule for balancing polynomial order against tensor rank.
- The value of sparse derivative tensors above second order at the sizes
  this library targets.

No claim of novelty is made for any part of stage A.

## External implementations

| Implementation | Available here | Used for comparison |
|---|---|---|
| COSY INFINITY | no | `NOT_RUN` |
| DACE | no | `NOT_RUN` |
| ColPack | no | `NOT_RUN` |
| SparseDiffTools, SparseConnectivityTracer, SparseMatrixColorings (Julia) | no | `NOT_RUN` |
| CppAD | no | `NOT_RUN` |

No external library was installed for this programme. Comparisons with them
are open items; the references used instead are independent of the code and
of each other.

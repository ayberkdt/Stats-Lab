"""Multivariate probability distributions and vector-valued operations.

Vector- and matrix-valued laws (normal, Student t, Dirichlet, multinomial,
Wishart, LKJ), their conjugate updates, and the delta method.

Main entry points:
    ``MultivariateNormal``: non-degenerate multivariate normal law.
    ``MultivariateStudentT``: heavy-tailed law with a scale matrix and
        degrees of freedom.
    ``Dirichlet``: law on the probability simplex.
    ``Wishart``: law of positive-definite matrices (scale ``S``, ``nu``).
    ``InverseWishart``: law of ``Sigma`` with ``Sigma^-1`` Wishart.
    ``dirichlet_posterior``: Dirichlet-categorical conjugate update.
    ``normal_inverse_wishart_posterior``: conjugate update for an unknown
        mean and covariance.
    ``delta_method``: mean and covariance of a smooth transformation by
        linearization.
    ``batch_log_pdf`` and ``BatchLogDensity`` (experimental, ADR-0358): the
        log density of one ``MultivariateNormal`` at ``n`` points with the
        factor the law already holds, in blocks of at most ``max_block``
        points, compensated sums, row order and optional labels kept.
    ``gaussian_disc_probability``: probability that a two-dimensional
        Gaussian vector lies in a disc (the short-encounter collision
        probability), by quadrature.
    ``gaussian_ball_probability``: the same in ``n`` dimensions by Ruben's
        chi-square series with a rigorous truncation bound.
    ``isotropic_gaussian_ball_probability``: closed form for ``s^2 I``
        (noncentral chi-square, the Rice law for ``n = 2``).
    ``small_disc_probability``, ``maximum_disc_probability``: the small-disc
        approximation with its first correction and the maximum over a
        covariance scale factor.
    ``TracyWidom``, ``largest_eigenvalue_test``: the law of the largest
        eigenvalue of a random matrix, and a test whether a first principal
        component is more than noise.

Assumptions:
    Scale and covariance matrices are symmetric positive definite.
    Conjugate updates assume independent observations from the stated
    likelihood. ``delta_method`` is exact for affine maps and otherwise
    ignores curvature, so it needs ``g`` to be close to linear over the
    spread of the input.

Common pitfalls:
    - The ``scale_matrix`` of ``MultivariateStudentT`` and the ``S`` of
      ``Wishart`` are scales, not covariances: the t covariance is
      ``nu/(nu - 2) Sigma`` and the Wishart mean is ``nu S``.
    - Undefined moments are returned with ``inf``/``nan`` entries rather
      than raised: the t covariance for ``nu <= 2``, the inverse-Wishart
      mean for ``nu <= p + 1``, and the Dirichlet mode when some
      ``alpha_i <= 1``.
    - The ball of ``gaussian_ball_probability`` and its relatives is centred
      at the origin: subtract the centre from the mean first. The
      ``error_estimate`` of a ``BallProbability`` is a bound only when its
      ``rigorous`` field is true (the Ruben series form); it is an estimate
      for the quadrature, the isotropic Poisson form (its truncation bound
      plus an empirical rounding allowance, which covered the error against
      a 50-digit reference in every case checked) and the small-disc
      approximation.
    - ``Dirichlet.log_pdf`` raises ``ValueError`` for a vector whose sum is
      not one but returns ``-inf`` for a negative component.
    - The ``log_marginal_likelihood`` of ``dirichlet_posterior`` is that of
      one ordered sequence; add ``log(n!/prod x_i!)`` for the counts.

Guide: docs/foundations/multivariate-laws.md

References:
    [REF-ANDERSON-2003], [REF-KOTZ-BALAKRISHNAN-JOHNSON-2000],
    [REF-JOHNSON-KOTZ-BALAKRISHNAN-1997], [REF-MURPHY-2012],
    [REF-GELMAN-ETAL-2013], [REF-RUBEN-1962], [REF-FOSTER-ESTES-1992],
    [EQ-MVA-TW-001], [REF-TRACY-WIDOM-1994].

"""

from uncertis.numerics.linalg import Matrix, Vector
from uncertis.stats.multivariate.ball_probability import (
    BallProbability,
    MaximumBallProbability,
    gaussian_ball_probability,
    gaussian_disc_probability,
    isotropic_gaussian_ball_probability,
    maximum_disc_probability,
    noncentral_chi_square_cdf,
    small_disc_probability,
)
from uncertis.stats.multivariate.batch_normal import BatchLogDensity, batch_log_pdf
from uncertis.stats.multivariate.conjugate import (
    DirichletPosterior,
    NormalInverseWishart,
    NormalInverseWishartPosterior,
    dirichlet_posterior,
    normal_inverse_wishart_posterior,
)
from uncertis.stats.multivariate.dirichlet import Dirichlet
from uncertis.stats.multivariate.lkj import (
    LKJCholesky,
    LKJCorrelation,
    lkj_log_normalizer,
)
from uncertis.stats.multivariate.multinomial import DirichletMultinomial, Multinomial
from uncertis.stats.multivariate.normal import MultivariateNormal
from uncertis.stats.multivariate.student_t import MultivariateStudentT
from uncertis.stats.multivariate.tracy_widom import (
    LargestEigenvalueTest,
    TracyWidom,
    largest_eigenvalue_test,
)
from uncertis.stats.multivariate.transforms import (
    DeltaMethodResult,
    TransformedDensity,
    delta_method,
    transformed_density,
)
from uncertis.stats.multivariate.wishart import (
    InverseWishart,
    Wishart,
    multivariate_log_gamma,
)

__all__ = [
    "BallProbability",
    "BatchLogDensity",
    "DeltaMethodResult",
    "Dirichlet",
    "DirichletMultinomial",
    "DirichletPosterior",
    "InverseWishart",
    "LKJCholesky",
    "LKJCorrelation",
    "LargestEigenvalueTest",
    "Matrix",
    "MaximumBallProbability",
    "Multinomial",
    "MultivariateNormal",
    "MultivariateStudentT",
    "NormalInverseWishart",
    "NormalInverseWishartPosterior",
    "TracyWidom",
    "TransformedDensity",
    "Vector",
    "Wishart",
    "batch_log_pdf",
    "delta_method",
    "dirichlet_posterior",
    "gaussian_ball_probability",
    "gaussian_disc_probability",
    "isotropic_gaussian_ball_probability",
    "largest_eigenvalue_test",
    "lkj_log_normalizer",
    "maximum_disc_probability",
    "multivariate_log_gamma",
    "noncentral_chi_square_cdf",
    "normal_inverse_wishart_posterior",
    "small_disc_probability",
    "transformed_density",
]

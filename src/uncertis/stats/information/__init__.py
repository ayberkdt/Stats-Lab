"""Information theory: entropy, divergence, and mutual information.

* :mod:`.discrete` — Shannon, joint and conditional entropy, mutual
  information, Kullback-Leibler, cross-entropy, and Jensen-Shannon
  divergences for finite PMFs.
* :mod:`.differential` — closed-form differential entropies and Gaussian
  Kullback-Leibler divergences, plus :func:`differential_entropy` dispatching
  on distribution objects.
* :mod:`.estimators` — Kozachenko-Leonenko entropy and KSG mutual-information
  estimators from samples.
* :mod:`.divergences` — total variation, Hellinger, Bhattacharyya, Renyi and
  alpha-divergences for finite PMFs and, in closed form, Gaussian laws.
* :mod:`.geometry` — Fisher information matrices (closed form and numerical)
  and closed-form Fisher-Rao distances.
* :mod:`.transport` — exact discrete optimal transport with dual
  certificates, log-domain Sinkhorn, and Sinkhorn divergences.
* :mod:`.wasserstein` — Gaussian (Bures) and quantile-based 1-D Wasserstein
  distances and ``W_2`` barycenters.
* :mod:`.sliced` — exact 1-D Wasserstein distance between discrete laws and
  the Monte Carlo sliced Wasserstein distance between point clouds.
* :mod:`.unbalanced` — unbalanced entropic transport with KL-relaxed
  marginals.

Entropies, KL and Renyi divergences take ``unit="nats"`` (natural
logarithm) or ``unit="bits"``; transport costs are in the units of the cost
matrix. The package sits at layer 2 and imports only layers 0-1.

Main entry points:
    ``entropy``: Shannon entropy of a finite PMF.
    ``mutual_information``: mutual information of a joint PMF table.
    ``kl_divergence``: ``D(p || q)`` between finite PMFs.
    ``differential_entropy``: closed-form differential entropy of a
        distribution object.
    ``ksg_mutual_information``: nearest-neighbour mutual-information
        estimate from samples.
    ``exact_transport``: exact discrete optimal transport with a dual
        certificate.
    ``sinkhorn``: entropic optimal transport by log-domain iterations.
    ``sliced_wasserstein``: sliced Wasserstein distance between point
        clouds with a Monte Carlo standard error.
    ``unbalanced_sinkhorn``: entropic transport between measures of
        different mass with KL-relaxed marginals.
    ``fisher_information``: closed-form Fisher information of a supported
        law.

Assumptions:
    PMFs are finite and sum to one within ``1e-9``; joint tables index
    ``X`` by rows and ``Y`` by columns. The sample estimators assume
    independent draws from a continuous law, so no two points coincide.
    Transport source and target weights carry the same total mass, except
    in ``unbalanced_sinkhorn``.

Common pitfalls:
    - Entropies, mutual information, and KL and Renyi divergences are in
      nats unless ``unit="bits"`` is passed.
    - A PMF that does not sum to one raises ``ValueError``; nothing is
      renormalized.
    - ``kl_divergence(p, q)`` is ``D(p || q)``, not symmetric, and infinite
      when ``q`` is zero where ``p`` is not.
    - ``kl_normal`` takes standard deviations, not variances.
    - ``sinkhorn`` returns ``converged=False`` instead of raising when
      ``max_iterations`` is reached; only ``sinkhorn_divergence`` raises.
    - ``sliced_wasserstein`` is not the Wasserstein distance for ``d > 1``
      (a translation by ``t`` gives ``SW_2^2 = |t|^2/d``), and its standard
      error covers the random directions only.
    - The plan of ``unbalanced_sinkhorn`` does not have marginals ``a`` and
      ``b``; its entropy is taken relative to ``a b'``, so objective values
      are not comparable with a counting-measure convention.

Guide: docs/foundations/information-theory.md

References:
    [REF-COVER-THOMAS-2006], [REF-KOZACHENKO-LEONENKO-1987],
    [REF-KRASKOV-STOGBAUER-GRASSBERGER-2004], [REF-PEYRE-CUTURI-2019],
    [REF-CUTURI-2013], [REF-BONNEEL-ETAL-2015], [REF-CHIZAT-ETAL-2018].

"""

from uncertis.stats.information._units import UNITS, InformationUnit
from uncertis.stats.information.differential import (
    beta_entropy,
    differential_entropy,
    exponential_entropy,
    gamma_entropy,
    gev_entropy,
    kl_multivariate_normal,
    kl_normal,
    lognormal_entropy,
    multivariate_normal_entropy,
    normal_entropy,
    uniform_entropy,
)
from uncertis.stats.information.discrete import (
    conditional_entropy,
    cross_entropy,
    entropy,
    jensen_shannon_divergence,
    joint_entropy,
    kl_divergence,
    marginals,
    mutual_information,
)
from uncertis.stats.information.divergences import (
    alpha_divergence,
    alpha_divergence_gaussian,
    bhattacharyya_coefficient,
    bhattacharyya_distance,
    bhattacharyya_distance_gaussian,
    hellinger_distance,
    hellinger_distance_gaussian,
    renyi_divergence,
    renyi_divergence_gaussian,
    total_variation_distance,
    total_variation_gaussian_shared_covariance,
    total_variation_normal,
)
from uncertis.stats.information.estimators import (
    kozachenko_leonenko_entropy,
    ksg_mutual_information,
)
from uncertis.stats.information.geometry import (
    bernoulli_fisher_information,
    beta_fisher_information,
    binomial_fisher_information,
    categorical_fisher_information,
    exponential_fisher_information,
    fisher_information,
    fisher_rao_bernoulli,
    fisher_rao_binomial,
    fisher_rao_categorical,
    fisher_rao_exponential,
    fisher_rao_normal,
    fisher_rao_normal_mean,
    fisher_rao_poisson,
    gamma_fisher_information,
    multivariate_normal_mean_fisher_information,
    normal_fisher_information,
    numerical_fisher_information,
    poisson_fisher_information,
)
from uncertis.stats.information.sliced import (
    SlicedWassersteinResult,
    empirical_wasserstein_1d,
    sliced_wasserstein,
)
from uncertis.stats.information.transport import (
    OptimalityCertificate,
    SinkhornResult,
    TransportPlan,
    discrete_wasserstein,
    exact_transport,
    power_cost_matrix,
    sinkhorn,
    sinkhorn_divergence,
    squared_euclidean_cost_matrix,
    transport_certificate,
)
from uncertis.stats.information.unbalanced import (
    UnbalancedSinkhornResult,
    unbalanced_sinkhorn,
)
from uncertis.stats.information.wasserstein import (
    GaussianBarycenter,
    QuantileBarycenter,
    bures_distance,
    gaussian_barycenter,
    gaussian_wasserstein,
    normal_wasserstein,
    quantile_barycenter,
    quantile_wasserstein,
)

__all__ = [
    "GaussianBarycenter",
    "InformationUnit",
    "OptimalityCertificate",
    "QuantileBarycenter",
    "SinkhornResult",
    "SlicedWassersteinResult",
    "TransportPlan",
    "UNITS",
    "UnbalancedSinkhornResult",
    "alpha_divergence",
    "alpha_divergence_gaussian",
    "bernoulli_fisher_information",
    "beta_entropy",
    "beta_fisher_information",
    "bhattacharyya_coefficient",
    "bhattacharyya_distance",
    "bhattacharyya_distance_gaussian",
    "binomial_fisher_information",
    "bures_distance",
    "categorical_fisher_information",
    "conditional_entropy",
    "cross_entropy",
    "differential_entropy",
    "discrete_wasserstein",
    "empirical_wasserstein_1d",
    "entropy",
    "exact_transport",
    "exponential_entropy",
    "exponential_fisher_information",
    "fisher_information",
    "fisher_rao_bernoulli",
    "fisher_rao_binomial",
    "fisher_rao_categorical",
    "fisher_rao_exponential",
    "fisher_rao_normal",
    "fisher_rao_normal_mean",
    "fisher_rao_poisson",
    "gamma_entropy",
    "gamma_fisher_information",
    "gaussian_barycenter",
    "gaussian_wasserstein",
    "gev_entropy",
    "hellinger_distance",
    "hellinger_distance_gaussian",
    "jensen_shannon_divergence",
    "joint_entropy",
    "kl_divergence",
    "kl_multivariate_normal",
    "kl_normal",
    "kozachenko_leonenko_entropy",
    "ksg_mutual_information",
    "lognormal_entropy",
    "marginals",
    "multivariate_normal_entropy",
    "multivariate_normal_mean_fisher_information",
    "mutual_information",
    "normal_entropy",
    "normal_fisher_information",
    "normal_wasserstein",
    "numerical_fisher_information",
    "poisson_fisher_information",
    "power_cost_matrix",
    "quantile_barycenter",
    "quantile_wasserstein",
    "renyi_divergence",
    "renyi_divergence_gaussian",
    "sinkhorn",
    "sinkhorn_divergence",
    "sliced_wasserstein",
    "squared_euclidean_cost_matrix",
    "total_variation_distance",
    "total_variation_gaussian_shared_covariance",
    "total_variation_normal",
    "transport_certificate",
    "unbalanced_sinkhorn",
    "uniform_entropy",
]

/-
Prints the axioms that the main theorems depend on. Expected for every line:
`[propext, Classical.choice, Quot.sound]` (the standard axioms of Lean and Mathlib), and
no `sorryAx`. Compile after all of `StatsLabFormal/` (check.sh writes their .olean files):
  MATHLIB_PACKAGES=... ./check.sh AxiomAudit.lean
-/
import StatsLabFormal.CubaturePlane
import StatsLabFormal.CubatureStructure
import StatsLabFormal.GaussianMoments
import StatsLabFormal.WishartExcess
import StatsLabFormal.DiscMaximum
import StatsLabFormal.BettingConfidenceSequence
import StatsLabFormal.EValuesAndPPI
import StatsLabFormal.QuantileSensitivity
import StatsLabFormal.PositiveRuleSparsity
import StatsLabFormal.PositiveRuleD2
import StatsLabFormal.PositiveRuleD3
import StatsLabFormal.PositiveRuleSymmetric
import StatsLabFormal.PositiveRuleSymmetricOptimal
import StatsLabFormal.KalmanUpdate
import StatsLabFormal.KalmanScalarRiccati
import StatsLabFormal.SamplingTrig
import StatsLabFormal.SparseRecovery
import StatsLabFormal.MaterialsBounds
import StatsLabFormal.ReliabilityCantelli
import StatsLabFormal.OrbitMeanMotion
import StatsLabFormal.EntryBallistic
import StatsLabFormal.ChebotarevUncertainty

#print axioms StatsLab.Cubature.plane21_exact
#print axioms StatsLab.Cubature.T6.exact
#print axioms StatsLab.Cubature.T6.weights_pos
#print axioms StatsLab.Cubature.T6.not_exact_deg10
#print axioms StatsLab.Cubature.S20.exact
#print axioms StatsLab.Cubature.S20.weights_pos
#print axioms StatsLab.Cubature.S20.rule_eq_twenty
#print axioms StatsLab.Cubature.GH5.exact
#print axioms StatsLab.Cubature.no_degree_eight_of_equal_moduli
#print axioms StatsLab.Cubature.no_degree_eight_of_small_support
#print axioms StatsLab.Cubature.sum_odd_eq_zero
#print axioms StatsLab.Cubature.integral_gaussian_pow
#print axioms StatsLab.Cubature.integral_gaussian2
#print axioms StatsLab.Cubature.T6.integrates_exactly
#print axioms StatsLab.Cubature.S20.integrates_exactly
#print axioms StatsLab.Cubature.GH5.integrates_exactly
#print axioms StatsLab.Wishart.thetaExcess_eq
#print axioms StatsLab.Wishart.covGain_eq_sum
#print axioms StatsLab.Disc.dilate_combination
#print axioms StatsLab.Disc.unique_maximizer_scaled
#print axioms StatsLab.Betting.hedged_sequence_valid
#print axioms StatsLab.EValues.fdr_le_of_selfConsistent
#print axioms StatsLab.PredictionPowered.tuned_weight_minimizes
#print axioms StatsLab.Quantile.quantile_deriv
#print axioms StatsLab.Cubature.sparse_node_bound
#print axioms StatsLab.Cubature.dense_node_needed
#print axioms StatsLab.Cubature.LP2.exact
#print axioms StatsLab.Cubature.LP2.weights_pos
#print axioms StatsLab.Cubature.LP2.nodes_in_ball
#print axioms StatsLab.Cubature.LP3.exact
#print axioms StatsLab.Cubature.LP3.weights_pos
#print axioms StatsLab.Cubature.LP3.nodes_in_ball
#print axioms StatsLab.Cubature.card_ge
#print axioms StatsLab.Cubature.min_card_eq
#print axioms StatsLab.Cubature.Stroud53.exact_mono
#print axioms StatsLab.Cubature.Stroud53.card_nodes
#print axioms StatsLab.Cubature.Stroud53.sum_weight
#print axioms StatsLab.Cubature.Stroud53.weight_pos
#print axioms StatsLab.Cubature.Stroud53.signPermClosed
#print axioms StatsLab.Kalman.joseph_posSemidef
#print axioms StatsLab.Kalman.joseph_eq_completed_square
#print axioms StatsLab.Kalman.gain_optimal
#print axioms StatsLab.Kalman.trace_gain_le
#print axioms StatsLab.Kalman.joseph_gain
#print axioms StatsLab.Kalman.update_decreases
#print axioms StatsLab.KalmanScalar.posterior_inv
#print axioms StatsLab.KalmanScalar.steady_unique
#print axioms StatsLab.KalmanScalar.riccati_iterate_dist
#print axioms StatsLab.KalmanScalar.tendsto_steady
#print axioms StatsLab.Sampling.trigPoly_eq_zero
#print axioms StatsLab.Sampling.trigPoly_eq_of_uniform
#print axioms StatsLab.Sampling.trigPoly_uniform_sharp
#print axioms StatsLab.Sampling.cos_alias
#print axioms StatsLab.Sampling.cos_fold
#print axioms StatsLab.Sparse.uncertainty
#print axioms StatsLab.Sparse.uncertainty_sum
#print axioms StatsLab.Sparse.dft_isometry
#print axioms StatsLab.Sparse.donoho_stark
#print axioms StatsLab.Sparse.sparse_unique
#print axioms StatsLab.Sparse.kernel_eq_zero_of_coherence
#print axioms StatsLab.Sparse.sparse_unique_of_coherence
#print axioms StatsLab.Materials.reuss_le_voigt
#print axioms StatsLab.Materials.two_phase_gap
#print axioms StatsLab.Materials.bounds_of_interval
#print axioms StatsLab.Materials.survival_series
#print axioms StatsLab.Materials.survival_scale
#print axioms StatsLab.Materials.survival_strengthQuantile
#print axioms StatsLab.Materials.strengthQuantile_ratio
#print axioms StatsLab.Reliability.cantelli
#print axioms StatsLab.Reliability.failure_le_of_reliability_index
#print axioms StatsLab.Orbit.hasDerivAt_meanMotion
#print axioms StatsLab.Orbit.meanMotion_convexOn
#print axioms StatsLab.Orbit.meanMotion_tangent_le
#print axioms StatsLab.Orbit.meanMotion_jensen
#print axioms StatsLab.Orbit.hasDerivAt_sma_radius
#print axioms StatsLab.Orbit.hasDerivAt_sma_speed
#print axioms StatsLab.Orbit.kepler_existsUnique
#print axioms StatsLab.Orbit.kepler_abs_sub_le
#print axioms StatsLab.Orbit.kepler_inverse_lipschitz
#print axioms StatsLab.Entry.hasDerivAt_velocity
#print axioms StatsLab.Entry.decel_le
#print axioms StatsLab.Entry.decel_peak
#print axioms StatsLab.Entry.velocity_peak
#print axioms StatsLab.Entry.decel_eq_peak_iff
#print axioms StatsLab.Entry.peakAltitude_sub
#print axioms StatsLab.Entry.heatFlux_le
#print axioms StatsLab.Entry.heatFlux_peak
#print axioms StatsLab.Chebotarev.det_ne_zero_of_residue
#print axioms StatsLab.Chebotarev.lacunary_eq_zero
#print axioms StatsLab.Chebotarev.det_pow_mul_ne_zero
#print axioms StatsLab.Chebotarev.chebotarev
#print axioms StatsLab.Chebotarev.chebotarev_finset
#print axioms StatsLab.Chebotarev.card_add_card_supp_le
#print axioms StatsLab.Chebotarev.exists_supp_eq
#print axioms StatsLab.Chebotarev.tao_uncertainty
#print axioms StatsLab.Chebotarev.tao_uncertainty_sharp
#print axioms StatsLab.Chebotarev.tao_uncertainty_dft

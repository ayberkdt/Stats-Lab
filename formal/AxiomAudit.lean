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
import StatsLabFormal.SuccessRun
import StatsLabFormal.GumPropagation
import StatsLabFormal.GaussianLimitState
import StatsLabFormal.RobustAffineSupport
import StatsLabFormal.ImportanceSampling
import StatsLabFormal.RocketEquation
import StatsLabFormal.TwoBodyConservation
import StatsLabFormal.RigidBodyEuler
import StatsLabFormal.KeplerIteration
import StatsLabFormal.SmaGradient
import StatsLabFormal.VirialKepler
import StatsLabFormal.EquilibriumFrequencySum
import StatsLabFormal.StationKeeping
import StatsLabFormal.NonlinearMeasurement
import StatsLabFormal.AvoidanceTiming
import StatsLabFormal.HoverGain
import StatsLabFormal.VelocityHold
import StatsLabFormal.VelocityTargeting
import StatsLabFormal.StationKeepingFloor
import StatsLabFormal.StationKeepingOrbit
import StatsLabFormal.StationKeepingPareto
import StatsLabFormal.StationKeepingSpiral
import StatsLabFormal.StationKeepingCertificate
import StatsLabFormal.StationKeepingImpulse
import StatsLabFormal.TensorErrors
import StatsLabFormal.SetsAndGroups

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
#print axioms StatsLab.SuccessRun.pow_le_iff_mul_log_le
#print axioms StatsLab.SuccessRun.pow_le_iff_ceil_le
#print axioms StatsLab.SuccessRun.sampleSize_isLeast
#print axioms StatsLab.SuccessRun.sampleSize_mono_confidence
#print axioms StatsLab.SuccessRun.sampleSize_mono_reliability
#print axioms StatsLab.SuccessRun.clopperPearson_le_iff
#print axioms StatsLab.SuccessRun.clopperPearson_antitone
#print axioms StatsLab.SuccessRun.binomCdf_zero
#print axioms StatsLab.SuccessRun.binomCdf_succ
#print axioms StatsLab.SuccessRun.binomCdf_antitone
#print axioms StatsLab.SuccessRun.passes_of_le
#print axioms StatsLab.Gum.covariance_linear
#print axioms StatsLab.Gum.covariance_matrix_form
#print axioms StatsLab.Gum.variance_linear
#print axioms StatsLab.Gum.variance_affine
#print axioms StatsLab.Gum.variance_linear_contributions
#print axioms StatsLab.Gum.variance_linear_uncorrelated
#print axioms StatsLab.Gum.variance_linear_indep
#print axioms StatsLab.Gum.covariance_sq_le
#print axioms StatsLab.Gum.sqrt_variance_linear_le
#print axioms StatsLab.Gum.sqrt_variance_linear_full
#print axioms StatsLab.Gum.variance_mean_uncorrelated
#print axioms StatsLab.FORM.Phi_strictMono
#print axioms StatsLab.FORM.Phi_neg
#print axioms StatsLab.FORM.gaussianReal_real_Iic
#print axioms StatsLab.FORM.map_inner_multivariateGaussian
#print axioms StatsLab.FORM.failure_prob_linear
#print axioms StatsLab.FORM.chance_constraint_iff
#print axioms StatsLab.FORM.hasoferLind_isLeast
#print axioms StatsLab.FORM.beta_smul
#print axioms StatsLab.FORM.map_inner_stdGaussian
#print axioms StatsLab.FORM.failure_prob_standard
#print axioms StatsLab.FORM.failure_prob_affine
#print axioms StatsLab.FORM.adjoint_norm_eq_of_cov_eq
#print axioms StatsLab.FORM.stdGaussian_ball_le
#print axioms StatsLab.FORM.stdGaussian_ball_lt
#print axioms StatsLab.Robust.ellipsoid_support
#print axioms StatsLab.Robust.box_support
#print axioms StatsLab.ImportanceSampling.gaussian_weight
#print axioms StatsLab.ImportanceSampling.gaussian_weight_prod
#print axioms StatsLab.ImportanceSampling.integral_weight
#print axioms StatsLab.ImportanceSampling.integral_sq_weight
#print axioms StatsLab.ImportanceSampling.variance_estimator
#print axioms StatsLab.ImportanceSampling.second_moment_ge
#print axioms StatsLab.ImportanceSampling.optProposal_integral
#print axioms StatsLab.ImportanceSampling.optProposal_support
#print axioms StatsLab.ImportanceSampling.optProposal_second_moment
#print axioms StatsLab.ImportanceSampling.optProposal_zero_variance
#print axioms StatsLab.Rocket.tsiolkovsky
#print axioms StatsLab.Rocket.deltaV_add
#print axioms StatsLab.Rocket.massRatio_eq
#print axioms StatsLab.Rocket.burnSpeed_thrust
#print axioms StatsLab.Rocket.burnSpeed_unique
#print axioms StatsLab.Rocket.burnAltitude_unique
#print axioms StatsLab.Rocket.burnSpeed_burnout
#print axioms StatsLab.Rocket.stageDeltaV_le
#print axioms StatsLab.Rocket.sum_stageDeltaV_le
#print axioms StatsLab.Rocket.stageLog_convexOn
#print axioms StatsLab.Rocket.stageLog_jensen
#print axioms StatsLab.Rocket.equal_split_optimal
#print axioms StatsLab.Rocket.equalStaging_mono
#print axioms StatsLab.Rocket.tendsto_equalStaging
#print axioms StatsLab.Rocket.energy_gain
#print axioms StatsLab.Rocket.oberth
#print axioms StatsLab.TwoBody.angMom_conserved
#print axioms StatsLab.TwoBody.energy_conserved
#print axioms StatsLab.TwoBody.lrl_conserved
#print axioms StatsLab.TwoBody.dot_lrl
#print axioms StatsLab.TwoBody.lrl_sq
#print axioms StatsLab.TwoBody.periapsis_le_radius
#print axioms StatsLab.TwoBody.radius_le_apoapsis
#print axioms StatsLab.TwoBody.radius_le_of_energy_neg
#print axioms StatsLab.TwoBody.radicand_eq
#print axioms StatsLab.TwoBody.radicand_nonneg
#print axioms StatsLab.TwoBody.ecc_sq
#print axioms StatsLab.TwoBody.periapsis_root
#print axioms StatsLab.TwoBody.apoapsis_root
#print axioms StatsLab.TwoBody.semiLatus_eq
#print axioms StatsLab.TwoBody.periapsis_le
#print axioms StatsLab.TwoBody.le_apoapsis
#print axioms StatsLab.TwoBody.periapsis_add_apoapsis
#print axioms StatsLab.TwoBody.sma_eq
#print axioms StatsLab.TwoBody.ecc_lt_one_iff
#print axioms StatsLab.TwoBody.escape_iff
#print axioms StatsLab.RigidBody.energy_conserved
#print axioms StatsLab.RigidBody.momentum_conserved
#print axioms StatsLab.RigidBody.transverse_conserved
#print axioms StatsLab.RigidBody.extreme_axis_bound
#print axioms StatsLab.RigidBody.linear_rate_pos_iff
#print axioms StatsLab.RigidBody.separatrix_solution
#print axioms StatsLab.RigidBody.separatrix_constants
#print axioms StatsLab.RigidBody.separatrix_near_spin
#print axioms StatsLab.RigidBody.intermediate_axis_unstable
#print axioms StatsLab.Kepler.keplerMap_lipschitz
#print axioms StatsLab.Kepler.iterate_error
#print axioms StatsLab.Kepler.iterate_error_from_M
#print axioms StatsLab.Kepler.kepler_lipschitz
#print axioms StatsLab.Kepler.kepler_mean_value
#print axioms StatsLab.Kepler.newton_error
#print axioms StatsLab.Kepler.abs_sin_taylor_le
#print axioms StatsLab.Kepler.newton_error_sharp
#print axioms StatsLab.Kepler.quadratic_iterate
#print axioms StatsLab.Kepler.newton_iterate_error
#print axioms StatsLab.Kepler.newton_error_from_M
#print axioms StatsLab.Kepler.newton_ratio_lt_one
#print axioms StatsLab.Kepler.newton_tendsto_from_M
#print axioms StatsLab.Orbit.hasDerivAt_sma_position
#print axioms StatsLab.Orbit.hasDerivAt_sma_velocity
#print axioms StatsLab.Virial.virial_deriv
#print axioms StatsLab.Virial.virial_deriv_kepler
#print axioms StatsLab.Virial.virial_integral
#print axioms StatsLab.Virial.virial_average_le
#print axioms StatsLab.Virial.virial_periodic
#print axioms StatsLab.EquilibriumFrequency.det_pencil
#print axioms StatsLab.EquilibriumFrequency.trace_effective
#print axioms StatsLab.EquilibriumFrequency.freq_sq_sum
#print axioms StatsLab.EquilibriumFrequency.freq_sq_sum_vacuum
#print axioms StatsLab.EquilibriumFrequency.freq_sq_lt
#print axioms StatsLab.EquilibriumFrequency.det_bound
#print axioms StatsLab.EquilibriumFrequency.middle_bound
#print axioms StatsLab.EquilibriumFrequency.trace_companion_sq
#print axioms StatsLab.EquilibriumFrequency.trace_cross_sq
#print axioms StatsLab.StationKeeping.mix_ratio
#print axioms StatsLab.StationKeeping.cost_min
#print axioms StatsLab.StationKeeping.root_exists
#print axioms StatsLab.StationKeeping.window
#print axioms StatsLab.StationKeeping.one_efold_regret
#print axioms StatsLab.StationKeeping.schedule_floor
#print axioms StatsLab.StationKeeping.schedule_floor_attained
#print axioms StatsLab.StationKeeping.exec_shortens
#print axioms StatsLab.StationKeeping.exec_fixed_point
#print axioms StatsLab.StationKeeping.exec_diverges
#print axioms StatsLab.StationKeeping.filtered_correction
#print axioms StatsLab.StationKeeping.filtered_rate_floor
#print axioms StatsLab.NonlinearMeasurement.second_moment_le
#print axioms StatsLab.NonlinearMeasurement.second_moment_attained
#print axioms StatsLab.NonlinearMeasurement.no_gain_helps
#print axioms StatsLab.NonlinearMeasurement.worst_ge
#print axioms StatsLab.NonlinearMeasurement.worst_gain
#print axioms StatsLab.NonlinearMeasurement.gain_optimal
#print axioms StatsLab.NonlinearMeasurement.gain_clipped
#print axioms StatsLab.NonlinearMeasurement.improves
#print axioms StatsLab.NonlinearMeasurement.split_bound
#print axioms StatsLab.NonlinearMeasurement.inflated_noise
#print axioms StatsLab.AvoidanceTiming.shortfall
#print axioms StatsLab.AvoidanceTiming.best_time
#print axioms StatsLab.AvoidanceTiming.best_time_no_margin
#print axioms StatsLab.AvoidanceTiming.std_tangent
#print axioms StatsLab.AvoidanceTiming.best_time_margin
#print axioms StatsLab.AvoidanceTiming.best_time_tracking
#print axioms StatsLab.AvoidanceTiming.mistiming
#print axioms StatsLab.HoverGain.energy_antitone
#print axioms StatsLab.HoverGain.stiffness_nonneg
#print axioms StatsLab.HoverGain.det_companion
#print axioms StatsLab.HoverGain.three_mean
#print axioms StatsLab.HoverGain.trace_ge
#print axioms StatsLab.HoverGain.gain_budget
#print axioms StatsLab.HoverGain.budget_attained
#print axioms StatsLab.HoverGain.no_passive_capture
#print axioms StatsLab.VelocityHold.pencil_zero
#print axioms StatsLab.VelocityHold.growing_mode
#print axioms StatsLab.VelocityHold.rate_le
#print axioms StatsLab.VelocityHold.assign_diagonal
#print axioms StatsLab.VelocityHold.assign
#print axioms StatsLab.VelocityHold.fastest
#print axioms StatsLab.VelocityHold.gain_gt
#print axioms StatsLab.VelocityHold.gain_attained
#print axioms StatsLab.VelocityHold.trace_sq
#print axioms StatsLab.VelocityHold.sphere_det
#print axioms StatsLab.VelocityTargeting.constant_deviation
#print axioms StatsLab.VelocityTargeting.two_coasts
#print axioms StatsLab.VelocityTargeting.coast_invertible
#print axioms StatsLab.VelocityTargeting.holdable_iff
#print axioms StatsLab.VelocityTargeting.error_ge
#print axioms StatsLab.VelocityTargeting.error_eq
#print axioms StatsLab.VelocityTargeting.axis_errors
#print axioms StatsLab.StationKeepingFloor.hasDerivAt_dawson
#print axioms StatsLab.StationKeepingFloor.exists_edge
#print axioms StatsLab.StationKeepingFloor.dawson_lt
#print axioms StatsLab.StationKeepingFloor.slope_abs_le
#print axioms StatsLab.StationKeepingFloor.slope_generator
#print axioms StatsLab.StationKeepingFloor.rate_ge
#print axioms StatsLab.StationKeepingFloor.band_eq
#print axioms StatsLab.StationKeepingFloor.band_ge
#print axioms StatsLab.StationKeepingFloor.error_fixed
#print axioms StatsLab.StationKeepingFloor.measured_fixed
#print axioms StatsLab.StationKeepingFloor.velocity_of_mode
#print axioms StatsLab.StationKeepingOrbit.hasDerivAt_size
#print axioms StatsLab.StationKeepingOrbit.size_period
#print axioms StatsLab.StationKeepingOrbit.size_pos
#print axioms StatsLab.StationKeepingOrbit.scaled_mode
#print axioms StatsLab.StationKeepingOrbit.clock_total
#print axioms StatsLab.StationKeepingOrbit.edge_unique
#print axioms StatsLab.StationKeepingOrbit.hasDerivAt_slope_edge
#print axioms StatsLab.StationKeepingOrbit.dual_ge
#print axioms StatsLab.StationKeepingOrbit.universal
#print axioms StatsLab.StationKeepingOrbit.envelope_ge
#print axioms StatsLab.StationKeepingOrbit.envelope_least
#print axioms StatsLab.StationKeepingOrbit.envelope_lag
#print axioms StatsLab.StationKeepingOrbit.envelope_bounds
#print axioms StatsLab.StationKeepingOrbit.defer
#print axioms StatsLab.StationKeepingPareto.cost_slope
#print axioms StatsLab.StationKeepingPareto.slope_mem
#print axioms StatsLab.StationKeepingPareto.outside
#print axioms StatsLab.StationKeepingPareto.band_cost
#print axioms StatsLab.StationKeepingPareto.front
#print axioms StatsLab.StationKeepingSpiral.exists_root
#print axioms StatsLab.StationKeepingSpiral.radial_generator
#print axioms StatsLab.StationKeepingSpiral.slope_le
#print axioms StatsLab.StationKeepingSpiral.slope_edge
#print axioms StatsLab.StationKeepingSpiral.outside_ge
#print axioms StatsLab.StationKeepingCertificate.push_le
#print axioms StatsLab.StationKeepingCertificate.floor_of_balance
#print axioms StatsLab.StationKeepingCertificate.ceiling_of_balance
#print axioms StatsLab.StationKeepingCertificate.long_run
#print axioms StatsLab.StationKeepingCertificate.final_price
#print axioms StatsLab.StationKeepingCertificate.bernstein_two
#print axioms StatsLab.StationKeepingCertificate.bernstein_three
#print axioms StatsLab.StationKeepingCertificate.interval_gain
#print axioms StatsLab.StationKeepingCertificate.wait_same
#print axioms StatsLab.StationKeepingCertificate.wait_error
#print axioms StatsLab.StationKeepingCertificate.noise_convex
#print axioms StatsLab.StationKeepingCertificate.two_modes
#print axioms StatsLab.StationKeepingCertificate.two_modes_across
#print axioms StatsLab.StationKeepingImpulse.continuous_dawson
#print axioms StatsLab.StationKeepingImpulse.dawson_mono
#print axioms StatsLab.StationKeepingImpulse.dawson_anti
#print axioms StatsLab.StationKeepingImpulse.integral_nonpos_of
#print axioms StatsLab.StationKeepingImpulse.level
#print axioms StatsLab.StationKeepingImpulse.most_above
#print axioms StatsLab.StationKeepingImpulse.window_least
#print axioms StatsLab.StationKeepingImpulse.fixed_least
#print axioms StatsLab.StationKeepingImpulse.trial_gain
#print axioms StatsLab.StationKeepingImpulse.outer_gain
#print axioms StatsLab.StationKeepingImpulse.share
#print axioms StatsLab.StationKeepingFixes.mean_after_fix
#print axioms StatsLab.StationKeepingFixes.floor_with_cost
#print axioms StatsLab.StationKeepingFixes.floor
#print axioms StatsLab.StationKeepingFixes.accuracy_floor
#print axioms StatsLab.StationKeepingFixes.ceiling
#print axioms StatsLab.StationKeepingFixes.beyond
#print axioms StatsLab.StationKeepingFixes.rise_right
#print axioms StatsLab.StationKeepingFixes.rise_left
#print axioms StatsLab.StationKeepingFixes.size_is_not_enough
#print axioms StatsLab.StationKeepingFixes.dual_step
#print axioms StatsLab.StationKeepingFixes.dual_floor
#print axioms StatsLab.StationKeepingFixes.centre_step
#print axioms StatsLab.StationKeepingFixes.mean_size
#print axioms StatsLab.TensorErrors.product_of_trains
#print axioms StatsLab.TensorErrors.truncation_errors_add
#print axioms StatsLab.TensorErrors.recurrence_error
#print axioms StatsLab.TensorErrors.second_kind_between
#print axioms StatsLab.TensorErrors.recurrence_error_size
#print axioms StatsLab.TensorErrors.goal_error
#print axioms StatsLab.TensorErrors.goal_error_size
#print axioms StatsLab.TensorErrors.error_from_residual
#print axioms StatsLab.TensorErrors.event_with_square_error
#print axioms StatsLab.TensorErrors.event_from_polynomial
#print axioms StatsLab.SetsAndGroups.multipliers_bound
#print axioms StatsLab.SetsAndGroups.no_solution
#print axioms StatsLab.SetsAndGroups.stays_in_ball
#print axioms StatsLab.SetsAndGroups.sum_in_ball
#print axioms StatsLab.SetsAndGroups.worst_force
#print axioms StatsLab.SetsAndGroups.worst_force_reached
#print axioms StatsLab.SetsAndGroups.barrier_not_crossed
#print axioms StatsLab.SetsAndGroups.never_unsafe
#print axioms StatsLab.SetsAndGroups.chance_of_unsafe
#print axioms StatsLab.SetsAndGroups.mean_after_steps
#print axioms StatsLab.SetsAndGroups.energy_of_parts
#print axioms StatsLab.SetsAndGroups.energy_of_positive_parts
#print axioms StatsLab.SetsAndGroups.length_of_product
#print axioms StatsLab.SetsAndGroups.square_of_product
#print axioms StatsLab.SetsAndGroups.turn_keeps_products
#print axioms StatsLab.SetsAndGroups.turn_of_product
#print axioms StatsLab.SetsAndGroups.jacobi_turns
#print axioms StatsLab.SetsAndGroups.jacobi_motions

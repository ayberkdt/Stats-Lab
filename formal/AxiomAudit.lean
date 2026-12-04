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

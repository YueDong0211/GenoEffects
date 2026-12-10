"""Read-only, method-aware evidence facets for method-library results.

No model is refitted and no composite score, effect from P, posterior error from
PIP, or causal/mechanistic conclusion is manufactured. Every displayed value is
copied from an existing finite scalar at its JSON Pointer. Missing/null values
remain not_evaluated. A reported computation is not a scientific pass.

Dimensions separate original-unit estimates/intervals, model-conditional sign
probabilities, test-family correction, held-out error, sensitivity/calibration,
descriptive support, mechanism and causal estimation. In particular, in-sample
fit and inner tuning error never qualify as held-out evaluation here.
"""
from __future__ import annotations

import copy
import math

from inference_contracts import get_contract

SCHEMA = 'oryvia.evidence_dimensions.v1'
DIMENSIONS = (
    ('effect_and_uncertainty', 'Effect and uncertainty',
     'Read the estimated quantity, its scale and the owning method interval. A small P value does not supply effect magnitude or practical importance.'),
    ('posterior_direction', 'Posterior direction and error',
     'Saved model-conditional sign/target probabilities or local false-sign error. These are not frequentist FDR, P values or independent replication.'),
    ('testing_and_multiplicity', 'Testing and multiplicity',
     'Read the tested null and declared family. BH/BY adjusted P values, FWER adjustments and posterior risks have different meanings; no observed FDR is inferred.'),
    ('held_out_prediction', 'Held-out prediction',
     'Only explicitly held-out evaluation fields enter this dimension. In-sample fit and inner tuning error are excluded. Predictive accuracy does not validate coefficient intervals.'),
    ('robustness_and_calibration', 'Sensitivity and calibration',
     'Reported deletion, resampling, prior/setting or explicit-truth calibration results retain their own unit and target. Numerical convergence alone is not robustness.'),
    ('descriptive_support', 'Design and descriptive support',
     'Counts, identifiable geometry or descriptive measurements support interpretation at their reported unit; they are not extra independent evidence or causal proof.'),
    ('mechanism', 'Mechanistic evidence',
     'This summary does not establish a biological mechanism from association, fit, annotation, enrichment, partial correlation or genomic distance.'),
    ('causal', 'Causal estimand and identification',
     'A declared causal model may report an estimated estimand. Identification still depends on study design and assumptions and is not established by fitting or adjustment.'),
)

# (dimension, path pattern rooted at the original library result, quantity,
#  unit convention, model conditional). Paths are permitted selectors only;
#  absent selectors never appear as purported evidence.
SPECS = {}


def _fields(methods, dimension, container, names, quantity, unit='source', conditional=False):
    for method in methods.split():
        for name in names.split():
            actual_unit = {'r_squared': 'dimensionless_R2', 'signed_cosine': 'dimensionless_cosine',
                'material_coverage': 'fraction', 'simultaneous_group_coverage': 'fraction',
                'relative_mse_reduction': 'fraction', 'coverage_all_repetitions': 'fraction',
                'coverage_mcse_by_repetition': 'fraction', 'valid_interval_fraction': 'fraction',
                'same_sign_fraction_given_valid': 'fraction', 'same_effect_sign': 'boolean',
                'valid_deletions': 'count', 'nonestimable_deletions': 'count',
                'rank_min': 'rank', 'rank_max': 'rank', 'draw_n': 'simulation_draw_count',
                'predictive_z': 'dimensionless_plugin_discrepancy',
                'log_score': 'log_predictive_density_in_reported_effect_unit',
                'CDF_supremum_error': 'CDF_probability_scale', 'DKW_bound': 'CDF_probability_scale'}.get(name, unit)
            SPECS.setdefault(method, []).append((dimension, container + '/' + name, quantity, actual_unit, conditional))


_fields('hypothesis_family', 'testing_and_multiplicity', '/analysis/rows/*', 'p_value adjusted_p_value', 'Declared-family raw and adjusted P values', 'probability')
_fields('hypothesis_family', 'testing_and_multiplicity', '/analysis/combination', 'p_value', 'Global-null Cauchy-reference tail approximation; not per-member correction', 'probability')

_fields('bayesian_joint bayesian_sparse', 'effect_and_uncertainty',
        '/analysis/rows/*', 'mean sd lower upper', 'model-conditional parameter summary', conditional=True)
_fields('regulatory_network', 'effect_and_uncertainty', '/analysis/rows/*',
        'mean sd lower upper', 'Gaussian conditional partial-correlation posterior', 'partial_correlation', True)
_fields('bayesian_horseshoe generalized_kinship', 'effect_and_uncertainty',
        '/analysis/rows/*', 'effect mean posterior_sd lower upper', 'model-conditional coefficient summary', conditional=True)
_fields('bayesian_joint', 'posterior_direction', '/analysis/rows/*',
        'prob_positive prob_negative', 'posterior coefficient sign probability', 'probability', True)
_fields('bayesian_joint', 'effect_and_uncertainty', '/analysis/hyperparameter_mixture/rows/*',
        'mean sd lower upper within_component_sd between_component_sd', 'finite-hyperprior Student-mixture effect and within/between-node uncertainty, not fixed-truth coverage', conditional=True)
_fields('bayesian_joint', 'posterior_direction', '/analysis/hyperparameter_mixture/rows/*',
        'prob_positive prob_negative', 'finite-hyperprior marginal sign probability', 'probability', True)
_fields('bayesian_joint', 'effect_and_uncertainty', '/analysis/effect_interval_bias_aware/rows/*',
        'center worst_case_bias_bound noise_standard_error_upper_bound pointwise_lower pointwise_upper simultaneous_lower simultaneous_upper',
        'fixed-design Gaussian bias-aware interval under explicit external coefficient and covariance bounds; inspect assumptions')
_fields('bayesian_joint', 'effect_and_uncertainty', '/analysis/effect_interval_reference/rows/*',
        'mean standard_error lower upper', 'separate full-design joint GLS pointwise t reference; inspect fixed/learned covariance and upstream selection conditions')
_fields('bayesian_joint', 'robustness_and_calibration', '/analysis/rows/*',
        'linear_resolution_diagonal cross_effect_response_l2 posterior_to_prior_scale_ratio',
        'fixed-hyperparameter standardized-coefficient shrinkage geometry, not measured bias or a coverage score', 'dimensionless_geometry', True)
_fields('bayesian_horseshoe', 'posterior_direction', '/analysis/rows/*',
        'probability_positive local_false_sign_rate', 'posterior sign probability / local false-sign rate as named', 'probability', True)
_fields('generalized_kinship regulatory_network', 'posterior_direction', '/analysis/rows/*',
        'probability_positive probability_above_delta', 'posterior sign or magnitude-threshold probability as named', 'probability', True)
_fields('bayesian_sparse', 'descriptive_support', '/analysis/rows/*', 'pip',
        'SuSiE candidate-group posterior inclusion, not sign error or causal probability', 'probability', True)
_fields('bayesian_sparse', 'descriptive_support', '/analysis/credible_sets/*', 'coverage min_abs_corr group_n',
        'native credible-set mass/purity/support as named; empirical set coverage not implied', 'source', True)

_fields('bayesian_gformula bayesian_causal_forest bayesian_mr_cause', 'effect_and_uncertainty',
        '/analysis/summary', 'mean median lower upper sd', 'declared exposure contrast parameter summary', conditional=True)
_fields('bayesian_gformula bayesian_causal_forest bayesian_mr_cause', 'causal',
        '/analysis/summary', 'mean lower upper', 'model estimate of declared causal estimand; identification not established', conditional=True)
_fields('bayesian_gformula bayesian_mr_cause', 'posterior_direction', '/analysis/summary',
        'prob_benefit prob_harm prob_equivalent', 'posterior probability relative to declared favorable direction and effect threshold', 'probability', True)
_fields('bayesian_causal_forest', 'posterior_direction', '/analysis/summary',
        'prob_positive', 'native posterior contrast positive-sign probability', 'probability', True)

_fields('ordinal_association', 'effect_and_uncertainty', '/analysis/rows/*',
        'beta standard_error ci_low ci_high', 'cumulative-link coefficient and Wald interval on recorded effect scale')
_fields('ordinal_association', 'effect_and_uncertainty', '/analysis/rows/*',
        'odds_ratio odds_ratio_ci_low odds_ratio_ci_high', 'logit-only cumulative odds ratio, not a probit exponentiation', 'odds_ratio')
_fields('ordinal_association', 'testing_and_multiplicity', '/analysis/rows/*', 'pvalue',
        'local unpenalized likelihood-ratio P value', 'probability')
_fields('ordinal_association', 'testing_and_multiplicity', '/analysis/rows/*', 'qvalue_bh_local_set',
        'BH adjusted P for declared local family; not probability of a false hypothesis', 'probability')
_fields('ordinal_association', 'testing_and_multiplicity', '/analysis/rows/*', 'pvalue_bonferroni_local_set',
        'Bonferroni FWER adjustment for declared local family, not FDR', 'probability')
_fields('hap_omnibus', 'effect_and_uncertainty', '/analysis/rows/*',
        'effect standard_error confidence_lower confidence_upper', 'pointwise category contrast under frozen covariance')
_fields('hap_omnibus', 'testing_and_multiplicity', '/analysis/tables/global_test/*',
        'pvalue', 'one-locus global partial-F P value; not a corrected across-locus result', 'probability')
_fields('honest_association', 'effect_and_uncertainty', '/analysis/tables/split_effects/*',
        'beta se ci_low ci_high', 'each split raw-covariate marginal effect; split intervals are not pooled')
_fields('honest_association', 'testing_and_multiplicity', '/analysis/rows/*',
        'p_aggregated', 'selected-family corrected split tests with declared quantile aggregation; not a posterior probability', 'probability')
_fields('honest_association', 'robustness_and_calibration', '/analysis/rows/*',
        'selection_frequency descriptive_sign_agreement validation_n',
        'descriptive split support/sign agreement with overlapping materials, not independent replication')
_fields('cohort_meta', 'effect_and_uncertainty', '/analysis/rows/*',
        'beta se ci_low ci_high', 'independent-cohort average association with modified Knapp-Hartung uncertainty')
_fields('cohort_meta', 'effect_and_uncertainty', '/analysis/rows/*',
        'tau_squared', 'between-cohort effect variance', 'squared_effect_units')
_fields('cohort_meta', 'testing_and_multiplicity', '/analysis/rows/*', 'p_value p_holm',
        'modified Knapp-Hartung test and Holm family adjustment as named; not FDR', 'probability')
_fields('carrier_comparison', 'effect_and_uncertainty', '/analysis/rows/*',
        'effect se lower upper', 'declared numeric carrier contrast or product interaction')
_fields('carrier_comparison', 'effect_and_uncertainty', '/analysis/rows/*/adjusted_score',
        'effect se lower upper', 'explicit numeric-score adjusted mean contrast, separate from raw ordering')
_fields('carrier_comparison', 'testing_and_multiplicity', '/analysis/rows/*',
        'q_value_bh', 'BH adjusted P across eligible declared interaction pairs; not observed FDR', 'probability')
_fields('carrier_comparison', 'descriptive_support', '/analysis/rows/*/raw_ordering',
        'probability_superiority cliff_delta', 'empirical carrier ordering, not adjusted or causal effect', 'dimensionless_empirical_ordering')
_fields('robust_loss', 'effect_and_uncertainty', '/analysis/rows/*',
        'effect beta', 'model-specific original-unit adjusted location/mean; loss targets can differ')
_fields('robust_loss', 'robustness_and_calibration', '/analysis/rows/*',
        'effect beta', 'same candidate under separately named OLS/Huber/Student-t loss, not recovered truth')
_fields('robust_loss', 'effect_and_uncertainty', '/analysis/rows/*/intervals/*',
        'beta se lower upper', 'OLS-only pointwise coefficient interval; no Huber/Student-t interval invented')

for _test in ('main', 'interaction', 'joint'):
    _fields('gxe_mixed', 'testing_and_multiplicity', '/analysis/rows/*/' + _test,
            'p_value q_value_bh', 'Gaussian frozen-shape F test / within-test-family BH adjusted P as named', 'probability')
_fields('gxe_mixed', 'effect_and_uncertainty', '/analysis/rows/*/environment_effects/*',
        'beta se lower upper', 'observed-environment original-unit conditional marker slope')
_fields('gxe_mixed', 'effect_and_uncertainty', '/analysis/rows/*/environment_contrasts/*',
        'beta se ci_low ci_high', 'declared environment-a minus environment-b slope contrast')
_fields('gxe_mixed', 'testing_and_multiplicity', '/analysis/rows/*/environment_contrasts/*',
        'p_value p_holm', 'pointwise contrast test or declared environment-contrast Holm family adjustment as named', 'probability')
_fields('variant_set multitrait_set', 'testing_and_multiplicity', '/analysis/rows/*',
        'pvalue pvalue_adjusted', 'set/kernel test and actual declared family adjustment; inspect correction context, not automatically FDR', 'probability')
_fields('variant_set multitrait_set', 'descriptive_support', '/analysis/rows/*',
        'statistic testing_family_n', 'set statistic/family size, not effect magnitude')

_fields('nested_stacking calibrated_prediction', 'held_out_prediction',
        '/analysis/metrics', 'rmse mae r_squared', 'pooled explicitly outer/test-held prediction error; R2 may be negative', 'phenotype')
for _learner in ('baseline', 'pipeline'):
    _fields('pipeline_validation', 'held_out_prediction', '/analysis/metrics/' + _learner,
            'rmse mae r_squared', 'outer-held original-unit prediction error for the named pipeline/baseline', 'phenotype')
for _learner in ('baseline', 'ridge'):
    _fields('phenotype_validation', 'held_out_prediction', '/analysis/summary/' + _learner,
            'rmse mae r_squared', 'outer-held original-unit prediction error for the named fixed-panel learner', 'phenotype')
_fields('calibrated_prediction', 'held_out_prediction', '/analysis/test_evaluation',
        'material_coverage simultaneous_group_coverage mean_width',
        'test outcome coverage/width at declared material or whole-group target; not coefficient coverage', 'phenotype')
_fields('calibrated_prediction', 'descriptive_support', '/analysis/calibration',
        'unit_n', 'number of independent calibration units, not total group records', 'count')
_fields('calibrated_prediction', 'descriptive_support', '/analysis/calibration',
        'rank', 'actual marginal or PAC finite-sample order-statistic rank; m+1 denotes an unbounded interval', 'rank')
_fields('calibrated_prediction', 'descriptive_support', '/analysis/calibration',
        'q', 'absolute-residual calibration threshold', 'phenotype')
_fields('calibrated_prediction', 'descriptive_support', '/analysis/calibration',
        'status unit coverage_mode', 'actual interval state, calibration unit or declared coverage mode', 'source_state_label')
_fields('calibrated_prediction', 'descriptive_support', '/analysis/calibration',
        'alpha calibration_failure_probability', 'prespecified future miscoverage alpha and optional PAC calibration-sample failure target delta; neither is an observed significance P value', 'fraction')
_fields('calibrated_prediction', 'robustness_and_calibration', '/analysis/calibration',
        'achieved_failure_bound', 'iid-unit binomial upper bound on calibration-sample failure to achieve future coverage; zero for an unbounded interval, not evidence of finite precision or a posterior confidence score', 'fraction')
_fields('nested_stacking', 'robustness_and_calibration', '/analysis/marker_selection_frequency/*',
        'frequency', 'outer-refit inclusion frequency, not PIP or independent replication', 'fraction')
_fields('sparse_calibration', 'robustness_and_calibration', '/analysis/summary_rows/*',
        'coverage_all_repetitions coverage_mcse_by_repetition valid_interval_fraction mean_bias_given_valid',
        'fixed-truth coefficient coverage/failure/bias by independent simulation repetition, not a pass declaration')
_fields('diffusion_validation', 'held_out_prediction', '/analysis/summary',
        'rmse baseline_rmse', 'declared held-node transductive prediction under independent fixed graph')
_fields('diffusion_validation', 'held_out_prediction', '/analysis/rows/*',
        'rmse mae baseline_rmse relative_mse_reduction', 'per-signal held-node prediction and relative MSE reduction as named')

_fields('posterior_value', 'effect_and_uncertainty', '/analysis/rows/*',
        'posterior_mean lower_tail_quantile lower_tail_mean expected_excess expected_shortfall',
        'saved marginal posterior decision quantity in original effect units', conditional=True)
_fields('posterior_value', 'posterior_direction', '/analysis/rows/*', 'prob_exceeding_target',
        'saved posterior threshold exceedance; not frequentist discovery control', 'probability', True)
_fields('list_risk', 'posterior_direction', '/analysis/rows/*',
        'mean_direction_risk_envelope mean_target_risk_envelope',
        'saved posterior mean-risk sensitivity envelope; not BH q or independent-model vote', 'probability', True)
_fields('list_risk', 'posterior_direction', '/analysis/rows/*',
        'expected_direction_errors_envelope expected_target_failures_envelope',
        'saved posterior expected-count sensitivity envelope; not independent observed errors', 'expected_count', True)
_fields('posterior_check', 'descriptive_support', '/analysis/rows/*',
        'CDF_supremum_error DKW_bound posterior_mean_MCSE target_probability_MCSE draw_n',
        'numerical simulation-CDF check per saved posterior; not biological calibration')
_fields('ranking_sensitivity', 'robustness_and_calibration', '/analysis/summary/*',
        'top_k_frequency rank_min rank_max', 'finite preference-grid sensitivity with fractional ties, not posterior membership')
_fields('response_similarity', 'descriptive_support', '/analysis/rows/*',
        'signed_cosine raw_rms_difference rms_difference_a_minus_b', 'geometry of commensurate saved mean profiles, not posterior difference probability')

_fields('categorical_association', 'effect_and_uncertainty', '/analysis/summary',
        'estimate ci_low ci_high', 'entered-table conditional/discordance odds ratio and exact interval as recorded', 'odds_ratio')
_fields('categorical_association', 'effect_and_uncertainty', '/analysis/summary',
        'event_proportion_difference_A_minus_B', 'entered-table descriptive proportion difference, not adjusted population risk', 'proportion_difference')
_fields('categorical_association', 'testing_and_multiplicity', '/analysis/analysis/tests/*',
        'pvalue', 'explicitly selected 2x2 test under its recorded convention; no cross-table correction', 'probability')
_fields('functional_evidence', 'descriptive_support', '/analysis/term_rows/*',
        'fold_enrichment', 'annotation/background-dependent over-representation, not a genetic effect or mechanism', 'enrichment_ratio')
_fields('functional_evidence', 'descriptive_support', '/analysis/term_rows/*',
        'N n K k', 'actual unique-gene universe/candidate/term/overlap counts as named', 'gene_count')
_fields('functional_evidence', 'testing_and_multiplicity', '/analysis/term_rows/*',
        'p_value q_value', 'hypergeometric test and actual BH/BY term-family adjusted P as named; gene-sampling assumptions remain', 'probability')
_fields('functional_evidence', 'testing_and_multiplicity', '/analysis/parameters',
        'adjustment family_size', 'actual source-declared term-family correction label and family size', 'source_family_metadata')
_fields('stress_response', 'effect_and_uncertainty', '/analysis/summary',
        'mean_change mean_favorable_change', 'measured paired cohort mean change, not a genetic or causal coefficient')
_fields('stress_response', 'effect_and_uncertainty', '/analysis/summary/bootstrap/intervals/*',
        'lower upper', 'paired-material bootstrap percentile interval for the named cohort quantity')
_fields('environment_structure', 'descriptive_support', '/analysis/sample_metrics/*',
        'mean deviation_rmse', 'measured response descriptor, not an adjusted genetic effect')
_fields('environment_structure', 'descriptive_support', '/analysis/sample_metrics/*',
        'slope', 'material response slope against same-unit observed environmental mean index', 'dimensionless_response_slope')
_fields('environment_structure', 'descriptive_support', '/analysis/sample_metrics/*',
        'ecovalence', 'sum of squared interaction deviations', 'squared_source')
_fields('sample_identity', 'descriptive_support', '/analysis/summary',
        'sample_n variant_n pair_n', 'technical input/pair support, not biological identity probability', 'count')
_fields('conditional_joint', 'effect_and_uncertainty', '/analysis/final/joint_effects/*',
        'beta se lower upper', 'selected observed-design joint coefficient; adaptive selection uncertainty not integrated')
_fields('conditional_joint', 'testing_and_multiplicity', '/analysis/final/joint_effects/*',
        'p_value', 'selected-model conditional t P, not globally selective FWER/FDR', 'probability')
_fields('bayesian_phylogeny', 'effect_and_uncertainty', '/analysis/rows/*',
        'mean median lower upper', 'tree-conditioned root-location or Brownian-rate posterior as named', conditional=True)
_fields('bayesian_selection', 'effect_and_uncertainty', '/analysis/summary',
        'mean median lower upper', 'discrete-prior temporal selection posterior, not cross-sectional selection proof', conditional=True)
_fields('bayesian_selection', 'robustness_and_calibration', '/analysis/prior_sensitivity/*',
        'mean_difference_from_primary', 'declared alternative-prior sensitivity of the temporal selection estimate')
_fields('carrier_comparison', 'robustness_and_calibration', '/analysis/rows/*/deletion_sensitivity',
        'valid_deletions nonestimable_deletions same_sign_fraction_given_valid effect_min_given_valid effect_max_given_valid',
        'fixed-covariance material deletion only; no REML/prior/selection refit')
_fields('carrier_comparison', 'robustness_and_calibration', '/analysis/tables/fixed_covariance_deletions/*',
        'effect same_effect_sign', 'each original-material deletion under fixed covariance, not an independent replicate')
_fields('cohort_meta', 'robustness_and_calibration', '/analysis/tables/leave_one_cohort/*',
        'training_beta predictive_z log_score', 'leave-one-cohort refit and conditional plug-in discrepancy; no P-value calibration inferred')
_fields('measurement_sensitivity', 'robustness_and_calibration', '/analysis/summary/*',
        'projector_overlap_mean max_angle_deg_mean rank_rmse_mean top_k_weighted_overlap_mean',
        'declared measurement-perturbation simulation summaries, not new biological observations')
_fields('pair_identifiability', 'descriptive_support', '/analysis/pairs/*/geometry',
        'residual_pair_rank residual_degrees_of_freedom conditional_information_a_given_b conditional_information_b_given_a',
        'OLS design information and support, not effect magnitude or power')


def _escape(value):
    return str(value).replace('~', '~0').replace('/', '~1')


def _resolve(root, pattern):
    """Yield only existing source scalars, JSON pointers and nearest row context."""
    parts = pattern.strip('/').split('/')
    def walk(value, index, pointer, context):
        if index == len(parts):
            yield pointer, value, context
            return
        part = parts[index]
        if part == '*':
            if isinstance(value, list):
                for i, child in enumerate(value):
                    yield from walk(child, index+1, pointer+'/'+str(i), child if isinstance(child, dict) else context)
            elif isinstance(value, dict):
                for key, child in value.items():
                    yield from walk(child, index+1, pointer+'/'+_escape(key), child if isinstance(child, dict) else context)
            return
        if isinstance(value, dict) and part in value:
            child = value[part]
            yield from walk(child, index+1, pointer+'/'+_escape(part), value)
    yield from walk(root, 0, '', {})


def _scalar(value):
    return isinstance(value, (str, bool, int)) or isinstance(value, float) and math.isfinite(value)


def _unit(root, context, convention):
    if convention == 'squared_source':
        value = _unit(root, context, 'source')
        return '(' + value + ')^2' if not value.startswith('unit_not_reported') else value
    if convention not in ('source', 'phenotype'):
        return convention
    analysis = root.get('analysis', {})
    model = analysis.get('model', {}) if isinstance(analysis.get('model', {}), dict) else {}
    scopes = (analysis.get('summary', {}), analysis, model.get('data_definition', {}),
              analysis.get('config', {}), analysis.get('parameters', {}))
    for scope in ((context,) + scopes if convention == 'source' else scopes):
        if isinstance(scope, dict):
            for key in ('scale', 'effect_scale', 'unit', 'estimate_unit', 'effect_unit', 'outcome_unit'):
                if isinstance(scope.get(key), str) and scope[key]:
                    return scope[key]
    return 'unit_not_reported_in_selected_source_fields'


def summarize_evidence(method_id, result, max_per_dimension=12):
    """Copy traceable facets from a library result without changing its contents.

    A bounded preview never changes a family denominator or filters a numerical
    analysis. available_value_n counts present scalars; omitted_value_n records
    display truncation only. Nulls/nonfinite/missing data are never replaced by 0.
    """
    if not isinstance(result, dict):
        raise ValueError('Evidence dimensions require the original method-library result object')
    if result.get('method_id', method_id) != method_id:
        raise ValueError('Evidence method ID must match the owning library result')
    if isinstance(max_per_dimension, bool) or not isinstance(max_per_dimension, int) or not 1 <= max_per_dimension <= 100:
        raise ValueError('Evidence preview limit must be an integer from 1 to 100')
    analysis = result.get('analysis', {})
    is_effect_interval = method_id == 'sparse_calibration' and analysis.get('schema') == 'oryvia.effect_interval_calibration.v1'
    contract = analysis['inference_contract'] if is_effect_interval else get_contract(method_id)
    groups = {key: {'id': key, 'title': title, 'status': 'not_evaluated',
        'description': description, 'evidence': [], 'available_value_n': 0, 'omitted_value_n': 0}
        for key, title, description in DIMENSIONS}
    groups['effect_and_uncertainty']['description'] += ' Method interval scope: ' + contract['interval_type']
    groups['testing_and_multiplicity']['description'] += ' Method family: ' + contract['multiplicity']
    groups['causal']['description'] += ' Unestablished scope: ' + contract['validation_not_established']
    specs = list(SPECS.get(method_id, []))
    if is_effect_interval:
        unit = analysis['receipt']['effect_unit']
        specs = [('effect_and_uncertainty', '/analysis/rows/*/'+k, contract['interval_type'], unit, False)
                 for k in ('lower','upper')]
        specs.extend(('effect_and_uncertainty','/analysis/rows/*/'+k,quantity,'boolean',False)
                     for k,quantity in (('includes_zero','Randomized membership of the point mass at zero.'),
                                        ('whole_real_line','True for an unbounded set containing all real values.')))
        specs.append(('descriptive_support','/analysis/receipt/target_groups','Number of declared target groups.','count',False))
        specs.append(('descriptive_support','/analysis/receipt/reference_groups','Number of exchangeable reference groups.','count',False))
    for field in ('sample_n', 'analysis_n', 'material_n', 'n_complete', 'n_input',
                  'training_n', 'calibration_n', 'test_n', 'family_size'):
        specs.append(('descriptive_support', '/analysis/summary/'+field,
            'count at the source-reported analysis role; not automatically independent replication', 'count', False))
    seen = set()
    for dimension, pattern, quantity, convention, conditional in specs:
        group = groups[dimension]
        for path, value, context in _resolve(result, pattern):
            if value is None or not _scalar(value) or (dimension, path) in seen:
                continue
            seen.add((dimension, path)); group['available_value_n'] += 1
            if len(group['evidence']) >= max_per_dimension:
                group['omitted_value_n'] += 1
                continue
            identifiers = {key: copy.deepcopy(context[key]) for key in (
                'marker_id', 'pattern', 'trait', 'model', 'status', 'category',
                'reference', 'set_id', 'test', 'correction', 'testing_family_n',
                'sample_id', 'split_id', 'estimand', 'direction', 'effect_delta',
                'confidence_level', 'credible_mass', 'environment', 'environment_a',
                'environment_b', 'term_id', 'feature_id', 'heldout_cohort', 'parameter',
                'term', 'family_size', 'inference', 'inference_reference', 'interval_scope',
                'interval_method', 'scale', 'id', 'group') if key in context and _scalar(context[key])}
            group['evidence'].append({'path': path, 'value': copy.deepcopy(value),
                'quantity': quantity, 'unit': _unit(result, context, convention),
                'context': identifiers})
            group['status'] = 'model_conditional' if conditional or group['status'] == 'model_conditional' else 'observed_computed'
    # No runtime field, package convergence flag, enrichment or network output
    # promotes the mechanism facet or validates causal identification.
    return {'schema': SCHEMA, 'method_id': method_id,
        'calculation_status': copy.deepcopy(result.get('status', 'not_reported')),
        'estimand': contract['estimand'], 'analysis_unit': contract['analysis_unit'],
        'interval_definition': contract['interval_type'],
        'multiplicity_definition': contract['multiplicity'],
        'definition_sha256': contract['definition_sha256'],
        'dimensions': list(groups.values()),
        'boundaries': ['No overall score or evidence ranking is calculated.',
            'Only existing selected output fields are copied; an unselected or missing field is not_evaluated in this summary, not proof the method cannot calculate it.',
            'observed_computed describes a reported calculation; model_conditional describes its fitted-model scope. Neither status means passed, calibrated, important or causal.',
            'P values do not identify effect magnitude or the probability a hypothesis is true.',
            'Posterior sign error, PIP, BH/BY adjusted P, FWER and held-out prediction answer different questions.',
            'An exposure-effect posterior is not proof of identification; mechanism is not established by these output summaries.'],
        'reference_urls': ['https://www.amstat.org/asa/files/pdfs/P-ValueStatement.pdf']}

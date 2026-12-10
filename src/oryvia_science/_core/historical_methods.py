"""Question-oriented access to validated analyses and explicitly scoped history.

No path from a request is opened. Existing fits and candidate ranks are immutable.
"""
from __future__ import annotations
import copy, csv, hashlib, itertools, json, math, re
from pathlib import Path
import numpy as np
from numeric_result import legacy_json_value as plain
import bayesian_joint as _bayes_joint
import bayesian_sparse as _bayes_sparse
import bayesian_causal_forest as _bayes_forest
import bayesian_evolution as _bayes_evolution
import conditional_joint as _conditional_joint
import spectral_signal as _spectral_signal
import matched_filter as _matched_filter
import ordinal_association as _ordinal_association
import hap_omnibus as _hap_omnibus
import phenotype_validation as _phenotype_validation
from complete_registry import modules as _complete_modules, registered_example as _complete_example
COMPLETE_MODULES = _complete_modules()

SCHEMA='oryvia.historical_methods.v1'
SOURCE=Path(__file__).resolve().parent
CONFIG_KEYS={
 'bayesian_gformula':{'method','estimand','interactions','credible_mass','effect_delta','outcome_unit','direction','design','preexposure_rationale','exposure_definition','population_label'},
 'bayesian_mr_cause':{'pval_thresh','credible_mass','q_alpha','q_beta','seed','timeout','direction','effect_delta'},
 'functional_evidence':{'alpha','adjustment','background_scope','ambiguous_mapping','min_term_size','max_term_size','ontologies','evidence_codes'},
 'pair_identifiability':{'max_pairs','max_work_units'},
 'categorical_association':{'design','methods','sampling_design','confidence_level','optimization_points','pooled'},
 'posterior_value':{'posterior_tail_probability'},
 'list_risk':{'list_risk_compact'},
 'posterior_check':{'posterior_check_draws','posterior_check_eta','posterior_check_top_n','posterior_check_seed'},
 'response_geometry':{'commensurate_scale_confirmed','traits','subspace_centering'},
 'sign_state_agreement':{'traits'},
 'response_similarity':{'commensurate_scale_confirmed','traits','patterns','models','max_pairs','centering'},
 'ranking_sensitivity':{'top_k','grid_steps','max_weight_sets'},
 'phenotype_graph':{'standardize','commensurate_scale_confirmed','graph','filter','tau_selection','tau','taus'},
 'environment_structure':{'comparable_confirmed','selected_environments','display_dimensions','conditional_slope_se'},
 'stress_response':{'control_trait','stress_trait','unit','phenotype','comparable_confirmed','direction','yield_indices','yield_like_confirmed','ratio_scale_confirmed','bootstrap_replicates','confidence_level','seed','env_intensity','env_intensity_unit','prediction_intensities'},
 'measurement_sensitivity':{'analysis','measurement_sd','noise_scales','replicates','seed','row_bootstrap','confidence_level','selected_traits','pca_components','standardize','control_trait','stress_trait','unit','phenotype','comparable_confirmed','direction','top_k'},
 'population_structure':{'diploid_dosage_confirmed','distance','min_pair_n','min_group_n','nj','max_pair_marker_evaluations'},
 'domestication_simulation':{'p0','N','generations','replicates','s','h','seed','bottleneck','quantiles','keep_trajectories'},
 'sample_identity':{'enabled','max_pairs','max_comparisons','dosage_tolerance'},
}
CONFIG_KEYS.update({
 'bayesian_joint':set(_bayes_joint.CONFIG_KEYS),
 'bayesian_sparse':set(_bayes_sparse.CONFIG_KEYS),
 'bayesian_causal_forest':set(_bayes_forest.CONFIG_KEYS),
 'bayesian_phylogeny':set(_bayes_evolution.PHYLOGENY_CONFIG_KEYS),
 'bayesian_selection':set(_bayes_evolution.SELECTION_CONFIG_KEYS),
 'conditional_joint':set(_conditional_joint.CONFIG_KEYS),
 'spectral_signal':set(_spectral_signal.CONFIG_KEYS),
 'matched_filter':set(_matched_filter.CONFIG_KEYS),
 'ordinal_association':set(_ordinal_association.CONFIG_KEYS),
 'hap_omnibus':set(_hap_omnibus.CONFIG_KEYS),
 'phenotype_validation':set(_phenotype_validation.CONFIG_KEYS),
})
CONFIG_KEYS.update({key: set(module.CONFIG_KEYS) for key, module in COMPLETE_MODULES.items()})
SHAPE_REFERENCES=[
 {'title':'SciPy: cosine distance','url':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cosine.html','supports':'Signed cosine dissimilarity; geometric comparison, not a significance statistic.'},
 {'title':'Roy O, Vetterli M (2007). The effective rank: A measure of effective dimensionality','url':'https://infoscience.epfl.ch/bitstreams/2907ab8a-23f5-481d-bb07-1d56a3f3511f/download','supports':'Exponentiated Shannon entropy of normalized singular values.'},
 {'title':'Martinsson PG, Tropp JA (2020). Randomized numerical linear algebra: Foundations and algorithms','url':'https://www.tropp.caltech.edu/books/MT20-Randomized-Numerical-arXiv-v3.pdf','supports':'Stable rank as squared Frobenius norm divided by squared spectral norm; no randomized algorithm is executed here.'},
 {'title':'Python numeric functions and exact rational representation','url':'https://docs.python.org/3.12/library/math.html','supports':'Accurate summation, scaled Euclidean norms, frexp/ldexp representation and explicit floating-point range errors.'},
 {'title':'Python fractions: exact representation of admitted floating-point values','url':'https://docs.python.org/3.12/library/fractions.html','supports':'Exact rational mean fallback when a finite input sum overflows although its average is representable.'},
 {'title':'NumPy floating-point limits','url':'https://numpy.org/doc/stable/reference/generated/numpy.finfo.html','supports':'Normal/subnormal floating-point representation limits; numeric range status is distinct from a statistical threshold.'},
]
SHAPE_FORMULAS = [{'id': 'profile.cosine',
  'latex': 'c_{ab}=\\frac{\\mu_a^\\top\\mu_b}{\\|\\mu_a\\|_2\\|\\mu_b\\|_2},\\quad '
           'd_{\\mathrm{shape}}=\\sqrt{2(1-c_{ab})}',
  'meaning': 'Signed shape comparison on explicitly commensurate coordinates. A zero vector has no direction.',
  'symbols': {'a,b': 'candidate profiles within the same saved model',
              'mu_a,mu_b': 'R-vectors of comparable saved means, optionally centered as explicitly selected',
              'c_ab': 'signed cosine; undefined for zero norm',
              'd_shape': 'Euclidean distance between unit-direction vectors'},
  'units': 'Cosine and shape distance dimensionless.',
  'assumptions': ['Coordinates must share estimand and commensurate effect units.',
                  'Profile centering changes the descriptive target; signs are retained.'],
  'reference_urls': ['https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cosine.html']},
 {'id': 'profile.amplitude',
  'latex': 'A_h=\\|\\mu_h\\|_2/\\sqrt{R},\\quad \\Delta A_{ab}=A_a-A_b,\\quad '
           'd_{\\mathrm{raw}}=\\|\\mu_a-\\mu_b\\|_2/\\sqrt R',
  'meaning': 'Amplitude and raw profile difference retain the declared effect unit.',
  'symbols': {'R': 'number of selected comparable conditions',
              'mu_h': 'saved mean-effect profile for candidate h',
              'A_h': 'root mean squared amplitude',
              'Delta A_ab': 'signed amplitude difference a minus b',
              'd_raw': 'root mean squared profile difference'},
  'units': 'A, Delta A and d_raw retain the common effect unit.',
  'assumptions': ['Only complete aligned profiles compared within a saved model.',
                  'Posterior covariance of profile differences is not supplied.'],
  'reference_urls': ['https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cosine.html']},
 {'id': 'matrix.erank',
  'latex': 'p_i=\\sigma_i/\\sum_j\\sigma_j,\\quad r_{\\mathrm{eff}}=\\exp(-\\sum_{i:p_i>0}p_i\\log p_i)',
  'meaning': 'Roy–Vetterli entropy rank uses singular values, not squared singular values; descriptive, not '
             'selected factor count.',
  'symbols': {'M': 'complete candidate by condition mean-profile matrix in one saved model',
              'sigma_i': 'singular values of M, after the selected centering',
              'p_i': 'normalized singular values, not squared singular values',
              'r_eff': 'exponentiated Shannon entropy'},
  'units': 'Rank is dimensionless; common rescaling of M leaves it unchanged.',
  'assumptions': ['Nonzero matrix; zero singular values contribute zero to entropy.',
                  'Descriptive spectral dimension, not a learned number of biological pathways.'],
  'reference_urls': ['https://infoscience.epfl.ch/bitstreams/2907ab8a-23f5-481d-bb07-1d56a3f3511f/download']},
 {'id': 'matrix.participation',
  'latex': 'e_i=\\sigma_i^2/\\sum_j\\sigma_j^2,\\quad r_{\\mathrm{energy}}=1/\\sum_i e_i^2',
  'meaning': 'Energy participation dimension is separately named and reported; no new biological axes are '
             'declared.',
  'symbols': {'sigma_i': 'singular values of the same complete profile matrix',
              'e_i': 'normalized squared singular-value energy',
              'r_energy': 'inverse concentration of those energies'},
  'units': 'Dimensionless effective energy dimension.',
  'assumptions': ['Nonzero total singular-value energy.',
                  'Distinct from entropy rank, which normalizes unsquared singular values.'],
  'reference_urls': ['https://www.tropp.caltech.edu/books/MT20-Randomized-Numerical-arXiv-v3.pdf']},
 {'id': 'matrix.stable_rank',
  'latex': 'r_{\\mathrm{stable}}=\\|M\\|_F^2/\\|M\\|_2^2=\\sum_i\\sigma_i^2/\\sigma_1^2',
  'meaning': 'Stable rank describes spectral concentration; the name does not imply resampling stability of '
             'biological candidates.',
  'symbols': {'M': 'complete profile matrix under the selected centering',
              '||M||_F': 'Frobenius norm',
              '||M||_2': 'spectral norm, equal to largest singular value sigma_1',
              'r_stable': 'squared Frobenius-to-spectral norm ratio'},
  'units': 'Dimensionless and invariant to common nonzero rescaling.',
  'assumptions': ['M must be nonzero.',
                  'Stable rank is a numerical concentration statistic, not bootstrap stability.'],
  'reference_urls': ['https://www.tropp.caltech.edu/books/MT20-Randomized-Numerical-arXiv-v3.pdf']},
 {'id': 'profile.scaled_representation',
  'latex': r'\bar m_h=R^{-1}\sum_r m_{hr},\quad \mu_h\in\{m_h,m_h-\bar m_h\mathbf1\},\quad '
           r's_h>0,\quad z_h=\mu_h/s_h,\quad A_h=s_h\|z_h\|_2/\sqrt R,\quad '
           r's=\max_hs_h,\quad \widetilde M_h=(s_h/s)z_h,\quad \sigma_i(M)=s\sigma_i(\widetilde M),\quad '
           r'\log|sf|=\log s+\log|f|',
  'meaning': 'Positive numerical rescaling preserves the declared geometric target. Norms are computed on scaled vectors before restoring physical units. Pairwise differences use their own maximum absolute scale when subtraction is representable, so a large common baseline does not erase a small difference. The original representable coordinates are retained in the export.',
  'symbols': {'m_h': 'original saved mean profile; profile_mean is its coordinate average m_bar_h. The explicit centering option chooses mu_h=m_h or mu_h=m_h-m_bar_h times the all-ones vector',
              's_h': 'profile_scale; maximum absolute compared coordinate when representable. If centering overflows a coordinate, maximum absolute original mean and z_h=(original_mean-profile_mean)/s_h evaluated in scaled units',
              'z_h': 'mean_relative_to_profile_scale in profile_values',
              '||z_h||_2': 'l2_norm_relative_to_profile_scale; physical L2 norm need not be representable for RMS to be representable',
              's': 'matrix_scale; largest profile_scale within one saved model',
              'sigma_i(tilde M)': 'singular_value_relative_to_matrix_scale',
              'f': 'relative multiplier for a physical output, including raw_rms_difference_relative_to_comparison_scale; pair comparison_scale is the corresponding nonnegative scale',
              '*_numeric_status': 'finite: representable nonzero value; zero: zero in retained floating-point representation, not evidence of a biologically zero effect; overflow/underflow: physical restoration exceeds float range and scalar is null',
              '*_log_abs': 'natural logarithm of absolute physical value in the declared numeric unit, available for nonzero relative factors even when physical restoration overflows/underflows; null for computed zero',
              'rescaling_underflow_entries': 'number of nonzero compared coordinates rounded to zero in the common-scale SVD matrix; makes matrix_status=rescaling_underflow and analysis status=partial'},
  'units': 'Scales and restored values retain the declared common effect unit; scaled coordinates and relative singular values are dimensionless. Log absolute values refer to that numeric unit and change under a unit conversion.',
  'assumptions': ['Finite input means are required; the saved profile mean uses accurate summation with an exact binary-rational fallback if the intermediate sum overflows. An unrepresentable nonzero mean is rejected explicitly.',
                  'The zero profile uses scale zero and zero relative coordinates, with direction undefined.',
                  'The displayed rank is conditional on represented input values; when a nonzero coordinate is lost by common scaling, spectral summaries are partial and are not an exact rank certificate for the original matrix.',
                  'Numeric range statuses do not introduce a data-dependent scientific threshold or denoise profiles.'],
  'reference_urls': ['https://docs.python.org/3.12/library/math.html', 'https://docs.python.org/3.12/library/fractions.html', 'https://numpy.org/doc/stable/reference/generated/numpy.finfo.html']}]

def digest(value):
 return hashlib.sha256(json.dumps(plain(value),ensure_ascii=False,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def _catalog_contracts(data):
 """Describe existing adapters; never probe, install, fit or infer readiness.

 Allowed payload fields are not all required. The owning validator remains the
 authority for conditional dimensions, designs and numerical constraints.
 """
 modules = {**COMPLETE_MODULES, 'bayesian_joint': _bayes_joint,
   'bayesian_sparse': _bayes_sparse, 'bayesian_causal_forest': _bayes_forest,
   'conditional_joint': _conditional_joint, 'spectral_signal': _spectral_signal,
   'matched_filter': _matched_filter, 'ordinal_association': _ordinal_association,
   'hap_omnibus': _hap_omnibus, 'phenotype_validation': _phenotype_validation}
 core = json.loads((SOURCE/'runtime_r.lock.json').read_text(encoding='utf-8'))
 extra = json.loads((SOURCE/'runtime_bayesian.lock.json').read_text(encoding='utf-8'))
 versions = {p['package']: p['version'] for lock in (core, extra) for p in lock['packages']}
 profiles = {'core_python': {'runtime': 'Python', 'installation': 'base', 'packages': {},
   'capability_endpoint': None}, 'reference_only': {'runtime': None,
   'installation': 'none', 'packages': {}, 'capability_endpoint': None}}
 for package, profile, endpoint, installation in (
   ('mashr','core_r_mashr','/api/runtime-capabilities','windows_core_r'),
   ('rMVP','core_r_rmvp','/api/workflow-tools','windows_core_r'),
   ('susieR','optional_r_susie','/api/bayesian-runtime/susieR','optional_bayesian'),
   ('bcf','optional_r_bcf','/api/bayesian-runtime/bcf','optional_bayesian'),
   ('MCMCglmm','optional_r_mcmcglmm','/api/bayesian-runtime/MCMCglmm','optional_bayesian'),
   ('horseshoe','optional_r_horseshoe','/api/bayesian-runtime/horseshoe','optional_bayesian'),
   ('GHS','optional_r_ghs','/api/bayesian-runtime/GHS','optional_bayesian')):
  profiles[profile] = {'runtime': 'R', 'installation': installation,
    'packages': {package: versions[package]}, 'lock_file': 'runtime_r.lock.json' if installation=='windows_core_r' else 'runtime_bayesian.lock.json',
    'capability_endpoint': endpoint, 'library_policy': 'application_private',
    'unix_policy': 'install_platform_native_R_and_locked_packages'}
 # CAUSE uses its dedicated installer and exact version check, not the Bayesian lock.
 from cause_mr import CAUSE_VERSION
 profiles['optional_r_cause'] = {'runtime':'R','installation':'optional_cause',
   'packages':{'cause':CAUSE_VERSION,'loo':'2.4.1'},'capability_endpoint':'/api/runtime-capabilities',
   'library_policy':'application_private','version_source':'cause_mr.CAUSE_VERSION'}
 native = {'bayesian_sparse':'optional_r_susie','bayesian_causal_forest':'optional_r_bcf',
   'bayesian_mr_cause':'optional_r_cause','generalized_kinship':'optional_r_mcmcglmm',
   'bayesian_horseshoe':'optional_r_horseshoe','regulatory_network':'optional_r_ghs',
   'matched_signal':'core_r_mashr','joint_contrasts':'core_r_mashr'}
 saved = set('posterior_recovery material_influence posterior_value list_risk posterior_check response_geometry sign_state_agreement response_similarity ranking_sensitivity matched_signal joint_contrasts subgroup_support annotation_discrimination'.split())
 families = {'bayesian_mr_cause':'paired_summary','functional_evidence':'annotation_background',
   'bayesian_gformula':'individual_causal','bayesian_causal_forest':'individual_causal',
   'bayesian_phylogeny':'tree_and_traits','bayesian_selection':'temporal_allele_counts',
   'domestication_simulation':'simulation_parameters','categorical_association':'count_table',
   'matched_filter':'profiles_template_noise','diffusion_validation':'external_graph_holdout',
   'multiobjective_loss':'aligned_prediction_evaluation',
   'coalescent_laplace':'neutral_block_candidate_models',
   'fixed_graph_risk':'unbiased_profiles_external_graph_sampling_covariance',
   'regional_colocalization':'aligned_regional_quantitative_summary_effects',
   'hypothesis_family':'complete_declared_cross_analysis_test_manifest',
   'regional_annotation':'coordinates_and_annotation','cohort_meta':'independent_cohort_summary',
   'honest_association':'raw_dosage_and_independent_materials',
   'calibrated_prediction':'raw_training_calibration_test_or_frozen_model'}
 requirements = {
   'bayesian_gformula':['binary_exposure','continuous_outcome','pre_exposure_adjustment_set','declared_intervention_and_design'],
   'bayesian_causal_forest':['binary_exposure','continuous_outcome','pre_exposure_adjustment_set','declared_intervention_and_design'],
   'bayesian_mr_cause':['paired_beta_se','allele_harmonization','same_assembly','ld_sets_and_provenance','population_and_sample_overlap'],
   'functional_evidence':['eligible_tested_background','species_and_id_namespace','annotation_release','mapping_policy'],
   'gxe_mixed':['material_environment_alignment','repeated_observation_design','comparable_phenotype_unit'],
   'generalized_kinship':['declared_outcome_family','material_kinship_alignment','observation_ids'],
   'variant_set':['diploid_dosage','variant_alleles_and_build','prespecified_sets'],
   'multitrait_set':['prespecified_sets','comparable_traits','trait_covariance_policy'],
   'pipeline_validation':['unselected_input_panel','training_only_preprocessing','independent_outer_evaluation'],
   'nested_stacking':['unselected_input_panel','training_only_preprocessing','independent_outer_evaluation','whole_group_inner_and_outer_holdout_if_grouped','declared_prediction_risk_target'],
   'honest_association':['unselected_input_panel','independent_materials','fixed_marginal_effect_definition','gaussian_marginal_model','discovery_validation_separation'],
   'calibrated_prediction':['unselected_input_panel','training_calibration_test_separation','declared_exchangeable_units','matching_marker_units_encoding_and_assembly','frozen_model_for_new_materials'],
   'phenotype_validation':['raw_observed_covariates','training_only_preprocessing','independent_outer_evaluation'],
   'robust_loss':['independent_materials','continuous_outcome'],
   'distribution_shift':['group_and_reference_labels','exchangeability_for_permutation'],
   'cohort_meta':['independent_cohorts_and_overlap_provenance','unshrunk_additive_beta_and_sampling_se','same_trait_unit_estimand_and_assembly','forward_reference_allele_harmonization','prespecified_unselected_feature_panel'],
   'diffusion_validation':['independent_external_graph','commensurate_signals','prespecified_heldout_nodes'],
   'regulatory_network':['gaussian_observation_model','feature_alignment','positions_and_rationale_for_distance'],
   'sign_state_agreement':['two_matched_posterior_settings','same_estimand_and_scale'],
   'response_geometry':['commensurate_effects','multiple_traits'],
   'response_similarity':['commensurate_effects','multiple_traits'],
   'matched_filter':['fixed_template_source','noise_covariance_source'],
   'bayesian_phylogeny':['rooted_tree_positive_branches','tip_alignment','trait_and_branch_units'],
   'bayesian_selection':['temporal_allele_copy_counts','declared_diploid_effective_size'],
   'sparse_calibration':['explicit_simulation_truth','declared_noise_model'],
   'multiobjective_loss':['aligned_evaluation_rows','declared_evaluation_stage','shared_outcome_unit','explicit_preference_sources_if_used'],
   'coalescent_laplace':['callable_neutral_blocks_with_explicit_sampling_model','declared_backward_rates_and_clock','block_sampling_and_ascertainment_declarations'],
   'fixed_graph_risk':['unbiased_unshrunk_profiles','aligned_external_fixed_graph','sampling_covariance_and_source','commensurate_units','prespecified_candidate_family','independent_matched_repeat_if_used'],
   'hypothesis_family':['complete_planned_family','valid_marginal_pvalues','family_defined_without_results','prespecified_weights_if_combining'],
   'regional_colocalization':['complete_shared_variant_panel','same_assembly_forward_alleles','unshrunk_quantitative_effects_sampling_se','independent_studies','explicit_effect_prior_variances','single_causal_variant_scope'],
   'carrier_comparison':['binary_carrier_columns','declared_numeric_or_ordered_scale']}
 automatic = {
   'bayesian_joint':('training_only_predictive_score',['ridge_lambda','kinship_h2']),
   'bayesian_sparse':('training_only_prediction_loss',['L']),
   'conditional_joint':('decreasing_gaussian_bic',['selected_signals']),
   'hap_omnibus':('reduced_null_reml',['kinship_h2']),
   'gxe_mixed':('null_reml_additional_optimizer_starts',['variance_components']),
   'pipeline_validation':('nested_training_fold_prediction_loss',['top_k','ridge_lambda']),
   'nested_stacking':('inner_out_of_fold_prediction_risk',['simplex_prediction_weights','declared_candidate_library_weights']),
   'honest_association':('discovery_only_empirical_bayes',['discovery_prior','lfsr_based_discovery_selection']),
   'calibrated_prediction':('proper_training_inner_oof_risk_and_independent_calibration',['simplex_prediction_weights','calibration_score_order_statistic']),
   'carrier_comparison':('reduced_null_reml_51_point_grid',['kinship_h2']),
   'robust_loss':('training_fold_mae',['huber_c','student_df']),
   'distribution_shift':('label_blind_pooled_distance_median',['bandwidth']),
   'cohort_meta':('restricted_maximum_likelihood',['tau_squared']),
   'diffusion_validation':('training_node_inner_validation',['tau']),
   'fixed_graph_risk':('declared_finite_grid_same_data_covariance_corrected_risk',['tau'])}
 import crossdisciplinary_lab as crossdisc
 import phenotype_graph as phenotype_graph_definitions
 import categorical_association as categorical_definitions
 definition_owners={
  'response_geometry':(crossdisc.FORMULAS['response_geometry'],crossdisc.REFERENCES),
  'sign_state_agreement':(crossdisc.FORMULAS['sign_state_agreement'],crossdisc.REFERENCES),
  'phenotype_graph':(phenotype_graph_definitions.FORMULAS,phenotype_graph_definitions.REFERENCES),
  'bayesian_phylogeny':(_bayes_evolution.PHYLOGENY_FORMULAS,_bayes_evolution.REFERENCES[:2]),
  'bayesian_selection':(_bayes_evolution.SELECTION_FORMULAS,_bayes_evolution.REFERENCES[2:]),
  'response_similarity':(SHAPE_FORMULAS,SHAPE_REFERENCES),
  'categorical_association':(categorical_definitions.FORMULAS,categorical_definitions.REFERENCES),
 }
 for m in data['methods']:
  ident=m['id']; history=m['status'].startswith('historical_'); module=modules.get(ident)
  # Executable modules own the definitions shown before a run. The static
  # catalogue owns navigation/history, but must not hide later equations or
  # references used by an implemented method.
  if m.get("callable") and ident in CONFIG_KEYS:
   m["allowed_config_keys"] = sorted(CONFIG_KEYS[ident])
  if module is not None and not history:
   for field in ('FORMULAS','REFERENCES'):
    if hasattr(module,field):m[field.lower()]=copy.deepcopy(getattr(module,field))
  if ident in definition_owners and not history:
   # Some owners expose more than one method or a dictionary of definitions.
   # Match each runtime definition explicitly, keeping catalogue-only sources.
   formulas,owner_references=definition_owners[ident]
   m['formulas']=copy.deepcopy(formulas)
   references=copy.deepcopy(owner_references)
   reference_key=lambda r:r.get('url') or r.get('doi') or r.get('id') or json.dumps(r,sort_keys=True)
   known={reference_key(r) for r in references}
   for reference in m.get('references',[]):
    if reference_key(reference) not in known:
     references.append(copy.deepcopy(reference));known.add(reference_key(reference))
   m['references']=references
  if ident=='bayesian_joint':
   # The validator owns executable keys and optional mathematical definitions.
   import joint_bias_aware
   m['references']=copy.deepcopy(module.REFERENCES)+[copy.deepcopy(r) for r in joint_bias_aware.REFERENCES if r['id'] not in {v['id'] for v in module.REFERENCES}]
  if ident=='conditional_joint':
   m['formulas']=copy.deepcopy(module.FORMULAS)+copy.deepcopy(module.PROJECTION_FORMULAS)
   m['optional_inference']={'projection_reference':{'enabled_by_default':False,
     'config_key':'projection_reference','interval_type':'pointwise_frequentist_t',
     'scope':'Complete prespecified input panel, independent errors, full rank and positive residual degrees of freedom; user-declared outcome-independent admitted design.'}}
  profile='reference_only' if history else native.get(ident,'core_python')
  m['required_profile']=profile
  conditional=[]
  if ident=='adjusted_association':conditional=[{'when':'association_model=FarmCPU','profile':'core_r_rmvp'}]
  elif ident in {'posterior_recovery','material_influence'}:conditional=[{'when':'bayes_backend=mashr','profile':'core_r_mashr'}]
  elif ident=='sparse_calibration':conditional=[{'when':'models includes bayesian_horseshoe','profile':'optional_r_horseshoe'}]
  m['dependency_requirements']={'profile':profile,'conditional_profiles':conditional,
    'availability':None,'availability_evaluated':False,'automatic_installation':False}
  m['required_inputs']=copy.deepcopy(m.get('inputs',[]))
  from method_input_contracts import payload_keys as input_payload_keys
  declared_keys,declared_source=input_payload_keys(ident,module) if m.get('callable') else (None,None)
  m['input_schema']={'kind':'reference_only' if history else families.get(ident,'saved_result' if ident in saved else 'original_measurements'),
    'descriptions_source':'inputs','prerequisite_codes':requirements.get(ident,[]),
    'allowed_payload_keys':sorted(declared_keys) if declared_keys is not None else None,
    'payload_keys_source':declared_source,
    'validation':'owning_method_validator','allowed_keys_are_not_required_fields':True}
  mode=m.get('config_template',{}).get('mode')
  policy={'modes':['default','manual','data_driven'] if ident in automatic and mode is not None else [],
    'mode_field':'mode' if ident in automatic and mode is not None else None,
    'default_config_source':'config_template','editable_keys':sorted(CONFIG_KEYS[ident]) if ident in CONFIG_KEYS else copy.deepcopy(m.get('allowed_config_keys',[])),
    'origin':m.get('parameter_origin') or m.get('i18n',{}).get('en',{}).get('parameter_note') or None,
    'automatic_scope':{'applies_to_mode':'data_driven','selection':automatic[ident][0],'parameters':automatic[ident][1]} if ident in automatic else None,
    'automatic_scope_is_exhaustive':False}
  if ident in automatic:
   policy['default_data_driven_equivalent']=ident in {'distribution_shift','cohort_meta','pipeline_validation'}
   policy['always_learned_parameters']=[]
  if ident in {'distribution_shift','pipeline_validation'}:
   policy['equivalent_modes']=[['default','data_driven']]
   policy['automatic_scope'].update(applies_to_mode='default_or_data_driven',applies_to_modes=['default','data_driven'])
  if ident=='pipeline_validation':
   policy['mode_difference']={'default':'Declared/default grids with nested training-fold selection.',
    'data_driven':'Same grids, validator and selection procedure as default; no additional optimizer.',
    'manual':'Explicit top_k and ridge_lambda become one-candidate grids; outer validation remains.'}
  if ident=='hap_omnibus':
   # Default also accepts a fixed h; data_driven rejects that override.
   # Do not advertise unconditional interchangeability of the two validators.
   policy['conditional_equivalent_modes']=[{'modes':['default','data_driven'],
    'when':'No supplied kinship, or kinship_h2=null_reml with the same grid_points.',
    'exception':'Default permits an explicit fixed kinship_h2; data_driven requires null_reml when kinship is supplied.'}]
   policy['automatic_scope'].update(applies_to_mode='conditional',applies_to_modes=['default','manual','data_driven'],
    condition='Kinship is supplied and kinship_h2=null_reml; no variance component is learned when kinship is absent or h is fixed.')
  if ident in {'nested_stacking','calibrated_prediction'}:
   learned=['simplex_prediction_weights']
   if ident=='calibrated_prediction':learned.append('calibration_score_order_statistic')
   policy['always_learned_parameters']=learned
   policy['automatic_scope'].update(applies_to_mode='all',applies_to_modes=['default','manual','data_driven'],parameters=learned)
   policy['candidate_library_by_mode']={'default':'Four fixed reference learners; weights are fitted from training-only inner OOF predictions.',
    'manual':'Explicit user candidate library; its weights are still fitted from training-only inner OOF predictions.',
    'data_driven':'Expand the declared top_k and ridge_lambda grids into candidates; fit weights by the same inner OOF procedure.'}
   policy['not_automatically_selected']=['prediction_risk_objective','split_units','candidate_grid_bounds','outer_test_winner']
   if ident=='calibrated_prediction':policy['not_automatically_selected']+=['alpha','coverage_mode','exchangeability_assumption','calibration_failure_probability']
  if ident=='cohort_meta':
   policy['modes']=['default','data_driven']
   policy['equivalent_modes']=[['default','data_driven']]
   policy['automatic_scope']['applies_to_mode']='all'
   policy['automatic_scope']['applies_to_modes']=['default','data_driven']
   policy['always_learned_parameters']=['tau_squared']
  if ident=='adjusted_association':
   policy.update({'modes':['default','manual','data_driven'],'mode_field':'parameter_mode',
    'automatic_scope':{'applies_to_mode':'data_driven','selection':'genotype_only_broken_stick_and_null_reml',
      'parameters':['pc_count','MLM_null_variance']},
    'not_automatically_selected':['association_model','encoding','qc_cutoffs','fdr','effect_direction','effect_delta','ld_threshold'],
    'validation_source':'association_encoding.resolve_parameter_strategy'})
  m['parameter_policy']=policy
  m['continuation']={'input_reuse':'saved_result' if ident in saved else 'method_specific_inputs',
    'workflow_bundle':ident in {'response_geometry','sign_state_agreement'},
    'bundle_schema':'workflow_supplement.METHODS' if ident in {'response_geometry','sign_state_agreement'} else None,
    'automatic_execution':False,'outputs':copy.deepcopy(m.get('outputs')),
    'linked_workflow':m['status']=='existing_workflow'}
 data['runtime_profiles']=profiles
 data['workflow_bundle_methods']=['posterior_resolution','response_geometry','sign_state_agreement']
 data['requirements_schema']='oryvia.method_requirements.v1'
 return data


def catalog():
 from inference_contracts import attach_catalog_contracts
 from descriptive_formulas import attach_definitions
 return attach_catalog_contracts(_catalog_contracts(attach_definitions(json.loads((SOURCE/'historical_methods_catalog.json').read_text(encoding='utf-8')))))

def _integer(value,name,lo,hi):
 if isinstance(value,bool):raise ValueError(name+' must be an integer')
 try:number=float(value)
 except (TypeError,ValueError):raise ValueError(name+' must be an integer')
 if not math.isfinite(number) or int(number)!=number or not lo<=number<=hi:raise ValueError(name+f' must be in [{lo},{hi}]')
 return int(number)

def response_similarity(result,config=None):
 """Describe shape within each saved setting and continuous spectral dimension."""
 from crossdisciplinary_lab import normalize_rows
 from io_tables import _finite_mean
 def scaled_number(scale,factor):
  """Represent a product only after scaling; retain range loss explicitly."""
  if scale==0 or factor==0:return {'value':0.,'status':'zero','log_abs':None}
  log_abs=math.log(scale)+math.log(abs(factor))
  sm,se=math.frexp(scale);fm,fe=math.frexp(factor)
  try:value=math.ldexp(sm*fm,se+fe)
  except OverflowError:return {'value':None,'status':'overflow','log_abs':log_abs}
  return {'value':value if value else None,'status':'finite' if value else 'underflow','log_abs':log_abs}
 cfg=dict(config or {})
 allowed={'commensurate_scale_confirmed','traits','patterns','models','max_pairs','centering'}
 if set(cfg)-allowed:raise ValueError('Unknown response comparison settings: '+', '.join(sorted(set(cfg)-allowed)))
 if cfg.get('commensurate_scale_confirmed') is not True:raise ValueError('Confirm comparable effect units and estimand before comparing profiles')
 rows,source=normalize_rows(result)
 if not rows:raise ValueError('Saved posterior means are required')
 def choose(key,present):
  value=cfg.get(key)
  if value is None:return sorted(present)
  if not isinstance(value,list) or not value or any(not isinstance(v,str) or not v for v in value) or len(value)!=len(set(value)) or not set(value)<=present:raise ValueError(key+' must be unique available identifiers')
  return value
 traits=choose('traits',{r['trait'] for r in rows});patterns=choose('patterns',{r['pattern'] for r in rows});models=choose('models',{r['model'] for r in rows})
 if not 2<=len(traits)<=128:raise ValueError('Select 2 to 128 comparable conditions')
 if len(patterns)>10000 or len(models)>8:raise ValueError('At most 10,000 patterns and eight settings are supported')
 subset=[r for r in rows if r['trait'] in traits and r['pattern'] in patterns and r['model'] in models]
 if len({(r['scale_id'],r['estimand_id']) for r in subset})!=1:raise ValueError('Use one comparable effect scale and estimand')
 centering=cfg.get('centering','none')
 if centering not in ('none','profile'):raise ValueError('centering must be none or profile')
 budget=_integer(cfg.get('max_pairs',50000),'max_pairs',1,250000)
 grouped={}
 for r in subset:grouped.setdefault((r['model'],r['pattern']),{})[r['trait']]=r
 excluded=[]; matrices={}; profile_rows=[];numeric_issues=[]
 for (model,pattern),rs in sorted(grouped.items()):
  missing=[t for t in traits if t not in rs]
  if missing:excluded.append({'model':model,'pattern':pattern,'reason':'incomplete_selected_profile','missing_traits':missing});continue
  mu=np.array([rs[t]['mean'] for t in traits],dtype=float)
  mean=_finite_mean(mu.tolist(),'saved profile mean')
  with np.errstate(over='ignore',invalid='ignore'):raw_x=mu-mean if centering=='profile' else mu.copy()
  if np.isfinite(raw_x).all():
   magnitude=float(np.max(np.abs(raw_x)))
   x=raw_x/magnitude if magnitude else np.zeros_like(raw_x)
  else:
   # A centred coordinate can exceed float range even though RMS is finite.
   # Keep the centred vector in units of the finite original maximum instead.
   magnitude=float(np.max(np.abs(mu)))
   x=mu/magnitude-mean/magnitude
  norm=math.hypot(*x)
  rms=scaled_number(magnitude,norm/math.sqrt(len(traits)))
  matrices.setdefault(model,[]).append({'pattern':pattern,'relative':x,'scale':magnitude,'norm_relative':norm,'rms':rms,'raw':raw_x})
  profile_rows.append({'model':model,'pattern':pattern,'condition_n':len(traits),'profile_mean':mean,
   'rms':rms['value'],'rms_numeric_status':rms['status'],'rms_log_abs':rms['log_abs'],
   'profile_scale':magnitude,'l2_norm_relative_to_profile_scale':norm,'shape_defined':norm>0,'centering':centering})
 total_pairs=sum(len(v)*(len(v)-1)//2 for v in matrices.values())
 if total_pairs>budget:raise ValueError(f'{total_pairs} profile pairs exceed max_pairs={budget}; explicitly choose fewer patterns or increase the documented budget')
 pairs=[];spectra=[];dimensions=[];values=[]
 for model,profiles in sorted(matrices.items()):
  for profile in profiles:
   for i,t in enumerate(traits):
    raw=profile['raw'][i]
    value=scaled_number(profile['scale'],float(profile['relative'][i]))
    # Keep an already representable centred value, including small coordinates
    # that would be lost when divided by a much larger profile scale.
    if math.isfinite(raw):value={'value':float(raw),'status':'finite' if raw else 'zero','log_abs':math.log(abs(raw)) if raw else None}
    values.append({'model':model,'pattern':profile['pattern'],'trait':t,'mean_in_comparison':value['value'],
     'mean_in_comparison_numeric_status':value['status'],'mean_in_comparison_log_abs':value['log_abs'],
     'mean_relative_to_profile_scale':float(profile['relative'][i]),'profile_scale':profile['scale']})
  for pa,pb in itertools.combinations(profiles,2):
   a,b=pa['relative'],pb['relative'];na,nb=pa['norm_relative'],pb['norm_relative']
   cosine=float(np.clip((a/na)@(b/nb),-1,1)) if na>0 and nb>0 else None
   scale=max(pa['scale'],pb['scale'])
   fa,fb=(pa['scale']/scale,pb['scale']/scale) if scale else (0.,0.)
   with np.errstate(over='ignore',invalid='ignore'):raw_diff=pa['raw']-pb['raw']
   if np.isfinite(raw_diff).all():
    distance_scale=float(np.max(np.abs(raw_diff)))
    diff=raw_diff/distance_scale if distance_scale else np.zeros_like(raw_diff)
   else:distance_scale=scale;diff=fa*a-fb*b
   distance_relative=math.hypot(*diff)/math.sqrt(len(traits))
   dist=scaled_number(distance_scale,distance_relative)
   if pa['rms']['value'] is not None and pb['rms']['value'] is not None:
    difference=scaled_number(1.,pa['rms']['value']-pb['rms']['value'])
   else:difference=scaled_number(scale,(fa*na-fb*nb)/math.sqrt(len(traits)))
   pairs.append({'model':model,'pattern_a':pa['pattern'],'pattern_b':pb['pattern'],'signed_cosine':cosine,'cosine_distance':1-cosine if cosine is not None else None,
     'shape_distance':math.sqrt(max(0,2*(1-cosine))) if cosine is not None else None,'rms_a':pa['rms']['value'],'rms_b':pb['rms']['value'],
     'rms_a_numeric_status':pa['rms']['status'],'rms_b_numeric_status':pb['rms']['status'],
     'rms_difference_a_minus_b':difference['value'],'rms_difference_numeric_status':difference['status'],'rms_difference_log_abs':difference['log_abs'],
     'raw_rms_difference':dist['value'],'raw_rms_difference_numeric_status':dist['status'],'raw_rms_difference_log_abs':dist['log_abs'],
     'raw_rms_difference_relative_to_comparison_scale':distance_relative,'comparison_scale':distance_scale,
     'shape_status':'defined' if cosine is not None else 'zero_profile_has_no_direction'})
  scale=max((p['scale'] for p in profiles),default=0.)
  A=np.array([p['relative']*(p['scale']/scale) if scale else p['relative'] for p in profiles])
  lost=sum(int(np.count_nonzero((p['raw']!=0)&(row==0))) for p,row in zip(profiles,A))
  if lost:numeric_issues.append({'model':model,'operation':'common_scale_svd','status':'rescaling_underflow','nonzero_entries_lost':lost})
  s=np.linalg.svd(A,compute_uv=False) if scale else np.zeros(min(A.shape))
  total=float(s.sum());energy=float(s@s); q=s/total if total else np.zeros_like(s);e=s*s/energy if energy else np.zeros_like(s)
  tol=np.finfo(float).eps*max(A.shape)*(s[0] if len(s) else 0.)
  positive=q>0
  dimensions.append({'model':model,'pattern_n':len(profiles),'condition_n':len(traits),'numerical_rank':int((s>tol).sum()),
     'entropy_effective_rank':float(np.exp(-q[positive]@np.log(q[positive]))) if total else None,
     'energy_participation_dimension':float(1/(e@e)) if energy else None,
     'stable_rank':float(energy/(s[0]**2)) if energy else None,'matrix_status':'rescaling_underflow' if lost else 'nonzero' if energy else 'zero_matrix',
     'rescaling_underflow_entries':lost,'centering':centering,'rank_tolerance_relative_to_matrix_scale':float(tol),'matrix_scale':scale})
  for i,sv in enumerate(s):
   absolute=scaled_number(scale,float(sv))
   spectra.append({'model':model,'index':i+1,'singular_value_relative_to_matrix_scale':float(sv),
    'singular_value':absolute['value'],'singular_value_numeric_status':absolute['status'],'singular_value_log_abs':absolute['log_abs'],
    'singular_share':float(q[i]),'energy_share':float(e[i])})
 return plain({'status':'partial' if numeric_issues else 'complete','rows':pairs,'profile_rows':profile_rows,'profile_values':values,'dimension_rows':dimensions,'spectrum_rows':spectra,'excluded':excluded,'numerical_issues':numeric_issues,
  'traits':traits,'centering':centering,'source_kind':source,'formulas':SHAPE_FORMULAS,'references':SHAPE_REFERENCES,
  'scope':'Saved posterior mean profiles within each model setting; descriptive distances and dimensions. No posterior probability of pairwise differences, denoised truth, causal effect or new rank.',
  'parameter_origin':{'centering':'Explicit choice: none retains shared mean; profile compares deviations from each profile mean.','max_pairs':'Compute/output budget; no statistical threshold.',
   'numerical_representation':'Scale vectors before norms and SVD; multiply scale only for reported physical values. A physical value outside float range retains its log absolute value, scale and relative value with an explicit status. Common-scale matrix underflow makes the analysis partial; no precision threshold is learned.'}})

def _tables(analysis):
 tables={}
 def walk(obj,path=''):
  if isinstance(obj,dict):
   for key,value in obj.items():walk(value,(path+'__'+key).strip('_'))
  elif isinstance(obj,list) and obj and all(isinstance(r,dict) for r in obj):
   # Keep only actual tabular records, not formula/reference metadata.
   if not any(token in path for token in ('references','formulas','methods','parameters')):tables[path]=obj
 walk(analysis)
 return tables

def _functional_tables(analysis):
 """Expose flat gene/term/mapping tables; exact source remains in input.json."""
 tables={'functional_terms':[], 'candidate_annotations':[], 'term_members':[],
         'tested_background':[], 'identifier_mapping':[], 'annotation_exclusions':[],
         'excluded_terms':[], 'annotation_source':[]}
 candidates=set(analysis['background']['candidate_genes'])
 for row in analysis['term_rows']:
  identity={k:row[k] for k in ('term_id','term_name','ontology')}
  scalar={k:v for k,v in row.items() if not isinstance(v,(dict,list))}
  tables['functional_terms'].append({**scalar,'candidate_gene_ids':';'.join(row['candidate_genes']),
                                    'source_urls':';'.join(row['source_urls'])})
  tables['term_members'].extend({**identity,'gene_id':gene,'candidate':gene in candidates}
                                for gene in row['background_genes'])
 for row in analysis['candidate_annotation_rows']:
  base={k:v for k,v in row.items() if k!='annotations'}
  if not row['annotations']:tables['candidate_annotations'].append({**base,'term_id':None,'term_name':None,'ontology':None,'evidence_codes':None})
  for term in row['annotations']:
   tables['candidate_annotations'].append({**base,**{k:v for k,v in term.items() if k!='evidence_codes'},
                                           'evidence_codes':';'.join(term['evidence_codes'])})
 audit=analysis['mapping_audit'];unannotated=set(audit['unannotated_background_genes'])
 tables['tested_background']=[{'gene_id':gene,'candidate':gene in candidates,
                               'annotated_in_selected_source':gene not in unannotated}
                              for gene in analysis['background']['genes']]
 ambiguous={row['source_id']:row for row in audit['ambiguous_ids']}
 for row in audit['mapped_ids']:
  action=ambiguous.get(row['source_id'],{}).get('action','mapped')
  tables['identifier_mapping'].extend({'source_id':row['source_id'],'target_id':target,'action':action}
                                       for target in row['target_ids'])
 tables['identifier_mapping'].extend({'source_id':gene,'target_id':gene,'action':'identity'} for gene in audit['identity_ids'])
 tables['identifier_mapping'].extend({'source_id':gene,'target_id':None,'action':'unmapped'} for gene in audit['unmapped_ids'])
 for row in analysis['annotation_audit']['excluded_rows']:
  tables['annotation_exclusions'].append({**{k:v for k,v in row.items() if k!='gene_ids'},'gene_ids':';'.join(row['gene_ids'])})
 for row in analysis['excluded_terms']:
  tables['excluded_terms'].append({**{k:v for k,v in row.items() if k!='source_urls'},'source_urls':';'.join(row['source_urls'])})
 tables['annotation_source']=[{'field':key,'value':value} for key,value in analysis['annotation_metadata'].items()
                              if not isinstance(value,(dict,list))]
 for prefix,provenance in [('candidate',analysis.get('candidate_provenance') or {}),('background',analysis['background']['provenance'])]:
  tables['annotation_source'].extend({'field':prefix+'.'+key,'value':value} for key,value in provenance.items() if not isinstance(value,(dict,list)))
 return tables

def run_method(method_id,payload,config=None,outdir=None):
 if not isinstance(payload,dict):raise ValueError('payload must be an object')
 if config is not None and not isinstance(config,dict):raise ValueError('config must be an object')
 entry=next((e for e in catalog()['methods'] if e['id']==method_id),None)
 if not entry:raise ValueError('Unknown method: '+str(method_id))
 if not entry['callable']:raise ValueError('This record is available through its existing workflow or historical result; it is not a new-data calculation here')
 if set(config or {})-CONFIG_KEYS[method_id]:raise ValueError('Unknown configuration keys: '+', '.join(sorted(set(config or {})-CONFIG_KEYS[method_id])))
 before=digest(payload);cfg=copy.deepcopy(config or {});data=copy.deepcopy(payload)
 result=data.get('saved_result')
 if method_id in ('posterior_value','list_risk','posterior_check'):
  if not isinstance(result,dict) or not result.get('components'):raise ValueError('Saved posterior mixture components are required')
  import exploration_posterior as E
  analysis={'posterior_value':E.posterior_value,'list_risk':E.list_risk,'posterior_check':E.posterior_check}[method_id](result,cfg)
 elif method_id in ('response_geometry','sign_state_agreement'):
  if not isinstance(result,dict):raise ValueError('saved_result is required')
  from crossdisciplinary_lab import run_crossdisciplinary
  cfg['modules']=[method_id];analysis=run_crossdisciplinary(result,cfg)
 elif method_id=='response_similarity':
  if not isinstance(result,dict):raise ValueError('saved_result is required')
  analysis=response_similarity(result,cfg)
 elif method_id=='ranking_sensitivity':
  if not isinstance(result,dict):raise ValueError('saved_result is required')
  from exploration import ranking_sensitivity
  analysis=ranking_sensitivity(result,cfg)
 elif method_id=='phenotype_graph':
  from phenotype_graph import analyze
  data['config']=cfg;analysis=analyze(data)
 elif method_id=='environment_structure':
  from environment_structure import analyze_environment_structure
  analysis=analyze_environment_structure(data.get('matrix'),data.get('sample_ids'),data.get('environment_metadata'),cfg)
 elif method_id in ('stress_response','measurement_sensitivity'):
  from stress_response import analyze_stress,analyze_perturbation
  fn=analyze_stress if method_id=='stress_response' else analyze_perturbation
  analysis=fn(data.get('matrix'),data.get('sample_ids'),data.get('trait_names'),cfg)
 elif method_id=='population_structure':
  if cfg.pop('diploid_dosage_confirmed',False) is not True:raise ValueError('Confirm biallelic diploid dosage encoding; Hap carrier flags are not equivalent')
  from population_evolution import analyze_population
  analysis=analyze_population(data.get('matrix'),data.get('sample_ids'),data.get('marker_ids'),data.get('groups'),cfg)
 elif method_id=='domestication_simulation':
  from population_evolution import simulate_domestication
  analysis=simulate_domestication(cfg)
 elif method_id=='categorical_association':
  from categorical_association import analyze_contingency
  analysis=analyze_contingency(data,cfg)
 elif method_id=='pair_identifiability':
  from pair_identifiability import analyze_pair_identifiability
  analysis=analyze_pair_identifiability(data,cfg)
 elif method_id=='bayesian_gformula':
  from causal_inference import analyze_causal
  analysis=analyze_causal(data,cfg)
 elif method_id=='bayesian_mr_cause':
  from cause_mr import run_mr
  analysis=run_mr(data,cfg,outdir=Path(outdir)/'native_cause' if outdir is not None else None)
 elif method_id=='bayesian_joint':analysis=_bayes_joint.analyze_joint(data,cfg)
 elif method_id=='bayesian_sparse':analysis=_bayes_sparse.analyze_sparse(data,cfg,outdir=Path(outdir)/'native_susie' if outdir is not None else None)
 elif method_id=='bayesian_causal_forest':analysis=_bayes_forest.analyze_forest(data,cfg,outdir=Path(outdir)/'native_bcf' if outdir is not None else None)
 elif method_id=='bayesian_phylogeny':analysis=_bayes_evolution.analyze_phylogeny(data,cfg)
 elif method_id=='bayesian_selection':analysis=_bayes_evolution.analyze_selection(data,cfg)
 elif method_id=='conditional_joint':analysis=_conditional_joint.analyze_conditional(data,cfg)
 elif method_id=='spectral_signal':analysis=_spectral_signal.analyze_spectral(data,cfg)
 elif method_id=='matched_filter':analysis=_matched_filter.analyze_matched(data,cfg)
 elif method_id=='ordinal_association':analysis=_ordinal_association.analyze(data,cfg)
 elif method_id=='hap_omnibus':analysis=_hap_omnibus.analyze(data,cfg)
 elif method_id=='phenotype_validation':analysis=_phenotype_validation.analyze(data,cfg)
 elif method_id in COMPLETE_MODULES:analysis=COMPLETE_MODULES[method_id].analyze(data,cfg,outdir=Path(outdir)/'calculation' if outdir is not None else None)
 elif method_id=='functional_evidence':
  from functional_evidence import analyze_functional_evidence
  analysis=analyze_functional_evidence(data,cfg)
 elif method_id=='sample_identity':
  from sample_identity import analyze_sample_identity
  analysis=analyze_sample_identity(data.get('matrix'),data.get('sample_ids'),data.get('variants'),cfg,Path(outdir)/'sample_identity' if outdir is not None else None)
 else:raise ValueError('Method has no registered executable adapter')
 if digest(payload)!=before:raise AssertionError('Source input was modified')
 if method_id=='bayesian_mr_cause':
  def records(value):return value if isinstance(value,list) else [value] if isinstance(value,dict) else []
  tables={'causal_effect':[analysis['summary']],'causal_comparison':records(analysis.get('causal_comparison')),'harmonization':records(analysis.get('harmonization',analysis.get('diagnostics',{}).get('exclusions')))}
 elif method_id=='bayesian_gformula':
  tables={'causal_effect':[analysis['summary']],'pointwise_cate':analysis.get('pointwise_cate',[]),'potential_outcomes':analysis.get('potential_outcomes',[]),'excluded_samples':analysis.get('diagnostics',{}).get('excluded_rows',[]),'covariate_balance':analysis.get('diagnostics',{}).get('covariate_balance',[]),'model_coefficients':analysis.get('model',{}).get('coefficients',[])}
  influence=analysis.get('diagnostics',{}).get('target_influence')
  if isinstance(influence,dict):
   tables['causal_target_influence']=influence.get('rows',[])
   tables['causal_sampling_sensitivity']=[{k:v for k,v in influence.items() if not isinstance(v,(dict,list))}]
 elif method_id=='functional_evidence':tables=_functional_tables(analysis)
 elif method_id in ('ordinal_association','hap_omnibus','phenotype_validation'):tables=analysis['tables']
 elif method_id in COMPLETE_MODULES:tables=analysis.get('tables') or _tables(analysis)
 elif method_id=='categorical_association':tables={item['id']:item['rows'] for item in analysis['tables']}
 elif method_id=='pair_identifiability':
  tables={'pair_summary':[], 'material_opportunities':[], 'support_counts':[]}
  for pair in analysis['pairs']:
   identity={k:pair[k] for k in ('pair_id','hap_a','hap_b')}
   tables['pair_summary'].append({**identity,**{k:v for k,v in pair['geometry'].items() if not isinstance(v,(dict,list))},'candidate_n':pair['candidate_n'],'single_measurement_alias_breaker_n':pair['single_measurement_alias_breaker_n']})
   for scope in ('all_genotyped','trait_observed','model_observed'):
    s=pair[scope];tables['support_counts'].append({**identity,'scope':scope,'n':s['n'],'relation':s['relation'],**s['state_counts']})
   for row in pair['candidate_materials']:
    tables['material_opportunities'].append({**identity,**{k:v for k,v in row.items() if not isinstance(v,(dict,list))}})
 else:tables=_tables(analysis)
 state=analysis.get('status','complete')
 if method_id=='functional_evidence':state='complete' if state in ('COMPLETE','NO_ELIGIBLE_CANDIDATES','NO_ELIGIBLE_TERMS') else state.lower()
 if method_id in ('bayesian_phylogeny','bayesian_selection'):state=state.lower()
 formulas=analysis.get('formulas',entry.get('formulas',[]))
 descriptive_ids={'ranking_sensitivity','environment_structure','stress_response','measurement_sensitivity','population_structure','domestication_simulation','sample_identity'}
 if method_id in descriptive_ids:
  # Keep the generic formula contract a list and retain its symbol/unit metadata.
  # Owning-module analysis payloads remain unchanged for existing consumers.
  formulas=entry['formulas']
 if method_id in ('bayesian_phylogeny','bayesian_selection'):
  formulas=[{**f,'latex':f.get('latex',f.get('expression',''))} for f in formulas]
 output=plain({'schema':SCHEMA,'method_id':method_id,'status':state,
  'summary':{'title_zh':entry['title_zh'],'title_en':entry['title_en'],'question':entry['question'],'question_en':entry.get('question_en',entry['title_en']),'scope':analysis.get('scope') if isinstance(analysis.get('scope'),str) else entry['scope'], 'calculation_status':analysis.get('status','complete')},
  'analysis':analysis,'tables':tables,'figures_data':{'source':'tables','available_tables':list(tables)},
  'formulas':entry.get('formulas',[]) if method_id=='functional_evidence' else formulas,'references':entry['references'] if method_id in descriptive_ids else analysis.get('references',entry.get('references',[])),
  'provenance':{'input_sha256':before,'method_id':method_id,'config':config or {},'implementation':entry['implementation'],
      'input_unchanged':True,'primary_ranks_changed':False,'historical_result_recomputed':False,'upstream_association_refitted':method_id in {'pipeline_validation','nested_stacking','honest_association','calibrated_prediction'} and not (method_id=='calibrated_prediction' and data.get('action')=='predict'),'source_run_id':result.get('run_id') if isinstance(result,dict) else None}})
 # Definition metadata is separate from the numerical analysis and its input.
 # It records interpretation, not an automatic scientific validation verdict.
 output['inference_contract']=copy.deepcopy(entry['inference_contract'])
 if method_id=='sparse_calibration' and analysis.get('schema')=='oryvia.effect_interval_calibration.v1':
  output['summary'].update(analysis['summary'])
  output['inference_contract']=copy.deepcopy(analysis['inference_contract'])
 from evidence_dimensions import summarize_evidence
 output['evidence_dimensions']=summarize_evidence(method_id,output)
 if outdir is not None:
  out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
  (out/'inference_contract.json').write_text(json.dumps(output['inference_contract'],ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
  (out/'evidence_dimensions.json').write_text(json.dumps(output['evidence_dimensions'],ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
  (out/'result.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
  for name,rows in output['tables'].items():
   columns=list(dict.fromkeys(k for row in rows for k in row))
   filename=re.sub(r'[^A-Za-z0-9_-]','_',name)[:160]+'_'+hashlib.sha256(name.encode()).hexdigest()[:8]+'.tsv'
   with (out/filename).open('w',encoding='utf-8',newline='') as handle:
    writer=csv.writer(handle,delimiter='\t',lineterminator='\n');writer.writerow([_spreadsheet_cell(c) for c in columns])
    writer.writerows([_spreadsheet_cell(row.get(k)) for k in columns] for row in rows)
  (out/'methods.json').write_text(json.dumps({'formulas':output['formulas'],'references':output['references'],'provenance':output['provenance'],'inference_contract':output['inference_contract'],'evidence_dimensions':output['evidence_dimensions']},ensure_ascii=False,indent=2),encoding='utf-8')
 return output

def _spreadsheet_cell(value):
 """Protect Excel/LibreOffice TSV display; JSON retains exact source identifiers."""
 if isinstance(value,(dict,list)):return json.dumps(value,ensure_ascii=False)
 if isinstance(value,str) and (value.lstrip().startswith(('=','+','-','@')) or value.startswith(('\t','\r','\n'))):return "'"+value
 return value

def example(method_id):
 """Small declared examples; never substitutes for a user's analysis."""
 if method_id in COMPLETE_MODULES:return _complete_example(method_id)
 if method_id in ('ordinal_association','hap_omnibus','phenotype_validation'):
  # These shipped requests are the canonical API/CLI fixtures. Recomputing a
  # trigonometric synthetic covariate can differ by one ULP across platforms,
  # breaking exact provenance hashes even though its numerical value agrees.
  from platform_runtime import registered_example
  path=registered_example(method_id)
  try:envelope=json.loads(path.read_text(encoding='utf-8'))
  except (OSError,UnicodeError,json.JSONDecodeError) as exc:raise ValueError('Registered study example is missing or unreadable: '+method_id) from exc
  request=envelope.get('request') if isinstance(envelope,dict) else None
  if not isinstance(envelope,dict) or envelope.get('module')!='method_library' or not isinstance(request,dict) or set(request)!={'method_id','synthetic','payload','config'} or request.get('method_id')!=method_id or request.get('synthetic') is not True or not isinstance(request.get('payload'),dict) or not isinstance(request.get('config'),dict):raise ValueError('Registered study example has an invalid envelope: '+method_id)
  return copy.deepcopy(request)
 if method_id=='spectral_signal':return _spectral_signal.example()
 if method_id=='matched_filter':return _matched_filter.example()
 if method_id=='bayesian_joint':return _bayes_joint.example(method_id)
 if method_id in ('bayesian_sparse','bayesian_causal_forest'):
  return {'method_id':method_id,'payload':{},'config':{},'synthetic':False,'input_required':True,
          'status':'Original individual-level input is required. Native runtime availability is checked when executing the analysis.',
          'payload_template':sorted(_bayes_sparse.PAYLOAD_KEYS if method_id=='bayesian_sparse' else _bayes_forest.PAYLOAD_KEYS)}
 if method_id in ('bayesian_phylogeny','bayesian_selection'):return {'method_id':method_id,**_bayes_evolution.example(method_id)}
 if method_id=='conditional_joint':
  data=_conditional_joint.example();cfg=data.pop('config',{})
  return {'method_id':method_id,'payload':data,'config':cfg,'synthetic':True}
 if method_id=='bayesian_gformula':
  from causal_inference import example as causal_example
  return causal_example()
 if method_id=='bayesian_mr_cause':
  from cause_mr import example as mr_template
  return {k:v for k,v in mr_template().items() if k!='input_required'}
 if method_id=='functional_evidence':
  return {'method_id':method_id,'payload':{
   'candidate_genes':['SIM_G01','SIM_G02','SIM_G03'],
   'background_genes':['SIM_G'+str(i).zfill(2) for i in range(1,11)],
   'candidate_provenance':{'source':'ORYVIA synthetic example','selection_rule':'The first three synthetic identifiers form the candidate set for illustration.'},
   'background_provenance':{'source':'ORYVIA synthetic example','selection_rule':'All ten synthetic genes were eligible for candidate selection.'},
   'annotation_metadata':{'species':'Oryza sativa','taxon_id':4530,'entity_type':'gene','id_namespace':'synthetic_gene','source':'Synthetic illustration; no database memberships','version':'1','ontology':'custom','propagation':'as_supplied'},
   'gene_sets':[{'term_id':'SIM_SET_A','term_name':'Synthetic set A','genes':['SIM_G01','SIM_G02','SIM_G04','SIM_G05']},
                {'term_id':'SIM_SET_B','term_name':'Synthetic set B','genes':['SIM_G06','SIM_G07']},
                {'term_id':'SIM_SET_C','term_name':'Synthetic set C','genes':['SIM_G03','SIM_G08','SIM_G09','SIM_G10']}]},
   'config':{'alpha':.05,'adjustment':'BH','background_scope':'tested','ambiguous_mapping':'exclude','min_term_size':1},
   'synthetic':True}
 if method_id=='pair_identifiability':
  return {'method_id':method_id,'payload':{
   'genotype':[[0,0],[0,0],[1,1],[1,1],[1,0],[0,1]],
   'sample_ids':['M01','M02','M03','M04','M05','M06'],'hap_ids':['H_A','H_B'],
   'phenotype':[8.,9.,5.,6.,None,None],'trait':'synthetic_trait',
   'pairs':[['H_A','H_B']]},'config':{},'synthetic':True}
 if method_id=='categorical_association':
  return {'method_id':method_id,'payload':{'counts':[[8,2],[1,5]],'group_labels':['Group A','Group B'],'outcome_labels':['Event','Other']},'config':{'design':'independent','methods':['fisher'],'sampling_design':'unspecified','confidence_level':.95},'synthetic':True}
 patterns={'P01':[1.,2.,3.],'P02':[2.,4.,6.],'P03':[-1.,-2.,-3.],'P04':[0.,0.,0.]}
 rows=[{'pattern':p,'trait':t,'model':'synthetic_A','mean':v[i],'sd':.1,'direction':'higher','scale_id':'synthetic_shared_units','estimand_id':'synthetic_adjusted_effect'} for p,v in patterns.items() for i,t in enumerate(['T1','T2','T3'])]
 if method_id in ('response_similarity','response_geometry'):
  return {'method_id':method_id,'payload':{'saved_result':{'schema':'oryvia.crossdisciplinary_input.v1','rows':rows}},'config':{'commensurate_scale_confirmed':True},'synthetic':True}
 if method_id=='sign_state_agreement':
  for r in rows:r.update(prob_negative=.1,prob_zero=.2,prob_positive=.7)
  other=[{**r,'model':'synthetic_B','prob_negative':.2,'prob_zero':.1,'prob_positive':.7} for r in rows]
  return {'method_id':method_id,'payload':{'saved_result':{'schema':'oryvia.crossdisciplinary_input.v1','rows':rows+other}},'config':{},'synthetic':True}
 if method_id in ('posterior_value','list_risk','posterior_check','ranking_sensitivity'):
  comps=[{'id':f'P{i}::T1','pattern':f'P{i}','trait':'T1','model':'synthetic','weights':[.1,.9],'means':[0.,mean],'sds':[0.,.25],'members':[f'H{i}'],'direction':'higher','delta':.2} for i,mean in enumerate([1.,.5,-.3],1)]
  from exploration_posterior import _parts,_cdf,_quantile
  ps=[]
  for c in comps:
   w,m,s=_parts(c)
   ps.append({'id':c['id'],'pattern':c['pattern'],'trait':'T1','status':'OK','members':c['members'],'benefit_mean':float(w@m),'benefit_q05':_quantile(.05,w,m,s),'risk':_cdf(.2,w,m,s),'delta':.2,'stability_status':'not_checked'})
  cfg={'posterior_check_draws':1024,'posterior_check_seed':3} if method_id=='posterior_check' else {}
  return {'method_id':method_id,'payload':{'saved_result':{'components':comps,'pattern_rows':ps}},'config':cfg,'synthetic':True}
 matrix=[[10.,8.,6.],[12.,11.,7.],[9.,6.,4.],[15.,14.,10.],[11.,9.,8.],[13.,10.,6.]]
 samples=['M'+str(i+1) for i in range(len(matrix))];traits=['control','moderate','stress']
 if method_id=='phenotype_graph':return {'method_id':method_id,'payload':{'matrix':matrix,'row_ids':samples,'trait_ids':traits},'config':{'standardize':'zscore','tau':1},'synthetic':True}
 if method_id=='environment_structure':return {'method_id':method_id,'payload':{'matrix':matrix,'sample_ids':samples,'environment_metadata':[{'environment_id':t,'trait_id':t,'phenotype':'dry mass','unit':'g'} for t in traits]},'config':{'comparable_confirmed':True,'display_dimensions':2},'synthetic':True}
 if method_id in ('stress_response','measurement_sensitivity'):
  cfg={'control_trait':'control','stress_trait':'stress','phenotype':'dry mass','unit':'g','direction':'higher','comparable_confirmed':True,'bootstrap_replicates':200,'seed':7}
  if method_id=='measurement_sensitivity':cfg={'analysis':'pca','measurement_sd':.1,'noise_scales':[0,1],'replicates':20,'seed':7,'pca_components':1,'standardize':True}
  return {'method_id':method_id,'payload':{'matrix':matrix,'sample_ids':samples,'trait_names':traits},'config':cfg,'synthetic':True}
 dosage=[[0,0,2],[0,0,2],[2,2,0],[2,1,0],[1,0,2],[0,1,1]]
 if method_id=='population_structure':return {'method_id':method_id,'payload':{'matrix':dosage,'sample_ids':samples,'marker_ids':['v1','v2','v3'],'groups':['A','A','B','B','C','C']},'config':{'diploid_dosage_confirmed':True,'nj':True},'synthetic':True}
 if method_id=='sample_identity':return {'method_id':method_id,'payload':{'matrix':dosage,'sample_ids':samples,'variants':[{'marker_id':'v'+str(i+1),'ref':'A','alt':'G','effect_allele':'G','other_allele':'A'} for i in range(3)]},'config':{},'synthetic':True}
 if method_id=='domestication_simulation':return {'method_id':method_id,'payload':{},'config':{'p0':.3,'N':100,'generations':20,'replicates':50,'s':.01,'h':.5,'seed':7},'synthetic':True}
 return {'method_id':method_id,'payload_template':next((m['inputs'] for m in catalog()['methods'] if m['id']==method_id),[]),'synthetic':False,'status':'Use the matching existing workflow example or supply the declared inputs.'}

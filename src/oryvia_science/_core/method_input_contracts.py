"""Shared method input field definitions, independent of HTTP and numerical fits.

Allowed keys are not all mandatory. Owning validators enforce conditional
requirements, sampling units and dimensions. These definitions confer no
permission to use an aligned or saved data source.
"""
from __future__ import annotations
import copy

BASE_PAYLOAD_KEYS = {
 'bayesian_gformula':{'sample_ids','outcome','exposure','covariates','covariate_names','outcome_name','exposure_name','subject_ids','provenance'},
 'bayesian_mr_cause':{'snp','beta_exposure','se_exposure','beta_outcome','se_outcome','effect_allele_exposure','other_allele_exposure','effect_allele_outcome','other_allele_outcome','parameter_variants','fit_variants','exposure_name','outcome_name','exposure_unit','outcome_unit','assembly_exposure','assembly_outcome','population_exposure','population_outcome','ld_provenance','sample_overlap'},
 'functional_evidence':{'candidate_genes','background_genes','candidate_provenance','background_provenance','annotation_metadata','gene_sets','gmt_text','annotation_rows','input_id_namespace','id_mapping'},
 'pair_identifiability':{'genotype','sample_ids','hap_ids','phenotype','pairs','trait','covariates','provenance'},
 'categorical_association':{'counts','group_labels','outcome_labels'},
 'phenotype_graph':{'matrix','row_ids','trait_ids'},
 'environment_structure':{'matrix','sample_ids','environment_metadata'},
 'stress_response':{'matrix','sample_ids','trait_names'},
 'measurement_sensitivity':{'matrix','sample_ids','trait_names'},
 'population_structure':{'matrix','sample_ids','marker_ids','groups'},
 'sample_identity':{'matrix','sample_ids','variants'},
 'domestication_simulation':set(),
}

SAVED_RESULT_METHODS=frozenset({'posterior_value','list_risk','posterior_check','response_geometry','sign_state_agreement','response_similarity','ranking_sensitivity'})

def base_payload_keys():
    return copy.deepcopy(BASE_PAYLOAD_KEYS)

def payload_keys(method_id, owner=None):
    if owner is not None and hasattr(owner,'PAYLOAD_KEYS'):
        return set(owner.PAYLOAD_KEYS),owner.__name__+'.PAYLOAD_KEYS'
    if method_id in BASE_PAYLOAD_KEYS:
        return set(BASE_PAYLOAD_KEYS[method_id]),'method_input_contracts.BASE_PAYLOAD_KEYS'
    if method_id in ('bayesian_phylogeny','bayesian_selection'):
        import bayesian_evolution as module
        field='PHYLOGENY_KEYS' if method_id=='bayesian_phylogeny' else 'SELECTION_KEYS'
        return set(getattr(module,field)),'bayesian_evolution.'+field
    if method_id in SAVED_RESULT_METHODS:
        return {'saved_result'},'method_input_contracts.SAVED_RESULT_METHODS'
    return None,None

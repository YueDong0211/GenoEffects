"""Declared marker contrasts and reproducible GWAS parameter policies.

An inheritance contrast changes the association design, not the allele dosage
used to estimate population structure, allele frequency or linkage disequilibrium.
"""
from __future__ import annotations
import copy
import hashlib
import json
import numpy as np

REFERENCES = [
    {'title': 'PLINK 2 association analysis: additive, dominant and recessive coding',
     'url': 'https://www.cog-genomics.org/plink/2.0/assoc'},
    {'title': 'PLINK 2 input: genotype hardcalls and dosages',
     'url': 'https://www.cog-genomics.org/plink/2.0/input'},
    {'title': 'Jackson (1993). Stopping Rules in Principal Components Analysis',
     'url': 'https://doi.org/10.2307/1939574'},
    {'title': 'Kang et al. (2010). Variance component model to account for sample structure in genome-wide association studies',
     'url': 'https://doi.org/10.1038/ng.548'},
]


def encoding_settings(settings=None):
    if settings is not None and not isinstance(settings, dict):
        raise ValueError('association_encoding must be an object')
    cfg = dict(settings or {})
    if set(cfg) - {'mode', 'matrix_hardcalls_confirmed'}:
        raise ValueError('Unknown association_encoding setting')
    mode = cfg.get('mode', 'additive')
    if mode not in ('additive', 'dominant', 'recessive'):
        raise ValueError('association_encoding mode must be additive, dominant or recessive; binary and categorical haplotypes use the aligned matrix route')
    confirmed = cfg.get('matrix_hardcalls_confirmed', False)
    if not isinstance(confirmed, bool):
        raise ValueError('matrix_hardcalls_confirmed must be true or false')
    return {'mode': mode, 'matrix_hardcalls_confirmed': confirmed}


def encode_association(X, variants, settings=None, source_kind='matrix', sample_ids=None):
    cfg = encoding_settings(settings)
    raw = np.asarray(X, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != len(variants):
        raise ValueError('Association encoding requires a sample by marker matrix with aligned labels')
    if np.isinf(raw).any() or np.any((raw[np.isfinite(raw)] < 0) | (raw[np.isfinite(raw)] > 2)):
        raise ValueError('Association encoding requires diploid dosage between zero and two')
    mode = cfg['mode']
    if source_kind not in ('vcf', 'plink', 'matrix'):
        raise ValueError('Unknown genotype source for association encoding')
    fields = {v.get('dosage_field') for v in variants}
    if mode != 'additive':
        if source_kind in ('vcf', 'plink') and fields != {'GT'}:
            raise ValueError('Dominant and recessive contrasts require GT hardcalls; DS dosages are never thresholded or rounded')
        if source_kind == 'matrix' and not cfg['matrix_hardcalls_confirmed']:
            raise ValueError('Confirm that the dosage matrix contains genotype hardcalls before selecting dominant or recessive encoding')
        if not np.isin(raw[np.isfinite(raw)], [0., 1., 2.]).all():
            raise ValueError('Dominant and recessive matrix encoding requires exact 0/1/2 hardcalls; continuous dosages are not rounded')
    encoded = raw.copy()
    if mode == 'dominant':
        encoded = np.where(np.isfinite(raw), (raw >= 1).astype(float), np.nan)
    elif mode == 'recessive':
        encoded = np.where(np.isfinite(raw), (raw == 2).astype(float), np.nan)
    definition = {
        'additive': ('g', 'diploid_effect_allele_count_0_to_2', 'phenotype unit per additional effect-allele copy'),
        'dominant': ('I(g >= 1), g in {0,1,2}', 'effect_allele_carrier_0_or_1', 'phenotype-unit contrast: effect-allele carrier versus noncarrier'),
        'recessive': ('I(g = 2), g in {0,1,2}', 'effect_allele_homozygote_0_or_1', 'phenotype-unit contrast: effect-allele homozygote versus other genotypes'),
    }[mode]
    def digest(array):
        valid = np.isfinite(array)
        values = np.where(valid, array, 0.).astype('<f8')
        values[values == 0] = 0.  # Canonicalise signed zero; missingness is hashed separately.
        return hashlib.sha256(valid.tobytes() + values.tobytes()).hexdigest()
    receipt = {'schema': 'oryvia.association_encoding.v1', **cfg,
        'source_kind': source_kind, 'source_fields': sorted(str(f) for f in fields if f is not None),
        'formula': definition[0], 'dosage_coding': definition[1], 'beta_interpretation': definition[2],
        'missingness': 'Source missingness is unchanged; no genotype thresholding or imputation for GLM/MLM.',
        'structure_input': 'original diploid dosage before the association contrast',
        'ld_input': 'original diploid dosage; dosage correlation is not carrier-contrast correlation',
        'sample_n': int(raw.shape[0]), 'marker_n': int(raw.shape[1]),
        'missing_n': int(np.isnan(raw).sum()), 'raw_matrix_sha256': digest(raw),
        'association_matrix_sha256': digest(encoded),
        'sample_ids_sha256': hashlib.sha256(json.dumps(sample_ids or [], ensure_ascii=False).encode()).hexdigest(),
        'marker_ids_sha256': hashlib.sha256(json.dumps([v['marker_id'] for v in variants], ensure_ascii=False).encode()).hexdigest(),
        'references': REFERENCES[:2]}
    return encoded, receipt


def resolve_parameter_strategy(config):
    """Resolve explicit presets, preserving legacy configurations when absent.

    The policy chooses established estimators only. It never selects a research
    threshold, model or effect coding by association significance.
    """
    cfg = copy.deepcopy(config)
    mode = cfg.get('parameter_mode')
    if mode is not None and mode not in ('default', 'manual', 'data_driven'):
        raise ValueError('parameter_mode must be default, manual or data_driven')
    if not isinstance(cfg.get('structure', {}), dict):
        raise ValueError('structure must be an object')
    requested = {'structure': copy.deepcopy(cfg.get('structure', {})),
                 'variance_fit': copy.deepcopy(cfg.get('variance_fit'))}
    if mode in ('default', 'data_driven'):
        st = dict(cfg.get('structure', {}))
        st['pca_mode'] = 'none' if mode == 'default' else 'auto'
        # No automatic PCA in the default preset. An explicit zero avoids a
        # stale manual count being mistaken for the active setting on restore.
        st['pc_count'] = 0 if mode == 'default' else 'auto'
        cfg['structure'] = st
        cfg['variance_fit'] = {'mode': 'auto', 'grid_points': 21}
    elif mode == 'manual' and cfg.get('structure', {}).get('pca_mode', 'none') == 'auto':
        value = cfg['structure'].get('pc_count')
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value != int(value) or value < 0:
            raise ValueError('Manual parameter mode requires an explicit nonnegative integer PC count when PCA is enabled')
    receipt = {'schema': 'oryvia.parameter_strategy.v1', 'mode': mode or 'legacy_explicit',
        'requested': requested,
        'resolved': {'structure': copy.deepcopy(cfg.get('structure', {})), 'variance_fit': copy.deepcopy(cfg.get('variance_fit'))},
        'pc_policy': 'none' if mode == 'default' else 'genotype-only broken-stick heuristic' if mode == 'data_driven' else 'explicit existing structure settings',
        'variance_policy': 'null REML grid and bounded refinement for MLM; not applicable to GLM/FarmCPU' if mode in ('default', 'data_driven') else 'explicit null covariance estimation or fixed fraction for MLM',
        'default_basis': 'Presets are software defaults, not universally optimal biological parameters. The default preset adds no automatic PCs; null REML uses the existing 21-point numerical grid.',
        'data_driven_targets': ['genotype eigenvalue spectrum for PC count', 'null REML objective within the fixed design and complete-case cohort for covariance fraction'] if mode == 'data_driven' else [],
        'not_optimized': ['association model', 'effect coding', 'alpha/FDR budget', 'practical effect delta', 'trait units/direction', 'QC cutoffs', 'LD region thresholds', 'functional annotation background'],
        'selection_scope': 'No minimum P value, hit count or candidate rank selects parameters. Null REML objectives from different fixed designs are not compared.',
        'references': REFERENCES[2:]}
    return cfg, receipt


def exact_pattern_units(X, variants, sample_ids, encoding='additive'):
    """Group identical observed design columns, including every missing entry.

    Hashes identify an observation-cohort pattern, not a genomic haplotype or
    independent locus. Exact byte keys, rather than hash equality, form groups.
    """
    array = np.asarray(X, dtype=float)
    if array.ndim != 2 or array.shape != (len(sample_ids), len(variants)):
        raise ValueError('Pattern labels and encoded matrix dimensions differ')
    if len(set(sample_ids)) != len(sample_ids) or len({v['marker_id'] for v in variants}) != len(variants):
        raise ValueError('Pattern grouping requires unique sample and marker IDs')
    if np.isinf(array).any():raise ValueError('Pattern grouping rejects infinite values')
    prefix = json.dumps({'sample_ids': sample_ids, 'encoding': encoding}, ensure_ascii=False, sort_keys=True).encode()
    groups = {};by_marker = {}
    for j, variant in enumerate(variants):
        observed = np.isfinite(array[:, j]);values = np.where(observed, array[:, j], 0.).astype('<f8');values[values == 0] = 0.
        key = observed.tobytes() + values.tobytes()
        if key not in groups:
            pattern_id = 'PAT_' + hashlib.sha256(prefix + b'\0' + key).hexdigest()
            groups[key] = {'pattern_id':pattern_id,'members':[], 'missing_n':int((~observed).sum()),'observed_n':int(observed.sum()),'encoded_vector_sha256':hashlib.sha256(key).hexdigest()}
        group = groups[key]
        member={k:copy.deepcopy(variant.get(k)) for k in ('marker_id','chromosome','position','ref','alt','effect_allele','other_allele','genotype_coding','dosage_field','variant_tags')}
        group['members'].append(member);by_marker[variant['marker_id']]=group
    entries=list(groups.values())
    for group in entries:group['member_count']=len(group['members'])
    receipt={'schema':'oryvia.exact_pattern_units.v1','association_encoding':encoding,'sample_ids':list(sample_ids),
        'sample_n':len(sample_ids),'source_variant_n':len(variants),'unique_pattern_n':len(entries),'groups':entries,
        'grouping':'exact encoded vector over the complete aligned cohort plus the identical missingness mask; no rounding, complement merging or phenotype-dependent regrouping',
        'testing_scope':'one marginal test per estimable pattern and trait; fixed covariates and global covariance are common within each trait/complete-case context',
        'coordinates':'all original member coordinates are retained; a shared observed pattern has no single genomic position or shared causal attribution',
        'dependence':'distinct patterns can remain correlated; unique test identifiers do not assert statistical independence',
        'multiple_testing':'BH and empirical-Bayes prior fitting use one row per unique estimable pattern within each trait and source model',
        'ld':'LD uses original diploid dosage separately for each selected source member, including members whose dosage differs before dominant/recessive encoding',
        'references':REFERENCES[:2]+[{'title':'Benjamini and Hochberg (1995). Controlling the false discovery rate','url':'https://doi.org/10.1111/j.2517-6161.1995.tb02031.x'}]}
    return by_marker, receipt


def test_identity(marker_or_pattern, trait, model, fitted_context=None):
    return 'TEST_'+hashlib.sha256(json.dumps([marker_or_pattern,trait,model,fitted_context],ensure_ascii=False).encode()).hexdigest()


def collapse_pattern_associations(rows, by_marker):
    """Retain source-member rows but present each identical design test once."""
    units = {}
    for row in rows:
        group=by_marker[row['marker_id']]
        key=(group['pattern_id'],row['trait'],row['model'])
        if key in units:
            first=units[key]
            if first['null_context_id']!=row['null_context_id'] or first['n']!=row['n'] or any(not np.isclose(first[k],row[k],rtol=1e-10,atol=1e-14) for k in ('beta','se','p_value')):
                raise ValueError('Identical-pattern members have incompatible fitted contexts or coefficients')
            continue
        unit=copy.deepcopy(row)
        unit.update(marker_id=group['pattern_id'],pattern_id=group['pattern_id'],members=copy.deepcopy(group['members']),
                    member_count=group['member_count'],chromosome=None,position=None,ref=None,alt=None,
                    effect_allele=None,other_allele=None,effect_allele_frequency=None,
                    variant_type='shared_design_pattern',variant_class='shared_design_pattern',
                    independent_test_id=row['independent_test_id'])
        units[key]=unit
    return list(units.values())

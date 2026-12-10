"""Explicit table mappings and server-owned source joins for extended analyses.

An observation table is a long table, not a sample-to-label dictionary: repeated
materials remain separate observations. Every merge uses the material ID.
"""
from __future__ import annotations
import copy
from decimal import Decimal, InvalidOperation
from pathlib import Path
import numpy as np
from numeric_json import finite_scalar
from study_sources import _ids, _shape, _number

METHODS = {'gxe_mixed', 'generalized_kinship', 'variant_set', 'pipeline_validation', 'nested_stacking', 'honest_association', 'calibrated_prediction', 'bayesian_horseshoe',
           'sparse_calibration', 'multitrait_set', 'regulatory_network', 'carrier_comparison', 'robust_loss', 'distribution_shift'}
SELECTOR_KEYS = {m: {'trait', 'markers', 'covariates', 'use_kinship'} for m in METHODS}
SELECTOR_KEYS['gxe_mixed'] |= {'conditions', 'environment_order', 'observation_rows', 'observation_covariate_names', 'unit', 'comparable_confirmed'}
SELECTOR_KEYS['generalized_kinship'] |= {'observation_rows', 'observation_covariate_names', 'category_order', 'environment_order', 'unit'}
SELECTOR_KEYS['variant_set'] |= {'sets', 'variant_annotations', 'trait_type', 'dosage_confirmed', 'genome_build'}
SELECTOR_KEYS['multitrait_set'] |= {'conditions', 'sets', 'encoding', 'comparable_confirmed'}
SELECTOR_KEYS['pipeline_validation'] |= {'group_rows', 'covariate_provenance'}
SELECTOR_KEYS['nested_stacking'] |= {'group_rows', 'covariate_provenance'}
SELECTOR_KEYS['honest_association'] |= {'covariate_provenance'}
SELECTOR_KEYS['calibrated_prediction'] |= {'group_rows', 'covariate_provenance', 'action', 'data_definition', 'roles', 'model'}
for _validation_method in ('honest_association', 'calibrated_prediction'):
    SELECTOR_KEYS[_validation_method].discard('use_kinship')
SELECTOR_KEYS['sparse_calibration'] |= {'scenarios'}
SELECTOR_KEYS['regulatory_network'] |= {'conditions', 'feature_metadata'}
SELECTOR_KEYS['carrier_comparison'] |= {'pairs', 'exposure_id', 'category_order', 'category_scores', 'unit', 'carrier_confirmed'}
SELECTOR_KEYS['robust_loss'] = {'trait', 'markers', 'covariates', 'unit'}
SELECTOR_KEYS['distribution_shift'] = {'conditions', 'group_rows', 'block_rows', 'reference_group', 'group_table_source'}


def read_table(path, config=None):
    """Read user-mapped observation or set membership columns without guessing."""
    from table_intake import read_grid
    from historical_methods import digest
    cfg = config or {}
    allowed = {'kind', 'sheet', 'header_row', 'delimiter', 'encoding', 'columns', 'covariate_columns', 'outcome_type'}
    if not isinstance(cfg, dict) or set(cfg) - allowed:
        raise ValueError('Unknown extended-table mapping fields')
    if Path(path).stat().st_size > 20 * 1024**2:
        raise ValueError('Extended analysis tables support at most 20 MB')
    kind = cfg.get('kind')
    if cfg.get('outcome_type', 'numeric') not in ('numeric', 'text'): raise ValueError('Choose numeric or text phenotype labels explicitly')
    if kind not in ('observations', 'sets', 'features'):
        raise ValueError('Choose observations, set membership or feature metadata')
    grid, info = read_grid(path, cfg.get('sheet'), cfg.get('delimiter', 'auto'), cfg.get('encoding', 'auto'))
    h = cfg.get('header_row', 1)
    if type(h) is not int or not 1 <= h < len(grid):
        raise ValueError('Select a header row followed by data')
    cols = cfg.get('columns', {})
    required = {'sample_id', 'outcome'} if kind == 'observations' else {'set_id', 'variant_id'} if kind == 'sets' else {'feature_id', 'chromosome', 'position'}
    optional = {'record_id', 'environment', 'block', 'replicate'} if kind == 'observations' else {'ref', 'alt'} if kind == 'sets' else {'genome_build'}
    if not isinstance(cols, dict) or not required <= set(cols) or set(cols) - required - optional:
        raise ValueError('Choose all required table columns explicitly')
    width = len(grid[0])
    if any(type(i) is not int or not 0 <= i < width for i in cols.values()) or len(set(cols.values())) != len(cols):
        raise ValueError('Map distinct, valid table columns')
    covs = cfg.get('covariate_columns', [])
    if not isinstance(covs, list) or any(type(i) is not int or not 0 <= i < width or i in cols.values() for i in covs) or len(set(covs)) != len(covs):
        raise ValueError('Choose distinct, valid observation covariate columns')
    if covs and kind != 'observations':
        raise ValueError('Covariates belong to observation tables')
    def number(value, label, missing=False):
        if value.strip() in ('', 'NA', 'NaN', '.', 'null') and missing: return None
        try: return finite_scalar(value, label)
        except ValueError as error:
            # The common decoder also rejects nonzero decimal/fraction tokens
            # that cannot be represented, rather than converting them to zero.
            raise ValueError(label + ': ' + str(error)) from None
    def position(value, row_number):
        label = 'Feature position at row ' + str(row_number)
        try: exact = Decimal(value)
        except InvalidOperation:
            raise ValueError(label + ' must be a positive one-based integer') from None
        # The returned table crosses JSON and browser boundaries. Check the
        # original decimal before conversion and keep every coordinate exact
        # throughout that transport, as required by other genomic contracts.
        if not exact.is_finite() or exact < 1 or exact > 2**53 - 1 or exact != exact.to_integral_value():
            raise ValueError(label + ' must be an exact positive one-based integer no greater than 2^53-1')
        return int(exact)
    rows = []
    for i, row in enumerate(grid[h:], h + 1):
        if not any(str(v).strip() for v in row): continue
        r = {k: str(row[j]).strip() for k, j in cols.items()}
        if any(not r.get(k) for k in required - {'outcome'}):
            raise ValueError('Required identifier missing at table row ' + str(i))
        if any(any(ord(c) < 32 for c in str(v)) or len(str(v)) > 240 for k, v in r.items() if k != 'outcome'):
            raise ValueError('Invalid table identifier at row ' + str(i))
        if kind == 'observations':
            if cfg.get('outcome_type', 'numeric') == 'numeric': r['outcome'] = number(r['outcome'], 'Outcome at row ' + str(i), True)
            elif not r['outcome']: r['outcome'] = None
            r.setdefault('record_id', 'table_row_' + str(i))
            r['covariates'] = [number(str(row[j]), 'Covariate column ' + str(j + 1) + ' at row ' + str(i), True) for j in covs]
        elif kind == 'features':
            r['position'] = position(r['position'], i)
        rows.append(r)
    if not rows or len(rows) > 50000: raise ValueError('Choose a table containing 1 to 50000 data rows')
    if kind == 'observations': _ids([r['record_id'] for r in rows], 'Observation IDs')
    if kind == 'features': _ids([r['feature_id'] for r in rows], 'Feature IDs')
    return {'kind': kind, 'rows': rows, 'preview': rows[:8], 'mapping': copy.deepcopy(cfg),
            'covariate_names': [str(grid[h-1][j]) for j in covs],
            'source': info, 'rows_sha256': digest(rows),
            'join_rule': 'Exact material/variant identifiers; repeated materials retain distinct observation IDs.'}


def resolve(request, data):
    from historical_methods import digest
    m = request['method_id']; sel = request.get('payload', {})
    if m not in METHODS or set(sel) - SELECTOR_KEYS[m]: raise ValueError('Invalid extended source selector')
    samples = _ids(data.get('sample_ids'), 'Source material IDs')
    traits = _ids(data.get('trait_names'), 'Source phenotype IDs')
    markers = _ids(data.get('hap_names'), 'Source marker IDs')
    cn = _ids(data.get('covariate_names', []), 'Source covariate IDs', True)
    n = len(samples); X = data.get('X'); Y = data.get('Y'); C = data.get('C')
    if C is None:
        if cn: raise ValueError('Source covariate names have no corresponding original matrix')
        C = [[] for _ in samples]
    _shape(X, n, len(markers), 'Source genotype'); _shape(Y, n, len(traits), 'Source phenotype'); _shape(C, n, len(cn), 'Source covariate')
    applying_model = m == 'calibrated_prediction' and sel.get('action', 'fit') == 'predict'
    model = sel.get('model') if applying_model else None
    if applying_model and not isinstance(model, dict):
        raise ValueError('Upload a frozen prediction model before selecting new material columns')
    default_markers = model.get('marker_ids', []) if applying_model else []
    chosen = _ids(sel.get('markers', default_markers), 'Selected original marker IDs', m in ('regulatory_network', 'distribution_shift'))
    if any(s not in markers for s in chosen): raise ValueError('Selected markers do not belong to this source')
    ci = _ids(sel.get('covariates', model.get('covariate_names', []) if applying_model else []), 'Selected covariates', True)
    if any(s not in cn for s in ci): raise ValueError('Unknown source covariate')
    if m in ('honest_association', 'calibrated_prediction'):
        # Check the local scientific-refit budget before copying selected arrays.
        # Population association retains its separate file-backed large-input path.
        if n > 500 or len(chosen) > 2048 or n * len(chosen) > 500000:
            raise ValueError('This full-refit validation supports up to 500 materials, 2048 explicitly selected markers and 500000 cells; use the population scan for the full raw panel')
    mi = [markers.index(s) for s in chosen]; cj = [cn.index(s) for s in ci]
    x = [[_number(row[j]) for j in mi] for row in X]
    c = [[_number(row[j]) for j in cj] for row in C]
    trait = sel.get('trait'); conditions = sel.get('conditions', [])
    long = sel.get('observation_rows')
    ocn = _ids(sel.get('observation_covariate_names', []), 'Observation covariate names', True)
    if set(ocn) & set(ci): raise ValueError('Observation and material covariate names must differ')
    if not long and not applying_model and m not in ('multitrait_set', 'regulatory_network', 'sparse_calibration', 'distribution_shift') and trait not in traits and m != 'gxe_mixed':
        raise ValueError('Choose an original phenotype')
    use = sel.get('use_kinship', False)
    if type(use) is not bool: raise ValueError('Kinship selection must be Boolean')
    K = data.get('K') if use else None
    if use and K is None: raise ValueError('This source has no kinship matrix')
    if K is not None: _shape(K, n, n, 'Source kinship')
    source = {'source_kind': 'aligned_dataset', 'dataset_id': request['dataset_id'],
              'source_hashes': copy.deepcopy(data.get('source_hashes', {})),
              'sample_ids_sha256': digest(samples), 'selected_columns': chosen,
              'selected_columns_sha256': digest(chosen), 'selected_trait': trait,
              'selected_conditions': conditions, 'selected_covariates': ci,
              'kinship_used': use, 'selection': 'User-declared original columns; no outcome-based preselection in this resolver.'}
    panel = {'sample_ids': list(samples), 'marker_ids': chosen, 'genotype': x,
             'covariates': c, 'covariate_names': ci, 'provenance': source}
    if trait in traits: panel['outcome'] = [_number(row[traits.index(trait)]) for row in Y]
    if K is not None: panel['kinship'] = [[_number(v) for v in row] for row in K]
    if m == 'gxe_mixed':
        if sel.get('comparable_confirmed') is not True: raise ValueError('Confirm that environmental columns or observations measure the same phenotype on the same unit and scale')
        records = []
        if long is not None:
            if not isinstance(long, list) or not long: raise ValueError('Provide observation rows')
            for row in long:
                if not isinstance(row, dict) or row.get('sample_id') not in samples:
                    raise ValueError('Unknown material ID in observation table')
                r = copy.deepcopy(row); r['phenotype'] = r.pop('outcome', None)
                if not isinstance(r.get('covariates', []), list): raise ValueError('Observation covariates must be numeric row arrays')
                if len(r.get('covariates', [])) != len(ocn): raise ValueError('Observation covariates do not match their declared names')
                r['covariates'] = c[samples.index(r['sample_id'])] + r.get('covariates', [])
                records.append(r)
            env = sel.get('environment_order')
        else:
            _ids(conditions, 'Selected environment columns')
            if len(conditions) < 2 or any(v not in traits for v in conditions): raise ValueError('Choose at least two original environment columns')
            env = conditions
            for i, sid in enumerate(samples):
                for label in env:
                    records.append({'record_id': sid + '::' + label, 'sample_id': sid, 'environment': label,
                                    'phenotype': _number(Y[i][traits.index(label)]), 'covariates': c[i]})
        panel = {k: v for k, v in panel.items() if k not in ('outcome', 'covariates')}
        panel['covariate_names'] = ci + ocn
        panel.update(records=records, environment_order=copy.deepcopy(env), trait=trait or 'declared_environment_response', unit=sel.get('unit', ''))
        source['observation_rows_sha256'] = digest(records)
    elif m == 'generalized_kinship':
        records = long if long is not None else [{'record_id': s, 'sample_id': s, 'outcome': panel['outcome'][i], 'covariates': []} for i, s in enumerate(samples)]
        if not isinstance(records, list) or not records: raise ValueError('Provide observation rows')
        allowed_rows = {'record_id', 'sample_id', 'outcome', 'covariates', 'block', 'replicate', 'environment'}
        if any(not isinstance(row, dict) or set(row) - allowed_rows for row in records): raise ValueError('Unknown generalized observation fields; offsets must not be silently ignored')
        if any(not isinstance(row.get('covariates', []), list) for row in records): raise ValueError('Observation covariates must be numeric row arrays')
        has_env = any(row.get('environment') is not None for row in records)
        if has_env and any(not isinstance(row.get('environment'), str) or not row['environment'].strip() for row in records): raise ValueError('Declare an environment for every observation or leave the column unmapped')
        envs = sorted(set(row['environment'] for row in records)) if has_env else []
        if 'environment_order' in sel:
            declared = _ids(sel['environment_order'], 'Observation environment order', True)
            if set(declared) != set(envs): raise ValueError('Environment order must contain every observed level exactly once')
            envs = declared
        env_names = ['environment:' + label for label in envs[1:]]
        if set(env_names) & set(chosen + ci + ocn): raise ValueError('Environment fixed-effect names conflict with selected predictors')
        obs, ys, design, blocks, obsids = [], [], [], [], []
        for row in records:
            if not isinstance(row, dict) or row.get('sample_id') not in samples: raise ValueError('Unknown material ID in observation table')
            i = samples.index(row['sample_id']); obs.append(row['sample_id']); obsids.append(row.get('record_id'))
            if len(row.get('covariates', [])) != len(ocn): raise ValueError('Observation covariates do not match their declared names')
            ys.append(row.get('outcome')); design.append(x[i] + c[i] + row.get('covariates', []) + [int(row.get('environment') == label) for label in envs[1:]]); blocks.append(row.get('block'))
        panel = {'observation_ids': obsids, 'sample_ids': obs, 'outcome': ys,
                 'fixed_effects': design, 'fixed_effect_names': chosen + ci + ocn + env_names,
                 'kinship_ids': list(samples), 'kinship': panel.get('kinship'),
                 'trait': trait or 'uploaded_observations', 'unit': sel.get('unit', ''), 'provenance': source}
        if request.get('config', {}).get('family', 'binary') == 'ordinal': panel['category_order'] = copy.deepcopy(sel.get('category_order', []))
        if any(v is not None for v in blocks): panel['block_ids'] = blocks
        if K is None: raise ValueError('Select this source’s kinship matrix for the generalized kinship model')
        source['observation_rows_sha256'] = digest(records)
        source['environment_fixed_effects'] = {'order': envs, 'reference': envs[0] if envs else None, 'columns': env_names,
            'reference_selection': 'User-declared environment order' if 'environment_order' in sel else 'Stable lexical order; no phenotype-based reference selection'}
        source['replicate_role'] = 'Observation provenance labels; material and declared block intercepts define the fitted random effects.'
    elif m == 'variant_set':
        if sel.get('dosage_confirmed') is not True: raise ValueError('Confirm diploid ALT dosage encoding; carrier flags do not imply allele frequencies')
        panel['variant_ids'] = panel.pop('marker_ids')
        panel['sets'] = copy.deepcopy(sel.get('sets'))
        panel['variant_annotations'] = copy.deepcopy(sel.get('variant_annotations'))
        panel['trait_type'] = sel.get('trait_type', 'quantitative')
        panel['trait'] = trait
        panel['genotype_encoding'] = 'diploid_alt_dosage'
        panel['genome_build'] = sel.get('genome_build')
    elif m in ('pipeline_validation', 'nested_stacking', 'honest_association', 'calibrated_prediction'):
        if request.get('config', {}).get('split_mode') == 'group' or (m in ('nested_stacking', 'calibrated_prediction') and 'group_rows' in sel):
            from study_sources import labels_by_id
            panel['groups'] = labels_by_id(sel.get('group_rows'), samples, 'group')
            source['group_rows_sha256'] = digest(sel.get('group_rows'))
            source['aligned_group_labels_sha256'] = digest(panel['groups'])
        panel.pop('kinship', None)
        source['kinship_used'] = False
        if ci: panel['covariate_provenance'] = copy.deepcopy(sel.get('covariate_provenance'))
        source['marker_universe_sha256'] = digest(markers)
        source['source_marker_n'] = len(markers)
        source['selected_panel_n'] = len(chosen)
        if m == 'calibrated_prediction':
            panel['action'] = sel.get('action', 'fit')
            panel['data_definition'] = copy.deepcopy(sel.get('data_definition'))
            if applying_model:
                panel['model'] = copy.deepcopy(model)
                panel.pop('outcome', None)
                panel.pop('covariate_provenance', None)
            elif 'roles' in sel:
                panel['roles'] = copy.deepcopy(sel['roles'])
    elif m == 'carrier_comparison':
        if sel.get('carrier_confirmed') is not True: raise ValueError('Confirm that selected columns contain original 0/1 carrier states, not allele dosages')
        panel['phenotype'] = panel.pop('outcome')
        panel['trait'] = trait
        for field in ('pairs', 'exposure_id', 'category_order', 'category_scores', 'unit'):
            if field in sel: panel[field] = copy.deepcopy(sel[field])
    elif m == 'robust_loss':
        panel['phenotype'] = panel.pop('outcome')
        panel['trait'] = trait
        if sel.get('unit'): panel['unit'] = sel['unit']
        source['kinship_present_in_source'] = data.get('K') is not None
        source['design_requirement'] = 'Independent materials with explicitly chosen adjustment covariates.'
    elif m == 'distribution_shift':
        from study_sources import labels_by_id
        _ids(conditions, 'Selected numeric feature columns')
        if not conditions or any(v not in traits for v in conditions):
            raise ValueError('Choose original numeric phenotype or feature columns')
        panel = {'sample_ids': samples, 'features': [[_number(row[traits.index(v)]) for v in conditions] for row in Y],
                 'feature_names': conditions, 'groups': labels_by_id(sel.get('group_rows'), samples, 'group'),
                 'reference_group': sel.get('reference_group'), 'provenance': source}
        source['group_rows_sha256'] = digest(sel.get('group_rows'))
        source['aligned_group_labels_sha256'] = digest(panel['groups'])
        source['kinship_present_in_source'] = data.get('K') is not None
        source['design_requirement'] = 'Descriptive group comparison; label permutations require independent exchangeable units within declared blocks. Blocks alone do not model relatedness or repeated observations.'
        if 'block_rows' in sel:
            panel['exchangeability_blocks'] = labels_by_id(sel['block_rows'], samples, 'block')
            source['block_rows_sha256'] = digest(sel['block_rows'])
            source['aligned_block_labels_sha256'] = digest(panel['exchangeability_blocks'])
        if 'group_table_source' in sel:
            from robust_table_intake import group_table_source
            source['group_table_source'] = group_table_source(sel['group_table_source'], sel['group_rows'], sel.get('block_rows'))
            source['group_table_receipt_origin'] = 'Client-supplied supplemental table receipt; original-file metadata does not assert server-owned source identity.'
            source['group_table_receipt_validation'] = 'Mapped payload, column mapping and ordered material-ID SHA256 values match the supplied label rows; dataset/run ownership is resolved separately by the server.'
    elif m == 'bayesian_horseshoe':
        panel['phenotype'] = panel.pop('outcome')
        panel['trait'] = trait
    elif m == 'sparse_calibration':
        panel.pop('outcome', None)
        panel['scenarios'] = copy.deepcopy(sel.get('scenarios'))
    elif m in ('multitrait_set', 'regulatory_network'):
        _ids(conditions, 'Selected phenotype columns')
        if any(v not in traits for v in conditions): raise ValueError('Unknown phenotype column')
        panel['phenotypes'] = [[_number(row[traits.index(v)]) for v in conditions] for row in Y]
        panel['trait_ids'] = conditions
        panel.pop('outcome', None)
        if m == 'multitrait_set':
            panel['sets'] = copy.deepcopy(sel.get('sets')); panel['encoding'] = sel.get('encoding')
        else:
            panel = {'sample_ids': panel['sample_ids'], 'matrix': panel['phenotypes'],
                     'feature_ids': conditions, 'covariates': c, 'covariate_names': ci,
                     'feature_metadata': copy.deepcopy(sel.get('feature_metadata', [])), 'provenance': source,
                     **({'kinship': panel['kinship']} if 'kinship' in panel else {})}
    source['resolved_payload_sha256'] = digest({k: v for k, v in panel.items() if k != 'provenance'})
    resolved = copy.deepcopy({k: v for k, v in request.items() if k != 'dataset_id'})
    # Freeze source arrays and selector lists here, including direct callers that
    # do not pass through the service's prepared-request wrapper.
    resolved['payload'] = copy.deepcopy(panel)
    return resolved, copy.deepcopy(source)

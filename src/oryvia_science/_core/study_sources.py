"""Resolve declared original columns and ID-keyed study labels, without fitting.

Missing genotype cells remain missing for fold-local validation preprocessing.
No category is constructed by combining carrier columns or posterior results.
"""
from __future__ import annotations
import copy
import math
from numbers import Real
import numpy as np

METHODS = {'ordinal_association', 'hap_omnibus', 'phenotype_validation'}
SELECTOR_KEYS = {
    'ordinal_association': {'trait', 'markers', 'covariates', 'category_order'},
    'phenotype_validation': {'trait', 'markers', 'covariates', 'group_rows'},
    'hap_omnibus': {'trait', 'covariates', 'category_rows', 'reference', 'use_kinship'},
}


def _ids(value, label, empty=False):
    if not isinstance(value, list) or (not value and not empty) or any(
        not isinstance(v, str) or not v.strip() or len(v) > 200 or any(ord(c) < 32 for c in v)
        for v in value
    ) or len(set(value)) != len(value):
        raise ValueError(label + ' must contain unique original text identifiers')
    return value


def _shape(value, n, p, label):
    if not isinstance(value, (list, np.ndarray)) or len(value) != n or any(
        not isinstance(row, (list, tuple, np.ndarray)) or len(row) != p for row in value
    ):
        raise ValueError(label + ' dimensions differ from the source identifiers')


def _number(value):
    if value is None: return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError('Original matrix cells must contain numbers or explicit missing values')
    x = float(value)
    if math.isnan(x): return None
    if not math.isfinite(x): raise ValueError('Infinite matrix cells are invalid')
    return x


def labels_by_id(rows, samples, key):
    """A complete, exact ID join; order of a supplied table has no meaning."""
    if not isinstance(rows, list) or len(rows) != len(samples):
        raise ValueError(key + ' table must contain exactly one row per source sample')
    mapping = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {'sample_id', key}:
            raise ValueError(key + ' rows require sample_id and ' + key + ' only')
        ident = row['sample_id']; value = row[key]
        if ident not in samples or ident in mapping:
            raise ValueError('Unknown or duplicate sample ID in ' + key + ' table')
        if value is not None and (not isinstance(value, str) or not value.strip() or len(value) > 200 or any(ord(c) < 32 for c in value)):
            raise ValueError(key + ' labels must be nonempty text or null')
        mapping[ident] = value
    if set(mapping) != set(samples): raise ValueError('Missing sample ID in ' + key + ' table')
    return [mapping[s] for s in samples]


def read_label_table(path, config=None):
    """Read explicitly mapped category/group columns with the common XLS reader."""
    from pathlib import Path
    from table_intake import read_grid
    cfg = config or {}
    if not isinstance(cfg, dict) or set(cfg) - {'sheet', 'delimiter', 'encoding', 'header_row', 'id_column', 'value_column', 'kind'}:
        raise ValueError('Unknown label-table mapping fields')
    key = cfg.get('kind')
    if key not in ('category', 'group'): raise ValueError('Choose category or group labels')
    if Path(path).stat().st_size > 10 * 1024**2: raise ValueError('Label tables support at most 10 MB')
    grid, info = read_grid(path, cfg.get('sheet'), cfg.get('delimiter', 'auto'), cfg.get('encoding', 'auto'))
    h = cfg.get('header_row', 1); ic = cfg.get('id_column', 0); vc = cfg.get('value_column', 1)
    if any(isinstance(v, bool) or not isinstance(v, int) for v in (h, ic, vc)):
        raise ValueError('Header row and column indices must be integers')
    if not 1 <= h < len(grid) or ic == vc or not 0 <= ic < len(grid[0]) or not 0 <= vc < len(grid[0]):
        raise ValueError('Choose separate valid sample-ID and label columns after a valid header')
    rows = []
    for row in grid[h:]:
        if not any(row): continue
        if not row[ic].strip() or not row[vc].strip(): raise ValueError('Every nonblank label-table row needs both a sample ID and label')
        rows.append({'sample_id': row[ic], key: row[vc]})
    if not 1 <= len(rows) <= 6000: raise ValueError('Label tables require 1 to 6000 sample rows')
    _ids([r['sample_id'] for r in rows], 'Label-table sample IDs')
    labels_by_id(rows, [r['sample_id'] for r in rows], key)
    return {'rows': rows, 'preview': rows[:8], 'source': info,
            'mapping': {**cfg, 'header_row': h, 'id_column': ic, 'value_column': vc},
            'join_rule': 'Exact original sample ID; file row order is not used for alignment.'}


def resolve(request, data):
    from historical_methods import digest
    method = request['method_id']; selector = request.get('payload', {})
    if method not in METHODS or set(selector) - SELECTOR_KEYS[method]:
        raise ValueError('Invalid study source selector')
    samples = _ids(data.get('sample_ids'), 'Source sample IDs')
    traits = _ids(data.get('trait_names'), 'Source phenotype IDs')
    names = _ids(data.get('covariate_names', []), 'Source covariate IDs', True)
    n = len(samples); trait = selector.get('trait')
    if n > 6000: raise ValueError('Study source exceeds 6000 samples; select an explicit cohort first')
    if trait not in traits: raise ValueError('Choose a phenotype in this exact original matrix source')
    selected_cov = selector.get('covariates', [])
    _ids(selected_cov, 'Selected covariates', True)
    if any(v not in names for v in selected_cov): raise ValueError('Unknown source covariate')
    Y = data.get('Y'); C = data.get('C')
    if C is None:
        if names: raise ValueError('Source covariate names have no corresponding original matrix')
        C = [[] for _ in samples]
    _shape(Y, n, len(traits), 'Source phenotype'); _shape(C, n, len(names), 'Source covariates')
    j = traits.index(trait); ci = [names.index(v) for v in selected_cov]
    outcome = [_number(row[j]) for row in Y]
    covariates = [[_number(row[k]) for k in ci] for row in C]
    provenance = {
        'source_kind': 'aligned_dataset', 'dataset_id': request['dataset_id'],
        'source_hashes': copy.deepcopy(data.get('source_hashes', {})),
        'selected_trait': trait, 'selected_covariates': list(selected_cov),
        'sample_ids_sha256': digest(samples), 'source_sample_n': n,
        'missingness': 'Original missing cells retained; the selected method records its own filtering or fold-local imputation.',
        'kinship_present_in_source': data.get('K') is not None, 'kinship_used': False,
    }
    panel = {'sample_ids': list(samples), 'outcome': outcome, 'covariates': covariates,
             'covariate_names': list(selected_cov), 'provenance': provenance}
    if method == 'hap_omnibus':
        panel['categories'] = labels_by_id(selector.get('category_rows'), samples, 'category')
        if selector.get('reference') is not None: panel['reference'] = selector['reference']
        use = selector.get('use_kinship', False)
        if not isinstance(use, bool): raise ValueError('use_kinship must be Boolean')
        if use:
            K = data.get('K')
            if K is None: raise ValueError('No kinship matrix belongs to this original source')
            _shape(K, n, n, 'Source kinship')
            panel['kinship'] = [[_number(v) for v in row] for row in K]
            provenance['kinship_used'] = True
        provenance['category_definition'] = 'Explicit sample-to-category table; no binary-column combination or automatic phasing.'
        provenance['category_table_sha256'] = digest(selector.get('category_rows'))
    else:
        markers = _ids(data.get('hap_names'), 'Source marker IDs')
        selected = selector.get('markers')
        _ids(selected, 'Selected original markers')
        if any(v not in markers for v in selected): raise ValueError('Unknown source marker ID')
        limit = 64 if method == 'ordinal_association' else 8192
        if len(selected) > limit or n * len(selected) > (1_000_000 if method == 'phenotype_validation' else 2_000_000):
            raise ValueError('Selected original matrix exceeds this method input budget')
        X = data.get('X'); _shape(X, n, len(markers), 'Source genotype')
        mi = [markers.index(v) for v in selected]
        panel.update(genotype=[[_number(row[k]) for k in mi] for row in X], marker_ids=list(selected))
        provenance['selected_columns'] = list(selected)
        provenance['selected_columns_sha256'] = digest(selected)
        if method == 'ordinal_association':
            panel['category_order'] = copy.deepcopy(selector.get('category_order'))
            provenance['sample_design'] = 'Independent-sample fixed-effect ordinal model; no source K is fitted.'
        elif request.get('config', {}).get('split_mode', 'material') == 'group':
            panel['groups'] = labels_by_id(selector.get('group_rows'), samples, 'group')
            if any(v is None for v in panel['groups']): raise ValueError('Validation groups cannot be missing')
            provenance['group_table_sha256'] = digest(selector.get('group_rows'))
    resolved = copy.deepcopy({k: v for k, v in request.items() if k != 'dataset_id'})
    resolved['payload'] = panel
    return resolved, copy.deepcopy(provenance)

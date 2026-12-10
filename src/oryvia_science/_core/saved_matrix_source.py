"""Read completed native-run input matrices without inferring them from effects.

Only the native runs/<identifier>/dataset.json.gz route is admitted here.
The returned receipt describes the bytes actually frozen for this selection.
"""
from __future__ import annotations
import copy
import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import zlib

MAX_SAVED_BYTES = 64*1024**2
MAX_STATUS_BYTES = 1024**2
MAX_CELLS = 8_000_000


def validate_id(ident):
    if not isinstance(ident, str) or not re.fullmatch(r'[A-Za-z0-9_]{1,100}', ident):
        raise ValueError('Invalid saved matrix run identifier')
    return ident


def _linked(path):
    return path.is_symlink() or getattr(path, 'is_junction', lambda: False)()


def _file(folder, name):
    path = folder/name
    if _linked(path) or not path.is_file() or path.resolve().parent != folder.resolve():
        raise ValueError('Saved original input or owner metadata is unavailable')
    return path


def _bounded(path, limit):
    if path.stat().st_size > limit:
        raise ValueError('Saved source exceeds the supported input size; import an explicit matrix subset')
    with path.open('rb') as handle:
        body = handle.read(limit+1)
    if len(body) > limit:
        raise ValueError('Saved source exceeds the supported input size; import an explicit matrix subset')
    return body


def _json(body, name):
    from numeric_json import loads as load_scientific_json
    try:
        value = load_scientific_json(body)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise ValueError(name+' is not valid finite JSON') from exc
    if not isinstance(value, dict):
        raise ValueError(name+' must be a JSON object')
    return value


def _gzip(path, name):
    compressed = _bounded(path, MAX_SAVED_BYTES)
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as handle:
            body = handle.read(MAX_SAVED_BYTES+1)
    except (OSError, EOFError, zlib.error) as exc:
        raise ValueError(name+' could not be decompressed') from exc
    if len(body) > MAX_SAVED_BYTES:
        raise ValueError('Expanded saved source exceeds 64 MB; import an explicit matrix subset')
    return _json(body, name), body, compressed


def _ids(value, name, allow_empty=False):
    if not isinstance(value, list) or (not value and not allow_empty) or any(not isinstance(v, str) or not v.strip() or len(v) > 2000 for v in value) or len({v.strip() for v in value}) != len(value):
        raise ValueError('Saved '+name+' must contain unique original text identifiers')
    return value


def _matrix(value, n, p, name, missing=True):
    if not isinstance(value, list) or len(value) != n or any(not isinstance(row, list) or len(row) != p for row in value):
        raise ValueError('Saved '+name+' dimensions do not match its source IDs')
    if n*max(1, p) > MAX_CELLS:
        raise ValueError('Saved source matrix exceeds the loading budget; import an explicit matrix subset')
    for row in value:
        for number in row:
            if number is None and missing: continue
            try:
                finite = isinstance(number, (int, float)) and not isinstance(number, bool) and math.isfinite(number)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError('Saved '+name+' must contain original finite numeric values'+(' or null' if missing else ''))


def load_saved_matrix(here, ident):
    """Return (dataset, receipt) from one completed, sample-aligned native run."""
    validate_id(ident)
    here = Path(here).resolve()
    runs = here/'runs'
    if _linked(runs) or not runs.is_dir() or runs.resolve().parent != here:
        raise ValueError('Native saved matrix directory is unavailable or linked')
    folder = runs/ident
    if _linked(folder) or not folder.is_dir() or folder.resolve().parent != runs.resolve():
        raise ValueError('Unknown native saved matrix run')
    state_path = _file(folder, 'status.json')
    data_path = _file(folder, 'dataset.json.gz')
    result_path = _file(folder, 'results.json.gz')
    status_bytes = _bounded(state_path, MAX_STATUS_BYTES)
    state = _json(status_bytes, 'Saved owner status')
    if state.get('status') != 'complete' or state.get('id') != ident:
        raise ValueError('Choose a completed native run with matching owner identity')
    data, body, compressed = _gzip(data_path, 'Saved original matrices')
    result, result_body, result_compressed = _gzip(result_path, 'Saved owner result')
    if result.get('run_id') != ident:
        raise ValueError('Saved result owner does not match the requested matrix run')
    samples = _ids(data.get('sample_ids'), 'sample IDs')
    traits = _ids(data.get('trait_names'), 'trait IDs')
    markers = _ids(data.get('hap_names'), 'marker IDs')
    names = _ids(data.get('covariate_names', []), 'covariate names', True)
    n = len(samples)
    _matrix(data.get('X'), n, len(markers), 'genotypes')
    _matrix(data.get('Y'), n, len(traits), 'phenotypes')
    C = data.get('C')
    if C is None:
        if names: raise ValueError('Saved covariate names have no corresponding original matrix')
    else:
        _matrix(C, n, len(names), 'covariates')
    if data.get('K') is not None:
        _matrix(data['K'], n, n, 'relationship covariance', False)
    for field, expected in (('sample_n', n), ('hap_n', len(markers)), ('trait_n', len(traits))):
        if field in state and (type(state[field]) is not int or state[field] != expected):
            raise ValueError('Saved owner dimensions do not match the original matrices')
    if 'sample_n' in result and (type(result['sample_n']) is not int or result['sample_n'] != n):
        raise ValueError('Saved result sample count does not match original matrices')
    if 'trait_names' in result and result['trait_names'] != traits:
        raise ValueError('Saved result trait order does not match original matrices')
    hashes = data.get('source_hashes', {})
    if not isinstance(hashes, dict) or result.get('source_hashes', {}) != hashes:
        raise ValueError('Saved result and original matrix source hashes do not match')
    # Re-read the small owner record to catch state changes while loading.
    if _bounded(state_path, MAX_STATUS_BYTES) != status_bytes:
        raise ValueError('Saved run state changed during matrix selection; reopen the source')
    receipt = {'source_kind': 'completed_local_matrix', 'source_run_id': ident,
               'matrix_run_id': ident, 'source_dataset_file': 'dataset.json.gz',
               'dataset_sha256': hashlib.sha256(body).hexdigest(),
               'dataset_compressed_sha256': hashlib.sha256(compressed).hexdigest(),
               'saved_result_sha256': hashlib.sha256(result_body).hexdigest(),
               'saved_result_compressed_sha256': hashlib.sha256(result_compressed).hexdigest(),
               'saved_status_sha256': hashlib.sha256(status_bytes).hexdigest(),
               'source_hashes': copy.deepcopy(hashes), 'source_sample_n': n,
               'source_trait_n': len(traits), 'source_marker_n': len(markers),
               'matrix_origin': 'Persisted original aligned sample matrices; no association-effect table is converted into genotypes or phenotypes.'}
    return data, receipt


def saved_input_menu(here, ident):
    data, receipt = load_saved_matrix(here, ident)
    encoding = data.get('encoding')
    encoding = {'mode': encoding.get('mode')} if isinstance(encoding, dict) else encoding
    return {'source_run_id': ident, 'trait_names': data['trait_names'], 'hap_names': data['hap_names'],
            'covariate_names': data.get('covariate_names', []), 'encoding': encoding,
            'sample_n': len(data['sample_ids']), 'has_kinship': data.get('K') is not None,
            'source_provenance': receipt}

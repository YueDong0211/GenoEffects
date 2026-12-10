"""Paired environmental responses derived from explicit sample and trait metadata.

No independence approximation is made between environmental measurements.
Derived responses may enter the existing GLM/MLM workflow as separate traits.
"""
from __future__ import annotations
import csv
import hashlib
import io
import json
import math
import statistics
from pathlib import Path
from numeric_json import finite_scalar

REFERENCES = [
    {'title': 'NIST: Analysis of paired observations', 'url': 'https://www.itl.nist.gov/div898/handbook/prc/section3/prc311.htm', 'use': 'Within-unit differences and their descriptive variance.'},
    {'title': 'Kusmec et al. Distinct genetic architectures for phenotype means and plasticities in Zea mays. Nature Plants (2017).', 'url': 'https://doi.org/10.1038/s41477-017-0007-7', 'use': 'Plant phenotypic plasticity can be analysed as a phenotype; this module implements explicit paired differences, not that paper\'s Bayesian reaction-norm model.'}]
MAX_CELLS = 20_000_000  # memory bound, not a statistical threshold


def _identifier(value, label):
    if not isinstance(value, str) or not value.strip() or any(c in value for c in '\t\r\n\x00'):
        raise ValueError(label + ' must be a nonempty text identifier without tabs or newlines')
    return value.strip()


def _value(value):
    if value is None or isinstance(value, str) and value.strip().lower() in ('', 'na', 'n/a', 'nan', 'null', '.'):
        return None
    if isinstance(value, bool):
        raise ValueError('Phenotypes must be numeric values rather than booleans')
    if isinstance(value, float) and math.isnan(value):
        return None
    return finite_scalar(value, 'Phenotype')


def _describe(values):
    values = [v for v in values if v is not None]
    ordered = sorted(values); n = len(values)
    # mean uses exact intermediate sums for binary64 inputs. fmean and the
    # usual even-n median can overflow although the requested mean is finite.
    median = (ordered[n // 2] if n % 2 else statistics.mean(ordered[n // 2 - 1:n // 2 + 1])) if n else None
    try:
        sd = statistics.stdev(values) if n > 1 else None
    except OverflowError as exc:
        raise ValueError('Phenotype standard deviation exceeds finite binary64 range; rescale the measurement unit') from exc
    if sd is not None and not math.isfinite(sd):
        raise ValueError('Phenotype standard deviation exceeds finite binary64 range; rescale the measurement unit')
    return {'n': n, 'mean': statistics.mean(values) if values else None,
            'median': median,
            'sd': sd,
            'minimum': min(values) if values else None, 'maximum': max(values) if values else None}


def analyze_study_design(matrix, sample_ids, trait_ids, metadata, contrasts):
    """Return paired target-minus-baseline vectors plus descriptive source records.

    ``matrix`` is sample x trait. Metadata contains trait_id, phenotype,
    environment and unit, with an optional scale. Each contrast supplies id,
    baseline and target (input trait IDs), and optional effect_direction/delta.
    Unlisted original traits are retained in the input but not inferred as
    environments. Biological replication must be resolved before this input;
    duplicate sample IDs are rejected rather than averaged.
    """
    if not isinstance(metadata, list) or not isinstance(contrasts, list):
        raise ValueError('Metadata and contrasts must be arrays')
    samples = [_identifier(x, 'sample_id') for x in sample_ids]
    traits = [_identifier(x, 'trait_id') for x in trait_ids]
    if not samples or not traits or len(samples) != len(set(samples)) or len(traits) != len(set(traits)):
        raise ValueError('Provide nonempty, unique sample and trait identifiers')
    if len(matrix) != len(samples) or any(len(row) != len(traits) for row in matrix):
        raise ValueError('Matrix dimensions differ from sample or trait identifiers')
    if len(samples) * (len(traits) + len(contrasts)) > MAX_CELLS:
        raise ValueError('Study design exceeds the 20-million-cell memory limit')
    data = [[_value(value) for value in row] for row in matrix]
    by_trait, clean_meta = {}, []
    for row in metadata:
        if not isinstance(row, dict):
            raise ValueError('Trait metadata must contain objects')
        trait = _identifier(row.get('trait_id'), 'metadata trait_id')
        if trait not in traits or trait in by_trait:
            raise ValueError('Unknown or duplicate metadata trait: ' + trait)
        clean = {key: _identifier(row.get(key), key) for key in ('trait_id', 'phenotype', 'environment', 'unit')}
        clean['scale'] = _identifier(row.get('scale', 'original'), 'scale')
        clean['measurement_type'] = row.get('measurement_type', 'quantitative')
        if clean['measurement_type'] not in ('quantitative', 'ordinal'):
            raise ValueError('Paired responses require numeric quantitative or explicitly numeric ordinal measurements')
        if clean['measurement_type'] == 'ordinal' and row.get('ordinal_as_quantitative') is not True:
            raise ValueError('Ordinal paired responses require ordinal_as_quantitative=true')
        clean['ordinal_as_quantitative'] = clean['measurement_type'] == 'ordinal'
        by_trait[trait] = clean
        clean_meta.append(clean)
    derived_ids, derived_meta, summaries, records = [], [], [], []
    vectors = []
    for contrast in contrasts:
        if not isinstance(contrast, dict):
            raise ValueError('Each contrast must be an object')
        ident = _identifier(contrast.get('id'), 'contrast id')
        baseline = _identifier(contrast.get('baseline'), 'baseline trait')
        target = _identifier(contrast.get('target'), 'target trait')
        if ident in traits or ident in derived_ids:
            raise ValueError('Derived trait ID collides with an input or another contrast: ' + ident)
        if baseline == target or baseline not in by_trait or target not in by_trait:
            raise ValueError('Each contrast needs two distinct input traits with explicit metadata')
        a, b = by_trait[baseline], by_trait[target]
        if any(a[key] != b[key] for key in ('phenotype', 'unit', 'scale', 'measurement_type')):
            raise ValueError('Paired traits must share phenotype, unit, scale and measurement type: ' + ident)
        if a['environment'] == b['environment']:
            raise ValueError('Baseline and target environments must differ: ' + ident)
        direction = contrast.get('effect_direction', 'unknown')
        if direction not in ('higher', 'lower', 'unknown'):
            raise ValueError('effect_direction must be higher, lower or unknown')
        delta = contrast.get('delta')
        if delta is not None:
            delta = _value(delta)
            if delta is None or delta < 0:
                raise ValueError('A declared effect threshold must be a finite nonnegative number')
        ja, jb = traits.index(baseline), traits.index(target)
        difference, paired_a, paired_b = [], [], []
        incomplete = {'baseline_missing': 0, 'target_missing': 0, 'both_missing': 0}
        for sample, row in zip(samples, data):
            left, right = row[ja], row[jb]
            status = 'paired' if left is not None and right is not None else 'both_missing' if left is None and right is None else 'baseline_missing' if left is None else 'target_missing'
            value = right - left if status == 'paired' else None
            if value is not None and not math.isfinite(value):
                raise ValueError('Paired subtraction overflowed: ' + ident + ' / ' + sample)
            difference.append(value)
            if status == 'paired':
                paired_a.append(left)
                paired_b.append(right)
            else:
                incomplete[status] += 1
            records.append({'contrast_id': ident, 'sample_id': sample, 'baseline_trait': baseline, 'target_trait': target,
                            'baseline_value': left, 'target_value': right, 'difference': value, 'status': status})
        ds = _describe(difference)
        summaries.append({'contrast_id': ident, 'phenotype': a['phenotype'], 'baseline': baseline, 'target': target,
                          'baseline_environment': a['environment'], 'target_environment': b['environment'],
                          'unit': a['unit'], 'scale': a['scale'], 'n_total': len(samples), 'n_paired': ds['n'],
                          'mean_difference': ds['mean'], 'median_difference': ds['median'], 'sd_difference': ds['sd'],
                          'minimum_difference': ds['minimum'], 'maximum_difference': ds['maximum'],
                          'paired_baseline_mean': _describe(paired_a)['mean'], 'paired_target_mean': _describe(paired_b)['mean'],
                          **incomplete, 'mean_inference': 'descriptive_only'})
        dm = {'trait_id': ident, 'phenotype': a['phenotype'], 'unit': a['unit'], 'effect_unit': a['unit'], 'scale': a['scale'],
              'baseline_trait': baseline, 'target_trait': target, 'baseline_environment': a['environment'], 'target_environment': b['environment'],
              'derivation': 'target_minus_baseline_within_sample', 'trait_type': 'quantitative', 'source_measurement_type': a['measurement_type'],
              'effect_direction': direction}
        if delta is not None:
            dm['delta'] = delta
        derived_meta.append(dm)
        derived_ids.append(ident)
        vectors.append(difference)
    overview = []
    for row in clean_meta:
        j = traits.index(row['trait_id'])
        desc = _describe([x[j] for x in data])
        overview.append({**row, **desc, 'n_total': len(samples), 'n_missing': len(samples)-desc['n']})
    derived = [[vector[i] for vector in vectors] for i in range(len(samples))]
    source_bytes = json.dumps({'sample_ids': samples, 'trait_ids': traits, 'matrix': data}, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf8')
    return {'schema': 'oryvia.study_design.v1', 'status': 'complete', 'sample_ids': samples,
            'original_trait_ids': traits, 'trait_metadata': clean_meta, 'environment_overview': overview,
            'derived_trait_ids': derived_ids, 'derived_matrix': derived, 'derived_metadata': derived_meta,
            'contrast_summary': summaries, 'sample_records': records,
            'input_sha256': hashlib.sha256(source_bytes).hexdigest(), 'references': REFERENCES,
            'method': {'difference': 'D_i = Y_i,target - Y_i,baseline',
                       'mean': 'mean(D_i), using complete pairs for each contrast',
                       'sd': 'sqrt(sum((D_i - mean(D))^2)/(n_paired - 1))',
                       'missingness': 'pairwise complete observations; no imputation or replicate averaging',
                       'inference': 'Descriptive paired responses; no mean P value or confidence interval is manufactured.',
                       'downstream': 'Scan each derived response with the selected GLM/MLM and its covariates/kinship; this is not a joint multi-environment model.',
                       'direction': 'A positive difference means target exceeds baseline; favourable direction must be declared for the contrast.'}}


def _tsv(rows, columns=None):
    columns = columns or list(dict.fromkeys(k for row in rows for k in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns, delimiter='\t', lineterminator='\n')
    writer.writeheader()
    writer.writerows({k: '' if row.get(k) is None else row.get(k, '') for k in columns} for row in rows)
    return stream.getvalue()


def write_study_design(result, outdir):
    """Write analysis outputs into a caller-owned new result subdirectory."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    tables = {'trait_metadata.tsv': result['trait_metadata'], 'environment_overview.tsv': result['environment_overview'],
              'paired_contrasts.tsv': result['contrast_summary'], 'paired_sample_records.tsv': result['sample_records'],
              'derived_trait_metadata.tsv': result['derived_metadata']}
    tables['derived_phenotype.tsv'] = [dict(zip(['sample_id']+result['derived_trait_ids'], [sample]+row)) for sample, row in zip(result['sample_ids'], result['derived_matrix'])]
    for name, rows in tables.items():
        (out/name).write_text(_tsv(rows), encoding='utf8')
    (out/'study_design.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    return {name: str(out/name) for name in [*tables, 'study_design.json']}

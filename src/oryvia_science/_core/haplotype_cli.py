"""File-based adapter for the same haplotype engine used by the workstation."""
from __future__ import annotations
import base64
import copy
import csv
import gzip
import io
import json
import sys
from pathlib import Path


def matrix_text(ids, columns, rows):
    stream = io.StringIO()
    writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
    writer.writerow(['sample_id', *columns])
    writer.writerows([key, *['' if value is None else value for value in row]] for key, row in zip(ids, rows))
    return stream.getvalue()


def example():
    import numpy as np
    rng = np.random.default_rng(24017)
    x = rng.binomial(1, .35, size=(48, 16))
    x[:, 1] = x[:, 0]
    y = np.column_stack((-1.8*x[:, 0] + rng.normal(0, .4, 48),
                         1.4*x[:, 2] + rng.normal(0, .5, 48)))
    ids = [f'S{i+1:03d}' for i in range(48)]
    return {'module': 'haplotype', 'synthetic': True,
            'files': [
                {'role': 'phenotype', 'name': 'phenotype.tsv', 'text': matrix_text(ids, ['trait_lower', 'trait_higher'], y)},
                {'role': 'haplotype', 'name': 'haplotype.tsv', 'text': matrix_text(ids, [f'H{i+1:02d}' for i in range(16)], x)}],
            'input_options': {'hap_encoding': 'binary', 'phenotype_orientation': 'samples_rows', 'haplotype_orientation': 'samples_rows'},
            'config': {'bayes_backend': 'single_trait_eb', 'modules': ['association', 'stability', 'response'],
                       'directions': {'trait_lower': 'lower', 'trait_higher': 'higher'},
                       'min_carriers': 3, 'stability_top_n': 3}}


# Progress goes to standard error as plain lines. It never decreases within a run, and --quiet prints none.
PROGRESS = {'quiet': False, 'best': -1.0}


def report_progress(value, message):
    if PROGRESS['quiet']:
        return
    PROGRESS['best'] = max(PROGRESS['best'], float(value))
    print(f"progress {PROGRESS['best']:6.1f}%  {message}", file=sys.stderr, flush=True)


def run(dest, payload, base, workers=1):
    """workers: worker processes for the adjusted traits and the posterior steps; the outputs do not depend on it."""
    from time import perf_counter
    PROGRESS['best'] = -1.0
    started = perf_counter()
    import workstation_extensions as W
    from engine import run_analysis, validate_config
    from gwas_adapter import table_tsv
    from io_tables import load_dataset
    from supplement_modules import augment_results

    dest, base = Path(dest), Path(base)
    entries = payload.get('files', [])
    if not isinstance(entries, list):
        raise ValueError('Haplotype files must be a list with explicit roles.')
    allowed = {'phenotype', 'haplotype', 'covariates', 'kinship', 'groups', 'annotation'}
    files, originals = {}, []
    for entry in entries:
        role = entry.get('role')
        if role not in allowed or role in files:
            raise ValueError('Use unique input roles: ' + ', '.join(sorted(allowed)))
        if 'path' in entry:
            path = Path(entry['path']).expanduser()
            path = path if path.is_absolute() else base / path
            raw, name = path.read_bytes(), path.name
        else:
            name = entry.get('name') or entry.get('filename') or role + '.tsv'
            if 'text' in entry:
                raw = str(entry['text']).encode('utf8')
            elif 'data_base64' in entry or 'base64' in entry:
                raw = base64.b64decode(entry.get('data_base64', entry.get('base64')), validate=True)
            else:
                raise ValueError('Supply a path, text or data_base64 for ' + role)
        name = W.safe_name(name)
        target = dest / 'inputs' / role / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        files[role] = {'filename': name, 'data_base64': base64.b64encode(raw).decode('ascii')}
        if entry.get('sheet'):
            files[role]['sheet'] = entry['sheet']
        originals.append({'role': role, 'file': target.relative_to(dest).as_posix(),
                          'bytes': len(raw), 'sha256': W.digest(target)})
    dataset = load_dataset(files, payload.get('input_options', {}))
    config = copy.deepcopy(payload.get('config', {}))
    from workflow_capabilities import validate_modules
    config = validate_modules(dataset, config)
    config = validate_config(config, dataset)
    from effect_pipeline import configuration as pipeline_configuration
    config['effect_pipeline'] = pipeline_configuration(config.get('effect_pipeline'), dataset)
    if config.get('bayes_backend') == 'mashr':
        config['native_output_dir'] = str((dest / 'native_mash').resolve())
    W.json_save(dest / 'config.json', config)
    # Run facts, not results: the worker count is not part of any output table or result.json.
    W.json_save(dest / 'run_facts.json', {'workers': int(workers), 'blas_threads_per_worker': 1,
                                          'scope': 'adjusted traits and posterior chunks; outputs do not depend on workers'})
    W.json_save(dest / 'input_manifest.json', originals)
    W.json_save(dest / 'input_report.json', dataset['input_report'])
    W.json_save(dest / 'source_hashes.json', dataset['source_hashes'])
    (dest / 'dataset.json.gz').write_bytes(gzip.compress(json.dumps(dataset, ensure_ascii=False, allow_nan=False).encode('utf8'), mtime=0))

    result = augment_results(dataset, run_analysis(dataset, config, progress=report_progress, workers=workers), config)
    from effect_pipeline import _upstream_fit_status
    # A completed process may still lack a requested trait's estimable posterior.
    # Apply the same scientific coverage contract with or without extra stages.
    result['core_fit_status'] = _upstream_fit_status(result)
    result.update(execution_status='complete' if result['core_fit_status']['status'] == 'complete' else 'partial',
                  entrypoint='CLI', config=config,
                  input_report=dataset['input_report'], source_hashes=dataset['source_hashes'],
                  trait_names=dataset['trait_names'], sample_n=len(dataset['sample_ids']),
                  synthetic=payload.get('synthetic') is True)
    if config['effect_pipeline'] is not None:
        from effect_pipeline import calculate
        result['effect_pipeline'] = calculate(dataset, result, config['effect_pipeline'],
                                              dest / 'effect_pipeline', report_progress, workers=workers)
        if result['effect_pipeline']['status'] != 'complete':
            result['execution_status'] = 'partial'
    # Long per-row lists are written once as tables/*.tsv.gz by the result writer
    # (result_tables.externalize); short ones keep their historical TSV files.
    from result_tables import PREVIEW_ROWS
    if len(result.get('rows', [])) <= PREVIEW_ROWS:
        (dest / 'association_results.tsv').write_text(table_tsv(result.get('rows', [])), encoding='utf8')
    if len(result.get('pattern_rows', [])) <= PREVIEW_ROWS:
        (dest / 'pattern_results.tsv').write_text(table_tsv(result.get('pattern_rows', [])), encoding='utf8')
    for name, value in result.get('moduleOutputs', {}).items():
        W.json_save(dest / 'modules' / (W.safe_name(name) + '.json'), value)
    if len(result.get('components', [])) <= PREVIEW_ROWS:
        W.json_save(dest / 'posterior_components.json', result.get('components', []))
    W.json_save(dest / 'methods.json', result.get('methods', {}))
    W.json_save(dest / 'quality.json', result.get('quality', {}))
    W.json_save(dest / 'core_fit_status.json', result['core_fit_status'])
    W.json_save(dest / 'run_facts.json', {'workers': int(workers), 'blas_threads_per_worker': 1,
                                          'seconds': round(perf_counter() - started, 3),
                                          'scope': 'adjusted traits and posterior chunks; outputs do not depend on workers'})
    return result

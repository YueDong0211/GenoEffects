"""Plain-words summary, methods paragraph and replay command for an effects run folder.

Everything is read from the run's own records (result.json, methods.json, pattern_results.tsv, config.json);
nothing is typed in by hand, and no timestamps are written, so a repeated run writes the same bytes.
"""
from __future__ import annotations

import csv
import json
import shlex
from pathlib import Path

OUTPUT_TOKEN = '@OUTPUT@'
# Options whose value names an input table; the replay command gives those files by absolute path.
INPUT_OPTIONS = ('-g', '--genotypes', '-p', '--phenotypes', '-r', '--request', '-c', '--covariates',
                 '--annotation', '--kinship')
RECORD_KEYS_SKIPPED = ('references', 'limitations', 'parameters')


def _load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _pattern_rows(path):
    if not Path(path).is_file():
        return []
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def _number(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def saved_command(argv):
    """The effects command as typed, with input files made absolute and the output folder replaced by a token."""
    from runscope import portable_argv
    return portable_argv(argv, INPUT_OPTIONS)


def reproduce_text(tokens):
    parts = ['genoeffects', 'effects']
    for token in tokens:
        parts.append('"$out"' if token == OUTPUT_TOKEN else shlex.quote(token))
    if '"$out"' not in parts:
        parts += ['-o', '"$out"']
    return ('#!/bin/sh\n'
            '# Reproduces this effects run with the same inputs and settings.\n'
            '# Usage: sh reproduce.sh NEW_FOLDER      (NEW_FOLDER must not exist; default effects_repeat)\n'
            'set -eu\n'
            'out=${1:-effects_repeat}\n'
            + ' '.join(parts) + '\n')


def _describe(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def methods_text(record):
    lines = ['# Methods', '', 'Each entry below is copied from the run record (methods.json).', '']
    for key, value in record.items():
        if key in RECORD_KEYS_SKIPPED:
            continue
        lines.append(f'- **{key}**: {_describe(value)}')
    lines += ['', '## Settings', '']
    for name, item in (record.get('parameters') or {}).items():
        value = item.get('value') if isinstance(item, dict) else item
        role = item.get('role') if isinstance(item, dict) else ''
        lines.append(f'- {name} = {_describe(value)}' + (f' ({role})' if role else ''))
    lines += ['', '## References', '']
    for ref in record.get('references') or []:
        lines.append(f"- {ref.get('method', '')}: {ref.get('citation', '')} {ref.get('url', '')}".rstrip())
    lines += ['', '## Limitations', '']
    for note in record.get('limitations') or []:
        lines.append(f'- {note}')
    lines.append('')
    return '\n'.join(lines)


def summary_text(result, config, rows, record=None):
    estimable = [r for r in rows if r.get('status') == 'OK']
    passing = [r for r in estimable if (_number(r.get('q_value')) is not None and _number(r.get('q_value')) <= 0.05)]
    modules = (config.get('effect_pipeline') or {}).get('modules') or []
    lines = ['GenoEffects effect estimation: summary', '=' * 40, '', 'What was run']
    lines.append(f"  Traits: {', '.join(result.get('trait_names', []))} ({len(result.get('trait_names', []))}).")
    lines.append(f"  Samples: {result.get('sample_n')}; genotype patterns: {len(result.get('patterns', []) or [])}.")
    lines.append(f"  Estimation: {config.get('bayes_backend', 'single_trait_eb')}; posterior steps: "
                 + (', '.join(modules) if modules else 'the defaults') + '.')
    lines.append(f"  Status: {result.get('execution_status')}.")
    parameters = (record or {}).get('parameters') or {}
    standard = parameters.get('eb_se_adjustment') or {}
    if standard:
        lines.append(f"  Standard errors: {standard.get('value')} (requested: {standard.get('requested') or 'default rule'}); "
                     f"t_tail_match on {standard.get('rows_t_tail_match')} of {standard.get('rows')} rows.")
    ties = parameters.get('pareto_tie_tolerance') or {}
    if ties:
        lines.append(f"  Pareto layers: ties within {ties.get('value')} (numerical rounding, not a statistical margin).")
    lines += ['', 'What the results show',
              f'  Pattern-trait rows: {len(rows)}; with status OK: {len(estimable)}.',
              f'  Rows with q_value <= 0.05 (Benjamini-Hochberg within each trait): {len(passing)}.',
              '  A row that is not OK keeps its status in pattern_results.tsv; no effect is reported for it.',
              '', 'What to open next',
              '  pattern_results.tsv       one row per genotype pattern and trait: effect, standard error, p and q values',
              '  completion_receipt.json   the status and checks of the run',
              '  methods.md                the methods paragraph, the settings and the references',
              '  reproduce.sh              the command that produced this folder',
              '  This version writes no figures or report.html for effect runs.']
    return '\n'.join(lines) + '\n'


# Options that change how a run is reported or resumed, not what it computes: they are left out of the saved command.
RUN_OPTIONS = ('--resume', '--quiet', '--verbose')


def command_tokens(argv):
    """The effects command for comparison and for the saved record, without the options that only steer the run."""
    return saved_command([token for token in argv if token not in RUN_OPTIONS])


def effect_identity(argv, payload, file_records):
    """Bind the effective request (including embedded tables), referenced bytes and scientific code."""
    import hashlib
    from hpc_pipeline import canonical
    from runscope import inference_identity
    return {'schema': 'genoeffects.effects.resume.v1', 'argv': command_tokens(argv),
            'request_sha256': hashlib.sha256(canonical(payload)).hexdigest(),
            'inputs': file_records, 'inference_sha256': inference_identity(payload)}


def effect_results(bundle):
    names = ('result.json', 'output_index.json', 'status.json', 'completion_receipt.json',
             'summary.txt', 'methods.md', 'reproduce.sh')
    return (*names, 'bundle.zip') if bundle else names


def resume_decision(dest, identity, bundle):
    """('complete' | 'rerun' | 'refuse', message) for an existing output folder given --resume."""
    dest = Path(dest)
    try:
        saved = json.loads((dest / 'command.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return 'refuse', f'{dest} is not a run folder of this command; choose a new output directory.'
    if not isinstance(saved, dict) or saved.get('schema') != identity['schema']:
        return 'refuse', f'{dest} has no verified input and runtime record; choose a new output directory.'
    if saved.get('argv') != identity['argv']:
        return 'refuse', f'{dest} holds a different command; choose a new output directory.'
    if saved.get('inputs') != identity['inputs'] or saved.get('request_sha256') != identity['request_sha256']:
        return 'refuse', f'input or effective request changed since the saved run in {dest}; choose a new output directory.'
    if not identity['inference_sha256'] or saved.get('inference_sha256') != identity['inference_sha256']:
        return 'refuse', f'{dest} has a different or unverified scientific runtime; choose a new output directory.'
    try:
        state = json.loads((dest / 'status.json').read_text(encoding='utf-8'))
        receipt = _load(dest / 'completion_receipt.json')
        status = state.get('status') if isinstance(state, dict) else None
        if not isinstance(receipt, dict) or receipt.get('analysis_status') != status:
            status = None
    except (OSError, ValueError):
        status = None
    if status in ('complete', 'partial'):
        from runscope import completed_code
        if completed_code(dest, effect_results(bundle)) == (0 if status == 'complete' else 2):
            return 'complete', f'complete  {dest} already holds this run; nothing was run'
    return 'rerun', f'unfinished  {dest} holds this command without a finished result; running it again from the start'


def write_effect_documents(dest, argv):
    """Write summary.txt, methods.md and reproduce.sh beside the effects results."""
    dest = Path(dest)
    result = _load(dest / 'result.json')
    record = _load(dest / 'methods.json') if (dest / 'methods.json').is_file() else {}
    config = _load(dest / 'config.json') if (dest / 'config.json').is_file() else {}
    rows = _pattern_rows(dest / 'pattern_results.tsv')
    (dest / 'summary.txt').write_text(summary_text(result, config, rows, record), encoding='utf-8', newline='\n')
    (dest / 'methods.md').write_text(methods_text(record), encoding='utf-8', newline='\n')
    (dest / 'reproduce.sh').write_text(reproduce_text(saved_command(argv)), encoding='utf-8', newline='\n')

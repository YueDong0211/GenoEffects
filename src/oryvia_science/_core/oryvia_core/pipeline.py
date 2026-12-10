"""One run, start to finish: normalise inputs, add structure covariates, scan, summarise.

Runs in a worker process (Workstation) or in the calling process (GenoEffects CLI).
Every step writes to a temporary name and renames, so a retried step never leaves half a file.
"""
from __future__ import annotations

import importlib
import json
import multiprocessing
import os
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import CORE_VERSION, RUN_SCHEMA
from . import intake
from .intake import IntakeError, normalise, principal_components, principal_components_plink, sha256, top_components, vcf_genotypes, write_covariates
from .plan import engine_config, inflation_diagnostic, plan_gwas
from .figures import summarise
from .profile import profile
from .provenance import provenance_record

HEARTBEAT_SECONDS = 2.0
CANCEL_POLL_SECONDS = 0.25   # how often the worker looks for a cancel request, also while a block is being computed
PC_MARKERS = 10000   # markers used for principal components, evenly spaced over the genotype file
# Copies that only the scan needed. results.sqlite stays: the results and figure pages read it.
INTERMEDIATE_FILES = (Path('results') / 'genotypes.bin', Path('results') / 'genotypes.bed', Path('inputs') / 'genotype.tsv')


# Written after the report is taken (the report is stored inside summary.json, status.json changes as the run ends).
REPORT_EXCLUDED = frozenset(['summary.json', 'status.json'])


def _file_sizes(run_dir):
    sizes = {}
    for path in Path(run_dir).rglob('*'):
        if path.is_file() and not path.is_symlink():
            rel = path.relative_to(run_dir).as_posix()
            if rel not in REPORT_EXCLUDED:
                sizes[rel] = path.stat().st_size
    return sizes


def clean_intermediates(run_dir, keep=False):
    """Delete the scan-only copies unless keep; return the disk report stored in summary.json."""
    run_dir = Path(run_dir)
    removed = []
    if not keep:
        for rel in INTERMEDIATE_FILES:
            target = run_dir / rel
            if target.is_file():
                removed.append({'file': rel.as_posix(), 'bytes': target.stat().st_size})
                target.unlink()
    sizes = _file_sizes(run_dir)
    top = sorted(sizes.items(), key=lambda kv: kv[1], reverse=True)[:12]
    return {'total_bytes': sum(sizes.values()), 'largest_files': [{'file': k, 'bytes': v} for k, v in top],
            'removed': removed, 'freed_bytes': sum(r['bytes'] for r in removed), 'kept_intermediates': bool(keep),
            'kept_by_design': ['results/results.sqlite: read by the results and figure pages'],
            'excludes': sorted(REPORT_EXCLUDED),
            'note': 'Set request keep_intermediates to true to keep the genotype copy after the run.'}


class Cancelled(Exception):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    """Write a JSON record atomically. The temporary name is unique to this write, so two writers never share it; on
    Windows the rename can fail while another process has the file open for reading, so it is retried briefly."""
    path = Path(path)
    tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False, default=str), encoding='utf-8')
        for attempt in range(20):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        tmp.unlink(missing_ok=True)


def read_json(path):
    """Read a JSON record. Retried briefly: on Windows a reader can meet the moment a writer renames a new record
    over the file (the file is locked or briefly absent). A file that is really gone raises after about 0.4 s."""
    path = Path(path)
    for attempt in range(20):
        try:
            return json.loads(path.read_text(encoding='utf-8'))
        except (PermissionError, FileNotFoundError):
            if attempt == 19:
                raise
            time.sleep(0.02)


def engine():
    """The single association engine shared by both products."""
    return importlib.import_module('oryvia_core.association')


class Status:
    """Single writer of status.json for one run, with a heartbeat thread and a cancellation watchdog."""

    def __init__(self, run_dir):
        self.path = Path(run_dir) / 'status.json'
        self.cancel_flag = Path(run_dir) / 'cancel.request'
        self.state = read_json(self.path) if self.path.exists() else {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._beat, daemon=True)
        self.watchdog = threading.Thread(target=self._watch, daemon=True)

    def _beat(self):
        while not self.stop.wait(HEARTBEAT_SECONDS):
            self.update()

    def _watch(self):
        """Stops the run soon after a cancel request, also while a long block is being computed.

        The progress checks only run between blocks; this thread does not wait for them. Scan processes are ended
        first, so that no memory stays in use after the run has stopped, and then the process exits.
        """
        while not self.stop.wait(CANCEL_POLL_SECONDS):
            if self.cancel_flag.exists():
                for child in multiprocessing.active_children():
                    child.kill()
                if self.state.get('status') not in ('complete', 'failed'):   # a run that has finished keeps its result
                    self.update(status='cancelled', finished_at=now())
                os._exit(0)

    def update(self, **fields):
        with self.lock:
            self.state.update(fields, heartbeat_at=time.time(), pid=os.getpid())
            write_json(self.path, self.state)

    def progress(self, update):
        if self.cancel_flag.exists():
            raise Cancelled()
        self.update(progress=update)


def add_structure(sources, pcs, genotype_format, dosage_field, ploidy, inputs, progress=None):
    """Add the first pcs principal components of the genotype data as covariates, written to inputs.

    Shared by every entry point that runs an association scan, so that the structure adjustment is decided in one
    place. Returns (sources, structure, provenance): the structure record and the provenance keys the run records.
    """
    structure = {'requested': pcs, 'components': 0}
    provenance = {}
    if pcs <= 0:
        return sources, structure, provenance
    if progress:
        progress({'stage': 'structure', 'completed': 0, 'total': None, 'message': f'Computing {pcs} principal components'})
    genotype = next(s for s in sources if s['role'] == 'genotype')
    phenotype = next(s for s in sources if s['role'] == 'phenotype')
    pheno_ids = engine()._small_table(phenotype)[1]
    receipt = {}
    if genotype_format == 'vcf':
        ids, x, receipt = vcf_genotypes(genotype['path'], pheno_ids, PC_MARKERS, dosage_field, ploidy)
        scores, ratio, varying = top_components(ids, x, pcs)
        receipt.update(markers_with_variation=varying, samples=len(ids),
                       selection_rule='VCF records at evenly spaced places through the file (biallelic, same GT/DS rules as the scan)')
    elif genotype.get('format') == 'plink_bed':
        ids, scores, ratio = principal_components_plink(genotype, pheno_ids, pcs, PC_MARKERS, receipt)
    else:
        ids, scores, ratio = principal_components(genotype['path'], pheno_ids, pcs, PC_MARKERS, receipt)
    k = int(scores.shape[1])
    if k:
        existing = next((s['path'] for s in sources if s['role'] == 'covariates'), None)
        cov_path = Path(inputs) / 'covariates_with_pcs.tsv'
        write_covariates(cov_path, ids, scores, existing)
        sources = [s for s in sources if s['role'] != 'covariates'] + [
            {'role': 'covariates', 'path': cov_path, 'name': 'covariates_with_pcs.tsv'}]
    method = (f'Eigen-decomposition of the standardised genotype relationship matrix (Price et al., 2006) '
              f'from {receipt.get("markers_with_variation", 0)} variable markers (at most {PC_MARKERS}, evenly spaced)')
    structure.update(components=k, explained_variance_ratio=[float(v) for v in ratio], markers=receipt, method=method)
    if k < pcs:
        structure['note'] = (f'{k} of {pcs} requested components could be computed; the number is limited by the '
                             'samples and by markers that vary.')
    provenance.update(principal_components=k, principal_component_names=[f'PC{i + 1}' for i in range(k)],
                      principal_component_method=method)
    return sources, structure, provenance


def _population_dataset(sources):
    """The dataset description the planner reads, from the roles the caller gave (no upload IDs)."""
    files = []
    for index, source in enumerate(sources):
        path = Path(source['path'])
        files.append({'upload_id': f'{index:032d}', 'path': path, 'name': source.get('name') or path.name,
                      'sha256': sha256(path), 'role': source['role']})
    # Inputs the engine would refuse are still planned here: the engine then raises its own message, in its own order
    # (the structure decision is recorded from the data either way).
    dataset = intake.assemble(files)
    dataset['profile'] = profile(dataset)
    return dataset


def run_planned_population(sources, config, run_dir, *, progress=None, workers=1, memory_budget_bytes=None, import_cache=None):
    """An association scan for the entry points other than the v1 route (the legacy population jobs and the research
    CLI). The structure adjustment is decided by the planner, as in execute(): the number of components comes from the
    genotype data (Tracy-Widom test), or the plan records why it could not decide. A scan with no structure adjustment
    happens only when the plan decided it from the data (no significant axis, or fewer than 50 samples) or when the
    caller set structure_pcs; the record then says so and carries the genomic inflation factor of the first trait.
    The other settings are the caller's, as before. Outputs go directly into run_dir, as before.
    """
    run_dir = Path(run_dir)
    inputs = run_dir / 'inputs'
    inputs.mkdir(parents=True, exist_ok=True)
    overrides = {'structure_pcs': config['structure_pcs']} if config.get('structure_pcs') is not None else {}
    dataset = _population_dataset(sources)
    plan = plan_gwas(dataset, overrides)
    setting = plan['params']['structure_pcs']
    genotype_format = next(c for c in dataset['files'] if c['role'] == 'genotype').get('format')
    sources, structure, provenance = add_structure(sources, int(setting['value']), genotype_format,
                                                   config.get('dosage_field', 'GT'), int(config.get('ploidy', 2)),
                                                   inputs, progress)
    structure.update(source=setting.get('source'), set_by_user=bool(setting.get('set_by_user')),
                     reason=setting.get('reason'), unadjusted=structure['components'] == 0)
    settings = {k: v for k, v in config.items() if k != 'structure_pcs'}
    result = engine().run_population(sources, settings, run_dir, progress=progress, provenance=provenance,
                                     workers=workers, memory_budget_bytes=memory_budget_bytes, import_cache=import_cache)
    result['structure'] = structure
    if structure['unadjusted']:
        traits = result['summary']['trait_names']
        if traits:
            first = summarise(run_dir, traits[:1])[0]
            structure['inflation'] = {'trait': traits[0], 'lambda_gc': first['lambda_gc']}
    return result


def execute(run_dir):
    """Execute the run described by run_dir/request.json. Returns the final status."""
    run_dir = Path(run_dir)
    request = read_json(run_dir / 'request.json')
    status = Status(run_dir)
    status.thread.start()
    status.watchdog.start()
    try:
        if status.cancel_flag.exists():
            raise Cancelled()
        status.update(status='running', started_at=now(), core_version=CORE_VERSION,
                      progress={'stage': 'normalise', 'completed': 0, 'total': None, 'message': 'Reading input files'})
        dataset, plan = request['dataset'], request['plan']
        inputs = run_dir / 'inputs'
        normalised = normalise(dataset, inputs, progress=status.progress,
                               case_folding=bool((dataset.get('sample_match') or {}).get('case_folding')))
        plan = json.loads(json.dumps(plan))
        plan['encoding']['engine_encoding'] = normalised['engine_encoding']
        plan['encoding']['ploidy'] = normalised['ploidy']
        sources = normalised['sources']
        config = engine_config(plan, request.get('name') or 'GWAS')
        provenance = {'counted_allele_rule': normalised['report'].get('counted_allele_rule')}
        pcs = int(plan['params']['structure_pcs']['value'])
        sources, structure, structure_provenance = add_structure(
            sources, pcs, normalised['report'].get('genotype_format'), config['dosage_field'], config['ploidy'],
            inputs, status.progress)
        structure['source'] = plan['params']['structure_pcs'].get('source')
        provenance.update(structure_provenance)
        results = run_dir / 'results'
        results.mkdir(exist_ok=True)
        status.progress({'stage': 'scan', 'completed': 0, 'total': None, 'message': 'Testing markers'})
        compute = plan.get('resources') or {}
        result = engine().run_population(
            [dict(s, path=Path(s['path'])) for s in sources],   # keeps a PLINK .bed's bim and fam, and its format
            config, results, progress=status.progress, provenance=provenance,
            workers=int(compute.get('workers') or 1), memory_budget_bytes=compute.get('memory_budget_bytes'),
            import_cache=request.get('import_cache') or None)
        status.progress({'stage': 'summarise', 'completed': 0, 'total': None, 'message': 'Summarising traits'})
        traits = result['summary']['trait_names']
        method = result['method']
        summary = {'schema': RUN_SCHEMA, 'core_version': CORE_VERSION, 'name': config['name'],
                   'sample_n': result['sample_n'], 'variant_n': result['variant_n'], 'traits': summarise(results, traits),
                   'structure': structure, 'intake': normalised['report'], 'plan': plan, 'engine_config': config,
                   'scientific_status': result.get('scientific_status'),
                   'analysis': {k: method[k] for k in ('scope', 'structure_adjustment', 'multiple_testing', 'counted_allele',
                                                       'marker_qc', 'sample_qc')},
                   'replay': {'settings': {k: v['value'] for k, v in plan['params'].items()},
                              'principal_components_added': structure['components']}}
        summary['provenance'] = provenance_record({'engine_config': config, 'principal_components': structure.get('components', 0),
                                                   'settings': {k: v['value'] for k, v in plan['params'].items()}})
        summary['compute'] = {k: compute.get(k) for k in ('mode', 'workers', 'memory_budget_bytes', 'cores', 'physical_cores',
                                                          'memory_available_bytes', 'basis')}
        summary['storage'] = clean_intermediates(run_dir, keep=bool(request.get('keep_intermediates')))
        # Recommendations are reported, never applied: the analysis above ran with the model the plan chose.
        relation = plan.get('model_recommendation')
        summary['model_recommendations'] = [relation] if relation else []
        summary['inflation_diagnostic'] = inflation_diagnostic(config['model'], summary['traits'])
        write_json(run_dir / 'summary.json', summary)
        status.update(status='complete', finished_at=now(),
                      progress={'stage': 'complete', 'completed': 1, 'total': 1, 'message': 'Finished'},
                      result={k: summary[k] for k in ('sample_n', 'variant_n', 'traits')})
    except Cancelled:
        status.update(status='cancelled', finished_at=now())
    except IntakeError as error:
        status.update(status='failed', finished_at=now(), error=error.as_dict())
    except MemoryError:
        status.update(status='failed', finished_at=now(),
                      error={'code': 'out_of_memory', 'message': 'The computer ran out of memory.',
                             'hint': 'Lower the block size or close other programs, then run again.', 'retryable': True})
    except OSError as error:
        # A file of the run was removed, renamed or locked while the run worked. Say which file, and what to do.
        try:
            (run_dir / 'error.log').write_text(traceback.format_exc(), encoding='utf-8')
        except OSError:
            pass
        name = Path(error.filename).name if getattr(error, 'filename', None) else 'a file of the run'
        if isinstance(error, FileNotFoundError):
            message = (f'{name} was removed while the run was working, so the run cannot continue. Start the analysis '
                       'again, and do not delete a run folder while it runs.')
        else:
            message = (f'{name} could not be read or written while the run was working ({error.strerror or error}). '
                       'Close other programs that use it, then start the analysis again.')
        try:
            status.update(status='failed', finished_at=now(),
                          error={'code': 'run_file_unavailable', 'message': message,
                                 'hint': 'Details are in error.log in the run folder.', 'retryable': True})
        except OSError:
            pass   # the run folder itself is gone; the engine reports the run as not found
    except Exception as error:  # reported to the user with the log path
        (run_dir / 'error.log').write_text(traceback.format_exc(), encoding='utf-8')
        code = 'binary_call_contains_two' if type(error).__name__ == 'BinaryCallContainsTwo' else 'analysis_failed'
        status.update(status='failed', finished_at=now(),
                      error={'code': code, 'message': str(error), 'hint': 'Details are in error.log in the run folder.',
                             'retryable': False})
    finally:
        status.stop.set()
    return status.state

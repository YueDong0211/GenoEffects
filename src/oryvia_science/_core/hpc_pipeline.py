"""Manifest-driven local and scheduler-array orchestration of research_cli."""
from __future__ import annotations
import argparse
import contextlib
import copy
import csv
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import uuid
from cli_exit_codes import UsageArgumentParser

HERE = Path(__file__).resolve().parent
SCHEMA = 'oryvia.hpc_pipeline.v1'
PACKAGE_NAMES = ('numpy', 'scipy', 'pandas', 'openpyxl', 'xlrd', 'matplotlib', 'pillow')
THREAD_KEYS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
               'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS')
NATIVE_R_METHODS = frozenset({'bayesian_sparse', 'bayesian_causal_forest', 'bayesian_mr_cause',
                            'generalized_kinship', 'bayesian_horseshoe', 'regulatory_network'})
R_DEPENDENCY_LOCKS = ('runtime_r.lock.json', 'runtime_bayesian.lock.json')
SCHEDULER_ENVIRONMENT_KEYS = ('ORYVIA_CONDA_PREFIX', 'HAP_RSCRIPT', 'HAP_PLINK2',
                              'HAP_NATIVE_LIBRARY_PATH')

# Fixed trusted runner, never constructed from manifest commands. This uses the
# same isolation policy as isolated_entry, with task-local Matplotlib scratch.
WORKER = '''import os, pathlib, runpy, sys
root, request, output, cache = map(pathlib.Path, sys.argv[1:5])
sys.path.insert(0, str(root))
if sys.platform == 'win32' and (root/'runtime/python/python.exe').is_file() and pathlib.Path(sys.executable).resolve() == (root/'runtime/python/python.exe').resolve():
    sys.path.insert(0, str(root/'vendor'))
from platform_runtime import clean_environment
env = clean_environment(root)
env['MPLCONFIGDIR'] = str(cache)
env['ORYVIA_ISOLATED_ENTRY'] = '1'
os.environ.clear(); os.environ.update(env)
sys.dont_write_bytecode = True
sys.argv = [str(root/'research_cli.py'), '--request', str(request), '--output', str(output)]
if os.environ.get('ORYVIA_TASK_NO_BUNDLE') == '1': sys.argv.append('--no-bundle')
import research_cli; research_cli._native_entry()
'''

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf8')

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()

def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    temporary.replace(path)

def read(path):
    from numeric_json import loads as load_scientific_json
    return load_scientific_json(Path(path).read_text(encoding='utf-8-sig'))

def writable_target(path):
    """Conda packages are read-only application templates, never output roots."""
    path = Path(os.path.abspath(Path(path).expanduser()))
    reject_links(path)
    path = path.resolve()
    prefix = os.environ.get('ORYVIA_CONDA_PREFIX')
    if prefix and path.is_relative_to(Path(prefix).expanduser().resolve()):
        raise ValueError('Choose an output outside the Conda installation prefix: ' + str(path))
    return path

def reject_links(path, boundary=None):
    """Reject links within an owned output tree, not OS/scratch aliases above it."""
    path = Path(path)
    boundary = Path(boundary) if boundary is not None else path
    if path != boundary and not path.is_relative_to(boundary):
        raise ValueError('Output path is outside its declared boundary: ' + str(path))
    for item in (path, *path.parents):
        if item.is_symlink() or (hasattr(item, 'is_junction') and item.is_junction()):
            raise ValueError('Output paths must not contain symlinks or junctions: ' + str(item))
        if item == boundary: break

@contextlib.contextmanager
def file_lock(path, timeout=0):
    """OS advisory lock; released on process exit, including abnormal exit."""
    reject_links(path, path.parent)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if stream.tell() == 0: stream.write(b'0'); stream.flush()
        started = time.monotonic()
        while True:
            try:
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic() - started >= timeout:
                    raise RuntimeError('Another process holds this task/summary lock, or the filesystem does not support locking: ' + str(path)) from exc
                time.sleep(.1)
        try: yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

def load_manifest(path):
    path = Path(path).expanduser().resolve()
    if path.suffix.lower() == '.tsv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, delimiter='\t')
            if set(reader.fieldnames or []) != {'task_id', 'request'}:
                raise ValueError('TSV headers must be exactly task_id and request.')
            rows = list(reader)
    else:
        payload = read(path)
        if isinstance(payload, dict):
            if set(payload) - {'schema', 'tasks'}:
                raise ValueError('Manifest accepts only schema and tasks.')
            if 'schema' in payload and payload['schema'] != SCHEMA:
                raise ValueError('Unsupported pipeline manifest schema: ' + str(payload['schema']))
        rows = payload.get('tasks') if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows or len(rows) > 10000:
        raise ValueError('Provide a nonempty task list, at most 10000 tasks.')
    tasks, seen = [], set()
    for index, item in enumerate(rows, 1):
        if not isinstance(item, dict) or set(item) - {'task_id', 'request'}:
            raise ValueError('Each task accepts only task_id and request; shell commands are not accepted.')
        task_id, request = item.get('task_id'), item.get('request')
        if not isinstance(task_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}', task_id):
            raise ValueError('Use a portable task_id: 1–64 letters, digits, underscore, dot or hyphen, starting with a letter/digit.')
        if task_id.endswith('.') or task_id.split('.')[0].upper() in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}:
            raise ValueError('task_id is reserved or ambiguous on Windows: ' + task_id)
        if task_id.casefold() in seen: raise ValueError('Duplicate task_id: ' + task_id)
        if not isinstance(request, str) or not request.strip() or '\n' in request or '\r' in request:
            raise ValueError('Each request must be one JSON file path.')
        p = Path(request).expanduser(); p = p if p.is_absolute() else path.parent / p
        tasks.append({'task_id': task_id, 'request': str(p.resolve()), 'index': index}); seen.add(task_id.casefold())
    return path, tasks

def native_requirements(payload):
    """Only native routes actually exposed by research_cli require a probe."""
    required = set()
    def methods(value):
        # Only executable method requests declare native dependencies. A label
        # in user metadata must not demand an unrelated optional installation.
        if isinstance(value, dict):
            if isinstance(value.get('method_id'), str) and value['method_id'] in NATIVE_R_METHODS:
                required.add('R')
            if isinstance(value.get('method_id'), str) and value['method_id'] in {'posterior_recovery', 'material_influence'}:
                cfg = value.get('config')
                if isinstance(cfg, dict) and cfg.get('bayes_backend') == 'mashr':
                    required.add('R')
            # Calibration may explicitly fit selected child models. Saved
            # inputs and metadata describe earlier analyses, not new work.
            if value.get('method_id') == 'sparse_calibration' and isinstance(value.get('config'), dict):
                methods(value['config'].get('models', []))
        elif isinstance(value, list):
            for child in value: methods(child)
    if isinstance(payload, dict):
        if payload.get('module') == 'method_library': methods(payload.get('request'))
        if payload.get('module') == 'analysis_plan' and isinstance(payload.get('plan'), dict):
            methods(payload['plan'].get('extensions', []))
        config = payload.get('config')
        if isinstance(config, dict) and isinstance(config.get('effect_pipeline'), dict):
            methods(config['effect_pipeline'].get('extensions', []))
    def current_config(value):
        if not isinstance(value, dict): return
        if value.get('bayes_backend') == 'mashr' or value.get('association_model') == 'FarmCPU': required.add('R')
        if isinstance(value.get('models'), list) and 'FarmCPU' in value['models']: required.add('R')
        current_config(value.get('base_config'))
    # Saved results carry the configuration of their historical fit. Reading
    # those results does not execute that fit or require its native runtime.
    if isinstance(payload, dict):
        current_config(payload.get('config'))
        source = payload.get('source')
        sources = [payload.get('files', []), source.get('files', []) if isinstance(source, dict) else []]
        if isinstance(source, dict) and source.get('kind') == 'file': sources.append([source])
        for files in sources:
            if not isinstance(files, list): continue
            for entry in files:
                if not isinstance(entry, dict): continue
                for key in ('path', 'filename', 'name'):
                    name = entry.get(key)
                    if isinstance(name, str) and name.lower().endswith(('.bed', '.bim', '.fam', '.pgen', '.pvar', '.psam', '.pvar.zst')):
                        required.add('plink2')
    return sorted(required)

def native_identity(required):
    from platform_runtime import find_executable, r_environment, r_library_code, clean_environment
    identity = {}
    for name in required:
        exe = find_executable('Rscript', 'HAP_RSCRIPT', 'runtime/R/bin/Rscript.exe', HERE) if name == 'R' else find_executable('plink2', 'HAP_PLINK2', 'runtime/plink2/plink2.exe', HERE)
        item = {'verified': False, 'executable': exe,
                'native_library_path_override': os.environ.get('HAP_NATIVE_LIBRARY_PATH') or None}
        identity[name] = item
        if not exe: continue
        try:
            item['executable_sha256'] = digest(exe)
            if name == 'R':
                # Locks belong to this native route's identity. A change to an
                # optional R installation must not invalidate unrelated tasks.
                item['dependency_locks'] = {name: digest(HERE / name) if (HERE / name).is_file() else None
                                            for name in R_DEPENDENCY_LOCKS}
                # Base R only, same library selection as actual model workers.
                code = r_library_code(HERE) + 'cat("ORYVIA_R_VERSION\\t",R.version.string,"\\n",sep=""); cat("ORYVIA_R_HOME\\t",enc2utf8(R.home()),"\\n",sep=""); for(p in .libPaths()) cat("ORYVIA_R_LIB\\t",enc2utf8(p),"\\n",sep="")'
                check = subprocess.run([exe, '--vanilla', '-e', code], capture_output=True, text=True, encoding='utf8', errors='replace', timeout=45, env=r_environment(HERE))
                lines = [line.split('\t', 1) for line in check.stdout.splitlines() if line.startswith('ORYVIA_R_') and '\t' in line]
                item['version'] = next((v for k, v in lines if k == 'ORYVIA_R_VERSION'), None)
                libraries = [Path(v).resolve() for k, v in lines if k == 'ORYVIA_R_LIB']
                home = next((Path(v).resolve() for k, v in lines if k == 'ORYVIA_R_HOME'), None)
                files = {}
                for library in libraries:
                    # DESCRIPTION records versions; lazy-load code and compiled
                    # binaries also distinguish rebuilt packages of one version.
                    for p in sorted(library.rglob('*')):
                        if p.is_file() and (p.name == 'DESCRIPTION' or p.suffix.lower() in {'.r', '.rdb', '.rdx', '.so', '.dll', '.dylib'}): files[str(p)] = digest(p)
                if home:
                    for pattern in ('bin/**/R.dll', 'lib/**/libR.so', 'lib/**/libR.dylib'):
                        for p in home.glob(pattern): files[str(p)] = digest(p)
                item.update(library_paths=[str(p) for p in libraries], package_code_sha256=files,
                            verified=check.returncode == 0 and bool(item['version']) and bool(libraries) and bool(files))
            else:
                check = subprocess.run([exe, '--version'], capture_output=True, text=True, encoding='utf8', errors='replace', timeout=20, env=clean_environment(HERE))
                item.update(version=(check.stdout + check.stderr).strip(), verified=check.returncode == 0 and bool(check.stdout.strip() or check.stderr.strip()))
            if check.returncode: item['reason'] = 'Native version probe failed (exit ' + str(check.returncode) + ').'
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            item['reason'] = type(exc).__name__ + ': ' + str(exc)
    return identity

def environment_identity(tasks=None):
    packages = {}
    for name in PACKAGE_NAMES:
        try: packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: packages[name] = None
    # Algorithm/support changes invalidate previous outputs without confusing
    # unrelated documentation or test edits with a changed analysis.
    paths = [p for p in HERE.glob('*.so') if 'test' not in p.stem]
    paths += list((HERE / 'publication_support').glob('*.py'))
    paths += list(HERE.glob('*.R')) + list(HERE.glob('*.r'))
    paths += [p for p in (HERE / 'runtime_r.lock.json', HERE / 'requirements_isolated.lock', HERE / 'runtime_matplotlibrc') if p.is_file()]
    code = {p.relative_to(HERE).as_posix(): digest(p) for p in sorted(paths)}
    shared_core = {p.name: digest(p) for p in sorted((HERE / 'oryvia_core').glob('*.so'))}
    required = set()
    for task in tasks or []:
        try:
            payload = read(task['request'])
            if payload.get('module') == 'analysis_plan':
                from analysis_plan import resolve_request
                plan, _ = resolve_request(payload, Path(task['request']).parent)
                payload = {**payload, 'plan': plan, 'stage_requests': []}
            required.update(native_requirements(payload))
        except (OSError, ValueError, TypeError, AttributeError): pass  # Per-task preflight records the error.
    return {'python': sys.version, 'executable': os.path.abspath(sys.executable),
            'packages': packages, 'application_code': code, 'shared_core': shared_core,
            'native_tools': native_identity(sorted(required))}

def prepare_task(task, threads, identity, no_bundle=False):
    request = Path(task['request']); raw = request.read_bytes()
    from numeric_json import loads as load_scientific_json
    payload = load_scientific_json(raw.decode('utf-8-sig'))
    if not isinstance(payload, dict): raise ValueError('A research request must be a JSON object.')
    prepared = copy.deepcopy(payload); inputs = []
    if prepared.get('module') == 'analysis_plan':
        from analysis_plan import resolve_request
        plan, manifest = resolve_request(prepared, request.parent)
        inputs.extend({'path': m['request_file'], 'bytes': Path(m['request_file']).stat().st_size,
                       'sha256': m['sha256']} for m in manifest)
        prepared.update(plan=plan, stage_requests=[])
    def capture(container, key):
        value = container[key]
        if not isinstance(value, str) or not value: raise ValueError('Input path must be a nonempty string.')
        p = Path(value).expanduser(); p = (p if p.is_absolute() else request.parent / p).resolve()
        if not p.is_file(): raise FileNotFoundError(p)
        inputs.append({'path': str(p), 'bytes': p.stat().st_size, 'sha256': digest(p)})
        container[key] = str(p)
    source = prepared.get('source', {})
    if not isinstance(source, dict): raise ValueError('source must be an object.')
    for files in (prepared.get('files', []), source.get('files', [])):
        if not isinstance(files, list): raise ValueError('files must be a list of file records.')
        for item in files:
            if not isinstance(item, dict): raise ValueError('Each input must be a file record.')
            if 'upload_id' in item: raise ValueError('Batch inputs use file paths or embedded text, not session upload IDs.')
            if 'path' in item: capture(item, 'path')
    source = prepared.get('source', {})
    if source.get('kind') == 'file': capture(source, 'path')
    if 'groups_path' in prepared: capture(prepared, 'groups_path')
    if 'groups_upload_id' in prepared or source.get('kind') == 'upload':
        raise ValueError('Batch requests must use portable file paths rather than web-session upload IDs.')
    def budget(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {'threads', 'n_threads', 'n_cores', 'cores', 'ncpus', 'n_jobs', 'workers', 'num_threads'}:
                    if isinstance(child, bool) or not isinstance(child, int) or not 1 <= child <= threads:
                        raise ValueError(f'{key} must be an integer in 1..{threads}; it exceeds the task CPU budget or is invalid.')
                # Explicit scientific payloads are data, not process resources.
                if key != 'payload':
                    budget(child)
        elif isinstance(value, list):
            for child in value: budget(child)
    budget(prepared.get('config', {}))
    if prepared.get('module') == 'method_library':
        request_body = prepared.get('request')
        if isinstance(request_body, dict):
            budget(request_body.get('config', {}))
    if prepared.get('module') == 'analysis_plan': budget(prepared['plan'])
    required = native_requirements(prepared)
    # Do not let an unrelated array task's native dependencies alter this task's
    # identity; array and serial runs share identical per-task fingerprints.
    task_identity = {**identity, 'native_tools': {name: identity.get('native_tools', {}).get(name, {'verified': False}) for name in required}}
    record = {'schema': SCHEMA, 'task_id': task['task_id'], 'request': str(request),
              'request_sha256': hashlib.sha256(raw).hexdigest(), 'inputs': inputs,
              'configuration_sha256': hashlib.sha256(canonical(prepared.get('config', {}))).hexdigest(),
              'prepared_request_sha256': hashlib.sha256(canonical(prepared)).hexdigest(),
              'threads': threads, 'blas_threads': 1, 'environment': task_identity,
              'output_policy': {'outer_bundle': not no_bundle},
              'native_resume_verified': all(task_identity['native_tools'][name].get('verified') for name in required)}
    return prepared, record, hashlib.sha256(canonical(record)).hexdigest()

def output_inventory(root):
    reject_links(root)
    entries = []
    for p in sorted(root.rglob('*')):
        if p.is_symlink() or (hasattr(p, 'is_junction') and p.is_junction()):
            raise ValueError('Output links cannot be certified for resume: ' + str(p))
        if p.is_file(): entries.append({'path': p.relative_to(root).as_posix(), 'bytes': p.stat().st_size, 'sha256': digest(p)})
    return entries

def successful_previous(task_dir, fingerprint):
    try:
        reject_links(task_dir, task_dir.parent.parent)
        state = read(task_dir / 'status.json')
        if state.get('status') != 'complete' or state.get('fingerprint') != fingerprint: return None
        attempt = task_dir / state['attempt']; reject_links(attempt, task_dir); attempt = attempt.resolve()
        if not attempt.is_relative_to(task_dir.resolve() / 'attempts'): return None
        output = attempt / 'result'
        expected = read(attempt / 'output_inventory.json')
        if not expected or expected != output_inventory(output): return None
        if read(output / 'status.json').get('status') != 'complete': return None
        if read(output / 'completion_receipt.json').get('analysis_status') != 'complete': return None
        if not (output / 'result.json').is_file(): return None
        return state
    except (OSError, ValueError, KeyError, TypeError): return None

def run_task(task, root, threads, resume, identity, no_bundle=False):
    task_dir = root / 'tasks' / task['task_id']; reject_links(task_dir, root); reject_links(task_dir / 'attempts', root); task_dir.mkdir(parents=True, exist_ok=True)
    with file_lock(task_dir / '.task.lock'):
        prepared = record = fingerprint = None
        try:
            prepared, record, fingerprint = prepare_task(task, threads, identity, no_bundle)
            previous = successful_previous(task_dir, fingerprint) if resume and record['native_resume_verified'] else None
            if previous:
                print('SKIPPED_MATCHED_COMPLETE: ' + task['task_id'], flush=True)
                return {**previous, 'action': 'skipped'}
        except Exception as exc: preparation_error = exc
        else: preparation_error = None
        attempt_name = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S') + '_' + uuid.uuid4().hex[:10]
        attempt = task_dir / 'attempts' / attempt_name; attempt.mkdir(parents=True)
        state = {'schema': SCHEMA, **task, 'status': 'running', 'attempt': 'attempts/' + attempt_name,
                 'fingerprint': fingerprint, 'started_at': utc(), 'host': socket.gethostname(),
                 'pid': os.getpid(), 'threads': threads, 'blas_threads': 1, 'exit_code': None}
        save(task_dir / 'status.json', state); save(attempt / 'status.json', state)
        try:
            if record is None:
                p = Path(task['request'])
                record = {'task_id': task['task_id'], 'request': str(p),
                          'request_sha256': digest(p) if p.is_file() else None,
                          'input_hashes_available': False, 'configuration_hash_available': False,
                          'preflight_error': str(preparation_error), 'threads': threads}
            save(attempt / 'input_and_configuration.json', record)
            if preparation_error: raise preparation_error
            save(attempt / 'request_snapshot.json', prepared)
            cache = attempt / 'cache'; cache.mkdir()
            env = dict(os.environ)
            env.update({name: '1' for name in THREAD_KEYS})
            env.update(OMP_DYNAMIC='FALSE', OMP_MAX_ACTIVE_LEVELS='1', MKL_DYNAMIC='FALSE',
                       ORYVIA_TASK_CPU_BUDGET=str(threads), PYTHONDONTWRITEBYTECODE='1', ORYVIA_TASK_NO_BUNDLE='1' if no_bundle else '0')
            command = [sys.executable, '-I', '-B', '-X', 'utf8', '-c', WORKER, str(HERE),
                       str(attempt / 'request_snapshot.json'), str(attempt / 'result'), str(cache)]
            save(attempt / 'execution.json', {'entrypoint': 'research_cli.py', 'python': sys.executable,
                 'argv': ['--request', str(attempt / 'request_snapshot.json'), '--output', str(attempt / 'result')] + (['--no-bundle'] if no_bundle else []),
                 'thread_environment': {k: env[k] for k in (*THREAD_KEYS, 'OMP_DYNAMIC', 'OMP_MAX_ACTIVE_LEVELS', 'MKL_DYNAMIC', 'ORYVIA_TASK_CPU_BUDGET')},
                 'scheduler': {k: env[k] for k in ('SLURM_JOB_ID', 'SLURM_ARRAY_JOB_ID', 'SLURM_ARRAY_TASK_ID', 'PBS_JOBID', 'PBS_ARRAY_INDEX') if k in env}})
            with (attempt / 'stdout.log').open('wb') as stdout, (attempt / 'stderr.log').open('wb') as stderr:
                child = subprocess.Popen(command, cwd=attempt, env=env, stdout=stdout, stderr=stderr, start_new_session=os.name != 'nt')
                try: code = child.wait()
                except BaseException:
                    stop_child(child, process_group=os.name != 'nt')
                    raise
            state['exit_code'] = code
            cli_status = read(attempt / 'result/status.json').get('status') if (attempt / 'result/status.json').is_file() else 'failed'
            expected_code = {'complete': 0, 'partial': 2, 'failed': 1}.get(cli_status)
            if code != expected_code or cli_status not in {'complete', 'partial'}:
                raise RuntimeError(f'Research CLI failed (exit={code}, status={cli_status}); inspect stderr.log.')
            # Refuse to certify a result if source bytes changed during copying or analysis.
            current_identity = environment_identity([task])
            if prepare_task(task, threads, current_identity, no_bundle)[2] != fingerprint:
                raise RuntimeError('Inputs or configuration changed during execution; this attempt is not eligible for resume.')
            output = attempt / 'result'
            if not (output / 'result.json').is_file() or not (output / 'completion_receipt.json').is_file():
                raise RuntimeError('Research CLI completion evidence is missing.')
            save(attempt / 'output_inventory.json', output_inventory(output))
            state['status'] = cli_status
        except (Exception, KeyboardInterrupt) as exc:
            state.update(status='failed', error=type(exc).__name__ + ': ' + str(exc))
            if isinstance(exc, KeyboardInterrupt): state['interrupted'] = True
            if state['exit_code'] is None or state['exit_code'] == 0: state['exit_code'] = 1
            (attempt / 'stderr.log').touch(exist_ok=True)
            (attempt / 'stdout.log').touch(exist_ok=True)
        state['finished_at'] = utc(); save(attempt / 'status.json', state); save(task_dir / 'status.json', state)
        print(state['status'].upper() + ': ' + task['task_id'] + ' -> ' + str(attempt), flush=True)
        return {**state, 'action': 'executed'}

def stop_child(child, process_group=False):
    if child.poll() is not None: return
    if process_group: os.killpg(child.pid, signal.SIGTERM)
    else: child.terminate()
    try: child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        if process_group: os.killpg(child.pid, signal.SIGKILL)
        else: child.kill()
        child.wait(timeout=10)

def interrupted(signum, frame):
    raise KeyboardInterrupt('Received termination signal ' + str(signum))

def initialise(root, manifest, tasks, allow_existing):
    if root.exists() and not allow_existing:
        raise ValueError('Choose a new --output, or use --resume to verify previous results.')
    root.mkdir(parents=True, exist_ok=True)
    contract = [{'task_id': t['task_id'], 'request': t['request'], 'index': t['index']} for t in tasks]
    with file_lock(root / '.pipeline.lock', timeout=10):
        path = root / 'pipeline.json'
        if path.exists():
            previous = read(path)
            if previous.get('schema') != SCHEMA or previous.get('tasks') != contract:
                raise ValueError('This output belongs to a different task list; choose a new output folder.')
        else:
            unexpected = [p for p in root.iterdir() if p.name != '.pipeline.lock']
            if unexpected: raise ValueError('The existing folder does not contain a recognised batch output. Choose a new folder.')
            save(path, {'schema': SCHEMA, 'created_at': utc(), 'manifest': str(manifest),
                        'initial_manifest_sha256': digest(manifest), 'tasks': contract})

def outcome(states):
    if states and all(s == 'complete' for s in states): return 'complete', 0
    if states and all(s == 'failed' for s in states): return 'failed', 1
    return 'partial', 2

def summarize(root, tasks):
    # Acquire before reading, so an older snapshot cannot overwrite a newer
    # summary written by another scheduler-array process.
    with file_lock(root / '.summary.lock', timeout=10):
        return summarize_locked(root, tasks)

def summarize_locked(root, tasks):
    rows = []
    for task in tasks:
        path = root / 'tasks' / task['task_id'] / 'status.json'
        reject_links(path, root)
        try: state = read(path)
        except (OSError, ValueError): state = {'status': 'pending'}
        rows.append({**task, 'status': state.get('status', 'pending'), 'exit_code': state.get('exit_code', ''),
                     'attempt': str(root / 'tasks' / task['task_id'] / state['attempt']) if state.get('attempt') else '',
                     'fingerprint': state.get('fingerprint') or '', 'error': state.get('error', '')})
    status, code = outcome([r['status'] for r in rows])
    temp = root / ('summary.' + uuid.uuid4().hex + '.tsv')
    with temp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        writer.writeheader(); writer.writerows(rows)
    temp.replace(root / 'summary.tsv')
    save(root / 'summary.json', {'schema': SCHEMA, 'status': status, 'updated_at': utc(),
                                'exit_code': code, 'tasks': rows,
                                'scope': 'Last recorded task states; run --resume to revalidate current inputs and successful outputs.'})
    return code

def make_demo(directory):
    if directory.exists(): raise ValueError('Choose a new demo directory.')
    from research_extensions import example
    demo = example('batch_gwas'); directory.mkdir(parents=True)
    inputs = directory / 'inputs'; inputs.mkdir(); requests = directory / 'requests'; requests.mkdir()
    files = []
    for item in demo['source']['files']:
        (inputs / item['name']).write_text(item['text'], encoding='utf8')
        files.append({'path': '../inputs/' + item['name'], 'role': item['role'], 'kind': item['kind']})
    cfg = {**demo['config']['base_config'], 'modules': [], 'association_model': 'GLM', 'traits': ['height']}
    save(requests / 'association.json', {'module': 'workflow', 'files': files, 'config': cfg})
    (inputs / 'paired_traits.tsv').write_text('sample_id\tcontrol\tstress\nA\t10\t7\nB\t20\t17\nC\t30\t27\n', encoding='utf8')
    save(requests / 'paired.json', {'module': 'stress_response', 'source': {'kind': 'file', 'path': '../inputs/paired_traits.tsv'},
         'config': {'control_trait': 'control', 'stress_trait': 'stress', 'unit': 'synthetic units', 'phenotype': 'synthetic trait',
                    'comparable_confirmed': True, 'direction': 'higher', 'bootstrap_replicates': 100, 'seed': 17}})
    tasks = [{'task_id': 'association', 'request': 'requests/association.json'}, {'task_id': 'paired', 'request': 'requests/paired.json'}]
    save(directory / 'tasks.json', {'schema': SCHEMA, 'tasks': tasks})
    with (directory / 'tasks.tsv').open('w', encoding='utf8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['task_id', 'request'], delimiter='\t', lineterminator='\n'); writer.writeheader(); writer.writerows(tasks)
    print('SYNTHETIC_DEMO=' + str(directory), flush=True)

def make_template(args, manifest, tasks, root):
    if not re.fullmatch(r'[1-9][0-9]*[KMGT]', args.memory.upper()): raise ValueError('Use memory such as 8G or 512M.')
    if not re.fullmatch(r'[0-9]{1,4}:[0-5][0-9]:[0-5][0-9]', args.walltime): raise ValueError('Use walltime HH:MM:SS.')
    script = writable_target(args.script)
    if script.exists(): raise ValueError('Choose a new submission-script path.')
    # The script names no path of this machine: it runs `genoeffects` from the cluster's PATH, in the submission folder,
    # with the manifest and the result folder named relatively (their base names by default, overridable by environment).
    command = ['genoeffects', 'pipeline', 'run', '--manifest', '"$MANIFEST"', '--output', '"$OUTPUT"',
               '--threads', str(args.threads), '--resume']
    if args.no_bundle: command.append('--no-bundle')
    command.append('--task-index')
    # The core fit pins BLAS/OpenMP to one thread (prepare_task, blas_threads=1),
    # so the scheduler reserves one CPU. Requesting more would only idle cores.
    if args.threads > 1:
        print(f'Warning: --threads {args.threads} is recorded as the per-task budget but the core fit is single-threaded; the scheduler is asked for 1 CPU.', file=sys.stderr)
    # Native backends that were set when the script was written are listed as commented placeholders, never with values:
    # their values are paths on the machine that wrote the script.
    native = [key for key in SCHEDULER_ENVIRONMENT_KEYS if os.environ.get(key)]
    values = {'@@COMMAND@@': ' '.join(command), '@@COUNT@@': str(len(tasks)), '@@THREADS@@': '1',
              '@@CONCURRENCY@@': str(args.max_running), '@@MEMORY@@': args.memory.upper(),
              '@@PBS_MEMORY@@': args.memory[:-1] + args.memory[-1].lower() + 'b', '@@WALLTIME@@': args.walltime,
              '@@PARTITION@@': args.partition or '<PARTITION>', '@@ACCOUNT@@': args.account or '<ACCOUNT>',
              '@@MANIFEST@@': Path(manifest).name, '@@OUTPUT@@': Path(root).name,
              '@@PROCESS_ENVIRONMENT@@': '\n'.join(f'# export {key}=<path on this cluster, if this backend is used>' for key in native)
                                         or '# no native backend variable was set when this script was written'}
    text = (HERE / 'hpc' / (args.scheduler + '.template.sh')).read_text(encoding='utf8')
    for token, value in values.items(): text = text.replace(token, value)
    script.parent.mkdir(parents=True, exist_ok=True)
    with script.open('x', encoding='utf8', newline='\n') as stream: stream.write(text)
    print('TEMPLATE_ONLY=' + str(script)); print('SUBMIT_EXPLICITLY=' + ('sbatch ' if args.scheduler == 'slurm' else 'qsub ') + shlex.quote(str(script)))
    return 0

def positive(value):
    n = int(value)
    if n < 1: raise argparse.ArgumentTypeError('Must be a positive integer.')
    return n

def validate_tasks(tasks, threads):
    """No directories, fitting, native probes, or scheduler submissions."""
    from pipeline_preflight import validate_request
    rows = []
    for task in tasks:
        try:
            prepared, record, _ = prepare_task(task, threads, {'native_tools': {}})
            report = validate_request(prepared, Path(task['request']).parent)
            rows.append({'task_id': task['task_id'], 'status': report['status'],
                         'request_sha256': record['request_sha256'], 'inputs': record['inputs'],
                         'required_native_tools': native_requirements(prepared),
                         'native_tools_checked': False, 'request': report})
        except (OSError, ValueError, TypeError, KeyError) as exc:
            rows.append({'task_id': task['task_id'], 'status': 'invalid', 'error': str(exc)})
    invalid = sum(row['status'] == 'invalid' for row in rows)
    print(json.dumps({'schema': 'oryvia.hpc_preflight.v1',
                      'status': 'invalid' if invalid else 'structurally_valid',
                      'analysis_executed': False, 'tasks': rows,
                      'scope': 'Read-only request checks; runtime availability and scientific validity remain separate'},
                     ensure_ascii=False, allow_nan=False))
    return 1 if invalid else 0


def main(argv=None):
    signal.signal(signal.SIGTERM, interrupted)
    parser = UsageArgumentParser(prog='genoeffects pipeline', description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('demo', help='Create portable synthetic inputs and JSON/TSV task lists.')
    demo.add_argument('--directory', type=Path, required=True)
    check = sub.add_parser('validate', help='Read-only manifest, files and selected-stage checks; no model is run.')
    check.add_argument('-m', '--manifest', type=Path, required=True)
    check.add_argument('-t', '--threads', type=positive, default=1)
    for name in ('run', 'template', 'summarize'):
        command = sub.add_parser(name)
        command.add_argument('-m', '--manifest', type=Path, required=True)
        command.add_argument('-o', '--output', type=Path, required=True)
        if name != 'summarize': command.add_argument('-t', '--threads', type=positive, default=1, help='Per-task native worker budget; inner BLAS/OpenMP defaults are fixed at one.')
        if name != 'summarize': command.add_argument('--no-bundle', action='store_true', help='Do not create the duplicate outer result ZIP; this choice is part of each task fingerprint.')
        if name == 'run':
            command.add_argument('--resume', action='store_true')
            command.add_argument('--dry-run', action='store_true', help='Only validate selected requests; the output directory is not created or modified.')
            command.add_argument('--task-index', type=positive, help='Run one 1-based manifest row for a scheduler array.')
        if name == 'template':
            command.add_argument('--scheduler', choices=['slurm', 'pbs'], required=True)
            command.add_argument('--script', type=Path, required=True)
            command.add_argument('--memory', default='8G'); command.add_argument('--walltime', default='04:00:00')
            command.add_argument('--max-running', type=positive, default=1)
            command.add_argument('--partition', help='Queue or partition name. Default: a placeholder <PARTITION> that you replace before submission.')
            command.add_argument('--account', help='Accounting project. Default: a placeholder <ACCOUNT> that you replace before submission.')
    args = parser.parse_args(argv)
    try:
        if args.command == 'demo': make_demo(writable_target(args.directory)); return 0
        manifest, tasks = load_manifest(args.manifest)
        if args.command == 'validate': return validate_tasks(tasks, args.threads)
        root = writable_target(args.output)
        if args.command == 'template': return make_template(args, manifest, tasks, root)
        if args.command == 'summarize':
            if not (root / 'pipeline.json').is_file(): raise ValueError('No pipeline.json found in the output directory.')
            initialise(root, manifest, tasks, True); return summarize(root, tasks)
        if args.task_index and args.task_index > len(tasks): raise ValueError('task-index exceeds the number of manifest rows.')
        selected = [tasks[args.task_index - 1]] if args.task_index else tasks
        if args.dry_run: return validate_tasks(selected, args.threads)
        initialise(root, manifest, tasks, args.resume or bool(args.task_index))
        identity = environment_identity(selected)
        results = []
        for task in selected:
            try:
                results.append(run_task(task, root, args.threads, args.resume, identity, args.no_bundle))
                if results[-1].get('interrupted'): break
            except Exception as exc:
                print('TASK_LOCK_OR_STATE_ERROR: ' + task['task_id'] + ': ' + str(exc), file=sys.stderr)
                results.append({'task_id': task['task_id'], 'status': 'failed'})
        summarize(root, tasks)
        status, code = outcome([r['status'] for r in results])
        print(json.dumps({'status': status, 'exit_code': code, 'selected_tasks': len(results),
                          'skipped': sum(r.get('action') == 'skipped' for r in results),
                          'summary': str(root / 'summary.tsv')}, ensure_ascii=False))
        return code
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        print('PIPELINE_ERROR: ' + str(exc), file=sys.stderr); return 1

def _native_entry():
    raise SystemExit(main())

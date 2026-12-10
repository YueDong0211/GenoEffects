"""Isolated console frontend; application modules remain private to child processes."""
from __future__ import annotations
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import sys
import tempfile
import time

PACKAGE = Path(__file__).resolve().parent
CORE = PACKAGE / '_core'
COMMAND_GROUPS = (
    ("Estimate effects", (
        ("gwas", "Two tables in (-g genotypes -p phenotypes -o output); also pca, project, ld and scan stages."),
        ("bridge-qc", "Assess marker agreement between two genotyping platforms."),
        ("bridge-review", "Compare raw and masked projections within held-out subgroups."),
        ("effect-transfer", "Calibrate and predict marker effects across independent environments."),
        ("effects", "Fit effects from genotype and phenotype tables."),
        ("summary-effects", "Fit effects from association estimates and their standard errors."),
    )),
    ("Compare genes", (
        ("quartet", "Compare tree topologies for four aligned DNA sequences."),
        ("orthogroups", "Infer gene groups or assess evidence for a given pair."),
    )),
    ("Run analyses and workflows", (
        ("leaf-chlorophyll", "Train or apply a study-balanced optical calibration."),
        ("method", "List methods, inspect parameters, or run one method."),
        ("analyze", "Validate or run an editable analysis request."),
        ("pipeline", "Validate, run, resume, or schedule a task manifest."),
    )),
    ("Examples and installation", (
        ("example", "Write editable example data and requests."),
        ("catalog", "Export method inputs and settings."),
        ("doctor", "Verify dependencies and the installed package."),
        ("clean", "List caches and leftovers with their sizes; delete them with --yes. Results are never touched."),
        ("self-test", "Run the installed pipeline on a disposable example."),
    )),
)
COMMANDS = tuple(name for _, entries in COMMAND_GROUPS for name, _ in entries)

class UsageArgumentParser(argparse.ArgumentParser):
    # The thin, dependency-free package bootstrap follows cli_exit_codes.py.
    # It must also explain usage before an application payload is available.
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(64, f'{self.prog}: error: {message}\n')

def _outside_package(path):
    path = Path(path).expanduser().resolve()
    if path.is_relative_to(PACKAGE):
        raise ValueError('Choose a writable output/state/library directory outside the installed scientific package: ' + str(path))
    return path

def _payload():
    path = CORE / 'ORYVIA_SCIENCE_INSTALL.json'
    if not path.is_file():
        raise ValueError('Scientific payload is not installed. Install this private project with pip; a checkout launcher alone is not the scientific package.')
    value = json.loads(path.read_text(encoding='utf8'))
    if value.get('schema') != 'oryvia.science_payload.v1':
        raise ValueError('Unsupported scientific payload manifest.')
    return value

def _machine():
    import platform
    return platform.machine()

class _VersionAction(argparse.Action):
    """Prints the version when asked. The package metadata is read only then, so --help does not read it."""
    def __init__(self, option_strings, dest=argparse.SUPPRESS, default=argparse.SUPPRESS, help=None, program_name='genoeffects'):
        super().__init__(option_strings=option_strings, dest=dest, default=default, nargs=0, help='show the program version and exit')
        self.program_name = program_name
    def __call__(self, parser, namespace, values, option_string=None):
        from . import __version__
        print(self.program_name + ' ' + __version__)
        parser.exit()

def _environment(state, r_library):
    state = _outside_package(state)
    r_library = _outside_package(r_library or state / 'r' / (sys.platform + '_' + _machine()) / 'library')
    env = dict(os.environ)
    for key in list(env):
        if key.startswith(('PYTHON', 'GENOEFFECTS_', 'ORYVIA_SCIENCE_')):
            env.pop(key, None)
    if sys.platform == 'win32':
        # C.UTF-8 is a Unix alias. Windows R otherwise falls back to the C
        # locale and can silently misread a valid library path containing Han characters.
        for name in ('LANG', 'LC_ALL', 'LC_CTYPE', 'LC_COLLATE', 'LC_MONETARY', 'LC_TIME'):
            if env.get(name, '').lower().replace('-', '') == 'c.utf8':
                env[name] = '.UTF-8'
    env.update(GENOEFFECTS_ROOT=str(CORE), GENOEFFECTS_CACHE=str(state / 'cache'),
               GENOEFFECTS_R_LIBRARY=str(r_library), PYTHONDONTWRITEBYTECODE='1')
    return env

def _option_values(arguments, option):
    for index, value in enumerate(arguments):
        name, equal, direct = value.partition('=')
        # Match argparse's accepted unambiguous long-option abbreviations too.
        if name.startswith('--') and option.startswith(name):
            if equal:yield direct
            elif index+1 < len(arguments):yield arguments[index+1]

def _option_path(arguments, option):
    values=list(_option_values(arguments,option))
    return values[-1] if values else None

def _guard_outputs(arguments):
    for index, token in enumerate(arguments):
        if token == '-o' and index + 1 < len(arguments):
            _outside_package(arguments[index + 1])
        elif token.startswith('-o') and len(token) > 2:
            _outside_package(token[2:].removeprefix('='))
    for option in ('--output', '--directory', '--write-request', '--pipeline-catalog', '--script'):
        for value in _option_values(arguments, option):
            _outside_package(value)


def _launch(script, arguments, env):
    _guard_outputs(arguments)
    # The numerical packages are needed by every analysis command: one line and the doctor hint, not a traceback.
    missing = [name for name in ('numpy', 'scipy', 'threadpoolctl') if importlib.util.find_spec(name) is None]
    if missing:
        print('genoeffects: missing Python package(s): ' + ', '.join(missing) + '. Install with: python -m pip install '
              + ' '.join(missing) + '. Run "genoeffects doctor" for details.', file=sys.stderr)
        return 1
    # No change to this process's sys.path. -I removes cwd, PYTHONPATH and user
    # site from the fresh process; only its installed payload is then inserted.
    return subprocess.call([sys.executable, '-I', '-B', '-X', 'utf8',
                            '-c', 'from oryvia_science._core.isolated_entry import main; main()', script, *arguments], env=env)

def standard_effect_request(source_request, path_for):
    """Project the same synthetic effect workflow into the source kit or CLI layout."""
    request = copy.deepcopy(source_request)
    tables = {}
    for item in request['files']:
        name = path_for(item)
        if Path(name).is_absolute() or '..' in Path(name).parts or name in tables:
            raise ValueError('Invalid or duplicate example input path: ' + str(name))
        tables[name] = item.pop('text')
        item['path'] = name
    pipeline = request['config']['effect_pipeline']
    pipeline.update(profile='custom', modules=[
        'posterior_value', 'list_risk', 'posterior_check', 'posterior_resolution',
        'ranking_sensitivity', 'response_geometry', 'sign_state_agreement'],
        comparison_policy='grid_refinement')
    pipeline['settings']['response_geometry'] = {'commensurate_scale_confirmed': True}
    return request, tables

def _native_example_entries(directory):
    for engine in directory.rglob('*.so'):
        if engine.stem in ('scale_sensitivity', 'genoeffects_r_native'):
            continue
        engine.with_suffix('.py').write_text(
            "# GenoEffects command adapter for the native module in this directory.\n"
            "from importlib.util import module_from_spec, spec_from_file_location\n"
            "from pathlib import Path\n"
            "path = Path(__file__).with_suffix('.so')\n"
            "spec = spec_from_file_location(path.stem, path)\n"
            "module = module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "entry = getattr(module, '_native_entry', None) or module.main\n"
            "if __name__ == '__main__':\n"
            "    entry()\n", encoding='utf8')
    for wrapper in directory.rglob('regional_susie.R'):
        shutil.copy2(CORE / 'genoeffects_r_native.so', wrapper.parent)

def _example(arguments):
    parser = UsageArgumentParser(prog='genoeffects example')
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--profile', choices=['core','mash','transfer','regional','physiology','effect-transfer','full','gwas'], default='full',
                        help='core: two traits fitted separately with empirical Bayes; mash: joint two-trait mash with posterior value; transfer: four field prediction and expression workflows; regional: blockwise multi-signal fine-mapping; physiology: leaf chlorophyll; effect-transfer: summary estimates and a genotyped trial roster; full: all examples and workflows (default)')
    args = parser.parse_args(arguments)
    dest = _outside_package(args.directory)
    if dest.exists():
        raise ValueError('Example directory already exists; choose a new directory.')
    if args.profile == 'gwas':
        print(json.dumps(write_gwas_demo(dest), ensure_ascii=False))
        return 0
    if args.profile in ('transfer', 'regional', 'physiology', 'effect-transfer'):
        workflows = (('effect-transfer',) if args.profile == 'effect-transfer' else ('leaf-chlorophyll',) if args.profile == 'physiology' else ('regional-susie',) if args.profile == 'regional' else
                     ('material-history', 'frozen-marker-ols', 'dosage-transfer', 'expression-strength'))
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.oryvia-transfer-', dir=dest.parent) as temp:
            bundle = Path(temp) / 'workflows'
            for name in workflows:
                shutil.copytree(CORE / 'examples' / name, bundle / name,
                                ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
            _native_example_entries(bundle)
            if args.profile == 'effect-transfer':
                shutil.copy2(CORE / 'examples/effects-pipeline.sh', bundle / 'effects-pipeline.sh')
            # mkdir claims an empty destination even if two exports race.
            dest.mkdir()
            moved = []
            try:
                for entry in bundle.iterdir():
                    final = dest / entry.name
                    entry.rename(final)
                    moved.append(final)
            except OSError:
                for final in moved:
                    if final.is_dir():
                        shutil.rmtree(final)
                    else:
                        final.unlink()
                if not any(dest.iterdir()):
                    dest.rmdir()
                raise
        print(json.dumps({'status': 'created', 'directory': str(dest),
                          'workflows': list(workflows)}, ensure_ascii=False))
        return 0
    if args.profile == 'full':
        shutil.copytree(CORE / 'examples', dest, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        _native_example_entries(dest)
    else:
        dest.mkdir(parents=True)
        shutil.copy2(CORE / 'examples/effects-pipeline.sh', dest / 'effects-pipeline.sh')
    # The workstation historically exposed two direct API request bodies.
    # Export a CLI envelope without altering those backward-compatible sources.
    for path in dest.glob('*.json'):
        body = json.loads(path.read_text(encoding='utf-8-sig'))
        if isinstance(body, dict) and 'method_id' in body and 'module' not in body:
            if not set(body) <= {'method_id', 'payload', 'config', 'synthetic'}:
                raise ValueError('Unrecognized direct method example: ' + path.name)
            path.write_text(json.dumps({'module': 'method_library',
                'synthetic': body.get('synthetic') is True, 'request': body},
                ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    source_request = json.loads((CORE / 'examples/natural_population_pipeline.json').read_text(encoding='utf8'))
    request, tables = standard_effect_request(
        source_request, lambda item: (Path('inputs') / item['role'] / item['name']).as_posix())
    request_name='scientific_minimal.json'
    if args.profile=='mash':
        request['config']['bayes_backend']='mashr'
        request['config']['effect_pipeline'].update(modules=['posterior_value'],settings={},comparison_policy='none')
        request_name='scientific_mash.json'
    for name, content in tables.items():
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding='utf8')
    (dest / request_name).write_text(json.dumps(request, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    tasks = {'tasks': [{'task_id': 'native_mash' if args.profile=='mash' else 'integrated_effect', 'request': request_name}]}
    if args.profile == 'full':
        tasks['tasks'].extend([
            {'task_id': 'independent_modules', 'request': 'integrated_modules_plan.json'},
            {'task_id': 'genomic_diagnostics', 'request': 'genomic_diagnostics_plan.json'}])
    (dest / 'scientific_tasks.json').write_text(json.dumps(tasks, indent=2)+'\n', encoding='utf8')
    if args.profile == 'full':
        _write_example_index(dest)
    print(json.dumps({'status': 'created', 'synthetic': True, 'directory': str(dest),
                      'request': str(dest / request_name), 'manifest': str(dest / 'scientific_tasks.json')}, ensure_ascii=False))
    return 0

def _write_example_index(dest):
    index=[]
    for path in sorted(dest.glob('*.json')):
        body=json.loads(path.read_text(encoding='utf-8-sig'))
        kind=('analysis_request' if isinstance(body,dict) and 'module' in body else
              'pipeline_manifest' if isinstance(body,dict) and 'tasks' in body else 'supporting_configuration')
        index.append({'file':path.name,'kind':kind,
                      'command':'analyze --request' if kind=='analysis_request' else
                                'pipeline run --manifest' if kind=='pipeline_manifest' else None})
    (dest/'example_index.json').write_text(json.dumps({'schema':'oryvia.example_index.v1',
        'scope':'Input interfaces and synthetic execution examples; not biological validation data.',
        'items':index},ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def _probe_core_runtime(env, native=False, timeout=30):
    """Load compiled extensions outside the CLI process and verify a known solution."""
    probe = """
import json
import numpy as np
import scipy.linalg
from threadpoolctl import threadpool_limits
with threadpool_limits(limits=1):
    matrix = np.array([[2.,1.],[1.,3.]])
    factor = np.linalg.cholesky(matrix)
    solution = scipy.linalg.cho_solve((factor, True), np.array([3.,4.]))
    if not np.allclose(solution, [1.,1.], rtol=0., atol=1e-12):
        raise ArithmeticError("Unexpected solution to the diagnostic linear system")
print(json.dumps({"check":"cholesky_solve", "solution":solution.tolist()}, allow_nan=False))
"""
    if native:
        probe += "\nimport pandas as pd\nassert pd.DataFrame({'score':[3.0]}).iat[0,0] == 3.0\n"
    limits = {k: '1' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS')}
    try:
        result = subprocess.run([sys.executable, '-I', '-B', '-X', 'utf8', '-c', probe],
                                env={**env, **limits}, capture_output=True, text=True,
                                encoding='utf8', errors='replace', timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'status':'failed', 'reason':'timeout', 'detail':f'Numerical dependency check exceeded {timeout} seconds. Use doctor --timeout-seconds to allow more time.'}
    except OSError as exc:
        return {'status':'failed', 'reason':'process_start', 'detail':str(exc)}
    if result.returncode:
        return {'status':'failed', 'reason':'runtime_error', 'exit_code':result.returncode,
                'detail':(result.stderr.strip() or result.stdout.strip() or 'Child process terminated without diagnostic output.')[-1400:]}
    try:
        report = json.loads(result.stdout)
        if not isinstance(report, dict) or report.get('check') != 'cholesky_solve':
            raise ValueError('unexpected response')
        values = report.get('solution')
        if (not isinstance(values, list) or len(values) != 2 or
                not all(type(x) in (float,int) and abs(x-1) <= 1e-12 for x in values)):
            raise ValueError('invalid solution')
    except (ValueError, OverflowError):
        return {'status':'failed', 'reason':'invalid_result', 'detail':'The numerical child did not return the expected two coefficients.'}
    return {'status':'passed', 'check':'NumPy Cholesky and SciPy triangular solves under threadpoolctl', 'solution':values}


def _probe_mash(executable, env, timeout=60):
    """Use the same private library policy as mash_adapter.R, without a model fit."""
    if not executable:
        return {'status':'unavailable', 'reason':'Rscript not found'}
    expr = """
here <- Sys.getenv('GENOEFFECTS_ROOT')
source(file.path(here,'r_runtime.R'))
oryvia_r_paths(here)
oryvia_require('jsonlite')
oryvia_require('mashr')
stopifnot(identical(jsonlite::fromJSON(jsonlite::toJSON(17L, auto_unbox=TRUE)),17L))
cat('ORYVIA_NATIVE_OK|',as.character(packageVersion('mashr')),'|',as.character(packageVersion('jsonlite')),sep='')
"""
    try:
        proc=subprocess.run([executable,'--vanilla','-'],input=expr,env=env,capture_output=True,
                            text=True,encoding='utf8',errors='replace',timeout=timeout)
    except subprocess.TimeoutExpired:
        return {'status':'unavailable', 'reason':f'R loading exceeded {timeout} seconds. Use doctor --timeout-seconds to allow more time.'}
    except OSError as exc:
        return {'status':'unavailable', 'reason':str(exc)[:1200]}
    line=next((line for line in proc.stdout.splitlines() if line.startswith('ORYVIA_NATIVE_OK|')), '')
    bits=line.split('|')
    if proc.returncode or len(bits)!=3 or not all(bits):
        return {'status':'unavailable','reason':(proc.stderr.strip() or 'R load probe did not confirm both packages.')[-1400:]}
    return {'status':'ready','packages':{'mashr':bits[1],'jsonlite':bits[2]},
            'probe':'loaded both namespaces and round-tripped an integer with jsonlite'}

# Equal to oryvia_core.association.IMPORT_CACHE_MAX_BYTES; tests/runscope_tests.py checks that the two agree.
CACHE_CAP_BYTES = 20 * 1024 ** 3

def _doctor(arguments, env, manifest):
    import importlib.metadata
    import platform
    parser = UsageArgumentParser(prog='genoeffects doctor')
    parser.add_argument('--verify-payload', action='store_true')
    parser.add_argument('--native', action='store_true', help='Require a loadable mash backend (Rscript, mashr, jsonlite and pandas); no model fitting or installation.')
    parser.add_argument('--timeout-seconds', type=int, metavar='N', help='Seconds allowed for each dependency process (default: 30 for Python, 60 for R).')
    parser.add_argument('--output-dir', type=Path, default=None, help='Folder where results will be written, for the free-space report (default: the current folder).')
    args = parser.parse_args(arguments)
    if args.timeout_seconds is not None and args.timeout_seconds < 1:
        parser.error('--timeout-seconds must be a positive integer')
    profiles = {'core': ['numpy', 'scipy', 'threadpoolctl'], 'tables': ['openpyxl', 'xlrd'],
                'native_python_adapter': ['pandas'], 'figures': ['matplotlib', 'Pillow'], 'pdf_audit': ['PyMuPDF']}
    dependencies = {}
    for profile, names in profiles.items():
        dependencies[profile] = {}
        for name in names:
            try: value = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError: value = None
            dependencies[profile][name] = {'installed': value is not None, 'version': value}
    failures = []
    if args.verify_payload:
        expected = {'_core/' + v['path'] for v in manifest['files']} | {'_core/ORYVIA_SCIENCE_INSTALL.json'}
        expected |= {v['path'] for v in manifest['frontend_files']}
        for path in PACKAGE.rglob('*'):
            relative = path.relative_to(PACKAGE)
            generated_bytecode = path.suffix == '.pyc' and '__pycache__' in relative.parts
            if path.is_symlink() or (path.is_file() and not generated_bytecode and relative.as_posix() not in expected):
                failures.append('unexpected: ' + relative.as_posix())
        for record in manifest['files']:
            path = CORE / record['path']
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                failures.append(record['path'])
        for record in manifest['frontend_files']:
            path = PACKAGE / record['path']
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                failures.append('frontend: ' + record['path'])
    native = {'status': 'not_requested', 'library': env['GENOEFFECTS_R_LIBRARY'],
              'scope': 'R and packages are external optional tools; the core EB pipeline does not probe or install them.'}
    if args.native:
        explicit = env.get('HAP_RSCRIPT')
        executable = shutil.which(explicit or 'Rscript')
        if not executable and explicit and Path(explicit).is_file(): executable = str(Path(explicit).resolve())
        native.update(_probe_mash(executable, env, timeout=args.timeout_seconds or 60))
        native.update(executable=executable,
            action='Install mashr and jsonlite in the same private R library, install the Python native extra, and use HAP_RSCRIPT and --r-library to select that environment. See the native mash example in the standalone guide.')
        plink = shutil.which(env.get('HAP_PLINK2') or 'plink2')
        native['plink2'] = {'executable': plink, 'status': 'executable_found_not_tested' if plink else 'unavailable',
                           'scope': 'Optional binary genotype conversion; discovery is not a version, ABI or model calculation test.'}
    actual_runtime = _probe_core_runtime(env, native=args.native, timeout=args.timeout_seconds or 30)
    core_ok = (all(row['installed'] for row in dependencies['core'].values()) and actual_runtime['status']=='passed'
               and (not args.native or native.get('status')=='ready'))
    report = {'status': 'PASS' if core_ok and not failures else 'FAIL', 'python': sys.version,
              'platform': platform.platform(), 'package': str(PACKAGE), 'core': str(CORE),
              'license': manifest['license'], 'source_version':manifest.get('source_version'), 'payload_file_count': len(manifest['files']),
              'payload_verified': args.verify_payload and not failures, 'payload_failures': failures,
              'probe_timeout_seconds': {'python':args.timeout_seconds or 30, 'r':args.timeout_seconds or 60},
               'dependencies': dependencies, 'actual_runtime_check': actual_runtime, 'native': native, 'cache': env['GENOEFFECTS_CACHE'],
              'scientific_validation': 'not_performed_by_dependency_or_hash_check'}
    runscope = _runscope()
    cache = Path(env['GENOEFFECTS_CACHE'])
    state = cache.parent
    output_dir = (args.output_dir or Path.cwd()).resolve()
    report['storage'] = {'state_directory': str(state), 'cache_directory': str(cache),
                         'cache_bytes': runscope.tree_bytes(cache) if cache.exists() else 0,
                         'cache_cap_bytes': CACHE_CAP_BYTES,
                         'scratch_bytes': runscope.tree_bytes(runscope.scratch_root(state)) if runscope.scratch_root(state).exists() else 0,
                         'free_bytes_state_directory': runscope.free_bytes(state),
                         'output_directory': str(output_dir), 'free_bytes_output_directory': runscope.free_bytes(output_dir)}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if core_ok and not failures else 1

def _self_test(arguments, manifest):
    """Exercise the installed scientific package; retain receipts, not matrices.

    Runtime-only installation test suitable for an offline container. This is
    deliberately separate from model calibration and publication benchmarks.
    """
    parser = UsageArgumentParser(prog='genoeffects self-test')
    parser.add_argument('--output', type=Path, required=True, help='New JSON receipt outside the installation.')
    args = parser.parse_args(arguments)
    dest = _outside_package(args.output)
    if dest.exists():
        raise ValueError('Self-test receipt already exists; choose a new file.')
    dest.parent.mkdir(parents=True, exist_ok=True)
    import platform
    report = {'schema': 'oryvia.installed_self_test.v1', 'status': 'RUNNING',
              'source_version': manifest.get('source_version'), 'platform': platform.platform(),
              'python': sys.version, 'package': str(PACKAGE), 'commands': [],
              'synthetic': True, 'network_downloads': False,
              'scope': 'Installed core EB, seven posterior stages, pipeline execution/resume and failure propagation; not statistical calibration or native R validation.'}
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix='oryvia-self-test-', dir=dest.parent) as folder:
            work = Path(folder).resolve()
            if not work.is_relative_to(dest.parent.resolve()) or work == dest.parent.resolve():
                raise ValueError('Temporary self-test directory left its declared parent.')
            prefix = [sys.executable, '-I', '-B', '-m', 'oryvia_science', '--state-dir', str(work/'state')]
            env = {k: v for k, v in os.environ.items() if not k.startswith(('PYTHON', 'ORYVIA_SCIENCE_'))}
            env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

            def invoke(label, arguments, expected=0):
                tick = time.perf_counter()
                run = subprocess.run(prefix + list(map(str, arguments)), cwd=work, env=env,
                                     capture_output=True, text=True, encoding='utf8', errors='replace', timeout=180)
                report['commands'].append({'step': label, 'exit_code': run.returncode,
                    'expected_exit_code': expected, 'seconds': time.perf_counter()-tick,
                    'stdout': run.stdout[-5000:], 'stderr': run.stderr[-3000:]})
                if run.returncode != expected:
                    raise ValueError(label + ': unexpected exit code ' + str(run.returncode))
                return run

            def read(path):
                return json.loads(path.read_text(encoding='utf8'))

            invoke('payload', ['doctor', '--verify-payload'])
            invoke('examples', ['example', '--directory', work/'examples'])
            request = work/'examples/scientific_minimal.json'
            invoke('preflight', ['analyze', '--request', request, '--validate'])
            for name in ('spectral_signal', 'matched_filter'):
                invoke(name, ['analyze', '--request', work/('examples/'+name+'.json'),
                              '--output', work/name])
            task_manifest = work/'tasks.json'
            task_manifest.write_text(json.dumps({'schema': 'oryvia.hpc_pipeline.v1', 'tasks': [
                {'task_id': 'core', 'request': str(request)}]}), encoding='utf8')
            run = invoke('pipeline', ['pipeline', 'run', '--manifest', task_manifest,
                '--output', work/'pipeline', '--threads', '1'])
            summary = json.loads(run.stdout.strip().splitlines()[-1])
            if summary.get('status') != 'complete':
                raise ValueError('Self-test pipeline did not finish scientifically complete.')
            run = invoke('resume', ['pipeline', 'run', '--manifest', task_manifest,
                '--output', work/'pipeline', '--threads', '1', '--resume'])
            resumed = json.loads(run.stdout.strip().splitlines()[-1])
            if resumed.get('skipped') != 1:
                raise ValueError('Unchanged complete task was not reused by resume.')
            results = list((work/'pipeline').rglob('result.json'))
            if len(results) != 1:
                raise ValueError('Expected exactly one fitted result.')
            result = read(results[0])
            fit = result.get('core_fit_status', {})
            if fit.get('status') != 'complete' or fit.get('coverage', {}).get('posterior_pattern_trait_pairs', 0) <= 0:
                raise ValueError('The installed core produced no complete fitted posterior family.')
            chain = result.get('effect_pipeline', {})
            stages = chain.get('stages', [])
            expected = {'posterior_value', 'list_risk', 'posterior_check', 'posterior_resolution',
                'ranking_sensitivity', 'response_geometry', 'sign_state_agreement'}
            if not expected <= {v['id'] for v in stages} or any(v['status'] != 'complete' for v in stages):
                raise ValueError('The seven posterior stages and their prerequisites did not all complete.')
            report['stage_statuses'] = {v['id']: v['status'] for v in stages}
            report['fitted_result_sha256'] = hashlib.sha256(results[0].read_bytes()).hexdigest()
            # A fully missing trait must not become a successful resumed result.
            missing = read(request)
            for item in missing['files']:
                source = request.parent/item.pop('path')
                content = source.read_text(encoding='utf8')
                if item['role'] == 'phenotype':
                    lines = content.splitlines()
                    content = lines[0]+'\n'+'\n'.join(line.split('\t')[0]+'\t\t' for line in lines[1:])+'\n'
                item['text'] = content
            missing_file = work/'missing.json'
            missing_file.write_text(json.dumps(missing), encoding='utf8')
            invoke('missing_phenotype', ['analyze', '--request', missing_file, '--output', work/'missing'], expected=2)
            if read(work/'missing/status.json').get('status') != 'partial':
                raise ValueError('Missing phenotype lost its partial status.')
            missing_result = read(work/'missing/result.json')
            coverage = missing_result.get('core_fit_status', {}).get('coverage', {})
            if coverage.get('posterior_pattern_trait_pairs') != 0 or set(coverage.get('traits_without_posterior', [])) != {'trait_lower', 'trait_higher'}:
                raise ValueError('All-missing observations acquired a fictitious posterior.')
            task_manifest.write_text(json.dumps({'schema': 'oryvia.hpc_pipeline.v1', 'tasks': [
                {'task_id': 'missing', 'request': str(missing_file)}]}), encoding='utf8')
            for repeat in range(2):
                run = invoke('partial_pipeline' if not repeat else 'partial_resume',
                    ['pipeline', 'run', '--manifest', task_manifest, '--output', work/'missing_pipeline',
                     '--threads', '1'] + (['--resume'] if repeat else []), expected=2)
                repeated = json.loads(run.stdout.strip().splitlines()[-1])
                if repeated.get('status') != 'partial' or repeated.get('skipped') != 0:
                    raise ValueError('A partial task was incorrectly reused as complete.')
            attempts = list((work/'missing_pipeline/tasks/missing/attempts').iterdir())
            if len(attempts) != 2 or not all(path.is_dir() for path in attempts):
                raise ValueError('Partial resume did not produce a fresh attempt.')
            report.update(complete_tasks_reused=1, partial_attempts=len(attempts),
                          posterior_pattern_trait_pairs=fit['coverage']['posterior_pattern_trait_pairs'])
            report['status'] = 'PASS'
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        report.update(status='FAIL', error_type=type(exc).__name__, error=str(exc))
    report.update(seconds=time.perf_counter()-started, temporary_data_removed=not Path(folder).exists() if 'folder' in locals() else True)
    # Exclusive creation also prevents replacing a receipt created concurrently.
    with dest.open('x', encoding='utf8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'status': report['status'], 'receipt': str(dest), 'temporary_data_removed': report['temporary_data_removed']}, ensure_ascii=False))
    return 0 if report['status'] == 'PASS' else 1


ORIENTATION = '''GenoEffects estimates genotype effects on quantitative traits.

Most people need three commands:
  {program} gwas -g genotypes.tsv -p phenotypes.tsv -o gwas_run     one association test per marker and trait
  {program} effects -g genotypes.tsv -p phenotypes.tsv --encoding dosage -o effect_fit
                                                                    shrunken effect estimates with intervals
  {program} example --profile gwas --directory demo                 synthetic tables to try the commands on

Try it on the synthetic data:
  {program} example --profile gwas --directory demo
  {program} gwas -g demo/genotypes.tsv -p demo/phenotypes.tsv -o demo_gwas

Help: '{program} --help' lists every command; '{program} COMMAND --help' shows its options,
defaults and units.'''


def write_gwas_demo(dest):
    """60 samples and 200 markers with two traits, written with the standard library only."""
    import random
    rng = random.Random(20261201)
    markers = [f'm{j:03d}' for j in range(200)]
    freq = [rng.uniform(0.1, 0.9) for _ in markers]
    samples = [f'S{i:03d}' for i in range(60)]
    dosage = [[sum(rng.random() < f for _ in range(2)) for f in freq] for _ in samples]
    height = [0.8 * row[7] + 0.5 * row[42] + rng.gauss(0, 1) for row in dosage]
    weight = [0.6 * row[19] + rng.gauss(0, 1) for row in dosage]
    dest.mkdir(parents=True)
    with (dest / 'genotypes.tsv').open('w', encoding='utf8', newline='\n') as stream:
        stream.write('sample_id\t' + '\t'.join(markers) + '\n')
        for name, row in zip(samples, dosage):
            stream.write(name + '\t' + '\t'.join(str(v) for v in row) + '\n')
    with (dest / 'phenotypes.tsv').open('w', encoding='utf8', newline='\n') as stream:
        stream.write('sample_id\theight\tweight\n')
        for name, h, w in zip(samples, height, weight):
            stream.write(f'{name}\t{h:.4f}\t{w:.4f}\n')
    return {'status': 'created', 'synthetic': True, 'directory': str(dest),
            'files': ['genotypes.tsv', 'phenotypes.tsv']}


def main(argv=None):
    invoked = Path(sys.argv[0]).stem
    program = 'oryvia-science' if invoked == 'oryvia-science' else 'genoeffects'
    state_name = '.genoeffects' if program == 'genoeffects' else '.oryvia-science'
    help_lines = []
    for group, entries in COMMAND_GROUPS:
        help_lines.append(group)
        help_lines.extend(f"  {name:<16} {description}" for name, description in entries)
        help_lines.append("")
    help_lines.extend((
        f"Get started: {program} example --profile core --directory study",
        f"Show options: {program} COMMAND --help",
        "Exit codes: 0 complete, 1 failed, 2 partial scientific result, 64 invalid arguments.",
    ))
    parser = UsageArgumentParser(
        prog=program,
        description="GenoEffects: estimate genetic effects, compare gene families, and run reproducible workflows.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="\n".join(help_lines),
    )
    parser.add_argument('-V', '--version', action=_VersionAction, program_name=program)
    parser.add_argument('--state-dir', type=Path, default=Path.home()/state_name,
                        help=f'Writable cache and state outside the installation (default ~/{state_name}).')
    parser.add_argument('--r-library', type=Path, help='Explicit compatible R package library; never copied or installed automatically.')
    parser.add_argument('command', nargs='?', choices=COMMANDS, metavar='COMMAND', help='Analysis or workflow command from the list below.')
    parser.add_argument('arguments', nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.command is None:
        print(ORIENTATION.format(program=program))
        return 0
    if args.command == 'clean':
        return _clean(args)
    # One run folder for the command: temporary files of the command and of its children land in it, and it is removed at the end.
    with _runscope().Scope(_outside_package(args.state_dir), args.command):
        return _dispatch(args, program)


def _runscope():
    """The run-scope module lives with the core files and is loaded by path, so that importing the CLI changes no sys.path."""
    from ._core import runscope
    return runscope


def _clean(args):
    """List the caches and the leftovers of killed runs with their sizes; delete them only with --yes. Results are not here."""
    runscope = _runscope()
    parser = UsageArgumentParser(prog='genoeffects clean')
    parser.add_argument('--yes', action='store_true', help='delete the leftovers and the cache listed (default: list only)')
    options = parser.parse_args(args.arguments)
    state = _outside_package(args.state_dir)
    rows = runscope.leftovers(state)
    if not rows:
        print(f'nothing to clean in {state}')
        return 0
    for row in rows:
        owner = f"  (command {row['command']})" if row.get('command') else ''
        print(f"{row['kind']:<9} {row['bytes']:>16,} bytes  {row['path']}{owner}")
    print(f"total {sum(row['bytes'] for row in rows):,} bytes in {state}")
    if not options.yes:
        print('nothing was deleted; run again with --yes to delete the leftovers and the cache')
        return 0
    removed = 0
    for row in rows:
        if row['kind'] in ('leftover', 'cache'):
            shutil.rmtree(row['path'], ignore_errors=True)
            removed += row['bytes']
    print(f'deleted {removed:,} bytes; results are not part of the state folder and were not touched')
    return 0


# Stage helps answered in this process: a help needs the stage's own module, not the numerical packages, and a second
# interpreter would cost more than the help itself. The module prints the text it prints when run as the stage.
HELP_STAGES = {'gwas': ('gwas_cli.py', ()), 'effects': ('research_cli.py', ('--effects-command',))}

def _stage_help(command):
    script, prefix = HELP_STAGES[command]
    sys.path.insert(0, str(CORE))
    sys.argv = [str(CORE / script), *prefix, '--help']
    module = importlib.import_module(Path(script).stem)
    try:
        module.main()
    except SystemExit as stop:
        return stop.code if isinstance(stop.code, int) else 0
    return 0

def _dispatch(args, program):
    try:
        if args.command in HELP_STAGES and args.arguments in (['--help'], ['-h']):
            return _stage_help(args.command)
        manifest = _payload()
        env = _environment(args.state_dir, args.r_library)
        if args.command == 'self-test': return _self_test(args.arguments, manifest)
        if args.command == 'example': return _example(args.arguments)
        if args.command == 'doctor': return _doctor(args.arguments, env, manifest)
        if args.command == 'gwas': return _launch('gwas_cli.py', args.arguments, env)
        if args.command in ('bridge-qc', 'bridge-review'):
            _guard_outputs(args.arguments)
            module = 'paired_platform_qc' if args.command == 'bridge-qc' else 'paired_projection_review'
            return _launch('examples/'+module+'.py', args.arguments, env)
        if args.command == 'leaf-chlorophyll':
            return _launch('examples/leaf-chlorophyll/leaf_chlorophyll.py', args.arguments, env)
        if args.command == 'quartet':
            return _launch('quartet_jc69.py', args.arguments, env)
        if args.command in ('effects','summary-effects','effect-transfer','method','orthogroups'):
            if args.command == 'orthogroups': return _launch('orthogroup_cli.py', args.arguments, env)
            return _launch('research_cli.py', ['--'+args.command+'-command', *args.arguments], env)
        if args.command == 'catalog':
            sub = UsageArgumentParser(prog='genoeffects catalog')
            sub.add_argument('-o', '--output', type=Path, required=True)
            output = sub.parse_args(args.arguments).output
            return _launch('research_cli.py', ['--pipeline-catalog', str(output)], env)
        script = 'hpc_pipeline.py' if args.command == 'pipeline' else 'research_cli.py'
        status = _launch(script, args.arguments, env)
        return status
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f'{program}: {exc}', file=sys.stderr)
        return 1

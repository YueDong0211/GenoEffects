"""Discover native tools without loading another operating system's runtime."""
from __future__ import annotations
import json
import locale
import os
import platform
import re
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent

_INJECTION_KEYS = frozenset(('R_HOME','R_LIBS','R_LIBS_USER','R_LIBS_SITE',
    'R_PROFILE','R_PROFILE_USER','R_ENVIRON','R_ENVIRON_USER','R_DEFAULT_PACKAGES',
    'LD_PRELOAD','LD_LIBRARY_PATH','DYLD_LIBRARY_PATH','DYLD_FALLBACK_LIBRARY_PATH',
    'DYLD_INSERT_LIBRARIES','PERL5LIB','PERL5OPT','RUBYOPT','NODE_OPTIONS',
    'MPLCONFIGDIR','MATPLOTLIBRC','MPLBACKEND'))

def registered_example(method):
    """Find one declared example in the installed payload or the standalone source tree."""
    if not isinstance(method, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", method):
        raise ValueError("Invalid method identifier for a registered example")
    relative = "examples/" + method + ".json"
    installed = HERE / relative
    if installed.is_file() or (HERE / "ORYVIA_SCIENCE_INSTALL.json").is_file():
        return installed
    if HERE.name == "_core" and HERE.parent.name == "oryvia_science" and HERE.parent.parent.name == "science_package":
        project = HERE.parent.parent.parent
        manifest_path = project / "science_payload.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            if (manifest.get("source_root") == HERE.relative_to(project).as_posix()
                    and relative in manifest.get("source_distribution_files", ())):
                return project / relative
    return installed


def science_storage(root=None, source=None):
    """Explicit writable paths for an installed, manifest-marked science package.

    Workstation checkouts have no ORYVIA_SCIENCE_INSTALL.json and retain their original
    paths. A packaged core must be launched through its isolated CLI; request
    data never controls executable discovery or these process-level paths.
    """
    base=Path(root or HERE).resolve();env=os.environ if source is None else source
    marker=base/'ORYVIA_SCIENCE_INSTALL.json'
    if not marker.is_file():return None
    prefix = 'GENOEFFECTS_' if 'GENOEFFECTS_ROOT' in env else 'ORYVIA_SCIENCE_'
    configured_root = env.get(prefix + 'ROOT')
    if not configured_root or Path(configured_root).resolve() != base:
        raise ValueError('Use the installed genoeffects CLI to select writable scientific cache and R library paths.')
    if json.loads(marker.read_text(encoding='utf8')).get('schema')!='oryvia.science_payload.v1':
        raise ValueError('Unsupported standalone scientific payload manifest.')
    paths={}
    for kind, suffix in (('cache', 'CACHE'), ('r_library', 'R_LIBRARY')):
        value = env.get(prefix + suffix, '')
        path=Path(value).expanduser()
        if not value or not path.is_absolute() or path.resolve().is_relative_to(base.parent):
            raise ValueError('Scientific '+kind+' must be an explicit absolute path outside the installed package.')
        paths[kind]=path.resolve()
    return paths


def clean_environment(root=None, source=None):
    """Remove inherited interpreter injection; return a copy, never edit the OS.

    System PATH remains available for explicit native-tool discovery. Each tool
    is resolved to an absolute executable before invocation. Native shared-library
    overrides must be deliberate via HAP_NATIVE_LIBRARY_PATH.
    """
    base=Path(root or HERE).resolve();env=dict(os.environ if source is None else source)
    removed={key for key in env if key.startswith('PYTHON') or key in _INJECTION_KEYS}
    prior=env.get('ORYVIA_REMOVED_ENV_KEYS','').split(',')
    for key in removed:env.pop(key,None)
    env['ORYVIA_REMOVED_ENV_KEYS']=','.join(sorted(removed.union(k for k in prior if k)))
    # Matplotlib must not read a user's matplotlibrc or configuration directory.
    storage=science_storage(base,env)
    env['MPLCONFIGDIR']=str((storage['cache'] if storage else base/'logs')/'matplotlib')
    env['MATPLOTLIBRC']=str(base/'runtime_matplotlibrc')
    env['MPLBACKEND']='Agg'
    env['PYTHONNOUSERSITE']='1'
    env['PYTHONUTF8']='1'
    # Set before NumPy/BLAS loads: reducing an already initialized pool does
    # not release all native thread workspaces. Explicit cluster settings win.
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        if not env.get(key, '').strip():env[key]='1'
    if env.get('HAP_NATIVE_LIBRARY_PATH'):
        key='DYLD_LIBRARY_PATH' if platform.system()=='Darwin' else 'LD_LIBRARY_PATH'
        env[key]=env['HAP_NATIVE_LIBRARY_PATH']
    # Avoid an empty or relative PATH element resolving a file in the current
    # working directory. We do not hide explicitly selected cluster tools.
    env['PATH']=os.pathsep.join(p for p in env.get('PATH','').split(os.pathsep) if p and Path(p).is_absolute())
    return env

def platform_info():
    return {'system':platform.system(),'machine':platform.machine(),'python_platform':platform.platform(),
            'bundled_windows_runtime':platform.system()=='Windows'}

def _windows_path(value):
    return bool(re.match(r'^[A-Za-z]:[\\/]',str(value))) or str(value).startswith('\\\\')

def _native_executable(value):
    if not value:return None
    value=str(value).strip().strip('"')
    if platform.system()!='Windows' and (_windows_path(value) or Path(value).suffix.lower() in ('.exe','.cmd','.bat')):return None
    found=shutil.which(value)
    path=Path(found or value).expanduser()
    if not path.is_file():return None
    if platform.system()!='Windows':
        if not os.access(path,os.X_OK):return None
        try:
            with path.open('rb') as handle:
                if handle.read(2)==b'MZ':return None
        except OSError:return None
    return str(path.resolve())

def find_executable(tool,envname=None,bundledrelative=None,root=None):
    """An explicit override is authoritative; an invalid one never falls back."""
    base=Path(root) if root is not None else HERE
    if envname and os.environ.get(envname):return _native_executable(os.environ[envname])
    candidates=[]
    if bundledrelative:candidates.append(base/bundledrelative)
    # Native add-ons can be supplied without changing an existing Windows bundle.
    if platform.system()!='Windows':
        system=platform.system().lower();machine=platform.machine().lower()
        candidates.extend([base/'runtime'/system/machine/'bin'/tool,base/'runtime'/system/'bin'/tool])
    candidates.append(shutil.which(tool))
    return next((found for value in candidates if (found:=_native_executable(value))),None)

def r_library(root=None):
    system=platform.system()
    storage=science_storage(root)
    return storage['r_library'] if storage else Path(root or HERE)/('r_library' if system=='Windows' else 'r_library_macos' if system=='Darwin' else 'r_library_linux')

def r_library_code(root=None):
    """The shared R helper restricts all platforms to app and base R libraries."""
    base=Path(root or HERE)
    helper=json.dumps(str(base/'r_runtime.R').replace('\\','/'))
    folder=json.dumps(str(base).replace('\\','/'))
    return 'source('+helper+'); oryvia_r_paths('+folder+'); '

def r_environment(root=None):
    """A subprocess copy with an application-private R package library."""
    base=Path(root or HERE).resolve();env=clean_environment(base)
    for key in ('R_LIBS','R_LIBS_USER','R_LIBS_SITE'):env[key]=str(r_library(base))
    # --vanilla is also passed by every model worker. These paths additionally
    # prevent startup hooks when an R package starts a child R process.
    for key in ('R_PROFILE','R_PROFILE_USER','R_ENVIRON','R_ENVIRON_USER'):env[key]=os.devnull
    if platform.system()=='Windows':
        # R on Windows rejects a session temp directory containing a space.
        # Prefer the same directory's Win32 alias before using the user's temp.
        requested = next((env[k] for k in ('TMPDIR','TMP','TEMP') if env.get(k)), None)
        if requested and ' ' in requested:
            import ctypes
            candidates = [Path(requested)]
            if env.get('LOCALAPPDATA'):
                candidates.append(Path(env['LOCALAPPDATA']) / 'Temp')
            for path in candidates:
                if not path.is_dir() or not os.access(path, os.W_OK):
                    continue
                resolved = str(path.resolve())
                if ' ' in resolved:
                    short = ctypes.create_unicode_buffer(32768)
                    n = ctypes.windll.kernel32.GetShortPathNameW(resolved, short, len(short))
                    if not 0 < n < len(short) or ' ' in short.value:
                        continue
                    resolved = short.value
                env['TMPDIR'] = resolved
                break
        bundled=base/'runtime'/'R'
        executable=bundled/'bin'/'Rscript.exe'
        selected=env.get('HAP_RSCRIPT')
        if executable.is_file() and (not selected or Path(selected).resolve()==executable.resolve()):env['R_HOME']=str(bundled)
        for key in ('LC_ALL','LC_COLLATE','LC_CTYPE','LC_MONETARY','LC_NUMERIC','LC_TIME','LANG','LANGUAGE'):env.pop(key,None)
    return env


# ---------------------------------------------------------------- child processes
# Every child process the engine starts follows one rule (tests/process_rule_tests.py): its standard input is closed, it
# has a timeout, and when the timeout ends it, the whole process tree is ended. Output goes to files, not pipes: a pipe
# held open by a grandchild (R starts one) would block the caller after a timeout until that grandchild exits.

def process_alive(pid):
    if not pid:
        return False
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = wintypes.HANDLE
        handle = kernel.OpenProcess(0x1000, False, int(pid))   # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
    except OSError:
        return False
    return True

def process_tree(root):
    """Process IDs of root and of every process it started, from one process snapshot (Windows)."""
    import ctypes
    from ctypes import wintypes
    class Entry(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                    ('th32DefaultHeapID', ctypes.c_size_t), ('th32ModuleID', wintypes.DWORD), ('cntThreads', wintypes.DWORD),
                    ('th32ParentProcessID', wintypes.DWORD), ('pcPriClassBase', wintypes.LONG), ('dwFlags', wintypes.DWORD),
                    ('szExeFile', wintypes.WCHAR * 260)]
    kernel = ctypes.windll.kernel32
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel.CreateToolhelp32Snapshot(0x00000002, 0)   # TH32CS_SNAPPROCESS
    children = {}
    if snapshot and snapshot != wintypes.HANDLE(-1).value:
        entry = Entry()
        entry.dwSize = ctypes.sizeof(Entry)
        more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            children.setdefault(entry.th32ParentProcessID, []).append(entry.th32ProcessID)
            more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
        kernel.CloseHandle(snapshot)
    found, stack = set(), [int(root)]
    while stack:
        pid = stack.pop()
        if pid not in found:
            found.add(pid)
            stack.extend(children.get(pid, []))
    return found

def kill_tree(pid):
    """End a process and every process it started. On Windows the tree is read before anything is ended, because the
    children of a process that has already ended cannot be found any more."""
    if not pid:
        return
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        for victim in process_tree(int(pid)):
            handle = kernel.OpenProcess(0x0001, False, victim)   # PROCESS_TERMINATE
            if handle:
                kernel.TerminateProcess(handle, 1)
                kernel.CloseHandle(handle)
    else:
        try:
            os.killpg(os.getpgid(int(pid)), signal.SIGKILL)   # the child was started in its own session
        except OSError:
            pass

def _universal_newlines(text):
    """What subprocess.run(text=True) returns: every line ending as a newline character."""
    return text.replace('\r\n', '\n').replace('\r', '\n')


def run_bounded(argv, *, timeout, capture_output=False, stdout=None, stderr=None, text=False, encoding=None,
                errors=None, env=None, cwd=None, check=False, creationflags=None):
    """subprocess.run under the child-process rule: standard input closed, a timeout, and on timeout the whole process
    tree ended. The timeout raises subprocess.TimeoutExpired, as subprocess.run does, after the tree has ended. Output
    is read from files; the returned CompletedProcess and the CalledProcessError are those of subprocess.run."""
    if not timeout or timeout <= 0:
        raise ValueError('a child process needs a positive timeout')
    argv = [str(part) for part in argv]
    scratch = Path(tempfile.mkdtemp(prefix='oryvia_child_'))
    handles = []
    try:
        capture_out = capture_output or stdout == subprocess.PIPE
        capture_err = capture_output or stderr == subprocess.PIPE
        out_path = err_path = None
        if capture_out:
            out_path = scratch / 'stdout.bin'
            out = out_path.open('wb')
            handles.append(out)
        else:
            out = stdout
        if capture_err:
            err_path = scratch / 'stderr.bin'
            err = err_path.open('wb')
            handles.append(err)
        elif stderr == subprocess.STDOUT:
            err = out if out is not None else subprocess.STDOUT
        else:
            err = stderr
        options = {'stdin': subprocess.DEVNULL, 'stdout': out, 'stderr': err, 'env': env, 'cwd': cwd}
        if os.name == 'nt':
            options['creationflags'] = creationflags or 0
        else:
            options['start_new_session'] = True
        process = subprocess.Popen(argv, **options)
        timed_out = False
        try:
            returncode = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_tree(process.pid)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            returncode = None
        for handle in handles:
            handle.close()
        handles = []
        data_out = out_path.read_bytes() if out_path is not None else None
        data_err = err_path.read_bytes() if err_path is not None else None
        if text or encoding is not None or errors is not None:
            codec = encoding or locale.getpreferredencoding(False)
            data_out = _universal_newlines(data_out.decode(codec, errors or 'strict')) if data_out is not None else None
            data_err = _universal_newlines(data_err.decode(codec, errors or 'strict')) if data_err is not None else None
        if timed_out:
            raise subprocess.TimeoutExpired(argv, timeout, output=data_out, stderr=data_err)
        if check and returncode:
            raise subprocess.CalledProcessError(returncode, argv, output=data_out, stderr=data_err)
        return subprocess.CompletedProcess(argv, returncode, data_out, data_err)
    finally:
        for handle in handles:
            handle.close()
        shutil.rmtree(scratch, ignore_errors=True)

def check_output_bounded(argv, *, timeout, **options):
    """subprocess.check_output under the child-process rule (see run_bounded)."""
    return run_bounded(argv, timeout=timeout, stdout=subprocess.PIPE, check=True, **options).stdout

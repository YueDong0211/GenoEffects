"""Temporary space of one command: a run-scoped folder that is removed when the command ends.

Every command that starts child processes gets one folder under <state directory>/tmp. Its owner's process id is
recorded in owner.json; the temporary-file variables (TMPDIR, TEMP, TMP) point at it, so every temporary file a
command or its children create lands there. The folder is removed when the command ends, normally, on an error
and on Ctrl-C. A run that was killed leaves its folder behind; the next start finds that its owner is gone and
removes it. Results are never kept here: they are written only to the output folder the user names.

Caches are separate: <state directory>/cache holds converted genotype stores for batch runs and is capped at
oryvia_core.association.IMPORT_CACHE_MAX_BYTES (20 GiB; least recently used stores go first). `genoeffects clean`
lists the caches and leftovers with their sizes and deletes them only with --yes.
"""
from __future__ import annotations

import json
import contextlib
import hashlib
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path

RUN_PREFIX = 'run-'
TEMP_VARIABLES = ('TMPDIR', 'TEMP', 'TMP')


def portable_argv(argv, input_flags, *, repeated=(), output_token='@OUTPUT@'):
    """Keep arguments separate and resolve only the flags that actually denote files."""
    outputs = ('-o', '--output')
    paths = (*input_flags, *outputs)
    saved = []
    pending = None
    for token in argv:
        flag, separator, value = token.partition('=')
        if token in paths:
            pending = token
            saved.append(token)
            continue
        if separator and flag in paths:
            saved.append(flag)
            pending = flag
        elif len(token) > 2 and token[:2] in paths and not token.startswith('--'):
            pending, value = token[:2], token[2:]
            saved.append(pending)
        elif pending and not token.startswith('-'):
            value = token
        else:
            pending = None
            saved.append(token)
            continue
        saved.append(output_token if pending in outputs else str(Path(value).expanduser().resolve()))
        if pending not in repeated:
            pending = None
    return saved


@contextlib.contextmanager
def output_lock(output):
    """Keep the same lock inode while a run folder is moved aside and replaced."""
    from hpc_pipeline import file_lock, reject_links
    path = Path(os.path.abspath(output))
    reject_links(path)
    if path == path.parent:
        raise ValueError('Choose a named output directory.')
    with file_lock(path.parent / ('.' + path.name + '.genoeffects.lock')):
        yield


def inference_identity(payload=None):
    """Hash the scientific runtime, including the shared core below the top-level modules."""
    from hpc_pipeline import canonical, environment_identity, native_identity, native_requirements
    identity = environment_identity()
    native = native_identity(native_requirements(payload or {}))
    if any(not item.get('verified') for item in native.values()):
        return None
    identity['native_tools'] = native
    return hashlib.sha256(canonical(identity)).hexdigest()


def previous_attempt(output, input_paths):
    """Retain the interrupted run and any files its owner stored there."""
    output = Path(output).resolve()
    if Path.cwd().is_relative_to(output) or any(Path(p).resolve().is_relative_to(output) for p in input_paths):
        raise ValueError('The output directory contains the working directory or a named input; choose a new output directory.')
    previous = output.with_name(output.name + '.previous-' + uuid.uuid4().hex)
    output.rename(previous)
    return previous


def save_completion(output, names, code):
    """Write the final marker only after the promised files have been produced."""
    from hpc_pipeline import digest, save
    files = {name: digest(output / name) for name in names}
    save(output / 'cli_completion.json', {'exit_code': code, 'outputs': files})


def completed_code(output, names):
    """A missing or damaged published result is an interrupted run for resume purposes."""
    from hpc_pipeline import digest
    try:
        receipt = json.loads((output / 'cli_completion.json').read_text(encoding='utf8'))
        if not isinstance(receipt, dict):
            return None
        code = receipt.get('exit_code')
        files = receipt.get('outputs')
        if type(code) is int and code in (0, 2) and isinstance(files, dict) and set(names).issubset(files):
            root = output.resolve()
            for name, checksum in files.items():
                member = output / name
                if Path(name).is_absolute() or '..' in Path(name).parts or not member.resolve().is_relative_to(root):
                    return None
                if member.is_symlink() or not member.is_file() or digest(member) != checksum:
                    return None
            return code
    except (ValueError, OSError):
        pass
    return None


class InsufficientSpace(OSError):
    """The estimate for a run exceeds the free space; the message gives the needed and the available bytes."""


def scratch_root(state):
    return Path(state) / 'tmp'


def pid_alive(pid):
    """True when a process with this id exists. Windows: OpenProcess; POSIX: signal 0 (which sends nothing)."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == 'nt':
        import ctypes
        query_limited_information = 0x1000
        still_active = 259
        kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(query_limited_information, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5   # access denied: the process exists but is not ours
        try:
            # A process object can outlive its process while a handle to it is open, so the exit code decides.
            code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return code.value == still_active
            return True
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def tree_bytes(path):
    """Bytes in the files under a folder (or of one file); unreadable entries are skipped."""
    path = Path(path)
    if path.is_file():
        return path.stat().st_size
    total = 0
    for directory, _, filenames in os.walk(path):
        for name in filenames:
            try:
                total += (Path(directory) / name).stat().st_size
            except OSError:
                pass
    return total


def free_bytes(path):
    """Free bytes on the file system that holds path (or its nearest existing parent)."""
    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    return shutil.disk_usage(str(probe)).free


def require_free(path, needed, what):
    """Refuse before any work starts when the estimate exceeds the free space; the message gives both amounts."""
    available = free_bytes(path)
    if needed > available:
        raise InsufficientSpace(
            f'{what} needs about {needed:,} bytes; {available:,} bytes are free at {path}. '
            'Free some space or choose an output folder on another disk.')


def _owner(folder):
    try:
        return json.loads((folder / 'owner.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def run_folders(state):
    root = scratch_root(state)
    if not root.is_dir():
        return []
    if root.is_symlink() or os.path.ismount(root):
        raise ValueError(f'Linked or mounted temporary directory: {root}')
    return sorted(path for path in root.iterdir() if not path.is_symlink() and path.is_dir()
                  and re.fullmatch(r'run-[1-9][0-9]{0,9}-[0-9a-f]{8}', path.name))


def is_stale(folder, now=None):
    if folder.is_symlink() or (folder / 'owner.json').is_symlink() or os.path.ismount(folder):
        return False
    owner = _owner(folder)
    pid = owner.get('pid') if isinstance(owner, dict) else None
    return bool(type(pid) is int and 0 < pid < 2**31 and owner.get('command')
                and re.fullmatch(rf'run-{pid}-[0-9a-f]{{8}}', folder.name) and not pid_alive(pid))


def sweep(state):
    """Remove the folders of runs whose process is gone. Returns the removed paths."""
    removed = []
    for folder in run_folders(state):
        if is_stale(folder):
            # Mounted child directories are not scratch owned by this process.
            from oryvia_science.maintenance import linux_mounts
            if any(p.is_relative_to(folder) for p in linux_mounts()) or any(
                os.path.ismount(Path(parent) / child)
                for parent, directories, _ in os.walk(folder) for child in directories
            ):
                continue
            try:
                shutil.rmtree(folder)
            except FileNotFoundError:
                continue
            removed.append(folder)
    return removed


def leftovers(state):
    """What `genoeffects clean` lists: leftover run folders and the cache, each with its size. Results are not here."""
    rows = []
    for folder in run_folders(state):
        owner = _owner(folder) or {}
        rows.append({'kind': 'leftover' if is_stale(folder) else 'in use', 'path': folder,
                     'bytes': tree_bytes(folder), 'command': owner.get('command')})
    cache = Path(state) / 'cache'
    if cache.exists():
        rows.append({'kind': 'cache', 'path': cache, 'bytes': tree_bytes(cache), 'command': None})
    return rows


class Scope:
    """Context manager: one run folder for the command, the temporary-file variables pointed at it, and the removal."""

    def __init__(self, state, command):
        self.state = Path(state)
        self.command = command
        self.path = None
        self._saved = {}
        self._saved_tempdir = None

    def __enter__(self):
        root = scratch_root(self.state)
        root.mkdir(parents=True, exist_ok=True)
        sweep(self.state)
        self.path = root / f'{RUN_PREFIX}{os.getpid()}-{uuid.uuid4().hex[:8]}'
        self.path.mkdir()
        (self.path / 'owner.json').write_text(json.dumps({'pid': os.getpid(), 'command': self.command}), encoding='utf-8')
        self._saved = {name: os.environ.get(name) for name in TEMP_VARIABLES}
        self._saved_tempdir = tempfile.tempdir
        for name in TEMP_VARIABLES:
            os.environ[name] = str(self.path)
        tempfile.tempdir = str(self.path)
        return self.path

    def __exit__(self, *exc_info):
        for name, value in self._saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        tempfile.tempdir = self._saved_tempdir
        if self.path is not None:
            shutil.rmtree(self.path, ignore_errors=True)
        return False

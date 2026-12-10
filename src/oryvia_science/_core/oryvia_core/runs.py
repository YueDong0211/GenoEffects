"""Run store and dispatcher: queued runs start in separate worker processes.

status.json in each run folder is the single source of truth. A run whose worker stops
sending heartbeats is reported as interrupted; identical inputs and settings return the
existing run instead of starting a duplicate.
"""
from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from .pipeline import now, read_json, write_json, HEARTBEAT_SECONDS

STALE_SECONDS = max(30.0, HEARTBEAT_SECONDS * 15)
ACTIVE = ('queued', 'starting', 'running')
RUN_ID = re.compile(r'[a-f0-9]{32}')
# A cancelled worker stops itself within pipeline.CANCEL_POLL_SECONDS once its watchdog runs (a worker still starting up
# has no watchdog yet). If it has not stopped after this long, its process tree is ended: a cancel then completes in
# about CANCEL_GRACE_SECONDS plus a fraction of a second, within the two seconds the interface promises.
CANCEL_GRACE_SECONDS = 0.5


def _alive(pid):
    if not pid:
        return False
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = ctypes.c_ulong()
            return bool(kernel.GetExitCodeProcess(handle, ctypes.byref(code))) and code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _windows_tree(roots):
    """Process IDs of the roots and of every process they started, from one Toolhelp snapshot (milliseconds)."""
    import ctypes
    from ctypes import wintypes

    class ProcessEntry(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('th32ProcessID', wintypes.DWORD),
                    ('th32DefaultHeapID', ctypes.c_size_t), ('th32ModuleID', wintypes.DWORD),
                    ('cntThreads', wintypes.DWORD), ('th32ParentProcessID', wintypes.DWORD),
                    ('pcPriClassBase', wintypes.LONG), ('dwFlags', wintypes.DWORD), ('szExeFile', wintypes.WCHAR * 260)]

    kernel = ctypes.windll.kernel32
    kernel.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    kernel.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.c_void_p]
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel.CreateToolhelp32Snapshot(0x00000002, 0)  # TH32CS_SNAPPROCESS
    children = {}
    if snapshot and snapshot != wintypes.HANDLE(-1).value:
        entry = ProcessEntry()
        entry.dwSize = ctypes.sizeof(ProcessEntry)
        more = kernel.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            children.setdefault(entry.th32ParentProcessID, []).append(entry.th32ProcessID)
            more = kernel.Process32NextW(snapshot, ctypes.byref(entry))
        kernel.CloseHandle(snapshot)
    found, stack = set(), [int(root) for root in roots]
    while stack:
        pid = stack.pop()
        if pid not in found:
            found.add(pid)
            stack.extend(children.get(pid, []))
    return found


def _terminate(pid):
    """End a process and every process it started. A venv's python.exe is a launcher for the interpreter it starts,
    so the whole tree is ended, not only the process with this ID. The tree is read before anything is ended, because
    a child of a process that has already ended cannot be found any more."""
    if not pid:
        return
    try:
        if os.name == 'nt':
            import ctypes
            from ctypes import wintypes
            kernel = ctypes.windll.kernel32
            kernel.OpenProcess.restype = wintypes.HANDLE
            kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
            kernel.CloseHandle.argtypes = [wintypes.HANDLE]
            for victim in _windows_tree([int(pid)]):
                handle = kernel.OpenProcess(0x0001, False, victim)  # PROCESS_TERMINATE
                if handle:
                    kernel.TerminateProcess(handle, 1)
                    kernel.CloseHandle(handle)
        else:
            os.killpg(os.getpgid(int(pid)), signal.SIGKILL)  # the worker leads its own session on POSIX
    except (OSError, ValueError):
        pass


def _worker_pid(path):
    """Process ID of the worker, written by the dispatcher when it starts the worker (None if not written yet)."""
    try:
        return int((Path(path) / 'worker.pid').read_text(encoding='utf-8').strip())
    except (OSError, ValueError):
        return None


def _status_pid(path):
    """Process ID the worker itself reported in status.json (the interpreter, not a launcher)."""
    try:
        return int(read_json(Path(path) / 'status.json').get('pid') or 0) or None
    except (OSError, ValueError, TypeError):
        return None


def _is_running(path):
    try:
        return read_json(Path(path) / 'status.json').get('status') in ('starting', 'running')
    except (OSError, ValueError):
        return False


def _discard_partial(path):
    """Clear derived outputs from this attempt before allowing the same folder to be reused."""
    for name in ('results', 'figures'):
        directory = Path(path) / name
        if directory.exists():
            shutil.rmtree(directory)
    (Path(path) / 'summary.json').unlink(missing_ok=True)


class RunStore:
    def __init__(self, base, app_root, python=None, max_parallel=1):
        self.base = Path(base)
        self.app_root = Path(app_root)
        self.python = python or sys.executable
        self.max_parallel = max_parallel
        self.lock = threading.RLock()
        self.cancel_finished = threading.Condition(self.lock)
        self.cancelling = set()
        self.thread = None

    # ---------------------------------------------------------------- queries
    def folder(self, run_id):
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise ValueError('Invalid run ID.')
        path = self.base / run_id
        if not (path / 'status.json').exists():
            raise FileNotFoundError(run_id)
        return path

    def status(self, run_id):
        path = self.folder(run_id)
        with self.lock:
            state = read_json(path / 'status.json')
            if state.get('status') in ('starting', 'running'):
                stale = time.time() - float(state.get('heartbeat_at') or 0) > STALE_SECONDS
                if stale and not _alive(state.get('pid')):
                    state.update(status='interrupted', finished_at=now(),
                                 error={'code': 'worker_stopped', 'retryable': True,
                                        'message': 'The analysis stopped before finishing (the computer may have restarted).',
                                        'hint': 'Run it again; the inputs are kept.'})
                    write_json(path / 'status.json', state)
            return state

    def list(self):
        if not self.base.exists():
            return []
        rows = []
        for path in self.base.iterdir():
            if RUN_ID.fullmatch(path.name) and (path / 'status.json').exists():
                try:
                    rows.append(self.status(path.name))
                except (OSError, ValueError):
                    continue
        return sorted(rows, key=lambda s: s.get('created_at', ''), reverse=True)

    def find(self, key):
        for state in self.list():
            if state.get('key') == key and state.get('status') in ACTIVE + ('complete',):
                return state
        return None

    # ---------------------------------------------------------------- commands
    def submit(self, request, key):
        with self.lock:
            existing = self.find(key)
            if existing:
                return dict(existing, deduplicated=True)
            run_id = uuid.uuid4().hex
            path = self.base / run_id
            path.mkdir(parents=True)
            write_json(path / 'request.json', request)
            state = {'id': run_id, 'key': key, 'name': request.get('name'), 'status': 'queued',
                     'created_at': now(), 'progress': {'stage': 'queued', 'message': 'Waiting to start'}}
            write_json(path / 'status.json', state)
        self.ensure_dispatcher()
        return state

    def cancel(self, run_id):
        path = self.folder(run_id)
        with self.cancel_finished:
            self.cancel_finished.wait_for(lambda: run_id not in self.cancelling)
            state = read_json(path / 'status.json')
            if state['status'] == 'queued':
                state.update(status='cancelled', finished_at=now())
                write_json(path / 'status.json', state)
                return self.status(run_id)
            if state['status'] not in ('starting', 'running'):
                return self.status(run_id)
            (path / 'cancel.request').write_text(now(), encoding='utf-8')
            self.cancelling.add(run_id)
        try:
            self._stop_worker(path)
            return self.status(run_id)
        finally:
            with self.cancel_finished:
                self.cancelling.discard(run_id)
                self.cancel_finished.notify_all()

    def _stop_worker(self, path, grace=CANCEL_GRACE_SECONDS):
        """Wait up to grace seconds for the worker to stop itself, then end its process and mark the run cancelled.

        The worker's own watchdog normally stops it within a fraction of a second, even inside a long block of work;
        the process is only ended when that does not happen (for example, native code that does not return).
        """
        pids = {p for p in (_worker_pid(path), _status_pid(path)) if p}
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline and (_is_running(path) or any(_alive(p) for p in pids)):
            time.sleep(0.05)
        if any(_alive(p) for p in pids):
            for pid in pids:
                _terminate(pid)
            end = time.monotonic() + 0.5
            while any(_alive(p) for p in pids) and time.monotonic() < end:
                time.sleep(0.02)
        with self.lock:
            state = read_json(path / 'status.json')
            if state['status'] in ('starting', 'running'):
                state.update(status='cancelled', finished_at=now())
                write_json(path / 'status.json', state)
        # A worker may commit the results between accepting the stop and observing the flag.
        if state['status'] == 'cancelled':
            try:
                _discard_partial(path)
            except OSError as error:
                state['cleanup'] = {'pending': True, 'message': str(error)}
                write_json(path / 'status.json', state)
        elif state['status'] == 'complete':
            (path / 'cancel.request').unlink(missing_ok=True)

    def retry(self, run_id):
        path = self.folder(run_id)
        with self.cancel_finished:
            # The worker may already have written 'cancelled' while its dispatcher still owns the outputs.
            self.cancel_finished.wait_for(lambda: run_id not in self.cancelling)
            state = read_json(path / 'status.json')
            if state['status'] not in ('failed', 'interrupted', 'cancelled'):
                raise ValueError('Only a failed, interrupted or cancelled run can be started again.')
            try:
                _discard_partial(path)
                (path / 'worker.pid').unlink(missing_ok=True)
                (path / 'cancel.request').unlink(missing_ok=True)
            except OSError as error:
                raise ValueError(f'Could not clear the previous attempt. Close any open result files, '
                                 f'check write access, and retry. {error}') from error
            state = {k: v for k, v in state.items()
                     if k not in ('error', 'finished_at', 'started_at', 'pid', 'heartbeat_at', 'cleanup')}
            state.update(status='queued', progress={'stage': 'queued', 'message': 'Waiting to start'})
            write_json(path / 'status.json', state)
        self.ensure_dispatcher()
        return state

    # ---------------------------------------------------------------- dispatcher
    def ensure_dispatcher(self):
        with self.lock:
            if self.thread is None or not self.thread.is_alive():
                self.thread = threading.Thread(target=self._loop, name='oryvia-run-dispatcher', daemon=True)
                self.thread.start()

    def _loop(self):
        idle = 0
        while idle < 60:
            started = self.dispatch_once()
            states = self.list()
            idle = 0 if any(s['status'] in ACTIVE for s in states) or started else idle + 1
            time.sleep(1.0)

    def dispatch_once(self):
        with self.lock:
            states = self.list()
            running = [s for s in states if s['status'] in ('starting', 'running')]
            queued = sorted((s for s in states if s['status'] == 'queued'), key=lambda s: s.get('created_at', ''))
            started = 0
            for state in queued[: max(0, self.max_parallel - len(running))]:
                self._start(state['id'])
                started += 1
            return started

    def _start(self, run_id):
        path = self.base / run_id
        state = read_json(path / 'status.json')
        state.update(status='starting', heartbeat_at=time.time(), progress={'stage': 'starting', 'message': 'Starting'})
        # Written before the worker exists: from here on the worker is the only writer.
        write_json(path / 'status.json', state)
        log = open(path / 'worker.log', 'ab')
        kwargs = {'cwd': str(path), 'stdout': log, 'stderr': subprocess.STDOUT, 'stdin': subprocess.DEVNULL}
        if os.name == 'nt':
            kwargs['creationflags'] = 0x08000000 | 0x00000200  # CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP
        else:
            kwargs['start_new_session'] = True
        env = dict(os.environ, PYTHONUTF8='1')
        try:
            proc = subprocess.Popen([self.python, '-I', '-X', 'utf8', str(self.app_root / 'oryvia_core' / 'worker.py'),
                                     str(path), str(self.app_root)], env=env, **kwargs)
        except OSError as error:
            state.update(status='failed', finished_at=now(),
                         error={'code': 'worker_not_started', 'message': str(error), 'retryable': True,
                                'hint': 'Check that the application folder is complete, then run again.'})
            write_json(path / 'status.json', state)
        else:
            # Retain the process handle until exit and reap finished workers even if no more jobs are submitted.
            threading.Thread(target=proc.wait, name='oryvia-run-reaper', daemon=True).start()
            # Written by the dispatcher only (the worker never writes it), so a cancel can find the process at once.
            (path / 'worker.pid').write_text(str(proc.pid), encoding='utf-8')
        finally:
            log.close()

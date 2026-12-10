"""Machine resources for an analysis: cores, memory and free disk space, and the three run modes.

No new dependency: Windows uses ctypes (GetLogicalProcessorInformationEx, GlobalMemoryStatusEx); Linux reads
/sys/devices/system/cpu and /proc/meminfo. When the physical core count cannot be determined, logical / 2 is used
and the basis says so. The modes only choose how many worker processes a run may use: they never change a result.
"""
import ctypes
import os
import re
import shutil
import struct
import sys
from pathlib import Path, PurePosixPath

MODES = ('auto', 'quiet', 'full')
MEMORY_FRACTION = 0.6        # share of the available memory a run may budget
QUIET_MAX_WORKERS = 2        # quiet mode uses at most two workers


class _MemoryStatus(ctypes.Structure):
    _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]


def _windows_physical_cores():
    """Count processor-core records (RelationProcessorCore = 0) from GetLogicalProcessorInformationEx."""
    kernel32 = ctypes.windll.kernel32
    length = ctypes.c_uint32(0)
    kernel32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(length))
    if length.value == 0:
        return None
    buffer = ctypes.create_string_buffer(length.value)
    if not kernel32.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(length)):
        return None
    raw = buffer.raw[:length.value]
    count, offset = 0, 0
    while offset < len(raw):
        relationship, size = struct.unpack_from('<II', raw, offset)
        if size == 0:
            return None
        if relationship == 0:
            count += 1
        offset += size
    return count or None


def _windows_memory():
    status = _MemoryStatus()
    status.dwLength = ctypes.sizeof(_MemoryStatus)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return None, None
    return int(status.ullTotalPhys), int(status.ullAvailPhys)


def _linux_physical_cores(cpu_ids):
    pairs = set()
    cpu_root = Path('/sys/devices/system/cpu')
    try:
        topology_paths = (cpu_root.glob('cpu[0-9]*/topology') if cpu_ids is None else
                          (cpu_root / f'cpu{cpu}/topology' for cpu in cpu_ids))
        for topology in topology_paths:
            pairs.add((int((topology / 'physical_package_id').read_text()), int((topology / 'core_id').read_text())))
    except (OSError, ValueError):
        return None
    return len(pairs) or None


def _linux_cgroup_directories(membership, mounts):
    """Yield the process's cgroup v2 directory and any visible ancestors."""
    cgroup = next((PurePosixPath(line.split(':', 2)[2]) for line in membership.splitlines() if line.startswith('0::')), None)
    if cgroup is None or not cgroup.is_absolute() or '..' in cgroup.parts:
        return
    for line in mounts.splitlines():
        details, _, filesystem = line.partition(' - ')
        fields = details.split()
        if not filesystem.startswith('cgroup2 ') or len(fields) < 5:
            continue
        def decode(field):
            return re.sub(r'\\([0-7]{3})', lambda match: chr(int(match.group(1), 8)), field)

        root, mountpoint = PurePosixPath(decode(fields[3])), Path(decode(fields[4]))
        if not cgroup.is_relative_to(root):
            continue
        path = mountpoint.joinpath(*cgroup.relative_to(root).parts)
        while path != mountpoint:
            yield path
            path = path.parent
        yield mountpoint
        return


def _limit_value(path):
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _linux_cgroup_limits(directories=None):
    """CPU capacity, memory limit and current memory headroom in the visible cgroup hierarchy."""
    if directories is None:
        try:
            directories = _linux_cgroup_directories(Path('/proc/self/cgroup').read_text(),
                                                    Path('/proc/self/mountinfo').read_text())
        except OSError:
            return None, None, None
    cpu_limits, memory_limits, memory_headroom = [], [], []
    for path in directories:
        try:
            quota, period = map(int, (path / 'cpu.max').read_text().split())
        except (OSError, ValueError):
            pass
        else:
            if quota > 0 and period > 0:
                cpu_limits.append(max(1, quota // period))
        limit = _limit_value(path / 'memory.max')
        usage = _limit_value(path / 'memory.current')
        if limit is not None and limit >= 0:
            memory_limits.append(limit)
            if usage is not None and usage >= 0:
                memory_headroom.append(max(0, limit - usage))
    return (min(cpu_limits, default=None), min(memory_limits, default=None),
            min(memory_headroom, default=None))


def _limit_fact(host, limit):
    if host is None:
        return limit
    if limit is None:
        return host
    return min(host, limit)


def _linux_memory():
    try:
        values = {}
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, _, rest = line.partition(':')
            values[key] = int(rest.split()[0]) * 1024
        return values.get('MemTotal'), values.get('MemAvailable')
    except (OSError, ValueError, IndexError):
        return None, None


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]


def peak_memory_bytes():
    """Peak resident memory of this process: the peak working set on Windows, VmHWM on Linux; None if unknown.

    Memory-mapped genotype pages count while they are resident, so this is an upper bound for the scan.
    """
    if os.name == 'nt':
        kernel32, psapi = ctypes.WinDLL('kernel32'), ctypes.WinDLL('psapi')
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        counters = _ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            return None
        return int(counters.PeakWorkingSetSize)
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def _cpu_affinity():
    if hasattr(os, 'sched_getaffinity'):
        try:
            return os.sched_getaffinity(0) or None
        except OSError:
            pass
    return None


def _nearest_existing(folder):
    path = Path(folder).resolve()
    while not path.exists() and path != path.parent:
        path = path.parent
    return path


def detect(folder=None):
    """Facts about this machine. Unknown values are None; nothing is guessed except where stated in 'basis'."""
    affinity = _cpu_affinity()
    logical = len(affinity) if affinity else (os.cpu_count() or 1)
    cpu_limit, memory_limit = None, None
    if os.name == 'nt':
        physical = _windows_physical_cores()
        total, available = _windows_memory()
    elif sys.platform.startswith('linux'):
        physical = _linux_physical_cores(affinity)
        total, available = _linux_memory()
        cpu_limit, memory_limit, headroom = _linux_cgroup_limits()
        total = _limit_fact(total, memory_limit)
        available = _limit_fact(available, headroom)
    else:
        physical, (total, available) = None, (None, None)
    physical = _limit_fact(physical, logical)
    return {'logical_cores': logical,
            'physical_cores': physical,
            'physical_cores_basis': 'counted' if physical else 'not determined; logical / 2 used',
            'cpu_quota_workers': cpu_limit,
            'memory_cgroup_limit_bytes': memory_limit,
            'memory_total_bytes': total,
            'memory_available_bytes': available,
            'disk_free_bytes': int(shutil.disk_usage(_nearest_existing(folder)).free) if folder else None}

def plan(mode='auto', folder=None, facts=None, job=None):
    """{workers, memory_budget_bytes, mode, basis}: how many worker processes a run may use, and its memory budget.

    auto: chosen from the job size (job = {"units": markers x samples x traits, "model": "GLM" or "MLM"};
    see auto_workers); quiet: at most two; full: all physical cores. The memory budget is
    MEMORY_FRACTION of the available memory in every mode (None when the available memory is unknown).
    """
    if mode not in MODES:
        raise ValueError(f'mode must be one of {", ".join(MODES)}.')
    facts = facts or detect(folder)
    physical = facts['physical_cores'] or max(1, facts['logical_cores'] // 2)
    bounded_cores = _limit_fact(physical, facts.get('cpu_quota_workers'))
    max_workers = _limit_fact(facts['logical_cores'], facts.get('cpu_quota_workers'))
    if mode == 'auto':
        if job is None:
            workers, rule = 1, 'no job size given: one worker'
        else:
            workers, rule = auto_workers(job['units'], job['model'], bounded_cores)
    elif mode == 'quiet':
        workers, rule = max(1, min(QUIET_MAX_WORKERS, bounded_cores)), f'at most {QUIET_MAX_WORKERS} workers'
    else:
        workers, rule = bounded_cores, 'all available physical cores'
    available = facts['memory_available_bytes']
    budget = int(MEMORY_FRACTION * available) if available is not None else None
    cores = (f'{physical} physical cores' if facts['physical_cores']
             else f'{physical} cores (physical count not determined; logical / 2)')
    memory = (f'memory budget {MEMORY_FRACTION:.0%} of {available:,} bytes available' if budget
              else 'memory budget unknown (available memory not determined)')
    quota = facts.get('cpu_quota_workers')
    if quota is not None:
        cores += f', cgroup CPU quota allows {quota} workers'
    if facts.get('memory_cgroup_limit_bytes') is not None:
        memory += ' (including cgroup memory limits)'
    return {'workers': int(workers), 'max_workers': max_workers, 'cpu_quota_workers': quota,
            'memory_cgroup_limit_bytes': facts.get('memory_cgroup_limit_bytes'), 'memory_budget_bytes': budget, 'mode': mode,
            'basis': f'{mode}: {rule} on {cores} = {workers} workers; {memory}'}

# Auto mode (WP-41 A2): the job decides, not the machine alone. One worker is used when the single-worker scan would
# take under AUTO_SECONDS_PER_WORKER per worker added; never more than AUTO_CAP, and never more than physical cores - 1.
AUTO_CAP = 8                  # until measurements justify more (on the 24-core machine, gains were small beyond 4 to 8)
AUTO_SECONDS_PER_WORKER = 2.0
# One worker's scan rate in units (markers x samples x traits) per second, measured on this machine in WP-41 (Phase A
# and A2, several runs per model: GLM 1.2e7 and 9.5e6; MLM 7.3e6 and 3.9e6). Rounded down so that the rule does not
# undercount the work.
SCAN_UNITS_PER_SECOND = {'GLM': 1.0e7, 'MLM': 5.0e6}


def auto_workers(units, model, physical):
    """(workers, basis) for a scan of units = markers x samples x traits under the model on physical cores."""
    if model not in SCAN_UNITS_PER_SECOND:
        raise ValueError('model must be GLM or MLM.')
    rate = SCAN_UNITS_PER_SECOND[model]
    single = units / rate
    by_job = int(single // AUTO_SECONDS_PER_WORKER)
    workers = max(1, min(by_job, physical - 1, AUTO_CAP))
    basis = (f'{units:,} units ({model}) take about {single:.1f} s on one worker at {rate:,.0f} units/s; one worker per '
             f'{AUTO_SECONDS_PER_WORKER:g} s of single-worker scan, at most {AUTO_CAP} and at most physical cores - 1 = '
             f'{physical - 1}: {workers} workers')
    return workers, basis


def peak_private_bytes():
    """Peak private (committed) memory of this process: PeakPagefileUsage on Windows, None elsewhere.

    Unlike the working set, this excludes memory-mapped file pages, so it is the memory a run owns.
    """
    if os.name != 'nt':
        return None
    kernel32, psapi = ctypes.WinDLL('kernel32'), ctypes.WinDLL('psapi')
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_ProcessMemoryCounters), ctypes.c_ulong]
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(_ProcessMemoryCounters)
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return int(counters.PeakPagefileUsage)

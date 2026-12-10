"""Provenance of a result: which code, which versions, which parameters.

core_fingerprint() hashes the content of every module in this package (line endings normalised),
so two copies with the same fingerprint compute the same numbers, whatever their version string.
It is part of the de-duplication key of a run (intake.dataset_key) and is written into every output.
The fingerprint of the released core is recorded in scripts/core_fingerprints.json by
scripts/sync_oryvia_core.py; a content change without a CORE_VERSION change is refused there.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from . import CORE_VERSION

PACKAGE_DIR = Path(__file__).resolve().parent
PROVENANCE_SCHEMA = 'oryvia.provenance.v1'


def fingerprint_of(directory):
    """SHA-256 over the *.py modules of one directory, in name order, with CRLF read as LF."""
    digest = hashlib.sha256()
    for path in sorted(Path(directory).glob('*.so')):
        digest.update(path.name.encode('utf-8') + b'\0')
        digest.update(path.read_bytes().replace(b'\r\n', b'\n') + b'\0')
    return digest.hexdigest()


@lru_cache(maxsize=1)
def core_fingerprint():
    return fingerprint_of(PACKAGE_DIR)


def _version(distribution):
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _threadpool_version():
    try:
        import threadpoolctl
        return threadpoolctl.__version__
    except ImportError:
        return None


@lru_cache(maxsize=1)
def git_commit():
    """Commit of the repository that contains this package, when git and a checkout are present."""
    try:
        done = subprocess.run(['git', 'rev-parse', '--short=12', 'HEAD'], cwd=str(PACKAGE_DIR), stdin=subprocess.DEVNULL,
                              capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else None


def environment():
    import numpy
    import scipy
    return {'python': platform.python_version(), 'implementation': platform.python_implementation(),
            'numpy': numpy.__version__, 'scipy': scipy.__version__, 'threadpoolctl': _threadpool_version(),
            'platform': f'{platform.system()} {platform.release()} {platform.machine()}',
            'executable_name': Path(sys.executable).name}


def provenance_record(parameters_used=None):
    """The block written into summary.json and analysis.json."""
    return {'schema': PROVENANCE_SCHEMA, 'core_version': CORE_VERSION, 'core_fingerprint': core_fingerprint(),
            'package_version': _version('genoeffects'), 'git_commit': git_commit(), 'environment': environment(),
            'parameters_used': parameters_used or {},
            'recorded_at': datetime.now(timezone.utc).isoformat(timespec='seconds')}

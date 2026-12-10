"""Worker process entry: python -I -X utf8 worker.py <run_dir> <application_root>

Runs one analysis outside the local web service, so a closed window or a busy page
never stops or slows the computation.
"""
import sys
from pathlib import Path


def main():
    run_dir, root = Path(sys.argv[1]), Path(sys.argv[2])
    sys.path.insert(0, str(root))
    from oryvia_core.pipeline import execute
    state = execute(run_dir)
    return 0 if state.get('status') == 'complete' else 1


def _native_entry():
    sys.exit(main())

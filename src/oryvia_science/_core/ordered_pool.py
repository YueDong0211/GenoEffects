"""Ordered worker-process map for the effect pipeline.

Results come back in item order whatever the worker count, and BLAS/OpenMP run at one thread in
every computing process, so a job gives the same numbers in this process or in a worker. The
serial path (workers <= 1) runs the jobs here, under the same one-thread BLAS limit when
threadpoolctl is available. Workers are spawned, never forked, so they start from a clean state.
"""
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext

BLAS_THREADS = 1
_THREAD_KEYS = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')


def _thread_limit():
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return nullcontext()
    return threadpool_limits(limits=BLAS_THREADS)


@contextmanager
def _worker_environment():
    """Environment for the worker processes; set before they import numpy, then restored here."""
    saved = {key: os.environ.get(key) for key in _THREAD_KEYS}
    os.environ.update({key: str(BLAS_THREADS) for key in _THREAD_KEYS})
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def ordered_results(function, items, workers, initializer=None, initargs=()):
    """Yield function(item) for each item, in item order.

    initializer(*initargs) runs once in every computing process before its first job; it is used to
    hand over large read-only data once instead of with every job.
    """
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        if initializer is not None:
            initializer(*initargs)
        with _thread_limit():
            for item in items:
                yield function(item)
        return
    with _worker_environment(), ProcessPoolExecutor(
            max_workers=min(int(workers), len(items)), mp_context=multiprocessing.get_context('spawn'),
            initializer=initializer, initargs=initargs) as pool:
        futures = [pool.submit(function, item) for item in items]
        for future in futures:
            yield future.result()

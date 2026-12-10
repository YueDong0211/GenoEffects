"""Text reading shared by intake and the association engine.

A file is read as UTF-8 (a byte-order mark is removed). Files that are not valid UTF-8 are read
as GB18030, the encoding Excel uses for "CSV (Comma delimited)" on Chinese Windows and that
also reads GBK. The decision is made from the first 4 MiB, so a multibyte character cut at
the sample boundary does not count as an error.
"""
from __future__ import annotations

import codecs
import gzip
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

SAMPLE_BYTES = 4 * 1024 * 1024
FALLBACK_ENCODING = 'gb18030'


def is_gzip(path):
    with Path(path).open('rb') as f:
        return f.read(2) == b'\x1f\x8b'


@lru_cache(maxsize=256)
def _detect(path, size, modified):
    compressed = is_gzip(path)
    with (gzip.open(path, 'rb') if compressed else Path(path).open('rb')) as f:
        sample = f.read(SAMPLE_BYTES)
    if sample.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return 'utf-16'   # a UTF-16 text file (Windows "Unicode" text); the byte-order mark is consumed by the codec
    if sample.startswith(codecs.BOM_UTF8):
        return 'utf-8-sig'
    try:
        codecs.getincrementaldecoder('utf-8')().decode(sample, final=False)
        return 'utf-8-sig'
    except UnicodeDecodeError:
        return FALLBACK_ENCODING


def detect_encoding(path):
    """'utf-8-sig' for UTF-8 text (with or without a byte-order mark), else 'gb18030'."""
    stat = Path(path).stat()
    return _detect(str(path), stat.st_size, stat.st_mtime_ns)


@contextmanager
def open_text(path):
    """Text stream for a plain or gzip-compressed file, decoded as detect_encoding() says."""
    path = Path(path)
    encoding = detect_encoding(path)
    if is_gzip(path):
        with gzip.open(path, 'rt', encoding=encoding, newline='') as f:
            yield f
    else:
        with path.open('r', encoding=encoding, newline='') as f:
            yield f

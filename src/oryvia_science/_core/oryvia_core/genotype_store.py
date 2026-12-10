"""Genotypes in two bits each, in the PLINK 1 .bed layout (SNP-major).

File layout: the three bytes 0x6c 0x1b 0x01, then one record per variant of ceil(samples / 4) bytes. Sample j sits in
byte j // 4, at bit pair 2 * (j % 4). The codes are PLINK's, and the decoded values are copies of the .bim A1 allele:

    00  two copies of A1 (dosage 2)     01  missing
    10  one copy of A1 (dosage 1)       11  no copy of A1 (dosage 0)

A PLINK .bed file is read in place with BedStore. A text or VCF genotype matrix is written once into the same layout.
Values outside 0..2 have no code, so their stores stay int8 or float64 (see association.py).
"""
from pathlib import Path

import numpy as np

MAGIC = b'\x6c\x1b\x01'
HEADER_BYTES = len(MAGIC)
MISSING_CODE = 1
DECODE = np.array([2.0, np.nan, 1.0, 0.0])        # code -> copies of A1; NaN is missing
CONVERT_BLOCK_BYTES = 4 * 1024 ** 2                # variants converted per block, as int8 bytes (keeps the peak small)


def record_bytes(samples):
    """Bytes of one variant's record."""
    return (int(samples) + 3) // 4


def file_bytes(samples, markers):
    """Size of a store with the given sample and variant counts."""
    return HEADER_BYTES + int(markers) * record_bytes(samples)


def check_file(path, samples, markers):
    """Raise ValueError unless path is a SNP-major PLINK .bed holding at least markers records of samples."""
    path = Path(path)
    with path.open('rb') as f:
        magic = f.read(HEADER_BYTES)
    if magic != MAGIC:
        raise ValueError(f'{path.name}: only SNP-major PLINK .bed files (PLINK 1.9 default) are supported.')
    size, expected = path.stat().st_size, file_bytes(samples, markers)
    if size < expected:
        raise ValueError(f'{path.name} is shorter than its .bim and .fam files describe ({size} bytes; {expected} are needed).')


def _check_values(values):
    if values.size and (int(values.min()) < -1 or int(values.max()) > 2):
        raise ValueError('a 2-bit genotype store holds whole calls 0..2 and missing only')


def _codes(values):
    """Two-bit codes of whole calls (any shape); -1 is missing. A call of 2 is code 00, the zero default."""
    codes = (values == -1).view(np.uint8) * np.uint8(MISSING_CODE)   # masks, added: faster than indexed assignment
    codes += (values == 0).view(np.uint8) * np.uint8(0b11)
    codes += (values == 1).view(np.uint8) * np.uint8(0b10)
    return codes


def pack_records(values):
    """Packed records for variants: values is (variants, samples) of whole calls, -1 for missing.

    Returns uint8 of shape (variants, ceil(samples / 4)); the first sample of each byte is in the two lowest bits.
    """
    values = np.asarray(values)
    _check_values(values)
    k, n = values.shape
    codes = np.zeros((k, record_bytes(n) * 4), dtype=np.uint8)
    codes[:, :n] = _codes(values)
    quads = codes.reshape(k, -1, 4)
    return quads[..., 0] | (quads[..., 1] << 2) | (quads[..., 2] << 4) | (quads[..., 3] << 6)


class BedStore:
    """Read-only 2-bit genotype store, memory-mapped. dosage_block gives copies of A1 as float64 with NaN for missing."""

    def __init__(self, path, samples, markers):
        self.path = str(path)
        self.samples, self.markers = int(samples), int(markers)
        self.width = record_bytes(self.samples)
        self._mm = np.memmap(self.path, mode='r', dtype=np.uint8, offset=HEADER_BYTES, shape=(self.markers, self.width))

    def close(self):
        self._mm._mmap.close()

    def dosage_block(self, sample_indices, start, end):
        """(selected samples, variants start..end) of float64 dosages, in the order of sample_indices."""
        return self._decode(self._mm[start:end], sample_indices)

    def dosages(self, sample_indices, marker_indices):
        """(selected samples, selected variants) of float64 dosages; the variants may be in any order."""
        return self._decode(self._mm[np.asarray(marker_indices, dtype=np.intp)], sample_indices)

    @staticmethod
    def _decode(records, sample_indices):
        idx = np.asarray(sample_indices, dtype=np.intp)
        raw = np.asarray(records[:, idx >> 2])
        codes = np.ascontiguousarray(((raw >> ((idx & 3) * 2).astype(np.uint8)) & 3).T)   # small: one byte per cell
        return DECODE[codes]   # samples x variants, already contiguous


def convert_sample_matrix(staging, samples, markers, out_path):
    """Write the sample-major int8 matrix in staging (samples x markers, -1 for missing) as a store at out_path.

    Blocks of variants are packed before they are transposed, so the transposed data is a quarter of the cells. The
    matrix is never held whole. The caller removes the staging file.
    """
    matrix = np.memmap(staging, mode='r', dtype=np.int8, shape=(samples, markers))
    width = record_bytes(samples)
    block = max(1, min(markers, CONVERT_BLOCK_BYTES // max(1, samples)))
    with open(out_path, 'wb') as f:
        f.write(MAGIC)
        for start in range(0, markers, block):
            end = min(start + block, markers)
            values = np.asarray(matrix[:, start:end])
            _check_values(values)
            codes = np.zeros((width * 4, end - start), dtype=np.uint8)   # samples padded to a whole byte
            codes[:samples] = _codes(values)
            quads = codes.reshape(width, 4, end - start)
            packed = quads[:, 0] | (quads[:, 1] << 2) | (quads[:, 2] << 4) | (quads[:, 3] << 6)   # bytes x variants
            f.write(np.ascontiguousarray(packed.T).tobytes())
    del matrix

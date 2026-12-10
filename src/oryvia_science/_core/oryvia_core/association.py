# Association engine shared by ORYVIA Workstation and GenoEffects (single copy;
# population_workflow is a one-line alias in both products since 2026-11-29).
"""Disk-backed quantitative GLM for standard sample-by-marker tables and VCF.

The population route deliberately does not use the legacy JSON matrix intake.
Only bounded genotype blocks and limited result previews enter memory/API replies.
OLS uses an orthonormal covariate projection and marker-specific complete cases.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import itertools
import json
import math
import mmap
import multiprocessing
import os
import shutil
import sqlite3
import time
import uuid
from collections import Counter, OrderedDict, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

from decimal import Decimal, InvalidOperation

import numpy as np

from .genotype_store import MAGIC as BED_MAGIC, BedStore, check_file, convert_sample_matrix, pack_records
from .intake import _plink_marker_ids, declared_missing_copy, iter_rows, validate_missing_codes


class BinaryCallContainsTwo(ValueError):
    """A value of two requires a different declared input encoding."""


GT = {'0/0': 0, '0|0': 0, '0/1': 1, '1/0': 1, '0|1': 1,
      '1|0': 1, '1/1': 2, '1|1': 2, './.': -1, '.|.': -1, '.': -1}


def _dosage_token(token, upper, *, hardcalls=False):
    """Validate the source domain before binary64 can round onto its boundary."""
    if token in ('0', '1', '2'):
        value = int(token)
        return (float(value), None) if value <= upper else (None, 'outside_dosage_range')
    try:
        value = float(token)
    except (ValueError, OverflowError):
        return None, 'invalid_numeric_dosage'
    if not math.isfinite(value) or not 0 <= value <= upper:
        return None, 'outside_dosage_range'
    if value == 0 or value == upper or hardcalls:
        try:
            exact = Decimal(token)
        except InvalidOperation:
            return None, 'invalid_numeric_dosage'
        if value == 0 and exact != 0:
            return None, 'binary64_underflow'
        if exact > upper:
            return None, 'outside_dosage_range'
        if hardcalls and (not value.is_integer() or exact != int(value)):
            return None, 'not_an_exact_hardcall'
    return value, None


def _gt_dosage(value, ploidy):
    """Count biallelic ALT copies; never infer a genotype's declared ploidy.

    VCF 4.5 permits a leading phase indicator and mixed separators. Phase is
    irrelevant to this additive dosage, but missing alleles are not reference
    alleles: a partially observed genotype remains entirely missing.
    """
    if value == '.':
        return -1, 'missing'
    if ploidy == 2 and value in GT:
        dosage = GT[value]
        return dosage, 'missing' if dosage < 0 else None
    if value.startswith(('/', '|')):
        value = value[1:]
    alleles = value.replace('|', '/').split('/')
    if any(a not in ('0', '1', '.') for a in alleles):
        return -1, 'invalid_gt_allele'
    if len(alleles) != ploidy:
        return -1, 'ploidy_mismatch'
    if '.' in alleles:
        return -1, 'missing' if all(a == '.' for a in alleles) else 'partial_missing'
    return alleles.count('1'), None


def _vcf_samples(line, previous=None):
    if previous is not None:
        raise ValueError('VCF contains more than one #CHROM sample header; sample order cannot change within a file.')
    cells = line.rstrip('\r\n').split('\t')
    if cells[:9] != ['#CHROM','POS','ID','REF','ALT','QUAL','FILTER','INFO','FORMAT']:
        raise ValueError('VCF requires the standard #CHROM through FORMAT columns in their declared order.')
    samples = cells[9:]
    if not samples or any(not s.strip() or s != s.strip() for s in samples) or len(samples) != len(set(samples)):
        raise ValueError('VCF needs non-empty, unique sample IDs without surrounding whitespace.')
    return samples


SCHEMA = 'oryvia.population.v1'
MISSING = {'', '.', 'na', 'nan', 'n/a', 'null', 'none'}
# GT uses signed int8 storage with -1 reserved for missing calls. This is a
# storage limit, not a biological bound or a parameter estimated from a sample.
MAX_PLOIDY = int(np.iinfo(np.int8).max)
RESULT_COLUMNS = ['trait', 'marker_id', 'chromosome', 'position', 'n', 'beta', 'se',
                  't', 'p_value', 'q_value', 'status', 'maf', 'missing_rate',
                  'effect_allele', 'other_allele', 'ref', 'alt', 'mac', 'q_value_all_traits']
# Columns added after the first release; saved result databases may lack them.
LATER_ASSOCIATION_COLUMNS = ('mac', 'q_value_all_traits')
# Operational allocation budgets, not filters or statistical parameters.  The
# block allowance covers concurrent float/bool block arrays and one SVD context;
# it is an estimate of these work arrays, not a promise about process-wide RSS.
BLOCK_WORK_BYTES = 256 * 1024 ** 2
CONTEXT_CACHE_BYTES = 64 * 1024 ** 2
BLOCK_BYTES_PER_CELL = 80
CONTEXT_CACHE_MAX_ENTRIES = 256
# Columns of a scan block are processed in groups of this width (cache-sized); the per-column results do not change.


def _block_plan(sample_n, design_columns, requested, marker_n):
    """Choose a block width before allocating its design/SVD or genotype arrays."""
    # Float64 design copies, SVD vectors and residuals; allow quadratic work only
    # in the small covariate dimension. No sample-by-sample matrix is formed.
    context_reserve = 32 * sample_n * (design_columns + 1) + 16 * design_columns ** 2
    marker_bytes = BLOCK_BYTES_PER_CELL * sample_n + 1024
    capacity = (BLOCK_WORK_BYTES - context_reserve) // max(1, marker_bytes)
    if capacity < 1:
        raise ValueError('The number of samples and covariates exceeds the working-memory budget of one GLM block. '
                         'No samples were subsampled or removed. Use a computer with more memory, or select fewer samples or covariates.')
    effective = min(requested, marker_n, capacity)
    return {'requested_block_size': requested, 'effective_block_size': int(effective),
            'block_work_budget_bytes': BLOCK_WORK_BYTES,
            'context_work_reserve_bytes': int(context_reserve),
            'estimated_block_work_bytes': int(context_reserve + effective * marker_bytes),
            'estimated_bytes_per_genotype_cell': BLOCK_BYTES_PER_CELL,
            'context_cache_budget_bytes': CONTEXT_CACHE_BYTES,
            'budget_scope': 'Estimated scan work arrays plus one SVD context; '
                            'cache accounted separately. Excludes input tables, SQLite, '
                            'memory-mapped file pages and library workspace.'}


class _ContextCache:
    """LRU bounded by retained array/mask bytes as well as small-entry count."""
    def __init__(self, budget_bytes=None):
        self.budget_bytes = CONTEXT_CACHE_BYTES if budget_bytes is None else budget_bytes
        self.entries = OrderedDict()
        self.retained_bytes = self.peak_bytes = 0
        self.hits = self.misses = self.evictions = self.uncached_oversize = 0

    def resolve(self, key, create):
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            return self.entries[key][0]
        self.misses += 1
        context = create()
        # q and residuals are the retained arrays. Include the packed mask and
        # an explicit allowance for entry/scalar bookkeeping in the byte count.
        size = len(key) + 256 + (context[0].nbytes + context[1].nbytes if context is not None else 0)
        if size > self.budget_bytes:
            self.uncached_oversize += 1
            return context
        while self.entries and (self.retained_bytes + size > self.budget_bytes or
                                len(self.entries) >= CONTEXT_CACHE_MAX_ENTRIES):
            _, (_, old_size) = self.entries.popitem(last=False)
            self.retained_bytes -= old_size
            self.evictions += 1
        self.entries[key] = (context, size)
        self.retained_bytes += size
        self.peak_bytes = max(self.peak_bytes, self.retained_bytes)
        return context

    def receipt(self):
        return {'budget_bytes': self.budget_bytes, 'peak_accounted_bytes': self.peak_bytes,
                'retained_accounted_bytes': self.retained_bytes, 'entries': len(self.entries),
                'hits': self.hits, 'misses': self.misses, 'evictions': self.evictions,
                'uncached_oversize': self.uncached_oversize,
                'accounting': 'Retained ndarray.nbytes + packed-mask bytes + 256 bytes per entry; '
                              'oversize contexts are computed without retaining them.'}


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


from .textio import open_text as _text, detect_encoding, is_gzip   # UTF-8, then GB18030 (oryvia_core/textio.py)
from .provenance import provenance_record
from . import mixed
from .resources import peak_memory_bytes, peak_private_bytes
from .result_columns import ResultColumns, TOP_ROWS


def _rows(path):
    path = Path(path)
    if path.suffix.lower() == '.xlsx':
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=False)
        try:
            if len(wb.worksheets) != 1:
                raise ValueError('An XLSX input must contain exactly one worksheet. Save the sheet you need as its own file.')
            for row in wb.worksheets[0].iter_rows():
                if any(c.data_type == 'f' for c in row):
                    raise ValueError('Inputs cannot contain Excel formulas. Paste the cells as values first.')
                values = ['' if c.value is None else str(c.value) for c in row]
                if any(x.strip() for x in values):
                    yield values
        finally:
            wb.close()
    elif path.suffix.lower() == '.xls':
        raise ValueError('Save the .xls workbook as XLSX, CSV or TSV; the old XLS format cannot hold population-scale marker columns.')
    else:
        with _text(path) as f:
            first = next((line for line in f if line.strip()), '')
            delimiter = '\t' if '\t' in first else ','
            f.seek(0)
            for row in csv.reader(f, delimiter=delimiter):
                if row and any(x.strip() for x in row):
                    yield row


SAMPLE_ID_HEADINGS = frozenset(('sample_id', 'sample', 'sampleid', 'sample id',
                                'iid', '#iid', '材料编号', '样本编号'))


def _table_rows(path, role, mapping=None):
    """Stream sample matrices in ID-first order and retain their original column identity."""
    with closing(_rows(path)) as rows:
        if role == 'variant_map':
            yield from rows
            return
        first = next(rows, None)
        if first is None:
            raise ValueError('The ' + role + ' file is empty.')
        names = [str(x).strip() for x in first]
        if len(names) < 2 or any(not n for n in names) or len(names) != len(set(names)):
            raise ValueError(f'The {role} file needs an ID column and data columns; column names must be non-empty and unique.')
        candidates = [i for i,n in enumerate(names) if n.casefold() in SAMPLE_ID_HEADINGS]
        if not candidates:
            candidates = [i for i,n in enumerate(names) if n.casefold() == 'id']
        if names[0] == 'sample_id':
            # Existing ID-first tables may have a genuine numeric feature named Sample or IID.
            index = 0
        elif len(candidates) == 1 and names[0].casefold() not in ('marker_id', 'variant_id', 'hap_id'):
            index = candidates[0]
            if any(n.casefold() in ('fid', '#fid') for n in names):
                raise ValueError(f'The {role} file has a family ID (FID) column. Check which column is the unique sample ID and keep only that one.')
        elif len(candidates) > 1:
            found = ', '.join(names[i] for i in candidates)
            raise ValueError(f'The {role} file has more than one possible sample ID column ({found}). Name the right one sample_id and move it to the first column.')
        else:
            raise ValueError(f'The {role} file needs one row per sample and an ID column named sample_id, Sample, IID, ID, 材料编号 or 样本编号.')
        if mapping is not None:
            mapping['sample_id_column'] = {'name': names[index], 'position': index + 1}
        yield ['sample_id', *names[:index], *names[index+1:]]
        for line, row in enumerate(rows, 2):
            if len(row) != len(names):
                raise ValueError(f'Row {line} of the {role} file has {len(row)} columns; the header has {len(names)}.')
            if index:
                row.insert(0, row.pop(index))
            yield row


def _number(value, label):
    value = str(value).strip()
    if value.lower() in MISSING:
        return np.nan
    try:
        result = float(value)
    except (ValueError, TypeError):
        raise ValueError(f'{label} must be a number; write missing values as NA or leave the cell empty.') from None
    if not math.isfinite(result):
        raise ValueError(f'{label} cannot be infinite.')
    if result == 0 and any(c in '123456789' for c in value.lower().split('e', 1)[0]):
        raise ValueError(f'{label}: the nonzero value {value[:80]} is below the float64 range and cannot be read as zero. Rescale the original units.')
    return result


def _sources(sources):
    result = {}
    for source in sources:
        role = source.get('role')
        if role not in ('genotype', 'phenotype', 'covariates', 'variant_map'):
            raise ValueError('Unsupported file role for this analysis: ' + str(role))
        if role in result:
            raise ValueError('Only one file can have the role ' + role + '.')
        path = Path(source['path'])
        if not path.is_file():
            raise ValueError('The uploaded ' + role + ' file was not found.')
        result[role] = dict(source, path=path)
    if not {'genotype', 'phenotype'}.issubset(result):
        raise ValueError('Provide both a genotype file and a phenotype file.')
    return result


def _config(config):
    c = dict(config or {})
    model = str(c.get('model', 'GLM')).upper()
    if model not in ('GLM', 'MLM'):
        raise ValueError('This engine runs the blocked GLM only, or the mixed linear model (MLM). Choose FarmCPU or the full ORYVIA workflow from their own pages.')
    c['model'] = model
    c.setdefault('mlm_fixed_h', None)   # verification only: fixes the variance ratio instead of estimating it by REML
    if c['mlm_fixed_h'] is not None and (isinstance(c['mlm_fixed_h'], bool) or not isinstance(c['mlm_fixed_h'], (int, float))
                                          or not 0.0 <= c['mlm_fixed_h'] <= 1.0):
        raise ValueError('mlm_fixed_h must be empty or a number from 0 to 1.')
    c.setdefault('encoding', 'dosage')
    c.setdefault('dosage_field', 'GT')
    c.setdefault('ploidy', 2)
    c.setdefault('reference_label', 'no_coordinates')
    c.setdefault('name', 'Population association')
    c.setdefault('maf_min', 0.0)
    c.setdefault('missing_max', 1.0)
    c.setdefault('block_size', 1024)
    c.setdefault('vcf_filter_policy', 'retain_all')
    # Off by default so direct callers keep their earlier results; the two-table plan sets them.
    c.setdefault('sample_missing_max', 1.0)
    c.setdefault('mac_min', 0)
    c.setdefault('fdr_all_traits', False)
    if c['encoding'] not in ('dosage', 'binary') or c['dosage_field'] not in ('GT', 'DS'):
        raise ValueError('encoding must be dosage or binary, and dosage_field must be GT or DS.')
    if isinstance(c['ploidy'], bool) or not isinstance(c['ploidy'], int) or not 1 <= c['ploidy'] <= MAX_PLOIDY:
        raise ValueError(f'ploidy must be a whole number from 1 to {MAX_PLOIDY}. Declare the fixed number of allele copies for this analysis; it is not inferred from the largest observed value.')
    for key, lo, hi in [('maf_min', 0, .5), ('missing_max', 0, 1), ('sample_missing_max', 0, 1), ('mac_min', 0, 1e9)]:
        if isinstance(c[key], bool) or not isinstance(c[key], (int, float)) or not lo <= c[key] <= hi:
            raise ValueError(f'{key} must be between {lo} and {hi:g}.')
    if not isinstance(c['fdr_all_traits'], bool):
        raise ValueError('fdr_all_traits must be true or false.')
    if isinstance(c['block_size'], bool) or not isinstance(c['block_size'], int) or not 64 <= c['block_size'] <= 8192:
        raise ValueError('block_size must be a whole number from 64 to 8192.')
    if c['vcf_filter_policy'] not in ('retain_all', 'pass_only', 'pass_or_unfiltered'):
        raise ValueError('Unknown VCF FILTER policy.')
    c['missing_codes'] = validate_missing_codes(c.get('missing_codes'))   # recorded in config.json with the run
    return c


def _is_vcf(path):
    if str(path).lower().endswith(('.vcf', '.vcf.gz')):
        return True
    if Path(path).suffix.lower() in ('.xlsx', '.xls'):
        return False
    with _text(path) as f:
        return f.readline().startswith('##fileformat=VCF')


def inspect_population(sources, config=None):
    """Read only headers and at most six data rows; never return a full wide grid."""
    sources = _sources(sources)
    c = _config(config)
    files = []
    trait_names = []
    for role, source in sources.items():
        path = source['path']
        item = {'role': role, 'name': source.get('name', path.name), 'bytes': path.stat().st_size}
        if role == 'genotype' and _is_plink_bed(source):
            samples, names = _plink_samples_and_markers(source)
            item.update(format='PLINK .bed (read in place)', sample_n=len(samples), preview_sample_ids=samples[:12],
                        variant_n=len(names), counting='A1 allele copies, read from the .bed file as uploaded', declared_fields=[])
        elif role == 'genotype' and _is_vcf(path):
            with _text(path) as f:
                samples = None
                declared_fields = set()
                for line in f:
                    for field in ('GT', 'DS'):
                        if line.startswith(f'##FORMAT=<ID={field},'):
                            declared_fields.add(field)
                    if line.startswith('#CHROM\t'):
                        samples = _vcf_samples(line)
                        break
                if samples is None:
                    raise ValueError('The VCF has no #CHROM header line.')
                item.update(format='VCF', sample_n=len(samples), preview_sample_ids=samples[:12],
                            variant_n=None, counting='counted while streaming at run time', declared_fields=sorted(declared_fields))
        else:
            with closing(_table_rows(path, role, item)) as iterator:
                try:
                    header = next(iterator)
                except StopIteration:
                    raise ValueError('The ' + role + ' file is empty.') from None
                if role == 'variant_map' and not {'marker_id', 'chromosome', 'position'}.issubset(header):
                    raise ValueError('A marker map needs the columns marker_id, chromosome and position.')
                preview = []
                for _, row in zip(range(6), iterator):
                    if len(row) != len(header):
                        raise ValueError('A data row of the ' + role + ' file has a different number of columns from its header.')
                    preview.append(row[:12])
                item.update(format=path.suffix.lstrip('.').upper(), column_n=len(header),
                            headers=header[:12], preview=preview, preview_limited=True)
                if role == 'genotype':
                    item['variant_n'] = len(header) - 1
                if role == 'phenotype':
                    trait_names = header[1:]
        files.append(item)
    return {'schema': SCHEMA, 'status': 'ready', 'files': files, 'trait_names': trait_names,
            'model': c['model'], 'reference_label': c['reference_label'],
            'encoding': c['encoding'], 'ploidy': c['ploidy'],
            'ploidy_applies': c['encoding'] == 'dosage',
            'requirements': 'Samples are matched by exact sample_id; genotype columns are numeric; a reference genome is not required for the association scan.'}


def recommend_population(sources):
    """Select execution settings from input shape before reading association results."""
    source_by_role = _sources(sources)
    inspection = inspect_population(sources)
    by_role = {item['role']: item for item in inspection['files']}
    genotype = by_role['genotype']
    with closing(_table_rows(source_by_role['phenotype']['path'], 'phenotype')) as rows:
        next(rows)
        sample_n = sum(1 for _ in rows)
    if sample_n < 4:
        raise ValueError(f'The phenotype file has only {sample_n} samples; at least 4 matching samples are needed.')
    matched_upper = min(sample_n, genotype.get('sample_n', sample_n))
    covariate_n = by_role.get('covariates', {}).get('column_n', 1) - 1
    markers = genotype['variant_n']
    # The engine checks the actual per-trait complete cohort again at run time.
    plan = _block_plan(matched_upper, covariate_n + 1, 1024, markers or 1024)
    settings = {'model': 'GLM', 'block_size': max(64, plan['effective_block_size']),
                'maf_min': 0.0, 'missing_max': 1.0}
    traits = inspection['trait_names']
    if len(traits) == 1:
        settings['traits'] = traits
    fields = genotype.get('declared_fields', [])
    if len(fields) == 1:
        settings['dosage_field'] = fields[0]
    return {'settings': settings, 'trait_names': traits, 'vcf_declared_fields': fields,
            'input_shape': {'phenotype_samples': sample_n, 'markers': markers, 'covariates': covariate_n},
            'policy': 'input_shape_and_memory_budget'}


def _small_table(source):
    with closing(_table_rows(source['path'], source['role'])) as iterator:
        header = next(iterator)
        ids, data, seen = [], [], set()
        for line, row in enumerate(iterator, 2):
            if len(row) != len(header):
                raise ValueError(f'Row {line} of the {source["role"]} file has a different number of columns from its header.')
            sid = row[0].strip()
            if not sid or sid in seen:
                raise ValueError(f'Row {line} of the {source["role"]} file has an empty or repeated sample_id.')
            seen.add(sid)
            ids.append(sid)
            data.append([_number(x, f'{source["role"]} row {line}, {header[j]}') for j, x in enumerate(row[1:], 1)])
        if not ids:
            raise ValueError('The ' + source['role'] + ' file has no data rows.')
        return header[1:], ids, np.asarray(data, dtype=float)


def _emit(callback, stage, completed, total, message):
    if callback:
        callback({'stage': stage, 'completed': int(completed), 'total': total, 'message': message})


def _create_db(outdir):
    db = sqlite3.connect(outdir / 'results.sqlite')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=NORMAL')
    db.execute('PRAGMA cache_size=-16384')
    db.execute('CREATE TABLE variants (idx INTEGER PRIMARY KEY, marker_id TEXT UNIQUE NOT NULL, chromosome TEXT, position INTEGER, ref TEXT, alt TEXT, effect_allele TEXT)')
    # Non-counted allele where ref/alt are unknown (nucleotide calls, PLINK A2); kept apart so the
    # variants table keeps its published seven-column layout.
    db.execute('CREATE TABLE variant_alleles (idx INTEGER PRIMARY KEY, other_allele TEXT)')
    return db


VCF_VARIANT_INSERT = 'INSERT INTO variants(idx,marker_id,chromosome,position,ref,alt,effect_allele) VALUES(?,?,?,?,?,?,?)'


class _FloatNeeded(Exception):
    """A value is not a whole call in 0..ploidy, so the genotype store must be float64."""


GENOTYPE_STORE_SCHEMA = 'oryvia.genotype_store.v2'   # part of the cache key: change it when the conversion changes
BED2 = 'bed2'   # 2-bit PLINK-layout store (genotype_store.py): whole calls 0..2 and missing, a quarter byte per cell
STORE_FILES = {BED2: 'genotypes.bed', 'int8': 'genotypes.bin', 'float64': 'genotypes.bin'}


def prepared_genotype_file(outdir):
    """The prepared genotype file of an analysis folder, or None when the folder has none (the scan removed it).

    The store contract: a prepared set is genotypes.bed (whole calls, 2 bits per call, PLINK layout) or genotypes.bin
    (float64, or polyploid int8). Callers ask for the file with this function and never name the store files.
    """
    folder = Path(outdir)
    for name in ('genotypes.bed', 'genotypes.bin'):
        if (folder / name).is_file():
            return folder / name
    return None


def _storage_block(dtype, cache_status):
    """The storage record of a run: logical value type, container, bytes per cell and the missing code."""
    if dtype == BED2:
        container, bytes_per_cell, missing = 'plink_bed_2bit', 0.25, 'two-bit code 01'
    elif dtype == 'int8':
        container, bytes_per_cell, missing = 'int8', 1, 'int8 code -1'
    else:
        container, bytes_per_cell, missing = 'float64', 8, 'NaN'
    return {'dtype': 'int8' if dtype == BED2 else dtype, 'container': container, 'bytes_per_cell': bytes_per_cell,
            'missing': missing, 'schema': GENOTYPE_STORE_SCHEMA, 'cache': cache_status}
INT8_MISSING = -1


def _matrix_header(source):
    with closing(_table_rows(source['path'], 'genotype')) as iterator:
        return next(iterator)


def _write_matrix(source, outdir, header, config, progress, store):
    """Convert the genotype table to outdir/genotypes.bin.

    store 'int8': whole calls 0..P are written as int8 with -1 for missing; the first value that is not a whole call
    raises _FloatNeeded. store 'float64': binary64 values, as before (missing = NaN).
    The validation and its messages are the same for both stores, in the same row order.
    """
    markers = header[1:]
    upper = 1 if config['encoding'] == 'binary' else config['ploidy']
    integer_calls = {str(value): float(value) for value in range(upper + 1)}
    ids, seen = [], set()
    with closing(_table_rows(source['path'], 'genotype')) as iterator, (outdir / 'genotypes.bin').open('wb') as f:
        next(iterator)
        for line, row in enumerate(iterator, 2):
            if len(row) != len(header):
                raise ValueError(f'Genotype row {line} has {len(row)} columns; the header has {len(header)}.')
            sid = row[0].strip()
            if not sid or sid in seen:
                raise ValueError(f'Genotype row {line} has an empty or repeated sample_id.')
            seen.add(sid)
            ids.append(sid)
            values = []
            for marker, cell in zip(markers, row[1:]):
                token = cell.strip()
                call = integer_calls.get(token)
                if call is not None:
                    values.append(call)
                    continue
                if token.lower() in MISSING:
                    values.append(np.nan)
                    continue
                value, reason = _dosage_token(token, upper, hardcalls=config['encoding'] == 'binary')
                if reason:
                    label = f'Genotype row {line}, marker {marker}'
                    if config['encoding'] == 'binary' and _dosage_token(token, 2, hardcalls=True) == (2, None):
                        raise BinaryCallContainsTwo(f'{label} contains 2, but carrier status accepts only 0 and 1. If the values count allele copies, choose allele dosage (0/1/2).')
                    raise ValueError(f'{label}: {token[:80]!r} must be a number within the {config["encoding"]} range 0–{upper} and the float64 range ({reason}).')
                values.append(value)
            values = np.asarray(values, dtype=np.float64)
            if store == 'int8':
                missing = np.isnan(values)
                whole = np.where(missing, 0.0, values)
                if not np.all(whole == np.floor(whole)):
                    raise _FloatNeeded()
                f.write(np.where(missing, INT8_MISSING, whole).astype(np.int8).tobytes())
            else:
                # Keep the validated binary64 value through disk storage and scan (no second rounding).
                f.write(values.tobytes())
            if len(ids) % 20 == 0:
                _emit(progress, 'import', len(ids), None, f'Read {len(ids)} samples and {len(markers)} numeric markers')
    if not ids:
        raise ValueError('The genotype matrix contains no samples.')
    return ids


def _link_or_copy(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _store_key(source, config):
    material = json.dumps({'schema': GENOTYPE_STORE_SCHEMA, 'sha256': _sha(source['path']),
                           'encoding': config['encoding'], 'ploidy': config['ploidy']}, sort_keys=True)
    return hashlib.sha256(material.encode()).hexdigest()[:32]


def _cached_store(cache_dir, key, outdir):
    entry = Path(cache_dir) / key
    meta_path = entry / 'meta.json'
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    name = STORE_FILES[meta['dtype']]
    if not (entry / name).is_file():
        return None
    try:
        os.utime(meta_path)   # the cache keeps the most recently used entries
    except OSError:
        pass
    _link_or_copy(entry / name, Path(outdir) / name)
    return meta['ids'], meta['dtype'], meta['input_qc']


def _store_cached(cache_dir, key, outdir, ids, dtype, input_qc):
    """Publish a converted store under cache_dir/<key>. The entry appears all at once; a concurrent writer loses."""
    entry = Path(cache_dir) / key
    if entry.is_dir():
        return
    staging = Path(cache_dir) / f'{key}.{uuid.uuid4().hex[:8]}.partial'
    staging.mkdir(parents=True)
    try:
        name = STORE_FILES[dtype]
        _link_or_copy(Path(outdir) / name, staging / name)
        (staging / 'meta.json').write_text(json.dumps({'schema': GENOTYPE_STORE_SCHEMA, 'ids': ids, 'dtype': dtype,
                                                       'input_qc': input_qc}, ensure_ascii=False), encoding='utf-8')
        os.replace(staging, entry)
    except OSError:
        shutil.rmtree(staging, ignore_errors=True)
        return
    _trim_import_cache(cache_dir, entry)


def clear_import_cache(cache_dir):
    """Remove every converted genotype store under cache_dir. Returns the bytes removed (approximate)."""
    root, removed = Path(cache_dir), 0
    if root.is_dir():
        for path in root.rglob('*'):
            if path.is_file():
                removed += path.stat().st_size
        shutil.rmtree(root, ignore_errors=True)
    return removed


def import_cache_bytes(cache_dir):
    """Bytes held by the converted-store cache (for the space report)."""
    root = Path(cache_dir)
    return sum(path.stat().st_size for path in root.rglob('*') if path.is_file()) if root.is_dir() else 0


IMPORT_CACHE_MAX_BYTES = 20 * 1024 ** 3   # the cache keeps the most recently used converted stores up to this size


def _entry_bytes(entry):
    return sum(path.stat().st_size for path in entry.rglob('*') if path.is_file())


def _cache_entries(cache_dir):
    root = Path(cache_dir)
    if not root.is_dir():
        return []
    return [path for path in root.iterdir() if path.is_dir() and not path.name.endswith('.partial')]


def _trim_import_cache(cache_dir, keep, cap=None):
    """Keep the cache within its cap. The least recently used entries go first; the entry just published is kept
    unless it alone is larger than the cap, in which case it is removed."""
    cap = IMPORT_CACHE_MAX_BYTES if cap is None else cap
    if _entry_bytes(keep) > cap:
        shutil.rmtree(keep, ignore_errors=True)
        return

    def last_used(entry):
        meta = entry / 'meta.json'
        return (meta if meta.is_file() else entry).stat().st_mtime

    sizes = {entry: _entry_bytes(entry) for entry in _cache_entries(cache_dir)}
    total = sum(sizes.values())
    for victim in sorted((entry for entry in sizes if entry != keep), key=last_used):
        if total <= cap:
            break
        shutil.rmtree(victim, ignore_errors=True)
        total -= sizes[victim]


def import_cache_status(cache_dir):
    """The converted-store cache for the space report: bytes held, entries, and the cap."""
    entries = _cache_entries(cache_dir)
    return {'cap_bytes': IMPORT_CACHE_MAX_BYTES, 'bytes': sum(_entry_bytes(entry) for entry in entries),
            'entries': len(entries)}


def _import_eligible(path):
    """Plain (not gzip) TAB file whose first column is sample_id and that contains no quotation marks."""
    path = Path(path)
    if is_gzip(path) or path.stat().st_size == 0:
        return False
    with path.open('rb') as f:
        first = f.readline()
    if not first.startswith(b'sample_id' + bytes([9])) or b'"' in first:
        return False
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as view:
        return view.find(b'"') < 0


def _data_ranges(path, parts):
    """Byte ranges of the data rows, each starting and ending at a line start (no row is split)."""
    size = Path(path).stat().st_size
    with Path(path).open('rb') as f:
        f.readline()
        header_end = f.tell()
        bounds = [header_end]
        span = size - header_end
        for i in range(1, parts):
            f.seek(header_end + span * i // parts)
            f.readline()
            bounds.append(min(max(f.tell(), bounds[-1]), size))
    bounds.append(size)
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1) if bounds[i + 1] > bounds[i]]


def _fast_row(raw, m, upper):
    """(sample_id, int8 codes) for a line of single-character cells with TAB separators: whole calls, or '.' for a
    missing call (the general parser also takes '.' as missing). None otherwise."""
    k = raw.find(9)
    if k <= 0 or m == 0 or len(raw) - k - 1 != 2 * m - 1:
        return None
    arr = np.frombuffer(raw, dtype=np.uint8, offset=k + 1)
    digits, seps = arr[0::2], arr[1::2]
    if not np.all(seps == 9):
        return None
    dot = digits == 46
    if not np.all(dot | ((digits >= 48) & (digits <= 48 + upper))):
        return None
    sid = raw[:k]
    if not sid or not sid.isascii() or sid.strip() != sid:
        return None
    return sid.decode('ascii'), np.where(dot, INT8_MISSING, digits.astype(np.int16) - 48).astype(np.int8)


# The missing-value spellings the general parser accepts (MISSING above), as bytes, the empty one included. An ASCII letter
# matches either case, as token.lower() does in the general parser.
_MISSING_BYTES = tuple(sorted(s.encode('ascii') for s in MISSING if s.isascii()))


def _token_row(raw, m, upper):
    """(sample_id, int8 codes) for a line of TAB-separated cells, each a whole call, a missing spelling or '.', exactly as
    the general parser reads them. Only cells that are neither a single character nor '.' are compared with the
    spellings, so the work per line is a few passes over its bytes. None when any cell is anything else; the general
    parser then decides the line."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    tabs = np.flatnonzero(arr == 9)
    if m == 0 or len(tabs) != m:
        return None
    sid = raw[:int(tabs[0])]
    if not sid or not sid.isascii() or sid.strip() != sid:
        return None
    last = len(arr) - 1
    starts = tabs + 1
    lengths = np.append(tabs[1:], len(arr)) - starts
    first = arr[np.minimum(starts, last)]
    single = lengths == 1
    digit = single & (first >= 48) & (first <= 48 + upper)
    dot = single & (first == 46)
    codes = np.where(digit, first.astype(np.int16) - 48, INT8_MISSING)
    other = np.flatnonzero(~(digit | dot))
    if other.size:
        cell_starts, cell_lengths = starts[other], lengths[other]
        matched = np.zeros(other.size, dtype=bool)
        for spelling in _MISSING_BYTES:
            hit = cell_lengths == len(spelling)
            for offset, byte in enumerate(spelling):
                if not hit.any():
                    break
                cell = arr[np.minimum(cell_starts + offset, last)]
                hit &= (cell == byte) | (cell == ord(chr(byte).upper()))
            matched |= hit
        if not matched.all():
            return None
    return sid.decode('ascii'), codes.astype(np.int8)


def _slow_row(raw, file_encoding, header_len, markers, upper, binary, config_encoding, integer_calls):
    """General rules for one row, in the serial importer's order. Returns ('ok', sid, codes) or ('event', kind, info)."""
    text = raw.decode(file_encoding)
    if text.endswith('\r'):
        text = text[:-1]
    row = next(csv.reader([text], delimiter='\t'))
    if len(row) != header_len:
        return ('event', 'columns', len(row))
    sid = row[0].strip()
    if not sid:
        return ('event', 'id', None)
    values = []
    for marker, cell in zip(markers, row[1:]):
        token = cell.strip()
        call = integer_calls.get(token)
        if call is not None:
            values.append(call)
            continue
        if token.lower() in MISSING:
            values.append(np.nan)
            continue
        value, reason = _dosage_token(token, upper, hardcalls=binary)
        if reason:
            two = binary and _dosage_token(token, 2, hardcalls=True) == (2, None)
            return ('event', 'cell', (marker, token, reason, two))
        values.append(value)
    values = np.asarray(values, dtype=np.float64)
    missing = np.isnan(values)
    whole = np.where(missing, 0.0, values)
    if not np.all(whole == np.floor(whole)):
        return ('event', 'float', None)
    return ('ok', sid, np.where(missing, INT8_MISSING, whole).astype(np.int8))


def _import_range(job):
    """Worker: parse the rows of one byte range into a part file of int8 codes, stopping at the first event.

    A line takes the first path that applies: single-character whole calls; whole calls and the missing spellings
    (missing cells, see _token_row); otherwise the general parser (_slow_row). The paths give the same codes and events, so the choice
    changes only the time taken. The number of lines on each path is returned with the result.
    """
    path, start, end, file_encoding, markers, upper, binary, config_encoding, part_path = job
    m, header_len = len(markers), len(markers) + 1
    integer_calls = {str(value): float(value) for value in range(upper + 1)}
    ids, event = [], None
    paths = {'single': 0, 'missing': 0, 'general': 0}
    with open(path, 'rb') as source, open(part_path, 'wb') as out:
        source.seek(start)
        remaining = end - start
        while remaining > 0:
            raw = source.readline()
            if not raw:
                break
            remaining -= len(raw)
            raw = raw[:-1] if raw.endswith(b'\n') else raw
            if not raw.strip():
                continue                                   # blank rows are skipped, as the row reader does
            body = raw[:-1] if raw.endswith(b'\r') else raw   # the fast paths see the line without its CR
            fast = _fast_row(body, m, upper)
            if fast is not None:
                paths['single'] += 1
            else:
                fast = _token_row(body, m, upper)
                if fast is not None:
                    paths['missing'] += 1
            if fast is not None:
                result = ('ok', fast[0], fast[1])
            else:
                paths['general'] += 1
                result = _slow_row(raw, file_encoding, header_len, markers, upper, binary, config_encoding, integer_calls)
            if result[0] == 'event':
                event = result[1:]
                break
            ids.append(result[1])
            out.write(result[2].tobytes())
    return {'ids': ids, 'event': event, 'paths': paths}


def _write_matrix_fast(source, outdir, header, config, progress, workers, stats=None):
    """Parse the genotype file in byte ranges (one worker each), then join the parts in file order.

    Returns the sample IDs, or None when a fractional value needs the float64 store. Errors are raised for the first
    problem in file order, with the serial importer's messages and line numbers. If stats is a dict, the number of
    lines per parser path ('single', 'missing', 'general') is added to it.
    """
    markers = header[1:]
    upper = 1 if config['encoding'] == 'binary' else config['ploidy']
    binary = config['encoding'] == 'binary'
    file_encoding = detect_encoding(source['path'])
    ranges = _data_ranges(source['path'], max(1, workers))
    parts = [Path(outdir) / f'_part{i}.bin' for i in range(len(ranges))]
    jobs = [(str(source['path']), s, e, file_encoding, markers, upper, binary, config['encoding'], str(p))
            for (s, e), p in zip(ranges, parts)]
    try:
        if workers > 1 and len(jobs) > 1:
            with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), initializer=_close_standard_input,
                                     mp_context=multiprocessing.get_context('spawn')) as pool:
                results = list(pool.map(_import_range, jobs))
        else:
            results = [_import_range(job) for job in jobs]
        if stats is not None:
            for result in results:
                for name, count in result['paths'].items():
                    stats[name] = stats.get(name, 0) + count
        seen, ids, rows_before = set(), [], 0
        for result in results:
            for j, sid in enumerate(result['ids']):
                if sid in seen:
                    raise ValueError(f'Genotype row {2 + rows_before + j} has an empty or repeated sample_id.')
                seen.add(sid)
            ids.extend(result['ids'])
            if result['event'] is not None:
                kind, info = result['event']
                line = 2 + rows_before + len(result['ids'])
                if kind == 'float':
                    return None
                if kind == 'columns':
                    raise ValueError(f'Row {line} of the genotype file has {info} columns; the header has {len(markers) + 1}.')
                if kind == 'id':
                    raise ValueError(f'Genotype row {line} has an empty or repeated sample_id.')
                marker, token, reason, two = info
                label = f'Genotype row {line}, marker {marker}'
                if two:
                    raise BinaryCallContainsTwo(f'{label} contains 2, but carrier status accepts only 0 and 1. If the values count allele copies, choose allele dosage (0/1/2).')
                raise ValueError(f'{label}: {token[:80]!r} must be a number within the {config["encoding"]} range 0–{upper} and the float64 range ({reason}).')
            rows_before += len(result['ids'])
        if not ids:
            raise ValueError('The genotype matrix contains no samples.')
        with (Path(outdir) / 'genotypes.bin').open('wb') as joined:
            for part in parts:
                with part.open('rb') as piece:
                    shutil.copyfileobj(piece, joined, 1 << 20)
        return ids
    finally:
        for part in parts:
            part.unlink(missing_ok=True)


def _import_matrix(source, outdir, db, config, progress, cache_dir=None, workers=1):
    header = _matrix_header(source)
    markers = header[1:]
    db.executemany('INSERT INTO variants(idx,marker_id) VALUES(?,?)', enumerate(markers))
    db.commit()
    key = _store_key(source, config) if cache_dir is not None else None
    cached = _cached_store(cache_dir, key, outdir) if key else None
    if cached is not None:
        ids, dtype, input_qc = cached
        cache_status = 'hit'
    else:
        ids = _write_matrix_fast(source, outdir, header, config, progress, workers) if _import_eligible(source['path']) else None
        if ids is not None:
            dtype = 'int8'
        else:
            try:
                ids = _write_matrix(source, outdir, header, config, progress, 'int8')
                dtype = 'int8'
            except _FloatNeeded:
                (Path(outdir) / 'genotypes.bin').unlink(missing_ok=True)
                ids = _write_matrix(source, outdir, header, config, progress, 'float64')
                dtype = 'float64'
        if dtype == 'int8' and _upper_ploidy(config) <= 2:
            # Whole calls 0..2 are converted once into the 2-bit PLINK layout; the sample-major int8 staging is removed.
            convert_sample_matrix(outdir / 'genotypes.bin', len(ids), len(markers), outdir / 'genotypes.bed')
            (outdir / 'genotypes.bin').unlink(missing_ok=True)
            dtype = BED2
        cache_status = 'miss' if key else 'off'
        whole = dtype in ('int8', BED2)
        input_qc = {'records_seen': len(markers), 'retained': len(markers), 'excluded': {},
                    'encoding': config['encoding'], 'ploidy': config['ploidy'], 'ploidy_applies': config['encoding'] == 'dosage',
                    'dosage_range': [0, 1 if config['encoding'] == 'binary' else config['ploidy']],
                    'numeric_storage': ('whole calls as 2-bit codes, missing kept (exact); no rounding' if dtype == BED2 else
                                        'whole calls as int8 with -1 for missing (exact); no rounding' if whole else
                                        'binary64; no additional float32 quantization; decimal-to-binary64 rounding is not exact rational arithmetic'),
                    'call_policy': 'Declared numeric dosage/carrier encoding; missing values remain missing; no integer rounding or ploidy inference.'}
        if key:
            _store_cached(cache_dir, key, outdir, ids, dtype, input_qc)
    input_qc = dict(input_qc, storage=_storage_block(dtype, cache_status))
    return ids, len(markers), dtype, ('markers_by_samples' if dtype == BED2 else 'samples_by_markers'), input_qc


def _import_vcf(source, outdir, db, config, progress):
    ids, count, seen_records, pending = None, 0, 0, []
    excluded, invalid, missing = Counter(), 0, 0
    gt_diagnostics = Counter()
    numeric_loss, numeric_examples = Counter(), []
    field = config['dosage_field']
    dtype = np.int8 if field == 'GT' else np.float64
    packed = field == 'GT' and config['ploidy'] <= 2   # whole calls 0..2 go straight into the 2-bit layout, record by record
    with _text(source['path']) as f, (outdir / ('genotypes.bed' if packed else 'genotypes.bin')).open('wb') as raw:
        if packed:
            raw.write(BED_MAGIC)
        for line_number, line in enumerate(f, 1):
            if line.startswith('##') or not line.strip():
                continue
            if line.startswith('#CHROM\t'):
                ids = _vcf_samples(line, ids)
                continue
            if line.startswith('#'):
                continue
            if ids is None:
                raise ValueError('The VCF has no #CHROM header line.')
            cells = line.rstrip('\r\n').split('\t')
            if len(cells) != len(ids) + 9:
                raise ValueError(f'VCF line {line_number} has a different number of sample columns from the header.')
            seen_records += 1
            chrom, position, ident, ref, alt = cells[:5]
            try:
                position = int(position)
                if position < 1:
                    raise ValueError()
            except ValueError:
                raise ValueError(f'VCF line {line_number}: POS must be a positive whole number.') from None
            if not ref or not alt or any(x not in 'ACGTNacgtn' for x in ref + alt):
                excluded['non_biallelic_sequence_variant'] += 1
                continue
            policy = config['vcf_filter_policy']
            if not (policy == 'retain_all' or cells[6] == 'PASS' or policy == 'pass_or_unfiltered' and cells[6] == '.'):
                excluded['source_filter_policy'] += 1
                continue
            keys = cells[8].split(':')
            if len(set(keys)) != len(keys):
                raise ValueError(f'VCF line {line_number}: a FORMAT field name is repeated.')
            if field not in keys:
                excluded['missing_' + field] += 1
                continue
            field_index = keys.index(field)
            ident = ident if ident != '.' else f'{chrom}:{position}:{ref}:{alt}'
            if not ident:
                raise ValueError(f'VCF line {line_number}: the ID is empty; use a period for a missing ID.')
            values = cells[9:]
            if keys != [field]:
                if field_index == 0:
                    values = [x.partition(':')[0] for x in values]
                else:
                    # Do not materialise every AD/PL likelihood component when
                    # only one dosage field is needed from a wide FORMAT cell.
                    fields = (x.split(':', field_index + 1) for x in values)
                    values = [parts[field_index] if len(parts) > field_index else '.' for parts in fields]
            if field == 'GT':
                calls = []
                for value in values:
                    dosage, reason = _gt_dosage(value, config['ploidy'])
                    calls.append(dosage)
                    if reason:
                        gt_diagnostics[reason] += 1
                        missing += 1
                        invalid += int(reason not in ('missing', 'partial_missing'))
                data = np.asarray(calls, dtype=dtype)
            else:
                calls = []
                for sample_index, x in enumerate(values):
                    if x.strip().lower() in MISSING:
                        calls.append(np.nan)
                        missing += 1
                        continue
                    value, reason = _dosage_token(x, config['ploidy'])
                    if reason == 'binary64_underflow':
                        numeric_loss[reason] += 1
                        if len(numeric_examples) < 20:
                            numeric_examples.append({'line': line_number, 'marker_id': ident,
                                'sample_id': ids[sample_index], 'field': 'DS', 'raw_value': x[:160],
                                'raw_value_truncated': len(x) > 160, 'reason': reason})
                    if reason:
                        invalid += 1
                        missing += 1
                        value = np.nan
                    calls.append(value)
                data = np.asarray(calls, dtype=dtype)
            raw.write(pack_records(data.reshape(1, -1)).tobytes() if packed else data.tobytes())
            pending.append((count, ident, chrom, position, ref, alt, alt))
            count += 1
            if len(pending) >= 4096:
                try:
                    db.executemany(VCF_VARIANT_INSERT, pending)
                except sqlite3.IntegrityError:
                    raise ValueError('Marker IDs in the VCF are not unique. Give every record its own ID.') from None
                db.commit()
                pending.clear()
                _emit(progress, 'import', seen_records, None, f'Read {seen_records:,} VCF records and kept {count:,} markers')
        try:
            db.executemany(VCF_VARIANT_INSERT, pending)
        except sqlite3.IntegrityError:
            raise ValueError('Marker IDs in the VCF are not unique. Give every record its own ID.') from None
        db.commit()
    if ids is None or count == 0:
        raise ValueError('The VCF has no usable biallelic markers.')
    return ids, count, (BED2 if packed else np.dtype(dtype).name), 'markers_by_samples', {
        'records_seen': seen_records, 'retained': count, 'excluded': dict(excluded),
        'missing_calls': missing, 'invalid_calls_treated_missing': invalid,
        'nonrepresentable_ds_calls': dict(numeric_loss),
        'nonrepresentable_ds_examples': numeric_examples,
        'nonrepresentable_ds_examples_limit': 20,
        'ploidy': config['ploidy'], 'ploidy_applies': True,
        'numeric_storage': ('exact integer ALT copy counts as 2-bit codes; missing kept' if packed else
                            'exact integer ALT copy counts in int8; -1 is missing' if field == 'GT' else
                            'binary64; no additional float32 quantization; decimal-to-binary64 rounding is not exact rational arithmetic'),
        'dosage_range': [0, config['ploidy']], 'gt_call_diagnostics': dict(gt_diagnostics),
        'filter_policy': config['vcf_filter_policy'], 'dosage_field': field,
        'effect_allele': 'ALT', 'phase_used': False,
        'call_policy': 'GT must contain exactly the declared ploidy of 0/1 allele tokens; partial, invalid or mismatched-ploidy GT calls are entirely missing. DS must be a finite expected ALT count in [0,ploidy]. No fallback from DS to GT, no integer rounding, no DP/GQ threshold. Nonzero DS underflow is counted separately, never changed to a valid zero.'}


def _is_plink_bed(source):
    return source.get('format') == 'plink_bed' or Path(source['path']).suffix.lower() == '.bed'


def _plink_samples_and_markers(source):
    """Sample IDs (.fam, second column) and variant IDs (.bim) of a PLINK .bed that is read in place."""
    if not source.get('bim') or not source.get('fam'):
        raise ValueError('A PLINK .bed needs its .bim and .fam files.')
    bim, fam = Path(source['bim']), Path(source['fam'])
    samples = [row[1] for row in iter_rows(fam)]
    names = _plink_marker_ids(list(iter_rows(bim)), bim.name, 0, 1, 3, (4, 5))
    return samples, names


def _import_plink(source, outdir, db, config, progress):
    """A PLINK .bed read in place: the uploaded file is the store, with no copy and no text table.

    .fam gives the samples and .bim the variants; the 2-bit codes decode to copies of A1 (genotype_store.py). A whole
    call the declared encoding cannot hold is refused here, as the matrix importer refuses it.
    """
    samples, names = _plink_samples_and_markers(source)
    bed = Path(source['path'])
    n, m = len(samples), len(names)
    if n == 0 or m == 0:
        raise ValueError('The PLINK files hold no samples or no variants.')
    check_file(bed, n, m)
    seen = set()
    for line, sid in enumerate(samples, 2):
        if not sid or sid in seen:
            raise ValueError(f'Sample row {line} of the .fam file has an empty or repeated sample ID.')
        seen.add(sid)
    upper = _upper_ploidy(config)
    if upper < 2:
        store, everyone = BedStore(bed, n, m), np.arange(n)
        for start in range(0, m, 2048):
            end = min(start + 2048, m)
            hits = np.flatnonzero(np.any(store.dosage_block(everyone, start, end) == 2.0, axis=0))
            if hits.size:
                marker = names[start + int(hits[0])]
                if config['encoding'] == 'binary':
                    raise BinaryCallContainsTwo(f'Marker {marker} contains 2, but carrier status accepts only 0 and 1. If the values count allele copies, choose allele dosage (0/1/2).')
                raise ValueError(f'Marker {marker} has two copies of A1 in some samples, outside the dosage range 0–{upper}.')
    db.executemany('INSERT INTO variants(idx,marker_id) VALUES(?,?)', enumerate(names))
    db.commit()
    input_qc = {'records_seen': m, 'retained': m, 'excluded': {},
                'encoding': config['encoding'], 'ploidy': config['ploidy'], 'ploidy_applies': config['encoding'] == 'dosage',
                'dosage_range': [0, upper],
                'numeric_storage': 'whole calls as 2-bit codes, read in place from the PLINK .bed (exact; missing kept)',
                'call_policy': 'Declared numeric dosage/carrier encoding; missing values remain missing; no integer rounding or ploidy inference.',
                'storage': _storage_block(BED2, 'off')}
    return samples, m, BED2, 'markers_by_samples', input_qc


def _variant_map(source, db, *, matrix_counts_alt=False):
    """Join physical alleles and the actual counted allele by marker ID.

    A row may leave both chromosome and position empty when only the counted allele is
    known (for example nucleotide calls in a table without coordinates). Without ref/alt,
    effect_allele and other_allele are taken as stated (the genotype file decided them).
    """
    with closing(_rows(source['path'])) as iterator:
        header = next(iterator)
        if not {'marker_id', 'chromosome', 'position'}.issubset(header):
            raise ValueError('A marker map needs the columns marker_id, chromosome and position.')
        if len(set(header)) != len(header) or ('ref' in header) != ('alt' in header):
            raise ValueError('Variant map requires unique columns and paired ref/alt allele fields.')
        db.execute('CREATE TEMP TABLE supplied_map(marker_id TEXT PRIMARY KEY, chromosome TEXT, position INTEGER, ref TEXT, alt TEXT, effect_allele TEXT, other_allele TEXT)')
        for row in iterator:
            if len(row) != len(header):
                raise ValueError('A row of the marker map has a different number of columns from its header.')
            r = dict(zip(header, (cell.strip() for cell in row)))
            marker = r['marker_id']
            try:
                if not marker:
                    raise ValueError()
                if r['position'] == '' and r['chromosome'] == '':
                    pos, chromosome = None, None      # counted allele only; coordinates unknown
                else:
                    pos, chromosome = int(r['position']), r['chromosome']
                    if pos < 1 or not chromosome:
                        raise ValueError()
                ref, alt, effect, other = (r.get(key) or None for key in ('ref', 'alt', 'effect_allele', 'other_allele'))
                if (ref is None) != (alt is None) or (alt and (ref.upper() == alt.upper() or ',' in alt)):
                    raise ValueError()
                if effect is not None and ref is not None:
                    lookup = {a.upper(): a for a in (ref, alt) if a}
                    if effect.upper() not in lookup or (other is not None and other.upper() not in lookup):
                        raise ValueError()
                    effect = lookup[effect.upper()]
                    other = alt if effect == ref else ref
                elif effect is not None:
                    if other is not None and other.upper() == effect.upper():
                        raise ValueError()
                elif matrix_counts_alt and 'effect_allele' not in header:
                    effect = alt
                if effect is None:
                    other = None
                db.execute('INSERT INTO supplied_map VALUES(?,?,?,?,?,?,?)', (marker, chromosome, pos, ref, alt, effect, other))
            except (ValueError, sqlite3.IntegrityError):
                raise ValueError(f'Invalid variant map for {marker!r}: require a unique ID, a positive coordinate (or none at all), and consistent ref, alt, effect_allele and other_allele.') from None
        unknown = db.execute('SELECT COUNT(*) FROM supplied_map s LEFT JOIN variants v USING(marker_id) WHERE v.idx IS NULL').fetchone()[0]
        if unknown:
            raise ValueError(f'{unknown} marker IDs in the marker map are not in the genotype file.')
        mismatch = db.execute("""SELECT v.marker_id FROM variants v JOIN supplied_map s USING(marker_id)
            WHERE v.position IS NOT NULL AND (v.position!=s.position OR v.chromosome!=s.chromosome
            OR (s.ref IS NOT NULL AND (upper(v.ref)!=upper(s.ref) OR upper(v.alt)!=upper(s.alt)))
            OR (s.effect_allele IS NOT NULL AND upper(v.effect_allele)!=upper(s.effect_allele))) LIMIT 1""").fetchone()
        if mismatch:
            raise ValueError('Supplied variant coordinates or counted allele conflict with VCF: ' + mismatch[0])
        db.execute('CREATE TABLE IF NOT EXISTS variant_alleles (idx INTEGER PRIMARY KEY, other_allele TEXT)')
        db.execute("""INSERT OR REPLACE INTO variant_alleles(idx, other_allele)
            SELECT v.idx, s.other_allele FROM variants v JOIN supplied_map s USING(marker_id)
            WHERE v.effect_allele IS NULL AND s.other_allele IS NOT NULL""")
        db.execute("""UPDATE variants AS v SET chromosome=coalesce(s.chromosome,v.chromosome), position=coalesce(s.position,v.position),
            ref=coalesce(v.ref,s.ref), alt=coalesce(v.alt,s.alt), effect_allele=coalesce(v.effect_allele,s.effect_allele)
            FROM supplied_map AS s WHERE v.marker_id=s.marker_id""")
        db.commit()


def _allele_select(db):
    # Before effect_allele became a separate field, saved VCF and standalone
    # ALT-counted tables stored the counted allele in alt. Other maps had NULL.
    # variant_alleles (added later) holds the non-counted allele when ref/alt are unknown.
    columns = {row[1] for row in db.execute('PRAGMA table_info(variants)')}
    effect = 'v.effect_allele' if 'effect_allele' in columns else 'v.alt'
    derived = f'CASE WHEN {effect}=v.ref THEN v.alt WHEN {effect}=v.alt THEN v.ref END'
    side = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='variant_alleles'").fetchone()
    other = (f'coalesce({derived}, (SELECT o.other_allele FROM variant_alleles o WHERE o.idx=v.idx))'
             if side and 'idx' in columns else derived)
    return f'{effect} AS effect_allele, {other} AS other_allele, v.ref AS ref, v.alt AS alt'


def _association_extra(db):
    """Select list for columns that saved result databases from earlier versions may lack."""
    columns = {row[1] for row in db.execute('PRAGMA table_info(association)')}
    return ''.join(f', a.{c}' if c in columns else f', NULL AS {c}' for c in LATER_ASSOCIATION_COLUMNS)


def _center_scaled(values):
    """Center columns in bounded coordinates, retaining their physical scales.

    Subtract a represented observation before scaling where possible, so a
    large common baseline does not erase small represented differences.
    Opposite extreme values use a bounded fallback before subtraction.
    """
    values = np.asarray(values, dtype=float)
    with np.errstate(over='ignore', invalid='ignore'):
        delta = values-values[0]
    overflow = ~np.isfinite(delta).all(axis=0)
    scales = np.max(np.abs(np.where(np.isfinite(delta), delta, 0.)), axis=0)
    if np.any(overflow):
        wide_scale = np.max(np.abs(values[:, overflow]), axis=0)
        wide = values[:, overflow]/wide_scale
        delta[:, overflow] = wide-wide[0]
        scales[overflow] = wide_scale
    scales[scales == 0.] = 1.
    work = delta.copy()
    normal = ~overflow
    work[:, normal] /= scales[normal]
    work -= work.mean(axis=0)
    return work, scales


def _column_norm(values):
    scale = np.max(np.abs(values), axis=0)
    return scale*np.sqrt(np.sum(np.divide(values, scale, out=np.zeros_like(values), where=scale>0.)**2, axis=0))


def _physical_effect(values, response_scale, marker_scales):
    """Rescale without an intermediate overflowing or underflowing ratio."""
    mantissa, exponent = np.frexp(values)
    response_mantissa, response_exponent = math.frexp(response_scale)
    marker_mantissa, marker_exponent = np.frexp(marker_scales)
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        return np.ldexp(mantissa*response_mantissa/marker_mantissa,
                        exponent+response_exponent-marker_exponent)


def _design(covariates):
    if covariates.shape[1]:
        centered, _ = _center_scaled(covariates)
        norms = _column_norm(centered)
        keep = norms > 0.
        covariates = centered[:, keep]/norms[keep]
    else:
        keep = np.zeros(0, dtype=bool)
    return np.column_stack([np.ones(len(covariates)), covariates]), keep


def _context(design, y, mask):
    d = design[mask]
    yy = y[mask]
    if len(yy) <= d.shape[1] + 1:
        return None
    u, s, _ = np.linalg.svd(d, full_matrices=False)
    rank = int(np.sum(s > s[0] * max(d.shape) * np.finfo(float).eps * 10))
    if rank != d.shape[1]:
        return None
    q = u[:, :rank]
    # The intercept is in the design; centring first avoids cancellation when
    # phenotypes have a large physical baseline but modest between-sample spread.
    yy, physical_scale = _center_scaled(yy[:, None])
    yy = yy[:, 0]
    yr = yy - q @ (q.T @ yy)
    yr -= q @ (q.T @ yr)
    residual_norm = float(_column_norm(yr[:, None])[0])
    response_norm = float(_column_norm(yy[:, None])[0])
    tolerance = np.finfo(float).eps*max(d.shape)*10
    if not np.isfinite(residual_norm) or residual_norm <= tolerance*response_norm:
        return None
    rss = residual_norm*residual_norm
    return q, yr, rss, len(yy) - rank - 1, float(physical_scale[0])


def _t_sf(t, df):
    """Student t survival function. scipy is imported at the first scan, not when the engine starts: the first page
    does not need it (scipy.stats alone is about a second of the engine's start)."""
    from scipy import stats
    return stats.t.sf(t, df)


def _scan_block(g, design, y, config, cache, trait_issue=None):
    """Return one bounded block; missing genotype patterns share QR/SVD contexts."""
    finite = np.isfinite(g)
    n = finite.sum(axis=0)
    missing = 1 - n / len(g) if len(g) else np.full(g.shape[1], np.nan)
    upper = 1 if config['encoding'] == 'binary' else config['ploidy']
    counted = np.nansum(g, axis=0)
    frequencies = np.divide(counted, upper * n, out=np.full(g.shape[1], np.nan), where=n > 0)
    maf = np.minimum(frequencies, 1 - frequencies)
    # Minor allele count among the samples used (binary coding: the smaller carrier group).
    mac = np.where(n > 0, np.minimum(counted, upper * n - counted), np.nan)
    result = {'n': n, 'maf': maf, 'missing_rate': missing, 'mac': mac,
              'beta': np.full(g.shape[1], np.nan), 'se': np.full(g.shape[1], np.nan),
              't': np.full(g.shape[1], np.nan), 'p_value': np.full(g.shape[1], np.nan),
              'status': np.full(g.shape[1], 'not_estimable', dtype=object)}
    if trait_issue:
        result['status'][:] = 'trait_not_estimable'
        return result
    # The small allowance keeps decimal dosages that sum to the floor (e.g. 9.999999999) eligible.
    eligible = ((missing <= config['missing_max']) & (maf >= config['maf_min']) &
                (mac >= config.get('mac_min', 0) - 1e-9 * upper * np.maximum(n, 1)))
    result['status'][~eligible] = 'qc_excluded'
    groups = {}
    packed = np.packbits(finite, axis=0)
    for j in np.flatnonzero(eligible):
        groups.setdefault(packed[:, j].tobytes(), []).append(j)
    for key, columns in groups.items():
        mask = finite[:, columns[0]]
        context = cache.resolve(key, lambda: _context(design, y, mask))
        if context is None:
            continue
        q, yr, rss0, df, response_scale = context
        x, marker_scales = _center_scaled(g[np.ix_(mask, columns)])
        xr = x - q @ (q.T @ x)
        xr -= q @ (q.T @ xr)
        xx = np.sum(xr * xr, axis=0)
        raw_norm = _column_norm(x)
        tolerance = np.finfo(float).eps*max(len(x), q.shape[1]+1)*10
        valid = np.sqrt(xx) > raw_norm*tolerance
        xy = yr @ xr
        beta_scaled = np.divide(xy, xx, out=np.zeros(len(columns)), where=valid)
        # Direct residuals retain small, resolvable noise when R2 is near one;
        # subtracting RSS0 - xy*beta loses that information by cancellation.
        residual = yr[:, None]-xr*beta_scaled
        residual_norm = _column_norm(residual)
        valid &= residual_norm > tolerance*(math.sqrt(rss0)+np.abs(beta_scaled)*np.sqrt(xx))
        se_scaled = np.divide(residual_norm, np.sqrt(df*xx), out=np.full(len(columns), np.nan), where=valid)
        beta = _physical_effect(beta_scaled, response_scale, marker_scales)
        se = _physical_effect(se_scaled, response_scale, marker_scales)
        valid &= np.isfinite(beta) & np.isfinite(se) & (se > 0.)
        t = np.divide(beta_scaled, se_scaled, out=np.full(len(columns), np.nan), where=valid)
        p = 2 * _t_sf(np.abs(t), df)
        for name, values in [('beta', beta), ('se', se), ('t', t), ('p_value', p)]:
            result[name][columns] = np.where(valid, values, np.nan)
        result['status'][np.asarray(columns)[valid]] = 'tested'
    return result


def _sample_missingness(mm, dtype, orientation, matched, ids, marker_n, config, outdir):
    """Remove samples whose genotype missing rate exceeds sample_missing_max.

    Following the order of Marees et al. (2018), markers missing in more than missing_max of
    the matched samples are set aside first; each sample's missing rate is then counted over
    the remaining markers. Writes excluded_samples.tsv when the filter is active.
    """
    limit = config['sample_missing_max']
    record = {'applied': limit < 1, 'sample_missing_max': limit, 'excluded_n': 0, 'excluded_indices': [],
              'markers_considered': None, 'file': None,
              'definition': 'missing genotype calls of a sample / markers whose missing rate among matched samples is at most missing_max'}
    if limit >= 1 or not matched:
        return record
    rows = np.asarray(matched)
    missing = np.zeros(len(rows))
    considered = 0
    step = max(1, min(4096, (64 * 1024 ** 2) // max(1, 8 * len(rows))))
    for start in range(0, marker_n, step):
        end = min(start + step, marker_n)
        block = _read_block(mm, orientation, dtype, rows, start, end)
        absent = np.isnan(block)
        keep = absent.mean(axis=0) <= config['missing_max']
        considered += int(keep.sum())
        missing += absent[:, keep].sum(axis=1)
    rate = missing / considered if considered else np.zeros(len(rows))
    drop = rate > limit
    record.update(markers_considered=considered, excluded_n=int(drop.sum()),
                  excluded_indices=[int(i) for i in rows[drop]], file='excluded_samples.tsv')
    with (Path(outdir) / 'excluded_samples.tsv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(['sample_id', 'missing_rate', 'markers_considered', 'reason'])
        writer.writerows((ids[i], f'{r:.6g}', considered, f'missing rate above {limit:g}')
                         for i, r, d in zip(rows, rate, drop) if d)
    return record


def _multiple_testing_record(family_sizes, all_traits_family):
    """Families of the reported q-values, with their sizes (Benjamini and Hochberg 1995)."""
    total = sum(family_sizes.values())
    return {'primary_column': 'q_value',
            'per_trait': {'method': 'Benjamini–Hochberg procedure (BH)', 'column': 'q_value',
                          'family': 'all markers of one phenotype that passed marker QC and gave a P value',
                          'family_size': family_sizes,
                          'bonferroni_threshold_0_05': {t: (0.05 / n if n else None) for t, n in family_sizes.items()}},
            'all_traits': {'computed': all_traits_family is not None, 'method': 'Benjamini–Hochberg procedure (BH)', 'column': 'q_value_all_traits',
                           'family': 'every phenotype x marker test with a P value in this analysis, as one family',
                           'family_size': all_traits_family if all_traits_family is not None else total,
                           'traits': len(family_sizes),
                           'bonferroni_threshold_0_05': 0.05 / total if total else None},
            'note': 'Per-phenotype q-values control the false discovery rate within each phenotype only; '
                    'q_value_all_traits (when computed) controls it across all phenotypes reported together.'}


def _structure_record(provenance, cov_names, kinship=False):
    provenance = provenance or {}
    pcs = list(provenance.get('principal_component_names') or [])
    return {'principal_components_added': int(provenance.get('principal_components') or 0),
            'principal_component_names': pcs,
            'principal_component_method': provenance.get('principal_component_method'),
            'user_covariates': [c for c in cov_names if c not in pcs],
            'kinship_or_mixed_model': bool(kinship)}


def _scope_text(provenance, cov_names, kinship=False, kinship_receipt=None):
    record = _structure_record(provenance, cov_names, kinship)
    k, user = record['principal_components_added'], record['user_covariates']
    if k:
        adjusted = (f'Population structure is adjusted by {k} genotype principal component(s) '
                    f'({", ".join(record["principal_component_names"])}) computed from the genotype file'
                    + (f' and by the supplied covariates ({", ".join(user)})' if user else '') + '.')
    elif user:
        adjusted = f'Population structure is adjusted only by the supplied covariates ({", ".join(user)}); no principal components were added.'
    else:
        adjusted = 'No covariates: population structure is not adjusted.'
    if kinship:
        markers = (kinship_receipt or {}).get('markers_used')
        return (f'Quantitative mixed linear model (MLM): kinship K0 (VanRaden 2008) from {markers} markers; variance ratio by REML '
                f'under the null, fixed per phenotype. {adjusted} No leave-one-chromosome-out correction; no causal interpretation.')
    return f'Quantitative GLM. {adjusted} No kinship matrix or mixed linear model (MLM); no causal interpretation.'

def _mlm_trait_record(mlm_state, base, trait_issue, mlm_issue, config):
    """Per-phenotype record of the mixed model; None for GLM."""
    if config['model'] != 'MLM':
        return None
    if mlm_state is None:
        return {'h': None, 'not_estimable': trait_issue, 'detail': mlm_issue}
    estimate = mlm_state['estimate']
    return {'h': estimate['h'], 'h_method': estimate['method'], 'h_on_boundary': estimate.get('boundary'),
            'reml_restricted_loglik': estimate.get('loglik'), 'kinship_samples': int(base.sum()),
            'missing_genotype_cells_filled': mlm_state['filled'],
            'markers_with_filled_cells': mlm_state['markers_with_filled'],
            'fill_rule': 'missing cell = marker mean over the phenotype cohort; the number of cells is recorded here'}


def _mlm_method_record(config, kinship_receipt):
    """Method block of analysis.json for the mixed model; None for GLM."""
    if config['model'] != 'MLM':
        return None
    return {'kinship': kinship_receipt,
            'kinship_definition': 'VanRaden 2008 method 1, normalised to mean diagonal 1 (K0 = K / (tr K / n))',
            'variance_ratio': 'REML under the null, estimated once per phenotype and fixed for all markers (EMMAX, P3D)',
            'missing_genotypes': 'marker mean over the phenotype cohort; cells filled are counted per phenotype',
            'loco': False,
            'loco_note': ('whole-genome kinship: markers on the tested chromosome are included in K0; '
                          'no leave-one-chromosome-out correction'),
            'mlm_fixed_h': config.get('mlm_fixed_h'),
            'references': [mixed.REFERENCES[k] for k in ('vanraden2008', 'kang2010', 'zhang2010')]}


def _finite(value):
    value = float(value)
    return value if math.isfinite(value) else None


def association_estimability(tested_n, rows_n):
    """Describe how many requested marker–trait contrasts yielded estimates."""
    if type(tested_n) is not int or type(rows_n) is not int or not 0 <= tested_n <= rows_n or rows_n == 0:
        return None
    if not tested_n:
        return 'not_estimable'
    return 'fully_estimable' if tested_n == rows_n else 'partially_estimable'


TSV_BLOCK_ROWS = 65536   # markers per block when association.tsv is streamed from the columns


def _write_association_tsv(path, db, cols):
    """association.tsv, streamed from the columns. Traits in run order, markers in order: the row order of the earlier join."""
    allele = _allele_select(db)
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, delimiter='\t')
        writer.writerow(RESULT_COLUMNS)
        for k, trait in enumerate(cols.traits):
            for start in range(0, cols.markers, TSV_BLOCK_ROWS):
                end = min(start + TSV_BLOCK_ROWS, cols.markers)
                # The earlier join wrote only markers with variant metadata, in marker order.
                variants = db.execute(
                    f'SELECT v.idx, v.marker_id, v.chromosome, v.position, {allele} FROM variants v '
                    'WHERE v.idx>=? AND v.idx<? ORDER BY v.idx', (start, end)).fetchall()
                if not variants:
                    continue
                values = cols.values_at(k, np.array([row[0] for row in variants], dtype=np.int64))
                marker_ids, chromosomes, positions, effects, others, refs, alts = (
                    list(column) for column in zip(*[row[1:] for row in variants]))
                count = len(variants)
                writer.writerows(zip(itertools.repeat(trait, count), marker_ids, chromosomes, positions,
                                     values['n'], values['beta'], values['se'], values['t'], values['p_value'],
                                     values['q_value'], values['status'], values['maf'], values['missing_rate'],
                                     effects, others, refs, alts, values['mac'], values['q_value_all_traits']))


def _columns_window(cols, considered, offset, limit):
    """(trait position, marker position) of the rows offset .. offset+limit-1 in reading order: tested rows by
    (p_value, marker_index, trait), then untested rows by (marker_index, trait). The same order as the SQL pages."""
    tested_k, tested_m, tested_p, untested_k, untested_m = [], [], [], [], []
    for k in considered:
        tested, untested = cols.order(k)
        tested_k.append(np.full(tested.size, k, dtype=np.int64))
        tested_m.append(tested.astype(np.int64))
        tested_p.append(np.asarray(cols.column('p_value', k))[tested])
        untested_k.append(np.full(untested.size, k, dtype=np.int64))
        untested_m.append(untested.astype(np.int64))

    def joined(parts, dtype):
        return np.concatenate(parts) if parts else np.empty(0, dtype=dtype)
    tk, tm, tp = joined(tested_k, np.int64), joined(tested_m, np.int64), joined(tested_p, np.float64)
    uk, um = joined(untested_k, np.int64), joined(untested_m, np.int64)
    order = np.lexsort((tk, tm, tp))
    tk, tm = tk[order], tm[order]
    order = np.lexsort((uk, um))
    uk, um = uk[order], um[order]
    tested_total = int(tm.size)
    window = []
    if offset < tested_total:
        count = min(limit, tested_total - offset)
        window.extend(zip(tk[offset:offset + count].tolist(), tm[offset:offset + count].tolist()))
    if len(window) < limit:
        start = max(0, offset - tested_total)
        need = limit - len(window)
        window.extend(zip(uk[start:start + need].tolist(), um[start:start + need].tolist()))
    return window


def _rows_from_window(db, cols, window, allele):
    if not window:
        return []
    ids = sorted({m for _, m in window})
    variants = {row['idx']: row for row in db.execute(
        f'SELECT v.idx, v.marker_id, v.chromosome, v.position, {allele} FROM variants v WHERE v.idx IN ({",".join("?" * len(ids))})',
        ids)}
    rows = []
    for k, m in window:
        if m not in variants:
            continue
        v = variants[m]
        values = cols.values_at(k, np.array([m]))
        rows.append({'trait': cols.traits[k], 'marker_id': v['marker_id'], 'chromosome': v['chromosome'],
                     'position': v['position'], 'n': values['n'][0], 'beta': values['beta'][0], 'se': values['se'][0],
                     't': values['t'][0], 'p_value': values['p_value'][0], 'q_value': values['q_value'][0],
                     'status': values['status'][0], 'maf': values['maf'][0], 'missing_rate': values['missing_rate'][0],
                     'effect_allele': v['effect_allele'], 'other_allele': v['other_allele'], 'ref': v['ref'],
                     'alt': v['alt'], 'mac': values['mac'][0], 'q_value_all_traits': values['q_value_all_traits'][0]})
    return rows


def _read_columns_page(outdir, offset, limit, trait):
    cols = ResultColumns.open(outdir)
    if cols.tested is None:
        raise ValueError('These results are not complete.')
    names = cols.traits
    considered = list(range(len(names))) if trait is None else ([names.index(trait)] if trait in names else [])
    total = len(considered) * cols.markers
    tested = sum(cols.tested[k] for k in considered)
    with closing(sqlite3.connect(Path(outdir) / 'results.sqlite')) as db:
        db.row_factory = sqlite3.Row
        allele = _allele_select(db)
        if offset + limit <= TOP_ROWS:
            # The first TOP_ROWS rows of the reading order are inside association_top (the first rows of every trait).
            where = ' WHERE t.trait=?' if trait is not None else ''
            params = [trait] if trait is not None else []
            sql = ('SELECT t.trait, v.marker_id, v.chromosome, v.position, t.n, t.beta, t.se, t.t, t.p_value, t.q_value, '
                   't.status, t.maf, t.missing_rate, ' + allele + ', t.mac, t.q_value_all_traits '
                   'FROM association_top t JOIN variants v ON v.idx=t.marker_index' + where +
                   ' ORDER BY t.is_null, t.p_value, t.marker_index, t.trait_rank LIMIT ? OFFSET ?')
            rows = [dict(r) for r in db.execute(sql, params + [int(limit), int(offset)])]
        else:
            rows = _rows_from_window(db, cols, _columns_window(cols, considered, int(offset), int(limit)), allele)
        has_coordinates = bool(db.execute('SELECT EXISTS(SELECT 1 FROM variants WHERE chromosome IS NOT NULL AND position IS NOT NULL)').fetchone()[0])
    return {'rows': rows, 'total': total, 'tested_n': tested, 'has_coordinates': has_coordinates,
            'scientific_status': association_estimability(tested, total), 'offset': int(offset), 'limit': int(limit)}


def read_population_results(outdir, offset=0, limit=100, trait=None):
    if isinstance(offset, bool) or int(offset) != offset or offset < 0:
        raise ValueError('offset must be a non-negative whole number.')
    if isinstance(limit, bool) or int(limit) != limit or not 1 <= limit <= 200:
        raise ValueError('limit must be a whole number from 1 to 200.')
    if (Path(outdir) / 'columns' / 'meta.json').is_file():
        return _read_columns_page(outdir, offset, limit, trait)
    return _read_sql_page(outdir, offset, limit, trait)


def _read_sql_page(outdir, offset=0, limit=100, trait=None):
    """Results saved by earlier versions (one row per marker and trait in the results.sqlite association table)."""
    if isinstance(offset, bool) or int(offset) != offset or offset < 0:
        raise ValueError('offset must be a non-negative whole number.')
    if isinstance(limit, bool) or int(limit) != limit or not 1 <= limit <= 200:
        raise ValueError('limit must be a whole number from 1 to 200.')
    with closing(sqlite3.connect(Path(outdir) / 'results.sqlite')) as db:
        db.row_factory = sqlite3.Row
        where = ' WHERE trait=?' if trait else ''
        params = [trait] if trait else []
        total = db.execute('SELECT count(*) FROM association' + where, params).fetchone()[0]
        valid_where = where + (' AND' if where else ' WHERE') + ' p_value IS NOT NULL'
        tested = db.execute('SELECT count(*) FROM association' + valid_where, params).fetchone()[0]
        # Select row IDs using association indexes before joining marker metadata.
        # Sorting an all-marker join (especially "p IS NULL, p") caused multi-
        # second random reads for every page of a 700,000-marker result.
        prefix = 'SELECT a.trait,v.marker_id,v.chromosome,v.position,a.n,a.beta,a.se,a.t,a.p_value,a.q_value,a.status,a.maf,a.missing_rate,' + _allele_select(db) + _association_extra(db) + ' FROM ('
        suffix = ') selected JOIN association a ON a.rowid=selected.rowid JOIN variants v ON v.idx=a.marker_index'
        rows = []
        if offset < tested:
            count = min(int(limit), tested - int(offset))
            sql = prefix + 'SELECT rowid FROM association' + valid_where + ' ORDER BY p_value,marker_index LIMIT ? OFFSET ?' + suffix + ' ORDER BY a.p_value,a.marker_index'
            rows.extend(dict(r) for r in db.execute(sql, params + [count, int(offset)]))
        if len(rows) < limit:
            null_where = where + (' AND' if where else ' WHERE') + ' p_value IS NULL'
            sql = prefix + 'SELECT rowid FROM association' + null_where + ' ORDER BY marker_index LIMIT ? OFFSET ?' + suffix + ' ORDER BY a.marker_index'
            rows.extend(dict(r) for r in db.execute(sql, params + [int(limit) - len(rows), max(0, int(offset) - tested)]))
        has_coordinates = bool(db.execute('SELECT EXISTS(SELECT 1 FROM variants WHERE chromosome IS NOT NULL AND position IS NOT NULL)').fetchone()[0])
        return {'rows': rows, 'total': total, 'tested_n': tested, 'has_coordinates': has_coordinates,
                'scientific_status': association_estimability(tested, total),
                'offset': int(offset), 'limit': int(limit)}


# ---------------------------------------------------------------- parallel scan (WP-41, Phase A)
# A chunk is one scan block. Block boundaries come from the data and the block plan, never from the worker count:
# the same chunks are computed whatever the number of workers, and their rows are written in marker order. Each chunk
# runs in a worker process with BLAS at CHUNK_BLAS_THREADS threads; a test fails if this number is raised.
CHUNK_BLAS_THREADS = 1
# Marker block of the VanRaden kinship sum. Fixed: the summation order (and so the last bits of K) must not depend on
# the scan chunk, which the MLM results would inherit through the REML estimate of h (fixes_core.md, A2 follow-up).
KINSHIP_MARKER_BLOCK = 1024
WORKER_OVERHEAD_BYTES = 200 * 1024 ** 2   # estimate for one worker process beyond its arrays (see the benchmark)
_CHUNK_CACHE = {'token': None, 'state': None, 'memmaps': {}, 'limit': None}


def _read_block(mm, orientation, dtype, sample_indices, start, end):
    """Genotype block of the cohort's samples for markers start..end; missing int8 codes become NaN."""
    if dtype == BED2:
        return mm.dosage_block(sample_indices, start, end)
    if orientation == 'samples_by_markers':
        g = np.asarray(mm[np.ix_(sample_indices, np.arange(start, end))], dtype=float)
    else:
        g = np.asarray(mm[start:end, sample_indices].T, dtype=float)
    if dtype == 'int8':
        g[g < 0] = np.nan
    return g


def _upper_ploidy(config):
    return 1 if config['encoding'] == 'binary' else config['ploidy']


def _threads_limit(threads):
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return nullcontext()
    return threadpool_limits(limits=threads)


@contextmanager
def _single_thread_environment():
    """Worker processes start with BLAS and OpenMP at CHUNK_BLAS_THREADS, set before they import numpy."""
    keys = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')
    saved = {key: os.environ.get(key) for key in keys}
    os.environ.update({key: str(CHUNK_BLAS_THREADS) for key in keys})
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _save_chunk_state(folder, token, model, design, y, mlm_state):
    """Arrays a worker needs for one trait: written once per trait, loaded by each worker, not sent with each chunk."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{token}.npz'
    if mlm_state is None:
        np.savez(path, design=np.zeros((0, 0)) if design is None else design, y=np.asarray(y, dtype=float))
    else:
        ctx = mlm_state['ctx']
        np.savez(path, transform=ctx.transform, Q=ctx.Q, y_perp=ctx.y_perp, df=np.array(ctx.df))
    return path


def _close_standard_input():
    """Worker processes never read the engine's standard input: it is pointed at the null device, so an inherited
    handle cannot block a worker (the rule in platform_runtime.run_bounded)."""
    try:
        descriptor = os.open(os.devnull, os.O_RDONLY)
        os.dup2(descriptor, 0)
        os.close(descriptor)
    except OSError:
        pass


def _chunk_worker_start():
    """Runs once in each worker process: every BLAS call in the process uses CHUNK_BLAS_THREADS threads."""
    _close_standard_input()
    _CHUNK_CACHE['limit'] = _threads_limit(CHUNK_BLAS_THREADS)


def _chunk_state(token, state_path, model):
    if _CHUNK_CACHE['token'] != token:
        with np.load(state_path) as data:
            arrays = {name: data[name] for name in data.files}
        if model == 'MLM':
            state = {'ctx': SimpleNamespace(transform=arrays['transform'], Q=arrays['Q'],
                                            y_perp=arrays['y_perp'], df=int(arrays['df']))}
        else:
            state = {'design': arrays['design'], 'y': arrays['y'], 'cache': _ContextCache()}
        _CHUNK_CACHE.update(token=token, state=state)
    return _CHUNK_CACHE['state']


def _chunk_memmap(spec):
    key = (spec['path'], spec['dtype'], tuple(spec['shape']))
    if key not in _CHUNK_CACHE['memmaps']:
        if spec['dtype'] == BED2:
            markers, samples = spec['shape']
            _CHUNK_CACHE['memmaps'][key] = BedStore(spec['path'], samples, markers)
        else:
            _CHUNK_CACHE['memmaps'][key] = np.memmap(spec['path'], mode='r', dtype=spec['dtype'], shape=tuple(spec['shape']))
    return _CHUNK_CACHE['memmaps'][key]


def _scan_chunk(task):
    """One chunk, computed in a worker process. Returns (start, end, scan, peak memory of this worker, timings)."""
    token, state_path, model, spec, sample_indices, start, end, config, trait_issue = task
    state = _chunk_state(token, state_path, model)
    clock = time.perf_counter
    t0 = clock()
    g = _read_block(_chunk_memmap(spec), spec['orientation'], spec['dtype'], sample_indices, start, end)
    t1 = clock()
    if model == 'MLM':
        scan = mixed.scan_mixed_block(g, state['ctx'], ploidy=_upper_ploidy(config), encoding=config['encoding'],
                                      maf_min=config['maf_min'], missing_max=config['missing_max'], mac_min=config['mac_min'])
    else:
        scan = _scan_block(g, state['design'], state['y'], config, state['cache'], trait_issue)
    t2 = clock()
    return start, end, scan, (peak_memory_bytes(), peak_private_bytes()), {'read': t1 - t0, 'compute': t2 - t1}


def _scan_in_process(spans, mm, orientation, dtype, sample_indices, config, design, y, trait_issue, ctx, cache):
    """The same chunks computed in this process (workers = 1). Yields (start, end, scan, None, timings)."""
    clock = time.perf_counter
    for start, end in spans:
        t0 = clock()
        g = _read_block(mm, orientation, dtype, sample_indices, start, end)
        t1 = clock()
        if ctx is not None:
            scan = mixed.scan_mixed_block(g, ctx, ploidy=_upper_ploidy(config), encoding=config['encoding'],
                                          maf_min=config['maf_min'], missing_max=config['missing_max'],
                                          mac_min=config['mac_min'])
        else:
            scan = _scan_block(g, design, y, config, cache, trait_issue)
        t2 = clock()
        yield start, end, scan, None, {'read': t1 - t0, 'compute': t2 - t1}


@contextmanager
def _scan_pool(workers):
    """One pool of worker processes per run: started once and reused for every trait (start-up is the cost)."""
    with _single_thread_environment(), ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context('spawn'), initializer=_chunk_worker_start) as pool:
        yield pool


def _scan_in_order(tasks, pool, workers):
    """Chunks computed by the pool, yielded in marker order with at most 2 x workers in flight."""
    iterator = iter(tasks)
    pending = deque(pool.submit(_scan_chunk, task) for task in itertools.islice(iterator, 2 * workers))
    while pending:
        result = pending.popleft().result()
        following = next(iterator, None)
        if following is not None:
            pending.append(pool.submit(_scan_chunk, following))
        yield result


class _Stages:
    """Wall seconds per stage of one run. mark(name) adds the time since the previous mark to name; add(name, s)
    adds seconds measured elsewhere (read, compute and insert inside the scan loop, which lie within scan_loop)."""
    WITHIN_SCAN_LOOP = ('scan_read', 'scan_compute', 'scan_insert')

    def __init__(self):
        self.seconds, self._last = {}, time.perf_counter()

    def mark(self, name):
        now = time.perf_counter()
        self.seconds[name] = self.seconds.get(name, 0.0) + (now - self._last)
        self._last = now

    def add(self, name, seconds):
        self.seconds[name] = self.seconds.get(name, 0.0) + seconds

    def summary(self, started):
        top = {k: round(v, 3) for k, v in self.seconds.items() if k not in self.WITHIN_SCAN_LOOP}
        total = time.perf_counter() - started
        return {'seconds': dict(top, **{k: round(self.seconds[k], 3) for k in self.WITHIN_SCAN_LOOP if k in self.seconds}),
                'within_scan_loop': list(self.WITHIN_SCAN_LOOP),
                'total_seconds': round(total, 3),
                'unattributed_seconds': round(total - sum(top.values()), 3),
                'note': 'Stages are wall seconds; scan_read, scan_compute and scan_insert are summed over blocks '
                        '(worker CPU seconds when the scan runs in a pool) and lie within scan_loop.'}


def estimate_run_memory(sample_n, design_columns, marker_n, block_size, workers, model='GLM', traits=1):
    """Estimated bytes of a scan (an estimate, not a measurement).

    The parent holds the MLM matrices (kinship, its normalised copy, eigenvectors, transform) and one block of work
    arrays; each worker holds one block of work arrays, the transform (MLM) and its own process overhead.
    Markers enter through the block size; the output rows are counted for information.
    """
    block = _block_plan(sample_n, design_columns, block_size, marker_n)
    matrix = 8 * sample_n * sample_n if model == 'MLM' else 0
    parent = 4 * matrix + block['estimated_block_work_bytes']
    per_worker = block['estimated_block_work_bytes'] + matrix + WORKER_OVERHEAD_BYTES
    total = parent if workers <= 1 else parent + workers * per_worker
    return {'bytes_total': int(total), 'bytes_parent': int(parent), 'bytes_per_worker': int(per_worker),
            'workers': int(workers), 'block_size': block['effective_block_size'], 'output_rows': int(marker_n * traits),
            'basis': 'estimate from samples, markers and the chunk size; markers enter only through the chunk size; '
                     'memory-mapped genotype pages and the SQLite file are not counted'}


def _fit_workers(workers, budget, estimate):
    """Largest worker count whose estimate fits the budget; a run that does not fit even with one worker is refused."""
    if estimate(workers)['bytes_total'] <= budget:
        return workers
    minimum = estimate(1)['bytes_total']
    if minimum > budget:
        raise ValueError(f'The scan needs about {minimum:,} bytes, more than the memory budget of {budget:,} bytes. '
                         'Use fewer traits or a computer with more memory; no samples or markers were removed.')
    low, high = 1, workers
    while low + 1 < high:
        middle = (low + high) // 2
        if estimate(middle)['bytes_total'] <= budget:
            low = middle
        else:
            high = middle
    return low


def run_population(sources, config, outdir, progress=None, *, matrix_counts_alt=False, provenance=None, workers=1,
                   memory_budget_bytes=None, import_cache=None):
    """Scan every selected trait; write results.sqlite, association.tsv and analysis.json.

    workers (default 1: the scan runs in this process, as before) above 1 computes the chunks in worker processes.
    The output tables do not depend on workers, except that an MLM eigen-decomposition may use threads: those rows
    agree across worker counts within the cross-platform tolerance. memory_budget_bytes (optional) lowers workers so
    that the estimate fits, and refuses the run when a single worker does not fit.

    provenance (optional, from the two-table pipeline) states what the caller did before the
    scan so analysis.json describes the run completely: 'principal_components' (number added
    as covariates), 'principal_component_names', 'principal_component_method' and
    'counted_allele_rule'.
    """
    started = time.perf_counter()
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError('workers must be a whole number of at least 1.')
    workers_requested, run_nonce = workers, uuid.uuid4().hex[:12]
    stages = _Stages()
    sources, config = _sources(sources), _config(config)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if not os.access(outdir, os.W_OK):   # refused before any work, in one sentence that names the folder
        raise ValueError(f'The output folder {outdir.name} is read-only, so results cannot be written there. '
                         'Choose a folder you can write to.')
    declared = config.get('missing_codes') or []
    if declared:   # declared codes read as missing: the scan reads copies in the run folder; the originals are not changed
        for role in ('genotype', 'phenotype'):
            sources[role] = dict(sources[role], path=declared_missing_copy(sources[role]['path'], declared, outdir))
    if (outdir / 'results.sqlite').exists() or any((outdir / name).exists() for name in ('genotypes.bin', 'genotypes.bed')):
        raise ValueError('The output folder already holds results. Use a new folder for each analysis.')
    report = inspect_population(list(sources.values()), config)
    _emit(progress, 'validate', 0, None, 'Checking phenotypes, sample IDs and inputs')
    traits, phenotype_ids, phenotype = _small_table(sources['phenotype'])
    selected = config.get('traits') or traits
    if not isinstance(selected, list) or len(set(selected)) != len(selected) or any(t not in traits for t in selected):
        raise ValueError('Selected traits must be distinct column names of the phenotype file.')
    trait_indices = [traits.index(t) for t in selected]
    cov_names, cov_ids, cov_values = ([], [], None)
    if 'covariates' in sources:
        cov_names, cov_ids, cov_values = _small_table(sources['covariates'])
    stages.mark('read_inputs')
    db = _create_db(outdir)
    mm = None
    pool_stack, pool = ExitStack(), None
    try:
        if _is_plink_bed(sources['genotype']):
            importer = _import_plink
        else:
            importer = _import_vcf if _is_vcf(sources['genotype']['path']) else _import_matrix
        if importer is _import_vcf and config['encoding'] == 'binary':
            raise ValueError('A VCF gives ALT dosages at the declared ploidy. For carrier (binary) coding, upload an encoded matrix instead.')
        try:
            if importer is _import_matrix:
                ids, marker_n, dtype, orientation, input_qc = _import_matrix(sources['genotype'], outdir, db, config, progress, cache_dir=import_cache, workers=workers)
            else:
                ids, marker_n, dtype, orientation, input_qc = importer(sources['genotype'], outdir, db, config, progress)
        except BaseException:
            # A failed or interrupted import leaves no store behind: the partly written genotype file is removed first.
            for name in ('genotypes.bin', 'genotypes.bed'):   # this run's own files only: a PLINK file read in place is never removed
                (Path(outdir) / name).unlink(missing_ok=True)
            raise
        if 'variant_map' in sources:
            _variant_map(sources['variant_map'], db, matrix_counts_alt=matrix_counts_alt)
        stages.mark('import_genotypes')
        pi, ci = {s: i for i, s in enumerate(phenotype_ids)}, {s: i for i, s in enumerate(cov_ids)}
        matched = [i for i, sid in enumerate(ids) if sid in pi and (cov_values is None or sid in ci)]
        if len(matched) < 4:
            requirement = 'genotype, phenotype and covariate files' if cov_values is not None else 'genotype and phenotype files'
            raise ValueError(f'Only {len(matched)} sample IDs match across the {requirement} (at least 4 are needed). '
                             f'The genotype file has {len(ids)} samples and the phenotype file {len(phenotype_ids)}. Check the ID columns and leading zeros.')
        covariate_columns = cov_values.shape[1] if cov_values is not None else 0

        def estimate_for(count):
            return estimate_run_memory(len(matched), covariate_columns + 1, marker_n, config['block_size'], count,
                                       config['model'], traits=len(selected))
        if memory_budget_bytes is not None:
            workers = _fit_workers(workers, memory_budget_bytes, estimate_for)
        memory_estimate = estimate_for(workers)
        if dtype == BED2:
            store_path = Path(sources['genotype']['path']) if importer is _import_plink else outdir / 'genotypes.bed'
            shape = (marker_n, len(ids))
            mm = BedStore(store_path, len(ids), marker_n)
        else:
            store_path = outdir / 'genotypes.bin'
            shape = (len(ids), marker_n) if orientation == 'samples_by_markers' else (marker_n, len(ids))
            mm = np.memmap(store_path, mode='r', dtype=dtype, shape=shape)
        sample_qc = _sample_missingness(mm, dtype, orientation, matched, ids, marker_n, config, outdir)
        stages.mark('sample_qc')
        if sample_qc['excluded_n']:
            dropped = set(sample_qc['excluded_indices'])
            matched = [i for i in matched if i not in dropped]
            if len(matched) < 4:
                raise ValueError(f'Only {len(matched)} samples remain after removing samples with more than '
                                 f'{config["sample_missing_max"]:.0%} missing genotypes (at least 4 are needed). '
                                 'See excluded_samples.tsv, or raise the sample missing-rate limit.')
        cohort_ids = [ids[i] for i in matched]
        yy = phenotype[[pi[s] for s in cohort_ids]]
        cov = cov_values[[ci[s] for s in cohort_ids]] if cov_values is not None else np.empty((len(matched), 0))
        with (outdir / 'sample_alignment.tsv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f, delimiter='\t'); writer.writerow(['sample_id', 'has_phenotype', 'has_covariates', 'matched'])
            writer.writerows((s, int(s in pi), int(cov_values is None or s in ci), int(s in pi and (cov_values is None or s in ci))) for s in ids)
        trait_reports, total_tested, total_rows = [], 0, 0
        worker_peaks, worker_private_peaks = [], []
        kinship_full, kinship_receipt = None, None
        upper_ploidy = 1 if config['encoding'] == 'binary' else config['ploidy']
        if config['model'] == 'MLM':
            cohort_rows = np.asarray(matched)

            def read_cohort_block(start, end):
                return _read_block(mm, orientation, dtype, cohort_rows, start, end)
            kinship_full, kinship_receipt = mixed.vanraden_kinship(
                read_cohort_block, len(matched), marker_n, upper_ploidy, config['missing_max'],
                block=KINSHIP_MARKER_BLOCK)
        stages.mark('kinship_and_cohort')
        mlm_issue = None
        cohort_file = outdir / 'trait_samples.tsv'
        with cohort_file.open('w', encoding='utf-8', newline='') as f:
            csv.writer(f, delimiter='\t').writerow(['trait', 'sample_id', 'phenotype_and_covariates_complete'])
        try:
            from threadpoolctl import threadpool_limits
            thread_limit = threadpool_limits(limits=1)
        except ImportError:
            from contextlib import nullcontext
            thread_limit = nullcontext()
        if workers > 1:
            pool = pool_stack.enter_context(_scan_pool(workers))
        scan_started = time.perf_counter()
        columns = ResultColumns.create(outdir, selected, marker_n)
        with thread_limit:
            for k, (trait, ti) in enumerate(zip(selected, trait_indices)):
                base = np.isfinite(yy[:, ti]) & np.all(np.isfinite(cov), axis=1)
                sample_indices = np.asarray(matched)[base]
                with cohort_file.open('a', encoding='utf-8', newline='') as f:
                    csv.writer(f, delimiter='\t').writerows((trait, sid, int(keep)) for sid, keep in zip(cohort_ids, base))
                allocation = _block_plan(int(base.sum()), cov.shape[1] + 1, config['block_size'], marker_n)
                block_size = allocation['effective_block_size']
                trait_issue = None
                mlm_issue = None
                if base.any():
                    design, kept_cov = _design(cov[base])
                else:
                    design, kept_cov = None, np.zeros(cov.shape[1], dtype=bool)
                y = yy[base, ti]
                if design is None or len(y) < max(4, design.shape[1] + 2):
                    trait_issue = 'insufficient_complete_samples'
                elif _context(design, y, np.ones(len(y), dtype=bool)) is None:
                    trait_issue = 'response_or_design_not_identifiable'
                mlm_state, eigen_threads = None, None
                if config['model'] == 'MLM' and trait_issue is None:
                    try:
                        positions = np.flatnonzero(base)
                        k0 = mixed.normalise_kinship(kinship_full[np.ix_(positions, positions)])
                        # Single-threaded on purpose. A threaded eigen-decomposition changes the REML estimate of h
                        # (3e-7 relative at 150 samples; see fixes_core.md), and through it the MLM results by about
                        # 1e-5 relative, beyond the cross-platform tolerance. Measured: its gain is about 1 s per trait
                        # at 2,000 samples, against the scan's tens of seconds.
                        eigen_threads = 1
                        eig = np.linalg.eigh(k0)
                        if config['mlm_fixed_h'] is None:
                            estimate = mixed.estimate_h(y, design, k0, eig)
                        else:
                            estimate = {'h': float(config['mlm_fixed_h']), 'boundary': None,
                                        'method': 'fixed by mlm_fixed_h (verification setting)'}
                        ctx = mixed.MixedContext(y, design, k0, estimate['h'], eig)
                        mlm_state = {'ctx': ctx, 'estimate': estimate, 'filled': 0, 'markers_with_filled': 0}
                    except ValueError as error:
                        trait_issue = 'mixed_model_not_estimable'
                        mlm_issue = str(error)
                stages.mark('trait_setup')
                cache, statuses = _ContextCache(), Counter()
                spans = [(start, min(start + block_size, marker_n)) for start in range(0, marker_n, block_size)]
                ctx = mlm_state['ctx'] if mlm_state is not None else None
                if workers > 1 and len(spans) > 1:
                    model_kind = 'MLM' if mlm_state is not None else 'GLM'
                    token = f'{run_nonce}_{ti}'
                    spec = {'path': str(store_path), 'dtype': dtype, 'shape': list(shape), 'orientation': orientation}
                    state_path = _save_chunk_state(outdir / '_scan_state', token, model_kind, design, y, mlm_state)
                    tasks = ((token, str(state_path), model_kind, spec, sample_indices, start, end, config, trait_issue)
                             for start, end in spans)
                    scanned = _scan_in_order(tasks, pool, workers)
                else:
                    scanned = _scan_in_process(spans, mm, orientation, dtype, sample_indices, config, design, y,
                                               trait_issue, ctx, cache)
                with closing(scanned) as chunks:
                    for start, end, scan, peak, timing in chunks:
                        if peak is not None:
                            rss, private = peak
                            if rss is not None:
                                worker_peaks.append(rss)
                            if private is not None:
                                worker_private_peaks.append(private)
                        stages.add('scan_read', timing['read'])
                        stages.add('scan_compute', timing['compute'])
                        if mlm_state is not None:
                            mlm_state['filled'] += int(scan['filled'].sum())
                            mlm_state['markers_with_filled'] += int((scan['filled'] > 0).sum())
                        t_insert = time.perf_counter()
                        columns.write_block(k, start, end, scan)
                        stages.add('scan_insert', time.perf_counter() - t_insert)
                        statuses.update(scan['status'])
                        if start % (block_size * 16) == 0 or end == marker_n:
                            columns.flush()
                            _emit(progress, 'scan', total_rows + end, marker_n * len(selected), f'{trait}: {end:,} of {marker_n:,} markers')
                stages.mark('scan_loop')
                total_rows += marker_n
                total_tested += statuses['tested']
                trait_reports.append({'trait': trait, 'sample_n': int(base.sum()), 'statuses': dict(statuses),
                                      'block_size': block_size, 'chunks': len(spans), 'eigen_threads': eigen_threads,
                                      'scientific_status': association_estimability(statuses['tested'], marker_n),
                                      'trait_issue': trait_issue,
                                      'covariates': [x for x, keep in zip(cov_names, kept_cov) if keep],
                                      'constant_covariates_removed': [x for x, keep in zip(cov_names, kept_cov) if not keep and base.any()],
                                      'allocation': dict(allocation, context_cache=cache.receipt()),
                                      'model': config['model'],
                                      'mlm': _mlm_trait_record(mlm_state, base, trait_issue, mlm_issue, config)})
        scan_seconds = time.perf_counter() - scan_started
        _emit(progress, 'export', 0, None, 'Applying the multiple-testing correction for each trait and writing results')
        family_sizes = {trait: columns.adjust_trait(k) for k, trait in enumerate(selected)}
        all_traits_family = columns.adjust_all_traits() if config['fdr_all_traits'] else None
        columns.flush()
        columns.write_top(db)
        stages.mark('multiple_testing')
        _write_association_tsv(outdir / 'association.tsv', db, columns)
        effect_known = db.execute('SELECT COUNT(*) FROM variants WHERE effect_allele IS NOT NULL').fetchone()[0]
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        source_receipts = [{'role': r, 'name': s.get('name', s['path'].name), 'bytes': s['path'].stat().st_size, 'sha256': _sha(s['path'])} for r, s in sources.items()]
        report.update(genotype_sample_n=len(ids), matched_sample_n=len(matched), variant_n=marker_n,
                      storage={'dtype': _storage_block(dtype, '')['dtype'], 'container': _storage_block(dtype, '')['container'],
                               'orientation': orientation, 'scan_dtype': 'float64',
                               'block_size': config['block_size'], 'requested_block_size': config['block_size'],
                               'effective_block_sizes': {r['trait']: r['allocation']['effective_block_size'] for r in trait_reports},
                               'block_work_budget_bytes': BLOCK_WORK_BYTES, 'context_cache_budget_bytes': CONTEXT_CACHE_BYTES},
                      genotype_without_matching_phenotype=sum(s not in pi for s in ids),
                      phenotype_without_matching_genotype=len(set(phenotype_ids) - set(ids)), input_qc=input_qc,
                      sources=source_receipts, sample_preview=cohort_ids[:12])
        result = {'schema': SCHEMA, 'status': 'complete', 'execution_status': 'complete',
                  'scientific_status': association_estimability(total_tested, total_rows),
                  'name': str(config['name']), 'model': config['model'],
                  'sample_n': len(matched), 'variant_n': marker_n, 'trait_names': selected, 'input_report': report,
                  'summary': {'trait_names': selected, 'marker_n': marker_n, 'rows_n': total_rows, 'tested_n': total_tested,
                              'excluded_n': total_rows - total_tested, 'model': config['model'], 'traits': trait_reports,
                              'elapsed_seconds': time.perf_counter() - started},
                  'method': {'test': ('Two-sided OLS t test using marker-specific complete cases and SVD covariate projection'
                                      if config['model'] == 'GLM' else
                                      'Two-sided t test from a mixed linear model (MLM): VanRaden kinship, variance ratio by REML under the null, '
                                      'fixed for all markers (EMMAX); generalised least squares by rotation'),
                             'numerical_geometry': 'Response/contrast centered and balanced before projection; repeated orthogonal residualization; full-model residual norm computed directly. Rank/residual roundoff checks are relative to the retained design size and floating precision, not physical-unit cutoffs.',
                             'multiplicity': ('Benjamini–Hochberg procedure (BH) within each phenotype over estimable QC-passing markers (q_value)'
                                              + ('; also over all phenotypes x markers as one family (q_value_all_traits)' if all_traits_family is not None else '')),
                             'multiple_testing': _multiple_testing_record(family_sizes, all_traits_family),
                             'missing_genotypes': 'complete cases per marker; no imputation',
                             'effect': ('phenotype units for carrier indicator 1 versus 0' if config['encoding'] == 'binary'
                                        else 'phenotype units per additional copy of the declared counted allele; original [0,P] dosage scale'),
                             'ploidy': config['ploidy'], 'ploidy_applies': config['encoding'] == 'dosage',
                             'matrix_counted_allele': ('ALT when the declared ALT-counted matrix has no effect_allele column' if matrix_counts_alt else 'labelled only when supplied explicitly in the variant map'),
                             'counted_allele': {'rule': (provenance or {}).get('counted_allele_rule') or (
                                                    'ALT allele' if importer is _import_vcf else
                                                    'ALT allele where the variant map gives ref/alt without effect_allele' if matrix_counts_alt else
                                                    'effect_allele of the variant map where supplied; otherwise not stated by the input'),
                                                'markers_with_effect_allele': int(effect_known), 'markers': marker_n,
                                                'column': 'effect_allele in association.tsv; beta is per copy of this allele'},
                             'marker_qc': {'missing_max': config['missing_max'], 'maf_min': config['maf_min'], 'mac_min': config['mac_min'],
                                           'definition': 'Per phenotype, among the samples used for it: missing rate, minor allele frequency and minor allele count '
                                                         '(allele copies; for carrier coding the smaller carrier group). A marker failing any limit is qc_excluded.'},
                             'sample_qc': {k: v for k, v in sample_qc.items() if k != 'excluded_indices'},
                             'ploidy_scope': 'A single declared fixed ploidy P across this analysis; not inferred from the maximum observed dosage. Mixed-ploidy analyses require a different declared model.',
                             'frequency': ('maf = min(carrier proportion, 1 - carrier proportion); this is minor carrier-group frequency, not allele frequency'
                                           if config['encoding'] == 'binary' else 'p = sum(dosage)/(P*n_observed); maf = min(p, 1-p), P = declared ploidy, among nonmissing samples used for this phenotype'),
                             'numerical_p': 'p_value uses float64 tails; an underflowed zero denotes a probability below representable range, not a probability proven to be zero',
                             'structure_adjustment': _structure_record(provenance, cov_names, config['model'] == 'MLM'),
                             'scope': _scope_text(provenance, cov_names, config['model'] == 'MLM', kinship_receipt),
                             'reference_label': config['reference_label'],
                             'mlm': _mlm_method_record(config, kinship_receipt)},
                  'artifacts': [{'name': 'Full association results (TSV)', 'relative_path': 'association.tsv'},
                                {'name': 'Sample matching (TSV)', 'relative_path': 'sample_alignment.tsv'},
                                {'name': 'Samples used per trait (TSV)', 'relative_path': 'trait_samples.tsv'},
                                {'name': 'Analysis record (JSON)', 'relative_path': 'analysis.json'}]
                                + ([{'name': 'Samples removed for missing genotypes (TSV)', 'relative_path': 'excluded_samples.tsv'}]
                                   if sample_qc['applied'] else [])}
        # Execution status stays separate from estimability; command-line callers map a
        # non-empty list to the partial-result exit code (merged from the GenoEffects copy).
        result['unestimable_traits'] = [row['trait'] for row in trait_reports if not row['statuses'].get('tested', 0)]
        result['top_rows'] = read_population_results(outdir, limit=100)['rows']
        result['provenance'] = provenance_record({'engine_config': config, 'principal_components': (provenance or {}).get('principal_components', 0)})
        stages.mark('write_results')
        # Facts of this run (not part of the de-duplication key): how the work was split and what was threaded.
        result['execution'] = {
            'workers': int(workers), 'workers_requested': int(workers_requested),
            'parallel_backend': (f'process pool (spawn); BLAS at {CHUNK_BLAS_THREADS} thread(s) in each worker'
                                 if workers > 1 else 'this process'),
            'chunk_blas_threads': CHUNK_BLAS_THREADS,
            'chunk_markers_requested': config['block_size'],
            'kinship_marker_block': KINSHIP_MARKER_BLOCK,
            'chunks': [{'trait': row['trait'], 'chunk_markers': row['block_size'], 'chunks': row['chunks']}
                       for row in trait_reports],
            'threaded_steps': [{'step': 'VanRaden kinship (MLM)', 'threads': 'library default (unchanged)'}] + [
                {'step': 'eigen-decomposition (MLM)', 'trait': row['trait'], 'threads': row['eigen_threads']}
                for row in trait_reports if row.get('eigen_threads')],
            'tolerance': ('Across worker counts GLM tables are byte-identical; MLM numeric columns agree within '
                          '1e-9 + 1e-6 |b|, and P and q as -log10 within 1e-5.'),
            'memory_estimate': memory_estimate,
            'memory_budget_bytes': memory_budget_bytes,
            'peak_memory_bytes_worker': max(worker_peaks) if worker_peaks else None,
            'peak_private_bytes_worker': max(worker_private_peaks) if worker_private_peaks else None,
            'scan_seconds': round(scan_seconds, 3),
            'stages': stages.summary(started),
        }
        (outdir / 'analysis.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        (outdir / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
        _emit(progress, 'export', total_rows, total_rows, 'Finished. Browse the results page by page or download the full table.')
        return result
    finally:
        pool_stack.close()
        if mm is not None:
            mm.close() if isinstance(mm, BedStore) else mm._mmap.close()
        shutil.rmtree(outdir / '_scan_state', ignore_errors=True)
        db.close()

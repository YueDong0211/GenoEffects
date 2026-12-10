"""Association results held as columns (ADR-012 item 2).

<outdir>/columns holds one raw file per trait and per column, indexed by marker position (the marker order of the
genotype store). The scan writes them in marker order through memory maps, so no row is ever inserted one at a time.
SQLite keeps the variant metadata (association.py) and association_top: the first TOP_ROWS rows of each trait in
reading order, for the results page's first pages. Benjamini-Hochberg runs on the columns in memory.

The q values are the same arithmetic as the earlier SQL pass: p * total / rank, a running minimum from the largest p
down, capped at 1. Ties in p have one q value whatever order they are visited in, so the sort order does not change
any stored value.
"""
import json
from pathlib import Path

import numpy as np

SCHEMA = 'oryvia.result_columns.v1'
TOP_ROWS = 1000   # rows per trait kept in SQLite for the first pages (tested rows and untested rows)
DTYPES = {'n': '<i4', 'status': 'u1', 'beta': '<f8', 'se': '<f8', 't': '<f8', 'p_value': '<f8', 'q_value': '<f8',
          'maf': '<f8', 'missing_rate': '<f8', 'mac': '<f8', 'q_value_all_traits': '<f8'}
FIELDS = tuple(DTYPES)
SCAN_FIELDS = ('n', 'beta', 'se', 't', 'p_value', 'maf', 'missing_rate', 'mac')   # written from each scan block
ADJUSTED_FIELDS = ('q_value', 'q_value_all_traits')                              # written by the correction
MAX_STATUS_CODES = 255


def bh_values(probabilities):
    """Benjamini-Hochberg q values for a family of p-values with no missing entries, in the input order."""
    total = probabilities.size
    if not total:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(probabilities, kind='stable')[::-1]           # descending p
    p_desc = probabilities[order]
    ranks = total - np.arange(total, dtype=np.float64)                # rank = total for the largest p, then decreasing
    adjusted = np.minimum.accumulate(np.minimum(1.0, p_desc * total / ranks))
    values = np.empty(total, dtype=np.float64)
    values[order] = adjusted
    return values


def bh_with_missing(p):
    """Q values for one family where p may hold NaN (not tested): NaN stays NaN."""
    q = np.full(p.shape, np.nan)
    valid = np.flatnonzero(~np.isnan(p))
    if valid.size:
        q[valid] = bh_values(p[valid])
    return q


class ResultColumns:
    """The column files of one run. Create with create(); reopen with open()."""

    def __init__(self, outdir, traits, markers, status_names, tested=None):
        self.outdir = Path(outdir)
        self.dir = self.outdir / 'columns'
        self.traits = list(traits)
        self.markers = int(markers)
        self.status_names = list(status_names)
        self.tested = list(tested) if tested is not None else None
        self._maps = {}
        self._index = {name: code for code, name in enumerate(self.status_names)}

    @classmethod
    def create(cls, outdir, traits, markers):
        cols = cls(outdir, traits, markers, [])
        cols.dir.mkdir(parents=True, exist_ok=True)
        for k in range(len(cols.traits)):
            for field in FIELDS:
                mm = np.memmap(cols._path(field, k), dtype=DTYPES[field], mode='w+', shape=(cols.markers,))
                if field in ADJUSTED_FIELDS:
                    mm[:] = np.nan           # written by the correction; NaN until then
                mm.flush()
                del mm
        cols._write_meta()
        return cols

    @classmethod
    def open(cls, outdir):
        meta = json.loads((Path(outdir) / 'columns' / 'meta.json').read_text(encoding='utf-8'))
        if meta.get('schema') != SCHEMA:
            raise ValueError('Unsupported result column schema: ' + str(meta.get('schema')))
        return cls(outdir, meta['traits'], meta['markers'], meta['status_names'], meta.get('tested'))

    def exists(self):
        return (self.dir / 'meta.json').is_file()

    def _path(self, field, k):
        return self.dir / f't{k:03d}.{field}.bin'

    def _write_meta(self, final=False):
        meta = {'schema': SCHEMA, 'traits': self.traits, 'markers': self.markers, 'status_names': self.status_names,
                'fields': {field: DTYPES[field] for field in FIELDS}, 'top_rows': TOP_ROWS, 'complete': final}
        if self.tested is not None:
            meta['tested'] = self.tested
        tmp = self.dir / 'meta.json.tmp'
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
        tmp.replace(self.dir / 'meta.json')

    def column(self, field, k, mode='r'):
        key = (field, k)
        if key not in self._maps:
            self._maps[key] = np.memmap(self._path(field, k), dtype=DTYPES[field], mode=mode, shape=(self.markers,))
        return self._maps[key]

    def _code(self, name):
        name = str(name)
        code = self._index.get(name)
        if code is None:
            if len(self.status_names) >= MAX_STATUS_CODES:
                raise ValueError('More status values than the column format holds.')
            code = self._index[name] = len(self.status_names)
            self.status_names.append(name)
        return code

    def write_block(self, k, start, end, scan):
        """Store the scan results of markers start..end-1 for trait k (scan holds arrays of length end - start)."""
        count = end - start
        for field in SCAN_FIELDS:
            if field == 'n':
                values = np.array(scan['n'][:count], dtype=np.int64).astype(DTYPES['n'])
            else:
                values = np.array(scan[field][:count], dtype=np.float64)
                values[~np.isfinite(values)] = np.nan      # the same rule as before: inf and NaN are NULL
            self.column(field, k, 'r+')[start:end] = values
        self.column('status', k, 'r+')[start:end] = np.array([self._code(s) for s in scan['status'][:count]], dtype=np.uint8)

    def flush(self):
        for mm in self._maps.values():
            mm.flush()

    def adjust_trait(self, k):
        """BH within one trait (q_value). Returns the family size."""
        p = np.array(self.column('p_value', k))
        self.column('q_value', k, 'r+')[:] = bh_with_missing(p)
        return int(np.count_nonzero(~np.isnan(p)))

    def adjust_all_traits(self):
        """BH across every trait x marker test with a p-value (q_value_all_traits). Returns the family size."""
        valid, values = [], []
        for k in range(len(self.traits)):
            p = np.array(self.column('p_value', k))
            index = np.flatnonzero(~np.isnan(p))
            valid.append(index)
            values.append(p[index])
        probabilities = np.concatenate(values) if values else np.empty(0)
        adjusted = bh_values(probabilities)
        offset = 0
        for k, index in enumerate(valid):
            q = np.full(self.markers, np.nan)
            q[index] = adjusted[offset:offset + index.size]
            self.column('q_value_all_traits', k, 'r+')[:] = q
            offset += index.size
        return int(probabilities.size)

    def order(self, k):
        """Marker positions of trait k in reading order: tested rows by (p_value, marker), then untested rows by marker."""
        p = np.array(self.column('p_value', k))
        valid = np.flatnonzero(~np.isnan(p))
        tested = valid[np.lexsort((valid, p[valid]))]
        untested = np.flatnonzero(np.isnan(p))
        return tested, untested

    def values_at(self, k, positions):
        """Stored values of trait k at the given marker positions, as Python values (None for NULL)."""
        out = {}
        for field in FIELDS:
            column = np.asarray(self.column(field, k))[positions].tolist()
            if field == 'status':
                names = self.status_names
                out[field] = [names[code] for code in column]
            elif field == 'n':
                out[field] = column
            else:
                out[field] = [None if value != value else value for value in column]    # NaN is NULL
        return out

    def write_top(self, db):
        """association_top: the first TOP_ROWS tested and untested rows of each trait, in reading order."""
        db.execute('DROP TABLE IF EXISTS association_top')
        db.execute('CREATE TABLE association_top (trait_rank INTEGER, is_null INTEGER, trait TEXT, marker_index INTEGER, '
                   'n INTEGER, beta REAL, se REAL, t REAL, p_value REAL, q_value REAL, status TEXT, maf REAL, '
                   'missing_rate REAL, mac REAL, q_value_all_traits REAL)')
        tested_counts = []
        for k, trait in enumerate(self.traits):
            tested, untested = self.order(k)
            tested_counts.append(int(tested.size))
            for is_null, positions in ((0, tested[:TOP_ROWS]), (1, untested[:TOP_ROWS])):
                if not positions.size:
                    continue
                values = self.values_at(k, positions)
                rows = [(k, is_null, trait, int(position), values['n'][j], values['beta'][j], values['se'][j],
                         values['t'][j], values['p_value'][j], values['q_value'][j], values['status'][j],
                         values['maf'][j], values['missing_rate'][j], values['mac'][j], values['q_value_all_traits'][j])
                        for j, position in enumerate(positions.tolist())]
                db.executemany('INSERT INTO association_top VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)', rows)
        db.execute('CREATE INDEX IF NOT EXISTS association_top_order ON association_top(is_null, p_value, marker_index, trait_rank)')
        self.tested = tested_counts
        self._write_meta(final=True)
        db.commit()

"""Per-row results are written once, as gzip TSV tables; JSON keeps a bounded preview and an index.

A list of records longer than PREVIEW_ROWS is written to tables/<path>.tsv.gz (path = its
dotted location in the result, lossless: nested values are JSON text in their column).
The JSON document keeps at most PREVIEW_ROWS records and each table's index entry gives
the path, row count, columns, SHA-256 and rows_embedded / rows_truncated flags. Lists of
PREVIEW_ROWS or fewer are left exactly as they were. Paths are relative to the output root.
"""
import copy
import csv
import gzip
import hashlib
import io
import json
import re
from pathlib import Path

# Nested values are JSON text in one cell and can exceed csv's default 128 KB field limit.
csv.field_size_limit(2 ** 31 - 1)

PREVIEW_ROWS = 2000
PREVIEW_BYTES = 200_000  # per table; keeps result.json small for very wide records
BLOB_BYTES = 1_000_000  # nested objects or non-record lists above this go to a gzip JSON blob


def _cell(value):
    """Every value is JSON text, so types and floats round-trip exactly; an empty cell is an absent key."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _table_name(path):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', '.'.join(path)) + '.tsv.gz'


def write_table(path, rows):
    """Write records as deterministic gzip TSV; return (columns, json_columns, sha256)."""
    columns, seen, json_columns = [], set(), set()
    for row in rows:
        for key, value in row.items():
            if key not in seen:
                seen.add(key)
                columns.append(key)
            if isinstance(value, (dict, list)):
                json_columns.add(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as raw, gzip.GzipFile(fileobj=raw, mode='wb', mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding='utf-8', newline='') as text:
        writer = csv.writer(text, delimiter='\t', lineterminator='\n')
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_cell(row[column]) if column in row else '' for column in columns])
    return columns, sorted(json_columns), hashlib.sha256(path.read_bytes()).hexdigest()


def _preview(rows):
    """First PREVIEW_ROWS records, further limited by an approximate byte budget."""
    kept, size = [], 0
    for row in rows[:PREVIEW_ROWS]:
        size += len(json.dumps(row, ensure_ascii=False, allow_nan=False))
        if kept and size > PREVIEW_BYTES:
            break
        kept.append(row)
    return kept


def _size(value):
    return len(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _blob(root, path, data, index, count):
    """Nested object too large to embed: lossless gzip JSON under tables/, reused if already written."""
    name = _table_name(path)[:-len('.tsv.gz')] + '.json.gz'
    target = Path(root) / 'tables' / name
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf8')
        with target.open('wb') as handle, gzip.GzipFile(fileobj=handle, mode='wb', mtime=0) as gz:
            gz.write(raw)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    index['.'.join(path)] = {'path': 'tables/' + name, 'kind': 'json', 'rows_total': count, 'rows_embedded': 0,
                             'rows_truncated': True, 'sha256': digest, 'at': list(path)}
    marker = {'externalized': 'tables/' + name, 'kind': 'json', 'items_total': count, 'sha256': digest}
    return marker


def split_tables(root, data, index, path=(), memo=None, top=False):
    """Return a copy of data whose long record lists are replaced by previews.

    root: output directory; tables are written under root/tables. index: dict receiving one
    entry per table, keyed by its dotted path. A list of records is tabled when it is longer
    than PREVIEW_ROWS or larger than BLOB_BYTES. Children are summarized first; a nested
    object or non-record list that is still larger than BLOB_BYTES afterwards becomes a
    gzip JSON blob of that summary. Data already written at the same path is reused.
    """
    memo = {} if memo is None else memo
    if isinstance(data, dict):
        if id(data) in memo:
            return memo[id(data)]
        out = {key: split_tables(root, value, index, (*path, str(key)), memo) for key, value in data.items()}
        if not top and _size(out) > BLOB_BYTES:
            out = _blob(root, path, out, index, len(data))
        memo[id(data)] = out
        return out
    if not isinstance(data, list):
        return data
    if id(data) in memo:
        return memo[id(data)]
    records = all(isinstance(item, dict) for item in data)
    if records and data and (len(data) > PREVIEW_ROWS or _size(data) > BLOB_BYTES):
        name = _table_name(path)
        target = Path(root) / 'tables' / name
        if not target.is_file():
            columns, json_columns, digest = write_table(target, data)
        else:
            columns, json_columns, digest = _reuse(target, data)
        preview = _preview(data)
        index['.'.join(path)] = {'path': 'tables/' + name, 'rows_total': len(data), 'rows_embedded': len(preview),
                                 'rows_truncated': True, 'columns': columns, 'json_columns': json_columns,
                                 'sha256': digest, 'cell_encoding': 'json; empty cell = absent key', 'at': list(path)}
        memo[id(data)] = preview
        return preview
    out = [split_tables(root, item, index, (*path, str(i)), memo) for i, item in enumerate(data)]
    if not records and _size(out) > BLOB_BYTES:
        out = _blob(root, path, out, index, len(data))
    memo[id(data)] = out
    return out


def _reuse(target, data):
    """Same-path table from an earlier writer: verify the row count before trusting it."""
    with gzip.open(target, 'rt', encoding='utf-8', newline='') as text:
        reader = csv.reader(text, delimiter='\t')
        header = next(reader)
        count = sum(1 for _ in reader)
    if count != len(data):
        raise ValueError(f'Existing table {target.name} has {count} rows, not {len(data)}; refusing to mix outputs')
    json_columns = sorted({k for row in data for k, v in row.items() if isinstance(v, (dict, list))})
    return header, json_columns, hashlib.sha256(target.read_bytes()).hexdigest()


def _has_long_table(value):
    if isinstance(value, dict):
        return any(_has_long_table(item) for item in value.values())
    if isinstance(value, list):
        if value and len(value) > PREVIEW_ROWS and all(isinstance(item, dict) for item in value):
            return True
        return any(_has_long_table(item) for item in value)
    return False


def externalize(root, data, prefix=()):
    """Split long lists in data (written under root) and return (summary, tables_index).

    Results without a record list longer than PREVIEW_ROWS are returned unchanged.
    """
    if not _has_long_table(data):
        return data, {}
    index = {}
    summary = split_tables(root, data, index, tuple(prefix), top=True)
    if index:
        summary = dict(summary)
        summary['tables'] = {**summary.get('tables', {}), **index} if isinstance(summary.get('tables'), dict) else index
    return summary, index


def _read_table(path, columns, loader=json.loads):
    rows = []
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream, delimiter='	')
        header = next(reader)
        if header != columns:
            raise ValueError(f'{path.name} header differs from its index entry')
        for cells in reader:
            rows.append({column: loader(cell) for column, cell in zip(header, cells) if cell != ''})
    return rows


def rehydrate(root, summary, loader=json.loads):
    """Restore every truncated table of a summary from its file, checking each SHA-256.

    Returns a new object; the summary itself is not modified. Results without a tables
    index are returned as they are.
    """
    tables = summary.get('tables') if isinstance(summary, dict) else None
    if not isinstance(tables, dict) or not any(entry.get('rows_truncated') for entry in tables.values()):
        return summary
    out = copy.deepcopy(summary)
    root = Path(root)
    for name, entry in tables.items():
        if not entry.get('rows_truncated'):
            continue
        path = root / entry['path']
        if not path.is_file():
            raise ValueError(f'Table {name} is missing: {entry["path"]}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Table {name} changed after it was written (SHA-256 mismatch)')
        if entry.get('kind') == 'json':
            with gzip.open(path, 'rt', encoding='utf-8') as stream:
                value = loader(stream.read())
        else:
            value = _read_table(path, entry['columns'], loader)
        at = entry.get('at')
        if not at:
            raise ValueError(f'Table {name} has no location in the result')
        node = out
        for key in at[:-1]:
            node = node[int(key)] if isinstance(node, list) else node[key]
        last = at[-1]
        if isinstance(node, list):
            node[int(last)] = value
        else:
            node[last] = value
    out.pop('tables', None)  # the restored object is complete; the index described the preview
    return out

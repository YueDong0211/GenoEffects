"""Explicit spreadsheet mappings for robustness and external-graph analyses."""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path
from table_intake import read_grid, MISSING
from numeric_json import finite_scalar

KINDS = {'regression', 'features', 'signals', 'groups', 'edges'}
FIELDS = {'kind', 'sheet', 'header_row', 'id_column', 'value_columns',
          'outcome_column', 'predictor_columns', 'covariate_columns',
          'group_column', 'block_column', 'from_column', 'to_column', 'weight_column'}
SOURCE_FIELDS = {'name', 'sha256', 'bytes', 'sheets', 'sheet', 'encoding', 'delimiter',
                 'rows', 'columns', 'xls_values_only', 'formula_handling', 'header_row',
                 'mapping', 'table_kind', 'row_count', 'source_row_numbers', 'selected_headers',
                 'payload_sha256', 'mapping_sha256', 'normalization', 'ordered_ids_sha256', 'join_rule'}


def group_table_source(receipt, group_rows, block_rows=None):
    """Bind a supplemental upload receipt to labels, without asserting ownership.

    Dataset/run ownership is resolved separately by the server. This receipt
    arrives through the client, so its file metadata is not an authentication
    token or proof that the original bytes are still available.
    """
    if not isinstance(receipt, dict) or set(receipt) - SOURCE_FIELDS:
        raise ValueError('Group-table receipt contains unknown metadata or source identity fields')
    required = {'name', 'sha256', 'bytes', 'mapping', 'table_kind', 'row_count',
                'source_row_numbers', 'payload_sha256', 'mapping_sha256', 'ordered_ids_sha256'}
    if not required <= set(receipt) or receipt.get('table_kind') != 'groups':
        raise ValueError('Provide the parsed group-table source receipt')
    try:
        body = json.dumps(receipt, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf8')
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('Group-table receipt must contain finite JSON metadata') from exc
    if len(body) > 1024**2: raise ValueError('Group-table source receipt exceeds 1 MB')
    for key in ('sha256', 'payload_sha256', 'mapping_sha256', 'ordered_ids_sha256'):
        value = receipt[key]
        if not isinstance(value, str) or len(value) != 64 or set(value) - set('0123456789abcdef'):
            raise ValueError('Invalid group-table SHA256 field: ' + key)
    mapping = receipt['mapping']
    if (not isinstance(mapping, dict) or mapping.get('kind') != 'groups' or
            set(mapping) - {'kind', 'sheet', 'header_row', 'id_column', 'group_column', 'block_column'}):
        raise ValueError('Invalid group-table mapping receipt')
    roles = [mapping.get('id_column'), mapping.get('group_column')]
    if block_rows is not None: roles.append(mapping.get('block_column'))
    elif mapping.get('block_column') is not None:
        raise ValueError('Group-table receipt includes blocks but the mapped block rows are missing')
    if any(type(v) is not int or v < 0 for v in roles) or len(set(roles)) != len(roles):
        raise ValueError('Group-table receipt requires distinct mapped columns')
    if type(receipt['bytes']) is not int or not 0 < receipt['bytes'] <= 20*1024**2:
        raise ValueError('Invalid group-table file size')
    name = receipt['name']
    if not isinstance(name, str) or not name or len(name) > 255 or any(ord(c) < 32 for c in name):
        raise ValueError('Invalid group-table file name')
    row_count = receipt['row_count']; row_numbers = receipt['source_row_numbers']; header = mapping.get('header_row', 1)
    if (type(row_count) is not int or row_count != len(group_rows) or not 1 <= row_count <= 20000 or
            type(header) is not int or header < 1 or not isinstance(row_numbers, list) or
            len(row_numbers) != row_count or any(type(i) is not int or i <= header for i in row_numbers) or
            row_numbers != sorted(set(row_numbers))):
        raise ValueError('Group-table receipt row mapping does not match the supplied labels')
    payload = {'group_rows': group_rows}
    if block_rows is not None: payload['block_rows'] = block_rows
    def digest(value):
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                            separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()
    expected = {'payload_sha256': digest(payload), 'mapping_sha256': digest(mapping),
                'ordered_ids_sha256': digest([r['sample_id'] for r in group_rows])}
    if any(receipt[key] != value for key, value in expected.items()):
        raise ValueError('Group-table receipt does not match its mapped labels or column selection; read the table again')
    return copy.deepcopy(receipt)


def read_table(path, config=None):
    cfg = {} if config is None else copy.deepcopy(config)
    if not isinstance(cfg, dict) or set(cfg) - FIELDS:
        raise ValueError('Unknown robustness table mapping')
    kind = cfg.get('kind')
    if kind not in KINDS:
        raise ValueError('Choose regression, features, signals, groups or edges')
    allowed = {'kind', 'sheet', 'header_row'} | ({
        'regression': {'id_column', 'outcome_column', 'predictor_columns', 'covariate_columns'},
        'features': {'id_column', 'value_columns'}, 'signals': {'id_column', 'value_columns'},
        'groups': {'id_column', 'group_column', 'block_column'},
        'edges': {'from_column', 'to_column', 'weight_column'},
    }[kind])
    if set(cfg) - allowed:
        raise ValueError('Mapping contains fields from a different table type')
    p = Path(path)
    if p.stat().st_size > 20 * 1024**2:
        raise ValueError('Robustness tables are limited to 20 MB')
    grid, source = read_grid(p, sheet=cfg.get('sheet'))
    h = cfg.get('header_row', 1)
    if type(h) is not int or h < 1 or h >= len(grid):
        raise ValueError('Choose a header row followed by data')
    headers = [str(v).strip() for v in grid[h-1]]
    physical_rows = [(i, r) for i, r in enumerate(grid[h:], h + 1) if any(str(v).strip() for v in r)]
    rows = [r for _, r in physical_rows]
    if len(rows) > 20000:
        raise ValueError('Limit this analysis table to 20,000 rows')
    chosen = []

    def column(key, optional=False):
        value = cfg.get(key)
        if value is None and optional:
            return None
        if type(value) is not int or not 0 <= value < len(headers):
            raise ValueError('Choose a column for ' + key)
        chosen.append(value)
        return value

    def columns(key, optional=False):
        values = cfg.get(key, [] if optional else None)
        if not isinstance(values, list) or (not optional and not values):
            raise ValueError('Choose columns for ' + key)
        for v in values:
            if type(v) is not int or not 0 <= v < len(headers):
                raise ValueError('Invalid column in ' + key)
        chosen.extend(values)
        names = [headers[v] for v in values]
        if any(not v for v in names) or len(set(names)) != len(names):
            raise ValueError('Selected columns require unique nonempty headers')
        return values, names

    def cell(row, col):
        return str(row[col]).strip() if col < len(row) else ''

    def label(value):
        if not value or len(value) > 200 or any(ord(c) < 32 for c in value):
            raise ValueError('Identifiers and group labels must be nonempty text of at most 200 characters')
        return value

    def number(value, missing=True):
        if value in MISSING and missing:
            return None
        return finite_scalar(value, 'Selected numeric column')

    payload = {}
    if kind == 'edges':
        a, b, w = column('from_column'), column('to_column'), column('weight_column')
        edges, seen = [], set()
        for row in rows:
            left, right = label(cell(row, a)), label(cell(row, b))
            weight = number(cell(row, w), False)
            key = tuple(sorted((left, right)))
            if left == right or key in seen or weight <= 0:
                raise ValueError('Use unique undirected edges with distinct nodes and positive weights')
            seen.add(key)
            edges.append({'from': left, 'to': right, 'weight': weight})
        payload['edges'] = edges
    else:
        ident = column('id_column')
        ids = [label(cell(row, ident)) for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError('Each material or node ID must occur once; repeated observations require a repeated-measures model')
        if kind == 'groups':
            g, b = column('group_column'), column('block_column', True)
            payload['group_rows'] = [{'sample_id': sid, 'group': label(cell(row, g))} for sid, row in zip(ids, rows)]
            if b is not None:
                payload['block_rows'] = [{'sample_id': sid, 'block': label(cell(row, b))} for sid, row in zip(ids, rows)]
        elif kind == 'regression':
            y = column('outcome_column')
            if not headers[y]: raise ValueError('The outcome column requires a nonempty header for the trait name')
            xi, xn = columns('predictor_columns')
            ci, cn = columns('covariate_columns', True)
            payload = {'sample_ids': ids, 'marker_ids': xn, 'genotype': [[number(cell(row, j)) for j in xi] for row in rows],
                       'phenotype': [number(cell(row, y)) for row in rows], 'trait': headers[y],
                       'covariate_names': cn, 'covariates': [[number(cell(row, j)) for j in ci] for row in rows]}
        else:
            vi, vn = columns('value_columns')
            payload = {('node_ids' if kind == 'signals' else 'sample_ids'): ids,
                       ('signals' if kind == 'signals' else 'features'): [[number(cell(row, j)) for j in vi] for row in rows],
                       ('signal_names' if kind == 'signals' else 'feature_names'): vn}
    if len(set(chosen)) != len(chosen):
        raise ValueError('ID, outcome, group and numeric columns must have distinct roles')
    def digest(value):
        return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                        separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()
    source = {**source, 'header_row': h, 'mapping': copy.deepcopy(cfg), 'table_kind': kind,
              'row_count': len(rows), 'source_row_numbers': [i for i, _ in physical_rows],
              'selected_headers': [headers[i] for i in chosen],
              'payload_sha256': digest(payload), 'mapping_sha256': digest(cfg),
              'normalization': 'Outer whitespace trimmed; explicit column roles; blank rows omitted with original row numbers retained; no aggregation or imputation.'}
    if kind != 'edges':
        source['ordered_ids_sha256'] = digest(ids)
        source['join_rule'] = 'Exact normalized material or node IDs; other tables must join by ID, never by file row order.'
    else:
        source['join_rule'] = 'Named undirected node pairs; every endpoint must occur in the signal table.'
    return {'payload': payload, 'source': source}


def graph_from_edges(node_ids, edges):
    """Join by explicit IDs, never by row order; isolated named nodes are retained."""
    if (not isinstance(node_ids, list) or not node_ids or len(node_ids) > 200 or
            any(not isinstance(v, str) or not v.strip() or len(v) > 200 or any(ord(c) < 32 for c in v) for v in node_ids) or
            len(set(node_ids)) != len(node_ids)):
        raise ValueError('Provide unique graph node IDs (at most 200)')
    index = {key: i for i, key in enumerate(node_ids)}
    graph = [[0.0] * len(node_ids) for _ in node_ids]
    seen = set()
    if not isinstance(edges, list) or not edges:
        raise ValueError('Provide an external graph edge table')
    for edge in edges:
        if not isinstance(edge, dict) or set(edge) != {'from', 'to', 'weight'}:
            raise ValueError('Each edge requires from, to and weight')
        a, b, w = edge['from'], edge['to'], edge['weight']
        if not isinstance(a, str) or not isinstance(b, str) or a not in index or b not in index or a == b:
            raise ValueError('Graph edges must join distinct nodes present in the signal table')
        key = tuple(sorted((index[a], index[b])))
        if key in seen or type(w) not in (int, float) or not math.isfinite(w) or w <= 0:
            raise ValueError('Graph edges must be unique with finite positive weights')
        seen.add(key)
        graph[index[a]][index[b]] = graph[index[b]][index[a]] = w
    return graph

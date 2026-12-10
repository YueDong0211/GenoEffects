"""Deterministic dosage LD thinning for genotype-only population structure.

This is a native physical-window greedy algorithm, not a PLINK reproduction.
It never changes the association matrix and never uses phenotypes or P values.
"""
from __future__ import annotations

from collections import deque
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import numpy as np

MAX_PAIRS = 2_000_000  # Runtime bound; not a scientific threshold.
MAX_MARKERS = 100_000  # Native workstation capacity, checked before processing.
REFERENCES = [
    {'title': 'PLINK 2: dosage correlation and LD pruning',
     'url': 'https://www.cog-genomics.org/plink/2.0/ld'},
    {'title': 'PLINK 2: population structure and LD-pruned PCA',
     'url': 'https://www.cog-genomics.org/plink/2.0/strat'},
]


def _integer(value, name, minimum, maximum):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(name + ' must be an integer')
    try:
        number = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError, OverflowError):
        raise ValueError(name + ' must be an integer') from None
    if not number.is_finite() or not minimum <= number <= maximum or number != number.to_integral_value():
        raise ValueError(f'{name} must be an integer between {minimum} and {maximum}')
    return int(number)


def settings(raw=None, sample_n=None):
    """Scientific settings are explicit when enabled; missing config is disabled."""
    if raw is None:
        return {'enabled': False}
    if not isinstance(raw, dict):
        raise ValueError('structure.ld_pruning must be an object')
    unknown = set(raw) - {'enabled', 'window_bp', 'r2', 'min_pair_n', 'max_pairs'}
    if unknown:
        raise ValueError('Unknown structure.ld_pruning settings: ' + ', '.join(sorted(unknown)))
    enabled = raw.get('enabled', False)
    if type(enabled) is not bool:
        raise ValueError('structure.ld_pruning.enabled must be true or false')
    if not enabled:
        return {'enabled': False}
    for key in ('window_bp', 'r2', 'min_pair_n'):
        if key not in raw:
            raise ValueError('Enabled structure LD thinning requires ' + key)
    window = _integer(raw['window_bp'], 'LD window_bp', 1, 2**53 - 1)
    if isinstance(raw['r2'], (bool, np.bool_)):
        raise ValueError('LD r2 must be between zero and one')
    try:
        threshold = float(raw['r2'])
    except (TypeError, ValueError, OverflowError):
        raise ValueError('LD r2 must be between zero and one') from None
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('LD r2 must be between zero and one')
    min_n = _integer(raw['min_pair_n'], 'LD min_pair_n', 3, sample_n or 2**31 - 1)
    budget = _integer(raw.get('max_pairs', MAX_PAIRS), 'LD max_pairs', 1, MAX_PAIRS)
    return {'enabled': True, 'window_bp': window, 'r2': threshold,
            'min_pair_n': min_n, 'max_pairs': budget}


def _coordinates(variant):
    marker = variant.get('marker_id')
    chromosome = variant.get('chromosome')
    if not isinstance(marker, str) or not marker.strip():
        raise ValueError('Structure LD thinning requires nonempty string marker IDs')
    # Sequence identifiers are compared exactly. Aliases belong to the import step.
    if isinstance(chromosome, bool) or chromosome is None:
        raise ValueError('Structure LD thinning requires a chromosome for ' + marker)
    chromosome = str(chromosome).strip()
    if not chromosome or chromosome.lower() in ('nan', 'none', 'na', '.'):
        raise ValueError('Structure LD thinning requires a chromosome for ' + marker)
    position = _integer(variant.get('position'), 'Position for ' + marker, 1, 2**53 - 1)
    return chromosome, position, marker


def pairwise_dosage_r(x, y, min_pair_n):
    """Signed unphased dosage correlation on complete pairs, invariant to units."""
    observed = np.isfinite(x) & np.isfinite(y)
    n = int(observed.sum())
    if n < min_pair_n:
        return None, n, 'insufficient_pair_n'
    a = x[observed].astype(float, copy=True)
    b = y[observed].astype(float, copy=True)
    for v in (a, b):
        # All accepted values are nonnegative allele dosages. Subtraction
        # before scaling preserves small differences around a common offset.
        v -= v.min()
        span = v.max()
        if span == 0:
            return None, n, 'constant_on_overlap'
        v /= span
        v -= v.mean()
        v /= np.linalg.norm(v)
    return float(np.clip(a @ b, -1., 1.)), n, 'estimated'


def pairwise_dosage_r2(x, y, min_pair_n):
    """Return the legacy squared statistic and the same support diagnostics."""
    r, n, status = pairwise_dosage_r(x, y, min_pair_n)
    return (None if r is None else r * r), n, status


def prune(X, variants, eligible, raw_settings, ploidy=2):
    """Return retained mask, canonical per-marker audit, and provenance receipt.

    Eligible markers are scanned by exact chromosome, ascending position, then ID.
    Each marker is compared with retained predecessors inside the physical window;
    the first correlation strictly above the threshold excludes the new marker.
    A pair whose correlation cannot be estimated does not cause exclusion.
    Only one pair of sample vectors is materialized at a time: no m x m LD matrix.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError('LD thinning requires a sample-by-marker matrix')
    n, m = X.shape
    if len(variants) != m:
        raise ValueError('LD marker labels and genotype columns differ')
    keep = np.asarray(eligible)
    if keep.dtype != np.bool_ or keep.shape != (m,):
        raise ValueError('LD eligible mask must be Boolean and match genotype columns')
    keep = keep.copy()
    cfg = settings(raw_settings, n)
    if not cfg['enabled']:
        return keep, [], {'enabled': False}
    if m > MAX_MARKERS:
        raise ValueError(f'Native LD thinning capacity is {MAX_MARKERS} markers; supply an external structure panel')
    for j in range(m):
        column = X[:, j]
        observed = column[np.isfinite(column)]
        if np.isinf(column).any() or np.any(observed < 0) or np.any(observed > ploidy):
            raise ValueError('LD thinning needs dosages between zero and the declared ploidy, or NaN for missing observations')
    ids = [v.get('marker_id') for v in variants]
    if any(not isinstance(v, str) or not v.strip() for v in ids) or len(set(ids)) != m:
        raise ValueError('LD thinning requires unique nonempty string marker IDs')
    coordinates = {j: _coordinates(variants[j]) for j in np.flatnonzero(keep)}
    order = sorted(coordinates, key=coordinates.get)
    records = []
    for j in sorted(np.flatnonzero(~keep), key=lambda j: ids[j]):
        records.append({'marker_id': ids[j], 'chromosome': variants[j].get('chromosome'),
                        'position': variants[j].get('position'), 'status': 'outside_structure_qc_or_panel',
                        'retained': False, 'compared_pair_n': 0, 'unestimable_pair_n': 0,
                        'linked_retained_marker': None, 'pair_n': None, 'r2': None})
    active = deque()
    chromosome_last = None
    pair_count = unestimable_count = 0
    retained_ids = []
    for j in order:
        chromosome, position, marker = coordinates[j]
        if chromosome != chromosome_last:
            active.clear()
            chromosome_last = chromosome
        while active and position - coordinates[active[0]][1] > cfg['window_bp']:
            active.popleft()
        record = {'marker_id': marker, 'chromosome': chromosome, 'position': position,
                  'status': 'retained', 'retained': True, 'compared_pair_n': 0,
                  'unestimable_pair_n': 0, 'linked_retained_marker': None,
                  'pair_n': None, 'r2': None}
        observed = X[:, j][np.isfinite(X[:, j])]
        if len(observed) < 2 or float(np.ptp(observed)) <= 0:
            # Defensive direct-call check; normal integration removes these in QC.
            keep[j] = False
            record.update(status='nonvariable_or_insufficient_observations', retained=False)
            records.append(record)
            continue
        for previous in active:
            if pair_count >= cfg['max_pairs']:
                raise ValueError(f'LD comparison budget ({cfg["max_pairs"]}) exceeded; use a smaller window or an external structure panel. No partial panel was accepted.')
            pair_count += 1
            record['compared_pair_n'] += 1
            r2, pair_n, status = pairwise_dosage_r2(X[:, previous], X[:, j], cfg['min_pair_n'])
            if r2 is None:
                unestimable_count += 1
                record['unestimable_pair_n'] += 1
                continue
            # For retained markers, the strongest evaluated retained neighbor is logged.
            if record['r2'] is None or r2 > record['r2']:
                record.update(linked_retained_marker=ids[previous], pair_n=pair_n, r2=r2)
            if r2 > cfg['r2']:
                keep[j] = False
                record.update(status='excluded_ld', retained=False,
                              linked_retained_marker=ids[previous], pair_n=pair_n, r2=r2)
                break
        if keep[j]:
            active.append(j)
            retained_ids.append(marker)
        records.append(record)
    receipt = {
        'schema': 'oryvia.structure_ld.v1', 'enabled': True,
        'algorithm': 'native_dosage_physical_window_greedy_v1',
        'settings': cfg, 'input_marker_n': m, 'eligible_marker_n': len(order),
        'retained_marker_n': len(retained_ids), 'excluded_ld_n': sum(r['status'] == 'excluded_ld' for r in records),
        'evaluated_pair_n': pair_count, 'unestimable_pair_n': unestimable_count,
        'retained_marker_ids': retained_ids,
        'retained_panel_sha256': hashlib.sha256(json.dumps(retained_ids, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest(),
        'canonical_order': 'exact chromosome identifier, ascending physical position, then marker_id (case-sensitive)',
        'exclusion_rule': 'exclude a new marker when an already retained same-chromosome marker at distance <= window_bp has pairwise-complete dosage r2 > threshold',
        'missingness': 'pairwise complete observed dosage; no imputation for LD; unestimable pairs do not exclude either marker',
        'parameter_provenance': {'window_bp': 'explicit user physical window', 'r2': 'explicit user correlation threshold',
                                 'min_pair_n': 'explicit user minimum common observed samples, at least 3',
                                 'max_pairs': 'computational budget only; budget exhaustion fails without a partial panel'},
        'scope': 'population-structure marker panel only; original association variants and dosage values retained',
        'interpretation': 'reduces redundant local dosage patterns; not causal fine mapping, an LD block definition, or a phenotype-optimized parameter search',
        'implementation': 'native deterministic dosage algorithm; not PLINK indep-pairwise output equivalence or founder filtering',
        'working_memory': 'no dense marker-by-marker matrix; pair computation is O(sample_n), panel audit is O(marker_n)',
        'references': REFERENCES,
    }
    return keep, records, receipt

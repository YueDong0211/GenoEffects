"""Optional plant population summaries and explicit Wright–Fisher scenarios.

These functions do not fit association effects, select GWAS hits, or modify ranks.
All population summaries refer to the supplied biallelic diploid marker panel.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np
from numeric_result import legacy_json_value as _plain

SCHEMA_VERSION = 'oryvia.population_evolution.v1'
MAX_CELLS = 2_000_000
MAX_PAIR_MARKER_EVALUATIONS = 250_000_000
MAX_NJ_SAMPLES = 200
MAX_SIMULATION_STATES = 2_000_000  # Per arm, including generation zero.
MAX_OUTPUT_RECORDS = 1_000_000
REFERENCES = [
    {'id': 'bhatia2013', 'title': 'Estimating and interpreting FST: The impact of rare variants',
     'doi': '10.1101/gr.154831.113', 'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC3759727/'},
    {'id': 'hudson_implementation', 'title': 'scikit-allel: Hudson FST numerator, denominator and ratio of sums',
     'url': 'https://scikit-allel.readthedocs.io/en/stable/stats/fst.html'},
    {'id': 'saitou_nei1987', 'title': 'The neighbor-joining method: a new method for reconstructing phylogenetic trees',
     'doi': '10.1093/oxfordjournals.molbev.a040454',
     'url': 'https://doi.org/10.1093/oxfordjournals.molbev.a040454'},
    {'id': 'wright_fisher_selection', 'title': 'Mathematical Population Genetics: selection and the Wright–Fisher model',
     'url': 'https://www.mabs.at/fileadmin/user_upload/p_mabs/Lecture_Notes_2017'},
    {'id': 'neighbor_joining_implementation', 'title': 'scikit-bio: neighbor joining and negative branch lengths',
     'url': 'https://scikit.bio/docs/latest/generated/skbio.tree.nj.html'},
]
EXTENSIONS = [
    {'id': 'slim5', 'status': 'external_method_catalogue',
     'title': 'SLiM 5: Eco-evolutionary simulations across multiple chromosomes and full genomes',
     'doi': '10.1093/molbev/msaf313', 'url': 'https://messerlab.org/slim/',
     'purpose': 'Forward simulations with linked loci, recombination, explicit mating and demographic models; requires an explicit scenario and a separate SLiM installation.'},
    {'id': 'msprime', 'status': 'external_method_catalogue',
     'title': 'msprime ancestry and mutation simulation',
     'url': 'https://tskit.dev/msprime/docs/stable/ancestry.html',
     'purpose': 'Coalescent or discrete-time backward Wright–Fisher ancestry with specified demography; not an automatic fit of domestication history.'},
]


def _integer(value, name, lo, hi):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be an integer')
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{name} must be an integer') from None
    if not math.isfinite(v) or v != int(v) or not lo <= v <= hi:
        raise ValueError(f'{name} must be an integer in [{lo}, {hi}]')
    return int(v)


def _number(value, name, lo, hi, left_open=False):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be numeric')
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{name} must be numeric') from None
    if not math.isfinite(v) or v > hi or (v <= lo if left_open else v < lo):
        raise ValueError(f'{name} outside its supported range')
    return v


def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f'{name} must be true or false')
    return value


def _labels(values, expected, name, unique=True):
    if isinstance(values, (str, bytes, dict)):
        raise ValueError(f'{name} must be a sequence')
    try:
        labels = list(values)
    except TypeError:
        raise ValueError(f'{name} must be a sequence') from None
    if len(labels) != expected:
        raise ValueError(f'{name} length does not match the matrix')
    if any(not isinstance(x, str) or not x.strip() or len(x) > 512 or
           any(ord(c) < 32 for c in x) for x in labels):
        raise ValueError(f'{name} requires nonempty strings without control characters (maximum 512 characters)')
    if unique and len(set(labels)) != len(labels):
        raise ValueError(f'{name} must be unique')
    return labels


def _population_config(config, marker_n):
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError('population config must be an object')
    unknown = set(config) - {'distance', 'min_pair_n', 'min_group_n', 'nj', 'max_pair_marker_evaluations'}
    if unknown:
        raise ValueError('Unknown population settings: ' + ', '.join(sorted(unknown)))
    metric = config.get('distance', 'dosage')
    if metric not in ('dosage', 'ibs'):
        raise ValueError('distance must be dosage or ibs')
    return {'distance': metric,
            'min_pair_n': _integer(config.get('min_pair_n', 1), 'min_pair_n (markers)', 1, marker_n),
            'min_group_n': _integer(config.get('min_group_n', 2), 'min_group_n (individuals)', 1, 100_000),
            'nj': _boolean(config.get('nj', False), 'nj'),
            'max_pair_marker_evaluations': _integer(config.get('max_pair_marker_evaluations', MAX_PAIR_MARKER_EVALUATIONS),
                                                   'max_pair_marker_evaluations', 1, MAX_PAIR_MARKER_EVALUATIONS)}


def _write_tables(result, outdir, tables, newick=None):
    if outdir is None:
        return result
    directory = Path(outdir)
    directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    for name, rows, columns in tables:
        file = directory / (name + '.tsv')
        with file.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, delimiter='\t', extrasaction='ignore')
            writer.writeheader()
            for row in rows:
                writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                                 if isinstance(value, (dict, list)) else value for key, value in row.items()})
        outputs.append({'file': file.name, 'rows': len(rows), 'format': 'TSV'})
    if newick is not None:
        (directory / 'population_tree.newick').write_text(newick + '\n', encoding='utf-8')
        outputs.append({'file': 'population_tree.newick', 'format': 'Newick'})
    result['outputs'] = outputs + [{'file': 'result.json', 'format': 'JSON'}]
    (directory / 'result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    return result


def _marker_stats(column, marker_id, group, sample_n):
    observed = column[np.isfinite(column)]
    n = int(len(observed))
    hard = (observed == np.floor(observed))
    hard_n = int(hard.sum())
    p = float(observed.sum() / (2 * n)) if n else None
    all_hard = n > 0 and hard_n == n
    return {'marker_id': marker_id, 'group': group, 'sample_n': sample_n,
            'called_n': n, 'missing_n': sample_n - n, 'hardcall_n': hard_n,
            'alt_dosage_sum': float(observed.sum()) if n else None,
            'allele_n': 2 * n, 'alt_frequency': p,
            'minor_allele_frequency': min(p, 1 - p) if p is not None else None,
            'gene_diversity': 2 * p * (1 - p) if p is not None else None,
            'observed_heterozygosity': float(np.mean(observed == 1)) if all_hard else None,
            'hardcall_status': 'all_hardcalls' if all_hard else ('no_observations' if not n else 'continuous_dosage'),
            'status': 'complete' if n else 'no_observations'}


def _group_summary(rows, group, sample_n):
    he = [r['gene_diversity'] for r in rows if r['gene_diversity'] is not None]
    ho = [r['observed_heterozygosity'] for r in rows if r['observed_heterozygosity'] is not None]
    return {'group': group, 'sample_n': sample_n, 'marker_n': len(rows),
            'observed_marker_n': len(he), 'hardcall_marker_n': len(ho),
            'mean_gene_diversity': float(np.mean(he)) if he else None,
            'mean_observed_heterozygosity': float(np.mean(ho)) if ho else None,
            'mean_call_rate': sum(r['called_n'] for r in rows) / (len(rows) * sample_n) if rows and sample_n else None,
            'scope': 'equal-marker average over supplied panel; not genome-wide nucleotide diversity'}


def neighbor_joining(distance_matrix, sample_ids):
    """Native deterministic NJ; preserves signed branch lengths in an unrooted tree.

    Layout coordinates are topological only. They must not be used as genetic
    branch lengths, dates, or an estimate of a common ancestor.
    """
    if np.iscomplexobj(distance_matrix):
        raise ValueError('NJ distances must be real numbers')
    D = np.asarray(distance_matrix, dtype=float)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or not 2 <= len(D) <= MAX_NJ_SAMPLES:
        raise ValueError(f'NJ requires a square distance matrix for 2..{MAX_NJ_SAMPLES} samples')
    labels = _labels(sample_ids, len(D), 'NJ sample_ids')
    if not np.isfinite(D).all() or np.any(D < 0) or not np.allclose(D, D.T, rtol=0, atol=1e-12) or not np.allclose(np.diag(D), 0, rtol=0, atol=1e-12):
        raise ValueError('NJ requires finite symmetric nonnegative distances and a zero diagonal')
    order = sorted(range(len(labels)), key=lambda i: labels[i])
    D = D[np.ix_(order, order)].copy()
    labels = [labels[i] for i in order]
    active = ['s:' + str(i) for i in range(len(labels))]
    nodes = [{'id': key, 'label': label, 'leaf': True} for key, label in zip(active, labels)]
    edges = []
    next_internal = 0

    def edge(a, b, length):
        edges.append({'source': a, 'target': b, 'length': float(length), 'negative': bool(length < 0)})

    while len(active) > 3:
        n = len(active)
        sums = D.sum(axis=1)
        Q = (n - 2) * D - sums[:, None] - sums[None, :]
        Q[np.tril_indices(n)] = np.inf
        i, j = np.unravel_index(int(np.argmin(Q)), Q.shape)
        key = 'i:' + str(next_internal)
        next_internal += 1
        nodes.append({'id': key, 'label': None, 'leaf': False})
        li = .5 * D[i, j] + (sums[i] - sums[j]) / (2 * (n - 2))
        edge(key, active[i], li)
        edge(key, active[j], D[i, j] - li)
        keep = [k for k in range(n) if k not in (i, j)]
        dn = .5 * (D[i, keep] + D[j, keep] - D[i, j])
        new_D = np.zeros((n - 1, n - 1))
        new_D[:-1, :-1] = D[np.ix_(keep, keep)]
        new_D[-1, :-1] = new_D[:-1, -1] = dn
        active = [active[k] for k in keep] + [key]
        D = new_D
    if len(active) == 3:
        root = 'i:' + str(next_internal)
        nodes.append({'id': root, 'label': None, 'leaf': False})
        a = .5 * (D[0, 1] + D[0, 2] - D[1, 2])
        edge(root, active[0], a)
        edge(root, active[1], D[0, 1] - a)
        edge(root, active[2], D[0, 2] - a)
    else:
        # A degree-two serialization/layout node adds no inferred ancestor.
        root = 'i:display'
        nodes.append({'id': root, 'label': None, 'leaf': False, 'display_only': True})
        edge(root, active[0], D[0, 1] / 2)
        edge(root, active[1], D[0, 1] / 2)
    adjacency = {v['id']: [] for v in nodes}
    by_id = {v['id']: v for v in nodes}
    for e in edges:
        adjacency[e['source']].append((e['target'], e['length']))
        adjacency[e['target']].append((e['source'], e['length']))

    def subtree(node, parent=None):
        children = [(n, length) for n, length in adjacency[node] if n != parent]
        if by_id[node]['leaf']:
            return "'" + by_id[node]['label'].replace("'", "''") + "'"
        return '(' + ','.join(subtree(n, node) + ':' + format(length, '.15g') for n, length in children) + ')'

    leaf_order = []

    def visit(node, parent=None):
        if by_id[node]['leaf']:
            leaf_order.append(node)
        for child, _ in adjacency[node]:
            if child != parent:
                visit(child, node)

    visit(root)
    for i, key in enumerate(leaf_order):
        angle = 2 * math.pi * i / len(leaf_order)
        by_id[key].update(x=math.cos(angle), y=math.sin(angle))
    internal = [v['id'] for v in nodes if not v['leaf']]
    lookup = {key: i for i, key in enumerate(internal)}
    L = np.zeros((len(internal), len(internal)))
    B = np.zeros((len(internal), 2))
    for key, i in lookup.items():
        L[i, i] = len(adjacency[key])
        for child, _ in adjacency[key]:
            if child in lookup:
                L[i, lookup[child]] -= 1
            else:
                B[i] += [by_id[child]['x'], by_id[child]['y']]
    xy = np.linalg.solve(L, B)
    for key, i in lookup.items():
        by_id[key].update(x=float(xy[i, 0]), y=float(xy[i, 1]))
    negative_n = sum(e['negative'] for e in edges)
    return {'status': 'complete', 'method': 'neighbor_joining', 'rooted': False,
            'newick': '[&U]' + subtree(root) + ';', 'serialization_node': root,
            'nodes': nodes, 'edges': edges, 'negative_branch_count': negative_n,
            'layout': 'topological circular boundary with harmonic internal coordinates',
            'scope': 'unrooted supplied-marker genetic-distance representation; no divergence dates or species-phylogeny inference',
            'negative_branch_handling': 'signed lengths retained and flagged; no truncation'}


def analyze_population(matrix, sample_ids, marker_ids, groups=None, config=None, outdir=None):
    """Summarize biallelic ALT dosage, optional groups, distances and an NJ tree."""
    try:
        if np.iscomplexobj(matrix):
            raise ValueError('complex genotypes are invalid')
        X = np.asarray(matrix, dtype=float)
    except (TypeError, ValueError):
        raise ValueError('matrix must be a rectangular numeric sample-by-marker array') from None
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1:
        raise ValueError('matrix requires at least two samples and one marker')
    n, m = X.shape
    if X.size > MAX_CELLS or n > 2000:
        raise ValueError(f'Population summary capacity: {MAX_CELLS} cells and 2000 samples')
    if np.isinf(X).any() or np.any(X < 0) or np.any(X > 2):
        raise ValueError('Use diploid ALT dosages in [0,2] and NaN/None for missing values')
    ids = _labels(sample_ids, n, 'sample_ids')
    markers = _labels(marker_ids, m, 'marker_ids')
    cfg = _population_config(config, m)
    if cfg['nj'] and n > MAX_NJ_SAMPLES:
        raise ValueError(f'Native NJ capacity is {MAX_NJ_SAMPLES} samples; no sample truncation is performed')
    if n * (n - 1) // 2 * m > cfg['max_pair_marker_evaluations']:
        raise ValueError('Pairwise-distance work exceeds max_pair_marker_evaluations; supply a justified smaller marker panel')
    if groups is None:
        groups = [None] * n
    elif isinstance(groups, (str, bytes, dict)):
        raise ValueError('groups must be a sequence aligned to sample_ids')
    else:
        try:
            groups = list(groups)
        except TypeError:
            raise ValueError('groups must be a sequence aligned to sample_ids') from None
    if len(groups) != n:
        raise ValueError('groups must have one label per sample')
    for group in groups:
        if group is not None:
            _labels([group], 1, 'group label')
    group_names = sorted({g for g in groups if g is not None})
    # Bound output before constructing all group-pair-by-marker rows.
    if m * (1 + len(group_names) + len(group_names) * (len(group_names) - 1) // 2) + n * (n - 1) // 2 > MAX_OUTPUT_RECORDS:
        raise ValueError('Population result exceeds the native output-record capacity')
    observed = np.isfinite(X)
    all_hard = bool(np.all(X[observed] == np.floor(X[observed])))
    if cfg['distance'] == 'ibs' and not all_hard:
        raise ValueError('IBS requires observed hardcalls 0,1,2; select dosage distance for continuous dosages')
    # Canonical marker order makes arithmetic and result rows independent of upload order.
    marker_order = sorted(range(m), key=lambda j: markers[j])
    summaries = [_marker_stats(X[:, j], markers[j], None, n) for j in marker_order]
    group_rows = []
    group_summaries = []
    by_group = {}
    for group in group_names:
        indices = [i for i, value in enumerate(groups) if value == group]
        rows = [_marker_stats(X[indices, j], markers[j], group, len(indices)) for j in marker_order]
        group_rows.extend(rows)
        group_summaries.append(_group_summary(rows, group, len(indices)))
        by_group[group] = {row['marker_id']: row for row in rows}
    contrasts = []
    fst_summaries = []
    for ga, gb in itertools.combinations(group_names, 2):
        numerators, denominators = [], []
        reasons = {}
        for j in marker_order:
            marker = markers[j]
            a, b = by_group[ga][marker], by_group[gb][marker]
            pa, pb = a['alt_frequency'], b['alt_frequency']
            delta = pa - pb if pa is not None and pb is not None else None
            row = {'marker_id': marker, 'group_a': ga, 'group_b': gb,
                   'called_n_a': a['called_n'], 'called_n_b': b['called_n'],
                   'alt_frequency_a': pa, 'alt_frequency_b': pb,
                   'delta_frequency_a_minus_b': delta, 'absolute_delta_frequency': abs(delta) if delta is not None else None,
                   'hudson_numerator': None, 'hudson_denominator': None, 'hudson_fst': None}
            if a['called_n'] < cfg['min_group_n'] or b['called_n'] < cfg['min_group_n']:
                status = 'insufficient_group_calls'
            elif a['hardcall_status'] != 'all_hardcalls' or b['hardcall_status'] != 'all_hardcalls':
                status = 'continuous_dosage'
            else:
                numerator = (pa - pb) ** 2 - pa * (1 - pa) / (a['allele_n'] - 1) - pb * (1 - pb) / (b['allele_n'] - 1)
                denominator = pa * (1 - pb) + pb * (1 - pa)
                numerators.append(numerator)
                denominators.append(denominator)
                row.update(hudson_numerator=numerator, hudson_denominator=denominator,
                           hudson_fst=numerator / denominator if denominator > 0 else None)
                status = 'estimated' if denominator > 0 else 'zero_between_group_diversity'
            row['fst_status'] = status
            reasons[status] = reasons.get(status, 0) + 1
            contrasts.append(row)
        numerator_sum = math.fsum(numerators)
        denominator_sum = math.fsum(denominators)
        fst_summaries.append({'group_a': ga, 'group_b': gb, 'marker_n': m,
                              'eligible_marker_n': len(numerators),
                              'positive_denominator_marker_n': sum(d > 0 for d in denominators),
                              'numerator_sum': numerator_sum, 'denominator_sum': denominator_sum,
                              'hudson_fst': numerator_sum / denominator_sum if denominator_sum > 0 else None,
                              'status': 'estimated' if denominator_sum > 0 else 'unavailable',
                              'marker_status_counts': reasons,
                              'aggregation': 'ratio_of_sums', 'negative_values_retained': True})
    distance = np.full((n, n), np.nan)
    pair_n = np.zeros((n, n), dtype=int)
    records = []
    for i in range(n):
        ni = int(observed[i].sum())
        pair_n[i, i] = ni
        distance[i, i] = 0 if ni >= cfg['min_pair_n'] else np.nan
        for j in range(i + 1, n):
            overlap = observed[i] & observed[j]
            count = int(overlap.sum())
            pair_n[i, j] = pair_n[j, i] = count
            valid = count >= cfg['min_pair_n']
            value = float(math.fsum((np.abs(X[i, overlap] - X[j, overlap]) / 2).tolist()) / count) if valid else None
            if valid:
                distance[i, j] = distance[j, i] = value
            records.append({'sample_a': ids[i], 'sample_b': ids[j], 'distance': value,
                            'pair_n': count, 'status': 'estimated' if valid else 'insufficient_pair_n'})
    tree = {'status': 'not_requested', 'newick': None, 'nodes': [], 'edges': [], 'negative_branch_count': 0}
    if cfg['nj']:
        if not np.isfinite(distance).all():
            tree['status'] = 'unavailable_incomplete_distances'
        else:
            tree = neighbor_joining(distance, ids)
    warnings = []
    if not all_hard:
        warnings.append({'code': 'continuous_dosage', 'message': 'Observed heterozygosity and Hudson FST are unavailable for group–marker cells containing non-hardcall dosages; frequencies remain descriptive dosage estimates.'})
    if any(r['status'] != 'estimated' for r in records):
        warnings.append({'code': 'incomplete_distances', 'message': 'Some sample pairs have fewer jointly observed markers than min_pair_n; their distance is missing.'})
    if tree['negative_branch_count']:
        warnings.append({'code': 'negative_nj_branches', 'message': 'NJ produced negative branch lengths; signed values are retained in edges and Newick.'})
    hash_input = X.copy()
    hash_input[np.isnan(hash_input)] = np.nan
    digest = hashlib.sha256(hash_input.astype('<f8').tobytes() + json.dumps([ids, markers, groups], ensure_ascii=False).encode('utf-8')).hexdigest()
    result = _plain({'status': 'complete', 'schema_version': SCHEMA_VERSION, 'analysis': 'population', 'config': cfg,
                     'input': {'sample_n': n, 'marker_n': m, 'labelled_sample_n': sum(g is not None for g in groups),
                               'group_n': len(group_names), 'missing_cell_n': int((~observed).sum()),
                               'genotype_scale': 'diploid_biallelic_alt_dosage_0_to_2', 'all_observed_hardcalls': all_hard,
                               'matrix_and_labels_sha256': digest},
                     'panel_summary': _group_summary(summaries, None, n),
                     'marker_summary': summaries, 'group_marker_summary': group_rows, 'group_summary': group_summaries,
                     'frequency_contrasts': contrasts, 'fst_summary': fst_summaries,
                     'distances': {'sample_ids': ids, 'matrix': distance, 'pair_n': pair_n, 'records': records,
                                   'metric': cfg['distance'], 'formula': 'mean_over_joint_calls(abs(dosage_i-dosage_j)/2)',
                                   'minimum_joint_marker_n': min(row['pair_n'] for row in records),
                                   'maximum_joint_marker_n': max(row['pair_n'] for row in records),
                                   'missingness': 'pairwise_complete_no_imputation'},
                     'tree': tree, 'warnings': warnings, 'references': REFERENCES[:3] + [REFERENCES[4]], 'outputs': [],
                     'software': {'numpy': np.__version__, 'implementation': SCHEMA_VERSION},
                     'interpretation': {'diversity': 'supplied-marker-panel diversity, affected by marker ascertainment; not genome-wide nucleotide diversity',
                                        'fst': 'pairwise allele-count Hudson estimate; sampling, inbreeding, relatedness, admixture and marker ascertainment affect interpretation; no selection-test or demographic-date claim',
                                        'frequencies': 'ALT allele identity is defined by the input; ALT is not assumed ancestral, derived or favorable'}})
    stat_cols = ['marker_id', 'group', 'sample_n', 'called_n', 'missing_n', 'hardcall_n', 'allele_n', 'alt_dosage_sum', 'alt_frequency', 'minor_allele_frequency', 'gene_diversity', 'observed_heterozygosity', 'hardcall_status', 'status']
    tables = [('population_markers', result['marker_summary'], stat_cols),
              ('population_group_markers', result['group_marker_summary'], stat_cols),
              ('population_groups', result['group_summary'], ['group', 'sample_n', 'marker_n', 'observed_marker_n', 'hardcall_marker_n', 'mean_gene_diversity', 'mean_observed_heterozygosity', 'mean_call_rate', 'scope']),
              ('population_frequency_contrasts', result['frequency_contrasts'], ['marker_id', 'group_a', 'group_b', 'called_n_a', 'called_n_b', 'alt_frequency_a', 'alt_frequency_b', 'delta_frequency_a_minus_b', 'absolute_delta_frequency', 'hudson_numerator', 'hudson_denominator', 'hudson_fst', 'fst_status']),
              ('population_fst', result['fst_summary'], ['group_a', 'group_b', 'marker_n', 'eligible_marker_n', 'positive_denominator_marker_n', 'numerator_sum', 'denominator_sum', 'hudson_fst', 'status', 'marker_status_counts', 'aggregation', 'negative_values_retained']),
              ('population_distances', result['distances']['records'], ['sample_a', 'sample_b', 'distance', 'pair_n', 'status']),
              ('population_tree_nodes', result['tree']['nodes'], ['id', 'label', 'leaf', 'x', 'y', 'display_only']),
              ('population_tree_edges', result['tree']['edges'], ['source', 'target', 'length', 'negative'])]
    return _write_tables(result, outdir, tables, tree.get('newick'))


def selection_frequency(p, s, h):
    """Exact viability-selection step: aa=1, Aa=1+h*s, AA=1+s."""
    s = _number(s, 's', -1, 100, left_open=True)
    h = _number(h, 'h', 0, 1)
    if np.iscomplexobj(p):
        raise ValueError('allele frequencies must be real numbers')
    p = np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1):
        raise ValueError('allele frequencies must lie in [0,1]')
    # This positive-term form is stable even when s approaches -1.
    aa = (1 - p) ** 2
    Aa = 2 * p * (1 - p) * (1 + h * s)
    AA = p ** 2 * (1 + s)
    updated = (AA + .5 * Aa) / (aa + Aa + AA)
    return np.clip(updated, 0, 1)  # Roundoff only; valid fitnesses imply [0,1].


def _simulation_config(config):
    if not isinstance(config, dict):
        raise ValueError('simulation config must be an object')
    required = {'p0', 'N', 'generations', 'replicates', 's', 'h', 'seed'}
    unknown = set(config) - required - {'bottleneck', 'quantiles', 'keep_trajectories'}
    if unknown or required - set(config):
        raise ValueError('Simulation settings missing or unknown: ' + ', '.join(sorted(unknown | (required - set(config)))))
    cfg = {'p0': _number(config['p0'], 'p0', 0, 1),
           'N': _integer(config['N'], 'N (diploid individuals)', 1, 100_000_000),
           'generations': _integer(config['generations'], 'generations', 1, 10_000),
           'replicates': _integer(config['replicates'], 'replicates', 2, 100_000),
           's': _number(config['s'], 's', -1, 100, left_open=True),
           'h': _number(config['h'], 'h', 0, 1),
           'seed': _integer(config['seed'], 'seed', 0, 2**32 - 1),
           'keep_trajectories': _boolean(config.get('keep_trajectories', False), 'keep_trajectories')}
    if (cfg['generations'] + 1) * cfg['replicates'] > MAX_SIMULATION_STATES:
        raise ValueError(f'Simulation capacity is {MAX_SIMULATION_STATES} generation-by-replicate states per arm')
    quantiles = config.get('quantiles', [.05, .5, .95])
    if not isinstance(quantiles, (list, tuple)) or not 1 <= len(quantiles) <= 9:
        raise ValueError('quantiles must contain 1..9 probabilities')
    quantiles = [_number(q, 'quantile', 0, 1) for q in quantiles]
    if quantiles != sorted(set(quantiles)):
        raise ValueError('quantiles must be strictly increasing without duplicates')
    cfg['quantiles'] = quantiles
    bottleneck = config.get('bottleneck')
    if bottleneck is not None:
        if not isinstance(bottleneck, dict) or set(bottleneck) != {'start', 'end', 'N'}:
            raise ValueError('bottleneck requires exactly start, end and N')
        bottleneck = {'start': _integer(bottleneck['start'], 'bottleneck.start', 1, cfg['generations']),
                      'end': _integer(bottleneck['end'], 'bottleneck.end', 1, cfg['generations']),
                      'N': _integer(bottleneck['N'], 'bottleneck.N', 1, cfg['N'])}
        if bottleneck['end'] < bottleneck['start']:
            raise ValueError('bottleneck.end must be at least bottleneck.start')
    cfg['bottleneck'] = bottleneck
    return cfg


def _event_limits(count, replicates):
    """Equal-tailed, pointwise 95% Monte Carlo interval by binomial inversion."""
    from scipy.special import betaincinv
    tail = 0.025
    if count == 0:
        return 0., -math.expm1(math.log(tail) / replicates)
    if count == replicates:
        return math.exp(math.log(tail) / replicates), 1.
    return (float(betaincinv(count, replicates-count+1, tail)),
            float(betaincinv(count+1, replicates-count, 1.-tail)))


def simulate_domestication(config, outdir=None):
    """Seeded single-locus diploid Wright–Fisher selection and neutral control."""
    cfg = _simulation_config(config)
    generations, replicates = cfg['generations'], cfg['replicates']
    N = cfg['N']
    # Nearest realizable count, with exact half ties rounded up; receipt exposes it.
    initial_count = int(math.floor(2 * N * cfg['p0'] + .5))
    realized_p0 = initial_count / (2 * N)
    schedule = [{'generation': t, 'N': cfg['bottleneck']['N']
                 if cfg['bottleneck'] and cfg['bottleneck']['start'] <= t <= cfg['bottleneck']['end'] else N}
                for t in range(generations + 1)]
    children = np.random.SeedSequence(cfg['seed']).spawn(2)
    trajectory_summary, endpoints, exported_paths = [], [], []
    stream_receipts = []
    sampled_event_intervals = {}
    for arm, s, child in zip(('selected', 'neutral'), (cfg['s'], 0.), children):
        rng = np.random.Generator(np.random.PCG64(child))
        stream_receipts.append({'arm': arm, 'spawn_key': list(child.spawn_key), 'bit_generator': 'PCG64'})
        paths = np.empty((generations + 1, replicates), dtype=float)
        paths[0] = realized_p0
        for t in range(1, generations + 1):
            p_selected = selection_frequency(paths[t - 1], s, cfg['h'])
            copies = 2 * schedule[t]['N']
            paths[t] = rng.binomial(copies, p_selected) / copies
        for t, values in enumerate(paths):
            loss_n, fixed_n = int(np.sum(values == 0)), int(np.sum(values == 1))
            variance = float(values.var(ddof=1))
            loss, fixed = loss_n / replicates, fixed_n / replicates
            row = {'arm': arm, 'generation': t, 'N': schedule[t]['N'],
                   'replicates': replicates, 'mean': float(values.mean()), 'variance': variance,
                   'mean_monte_carlo_se': math.sqrt(variance / replicates),
                   'quantiles': [{'probability': q, 'value': float(v)}
                                 for q, v in zip(cfg['quantiles'], np.quantile(values, cfg['quantiles'], method='linear'))],
                   'loss_n': loss_n, 'fixed_n': fixed_n, 'loss_probability': loss, 'fixation_probability': fixed,
                   'loss_monte_carlo_se': math.sqrt(loss * (1 - loss) / replicates),
                   'fixation_monte_carlo_se': math.sqrt(fixed * (1 - fixed) / replicates)}
            structural = t == 0 or initial_count in (0, 2*N)
            row['event_interval_method'] = 'known_from_initial_state' if structural else 'pointwise_clopper_pearson_95'
            for event, count in [('loss', loss_n), ('fixation', fixed_n)]:
                if structural:
                    limits = (count/replicates, count/replicates)
                else:
                    if count not in sampled_event_intervals:
                        sampled_event_intervals[count] = _event_limits(count, replicates)
                    limits = sampled_event_intervals[count]
                row[event+'_mc_lower95'], row[event+'_mc_upper95'] = limits
            trajectory_summary.append(row)
        endpoints.append(dict(trajectory_summary[-1]))
        if cfg['keep_trajectories']:
            exported_paths.append({'arm': arm, 'generation_by_replicate': paths.tolist()})
    deterministic = [{'generation': 0, 'frequency': realized_p0}]
    for t in range(1, generations + 1):
        deterministic.append({'generation': t, 'frequency': float(selection_frequency(deterministic[-1]['frequency'], cfg['s'], cfg['h']))})
    # Exact neutral moments for the specified finite-population size schedule.
    survival_heterozygosity = 1.
    neutral_moments = []
    for row in schedule:
        if row['generation']:
            survival_heterozygosity *= 1 - 1 / (2 * row['N'])
        neutral_moments.append({'generation': row['generation'], 'mean': realized_p0,
                                'variance': realized_p0 * (1 - realized_p0) * (1 - survival_heterozygosity)})
    result = {'status': 'complete', 'schema_version': SCHEMA_VERSION, 'analysis': 'domestication_scenario',
              'config': cfg,
              'initial_state': {'requested_p0': cfg['p0'], 'allele_count': initial_count, 'allele_n': 2 * N,
                                'realized_p0': realized_p0, 'rounding': 'nearest allele count; half ties upward'},
              'schedule': schedule, 'trajectory_summary': trajectory_summary, 'endpoint_summary': endpoints,
              'deterministic_selection': deterministic, 'neutral_analytic_moments': neutral_moments,
              'trajectories': exported_paths, 'random_streams': stream_receipts,
              'formulas': {'fitness': 'w_aa=1; w_Aa=1+h*s; w_AA=1+s',
                           'selection': 'p*= [p^2(1+s)+p(1-p)(1+h*s)] / [(1-p)^2+2p(1-p)(1+h*s)+p^2(1+s)]',
                           'drift': 'K_(t+1)~Binomial(2N_(t+1),p*); p_(t+1)=K_(t+1)/(2N_(t+1))',
                           'conditional_variance': 'Var[p_(t+1)|p_t]=p*(1-p*)/(2N_(t+1))',
                           'neutral_variance': 'Var[p_t]=p0(1-p0){1-product_(u=1..t)[1-1/(2N_u)]}'},
              'model': {'locus_n': 1, 'ploidy': 2, 'mating': 'random_mating', 'generation_structure': 'discrete_nonoverlapping',
                        'mutation': False, 'migration': False, 'linkage': False, 'selfing': False,
                        'size_meaning': 'idealized Wright–Fisher population size; not automatically equal to census size in real plants',
                        'role': 'parameterized scenario comparison, not reconstruction or inference of historical domestication',
                        'event_interval_meaning': 'Pointwise Monte Carlo uncertainty for one event, arm and generation under fixed scenario parameters. Initial and absorbing states are deterministic.',
                        'quantile_meaning': 'distribution across replicate trajectories; not posterior or confidence intervals',
                        'deterministic_meaning': 'selection recursion without drift, not the mean of stochastic selected trajectories'},
              'software': {'numpy': np.__version__, 'rng': 'PCG64 with SeedSequence-spawned independent arms'},
              'references': [REFERENCES[3]], 'extensions': EXTENSIONS, 'outputs': []}
    tables = [('domestication_trajectories_summary', trajectory_summary, list(trajectory_summary[0])),
              ('domestication_endpoints', endpoints, list(endpoints[0])),
              ('domestication_population_schedule', schedule, ['generation', 'N']),
              ('domestication_deterministic_selection', deterministic, ['generation', 'frequency']),
              ('domestication_neutral_moments', neutral_moments, ['generation', 'mean', 'variance'])]
    return _write_tables(result, outdir, tables)

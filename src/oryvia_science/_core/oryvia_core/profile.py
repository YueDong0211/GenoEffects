"""Data profile for the Harness: marker and phenotype distributions, and population structure.

Population structure uses the Tracy-Widom test on the eigenvalues of the standardised
genotype relationship matrix (Patterson N, Price AL, Reich D (2006) Population structure
and eigenanalysis. PLoS Genet 2:e190. doi:10.1371/journal.pgen.0020190). The number of
significant eigenvalues becomes the recommended number of principal components.
Markers are read at evenly spaced places through the whole file in every format and
orientation, so the result does not depend on how the file is laid out.
The profile never reads association results.
"""
from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

from . import mixed

from .intake import (ENCODINGS, PED_MISSING, _delimiter, _is_missing, _nucleotide_alleles, _ped_calls, _text,
                     iter_rows, sample_rows, spaced_indices, spaced_lines, vcf_genotypes)

PROFILE_MARKERS = 5000
KINSHIP_PAIR_THRESHOLD = 0.125   # the same software threshold as plan.py
TW1_CRITICAL = {0.05: 0.9793, 0.01: 2.0234}   # upper quantiles of the Tracy-Widom (beta = 1) law
MAX_COMPONENTS = 10


def _histogram(values, edges):
    counts, _ = np.histogram(values, bins=edges)
    return {'edges': [float(e) for e in edges], 'counts': [int(c) for c in counts]}


def _matrix_sample(card, phenotype_ids, companions=None):
    """Up to PROFILE_MARKERS markers spread evenly over the genotype file.

    Returns (sample ids, samples x markers float array with NaN = missing, selection receipt),
    or (None, None, None) when the format cannot be profiled.
    """
    layout = card.get('layout') or {}
    encoding = (card.get('encoding') or {}).get('encoding')
    fmt, path = card['format'], card['path']
    companions = companions or {}
    if fmt == 'vcf':
        fields = card.get('declared_fields') or []
        field = 'DS' if fields == ['DS'] else 'GT'
        return vcf_genotypes(path, None, PROFILE_MARKERS, field, 2)
    if fmt == 'plink_bed':
        if not companions.get('plink_bim') or not companions.get('plink_fam'):
            return None, None, None
        return _bed_sample(path, companions['plink_bim'], companions['plink_fam'])
    if fmt == 'plink_ped':
        return _ped_sample(path)
    if fmt not in ('table', 'hapmap', 'plink_raw') or encoding is None:
        return None, None, None
    scale, offset = (1.0, 0.0) if encoding == 'nucleotide' else ENCODINGS[encoding][2]
    if layout.get('orientation') == 'markers_by_samples':
        with _text(path) as f:
            first = next((line for line in f if line.strip() and not line.startswith('##')), '')
        delimiter = _delimiter(first)
        header = first.rstrip('\r\n')
        start = layout['first_value_column']

        def split(line):
            line = line.rstrip('\r\n')
            return line.split() if delimiter is None else next(csv.reader([line], delimiter=delimiter))
        ids = [c.strip() for c in split(header)][start:]

        def keep(line):
            return bool(line.strip()) and line.rstrip('\r\n') != header and not line.startswith('##')

        def parse(line):
            cells = [c.strip() for c in split(line)]
            return np.asarray(_convert(cells[start:], encoding, scale, offset), dtype=float) if len(cells) == len(ids) + start else None
        columns, receipt = spaced_lines(path, PROFILE_MARKERS, keep, parse)
        x = np.array(columns, dtype=float).T if columns else None
        return ids, x, receipt
    rows = iter_rows(path)
    header = next(rows)
    id_col = layout.get('id_column', 0)
    start = layout.get('first_value_column') or 1
    value_cols = [j for j in range(start, len(header)) if j != id_col]
    picked = [value_cols[i] for i in spaced_indices(len(value_cols), PROFILE_MARKERS)]
    ids = []
    if encoding == 'nucleotide':
        # Counted allele per marker needs every sample first: tally on one pass, convert on a second.
        tallies = [Counter() for _ in picked]
        for row in rows:
            ids.append(row[id_col])
            for k, j in enumerate(picked):
                alleles = _nucleotide_alleles(row[j]) if j < len(row) else None
                if alleles:
                    tallies[k].update(alleles)
        counted = []
        for tally in tallies:
            if not tally or len(tally) > 2:
                counted.append(None)
            else:
                counted.append(sorted(tally.items(), key=lambda kv: (kv[1], kv[0]))[0][0])
        rows_out = []
        second = iter_rows(path)
        next(second)
        for row in second:
            cells = []
            for k, j in enumerate(picked):
                alleles = _nucleotide_alleles(row[j]) if j < len(row) else None
                cells.append(math.nan if not alleles or counted[k] is None else float(alleles.count(counted[k])))
            rows_out.append(np.asarray(cells, dtype=float))
    else:
        rows_out = []
        for row in rows:
            ids.append(row[id_col])
            cells = [row[j] if j < len(row) else '' for j in picked]
            rows_out.append(np.asarray(_convert(cells, encoding, scale, offset), dtype=float))
    receipt = {'method': 'evenly spaced columns', 'columns': len(value_cols), 'lines_read': len(picked)}
    if not rows_out:
        return ids, None, receipt
    x = np.vstack(rows_out)
    return ids, x, receipt


def _bed_sample(bed, bim, fam):
    """Evenly spaced variants of a SNP-major PLINK .bed file, read by seeking (copies of A1)."""
    ids = [row[1] for row in iter_rows(fam)]
    total = sum(1 for _ in iter_rows(bim))
    n, width = len(ids), (len(ids) + 3) // 4
    lookup = np.array([2.0, np.nan, 1.0, 0.0])
    picked = spaced_indices(total, PROFILE_MARKERS)
    columns = []
    with open(bed, 'rb') as f:
        if f.read(3) != b'\x6c\x1b\x01':
            return None, None, None
        for k in picked:
            f.seek(3 + k * width)
            raw = np.frombuffer(f.read(width), dtype=np.uint8)
            if raw.size != width:
                break
            codes = np.stack([(raw >> s) & 3 for s in (0, 2, 4, 6)], axis=1).reshape(-1)[:n]
            columns.append(lookup[codes])
    x = np.array(columns, dtype=float).T if columns else None
    return ids, x, {'method': 'evenly spaced variants of the .bed file', 'variants': total, 'lines_read': len(columns)}


def _ped_sample(ped):
    """Evenly spaced markers of a PLINK .ped file (copies of the less frequent allele)."""
    rows = list(iter_rows(ped))
    if not rows:
        return None, None, None
    markers = len(' '.join(rows[0][6:]).split()) // 2
    picked = spaced_indices(markers, PROFILE_MARKERS)
    ids, calls = [], []
    for line, row in enumerate(rows, 1):
        ids.append(row[1])
        tokens = _ped_calls(row, markers, Path(ped).name, line)
        calls.append([(tokens[2 * k], tokens[2 * k + 1]) for k in picked])
    columns = []
    for j in range(len(picked)):
        pairs = [c[j] for c in calls]
        tally = Counter(a for pair in pairs if PED_MISSING.isdisjoint(pair) for a in pair)
        if not tally or len(tally) > 2:
            columns.append([math.nan] * len(pairs))
            continue
        counted = sorted(tally.items(), key=lambda kv: (kv[1], kv[0]))[0][0]
        columns.append([math.nan if not PED_MISSING.isdisjoint(pair) else float(pair.count(counted)) for pair in pairs])
    x = np.array(columns, dtype=float).T if columns else None
    return ids, x, {'method': 'evenly spaced markers of the .ped file', 'markers': markers, 'lines_read': len(picked)}


def _convert(cells, encoding, scale, offset):
    if encoding == 'nucleotide':
        parsed = [_nucleotide_alleles(c) for c in cells]
        tally = {}
        for a in parsed:
            if a:
                for b in a:
                    tally[b] = tally.get(b, 0) + 1
        if not tally or len(tally) > 2:
            return [math.nan] * len(cells)
        counted = sorted(tally.items(), key=lambda kv: (kv[1], kv[0]))[0][0]
        return [math.nan if not a else float(a.count(counted)) for a in parsed]
    out = []
    for c in cells:
        if _is_missing(c):
            out.append(math.nan)
        else:
            try:
                out.append(float(c) * scale + offset)
            except ValueError:
                out.append(math.nan)
    return out


def tracy_widom(eigenvalues, alpha=0.01):
    """Sequential Tracy-Widom tests (Patterson, Price and Reich 2006, PLoS Genet 2:e190).

    The input is the spectrum of the sample relationship matrix of column-centred genotypes.
    Centring spends one degree of freedom, so m samples give m' = m - 1 non-zero eigenvalues;
    Patterson et al. treat them as coming from an (m - 1) x (m - 1) Wishart matrix. For the
    eigenvalues still under test (m' of them, sum S1, sum of squares S2):
        n' = (m + 1) S1^2 / ((m - 1) S2 - S1^2)        effective number of markers, m = m' + 1
        l  = m' * lambda_1 / S1                         normalised largest eigenvalue
        mu = (sqrt(n' - 1) + sqrt(m'))^2 / n'
        sigma = (sqrt(n' - 1) + sqrt(m')) / n' * (1/sqrt(n' - 1) + 1/sqrt(m'))^(1/3)
        x  = (l - mu) / sigma, compared with the Tracy-Widom (beta = 1) upper quantile.
    After a significant eigenvalue it is removed and the test repeats on the rest (m' - 1).
    """
    lam = np.sort(np.asarray(eigenvalues, dtype=float))[::-1]
    lam = lam[lam > lam.max() * 1e-10] if lam.size else lam
    tests = []
    for i in range(min(MAX_COMPONENTS + 1, lam.size - 2)):
        rest = lam[i:]
        m_prime = rest.size            # non-zero eigenvalues still under test
        m = m_prime + 1                # samples they come from
        s1, s2 = rest.sum(), (rest ** 2).sum()
        denominator = (m - 1) * s2 - s1 ** 2
        if denominator <= 0:
            break
        n_eff = (m + 1) * s1 ** 2 / denominator
        if n_eff <= 1:
            break
        ell = m_prime * rest[0] / s1
        a, b = math.sqrt(n_eff - 1), math.sqrt(m_prime)
        mu = (a + b) ** 2 / n_eff
        sigma = (a + b) / n_eff * (1 / a + 1 / b) ** (1 / 3)
        x = (ell - mu) / sigma
        tests.append({'component': i + 1, 'statistic': float(x), 'effective_markers': float(n_eff),
                      'eigenvalues_tested': int(m_prime), 'significant': bool(x > TW1_CRITICAL[alpha])})
    k = 0
    for test in tests:
        if not test['significant']:
            break
        k += 1
    return min(k, MAX_COMPONENTS), tests


def _kinship_profile(raw, ploidy):
    """Cryptic relatedness: VanRaden kinship (mean diagonal 1) and the pairs at or above the threshold.

    raw: samples x markers dosages with NaN for missing. Uses the same kinship code as the mixed model,
    with a 0.2 marker missing-rate limit. Returns None when the data are too small.
    """
    if raw.shape[0] < 3 or raw.shape[1] < 20:
        return None
    try:
        kinship, receipt = mixed.vanraden_kinship(lambda a, b: raw[:, a:b], raw.shape[0], raw.shape[1], ploidy, 0.2, block=512)
        k0 = mixed.normalise_kinship(kinship)
    except ValueError:
        return None
    off = k0[np.triu_indices(k0.shape[0], 1)]
    # Unrelated pairs scatter about 1/sqrt(m) around zero, so with few markers the fixed threshold would
    # flag noise. The effective threshold is the larger of the fixed value and 5/sqrt(m).
    threshold = max(KINSHIP_PAIR_THRESHOLD, 5.0 / math.sqrt(max(1, receipt['markers_used'])))
    return {'samples': int(k0.shape[0]), 'markers_used': receipt['markers_used'],
            'max_offdiagonal': float(off.max()) if off.size else None,
            'pairs_at_or_above_threshold': int(np.sum(off >= threshold)),
            'threshold': float(threshold), 'threshold_fixed': KINSHIP_PAIR_THRESHOLD,
            'threshold_rule': 'max(0.125, 5 / sqrt(markers used)): unrelated pairs scatter about 1/sqrt(m)',
            'threshold_source': 'oryvia_default',
            'scale': 'VanRaden 2008 method 1, normalised to mean diagonal 1'}


MODIFIED_Z_LIMIT = 3.5     # |M| above this is flagged (Iglewicz and Hoaglin, 1993; Leys et al., 2013)
MODIFIED_Z_SCALE = 0.6745  # makes MAD comparable with the SD of a normal sample
TUKEY_FENCE = 3.0          # far-out fences at 3 x IQR, used only when MAD is 0
FLAG_NOTES = {
    'modified_z_gt_3_5': 'Values whose modified z is above 3.5 in absolute value are flagged for a look. Nothing is removed.',
    'tukey_3_iqr': 'MAD is 0: values beyond Tukey fences at 3 x IQR are flagged for a look. Nothing is removed.',
    'none': 'MAD and IQR are both 0 (most values are identical), so no value can be judged extreme and none is flagged. '
            'Nothing is removed.',
}


def trait_outlier_flags(values):
    """Values to look at in one trait, by a robust rule. The flag is a prompt; no value is removed.

    Modified z (Iglewicz and Hoaglin, 1993): M = 0.6745 (x - median) / MAD, flagged when |M| > 3.5 (Leys et al., 2013,
    doi:10.1016/j.jesp.2013.03.013). The mean and SD are not used: with them |z| cannot exceed (n - 1)/sqrt(n), and the
    extreme values inflate the SD they are measured against. When MAD is 0, Tukey's fences at 3 x IQR are used; when IQR
    is 0 as well, nothing is flagged.
    """
    x = np.asarray(values, dtype=float)
    median = float(np.median(x))
    mad = float(np.median(np.abs(x - median)))
    if mad > 0:
        rule = 'modified_z_gt_3_5'
        flagged = np.abs(MODIFIED_Z_SCALE * (x - median) / mad) > MODIFIED_Z_LIMIT
    else:
        q1, q3 = (float(q) for q in np.percentile(x, [25, 75]))
        if q3 - q1 > 0:
            rule = 'tukey_3_iqr'
            flagged = (x < q1 - TUKEY_FENCE * (q3 - q1)) | (x > q3 + TUKEY_FENCE * (q3 - q1))
        else:
            rule = 'none'
            flagged = np.zeros(x.size, dtype=bool)
    return {'flagged_n': int(flagged.sum()), 'flag_rule': rule, 'flag_rule_note': FLAG_NOTES[rule],
            'median': median, 'mad': mad}


def profile(dataset):
    files = {c['role']: c for c in dataset['files']}
    genotype, phenotype = files.get('genotype'), files.get('phenotype')
    out = {'genotype': None, 'phenotype': None, 'structure': None, 'kinship': None}
    if phenotype and phenotype.get('traits'):
        rows = list(sample_rows(phenotype))
        traits = []
        for trait in phenotype['traits']:
            j = trait['column']
            values = []
            for r in rows[1:]:
                if j < len(r) and not _is_missing(r[j]):
                    try:
                        values.append(float(r[j]))
                    except ValueError:
                        pass
            v = np.array(values)
            if v.size < 3:
                continue
            # Mean, SD, skewness and the largest |z| are descriptive only; the flag uses the median and MAD.
            mean, sd = float(v.mean()), float(v.std(ddof=1))
            z = (v - mean) / sd if sd > 0 else np.zeros_like(v)
            skew = float((z ** 3).mean())
            edges = np.linspace(v.min(), v.max(), 16) if v.max() > v.min() else np.array([v.min() - .5, v.max() + .5])
            traits.append({'name': trait['name'], 'n': int(v.size), 'mean': mean, 'sd': sd, 'skewness': skew,
                           'max_abs_z': float(np.abs(z).max()), **trait_outlier_flags(v),
                           'histogram': _histogram(v, edges)})
        out['phenotype'] = traits
    if genotype:
        pheno_ids = set()
        if phenotype and phenotype.get('layout'):
            col = phenotype['layout']['id_column']
            pheno_ids = {r[col] for r in list(sample_rows(phenotype))[1:] if col < len(r)}
        ids, x, selection = _matrix_sample(genotype, pheno_ids, dataset.get('companions'))
        if x is not None and x.size:
            x = x[:, ~np.all(np.isnan(x), axis=0)]   # drop markers with no call at all
            ploidy = (genotype.get('encoding') or {}).get('ploidy') or 2
            missing = np.isnan(x).mean(axis=0)
            p = np.nanmean(x, axis=0) / ploidy
            maf = np.minimum(p, 1 - p)
            out['genotype'] = {'markers_profiled': int(x.shape[1]), 'samples': int(x.shape[0]), 'selection': selection,
                               'maf': _histogram(maf[np.isfinite(maf)], np.linspace(0, .5, 11)),
                               'missing': _histogram(missing, np.linspace(0, 1, 11)),
                               'share_maf_below_0_05': float(np.mean(maf[np.isfinite(maf)] < .05)) if np.isfinite(maf).any() else None}
            keep = [i for i, s in enumerate(ids) if not pheno_ids or s in pheno_ids]
            z = x[keep]
            out['kinship'] = _kinship_profile(z, ploidy)
            z = z[:, ~np.all(np.isnan(z), axis=0)]
            if z.shape[0] >= 10 and z.shape[1]:
                mean = np.nanmean(z, axis=0)
                z = np.where(np.isnan(z), mean, z) - mean
                sd = z.std(axis=0)
                ok = sd > 0
                z = z[:, ok] / sd[ok]
                if z.shape[1] >= 20:
                    eig = np.linalg.eigvalsh(z @ z.T)
                    k, tests = tracy_widom(eig)
                    out['structure'] = {'recommended_components': k, 'alpha': 0.01, 'tests': tests,
                                        'statistic': 'Tracy-Widom (Patterson et al. 2006): m′ non-zero eigenvalues from m = m′ + 1 samples',
                                        'samples': int(z.shape[0]), 'markers': int(z.shape[1]),
                                        'top_eigenvalue_share': [float(v) for v in (np.sort(eig)[::-1][:5] / eig.sum())]}
    return out

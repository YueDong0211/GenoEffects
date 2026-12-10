"""Manhattan and Q-Q plots as SVG, plus per-trait summaries, read from results.sqlite."""
from __future__ import annotations

import math
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from .result_columns import ResultColumns

CHI2_MEDIAN_1DF = 0.454936423119572  # median of the chi-square distribution with 1 df
MAX_POINTS = 20000
COLORS = ('#1f4d3a', '#8aa896')
P_FLOOR = 1e-300


def _chrom_key(value):
    v = (value or '').lower().removeprefix('chr')
    return (0, int(v), '') if v.isdigit() else (1, 0, v)


def _p_values(db, trait):
    return np.array([r[0] for r in db.execute(
        'SELECT p_value FROM association WHERE trait=? AND p_value IS NOT NULL', (trait,))], dtype=float)


def _column_store(results_dir):
    """The column store of a results folder, or None for results saved by an earlier version (SQL association table)."""
    return ResultColumns.open(results_dir) if (Path(results_dir) / 'columns' / 'meta.json').is_file() else None


def _trait_p_values(results_dir, trait):
    cols = _column_store(results_dir)
    if cols is None:
        with closing(sqlite3.connect(Path(results_dir) / 'results.sqlite')) as db:
            return _p_values(db, trait)
    if trait not in cols.traits:
        return np.empty(0)
    p = np.array(cols.column('p_value', cols.traits.index(trait)))
    return p[~np.isnan(p)]


def _manhattan_rows(results_dir, trait):
    """(chromosome, position, marker_index, p_value) of the tested markers of one trait, in marker order: the rows
    and order of the earlier SQL join."""
    cols = _column_store(results_dir)
    if cols is None:
        with closing(sqlite3.connect(Path(results_dir) / 'results.sqlite')) as db:
            return db.execute('SELECT v.chromosome, v.position, a.marker_index, a.p_value FROM association a '
                              'JOIN variants v ON v.idx=a.marker_index WHERE a.trait=? AND a.p_value IS NOT NULL', (trait,)).fetchall()
    if trait not in cols.traits:
        return []
    p = np.array(cols.column('p_value', cols.traits.index(trait)))
    index = np.flatnonzero(~np.isnan(p))
    if not index.size:
        return []
    with closing(sqlite3.connect(Path(results_dir) / 'results.sqlite')) as db:
        places = {idx: (chrom, pos) for idx, chrom, pos in db.execute('SELECT idx, chromosome, position FROM variants')}
    return [(*places[int(i)], int(i), float(p[i])) for i in index if int(i) in places]


def _summarise_columns(cols, traits):
    p_by = {}
    for trait in traits:
        if trait in cols.traits:
            p = np.array(cols.column('p_value', cols.traits.index(trait)))
            p_by[trait] = p[~np.isnan(p)]
        else:
            p_by[trait] = np.empty(0)
    all_tests = int(sum(p_by[t].size for t in traits)) if traits else 0
    all_bonferroni = 0.05 / all_tests if all_tests else None
    all_family = any(bool(np.any(~np.isnan(np.array(cols.column('q_value_all_traits', k)))))
                     for k in range(len(cols.traits)))
    out = []
    for trait in traits:
        p = p_by[trait]
        tested = int(p.size)
        bonferroni = 0.05 / tested if tested else None
        if trait in cols.traits:
            q = np.array(cols.column('q_value', cols.traits.index(trait)))
            q = q[~np.isnan(q)]
        else:
            q = np.empty(0)
        row = {'trait': trait, 'tested_n': tested,
               'lambda_gc': lambda_gc(p) if tested else None,
               'min_p': float(p.min()) if tested else None,
               'bonferroni_threshold': bonferroni,
               'bonferroni_hits': int((p < bonferroni).sum()) if tested else 0,
               'fdr_hits_0_05': int(np.count_nonzero(q < 0.05)),
               'bonferroni_all_traits_threshold': all_bonferroni,
               'bonferroni_all_traits_hits': int((p < all_bonferroni).sum()) if tested and all_bonferroni else 0,
               'fdr_all_traits_hits_0_05': None}
        if all_family:
            qa = np.array(cols.column('q_value_all_traits', cols.traits.index(trait))) if trait in cols.traits else np.empty(0)
            row['fdr_all_traits_hits_0_05'] = int(np.count_nonzero(qa < 0.05))
        out.append(row)
    return out


def lambda_gc(p):
    """Genomic inflation factor (Devlin and Roeder, 1999)."""
    from scipy.stats import chi2
    p = p[np.isfinite(p)]
    if p.size == 0:
        return None
    return float(np.median(chi2.isf(np.clip(p, P_FLOOR, 1.0), 1)) / CHI2_MEDIAN_1DF)


def summarise(results_dir, traits):
    """Per-trait summary. Thresholds and q-values are per trait; the *_all_traits fields use the
    family of all traits x markers tested in this run (Bonferroni 0.05 / all tests, and
    q_value_all_traits when that family was computed)."""
    cols = _column_store(results_dir)
    if cols is not None:
        return _summarise_columns(cols, traits)
    out = []
    with closing(sqlite3.connect(Path(results_dir) / 'results.sqlite')) as db:
        columns = {row[1] for row in db.execute('PRAGMA table_info(association)')}
        placeholders = ','.join('?' * len(traits))
        all_tests = db.execute(f'SELECT COUNT(*) FROM association WHERE p_value IS NOT NULL AND trait IN ({placeholders})',
                               list(traits)).fetchone()[0] if traits else 0
        all_bonferroni = 0.05 / all_tests if all_tests else None
        all_family = 'q_value_all_traits' in columns and db.execute(
            'SELECT EXISTS(SELECT 1 FROM association WHERE q_value_all_traits IS NOT NULL)').fetchone()[0]
        for trait in traits:
            p = _p_values(db, trait)
            tested = int(p.size)
            bonferroni = 0.05 / tested if tested else None
            q = [r[0] for r in db.execute('SELECT q_value FROM association WHERE trait=? AND q_value IS NOT NULL', (trait,))]
            row = {'trait': trait, 'tested_n': tested,
                   'lambda_gc': lambda_gc(p) if tested else None,
                   'min_p': float(p.min()) if tested else None,
                   'bonferroni_threshold': bonferroni,
                   'bonferroni_hits': int((p < bonferroni).sum()) if tested else 0,
                   'fdr_hits_0_05': int(sum(1 for v in q if v < 0.05)),
                   'bonferroni_all_traits_threshold': all_bonferroni,
                   'bonferroni_all_traits_hits': int((p < all_bonferroni).sum()) if tested and all_bonferroni else 0,
                   'fdr_all_traits_hits_0_05': None}
            if all_family:
                row['fdr_all_traits_hits_0_05'] = db.execute(
                    'SELECT COUNT(*) FROM association WHERE trait=? AND q_value_all_traits < 0.05', (trait,)).fetchone()[0]
            out.append(row)
    return out


# Axis captions in the seven interface languages. Symbols (-log10(p), λGC, Bonferroni) stay as written.
AXIS_LABELS = {
    'en': ('Chromosome', 'Marker order (no coordinates supplied)', 'Expected -log10(p)', 'Observed -log10(p)', 'No tested markers'),
    'zh-Hans': ('染色体', '标记顺序（未提供坐标）', '期望 -log10(p)', '观测 -log10(p)', '没有检验的标记'),
    'zh-Hant': ('染色體', '標記順序（未提供座標）', '期望 -log10(p)', '觀測 -log10(p)', '沒有檢驗的標記'),
    'fr': ('Chromosome', 'Ordre des marqueurs (sans coordonnées)', '-log10(p) attendu', '-log10(p) observé', 'Aucun marqueur testé'),
    'es': ('Cromosoma', 'Orden de los marcadores (sin coordenadas)', '-log10(p) esperado', '-log10(p) observado', 'Ningún marcador analizado'),
    'eu-BI': ('Kromosoma', 'Markatzaileen ordena (koordenaturik gabe)', 'Espero den -log10(p)', 'Behatutako -log10(p)', 'Ez dago aztertutako markatzailerik'),
    'ca': ('Cromosoma', 'Ordre dels marcadors (sense coordenades)', '-log10(p) esperat', '-log10(p) observat', 'Cap marcador analitzat'),
}


def _labels(locale):
    return AXIS_LABELS.get(locale) or AXIS_LABELS['en']


def _log10(p):
    return -math.log10(max(p, P_FLOOR))


def manhattan_svg(results_dir, trait, width=880, height=300, locale='en'):
    words = _labels(locale)
    rows = _manhattan_rows(results_dir, trait)
    if not rows:
        return _empty(width, height, words[4])
    tested = len(rows)
    has_coords = all(r[0] and r[1] for r in rows)
    if has_coords:
        rows.sort(key=lambda r: (_chrom_key(r[0]), r[1]))
    else:
        rows.sort(key=lambda r: r[2])
    keep_every = max(1, (tested - sum(1 for r in rows if r[3] < 1e-3)) // MAX_POINTS + 1)
    left, right, top, bottom = 52, 12, 14, 38
    w, h = width - left - right, height - top - bottom
    ymax = max(_log10(min(r[3] for r in rows)), _log10(0.05 / tested)) * 1.08 or 1
    # x positions: cumulative index per chromosome, chromosomes separated by a small gap
    xs, groups, gap = [], [], max(1, tested // 200)
    current, offset, start = None, 0, 0
    for i, r in enumerate(rows):
        chrom = r[0] if has_coords else None
        if has_coords and chrom != current:
            if current is not None:
                groups.append((current, start, offset - 1))
                offset += gap
            current, start = chrom, offset
        xs.append(offset)
        offset += 1
    if has_coords:
        groups.append((current, start, offset - 1))
    span = max(1, offset - 1)
    sx = lambda x: left + x / span * w
    sy = lambda v: top + h - v / ymax * h
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" '
             f'aria-label="Manhattan plot for {_esc(trait)}" font-family="system-ui, sans-serif" font-size="11">',
             f'<rect width="{width}" height="{height}" fill="#fbfaf7"/>']
    for tick in _ticks(ymax):
        y = sy(tick)
        parts.append(f'<line x1="{left}" x2="{width - right}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e6e2d8"/>'
                     f'<text x="{left - 6}" y="{y + 4:.1f}" text-anchor="end" fill="#5b6560">{tick:g}</text>')
    color_of = {}
    for k, g in enumerate(groups):
        color_of[g[0]] = COLORS[k % 2]
        mid = sx((g[1] + g[2]) / 2)
        if len(groups) <= 40:
            parts.append(f'<text x="{mid:.1f}" y="{height - bottom + 16}" text-anchor="middle" fill="#5b6560">{_esc(str(g[0]).removeprefix("chr"))}</text>')
    dots = []
    for i, (r, x) in enumerate(zip(rows, xs)):
        if r[3] >= 1e-3 and i % keep_every:
            continue
        color = color_of.get(r[0], COLORS[0]) if has_coords else COLORS[0]
        dots.append(f'<circle cx="{sx(x):.1f}" cy="{sy(_log10(r[3])):.1f}" r="1.8" fill="{color}"/>')
    parts.extend(dots)
    line = sy(_log10(0.05 / tested))
    parts.append(f'<line x1="{left}" x2="{width - right}" y1="{line:.1f}" y2="{line:.1f}" stroke="#b5452f" stroke-dasharray="5 4"/>'
                 f'<text x="{width - right}" y="{line - 5:.1f}" text-anchor="end" fill="#b5452f">Bonferroni 0.05/{tested}</text>')
    parts.append(f'<text x="14" y="{top + h / 2:.1f}" transform="rotate(-90 14 {top + h / 2:.1f})" text-anchor="middle" fill="#2c3430">-log10(p)</text>')
    parts.append(f'<text x="{left + w / 2:.1f}" y="{height - 4}" text-anchor="middle" fill="#2c3430">'
                 f'{_esc(words[0] if has_coords else words[1])}</text></svg>')
    return ''.join(parts)


def qq_svg(results_dir, trait, size=300, locale='en'):
    words = _labels(locale)
    p = np.sort(_trait_p_values(results_dir, trait))
    if p.size == 0:
        return _empty(size, size, words[4])
    n = p.size
    expected = -np.log10((np.arange(1, n + 1) - 0.5) / n)
    observed = -np.log10(np.clip(p, P_FLOOR, 1))
    idx = np.unique(np.concatenate([np.arange(min(n, 2000)), np.linspace(0, n - 1, min(n, MAX_POINTS // 4)).astype(int)]))
    lam = lambda_gc(p)
    pad = 40
    top = max(expected[0], observed[0]) * 1.05 or 1
    s = lambda v: v / top * (size - pad - 10)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" role="img" '
             f'aria-label="Quantile-quantile plot for {_esc(trait)}" font-family="system-ui, sans-serif" font-size="11">',
             f'<rect width="{size}" height="{size}" fill="#fbfaf7"/>',
             f'<line x1="{pad}" y1="{size - pad}" x2="{pad + s(top)}" y2="{size - pad - s(top)}" stroke="#b5452f" stroke-dasharray="5 4"/>']
    for i in idx:
        parts.append(f'<circle cx="{pad + s(expected[i]):.1f}" cy="{size - pad - s(observed[i]):.1f}" r="1.8" fill="{COLORS[0]}"/>')
    parts.append(f'<text x="{pad + (size - pad) / 2:.1f}" y="{size - 8}" text-anchor="middle" fill="#2c3430">{_esc(words[2])}</text>'
                 f'<text x="12" y="{(size - pad) / 2:.1f}" transform="rotate(-90 12 {(size - pad) / 2:.1f})" text-anchor="middle" fill="#2c3430">{_esc(words[3])}</text>')
    if lam is not None:
        parts.append(f'<text x="{pad + 8}" y="22" fill="#2c3430">λGC = {lam:.3f}</text>')
    parts.append('</svg>')
    return ''.join(parts)


def _ticks(ymax):
    step = 1 if ymax <= 8 else 2 if ymax <= 16 else 5 if ymax <= 40 else 10 if ymax <= 100 else 50
    return [v for v in range(0, int(ymax) + 1, step)]


def _empty(w, h, text):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"><rect width="{w}" height="{h}" fill="#fbfaf7"/>'
            f'<text x="{w / 2}" y="{h / 2}" text-anchor="middle" font-family="system-ui" fill="#5b6560">{text}</text></svg>')


def _esc(text):
    return re.sub(r'[<>&"]', lambda m: {'<': '&lt;', '>': '&gt;', '&': '&amp;', '"': '&quot;'}[m.group()], str(text))

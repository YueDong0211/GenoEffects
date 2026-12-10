"""Allele-aware orchestration of the official, optional CAUSE R implementation.

This module never reconstructs MR data from association ranks or recovered Hap
effects. Its input is a declared pair of genome-wide GWAS/QTL summary datasets.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.stats import norm
from platform_runtime import find_executable, r_environment, r_library_code, run_bounded

HERE = Path(__file__).resolve().parent
CAUSE_VERSION = '1.2.0.0335'
CAUSE_COMMIT = '6257e6c66e6c1518c8750d1e4d2b4d6e42644fa5'
MAX_VARIANTS = 250_000
MIN_PARAMETER_VARIANTS = 100_000
ARRAYS = ('snp', 'beta_exposure', 'se_exposure', 'beta_outcome', 'se_outcome',
          'effect_allele_exposure', 'other_allele_exposure',
          'effect_allele_outcome', 'other_allele_outcome')
METADATA = ('exposure_name', 'outcome_name', 'exposure_unit', 'outcome_unit',
            'assembly_exposure', 'assembly_outcome', 'population_exposure',
            'population_outcome', 'ld_provenance', 'sample_overlap')
PAYLOAD_KEYS = set(ARRAYS + METADATA + ('parameter_variants', 'fit_variants'))
CONFIG_KEYS = {'pval_thresh', 'credible_mass', 'q_alpha', 'q_beta', 'seed',
               'timeout', 'direction', 'effect_delta'}
REFERENCES = [
    {'title': 'Morrison et al. (2020). Mendelian randomization accounting for correlated and uncorrelated pleiotropic effects using genome-wide summary statistics',
     'url': 'https://doi.org/10.1038/s41588-020-0631-4',
     'supports': 'CAUSE likelihood, sharing-versus-causal comparison and posterior estimation.'},
    {'title': 'Official CAUSE implementation, pinned source',
     'url': 'https://github.com/jean997/cause/tree/' + CAUSE_COMMIT,
     'supports': 'Native implementation and its data-driven gamma/eta prior scale; GPL >= 2.'},
]


def _number(v, name, low, high, integer=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(name + ' must be a finite number')
    if not low <= v <= high or (integer and int(v) != v):
        raise ValueError(name + ' is outside its supported range')
    return int(v) if integer else float(v)


def parameters(config=None):
    if config is not None and not isinstance(config, dict):
        raise ValueError('CAUSE settings must be an object')
    cfg = dict(config or {})
    if set(cfg) - CONFIG_KEYS:
        raise ValueError('Unknown CAUSE settings: ' + ', '.join(sorted(set(cfg) - CONFIG_KEYS)))
    result = {
        'pval_thresh': _number(cfg.get('pval_thresh', .001), 'pval_thresh', 1e-300, .01),
        'credible_mass': _number(cfg.get('credible_mass', .95), 'credible_mass', .5, .9999),
        'q_alpha': _number(cfg.get('q_alpha', 1), 'q_alpha', .01, 1000),
        'q_beta': _number(cfg.get('q_beta', 10), 'q_beta', .01, 1000),
        'seed': _number(cfg.get('seed', 1), 'seed', 0, 2**31-1, True),
        'timeout': _number(cfg.get('timeout', 7200), 'timeout', 30, 86400, True),
        'effect_delta': _number(cfg.get('effect_delta', 0), 'effect_delta', 0, 1e12),
        'direction': cfg.get('direction', 'higher'),
    }
    if result['direction'] not in ('higher', 'lower'):
        raise ValueError('direction must be higher or lower')
    return result


def prepare_mr(payload, config=None):
    """Harmonize non-palindromic biallelic SNPs and retain an exclusion receipt."""
    cfg = parameters(config)
    if not isinstance(payload, dict) or set(payload) - PAYLOAD_KEYS:
        raise ValueError('Unknown or invalid CAUSE payload fields')
    for key in METADATA:
        v = payload.get(key)
        if not isinstance(v, str) or not v.strip() or len(v) > 4000:
            raise ValueError(key + ' must explicitly describe the paired summary data')
    if payload['assembly_exposure'].strip() != payload['assembly_outcome'].strip():
        raise ValueError('Exposure and outcome assemblies must match before harmonization')
    if not isinstance(payload.get('snp'), list):
        raise ValueError('snp must be an array of matched variant IDs')
    n = len(payload['snp'])
    if not 5 <= n <= MAX_VARIANTS:
        raise ValueError('Provide 5 to 250,000 matched summary variants')
    for key in ARRAYS:
        if not isinstance(payload.get(key), list) or len(payload[key]) != n:
            raise ValueError(key + ' must align with snp')
    ids = payload['snp']
    if any(not isinstance(x, str) or not x or len(x) > 256 or any(c in x for c in '\t\n\r') for x in ids) or len(set(ids)) != n:
        raise ValueError('Variant IDs must be unique, nonempty and tab-free')
    all_ids = set(ids)
    sets = {}
    for key in ('parameter_variants', 'fit_variants'):
        v = payload.get(key)
        if not isinstance(v, list) or any(not isinstance(x, str) for x in v) or len(v) != len(set(v)) or not set(v) <= all_ids:
            raise ValueError(key + ' must be a unique subset of snp IDs')
        sets[key] = set(v)
    complement = str.maketrans('ACGT', 'TGCA')
    rows = []
    excluded = []
    flips = 0
    for i, snp in enumerate(ids):
        values = [payload[k][i] for k in ('beta_exposure', 'se_exposure', 'beta_outcome', 'se_outcome')]
        if any(v is None for v in values):
            excluded.append({'snp': snp, 'reason': 'missing_effect_or_se'})
            continue
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values):
            raise ValueError('Effects and SEs must be finite numbers or null')
        bx, sx, by, sy = map(float, values)
        if sx <= 0 or sy <= 0:
            raise ValueError('Standard errors must be positive')
        a, b, c, d = [str(payload[k][i]).upper() for k in ARRAYS[5:]]
        if any(v not in ('A', 'C', 'G', 'T') for v in (a, b, c, d)) or a == b or c == d:
            excluded.append({'snp': snp, 'reason': 'not_biallelic_snv'})
            continue
        if {a, b} in ({'A', 'T'}, {'C', 'G'}) or {c, d} in ({'A', 'T'}, {'C', 'G'}):
            excluded.append({'snp': snp, 'reason': 'palindromic_alleles'})
            continue
        if (c, d) in ((a, b), (a.translate(complement), b.translate(complement))):
            sign = 1
        elif (c, d) in ((b, a), (b.translate(complement), a.translate(complement))):
            sign = -1
            flips += 1
        else:
            excluded.append({'snp': snp, 'reason': 'allele_mismatch'})
            continue
        if not math.isfinite(bx / sx) or not math.isfinite(by / sy):
            raise ValueError('Effect/SE ratios exceed supported finite arithmetic')
        rows.append({'snp': snp, 'beta_hat_1': bx, 'seb1': sx,
                     'beta_hat_2': sign * by, 'seb2': sy,
                     'effect_allele': a, 'other_allele': b})
    kept = {r['snp'] for r in rows}
    parameter_ids = [s for s in payload['parameter_variants'] if s in kept]
    fit_ids = [s for s in payload['fit_variants'] if s in kept]
    if len(parameter_ids) < MIN_PARAMETER_VARIANTS:
        raise ValueError('CAUSE nuisance estimation requires at least 100,000 usable, broadly selected LD-pruned variants in this workflow; a candidate-only table is insufficient')
    fit_set = set(fit_ids)
    selected = [r for r in rows if r['snp'] in fit_set and 2 * norm.sf(abs(r['beta_hat_1'] / r['seb1'])) < cfg['pval_thresh']]
    if len(selected) < 5:
        raise ValueError('At least five LD-pruned exposure variants must pass the declared P threshold')
    strong_n = int(sum(2 * norm.sf(abs(r['beta_hat_1'] / r['seb1'])) < .001 for r in selected))
    if strong_n < 5:
        raise ValueError('Native CAUSE additionally requires at least five selected exposure variants with P < 0.001')
    return {'rows': rows, 'parameter_variants': parameter_ids, 'fit_variants': fit_ids,
            'config': cfg, 'metadata': {k: payload[k].strip() for k in METADATA},
            'diagnostics': {'input_n': n, 'harmonized_n': len(rows), 'flipped_outcome_n': flips,
                            'excluded_n': len(excluded), 'exclusions': excluded,
                            'parameter_n': len(parameter_ids), 'selected_fit_n': len(selected), 'native_strong_n': strong_n,
                            'ld_scope': 'User-supplied pruned sets; independence is not inferred from summary effects',
                            'palindrome_policy': 'Exclude A/T and C/G variants without inferring strand from effects'}}


def validate_mr(payload, config=None):
    prepared = prepare_mr(payload, config)
    return prepared['diagnostics']


def availability(root=None):
    base = Path(root or HERE)
    exe = find_executable('Rscript', 'HAP_RSCRIPT', 'runtime/R/bin/Rscript.exe', base)
    if not exe:
        return {'available': False, 'reason': 'Native R is not configured'}
    code = r_library_code(base) + 'oryvia_require("cause");oryvia_require("jsonlite");stopifnot(packageVersion("loo")==package_version("2.4.1"));cat("ORYVIA_CAUSE=",packageDescription("cause",fields="Version"),sep="")'
    try:
        p = run_bounded([exe, '--vanilla', '-e', code], capture_output=True, text=True,
                           encoding='utf8', errors='replace', timeout=45, env=r_environment(base),
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        version = p.stdout.split('ORYVIA_CAUSE=')[-1].strip() if 'ORYVIA_CAUSE=' in p.stdout else None
        ok = p.returncode == 0 and version == CAUSE_VERSION
        return {'available': ok, 'version': version, 'required_version': CAUSE_VERSION,
                'rscript': exe, 'reason': '' if ok else p.stderr[-1500:] or 'Pinned CAUSE package is not installed'}
    except (OSError, subprocess.SubprocessError) as exc:
        return {'available': False, 'reason': str(exc), 'rscript': exe}


def step_summary(begin, end, probability, credible_mass=.95, direction='higher', delta=0):
    """Integrate the native adaptive-grid approximation, without a Gaussian approximation.

    Upstream ``post`` stores bin probability masses, not densities. Probability
    is uniform within a bin, as in the official ``step_quantile`` implementation.
    """
    _number(credible_mass, 'credible_mass', .5, .9999)
    _number(delta, 'effect_delta', 0, 1e12)
    if direction not in ('higher', 'lower'):
        raise ValueError('direction must be higher or lower')
    a, b, f = (np.asarray(x, dtype=float) for x in (begin, end, probability))
    if any(x.ndim != 1 for x in (a, b, f)) or len(a) == 0 or not (len(a) == len(b) == len(f)):
        raise ValueError('Invalid CAUSE marginal posterior grid')
    if not all(np.all(np.isfinite(x)) for x in (a, b, f)) or np.any(b <= a) or np.any(f < 0):
        raise ValueError('Invalid CAUSE posterior bins')
    order = np.argsort(a)
    a, b, f = a[order], b[order], f[order]
    if np.any(a[1:] < b[:-1]):
        raise ValueError('Overlapping CAUSE posterior bins')
    mass = f.copy()
    total = mass.sum()
    if not math.isfinite(float(total)) or total <= 0 or abs(total-1) > 1e-6:
        raise ValueError('CAUSE marginal posterior does not integrate to one')
    mass = mass / total
    def cdf(x):
        return float(np.sum(mass * np.clip((x-a)/(b-a), 0, 1)))
    def sf(x):
        return float(np.sum(mass * np.clip((b-x)/(b-a), 0, 1)))
    def quantile(q):
        cumulative = np.cumsum(mass)
        k = min(int(np.searchsorted(cumulative, q, side='right')), len(a)-1)
        before = cumulative[k-1] if k else 0
        return float(a[k]+(b[k]-a[k])*(q-before)/mass[k])
    with np.errstate(over='ignore', invalid='ignore'):
        midpoint = a + (b-a)/2
        mean = float(np.sum(mass * midpoint))
        variance = float(np.sum(mass * ((b-a)**2/12 + (midpoint-mean)**2)))
    if not math.isfinite(mean) or not math.isfinite(variance):
        raise ValueError('CAUSE posterior scale exceeds finite arithmetic')
    tail = (1-credible_mass)/2
    benefit = sf(delta) if direction == 'higher' else cdf(-delta)
    harm = cdf(-delta) if direction == 'higher' else sf(delta)
    equivalent = float(np.sum(mass * np.maximum(0, np.minimum(b, delta)-np.maximum(a, -delta))/(b-a)))
    return {'mean': mean, 'median': quantile(.5), 'sd': math.sqrt(variance),
            'lower': quantile(tail), 'upper': quantile(1-tail), 'credible_mass': credible_mass,
            'direction': direction, 'effect_delta': delta,
            'prob_benefit': benefit, 'prob_equivalent': equivalent, 'prob_harm': harm,
            'normalization_before_roundoff': float(total), 'distribution': 'Native CAUSE piecewise-constant gamma marginal'}


def run_mr(payload, config=None, outdir=None):
    prepared = prepare_mr(payload, config)
    if outdir is None:
        raise ValueError('An owned output directory is required for the native CAUSE fit')
    dest = Path(outdir).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    ready = availability()
    if not ready['available']:
        raise RuntimeError('CAUSE optional environment is unavailable: ' + ready['reason'])
    def write(name, value):
        (dest/name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    cfg = prepared['config']
    write('cause_config.json', cfg)
    with (dest/'cause_harmonized.tsv').open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=list(prepared['rows'][0]), delimiter='\t')
        writer.writeheader()
        writer.writerows(prepared['rows'])
    for key in ('parameter_variants', 'fit_variants'):
        (dest/(key+'.txt')).write_text('\n'.join(prepared[key])+'\n', encoding='utf8')
    command = [ready['rscript'], '--vanilla', str(HERE/'cause_adapter.R'), str(HERE), str(dest)]
    try:
        p = run_bounded(command, capture_output=True, text=True, encoding='utf8', errors='replace',
                           timeout=cfg['timeout'], env=r_environment(HERE),
                           creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
    except subprocess.TimeoutExpired as exc:
        (dest/'cause_native.log').write_text('Native CAUSE exceeded the selected execution time.\n', encoding='utf8')
        raise RuntimeError('Native CAUSE exceeded its execution time; no completed causal result was generated') from exc
    (dest/'cause_native.log').write_text(p.stdout+'\n'+p.stderr, encoding='utf8')
    if p.returncode:
        raise RuntimeError('Native CAUSE fitting failed: '+p.stderr[-1800:])
    native = json.loads((dest/'cause_native_result.json').read_text(encoding='utf8'))
    comparison = native.get('causal_comparison')
    if not isinstance(comparison, dict):
        raise ArithmeticError('Native CAUSE comparison is missing')
    _number(comparison.get('p_value'), 'native comparison P', 0, 1)
    _number(comparison.get('z'), 'native comparison z', -1e300, 1e300)
    _number(native.get('rho'), 'native nuisance rho', -1, 1)
    if abs(native['rho']) >= 1:
        raise ArithmeticError('Native nuisance correlation is degenerate')
    _number(native.get('sigma_g'), 'native gamma/eta prior SD', 1e-300, 1e300)
    marginal = native['gamma_marginal']
    summary = step_summary(marginal['begin'], marginal['end'], marginal['post'], cfg['credible_mass'], cfg['direction'], cfg['effect_delta'])
    for key in ('median', 'lower', 'upper'):
        if not math.isclose(summary[key], native['gamma_quantiles'][key], rel_tol=1e-6, abs_tol=1e-8):
            raise ArithmeticError('CAUSE posterior quantile replay differs from the native implementation')
    summary['unit'] = prepared['metadata']['outcome_unit']+' / '+prepared['metadata']['exposure_unit']
    summary['estimand'] = 'CAUSE exposure-to-outcome coefficient gamma'
    return {'schema': 'oryvia.bayesian_mr_cause.v1', 'status': 'complete', 'summary': summary,
            'causal_comparison': comparison, 'gamma_marginal': marginal,
            'native': {**ready, 'upstream_commit': CAUSE_COMMIT, 'license': 'GPL-2.0-or-later',
                       'posterior_fit_sha256': hashlib.sha256((dest/'cause_fit.rds').read_bytes()).hexdigest(),
                       'rho': native['rho'], 'sigma_g': native['sigma_g'], 'warnings': native.get('warnings', [])},
            'metadata': prepared['metadata'], 'diagnostics': prepared['diagnostics'],
            'interpretation': {'scope': 'Instrumental-variable causal effect under the CAUSE model and genetic-instrument assumptions',
                               'model_comparison': 'ELPD comparison is a predictive model comparison, not a posterior probability of causality',
                               'effect_scope': 'No mediator-specific direct effect is identified by this workflow',
                               'association_ranks': 'Existing association and recovered-effect ranks are retained separately'},
            'references': REFERENCES}


def example():
    payload = {k: [] for k in ARRAYS + ('parameter_variants', 'fit_variants')}
    payload.update({k: '' for k in METADATA})
    return {'method_id': 'bayesian_mr_cause', 'payload': payload,
            'config': parameters(), 'synthetic': False, 'input_required': True}


def synthetic_cli_example(method_id='bayesian_mr_cause'):
    """Independent summary errors, sparse exposure effects and a null causal effect."""
    n = MIN_PARAMETER_VARIANTS
    rng = np.random.default_rng(1471)
    ids = ['SIM_' + str(i + 1) for i in range(n)]
    se = 0.1
    exposure = rng.normal(0, se, n)
    exposure[:50] += 0.8
    outcome = rng.normal(0, se, n)
    payload = {
        'snp': ids, 'beta_exposure': np.round(exposure, 6).tolist(),
        'beta_outcome': np.round(outcome, 6).tolist(),
        'se_exposure': [se] * n, 'se_outcome': [se] * n,
        'effect_allele_exposure': ['A'] * n, 'other_allele_exposure': ['C'] * n,
        'effect_allele_outcome': ['A'] * n, 'other_allele_outcome': ['C'] * n,
        'parameter_variants': list(ids), 'fit_variants': list(ids),
        'exposure_name': 'Simulated continuous exposure', 'outcome_name': 'Simulated null outcome',
        'exposure_unit': 'synthetic exposure unit', 'outcome_unit': 'synthetic outcome unit',
        'assembly_exposure': 'SIM', 'assembly_outcome': 'SIM',
        'population_exposure': 'Synthetic cohort A', 'population_outcome': 'Synthetic cohort B',
        'ld_provenance': 'Independently generated summary variants; no LD or empirical pruning.',
        'sample_overlap': 'Independent simulated exposure and outcome errors, no shared participants.'
    }
    return {'method_id':method_id, 'payload':payload, 'config':parameters(), 'synthetic':True}

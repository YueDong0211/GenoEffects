"""Source-bound association diagnostics; primary estimates are never modified.

Material deletion conditions on the fitted covariance. HC3 and omitted-variable
sensitivity use genuine OLS only. The opt-in Bayesian bootstrap is the weighted
least-squares functional of Rubin's empirical-distribution posterior, separate
from an effect model's empirical-Bayes posterior.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from collections import Counter
from numbers import Real
from pathlib import Path

import numpy as np
from scipy import linalg, stats

SCHEMA = 'oryvia.association_robustness.v1'
SUBMETHODS = ('material_deletion', 'hc3', 'ovb', 'bootstrap')
MAX_SAMPLES = 10000
MAX_COLUMNS = 128
REFERENCES = [
    {'method': 'Fixed-covariance material deletion', 'title': 'Sherman and Morrison (1950). Adjustment of an Inverse Matrix Corresponding to a Change in One Element of a Given Matrix.', 'url': 'https://doi.org/10.1214/aoms/1177729893'},
    {'method': 'HC3', 'title': 'MacKinnon and White (1985). Some heteroskedasticity-consistent covariance matrix estimators with improved finite sample properties.', 'url': 'https://doi.org/10.1016/0304-4076(85)90158-7'},
    {'method': 'HC3 implementation reference', 'title': 'statsmodels OLSResults.HC3_se', 'url': 'https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLSResults.HC3_se.html'},
    {'method': 'Omitted-variable sensitivity', 'title': 'Cinelli and Hazlett (2020). Making Sense of Sensitivity: Extending Omitted Variable Bias.', 'url': 'https://doi.org/10.1111/rssb.12348'},
    {'method': 'Omitted-variable sensitivity implementation reference', 'title': 'sensemakr: adjusted estimates, standard errors and confidence intervals', 'url': 'https://carloscinelli.com/sensemakr/reference/adjusted_estimate.html'},
    {'method': 'Bayesian bootstrap', 'title': 'Rubin (1981). The Bayesian Bootstrap.', 'url': 'https://doi.org/10.1214/aos/1176345338'},
    {'method': 'Weighted loss functional', 'title': 'Lyddon, Holmes and Walker (2019). General Bayesian updating and the loss-likelihood bootstrap.', 'url': 'https://doi.org/10.1093/biomet/asz006'},
]
FORMULAS = [
    {'id': 'robustness.hc3', 'latex': r'\widehat V_{HC3}=(A^TA)^{-1}A^T\mathrm{diag}\{e_i^2/(1-h_{ii})^2\}A(A^TA)^{-1}', 'scope': 'OLS only; t reference intervals are not an exact finite-sample coverage guarantee.'},
    {'id': 'robustness.ovb_bias', 'latex': r'|B|=SE(\widehat\beta)\sqrt{df\,R^2_{Y\sim U\mid X,D}R^2_{D\sim U\mid X}/(1-R^2_{D\sim U\mid X})}', 'scope': 'Classical OLS SE; one additional hypothetical omitted variable.'},
    {'id': 'robustness.ovb_se', 'latex': r'SE_{adj}=SE\sqrt{\frac{1-R^2_{Y\sim U\mid X,D}}{1-R^2_{D\sim U\mid X}}\frac{df}{df-1}}', 'scope': 'Adjusted t reference uses df-1.'},
    {'id': 'robustness.rv', 'latex': r'RV_1=(\sqrt{f^4+4f^2}-f^2)/2,\quad f=|t|/\sqrt{df}', 'scope': 'Equal-strength partial R-squared required to reduce the point estimate to zero; not a causal probability.'},
    {'id': 'robustness.bb', 'latex': r'w^{(b)}\sim Dirichlet(1,\ldots,1),\quad \beta^{(b)}=\arg\min_b\sum_iw_i^{(b)}(y_i-a_i^Tb)^2', 'scope': 'Independent original materials, genuine OLS, joint empirical-distribution WLS functional; no EB pooling.'},
]


def _number(value, name, lower, upper, integer=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(name + ' must be finite numeric')
    if value < lower or value > upper or integer and value != int(value):
        raise ValueError(name + ' is outside the supported range')
    return int(value) if integer else float(value)


def _boolean(value, name):
    if type(value) is not bool:
        raise ValueError(name + ' must be Boolean')
    return value


def _json_copy(value, name):
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)
    except (ValueError, TypeError, RecursionError) as error:
        raise ValueError(name + ' must contain finite JSON values') from error
    if len(text.encode('utf8')) > 65536:
        raise ValueError(name + ' exceeds the metadata size limit')
    return json.loads(text)


def resolve_config(raw=None):
    if raw is not None and not isinstance(raw, dict):
        raise ValueError('robustness must be an object')
    cfg = {'enabled': True, 'top_n': 100, 'material_deletion': True, 'hc3': True,
           'ovb': True, 'interval_mass': .95, 'ovb_scenarios': [], 'ovb_practical': None,
           'bootstrap': {}, 'likelihood_power': {},
           'max_candidate_work': 200000000, 'max_total_work': 200000000}
    if set(raw or {}) - set(cfg):
        raise ValueError('Unknown robustness configuration fields')
    cfg.update(copy.deepcopy(raw or {}))
    for key in ('enabled', 'material_deletion', 'hc3', 'ovb'):
        cfg[key] = _boolean(cfg[key], key)
    cfg['top_n'] = _number(cfg['top_n'], 'top_n', 0, 10000, True)
    mass = _number(cfg['interval_mass'], 'interval_mass', .5, .9999)
    if not .5 < mass < .9999:
        raise ValueError('interval_mass must be strictly between .5 and .9999')
    cfg['interval_mass'] = mass
    for key in ('max_candidate_work', 'max_total_work'):
        cfg[key] = _number(cfg[key], key, 1, 2000000000, True)
    scenarios = cfg['ovb_scenarios']
    if not isinstance(scenarios, list) or len(scenarios) > 100:
        raise ValueError('ovb_scenarios must list at most 100 declared scenarios')
    names = set()
    for scenario in scenarios:
        if not isinstance(scenario, dict) or set(scenario) - {'name', 'r2_exposure_confounder', 'r2_outcome_confounder', 'reduce'}:
            raise ValueError('Unknown omitted-variable scenario fields')
        name = scenario.get('name')
        if not isinstance(name, str) or not name.strip() or len(name) > 120 or any(ord(c) < 32 for c in name) or name in names:
            raise ValueError('Each omitted-variable scenario needs a unique name')
        names.add(name)
        for key in ('r2_exposure_confounder', 'r2_outcome_confounder'):
            scenario[key] = _number(scenario.get(key), key, 0, 1)
            if scenario[key] >= 1:
                raise ValueError(key + ' must be less than one')
        scenario['reduce'] = _boolean(scenario.get('reduce', True), 'scenario.reduce')
    if cfg['ovb_practical'] is not None:
        from workstation_ovb_threshold import validate
        validate(cfg['ovb_practical'])
    bb = cfg['bootstrap']
    if not isinstance(bb, dict) or set(bb) - {'enabled', 'mode', 'draws', 'seed', 'independent_units_confirmed'}:
        raise ValueError('Unknown Bayesian-bootstrap configuration fields')
    bb = {'enabled': False, 'mode': 'default', 'draws': 1000, 'seed': 20261023,
          'independent_units_confirmed': False, **bb}
    for key in ('enabled', 'independent_units_confirmed'):
        bb[key] = _boolean(bb[key], 'bootstrap.' + key)
    if bb['mode'] not in ('default', 'manual'):
        raise ValueError('bootstrap.mode must be default or manual')
    bb['draws'] = _number(bb['draws'], 'bootstrap.draws', 100, 5000, True)
    if bb['mode'] == 'default' and bb['draws'] != 1000:
        raise ValueError('Nondefault bootstrap draws require manual mode')
    bb['seed'] = _number(bb['seed'], 'bootstrap.seed', 0, 2147483647, True)
    cfg['bootstrap'] = bb
    power = cfg['likelihood_power']
    if not isinstance(power, dict) or set(power) - {'enabled', 'powers'}:
        raise ValueError('Unknown likelihood-power configuration fields')
    power = {'enabled': True, 'powers': [.8,1.,1.25], **power}
    power['enabled'] = _boolean(power['enabled'], 'likelihood_power.enabled')
    if not isinstance(power['powers'], list) or not 2 <= len(power['powers']) <= 9:
        raise ValueError('likelihood_power.powers must list 2–9 prespecified values')
    power['powers'] = [_number(a, 'likelihood power', .25, 4) for a in power['powers']]
    if len(set(power['powers'])) != len(power['powers']) or 1. not in power['powers']:
        raise ValueError('Likelihood powers must be unique and include 1')
    cfg['likelihood_power'] = power
    return cfg


def _is_ols(ctx, n):
    P = np.asarray(ctx.get('P'))
    return ctx.get('h2') is None and P.shape == (n,n) and np.count_nonzero(P)==n and bool(np.all(np.diag(P)==1))


def estimate_work(ctx, config=None, *, loo=None):
    """Conservative arithmetic proxies, not time or biological thresholds."""
    cfg = resolve_config(config)
    if not cfg['enabled'] or not (any(cfg[key] for key in ('material_deletion','hc3','ovb')) or cfg['bootstrap']['enabled']):
        return dict.fromkeys(('base', *SUBMETHODS, 'total'), 0)
    d = np.asarray(ctx['D'])
    if d.ndim != 2:
        raise ValueError('Context D must be a matrix')
    n, q = d.shape; p = q + 1
    # The OLS shortcut avoids multiplying the dense identity precision matrix.
    is_ols = _is_ols(ctx, n)
    base = n*p*p+p**3 if is_ols else n*n*p+p**3
    # Old external contexts contain P only and require an SPD factorization.
    factor_work = n**3 if not is_ols and 'whitening' not in ctx else 0
    base += factor_work
    work = {'base': base,
            'material_deletion': 0 if loo is not None or not cfg['material_deletion'] else n*n*p+p**3+factor_work,
            'hc3': n*n*p+p**3 if cfg['hc3'] and is_ols else 0,
            'ovb': 10*(1+len(cfg['ovb_scenarios'])) if cfg['ovb'] and is_ols else 0,
            'bootstrap': cfg['bootstrap']['draws']*(n*p*p+p**3) if cfg['bootstrap']['enabled'] and is_ols else 0}
    if cfg['ovb_practical'] and cfg['ovb'] and is_ols:
        work['ovb'] += n*p*p+p**3
        if cfg['ovb_practical']['benchmark_column'] is not None:
            work['ovb'] += 2*(n*p*p+p**3)
    return {**work, 'total': sum(work.values())}


def _record(identity, cfg):
    if not isinstance(identity, dict):
        raise ValueError('Candidate identity must be an object')
    return {'schema': 'oryvia.candidate_robustness.v1', 'identity': _json_copy(identity, 'identity'),
            'source': {}, 'base': {}, **{key: {'status': 'disabled'} for key in SUBMETHODS},
            'primary_estimates_changed': False, 'status': 'disabled',
            'work': {'estimated': {}, 'completed': 0, 'budget': cfg['max_candidate_work']}}


def unsupported_candidate(identity, reason, config=None):
    cfg = resolve_config(config); result = _record(identity, cfg)
    if not isinstance(reason, str) or not reason:
        raise ValueError('An unsupported candidate needs a reason')
    if cfg['enabled']:
        result['status'] = 'not_applicable'
        for key in SUBMETHODS:
            enabled = cfg['bootstrap']['enabled'] if key == 'bootstrap' else cfg[key]
            result[key] = {'status': 'not_applicable' if enabled else 'disabled', 'reason': reason}
    return result


def resource_limited_candidate(identity, reason, config=None):
    result = unsupported_candidate(identity, reason, config)
    if result['status'] != 'disabled':
        result['status'] = 'resource_limit'
        for key in SUBMETHODS:
            if result[key]['status'] == 'not_applicable':
                result[key]['status'] = 'resource_limit'
    return result


def _arrays(ctx, x, sample_ids):
    if not isinstance(ctx, dict):
        raise ValueError('Supply the actually fitted complete-case context')
    y, D, P, x = (np.asarray(v, dtype=float) for v in (ctx['y'], ctx['D'], ctx['P'], x))
    if y.ndim != 1 or D.ndim != 2 or x.ndim != 1:
        raise ValueError('Response and predictor must be vectors, nuisance design a matrix')
    n = len(y)
    if not 4 <= n <= MAX_SAMPLES or D.shape[0] != n or not 1 <= D.shape[1] <= MAX_COLUMNS or x.shape != (n,) or P.shape != (n, n):
        raise ValueError('Robustness dimensions exceed limits or differ')
    if not isinstance(sample_ids, (list, tuple)) or len(sample_ids) != n or any(not isinstance(s, str) or not s or len(s) > 1000 or any(ord(c)<32 for c in s) for s in sample_ids) or len(set(sample_ids)) != n:
        raise ValueError('Use the unique original complete-case material identifiers')
    if not all(np.isfinite(a).all() for a in (y, D, x)) or not all(np.isfinite(P[start:start+64]).all() for start in range(0,n,64)):
        raise ValueError('No implicit missing-data removal: supply finite aligned complete cases')
    if not all(np.allclose(P[start:start+64],P.T[start:start+64],rtol=1e-9,atol=1e-10) for start in range(0,n,64)) or np.any(np.diag(P) <= 0):
        raise ValueError('Context precision must be symmetric with a positive diagonal')
    if ctx.get('h2') is not None:
        _number(ctx['h2'], 'context h2', 0, 1)
    if n <= D.shape[1]+2 or np.linalg.matrix_rank(D) != D.shape[1]:
        raise ValueError('Insufficient residual degrees of freedom or singular nuisance design')
    return y, D, P, x, list(sample_ids)


def _context_whitening(ctx, n):
    """Use the fitted context factor, or factor precision for an older context."""
    if _is_ols(ctx, n):
        return None
    if 'whitening' in ctx:
        W = np.asarray(ctx['whitening'], float)
        if W.shape != (n,n) or not np.isfinite(W).all():
            raise ValueError('invalid_context_whitening')
        return W
    return linalg.cholesky(np.asarray(ctx['P'], float), lower=False)


def _fit_coordinates(A, y):
    """Equilibrate design columns and response, retaining original-unit maps."""
    scales = np.max(np.abs(A), axis=0)
    if np.any(scales == 0) or not np.isfinite(scales).all():
        raise ValueError('non_estimable_predictor')
    constants = np.flatnonzero(np.all(A == A[0], axis=0) & (A[0] != 0))
    intercept = int(constants[0]) if len(constants) else None
    center = float(y[0]) if intercept is not None else 0.
    with np.errstate(over='ignore'):
        shifted = y - center
    if not np.isfinite(shifted).all():
        center = 0.
        shifted = y
    response_scale = float(np.max(np.abs(shifted)))
    if response_scale == 0:
        response_scale = 1.
    return A/scales, shifted/response_scale, scales, response_scale, center, intercept


def _qr_fit_geometry(A, y, whitening=None):
    """Stable full-design fit and coefficient maps; no inverse Gram matrix."""
    A, y = np.asarray(A, float), np.asarray(y, float)
    normalized, response, scales, sy, center, intercept = _fit_coordinates(A, y)
    design = normalized if whitening is None else whitening @ normalized
    target = response if whitening is None else whitening @ response
    Q, R, pivots = linalg.qr(design, mode='economic', pivoting=True)
    diagonal = np.abs(np.diag(R))
    tolerance = 8*np.finfo(float).eps*max(design.shape)
    if len(diagonal) != A.shape[1] or np.min(diagonal) <= tolerance*np.max(diagonal):
        raise ValueError('non_estimable_predictor')
    work = linalg.solve_triangular(R, Q.T@target)
    coefficients = np.empty(A.shape[1]); coefficients[pivots] = work
    coefficients = coefficients/scales*sy
    if intercept is not None:
        coefficients[intercept] += center/A[0,intercept]
    # Factor the coefficient map directly, keeping the target's inverse-design
    # row in whitened coordinates for its variance and original-material map.
    permuted_map = linalg.solve_triangular(R, Q.T)
    coefficient_map = np.empty_like(permuted_map); coefficient_map[pivots] = permuted_map
    coefficient_map /= scales[:,None]
    target_map = coefficient_map[-1]
    influence = target_map if whitening is None else target_map @ whitening
    residual = target-Q@(Q.T@target)
    return {'coefficients': coefficients, 'response_scale': sy, 'residual_work': residual,
            'Q': Q, 'whitening': whitening, 'influence': influence,
            'target_map_norm': float(linalg.norm(target_map)), 'relative_roundoff': tolerance,
            'target_work_norm': float(linalg.norm(target))}


def _material_projection_diagonal(geometry):
    """Norms of residualized original-material columns, in bounded blocks."""
    Q, W = geometry['Q'], geometry['whitening']; n = len(Q)
    diagonal, precision_diagonal = np.empty(n), np.empty(n)
    for start in range(0,n,64):
        stop = min(n,start+64)
        if W is None:
            columns = np.zeros((n,stop-start)); columns[np.arange(start,stop),np.arange(stop-start)] = 1.
        else:
            columns = W[:,start:stop]
        residualized = columns-Q@(Q.T@columns)
        diagonal[start:stop] = np.sum(residualized*residualized, axis=0)
        precision_diagonal[start:stop] = np.sum(columns*columns, axis=0)
    return diagonal, precision_diagonal


def _deletion(ctx, x, ids, beta, min_group_count, cached):
    from engine import fixed_covariance_loo
    if cached is None:
        full, deleted, good, numeric_status = fixed_covariance_loo(ctx, x, return_numeric_status=True)
    else:
        if not isinstance(cached, (tuple, list)) or len(cached) not in (3,4):
            raise ValueError('Cached deletion must contain full, deleted and valid flags')
        full, deleted, good = cached[:3]
        numeric_status=cached[3] if len(cached)==4 else np.where(good,'OK','deletion_design_not_estimable')
    deleted, good = np.asarray(deleted, float), np.asarray(good)
    if deleted.shape != x.shape or good.shape != x.shape or good.dtype.kind != 'b' or not math.isfinite(float(full)) or not np.isclose(full, beta, rtol=1e-7, atol=1e-10) or not np.isfinite(deleted[good]).all():
        raise ValueError('Cached or calculated deletion does not match the fitted candidate')
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    rows = []
    for i, material in enumerate(ids):
        left = counts.copy(); left[inverse[i]] -= 1
        minimum = int(left.min())
        rows.append({'sample_id': material, 'deleted_beta': float(deleted[i]) if good[i] else None,
                     'change': float(deleted[i]-full) if good[i] else None,
                     'mathematically_estimable': bool(good[i] or numeric_status[i]=='deletion_effect_or_change_outside_numeric_range'),
                     'numeric_status': str(numeric_status[i]), 'remaining_min_group_count': minimum,
                     'below_min_group_count': bool(min_group_count is not None and minimum < min_group_count)})
    changes = np.abs(deleted-float(full)); good_indices = np.flatnonzero(good)
    worst = int(good_indices[np.argmax(changes[good])]) if len(good_indices) else None
    return {'status': 'complete' if good.all() else 'partial', 'full_beta': float(full),
            'max_abs_change': float(changes[good].max()) if good.any() else None,
            'direction_stable': bool(np.all(np.sign(deleted)==np.sign(full))) if good.all() else None,
            'tested_n': int(good.sum()), 'failed_n': int((~good).sum()),
            'below_min_group_count_n': sum(r['below_min_group_count'] for r in rows),
            'min_group_count': min_group_count, 'most_influential_sample': ids[worst] if worst is not None else None,
            'reused_cached_deletion': cached is not None, 'rows': rows,
            'scope': 'Deletion of original materials; full-data covariance shape fixed. No PCA, covariance or EB-prior refit. Group support is separate from mathematical estimability.'}


def _hc3(geometry, beta, se, df, mass):
    remaining, precision_diagonal = _material_projection_diagonal(geometry)
    leverage = 1-remaining
    if np.any(remaining <= geometry['relative_roundoff']**2*precision_diagonal):
        return {'status': 'not_estimable', 'reason': 'unit_or_numerically_unit_leverage', 'max_leverage': float(leverage.max())}
    adjusted = geometry['residual_work']/remaining
    robust_se = float(linalg.norm(geometry['influence']*adjusted))*geometry['response_scale']
    if not math.isfinite(robust_se) or robust_se <= 0:
        return {'status': 'not_estimable', 'reason': 'nonpositive_or_unresolved_HC3_standard_error'}
    # Reuse only the range-safe endpoint arithmetic. HC3 retains its own
    # sensitivity interpretation, not the iid reference coverage metadata.
    from engine import _raw_reference_interval
    bounds = _raw_reference_interval(beta, robust_se, df, mass)
    resolved = bounds['raw_reference_status'] != 'numeric_range_unresolved'
    return {'status': 'complete' if resolved else 'partial', 'se': robust_se, 'se_ratio': robust_se/se,
            'lower': bounds['raw_reference_lower'], 'upper': bounds['raw_reference_upper'],
            'endpoint_numeric_status': {key:bounds['raw_reference'][key]['numeric_status'] for key in ('lower','upper')},
            **({'reason':'HC3_interval_outside_numeric_range'} if not resolved else {}),
            'interval_mass': mass, 'reference_df': df, 'max_leverage': float(leverage.max()),
            'scope': 'OLS HC3 sandwich. t-reference sensitivity interval, not an exact small-sample coverage guarantee. Main classical SE remains unchanged.'}


def omitted_variable_sensitivity(beta, se, df, scenarios=None, interval_mass=.95):
    """Cinelli–Hazlett formulas, using classical OLS SE and one added variable."""
    beta = _number(beta, 'beta', -np.finfo(float).max, np.finfo(float).max)
    se = _number(se, 'classical se', np.nextafter(0.,1.), np.finfo(float).max)
    df = _number(df, 'residual df', 2, 10000000, True)
    cfg = resolve_config({'ovb_scenarios': scenarios if scenarios is not None else [], 'interval_mass': interval_mass})
    t = beta/se
    if not math.isfinite(t):
        return {'status': 'not_estimable', 'reason': 'nonfinite_classical_t'}
    f = abs(t)/math.sqrt(df)
    # Rationalized positive root of r^2+f^2*r-f^2=0. Select its
    # algebraically equivalent coordinate form without forming 2/f at tiny f
    # or 2*f at huge f.
    rv = (2*f/(f+math.hypot(f,2)) if f<=1 else 2/(1+math.hypot(1,2/f))) if f else 0.
    partial = (abs(t)/math.hypot(t, math.sqrt(df)))**2
    partial_state = 'below_binary64_range' if partial==0 and beta!=0 else 'finite'
    rv_state = 'below_binary64_range' if rv==0 and beta!=0 else 'finite'
    critical = float(stats.t.ppf((1+cfg['interval_mass'])/2, df-1)); rows = []
    for scenario in cfg['ovb_scenarios']:
        rd, ry = scenario['r2_exposure_confounder'], scenario['r2_outcome_confounder']
        if rd and ry and rd*ry < np.finfo(float).tiny:
            exponent=math.log(se)+.5*(math.log(df)+math.log(ry)+math.log(rd)-math.log1p(-rd))
            magnitude=math.exp(exponent) if exponent < math.log(np.finfo(float).max) else math.inf
        else:
            magnitude = se*math.sqrt(df*ry*rd/(1-rd))
        signed = float(np.sign(beta))*(1 if scenario['reduce'] else -1)*magnitude
        adjusted = beta-signed; adjusted_se = se*math.sqrt((1-ry)/(1-rd)*df/(df-1))
        if beta==0 and magnitude>0 and math.isfinite(magnitude) and math.isfinite(adjusted_se) and adjusted_se>0:
            rows.append({**scenario,'status':'partial','reason':'zero_estimate_has_no_reduction_direction',
                         'bias':magnitude,'signed_bias':None,'adjusted_beta':None,
                         'possible_adjusted_betas':[-magnitude,magnitude],'adjusted_se':adjusted_se,
                         'adjusted_df':df-1,'adjusted_t':None,'lower':None,'upper':None})
            continue
        if adjusted_se<=0 or not math.isfinite(adjusted_se):
            rows.append({**scenario,'status':'not_estimable','adjusted_df':df-1,
                         **dict.fromkeys(('bias','signed_bias','adjusted_beta','adjusted_se','adjusted_t','lower','upper')),
                         'reason':'adjusted_se_outside_numeric_range'})
            continue
        values = {'bias': magnitude, 'signed_bias': signed, 'adjusted_beta': adjusted,
                  'adjusted_se': adjusted_se, 'adjusted_t': adjusted/adjusted_se,
                  'lower': adjusted-critical*adjusted_se, 'upper': adjusted+critical*adjusted_se}
        finite = all(math.isfinite(v) for v in values.values())
        rows.append({**scenario, 'status': 'complete' if finite else 'not_estimable',
                     **{k:v if finite else None for k,v in values.items()}, 'adjusted_df': df-1,
                     **({'reason': 'nonfinite_sensitivity_arithmetic'} if not finite else {})})
    return {'status': 'complete' if all(r['status']=='complete' for r in rows) and partial_state==rv_state=='finite' else 'partial',
            'partial_r2':partial if partial_state=='finite' else None,
            'partial_r2_numeric_status':partial_state,
            'robustness_value_zero':rv if rv_state=='finite' else None,
            'robustness_value_numeric_status':rv_state,
            'classical_se': se, 'classical_t': t, 'residual_df': df, 'interval_mass': cfg['interval_mass'],
            'scenarios': rows, 'scenario_origin': 'Explicit hypothetical partial R-squared values; no automatic biological calibration.',
            'scope': 'OLS omitted-variable sensitivity; equal-strength RV reduces the point estimate to zero, not significance. No causal identification or confounder probability is produced.'}


def _bootstrap(A, y, ids, cfg, mass):
    order = np.argsort(np.array(ids), kind='stable'); ordered_ids = [ids[i] for i in order]
    A, y = A[order], y[order]
    normalized, response, column_scales, response_scale, _, _ = _fit_coordinates(A,y)
    seed_hex = hashlib.sha256(json.dumps({'seed': cfg['seed'], 'sample_ids': ordered_ids}, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf8')).hexdigest()[:16]
    rng = np.random.default_rng(int(seed_hex, 16)); draws = []; valid = []
    for index in range(cfg['draws']):
        weights = rng.dirichlet(np.ones(len(y))); root = np.sqrt(weights)
        try:
            fit, _, rank, _ = linalg.lstsq(normalized*root[:, None], response*root)
            if rank != A.shape[1] or not np.isfinite(fit).all():
                raise ValueError('rank_deficient_or_nonfinite_weighted_fit')
            value = float(fit[-1]/column_scales[-1]*response_scale); valid.append(value)
            draws.append({'draw': index+1, 'beta': value, 'status': 'complete'})
        except (ValueError, np.linalg.LinAlgError) as error:
            draws.append({'draw': index+1, 'beta': None, 'status': 'failed', 'reason': str(error)})
    n, total = len(valid), cfg['draws']; failed = total-n
    result = {'status': 'complete' if n==total else 'partial' if n else 'failed',
              'requested_draws': total, 'successful_draws': n, 'failed_draws': failed,
              'failed_fraction': failed/total, 'draws': draws, 'interval_mass': mass,
              'seed': cfg['seed'], 'derived_seed_hex': seed_hex, 'weight_sample_ids': ordered_ids,
              'rng': 'numpy.default_rng/PCG64 Dirichlet(alpha_i=1)', 'numpy_version': np.__version__,
              'independent_units_confirmed': True, 'interval_scope': 'conditional_on_successful_weighted_fits',
              'scope': 'Rubin Bayesian-bootstrap empirical-distribution WLS functional on independent original materials; distinct from EB effect posteriors. No correlated-GLS row bootstrap.'}
    if n:
        a = np.asarray(valid); low = (1-mass)/2
        result.update(mean=float(a.mean()), median=float(np.quantile(a, .5)), lower=float(np.quantile(a, low)), upper=float(np.quantile(a, 1-low)))
        probabilities = {'positive': float(np.mean(a>0)), 'negative': float(np.mean(a<0)), 'zero': float(np.mean(a==0))}
        result['direction_mcse'] = {key: math.sqrt(value*(1-value)/n) for key, value in probabilities.items()}
        for key, value in probabilities.items():
            result['prob_'+key] = value
            count = int(np.sum(a>0 if key=='positive' else a<0 if key=='negative' else a==0))
            result['prob_'+key+'_bounds'] = [count/total, (count+failed)/total]
    else:
        result.update(mean=None, median=None, lower=None, upper=None,
                      prob_positive=None, prob_negative=None, prob_zero=None,
                      direction_mcse={'positive': None, 'negative': None, 'zero': None},
                      prob_positive_bounds=[0.,1.], prob_negative_bounds=[0.,1.], prob_zero_bounds=[0.,1.])
    return result


def analyze_candidate(ctx, x, sample_ids, identity, config=None, min_group_count=None, *, loo=None, remaining_work=None):
    cfg = resolve_config(config); result = _record(identity, cfg)
    budget = min(cfg['max_candidate_work'], cfg['max_total_work'])
    if remaining_work is not None:
        budget = min(budget, _number(remaining_work, 'remaining_work', 0, 2000000000, True))
    result['work']['budget'] = budget
    if not cfg['enabled']:
        return result
    if not (any(cfg[key] for key in ('material_deletion','hc3','ovb')) or cfg['bootstrap']['enabled']):
        result['reason'] = 'no_candidate_checks_requested'
        result['work']['estimated'] = dict.fromkeys(('base', *SUBMETHODS, 'total'), 0)
        return result
    y, D, P, x, ids = _arrays(ctx, x, sample_ids)
    if min_group_count is not None:
        min_group_count = _number(min_group_count, 'min_group_count', 1, MAX_SAMPLES, True)
    work_config=cfg
    if cfg['ovb_practical']:
        from workstation_ovb_threshold import matches
        if not matches(cfg['ovb_practical'],identity):
            work_config={**cfg,'ovb_practical':None}
    estimated = estimate_work(ctx, work_config, loo=loo); result['work']['estimated'] = estimated
    def permitted(key):
        amount = estimated[key]
        if result['work']['completed']+amount > budget:
            result[key] = {'status': 'resource_limit', 'reason': 'declared_arithmetic_work_budget'}
            return False
        result['work']['completed'] += amount
        return True
    source_hash = hashlib.sha256()
    for a in (y, D, P, x):
        source_hash.update(str(a.shape).encode())
        for start in range(0,len(a),64):
            source_hash.update(np.asarray(a[start:start+64], dtype='<f8').tobytes())
    source_hash.update(json.dumps(ids, ensure_ascii=False).encode('utf8'))
    result['source'] = {'sample_ids': ids, 'sample_n': len(ids), 'fixed_design_columns': D.shape[1],
                        'context_sha256': source_hash.hexdigest(), 'model': identity.get('model'),
                        'covariance_scope': 'Supplied fitted context; original complete-case materials retained.'}
    if not permitted('base'):
        result['base'] = {}
        for key in SUBMETHODS:
            if cfg['bootstrap']['enabled'] if key=='bootstrap' else cfg[key]:
                result[key] = {'status': 'resource_limit', 'reason': 'candidate_base_fit_exceeds_budget'}
        result['status'] = 'resource_limit';return result
    A = np.column_stack([D, x]); is_ols = _is_ols(ctx, len(y))
    try:
        geometry = _qr_fit_geometry(A,y,_context_whitening(ctx,len(y)))
        coefficients = geometry['coefficients']
        if not np.isfinite(coefficients).all():
            raise ValueError('nonfinite_fitted_coefficients')
        df = len(y)-A.shape[1]
        residual_norm = float(linalg.norm(geometry['residual_work']))
        se = residual_norm/math.sqrt(df)*geometry['target_map_norm']*geometry['response_scale']
        if residual_norm <= geometry['relative_roundoff']*geometry['target_work_norm'] or not math.isfinite(se) or se<=0:
            raise ValueError('nonpositive_classical_variance')
        beta = float(coefficients[-1])
    except (ValueError, np.linalg.LinAlgError, FloatingPointError, OverflowError) as error:
        result['status'] = 'not_estimable'
        for key in SUBMETHODS:
            if cfg['bootstrap']['enabled'] if key=='bootstrap' else cfg[key]:
                result[key] = {'status': 'not_estimable', 'reason': str(error)}
        return result
    result['base'] = {'beta': beta, 'se': se, 'df': df, 'n': len(y), 'is_ols': bool(is_ols), 'h2': ctx.get('h2')}
    if cfg['material_deletion'] and permitted('material_deletion'):
        result['material_deletion'] = _deletion(ctx, x, ids, beta, min_group_count, loo)
    for key in ('hc3', 'ovb', 'bootstrap'):
        enabled = cfg['bootstrap']['enabled'] if key=='bootstrap' else cfg[key]
        if not enabled:continue
        if not is_ols:
            result[key] = {'status': 'not_applicable', 'reason': 'requires_identity_precision_and_h2_None'};continue
        if key=='bootstrap' and not cfg['bootstrap']['independent_units_confirmed']:
            result[key] = {'status': 'not_applicable', 'reason': 'independent_original_materials_not_confirmed'};continue
        if not permitted(key):continue
        if key=='hc3':result[key] = _hc3(geometry, beta, se, df, cfg['interval_mass'])
        elif key=='ovb':
            result[key] = omitted_variable_sensitivity(beta, se, df, cfg['ovb_scenarios'], cfg['interval_mass'])
            design = cfg['ovb_practical']
            if design:
                from workstation_ovb_threshold import includes_intercept, matches, practical, observed_benchmark
                if matches(design, identity):
                    if identity.get('coefficient_unit') and design['effect_unit']!=identity['coefficient_unit']:
                        result[key]['practical_threshold']={'scenario_status':'target_scale_mismatch'}
                        result[key]['status']='partial'
                    elif not includes_intercept(D):
                        result[key]['practical_threshold'] = {'scenario_status':'intercept_absent'}
                        result[key]['status'] = 'partial'
                    else:
                        checked = practical(beta, se, df, cfg['interval_mass'], design)
                        checked['observed_benchmark'] = observed_benchmark(D, x, y, design['benchmark_column'])
                        result[key]['practical_threshold'] = checked
                        bookmark = checked['observed_benchmark']
                        if checked['scenario_status']=='exposure_not_identifiable_at_r2_one' or (bookmark and bookmark['status']!='estimated'):
                            result[key]['status']='partial'
        else:result[key] = _bootstrap(A, y, ids, cfg['bootstrap'], cfg['interval_mass'])
    statuses = [result[k]['status'] for k in SUBMETHODS]
    if all(s=='disabled' for s in statuses):
        result['status'] = 'disabled'
    elif all(s in ('disabled','not_applicable','not_available') for s in statuses):
        result['status'] = 'not_applicable'
    else:
        result['status'] = 'partial' if any(s in ('partial','failed','not_estimable','resource_limit') for s in statuses) else 'complete'
    return result


def summarize(records, config=None, *, scope=None, source=None, likelihood_power=None):
    cfg = resolve_config(config)
    if not isinstance(records, list) or any(not isinstance(r, dict) for r in records):
        raise ValueError('Robustness records must be a list')
    rows = copy.deepcopy(records); scope = _json_copy(scope or {}, 'scope'); source = _json_copy(source or {}, 'source')
    counts = {key: dict(Counter(r.get(key, {}).get('status', 'not_available') for r in rows)) for key in SUBMETHODS}
    summary = {'candidate_n': len(rows), 'substatus_counts': counts,
               'work_completed': sum(r.get('work', {}).get('completed', 0) for r in rows)}
    if cfg['ovb_practical']:
        checked=[r['ovb']['practical_threshold'] for r in rows if 'practical_threshold' in r.get('ovb',{})]
        summary['practical_threshold_matches']=len(checked)
        summary['practical_threshold_estimable']=sum('point_threshold' in r for r in checked)
    for key in ('eligible_candidate_n','selected_candidate_n','not_selected_candidate_n'):
        if key in scope:summary[key] = scope[key]
    statuses = [r.get('status') for r in rows]
    if not cfg['enabled'] or statuses and all(s=='disabled' for s in statuses):
        status = 'disabled'
    elif not rows:
        status = 'not_available'
    elif all(s in ('not_applicable','not_available','disabled') for s in statuses):
        status = 'not_applicable'
    else:
        status = 'partial' if any(s not in ('complete','not_applicable','disabled') for s in statuses) else 'complete'
    output = {'schema': SCHEMA, 'status': status, 'config': cfg, 'scope': scope, 'source': source,
              'rows': rows, 'summary': summary, 'primary_estimates_changed': False,
              'scope_note': 'Supplementary association diagnostics; no changes to primary effects, SEs, posteriors or rankings.',
              'references': copy.deepcopy(REFERENCES), 'formulas': copy.deepcopy(FORMULAS)}
    if likelihood_power is not None:
        if not isinstance(likelihood_power, dict):
            raise ValueError('Likelihood-power results must be an object')
        output['likelihood_power'] = copy.deepcopy(likelihood_power)
    return output


def write_outputs(report, outdir):
    """Write an immutable report and spreadsheet-safe tables in a new directory."""
    result = copy.deepcopy(report); out = Path(outdir)
    # Validate before touching a destination; non-finite metadata cannot leave
    # a half-written export that appears to be a completed result.
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    files = ['robustness.json','candidate_summary.tsv','material_deletions.tsv','ovb_scenarios.tsv','bootstrap_draws.tsv']
    if result.get('config',{}).get('ovb_practical'):
        files.append('ovb_practical_thresholds.tsv')
    if 'likelihood_power' in result:
        files.extend(['likelihood_power.json','likelihood_power.tsv'])
    if out.is_symlink() or out.exists() and any((out/name).exists() for name in files):
        raise FileExistsError('Robustness outputs already exist or destination is linked')
    out.mkdir(parents=True, exist_ok=True)
    tables = {name: [] for name in files if name.endswith('.tsv')}
    for index, row in enumerate(result['rows'], 1):
        identity = {'candidate_index': index, **row.get('identity', {})}
        summary = {**identity, **row.get('base', {}), 'status': row.get('status')}
        for key in SUBMETHODS:
            for name, value in row.get(key, {}).items():
                if not isinstance(value, (dict,list)):
                    summary[key+'_'+name] = value
        tables['candidate_summary.tsv'].append(summary)
        practical = row.get('ovb',{}).get('practical_threshold')
        if practical and 'ovb_practical_thresholds.tsv' in tables:
            outrow={**identity,**practical}
            for name,value in list(outrow.items()):
                if isinstance(value,(dict,list)):
                    outrow[name]=json.dumps(value,ensure_ascii=False,allow_nan=False)
            tables['ovb_practical_thresholds.tsv'].append(outrow)
        for filename, data in [('material_deletions.tsv', row.get('material_deletion',{}).get('rows',[])),
                               ('ovb_scenarios.tsv', row.get('ovb',{}).get('scenarios',[])),
                               ('bootstrap_draws.tsv', row.get('bootstrap',{}).get('draws',[]))]:
            tables[filename].extend({**identity, **item} for item in data)
    if 'likelihood_power' in result:
        tables['likelihood_power.tsv'] = copy.deepcopy(result['likelihood_power'].get('rows', []))
        (out/'likelihood_power.json').write_text(json.dumps(result['likelihood_power'], ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    for filename, rows in tables.items():
        columns = list(dict.fromkeys(k for row in rows for k in row)) or ['candidate_index']
        with (out/filename).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, columns, delimiter='\t', lineterminator='\n'); writer.writeheader()
            for row in rows:
                clean = {}
                for key, value in row.items():
                    if isinstance(value, (dict,list)):value = json.dumps(value, ensure_ascii=False, allow_nan=False)
                    if isinstance(value, str) and value.startswith(('=','+','-','@','\t','\r')):value = "'"+value
                    clean[key] = value
                writer.writerow(clean)
    result['files'] = files
    (out/'robustness.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    return result

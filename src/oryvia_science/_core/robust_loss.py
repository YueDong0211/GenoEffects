"""Selected-marker robust loss comparisons on independent quantitative materials.

Each marker is adjusted for the same supplied covariates, with an OLS baseline,
fixed-initial-scale Huber M fit and fixed-df Student-t location/scale fit.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize, special, stats
from gxe_mixed import _ids, _matrix, _number, _plain, _digest, _write, _text

METHOD_ID = 'robust_loss'
SCHEMA = 'oryvia.robust_loss.v1'
LIMITS = {'max_samples': 5000, 'max_markers': 16, 'max_covariates': 20,
          'max_work': 300000000, 'max_condition': 1e8}
PAYLOAD_KEYS = {'sample_ids', 'genotype', 'marker_ids', 'phenotype', 'covariates',
                'covariate_names', 'trait', 'unit', 'provenance', 'config'}
CONFIG_KEYS = {'mode', 'independent_units_confirmed', 'missing_policy', 'huber_c',
               'student_df', 'confidence_level', 'max_iter', 'tolerance',
               'cv_folds', 'seed', 'huber_grid', 'student_df_grid'}
REFERENCES = [
    {'id': 'Huber1964', 'title': 'Huber PJ (1964). Robust Estimation of a Location Parameter. Annals of Mathematical Statistics 35:73–101.',
     'url': 'https://doi.org/10.1214/aoms/1177703732', 'supports': 'Piecewise quadratic/linear loss and bounded residual score.'},
    {'id': 'Huber1973', 'title': 'Huber PJ (1973). Robust Regression: Asymptotics, Conjectures and Monte Carlo. Annals of Statistics 1:799–821.',
     'url': 'https://doi.org/10.1214/aos/1176342503', 'supports': 'Regression M-estimation. Here the initial OLS-residual MAD scale is fixed during fitting.'},
    {'id': 'Lange1989', 'title': 'Lange KL, Little RJA, Taylor JMG (1989). Robust Statistical Modeling Using the t Distribution. Journal of the American Statistical Association 84:881–896.',
     'url': 'https://doi.org/10.1080/01621459.1989.10478852', 'supports': 'Student-t likelihood for heavy-tailed residuals. This implementation fits independent univariate errors with fixed degrees of freedom and multiple optimization starts.'},
    {'id': 'Sun2020', 'title': 'Sun Q, Zhou WX, Fan J (2020). Adaptive Huber Regression. Journal of the American Statistical Association 115:254–265.',
     'url': 'https://doi.org/10.1080/01621459.2018.1543124', 'supports': 'Further reading on sample-size/moment-adaptive Huber thresholds. The finite-grid CV selector implemented here is distinct and does not inherit that paper\'s guarantees.'},
    {'id': 'StatsmodelsHuberT', 'title': 'statsmodels: HuberT norm.',
     'url': 'https://www.statsmodels.org/stable/generated/statsmodels.robust.norms.HuberT.html', 'supports': 'Conventional default tuning constant 1.345 and residual-weight function.'},
    {'id': 'StatsmodelsOLSInfluence', 'title': 'statsmodels: OLSInfluence.',
     'url': 'https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.OLSInfluence.html', 'supports': 'Leverage, Cook distance and deleted-fit DFBETAS diagnostics.'},
]
FORMULAS = [{'id': 'robust_loss.huber',
  'latex': '\\widehat '
           'b=\\arg\\min_b\\sum_i\\rho_c((y_i-x_i^Tb)/s_0),\\quad\\rho_c(u)=\\begin{cases}u^2/2&|u|\\le '
           'c\\\\c|u|-c^2/2&|u|>c\\end{cases}',
  'meaning': 'Fixed s0 is the median-centered MAD of initial OLS residuals divided by the standard-normal '
             '0.75 quantile. Residual downweighting does not protect against arbitrary predictor leverage.',
  'symbols': {'X,x_i': 'full-rank adjusted design and its p-vector row, including intercept',
              'b': 'coefficient vector returned on original predictor/outcome units',
              's_0': 'fixed initial OLS residual MAD divided by Phi^-1(0.75); requires positive finite scale',
              'u_i': 'standardized residual (y_i-x_i^T b)/s_0',
              'c': 'positive dimensionless Huber threshold; default conventional 1.345, or explicit '
                   'manual/CV choice'},
  'units': 'rho and its sum are dimensionless; s_0 and residuals use phenotype units; each coefficient uses '
           'outcome per predictor unit.',
  'assumptions': ['Independent quantitative-material errors and complete admitted design.',
                  'Bounded residual score does not control arbitrary high-leverage predictors.'],
  'reference_urls': ['https://doi.org/10.1214/aoms/1177703732',
                     'https://doi.org/10.1214/aos/1176342503',
                     'https://www.statsmodels.org/stable/generated/statsmodels.robust.norms.HuberT.html']},
 {'id': 'robust_loss.student',
  'latex': '-\\ell(b,s)=n\\log '
           's+n\\log\\{\\sqrt{\\nu\\pi}\\Gamma(\\nu/2)/\\Gamma((\\nu+1)/2)\\}+\\frac{\\nu+1}{2}\\sum_i\\log[1+(y_i-x_i^Tb)^2/(\\nu '
           's^2)]',
  'meaning': 'Independent Student-t errors with fixed nu > 2; s is a scale, not a residual standard '
             'deviation. Its implied SD is s sqrt(nu/(nu-2)).',
  'symbols': {'n': 'admitted independent material count',
              'b,s': 'location-regression coefficients and positive residual scale',
              'nu': 'fixed degrees of freedom greater than two; conventional default scenario 5, manual or '
                    'training-CV choice',
              'Gamma': 'Euler gamma function',
              'y_i-x_i^T b': 'unstandardized residual'},
  'units': 'Scale s has phenotype units; density and log likelihood are relative to that measurement unit; '
           'variance is nu*s^2/(nu-2).',
  'assumptions': ['Independent Student errors with common fixed nu and fitted scale.',
                  'A local optimum requires numerical convergence diagnostics; scale is not a standard '
                  'deviation.'],
  'reference_urls': ['https://doi.org/10.1080/01621459.1989.10478852']},
 {'id': 'robust_loss.weights',
  'latex': 'w_i^{H}=\\min\\{1,c/|u_i|\\},\\quad w_i^t=(\\nu+1)/(\\nu+u_i^2)',
  'meaning': 'Weights describe the fitted residual contribution. They are not probabilities that a material '
             'is erroneous; Student-t weights can exceed one.',
  'symbols': {'u_i': 'residual divided by fixed s_0 for Huber, or by fitted s for Student',
              'c,nu': 'Huber threshold and Student degrees of freedom',
              'w_i^H,w_i^t': 'IRLS residual-contribution weights; at u=0 the Huber weight is one'},
  'units': 'All weights and standardized residuals are dimensionless.',
  'assumptions': ['These are score-derived weights under the respective fitted loss.',
                  'Weights are not probabilities of recording error and Student weights can exceed one.'],
  'reference_urls': ['https://doi.org/10.1214/aos/1176342503',
                     'https://doi.org/10.1080/01621459.1989.10478852',
                     'https://www.statsmodels.org/stable/generated/statsmodels.robust.norms.HuberT.html']},
 {'id': 'robust_loss.cook',
  'latex': 'h_i=x_i^T(X^TX)^{-1}x_i,\\quad '
           'D_i=\\frac{e_i^2}{p\\widehat\\sigma^2}\\frac{h_i}{(1-h_i)^2},\\quad b-b_{(-i)}=(X^TX)^{-1}x_i '
           'e_i/(1-h_i)',
  'meaning': 'p includes the intercept. DFBETAS divide each original-unit coefficient change by the '
             'deleted-fit residual SD and the corresponding full-design inverse-Gram diagonal square root.',
  'symbols': {'X,x_i': 'full-rank OLS design and row i, including p total columns',
              'b,b_{(-i)}': 'full OLS and exact deleted-material coefficients',
              'e_i,h_i': 'OLS residual and leverage; deletion formula requires h_i<1',
              'sigma_hat^2': 'OLS residual mean square with n-p degrees of freedom',
              'D_i': 'Cook distance; DFBETAS additionally use deleted-fit residual SD'},
  'units': 'Cook distance and leverage dimensionless; coefficient changes have original outcome/predictor '
           'units.',
  'assumptions': ['OLS baseline identity, not an exact deletion identity for robust fits.',
                  'Deleted fit must retain full rank and positive residual degrees of freedom; degenerate '
                  'deletions are flagged.'],
  'reference_urls': ['https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.OLSInfluence.html']},
 {'id': 'robust_loss.cv',
  'latex': 'CV(a)=n^{-1}\\sum_k\\sum_{i\\in F_k}|y_i-\\widehat y_i^{(-F_k)}(a)|',
  'meaning': 'Select loss tuning separately within Huber and Student-t by material-wise validation MAE. '
             'Every fold learns preprocessing and initial scale on training materials only.',
  'symbols': {'a': 'a declared tuning constant within one loss family: Huber c or Student nu',
              'F_k': 'held-out material fold k',
              'y_hat_i^{(-F_k)}': 'prediction after training-only preprocessing, scale and model fitting',
              'n': 'total admitted validation rows in the pooled criterion'},
  'units': 'MAE is original phenotype units; c and nu dimensionless.',
  'assumptions': ['Candidates are compared within their loss family on the same admitted rows.',
                  'Material-wise CV requires independent rows; it is not automatically kinship-aware or an '
                  'external validation.'],
  'reference_urls': ['https://doi.org/10.1214/aos/1176342503',
                     'https://doi.org/10.1080/01621459.1989.10478852']},
 {'id': 'robust_loss.centered_residual',
  'latex': r'z_{ij}=((a_{ij}-o_j)-d_j)/s_j,\quad \widehat\delta_i=s_y(b_0^*+\sum_j z_{ij}b_j^*),\quad e_i=((y_i-o_y)-d_y)-\widehat\delta_i',
  'meaning': 'This is the same fitted regression in retained training-centered coordinates, not an additional loss or a new model. It avoids subtracting two separately rounded large original-unit predictions.',
  'symbols': {'a_ij': 'original predictor j for material i; the intercept is represented separately',
              'o_j,d_j,s_j': 'training predictor origin, mean offset from that origin, and positive population SD',
              'o_y,d_y,s_y': 'corresponding training response origin, mean offset and positive population SD',
              'b_star': 'fitted standardized-coordinate coefficient vector, with intercept first',
              'delta_hat_i': 'predicted response offset from the training response mean',
              'e_i': 'original-unit residual; MAE, RMSE and validation loss use this residual'},
  'units': 'z and b_star are dimensionless; each predictor origin, offset and SD shares its predictor unit; delta_hat and e retain response units.',
  'assumptions': ['All transformations are fitted only on admitted training materials and reused unchanged for held-out materials.',
                  'The expression is an affine reparameterization of the stated OLS, Huber or Student model; no data-dependent response transformation is added.',
                  'Original-unit intercepts and fitted values still round to binary64; the retained coordinates and residuals are exported separately.'],
  'reference_urls': ['https://www.statsmodels.org/stable/generated/statsmodels.stats.outliers_influence.OLSInfluence.html']}]


def _settings(config):
    if config is None: config = {}
    if not isinstance(config, dict) or set(config) - CONFIG_KEYS:
        raise ValueError('Unknown robust_loss settings')
    c = {'mode': 'default', 'independent_units_confirmed': False, 'missing_policy': 'complete_case',
         'huber_c': 1.345, 'student_df': 5., 'confidence_level': .95,
         'max_iter': 300, 'tolerance': 1e-8, 'cv_folds': 5, 'seed': 20261023,
         'huber_grid': [1., 1.345, 2.], 'student_df_grid': [3., 5., 10.]}
    c.update(copy.deepcopy(config))
    if c['mode'] not in ('default', 'manual', 'data_driven'): raise ValueError('Unknown mode')
    if c['independent_units_confirmed'] is not True:
        raise ValueError('Confirm one independent material per row; related or repeated materials require an appropriate covariance model')
    if c['missing_policy'] not in ('error', 'complete_case'): raise ValueError('Unknown missing_policy')
    for key, low, high in [('huber_c', .25, 10.), ('student_df', 2.01, 100.),
                          ('confidence_level', .5, .999), ('tolerance', 1e-11, 1e-4)]:
        c[key] = _number(c[key], key)
        if not low <= c[key] <= high: raise ValueError(key + ' outside supported range')
    for key, low, high in [('max_iter', 10, 2000), ('cv_folds', 2, 10), ('seed', 0, 2147483647)]:
        v = _number(c[key], key)
        if v != int(v) or not low <= v <= high: raise ValueError(key + ' outside supported integer range')
        c[key] = int(v)
    for key, low, high in [('huber_grid', .25, 10.), ('student_df_grid', 2.01, 100.)]:
        if not isinstance(c[key], list) or not 2 <= len(c[key]) <= 6: raise ValueError(key + ' needs 2–6 candidates')
        values = [_number(x, key) for x in c[key]]
        if len(set(values)) != len(values) or any(x < low or x > high for x in values): raise ValueError(key + ' contains invalid/duplicate candidates')
        c[key] = sorted(values)
    if c['mode'] == 'default' and any(k in config for k in ('huber_c', 'student_df', 'huber_grid', 'student_df_grid', 'cv_folds')):
        raise ValueError('Select manual or data_driven mode to change loss tuning')
    if c['mode'] == 'manual' and any(k in config for k in ('huber_grid', 'student_df_grid', 'cv_folds')):
        raise ValueError('CV settings require data_driven mode')
    if c['mode'] == 'data_driven' and any(k in config for k in ('huber_c', 'student_df')):
        raise ValueError('Data-driven mode selects from grids; fixed loss parameters require manual mode')
    return c


def _validate(payload, config):
    if not isinstance(payload, dict) or set(payload) - PAYLOAD_KEYS: raise ValueError('Unknown robust_loss payload fields')
    if config is not None and 'config' in payload: raise ValueError('Supply config once')
    cfg = _settings(payload.get('config') if config is None else config)
    ids = _ids(payload.get('sample_ids'), 'sample_ids', 12, LIMITS['max_samples'])
    markers = _ids(payload.get('marker_ids'), 'marker_ids', 1, LIMITS['max_markers'])
    n = len(ids)
    G = _matrix(payload.get('genotype'), (n, len(markers)), 'genotype', True)
    y = _matrix(payload.get('phenotype'), (n,), 'phenotype', True)
    covnames = payload.get('covariate_names', [])
    if covnames: covnames = _ids(covnames, 'covariate_names', 1, LIMITS['max_covariates'])
    elif covnames != []: raise ValueError('covariate_names must be a list')
    C = _matrix(payload.get('covariates', [[] for _ in ids]), (n, len(covnames)), 'covariates', True)
    if set(covnames) & set(markers) or 'intercept' in covnames + markers: raise ValueError('Coefficient names must be distinct from markers and intercept')
    if cfg['missing_policy'] == 'error' and not all(np.isfinite(a).all() for a in (G, y, C)): raise ValueError('Missing values with missing_policy=error')
    for key in ('trait', 'unit'):
        if key in payload: _text(payload[key], key)
    if not isinstance(payload.get('provenance', {}), dict): raise ValueError('provenance must be an object')
    try: json.dumps(payload, allow_nan=False)
    except (ValueError, TypeError): raise ValueError('Inputs must contain finite JSON values') from None
    p = C.shape[1] + 2
    fits = 5
    if cfg['mode'] == 'data_driven': fits += cfg['cv_folds'] * (len(cfg['huber_grid']) + 4 * len(cfg['student_df_grid']))
    work = n * len(markers) * p * p * cfg['max_iter'] * fits
    if work > LIMITS['max_work']: raise ValueError('Requested robust-loss fits exceed the local work budget; reduce the selected marker panel, folds or candidate grid')
    return cfg, ids, markers, G, y, C, covnames, work


def validate_input(payload, config=None):
    cfg, ids, markers, G, y, C, names, work = _validate(payload, config)
    return {'status': 'READY', 'method_id': METHOD_ID, 'sample_n': len(ids),
            'marker_n': len(markers), 'config': cfg, 'estimated_work': work}


def _stable_center_scale(values):
    """Original-unit mean/SD and centered values without squaring small units."""
    offset = values - values[0]
    offset_mean = offset.mean(axis=0)
    centered = offset - offset_mean
    magnitude = np.max(np.abs(centered), axis=0)
    normalized = np.divide(centered, magnitude, out=np.zeros_like(centered), where=magnitude > 0)
    spread = magnitude * np.sqrt(np.mean(normalized * normalized, axis=0))
    return values[0] + offset_mean, spread, centered


def _prepare(A, y):
    n, q = A.shape
    if n < max(12, q + 5): raise ValueError('insufficient_complete_materials')
    center, spread, centered = _stable_center_scale(A)
    if np.any(spread <= np.finfo(float).eps * np.max(np.abs(A), axis=0) * 32): raise ValueError('constant_or_unresolved_predictor')
    X = np.column_stack([np.ones(n), centered/spread])
    cond = float(np.linalg.cond(X))
    if not np.isfinite(cond) or cond > LIMITS['max_condition']: raise ValueError('aliased_or_ill_conditioned_design')
    yc, ys, centered_y = _stable_center_scale(y)
    yc, ys = float(yc), float(ys)
    if ys <= np.finfo(float).eps * float(np.max(np.abs(y))) * 32: raise ValueError('constant_or_unresolved_outcome')
    z = centered_y/ys
    b = np.linalg.lstsq(X, z, rcond=None)[0]; e = z-X@b
    if float(e@e) <= np.finfo(float).eps * n * 32: raise ValueError('zero_or_unresolved_residual_variance')
    scale = float(np.median(np.abs(e-np.median(e))) / stats.norm.ppf(.75))
    if scale <= 1e-10: raise ValueError('zero_initial_residual_MAD')
    # Original coefficients = T @ standardized coefficients + response origin.
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        T = np.diag(np.r_[ys, ys/spread]); T[0, 1:] = -ys*center/spread
    if not np.isfinite(T).all() or np.any(np.diag(T)==0):
        raise ValueError('original_coefficient_units_outside_numeric_range; rescale the input units')
    return {'X': X, 'z': z, 'b': b, 'scale': scale, 'center': center, 'spread': spread,
            'predictor_origin': A[0].copy(), 'predictor_mean_offset': np.mean(A-A[0], axis=0),
            'y_origin': float(y[0]), 'y_mean_offset': float(np.mean(y-y[0])),
            'y_center': yc, 'y_scale': ys, 'T': T, 'condition': cond}


def _huber_objective(b, X, z, scale, c):
    u = (z-X@b)/scale; a = np.abs(u)
    rho = np.where(a <= c, .5*u*u, c*a-.5*c*c)
    return float(rho.mean()), -(X.T@np.clip(u, -c, c))/(len(z)*scale)


def _student_objective(v, X, z, nu):
    b, log_s = v[:-1], v[-1]; s = np.exp(log_s); r = (z-X@b)/s
    ratio = r*r/nu
    constant = .5*np.log(nu*np.pi)+special.gammaln(nu/2)-special.gammaln((nu+1)/2)
    value = log_s + constant + .5*(nu+1)*np.log1p(ratio).mean()
    score = (nu+1)*r/(nu+r*r)
    gradient = np.r_[-(X.T@score)/(len(z)*s), 1.-np.mean((nu+1)*r*r/(nu+r*r))]
    return float(value), gradient


def _fit(pre, method, parameter, cfg):
    X, z, b0, scale = pre['X'], pre['z'], pre['b'], pre['scale']
    if method == 'ols':
        return {'status': 'complete', 'b': b0, 'scale': math.sqrt(float(np.sum((z-X@b0)**2)/(len(z)-X.shape[1]))),
                'weights': np.ones(len(z)), 'iterations': 0, 'gradient_norm': float(np.max(np.abs(X.T@(z-X@b0)))/len(z)),
                'objective': float(np.mean((z-X@b0)**2)), 'objective_label': 'mean_squared_residual_standardized'}
    options = {'maxiter': cfg['max_iter'], 'maxfun': cfg['max_iter']*20,
               'ftol': cfg['tolerance']*.01, 'gtol': cfg['tolerance'], 'maxls': 30}
    if method == 'huber':
        f = lambda b: _huber_objective(b, X, z, scale, parameter)
        fit = optimize.minimize(f, b0, jac=True, method='L-BFGS-B', options=options)
        b = fit.x; u = (z-X@b)/scale
        gradient = float(np.max(np.abs(f(b)[1])))
        ok = bool(fit.success and gradient <= max(1e-5, math.sqrt(cfg['tolerance'])))
        weights = np.ones(len(u)); np.divide(parameter, np.abs(u), out=weights, where=np.abs(u)>parameter)
        return {'status': 'complete' if ok else 'not_converged', 'b': b, 'scale': scale,
                'weights': weights,
                'iterations': int(fit.nit), 'gradient_norm': gradient, 'objective': float(fit.fun),
                'optimizer_message': str(fit.message), 'objective_label': 'mean_Huber_loss_fixed_initial_scale'}
    hub = _fit(pre, 'huber', 1.345, cfg)
    starts = [(b0, scale), (hub['b'], scale), (b0, max(scale, float(np.std(z-X@b0))))]
    trials = []
    for b, s in starts:
        f = lambda v: _student_objective(v, X, z, parameter)
        fit = optimize.minimize(f, np.r_[b, np.log(s)], jac=True, method='L-BFGS-B',
                                bounds=[(None, None)]*len(b)+[(-14., 14.)], options=options)
        gradient = float(np.max(np.abs(f(fit.x)[1])))
        boundary = abs(fit.x[-1]) >= 14.-1e-5
        ok = bool(fit.success and np.isfinite(fit.fun) and not boundary and gradient <= max(1e-5, math.sqrt(cfg['tolerance'])))
        trials.append((ok, fit, gradient, boundary))
    valid = [t for t in trials if t[0]]
    ok, fit, gradient, boundary = min(valid or trials, key=lambda t: t[1].fun)
    b, s = fit.x[:-1], float(np.exp(fit.x[-1])); u = (z-X@b)/s
    return {'status': 'complete' if ok else 'scale_boundary' if boundary else 'not_converged',
            'b': b, 'scale': s, 'weights': (parameter+1)/(parameter+u*u),
            'iterations': int(sum(t[1].nit for t in trials)+hub['iterations']),
            'gradient_norm': gradient, 'objective': float(fit.fun), 'objective_label': 'mean_negative_loglik_standardized',
            'optimizer_message': str(fit.message), 'starts': [{'converged': t[0], 'objective': float(t[1].fun),
              'iterations': int(t[1].nit), 'gradient_norm': t[2], 'scale_boundary': t[3]} for t in trials]}


def _original(pre, fit):
    with np.errstate(over='ignore', invalid='ignore'):
        b = pre['T']@fit['b']; b[0] += pre['y_center']
    if not np.isfinite(b).all():raise ValueError('Fitted original-unit coefficients exceed the numeric range; rescale the input units')
    return b


def _prediction_residual(pre, fit, A, y):
    """Evaluate in the same training-centered coordinates used for fitting."""
    transformed = ((A-pre['predictor_origin'])-pre['predictor_mean_offset'])/pre['spread']
    offset = pre['y_scale']*(fit['b'][0]+transformed@fit['b'][1:])
    fitted = pre['y_origin']+(pre['y_mean_offset']+offset)
    # Fitted values must round in original units; residuals need not suffer
    # that extra rounding of a potentially very large response intercept.
    residual = ((y-pre['y_origin'])-pre['y_mean_offset'])-offset
    return fitted, residual


def _cv(A, y, ids, cfg):
    folds = cfg['cv_folds']; assignment = np.empty(len(ids), int)
    order = np.array(sorted(range(len(ids)), key=lambda i: ids[i]))
    order = np.random.default_rng(cfg['seed']).permutation(order)
    assignment[order] = np.arange(len(ids)) % folds
    scores = []; diagnostics = []; selections = {}
    for method, grid in [('ols', [None]), ('huber', cfg['huber_grid']), ('student_t', cfg['student_df_grid'])]:
        for value in grid:
            total = 0.; count = 0; valid = True
            for fold in range(folds):
                train = assignment != fold; test = ~train
                entry = {'model': method, 'parameter': value, 'fold': fold+1, 'train_n': int(train.sum()), 'validation_n': int(test.sum())}
                try:
                    pre = _prepare(A[train], y[train]); fit = _fit(pre, method, value, cfg)
                    entry.update(status=fit['status'], iterations=fit['iterations'], gradient_norm=fit['gradient_norm'],
                                 predictor_center=pre['center'].tolist(), predictor_scale=pre['spread'].tolist(),
                                 initial_residual_scale=pre['scale']*pre['y_scale'])
                    if fit['status'] != 'complete': valid = False
                    else:
                        _, residual = _prediction_residual(pre, fit, A[test], y[test])
                        error = float(np.abs(residual).sum()); total += error; count += int(test.sum())
                        entry['mae'] = error/int(test.sum())
                except (ValueError, np.linalg.LinAlgError) as exc:
                    entry.update(status='not_estimable', reason=str(exc)); valid = False
                diagnostics.append(entry)
            scores.append({'model': method, 'parameter': value, 'status': 'complete' if valid and count == len(ids) else 'incomplete_folds',
                           'validation_n': count, 'mae': total/count if valid and count == len(ids) else None})
    for method in ('huber', 'student_t'):
        complete = [s for s in scores if s['model'] == method and s['status'] == 'complete']
        if complete: selections[method] = min(complete, key=lambda s: (s['mae'], s['parameter']))['parameter']
    return selections, scores, diagnostics, [{'sample_id': s, 'fold': int(f+1)} for s, f in zip(ids, assignment)]


def _influence(pre, ols, ids, names, cfg):
    X, z, b = pre['X'], pre['z'], ols['b']; n, p = X.shape
    # Do not form X.T @ X: it squares the condition number and can corrupt
    # leverage and standard errors while the accepted design is still full rank.
    # X+ = V diag(1/s) U.T; transformed factors give original-unit variances
    # as sums of squares without cancellation between large Gram entries.
    U, singular, Vt = np.linalg.svd(X, full_matrices=False)
    with np.errstate(over='ignore', invalid='ignore'):
        factor = pre['T'] @ (Vt.T / singular)
    if not np.isfinite(factor).all():raise ValueError('Original-unit OLS uncertainty exceeds the numeric range; rescale the input units')
    original_pinv = factor @ U.T
    # Form the square root of each diagonal directly. Squaring a perfectly
    # representable small coefficient unit first can turn its SE into zero.
    original_inverse_sd = np.asarray([math.hypot(*(float(v) for v in row)) for row in factor])
    e = z - U @ (U.T @ z); rss = float(e@e)
    h = np.sum(U * U, axis=1); mse = rss/(n-p)
    rows = []
    for i, sample in enumerate(ids):
        row = {'sample_id': sample, 'leverage': float(h[i]), 'residual': float(e[i]*pre['y_scale'])}
        if 1-h[i] <= 1e-10:
            row.update(status='deletion_not_estimable', reason='unit_leverage', cook_distance=None, dfbetas=None)
        else:
            deleted_mse = (rss-e[i]**2/(1-h[i]))/(n-p-1)
            delta = original_pinv[:, i] * (e[i]/(1-h[i]))
            row.update(cook_distance=float(e[i]**2*h[i]/(p*mse*(1-h[i])**2)),
                       coefficient_change=dict(zip(names, delta.tolist())))
            if deleted_mse <= np.finfo(float).eps*mse:
                row.update(status='deleted_variance_not_estimable', dfbetas=None)
            else:
                dfb = (delta/original_inverse_sd)/math.sqrt(deleted_mse)
                row.update(status='complete', dfbetas=dict(zip(names, dfb.tolist())))
        rows.append(row)
    se = math.sqrt(mse)*original_inverse_sd; beta = _original(pre, ols)
    if not np.isfinite(se).all() or np.any(se<=0):raise ValueError('Nonzero OLS standard errors exceed the numeric range; rescale the input units')
    critical = stats.t.ppf((1+cfg['confidence_level'])/2, n-p)
    intervals = {name: {'beta': float(v), 'se': float(s), 'lower': float(v-critical*s), 'upper': float(v+critical*s)}
                 for name, v, s in zip(names, beta, se)}
    return rows, intervals


def example():
    from platform_runtime import registered_example
    return json.loads((registered_example('robust_loss')).read_text(encoding='utf8'))['request']


def analyze(payload, config=None, outdir=None):
    raw = copy.deepcopy(payload); raw_cfg = copy.deepcopy(config)
    cfg, ids, markers, G, y, C, covnames, work = _validate(payload, config)
    rows = []; influences = []; weights = []; cv_scores = []; cv_folds = []; fold_map = []; excluded = []
    for j, marker in enumerate(markers):
        good = np.isfinite(y) & np.isfinite(G[:, j]) & np.isfinite(C).all(axis=1)
        retained = [s for s, ok in zip(ids, good) if ok]
        excluded.extend({'marker_id': marker, 'sample_id': s, 'reason': 'missing_required_value'} for s, ok in zip(ids, good) if not ok)
        A = np.column_stack([C[good], G[good, j]]); yy = y[good]; names = ['intercept', *covnames, marker]
        try: pre = _prepare(A, yy)
        except (ValueError, np.linalg.LinAlgError) as exc:
            rows.extend({'marker_id': marker, 'model': m, 'status': 'not_estimable', 'reason': str(exc), 'sample_n': len(yy)} for m in ('ols', 'huber', 'student_t'))
            continue
        selected = {'huber': cfg['huber_c'], 'student_t': cfg['student_df']}
        if cfg['mode'] == 'data_driven':
            selected, scores, diagnostics, mapping = _cv(A, yy, retained, cfg)
            cv_scores.extend({'marker_id': marker, **r} for r in scores)
            cv_folds.extend({'marker_id': marker, **r} for r in diagnostics)
            fold_map.extend({'marker_id': marker, **r} for r in mapping)
        ols = _fit(pre, 'ols', None, cfg)
        influence, intervals = _influence(pre, ols, retained, names, cfg)
        influences.extend({'marker_id': marker, **r} for r in influence)
        for method in ('ols', 'huber', 'student_t'):
            parameter = selected.get(method)
            if method != 'ols' and parameter is None:
                rows.append({'marker_id': marker, 'model': method, 'status': 'not_estimable', 'reason': 'no_complete_CV_candidate', 'sample_n': len(yy)})
                continue
            fit = ols if method == 'ols' else _fit(pre, method, parameter, cfg)
            beta = _original(pre, fit); prediction, residual = _prediction_residual(pre, fit, A, yy)
            row = {k: v for k, v in fit.items() if k not in ('b', 'weights', 'scale')}
            row.update(marker_id=marker, model=method, parameter=parameter, sample_n=len(yy),
                       coefficients=dict(zip(names, beta.tolist())), beta=float(beta[-1]),
                       residual_scale=fit['scale']*pre['y_scale'], initial_residual_scale=pre['scale']*pre['y_scale'],
                       mae=float(np.mean(np.abs(residual))), rmse=math.hypot(*(float(v) for v in residual))/math.sqrt(len(residual)),
                       design_condition=pre['condition'], intervals=intervals if method == 'ols' else None,
                       prediction_coordinates={'predictor_origin': pre['predictor_origin'],
                           'predictor_mean_offset': pre['predictor_mean_offset'], 'predictor_scale': pre['spread'],
                           'outcome_origin': pre['y_origin'], 'outcome_mean_offset': pre['y_mean_offset'],
                           'outcome_scale': pre['y_scale'], 'standardized_coefficients': fit['b']})
            if method == 'student_t': row['implied_residual_sd'] = row['residual_scale']*math.sqrt(parameter/(parameter-2))
            rows.append(row)
            weights.extend({'marker_id': marker, 'model': method, 'sample_id': s, 'fitted': float(f), 'residual': float(r), 'residual_weight': float(w)}
                           for s, f, r, w in zip(retained, prediction, residual, fit['weights']))
    complete = sum(r['status'] == 'complete' for r in rows)
    result = {'schema': SCHEMA, 'method_id': METHOD_ID, 'status': 'complete' if complete == len(rows) else 'partial' if complete else 'not_estimable',
        'config': cfg, 'trait': payload.get('trait', ''), 'unit': payload.get('unit', ''), 'rows': rows,
        'summary': {'input_materials': len(ids), 'markers': len(markers), 'model_fits': len(rows), 'complete_fits': complete,
                    'excluded_marker_material_pairs': len(excluded), 'estimated_work': work},
        'influence': influences, 'material_fits': weights, 'cv_scores': cv_scores, 'cv_folds': cv_folds,
        'fold_map': fold_map, 'excluded_records': excluded,
        'scope': {'estimand': 'Separate marker associations conditional on supplied covariates; robust location need not equal the OLS conditional mean under asymmetric residuals.',
                  'independence': 'One independent material per row; no kinship, clusters or repeated measurements.',
                  'uncertainty': 'OLS pointwise t intervals use homoskedastic Gaussian residual theory. Huber and Student-t report fitted coefficients and residual weights without inferential P values or intervals.',
                  'influence': 'OLS diagnostics do not remove materials. Residual weights are not error probabilities and do not solve arbitrary high-leverage predictor contamination.',
                  'student_t': 'Fixed-df, three-start local likelihood optimization; reports stationarity and all starts, not a certified global optimum.',
                  'selection': 'CV tunes each loss family by validation MAE, not association significance. Tuning scores are not independent post-selection performance estimates.',
                  'cross_loss_comparison': 'Compare original-unit coefficients, residual MAE and RMSE; objectives from different loss families have different normalizations.',
                  'residual_arithmetic': 'Fitting, validation and residuals use retained training-centered coordinates. Original-unit fitted values and intercepts round separately; residuals are not recomputed by subtracting those rounded outputs.',
                  'scale': 'Huber scale is frozen at initial OLS residual MAD; Student-t scale is jointly fitted. No automatic response transform or observation deletion.'},
        'receipt': {'input_sha256': _digest(raw), 'config_sha256': _digest(cfg), 'source_modified': False,
                    'sample_ids': ids, 'numpy_version': np.__version__, 'scipy_version': scipy.__version__,
                    'work_budget': LIMITS['max_work'], 'fit_scope': 'selected_marker_panel'},
        'provenance': copy.deepcopy(payload.get('provenance', {})), 'references': REFERENCES, 'formulas': FORMULAS, 'files': []}
    result = _plain(result)
    if outdir is not None:
        out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
        tables = {'robust_loss_models.tsv': rows, 'robust_loss_influence.tsv': influences,
                  'robust_loss_materials.tsv': weights, 'robust_loss_cv_scores.tsv': cv_scores,
                  'robust_loss_cv_folds.tsv': cv_folds, 'robust_loss_fold_map.tsv': fold_map,
                  'robust_loss_excluded.tsv': excluded}
        files = [*tables, 'robust_loss_replay.json', 'robust_loss.json']
        if any((out/name).exists() for name in files): raise ValueError('Refusing to overwrite existing robust_loss exports')
        for name, table in tables.items(): _write(out/name, table)
        (out/'robust_loss_replay.json').write_text(json.dumps({'payload': raw, 'config': raw_cfg}, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        result['files'] = files
        (out/'robust_loss.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    return result


def _native_entry():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True); parser.add_argument('--outdir', required=True)
    from numeric_json import loads as load_scientific_json
    args = parser.parse_args(); request = load_scientific_json(Path(args.input).read_text(encoding='utf8')); request = request.get('request', request)
    result = analyze(request.get('payload', request), request.get('config') if 'payload' in request else None, args.outdir)
    print(json.dumps({'status': result['status'], 'summary': result['summary']}, ensure_ascii=False))

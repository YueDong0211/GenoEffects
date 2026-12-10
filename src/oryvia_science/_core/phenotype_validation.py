"""Nested, sample- or explicitly group-held-out continuous phenotype prediction.

Every imputation, scale, variance screen, PCA and ridge choice is learned inside
its own training fold.  This is a prediction validation, not a coefficient
posterior, association test or causal analysis.  No relationship matrix or
full-cohort PCA is accepted as an implicit substitute for training-fold fitting.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import numbers
import sys
from pathlib import Path

import numpy as np
from numeric_result import legacy_json_value as _clean

SCHEMA = 'oryvia.phenotype_validation.v1'
METHOD_ID = 'phenotype_validation'
PAYLOAD_KEYS = {'sample_ids', 'genotype', 'marker_ids', 'outcome', 'covariates',
                'covariate_names', 'groups', 'provenance', 'forecast_target', 'frozen_score_transfer', 'hierarchical_forecast'}
CONFIG_KEYS = {'split_mode', 'outer_folds', 'inner_folds', 'seed', 'lambda_grid',
               'max_features', 'n_pcs'}
LIMITS = {'max_samples': 3000, 'max_markers': 8192, 'max_cells': 1000000,
          'max_covariates': 20, 'max_svd_work': 6000000000,
          'max_fits': 110, 'max_lambda_values': 32}
REFERENCES = [
    {'id': 'Roberts2017', 'title': 'Roberts et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40:913–929.',
     'url': 'https://doi.org/10.1111/ecog.02881',
     'supports': 'Choose holdout blocks to match dependence and the intended prediction task; explicit supplied groups are not inferred ancestry or kinship.'},
    {'id': 'VarmaSimon2006', 'title': 'Varma and Simon (2006). Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics 7:91.',
     'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/',
     'supports': 'Repeat model selection and preprocessing within each outer training sample; tuning loss is not the independent outer prediction error.'},
    {'id': 'HoerlKennard1970', 'title': 'Hoerl and Kennard (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. Technometrics 12:55–67.',
     'url': 'https://doi.org/10.1080/00401706.1970.10488634',
     'supports': 'Quadratic ridge regularization of regression coefficients. This implementation leaves the declared adjustment design unpenalized.'},
]
FORMULAS = [{'id': 'validation.ridge',
  'latex': '(\\hat\\gamma,\\hat '
           'b)=\\arg\\min_{\\gamma,b}\\{n_T^{-1}\\|y_T-D_T\\gamma-Z_Tb\\|_2^2+\\lambda\\|b\\|_2^2\\}',
  'meaning': 'D is an unpenalized intercept, explicit observed covariates and optional training-fitted PCs. '
             'Z is the training-imputed and standardized marker panel.',
  'symbols': {'T,n_T': 'current training row set and row count',
              'D_T,gamma': 'unpenalized intercept, supplied covariates and training PCs, with corresponding '
                           'coefficients',
              'Z_T,b': 'training-imputed, training-standardized marker design and penalized coefficients',
              'lambda': 'positive dimensionless tuning setting; the residual term is divided by n_T'},
  'units': 'Both objective terms have squared outcome units; b is outcome per standardized marker unit.',
  'assumptions': ['Imputation, scaling and PCs use training rows only.',
                  'Predictive ridge does not identify every aliased original-column effect.'],
  'reference_urls': ['https://doi.org/10.1080/00401706.1970.10488634',
                     'https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/']},
 {'id': 'validation.inner',
  'latex': '\\hat\\lambda_T=\\arg\\min_{\\lambda\\in\\Lambda}\\frac{\\sum_{v\\in\\mathrm{inner}(T)}\\sum_{i\\in '
           'v}(y_i-\\hat y_i^{(-v,\\lambda)})^2}{\\sum_{v\\in\\mathrm{inner}(T)}|v|}',
  'meaning': 'Each inner fold refits every transformation without its held-out observations. Exact loss ties '
             'choose the larger lambda.',
  'symbols': {'Lambda': 'finite prespecified set of positive ridge settings',
              'v': 'inner held-out fold within outer training set T',
              'y_hat_i^{(-v,lambda)}': 'prediction with all preprocessing refitted without v',
              '|v|': 'number of admitted validation materials in v'},
  'units': 'Criterion is squared outcome units; lambda dimensionless.',
  'assumptions': ['Inner validation selects the setting, and larger lambda breaks exact loss ties.',
                  'Group splitting withholds whole groups rather than treating related rows as independent.'],
  'reference_urls': ['https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/',
                     'https://doi.org/10.1111/ecog.02881']},
 {'id': 'validation.outer',
  'latex': '\\mathrm{RMSE}_{\\mathrm{outer}}=\\sqrt{N^{-1}\\sum_i(y_i-\\hat y_i^{(-\\mathrm{fold}(i))})^2}',
  'meaning': 'Each retained observation is predicted exactly once by a model that did not use its outcome or '
             'genotype when fitting preprocessing.',
  'symbols': {'N': 'total admitted outer held-out materials, each predicted exactly once',
              'fold(i)': 'outer validation fold containing material i',
              'y_i': 'observed original-unit outcome',
              'y_hat_i^{(-fold(i))}': 'prediction by training/selection excluding that outer fold'},
  'units': 'RMSE has original outcome units.',
  'assumptions': ['Raw panel must not have been selected using the same outcomes before entry.',
                  'RMSE evaluates the fitted procedure for the declared split task; it is not a causal '
                  'effect or an independent-cohort guarantee.'],
  'reference_urls': ['https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/',
                     'https://doi.org/10.1111/ecog.02881']}]


def _digest(value):
    return hashlib.sha256(json.dumps(_clean(value), ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()


def _integer(value, name, lower, upper):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)) or int(value) != value or not lower <= value <= upper:
        raise ValueError(f'{name} must be an integer in [{lower},{upper}]')
    return int(value)


def _numeric(value, name, shape=None, missing=False):
    if not isinstance(value, list): raise ValueError(name + ' must be an array')
    try:
        obj = np.asarray(value, dtype=object)
    except (TypeError, ValueError): raise ValueError(name + ' must be rectangular') from None
    if shape is not None and obj.shape != tuple(shape): raise ValueError(name + ' dimensions do not align')
    for v in obj.flat:
        if v is None and missing: continue
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real) or not math.isfinite(float(v)):
            raise ValueError(name + ' must contain finite numbers' + (' or null' if missing else ''))
    try: out = np.asarray(value, dtype=float)
    except (ValueError, TypeError, OverflowError): raise ValueError(name + ' cannot be represented numerically') from None
    if np.isinf(out).any(): raise ValueError(name + ' exceeds finite arithmetic')
    return out


def _identifiers(values, name, expected=None):
    if not isinstance(values, list) or (expected is not None and len(values) != expected) or not values or any(not isinstance(v, str) or not v.strip() or len(v) > 240 for v in values) or len(set(values)) != len(values):
        raise ValueError(name + ' must be unique nonempty text identifiers')
    return list(values)


def _config(config=None):
    if config is not None and not isinstance(config, dict): raise ValueError('config must be an object')
    cfg = copy.deepcopy(config or {})
    if set(cfg) - CONFIG_KEYS: raise ValueError('Unknown phenotype validation settings: ' + ', '.join(sorted(set(cfg) - CONFIG_KEYS)))
    result = {'split_mode': cfg.get('split_mode', 'material'),
              'outer_folds': _integer(cfg.get('outer_folds', 5), 'outer_folds', 2, 10),
              'inner_folds': _integer(cfg.get('inner_folds', 3), 'inner_folds', 2, 10),
              'seed': _integer(cfg.get('seed', 20261022), 'seed', 0, 2147483647),
              'n_pcs': _integer(cfg.get('n_pcs', 0), 'n_pcs', 0, 20),
              'max_features': cfg.get('max_features')}
    if result['split_mode'] not in ('material', 'group'): raise ValueError('split_mode must be material or group')
    if result['max_features'] is not None:
        result['max_features'] = _integer(result['max_features'], 'max_features', 1, LIMITS['max_markers'])
    grid = cfg.get('lambda_grid', [.001, .01, .1, 1., 10., 100.])
    if not isinstance(grid, list) or not 1 <= len(grid) <= LIMITS['max_lambda_values']:
        raise ValueError('lambda_grid requires 1 to 32 positive finite values')
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real) or not math.isfinite(float(v)) or not 1e-12 <= v <= 1e12 for v in grid):
        raise ValueError('lambda_grid values must be finite and in [1e-12,1e12]')
    if len(set(grid)) != len(grid): raise ValueError('lambda_grid values must be unique')
    result['lambda_grid'] = sorted(float(v) for v in grid)
    return result


def _folds(n, groups, mode, count, seed):
    rng = np.random.default_rng(seed)
    if mode == 'material':
        if n < count: raise ValueError('There are fewer observed samples than folds')
        return [np.sort(a) for a in np.array_split(rng.permutation(n), count)]
    labels = sorted(set(groups))
    if len(labels) < count: raise ValueError('Group holdout needs at least as many distinct groups as folds, including inside each outer training fold')
    # Randomize only size ties, then balance whole groups without splitting one.
    rng.shuffle(labels)
    labels.sort(key=lambda g: -sum(x == g for x in groups))
    buckets = [[] for _ in range(count)]; loads = [0] * count
    for label in labels:
        ids = [i for i, g in enumerate(groups) if g == label]
        b = int(np.argmin(loads)); buckets[b].extend(ids); loads[b] += len(ids)
    return [np.asarray(sorted(a), dtype=int) for a in buckets]


def _prepare_input(payload, config=None):
    if not isinstance(payload, dict): raise ValueError('payload must be an object')
    if set(payload) - PAYLOAD_KEYS: raise ValueError('Unknown phenotype validation fields: ' + ', '.join(sorted(set(payload) - PAYLOAD_KEYS)))
    cfg = _config(config)
    samples = _identifiers(payload.get('sample_ids'), 'sample_ids')
    markers = _identifiers(payload.get('marker_ids'), 'marker_ids')
    n, p = len(samples), len(markers)
    if not 12 <= n <= LIMITS['max_samples'] or p > LIMITS['max_markers'] or n*p > LIMITS['max_cells']:
        raise ValueError('Validation supports 12–3000 samples, up to 8192 markers and 1000000 matrix cells')
    X = _numeric(payload.get('genotype'), 'genotype', (n, p), missing=True)
    y = _numeric(payload.get('outcome'), 'outcome', (n,), missing=True)
    raw_C = payload.get('covariates', [[] for _ in samples])
    if not isinstance(raw_C, list) or len(raw_C) != n or any(not isinstance(row, list) for row in raw_C): raise ValueError('covariates dimensions do not align')
    q = len(raw_C[0]); C = _numeric(raw_C, 'covariates', (n, q), missing=True)
    if q > LIMITS['max_covariates']: raise ValueError('At most 20 declared covariates are supported')
    names = payload.get('covariate_names', ['covariate_' + str(i+1) for i in range(q)])
    if q: names = _identifiers(names, 'covariate_names', q)
    elif names != []: raise ValueError('covariate_names must match zero covariate columns')
    groups = payload.get('groups')
    if groups is not None:
        if not isinstance(groups, list) or len(groups) != n or any(not isinstance(g, str) or not g.strip() or len(g) > 240 for g in groups):
            raise ValueError('groups must contain one nonempty text label per original sample')
    if cfg['split_mode'] == 'group' and groups is None: raise ValueError('Explicit groups are required for group holdout')
    keep = np.isfinite(y) & np.isfinite(C).all(axis=1)
    excluded = [{'sample_id': samples[i], 'reason': ','.join(k for k, failed in [('outcome_missing', not np.isfinite(y[i])), ('covariate_missing', not np.isfinite(C[i]).all())] if failed)} for i in np.flatnonzero(~keep)]
    X, y, C = X[keep], y[keep], C[keep]
    samples = [s for s, k in zip(samples, keep) if k]
    groups = [g for g, k in zip(groups, keep) if k] if groups is not None else None
    if len(samples) < 12: raise ValueError('At least 12 observed outcomes with complete declared covariates are required')
    outer = _folds(len(samples), groups, cfg['split_mode'], cfg['outer_folds'], cfg['seed'])
    fits = cfg['outer_folds']*(cfg['inner_folds']+1)
    if fits > LIMITS['max_fits']: raise ValueError('Requested nested folds exceed the 110 preprocessing-fit budget')
    effective_p = min(p, cfg['max_features'] or p)
    work = 0
    for j, held in enumerate(outer):
        train = np.setdiff1d(np.arange(len(samples)), held)
        inn = _folds(len(train), [groups[i] for i in train] if groups is not None else None,
                     cfg['split_mode'], cfg['inner_folds'], (cfg['seed']+104729*(j+1)) % 2147483648)
        sizes = [len(train)] + [len(train)-len(v) for v in inn]
        for size in sizes:
            if size <= q + cfg['n_pcs'] + 2: raise ValueError('An inner training fold has insufficient observations for the declared covariates and PCs')
            work += size*effective_p*min(size, effective_p)*(2 if cfg['n_pcs'] else 1)
    if work > LIMITS['max_svd_work']:
        raise ValueError('Nested training decompositions exceed the work budget; explicitly reduce markers, max_features, folds or PCs')
    return {'X': X, 'y': y, 'C': C, 'samples': samples, 'markers': markers,
            'covariate_names': names, 'groups': groups, 'excluded': excluded,
            'config': cfg, 'outer': outer, 'estimated_svd_work': work,
            'source_sample_n': n, 'source_hash': _digest(payload)}


def _hierarchical_inputs(payload,config):
    if set(payload)-{'hierarchical_forecast','provenance'} or (config is not None and (not isinstance(config,dict) or config)):
        raise ValueError('Use a single historical hierarchical forecast design')
    h=payload['hierarchical_forecast']
    if not isinstance(h,dict) or not {'history','targets','unit'} <= set(h) or set(h)-{'history','targets','unit','score_model'}:
        raise ValueError('Hierarchical prediction needs history, targets, unit and optional Boolean score_model')
    if type(h.get('score_model',True)) is not bool: raise ValueError('score_model must be Boolean')
    if not all(isinstance(h[key],list) and 1<=len(h[key])<=12000 for key in ('history','targets')):raise ValueError('Invalid historical or target record count')
    return h


def _transfer_scores(payload,config,outdir=None,check_only=False):
    """Fit only previously observed check materials, choosing slope by leave-one-group-out error."""
    from datetime import date
    if set(payload)-{'frozen_score_transfer','provenance'} or (config is not None and (not isinstance(config,dict) or config)):
        raise ValueError('Use only frozen_score_transfer and optional provenance')
    data=payload['frozen_score_transfer']
    keys={'history','targets','unit','forecast_date','history_available_date','source'}
    if not isinstance(data,dict) or set(data)!=keys:
        raise ValueError('Declare the frozen scores, dated history, targets, measurement unit and source')
    if any(not isinstance(data[k],str) or not data[k].strip() for k in ('source','unit','forecast_date','history_available_date')):
        raise ValueError('Declare the unit, source and dates')
    dates=[date.fromisoformat(data[k]) for k in ('history_available_date','forecast_date')]
    if dates[0]>=dates[1] or any(d.isoformat()!=data[k] for d,k in zip(dates,('history_available_date','forecast_date'))):
        raise ValueError('Historical check results must precede the forecast date')
    arrays={}
    for key,fields in [('history',{'sample_id','group','score','observed'}),('targets',{'sample_id','group','score'})]:
        records=data[key]
        if not isinstance(records,list) or not 1<=len(records)<=100000 or any(not isinstance(r,dict) or set(r)!=fields for r in records):
            raise ValueError('Each check needs an observed value; forecast rows contain only material ID, group and frozen score')
        ids=_identifiers([r['sample_id'] for r in records],key+' IDs')
        groups=[r['group'] for r in records]
        if any(not isinstance(g,str) or not g.strip() or g!=g.strip() for g in groups+ids):
            raise ValueError('Declare unambiguous group and material identifiers')
        arrays[key]=(ids,groups,_numeric([r['score'] for r in records],'frozen scores'))
    train,groups,x=arrays['history']
    test,tgroups,xt=arrays['targets']
    if set(train)&set(test) or set(groups)&set(tgroups): raise ValueError('Historic checks and targets must have disjoint material and group IDs')
    unique,ix=np.unique(groups,return_inverse=True)
    if len(unique)<3: raise ValueError('At least three distinct historical check groups are required')
    y=_numeric([r['observed'] for r in data['history']],'historical outcome')
    if check_only:return {'history_n':len(x),'target_n':len(xt),'historical_groups':len(unique)}
    x0,y0=float(x[0]),float(y[0])
    X,Y=x-x0,y-y0
    scale=float(max(np.max(abs(X)),np.max(abs(Y)))) or 1.
    if not math.isfinite(scale):raise ValueError('Change units to represent historical contrasts')
    X,Y=X/scale,Y/scale
    count=np.bincount(ix)
    m=np.column_stack([np.bincount(ix,weights=v)/count for v in (X,Y,X*X,X*Y,Y*Y)])
    total=m.mean(axis=0)
    def lines(mm):
        mx,my,xx,xy,_=mm.T
        var=np.maximum(0.,xx-mx*mx)
        slope=np.divide(xy-mx*my,var,out=np.zeros_like(var),where=var>np.finfo(float).eps*np.abs(xx))
        b=np.column_stack([np.zeros_like(slope),np.clip(slope,0.,1.),np.ones_like(slope)])
        return my[:,None]-b*mx[:,None],b
    a,b=lines((total*len(unique)-m)/(len(unique)-1))
    mx,my,xx,xy,yy=m.T[:, :, None]
    risks=(yy+a*a+b*b*xx+2*a*b*mx-2*a*my-2*b*xy).mean(axis=0)
    mode=int(np.argmin(risks))
    a,b=lines(total[None,:])
    slopes=b[0]; historical=y0+scale*total[1]
    def predict(j):return y0+(scale*a[0,j]+slopes[j]*(xt-x0))
    fixed,selected=predict(2),predict(mode)
    if not np.isfinite(fixed).all() or not np.isfinite(selected).all() or not math.isfinite(historical):raise ValueError('Forecast exceeds the finite range')
    rows=[dict(sample_id=ident,group=g,history_only=float(historical),unit_slope=float(orig),adaptive=float(ad)) for ident,g,orig,ad in zip(test,tgroups,fixed,selected)]
    result={'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete','rows':rows,'tables':{'forecast_predictions':rows},
            'summary':{'selected':('constant','estimated','unit')[mode],'slope':float(slopes[mode]),'historical_groups':len(unique),'unit':data['unit'],'leave_group_out_mse_scaled':np.maximum(risks,0.).tolist(),'loss_scale':scale},
            'forecast_design':{k:data[k] for k in keys-{'history','targets'}},'provenance':{'input_sha256':_digest(payload),'source':payload.get('provenance',{})},
            'scope':'Predict from externally frozen scores on the same orientation and units. Group-balanced historical checks select the slope; current target outcomes are unavailable.',
            'formulas':[{'id':'validation.frozen_score_transfer','latex':r'\hat y_i=\bar y_H+b(s_i-\bar s_H)',
              'meaning':'Group-balanced means, with b selected among zero, the [0,1]-constrained least-squares slope and one by historical leave-one-group-out squared error.'}], 'references':REFERENCES}
    if outdir is not None: _write(result,outdir)
    return result

def _forecast_inputs(payload, config):
    from datetime import date
    expected = {'sample_ids', 'marker_ids', 'genotype', 'outcome', 'forecast_target'}
    if set(payload) - expected - {'provenance'} or not expected <= set(payload) or (config is not None and (not isinstance(config,dict) or config)):
        raise ValueError('Forecasts take training markers and outcomes plus forecast_target, with settings inside that target')
    target = payload['forecast_target']
    keys = {'sample_ids', 'marker_ids', 'genotype', 'ridge_lambda', 'forecast_date', 'training_available_date', 'unit', 'training_source'}
    if not isinstance(target, dict) or not keys <= set(target) or set(target) - keys - {'historical_anchor'}:
        raise ValueError('Declare dated training inputs, ordered target markers and the frozen ridge penalty')
    train = _identifiers(payload['sample_ids'], 'sample_ids')
    test = _identifiers(target['sample_ids'], 'forecast sample_ids')
    markers = _identifiers(payload['marker_ids'], 'marker_ids')
    if _identifiers(target['marker_ids'], 'forecast marker_ids') != markers or set(train) & set(test):
        raise ValueError('Forecast marker order must agree and training and target material IDs must be disjoint')
    if any(x != x.strip() for x in train+test+markers): raise ValueError('Forecast identifiers must omit surrounding whitespace')
    n, p = len(train), len(markers)
    if n < 3 or n+len(test)>LIMITS['max_samples'] or p>LIMITS['max_markers'] or (n+len(test))*p>LIMITS['max_cells'] or n*p*min(n,p)>LIMITS['max_svd_work']:
        raise ValueError('Forecast matrix exceeds phenotype fitting limits or has fewer than three training materials')
    def declared_date(value):
        if not isinstance(value, str): raise ValueError('Dates must use YYYY-MM-DD')
        parsed = date.fromisoformat(value)
        if parsed.isoformat() != value: raise ValueError('Dates must use YYYY-MM-DD')
        return parsed
    when = declared_date(target['forecast_date'])
    if declared_date(target['training_available_date']) >= when:
        raise ValueError('Training outcomes must be available before the forecast date')
    for key in ('unit', 'training_source'):
        if not isinstance(target[key], str) or not target[key].strip(): raise ValueError('Declare '+key)
    anchor = target.get('historical_anchor')
    if 'historical_anchor' in target:
        if not isinstance(anchor,dict) or set(anchor) not in ({'value','available_date','source'},{'value','available_date','source','unit'}) or anchor.get('unit',target['unit']) != target['unit'] or not isinstance(anchor['source'],str) or not anchor['source'].strip() or declared_date(anchor['available_date']) >= when:
            raise ValueError('A historical anchor needs dated independent provenance before forecast')
        _numeric([anchor['value']], 'historical_anchor')
    penalty = _numeric([target['ridge_lambda']], 'ridge_lambda')[0]
    if not 1e-12 <= penalty <= 1e12: raise ValueError('Declared ridge penalty is outside the supported range')
    X = _numeric(payload['genotype'], 'genotype', (n,p), missing=True)
    y = _numeric(payload['outcome'], 'historical outcome', (n,))
    Xt = _numeric(target['genotype'], 'forecast genotype', (len(test),p), missing=True)
    return train, test, markers, X, y, Xt


def _forecast(payload, config, outdir):
    train, test, markers, X, y, Xt = _forecast_inputs(payload, config)
    target = payload['forecast_target']
    fit = fit_predict(X, y, Xt, ridge_lambda=target['ridge_lambda'], marker_ids=markers)
    rows = []
    for ident, base, pred, genetic in zip(test, fit['baseline_prediction'], fit['ridge_prediction'], fit['ridge_deviation']):
        if base is None or pred is None: raise ValueError('Forecast exceeds the finite numeric range')
        if genetic is None: raise ValueError('Forecast deviation exceeds the finite range')
        anchor = target['historical_anchor']['value'] if 'historical_anchor' in target else base
        value = anchor+genetic if 'historical_anchor' in target else pred
        if not math.isfinite(genetic) or not math.isfinite(value): raise ValueError('Change outcome units to represent forecast')
        rows.append(dict(sample_id=ident, training_mean=base, genetic_deviation=genetic, history_only=anchor, ridge_prediction=pred, anchored_ridge=value))
    result = {'schema':SCHEMA, 'method_id':METHOD_ID, 'status':'complete', 'rows':rows,
              'tables':{'forecast_predictions':rows}, 'config':{'ridge_lambda':target['ridge_lambda']},
              'summary':{'training_n':len(train), 'target_n':len(test), 'used_markers':len(fit['selected_marker_ids']), 'unit':target['unit']},
              'forecast_design':{k:v for k,v in target.items() if k not in ('genotype','sample_ids','marker_ids')},
              'provenance':{'input_sha256':_digest(payload),'source':payload.get('provenance',{})},
              'scope':'Training-only marker imputation and ridge; prediction date and historical availability are declared by the data owner. Performance requires subsequent held-out outcomes.',
              'formulas':[FORMULAS[0], {'id':'validation.forecast_anchor','latex':r'\hat y_i=a+(\hat y_{i,T}-\bar y_T)',
                  'meaning':'An available historical level a shifts the training-only ridge prediction. Relative genetic differences are unchanged.'}], 'references':REFERENCES}
    if outdir is not None: _write(result,outdir)
    return result

def validate_input(payload, config=None):
    """Shape, split feasibility and compute-budget validation; no model fit."""
    if isinstance(payload,dict) and 'hierarchical_forecast' in payload:
        h=_hierarchical_inputs(payload,config)
        return {'training_rows':len(h['history']), 'target_rows':len(h['targets'])}
    if isinstance(payload,dict) and "frozen_score_transfer" in payload: return _transfer_scores(payload,config,check_only=True)
    if isinstance(payload,dict) and "forecast_target" in payload:
        train, test, markers, *_ = _forecast_inputs(payload,config)
        return dict(training_n=len(train),target_n=len(test),marker_n=len(markers))
    data = _prepare_input(payload, config)
    return {'sample_n': len(data['samples']), 'marker_n': len(data['markers']),
            'excluded_n': len(data['excluded']), 'config': data['config'],
            'estimated_svd_work': data['estimated_svd_work']}


def _training_moments(X):
    """Training mean and population SD, with missing entries mean-imputed.

    Center the mean calculation on an observed value so an exactly constant
    decimal column stays constant. Scale residuals before squaring: changing
    measurement units must not turn a variable column into zero variance.
    The returned residuals use the stored mean, as does held-out application.
    """
    observed = np.isfinite(X); counts = observed.sum(axis=0)
    first = np.argmax(observed, axis=0)
    anchor = np.where(counts > 0, X[first, np.arange(X.shape[1])], 0.)
    with np.errstate(over='ignore', invalid='ignore'):
        offset = np.where(observed, X-anchor, 0.)
        delta = np.divide(offset.sum(axis=0), counts, out=np.zeros(X.shape[1]), where=counts > 0)
        means = anchor+delta
        centered = np.where(observed, X-means, 0.)
        magnitude = np.max(np.abs(centered), axis=0)
        relative = np.divide(centered, magnitude, out=np.zeros_like(centered), where=magnitude > 0)
        scales = magnitude*np.sqrt(np.mean(relative*relative, axis=0))
    if not np.isfinite(means).all() or not np.isfinite(scales).all():
        raise ValueError('Training moments exceed finite arithmetic')
    return means, scales, centered, counts


def _transform_fit(X, C, marker_ids, n_pcs=0, max_features=None):
    n, p = X.shape
    means, scales, centered, counts = _training_moments(X)
    # Constant means exactly constant at machine resolution; no MAF threshold.
    valid = (counts > 0) & (scales > 0)
    indices = np.flatnonzero(valid).tolist()
    if max_features is not None and len(indices) > max_features:
        # SD has the same ordering as variance without underflowing its square.
        indices = sorted(indices, key=lambda j: (-scales[j], j))[:max_features]
        indices.sort()
    if not indices: raise ValueError('No variable marker remains in this training fold')
    selected = np.asarray(indices, dtype=int)
    Z = centered[:, selected]/scales[selected]
    cm, cs, centered_C, _ = _training_moments(C)
    if np.any(cs == 0): raise ValueError('A declared covariate is constant in a training fold; revise the adjustment design or holdout task')
    Cn = centered_C/cs
    pcs = np.empty((n, 0)); loadings = np.empty((0, len(selected))); pc_scales = np.empty(0)
    if n_pcs:
        u, singular, vt = np.linalg.svd(Z, full_matrices=False)
        tol = np.finfo(float).eps*max(Z.shape)*singular[0]
        if int((singular > tol).sum()) < n_pcs: raise ValueError('Training marker rank cannot support the declared PC count')
        loadings = vt[:n_pcs]; pc_scales = singular[:n_pcs]/math.sqrt(n)
        pcs = (Z@loadings.T)/pc_scales
    D = np.column_stack([np.ones(n), Cn, pcs])
    u, s, vt = np.linalg.svd(D, full_matrices=False)
    tol = np.finfo(float).eps*max(D.shape)*s[0]*16
    if len(s) != D.shape[1] or np.any(s <= tol) or n <= D.shape[1]+1:
        raise ValueError('Training adjustment design is rank deficient or leaves insufficient residual information')
    pinv_D = (vt.T/s)@u.T
    residual_Z = Z-D@(pinv_D@Z)
    uz, sz, vz = np.linalg.svd(residual_Z, full_matrices=False)
    if not np.isfinite(Z).all() or not np.isfinite(D).all() or not np.isfinite(sz).all(): raise ValueError('Training transformation exceeds finite arithmetic')
    included = set(indices)
    feature_rows = [{'marker_id': marker_ids[j], 'selected': j in included,
                     'train_observed_n': int(counts[j]), 'train_mean': float(means[j]) if counts[j] else None,
                     'train_sd': float(scales[j]) if counts[j] else None,
                     'reason': 'selected' if j in included else 'all_missing_in_train' if not counts[j] else 'constant_in_train' if not scales[j] else 'training_variance_screen'} for j in range(p)]
    return {'n': n, 'means': means, 'scales': scales, 'selected': selected,
            'covariate_means': cm, 'covariate_scales': cs, 'loadings': loadings,
            'pc_scales': pc_scales, 'Z': Z, 'D': D, 'pinv_D': pinv_D,
            'svd_u': uz, 'svd_s': sz, 'svd_vt': vz,
            'feature_rows': feature_rows}


def _apply(fit, X, C):
    chosen = fit['selected']
    Z = (np.where(np.isfinite(X[:, chosen]), X[:, chosen], fit['means'][chosen]) - fit['means'][chosen])/fit['scales'][chosen]
    cn = (C-fit['covariate_means'])/fit['covariate_scales']
    pcs = (Z@fit['loadings'].T)/fit['pc_scales'] if len(fit['pc_scales']) else np.empty((len(X), 0))
    D = np.column_stack([np.ones(len(X)), cn, pcs])
    if not np.isfinite(Z).all() or not np.isfinite(D).all(): raise ValueError('Held-out transformation exceeds finite arithmetic')
    return Z, D


def _predict(fit, train_y, test_X, test_C, ridge_lambda, *, return_deviation=False):
    Zte, Dte = _apply(fit, test_X, test_C)
    # An unpenalized intercept makes this affine re-expression exact. It also
    # keeps a constant decimal response exactly constant and avoids fitting
    # tiny/huge responses directly in the matrix products.
    origin = float(train_y[0]); scale = _loss_scale(train_y)
    target = (train_y-origin)/scale
    base_coef = fit['pinv_D']@target
    yr = target-fit['D']@base_coef
    s = fit['svd_s']; n = fit['n']
    b = fit['svd_vt'].T@((s/(s*s+n*ridge_lambda))*(fit['svd_u'].T@yr))
    gamma = fit['pinv_D']@(target-fit['Z']@b)
    base, ridge = origin+scale*(Dte@base_coef), origin+scale*(Dte@gamma+Zte@b)
    if return_deviation:
        deviation = scale*(Dte@(gamma-base_coef)+Zte@b)
    b = b*scale; gamma = gamma*scale; gamma[0] += origin
    if not np.isfinite(base).all() or not np.isfinite(ridge).all() or not np.isfinite(b).all(): raise ValueError('Predictions exceed finite arithmetic')
    return (base, ridge, b, gamma, deviation) if return_deviation else (base, ridge, b, gamma)


def _loss_scale(training_y):
    """One common outcome scale, determined only by outer-training values."""
    values = np.asarray(training_y, dtype=float)
    with np.errstate(over='ignore', invalid='ignore'):
        scale = float(np.max(np.abs(values-values[0])))
    if not math.isfinite(scale): raise ValueError('Training outcome range exceeds finite arithmetic')
    return scale or 1.


def _scaled_sse(residual, scale):
    """Compare squared errors in a common scale without changing their order."""
    residual = np.asarray(residual, dtype=float)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        normalized = residual/scale
        value = float(np.sum(normalized*normalized))
    if not math.isfinite(value) or (value == 0 and np.any(residual != 0)):
        raise ValueError('Validation residual dynamic range exceeds finite arithmetic')
    return value


def _squared_quantity(value, scale):
    """Restore squared units, explicitly marking underflow and overflow."""
    root = math.sqrt(abs(value))*scale
    restored = root*root
    if not math.isfinite(restored): return None, 'above_float_range'
    if restored == 0 and value != 0: return None, 'below_float_range'
    return math.copysign(restored, value), 'complete'


def _loss_record(scaled_sse, count, scale):
    sse, sse_status = _squared_quantity(scaled_sse, scale)
    mse, mse_status = _squared_quantity(scaled_sse/count, scale)
    return {'sse': sse, 'mse': mse, 'scaled_sse': scaled_sse,
            'scaled_mse': scaled_sse/count, 'loss_scale': scale,
            'squared_error_status': sse_status if sse_status != 'complete' else mse_status}


def _sample_sd(values):
    centered = np.asarray(values, dtype=float)-values[0]
    centered -= centered.mean()
    scale = float(np.max(np.abs(centered)))
    return scale*math.sqrt(float(np.sum((centered/scale)**2))/(len(values)-1)) if scale else 0.


def fit_predict(train_X, train_y, test_X, train_C=None, test_C=None, *,
                ridge_lambda=1., n_pcs=0, max_features=None, marker_ids=None):
    """Fit one training split without accepting held-out outcomes.

    Public audit helper returns both predictions and the exact learned moments.
    Ridge is SSE/n + lambda*||b||², with intercept/C/PC unpenalized.
    """
    X = np.asarray(train_X, dtype=float); Xt = np.asarray(test_X, dtype=float)
    y = np.asarray(train_y, dtype=float)
    if X.ndim != 2 or Xt.ndim != 2 or Xt.shape[1] != X.shape[1] or y.shape != (len(X),): raise ValueError('Split dimensions do not align')
    if np.isinf(X).any() or np.isinf(Xt).any() or not np.isfinite(y).all(): raise ValueError('Split inputs must be finite or missing marker values')
    C = np.empty((len(X), 0)) if train_C is None else np.asarray(train_C, dtype=float)
    Ct = np.empty((len(Xt), 0)) if test_C is None else np.asarray(test_C, dtype=float)
    if C.ndim != 2 or Ct.shape != (len(Xt), C.shape[1]) or C.shape[0] != len(X) or not np.isfinite(C).all() or not np.isfinite(Ct).all(): raise ValueError('Split covariates must align and be finite')
    if not isinstance(ridge_lambda, numbers.Real) or isinstance(ridge_lambda, bool) or not math.isfinite(float(ridge_lambda)) or not 1e-12 <= ridge_lambda <= 1e12: raise ValueError('ridge_lambda must be positive and finite')
    n_pcs = _integer(n_pcs, 'n_pcs', 0, 20)
    if max_features is not None: max_features = _integer(max_features, 'max_features', 1, LIMITS['max_markers'])
    names = marker_ids if marker_ids is not None else ['marker_'+str(j+1) for j in range(X.shape[1])]
    _identifiers(names, 'marker_ids', X.shape[1])
    f = _transform_fit(X, C, names, n_pcs, max_features)
    base, ridge, b, gamma, deviation = _predict(f, y, Xt, Ct, float(ridge_lambda), return_deviation=True)
    return _clean({'baseline_prediction': base, 'ridge_prediction': ridge, 'ridge_deviation':deviation,
                   'selected_marker_ids': [names[j] for j in f['selected']],
                   'ridge_coefficients_standardized': b,
                   'ridge_coefficients_original_unit': b/f['scales'][f['selected']],
                   'adjustment_coefficients': gamma,
                   'transform': {'marker_means': f['means'], 'marker_scales': f['scales'],
                                 'selected_indices': f['selected'], 'covariate_means': f['covariate_means'],
                                 'covariate_scales': f['covariate_scales'], 'pca_loadings': f['loadings'], 'pca_scales': f['pc_scales']},
                   'feature_rows': f['feature_rows'], 'lambda': ridge_lambda})


def _metrics(observed, predicted):
    observed=np.asarray(observed,dtype=float); predicted=np.asarray(predicted,dtype=float)
    d=observed-predicted
    with np.errstate(over='ignore', invalid='ignore'):
        # Center relative to an observed entry: identical decimal values must
        # have exactly zero spread, not a tiny rounding-generated variance.
        yo=observed-observed[0]; yp=predicted-predicted[0]
        yo-=yo.mean(); yp-=yp.mean()
        dm=float(np.max(np.abs(d))); om=float(np.max(np.abs(yo))); pm=float(np.max(np.abs(yp)))
        rmse=dm*math.sqrt(float(np.mean((d/dm)**2))) if dm else 0.
        mae=float(np.mean(np.abs(d)))
    if not all(math.isfinite(v) for v in (rmse,mae,om,pm)):
        raise ValueError('Prediction metrics exceed finite arithmetic')
    r_squared=None; pearson=None
    if om:
        on=yo/om; observed_rms=om*math.sqrt(float(np.mean(on*on)))
        ratio=rmse/observed_rms; r_squared=1-ratio*ratio
        if not math.isfinite(r_squared): r_squared=None
        if pm and len(d)>1:
            pn=yp/pm
            pearson=float(np.clip((on@pn)/math.sqrt(float((on@on)*(pn@pn))),-1.,1.))
    return {'n': len(d), 'rmse': rmse, 'mae': mae,
            'r_squared': r_squared, 'pearson_r': pearson}


def analyze(payload, config=None, outdir=None):
    if isinstance(payload,dict) and 'hierarchical_forecast' in payload:
        h=_hierarchical_inputs(payload,config)
        from hierarchical_forecast import predict
        fit=predict(**h)
        rows=fit.pop('predictions')
        result={'method_id':METHOD_ID,'schema':SCHEMA,'status':'complete','rows':rows,
                'tables':{'forecast_predictions':rows},'summary':fit,
                'scope':'Historical REML prediction on unseen material groups; site-specific deviations use historical observations only.',
                'formulas':[{'id':'forecast.historical_mixed_model','latex':r'y=X\beta+Z_su_s+Z_ev_e+Z_mw_m+\epsilon',
                    'meaning':'Seasonal fixed effects, optional common score slope, site intercepts and optional site slopes, historical environmental and repeated-material effects; estimable variance ratios are fitted by REML.'}],
                'references':[{'title':'Patterson and Thompson (1971). Recovery of inter-block information when block sizes are unequal.','url':'https://doi.org/10.1093/biomet/58.3.545'}],
                'provenance':{'input_sha256':_digest(payload),'source':payload.get('provenance',{})}}
        if outdir is not None: _write(result,outdir)
        return result
    if isinstance(payload,dict) and "frozen_score_transfer" in payload: return _transfer_scores(payload,config,outdir)
    if isinstance(payload,dict) and "forecast_target" in payload:
        return _forecast(payload,config,outdir)
    before = _digest(payload)
    data = _prepare_input(payload, config)
    X, y, C = data['X'], data['y'], data['C']
    samples, markers, groups, cfg = data['samples'], data['markers'], data['groups'], data['config']
    predictions = []; tuning = []; folds_table = []; transforms = []; inner_transforms = []; fold_features = []; coefficients = []; metric_rows = []
    all_ids = np.arange(len(samples)); oof_base = np.empty(len(samples)); oof_ridge = np.empty(len(samples))
    for fold, test in enumerate(data['outer'], 1):
        train = np.setdiff1d(all_ids, test)
        inner_groups = [groups[i] for i in train] if groups is not None else None
        inner = _folds(len(train), inner_groups, cfg['split_mode'], cfg['inner_folds'], (cfg['seed']+104729*fold) % 2147483648)
        loss = {v: 0. for v in cfg['lambda_grid']}; inner_n = 0
        comparison_scale = _loss_scale(y[train])
        for inner_index, held in enumerate(inner, 1):
            tr_local = np.setdiff1d(np.arange(len(train)), held); tr, va = train[tr_local], train[held]
            f = _transform_fit(X[tr], C[tr], markers, cfg['n_pcs'], cfg['max_features'])
            folds_table.append(_fold_row(samples, groups, fold, inner_index, tr, va, 'inner'))
            inner_transforms.append({'outer_fold': fold, 'inner_fold': inner_index,
                                     'train_n': len(tr), 'test_n': len(va),
                                     'train_sample_ids_sha256': _digest([samples[i] for i in tr]),
                                     'marker_means': f['means'].tolist(), 'marker_scales': f['scales'].tolist(),
                                     'selected_indices': f['selected'].tolist(),
                                     'covariate_means': f['covariate_means'].tolist(),
                                     'covariate_scales': f['covariate_scales'].tolist(),
                                     'pca_loadings_sha256': _digest(f['loadings']),
                                     'pca_scales': f['pc_scales'].tolist(),
                                     'selected_marker_ids_sha256': _digest([markers[j] for j in f['selected']])})
            for lam in cfg['lambda_grid']:
                _, pred, _, _ = _predict(f, y[tr], X[va], C[va], lam)
                err = y[va]-pred
                sse = _scaled_sse(err, comparison_scale)
                loss[lam] += sse
                tuning.append({'outer_fold': fold, 'inner_fold': inner_index, 'lambda': lam, 'heldout_n': len(va), **_loss_record(sse, len(va), comparison_scale)})
            inner_n += len(va)
        # Deterministic exact ties prefer stronger shrinkage; no outer labels enter.
        selected_lambda = min(cfg['lambda_grid'], key=lambda v: (loss[v]/inner_n, -v))
        for lam in cfg['lambda_grid']:
            tuning.append({'outer_fold': fold, 'inner_fold': None, 'lambda': lam, 'heldout_n': inner_n,
                           **_loss_record(loss[lam], inner_n, comparison_scale), 'selected': lam == selected_lambda})
        f = _transform_fit(X[train], C[train], markers, cfg['n_pcs'], cfg['max_features'])
        base, ridge, b, gamma = _predict(f, y[train], X[test], C[test], selected_lambda)
        oof_base[test] = base; oof_ridge[test] = ridge
        folds_table.append(_fold_row(samples, groups, fold, None, train, test, 'outer'))
        for i, sample_index in enumerate(test):
            predictions.append({'sample_id': samples[sample_index], 'outer_fold': fold,
                                'group': groups[sample_index] if groups is not None else None,
                                'observed': float(y[sample_index]), 'baseline_prediction': float(base[i]),
                                'ridge_prediction': float(ridge[i]), 'baseline_residual': float(y[sample_index]-base[i]),
                                'ridge_residual': float(y[sample_index]-ridge[i]), 'selected_lambda': selected_lambda})
        for name, pred in [('baseline', base), ('ridge', ridge)]:
            metric_rows.append({'scope': 'outer_fold', 'outer_fold': fold, 'model': name, **_metrics(y[test], pred)})
        transforms.append({'outer_fold': fold, 'train_n': len(train), 'test_n': len(test),
                           'train_sample_ids_sha256': _digest([samples[i] for i in train]),
                           'selected_lambda': selected_lambda, 'selected_marker_n': len(f['selected']),
                           'selected_lambda_on_grid_boundary': selected_lambda in (cfg['lambda_grid'][0], cfg['lambda_grid'][-1]),
                           'n_pcs': cfg['n_pcs'], 'covariate_means': f['covariate_means'].tolist(),
                           'covariate_scales': f['covariate_scales'].tolist(),
                           'pca_loadings_sha256': _digest(f['loadings']), 'pca_scales': f['pc_scales'].tolist(),
                           'marker_means_sha256': _digest(f['means']), 'marker_scales_sha256': _digest(f['scales']),
                           'selected_marker_ids_sha256': _digest([markers[j] for j in f['selected']]),
                           'adjustment_coefficients': gamma.tolist()})
        fold_features.extend({'outer_fold': fold, **row} for row in f['feature_rows'])
        coef = np.full(len(markers), np.nan); coef[f['selected']] = b/f['scales'][f['selected']]
        coefficients.append(coef)
    aggregate = {name: _metrics(y, pred) for name, pred in [('baseline', oof_base), ('ridge', oof_ridge)]}
    metric_rows.extend({'scope': 'pooled_outer_predictions', 'outer_fold': None, 'model': name, **m} for name, m in aggregate.items())
    B = np.asarray(coefficients); stability = []
    for j, name in enumerate(markers):
        finite = B[:, j][np.isfinite(B[:, j])]
        stability.append({'marker_id': name, 'selected_fold_n': len(finite), 'outer_fold_n': cfg['outer_folds'],
                          'training_screen_selection_fraction': len(finite)/cfg['outer_folds'],
                          'coefficient_mean_when_selected': float(np.mean(finite)) if len(finite) else None,
                          'coefficient_sd_across_selected_folds': _sample_sd(finite) if len(finite) > 1 else None,
                          'positive_fraction_when_selected': float(np.mean(finite > 0)) if len(finite) else None,
                          'negative_fraction_when_selected': float(np.mean(finite < 0)) if len(finite) else None})
    by_id = {s: i for i, s in enumerate(samples)}; predictions.sort(key=lambda r: by_id[r['sample_id']])
    summary = {'sample_n': len(samples), 'source_sample_n': data['source_sample_n'], 'excluded_n': len(data['excluded']),
               'marker_n': len(markers), 'split_mode': cfg['split_mode'], 'group_n': len(set(groups)) if groups is not None else None,
               'outer_folds': cfg['outer_folds'], 'inner_folds': cfg['inner_folds'],
               'baseline': aggregate['baseline'], 'ridge': aggregate['ridge'],
               'rmse_relative_reduction': 1-aggregate['ridge']['rmse']/aggregate['baseline']['rmse'] if aggregate['baseline']['rmse'] > 0 else None,
               'prediction_count_per_sample': 1, 'all_group_folds_disjoint': all(v['group_overlap_n'] == 0 for v in folds_table) if cfg['split_mode'] == 'group' else None}
    tables = {'outer_predictions': predictions, 'prediction_metrics': metric_rows,
              'inner_tuning': tuning, 'fold_identity': folds_table,
              'outer_transformations': transforms, 'inner_transformations': inner_transforms, 'fold_marker_transformations': fold_features,
              'marker_stability': stability, 'excluded_samples': data['excluded']}
    result = _clean({'schema': SCHEMA, 'method_id': METHOD_ID, 'status': 'complete',
                     'rows': predictions, 'tables': tables, 'summary': summary, 'config': cfg,
                     'diagnostics': {'estimated_svd_work': data['estimated_svd_work'], 'limits': LIMITS,
                                     'preprocessing_scope': 'Every outer and inner training fold separately',
                                     'external_covariate_contract': 'Supplied C must be pre-existing observed covariates. Full-cohort genotype/phenotype-derived covariates are not made leakage-free by this module. Use n_pcs for training-only genotype PCs.',
                                     'prediction_scope': 'New explicitly held-out groups' if cfg['split_mode'] == 'group' else 'Random held-out materials; not demonstrated transfer to new kinship groups or environments',
                                     'marker_stability_scope': 'Training-X screening frequency and fold-specific ridge coefficient signs; neither posterior inclusion probability nor independent biological replication',
                                     'missingness': 'Exclude missing outcome or covariates once before splitting; impute genotype only from each training fold',
                                     'group_role': 'Explicit user-defined labels; no automatic kinship grouping' if cfg['split_mode'] == 'group' else 'Supplied labels retained but not used for material splitting' if groups is not None else 'No group labels supplied'},
                     'scope': 'Nested validation of continuous-outcome baseline and ridge predictions; no P values, coefficient credible intervals, causal effects or phenotype-specific model adaptation.',
                     'parameter_origin': {'lambda_grid': 'Declared positive grid; select minimum pooled inner held-out MSE for each outer training sample',
                                          'max_features': 'Optional training-X variance screen and compute bound; no outcome-driven feature selection',
                                          'n_pcs': 'Explicit requested adjustment count; loadings and scales learned separately in every training fold',
                                          'folds': 'Declared validation design; group labels remain indivisible in both loops'},
                     'provenance': {'input_sha256': before, 'input_unchanged': _digest(payload) == before,
                                    'source': copy.deepcopy(payload.get('provenance', {})),
                                    'python_version': sys.version.split()[0], 'numpy_version': np.__version__,
                                    'implementation_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
                     'formulas': FORMULAS, 'references': REFERENCES})
    if _digest(payload) != before: raise AssertionError('Source input changed during validation')
    if outdir is not None: _write(result, outdir)
    return result


def _fold_row(samples, groups, outer, inner, train, test, kind):
    train_ids = [samples[i] for i in train]; test_ids = [samples[i] for i in test]
    tr_groups = sorted({groups[i] for i in train}) if groups is not None else []
    te_groups = sorted({groups[i] for i in test}) if groups is not None else []
    return {'kind': kind, 'outer_fold': outer, 'inner_fold': inner,
            'train_n': len(train), 'test_n': len(test), 'train_sample_ids': train_ids,
            'test_sample_ids': test_ids, 'train_sample_ids_sha256': _digest(train_ids),
            'test_sample_ids_sha256': _digest(test_ids), 'train_groups': tr_groups,
            'test_groups': te_groups, 'group_overlap_n': len(set(tr_groups) & set(te_groups))}


def _write(result, outdir):
    dest = Path(outdir); dest.mkdir(parents=True, exist_ok=True)
    (dest/'phenotype_validation.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    for name, rows in result['tables'].items():
        cols = list(dict.fromkeys(k for row in rows for k in row))
        def cell(v):
            if isinstance(v, (dict, list)): return json.dumps(v, ensure_ascii=False)
            if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@')): return "'"+v
            return v
        with (dest/(name+'.tsv')).open('w', encoding='utf8', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t', lineterminator='\n'); writer.writerow(cols)
            writer.writerows([cell(row.get(k)) for k in cols] for row in rows)


def example():
    rng = np.random.default_rng(20261022); n, p = 72, 16
    X = rng.binomial(2, .35, size=(n, p)).astype(float)
    C = rng.normal(size=(n, 1)); y = 1.5+.7*C[:, 0]+.6*X[:, 0]-.4*X[:, 1]+rng.normal(0, .7, n)
    X[3, 2] = np.nan; X[14, 6] = np.nan
    return _clean({'method_id': METHOD_ID, 'synthetic': True,
                   'payload': {'sample_ids': ['synthetic_sample_'+str(i+1) for i in range(n)],
                               'genotype': X, 'marker_ids': ['synthetic_marker_'+str(j+1) for j in range(p)],
                               'outcome': y, 'covariates': C, 'covariate_names': ['synthetic_observed_covariate'],
                               'groups': ['synthetic_group_'+str(i//6+1) for i in range(n)],
                               'provenance': {'source_kind': 'synthetic', 'description': 'Simulated independent continuous outcomes; group labels illustrate blocked splitting and do not encode empirical ancestry'}},
                   'config': {'split_mode': 'group', 'outer_folds': 4, 'inner_folds': 3,
                              'seed': 20261022, 'lambda_grid': [.01, .1, 1., 10.],
                              'max_features': None, 'n_pcs': 0}})

"""Unpenalized cumulative-link ordinal association for declared local markers.

Independent-sample fixed effects, explicit ordered labels, logit or probit link.
No implicit dichotomization, category scores, regularization, kinship model,
Bayesian inference, selective inference, or genome-wide calibration is used.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize, special, stats
from numeric_result import legacy_json_value as _clean

SCHEMA = 'oryvia.ordinal_association.v1'
METHOD_ID = 'ordinal_association'
PAYLOAD_KEYS = {'sample_ids', 'outcome', 'category_order', 'genotype', 'marker_ids',
                'covariates', 'covariate_names', 'provenance', 'trait', 'unit'}
CONFIG_KEYS = {'link', 'confidence_level', 'max_iter', 'tolerance', 'missing_policy',
               'parallel_slopes_diagnostic', 'independent_samples_confirmed'}
LIMITS = {'max_samples': 5000, 'max_markers': 64, 'max_categories': 10,
          'max_covariates': 12, 'max_work_cells': 150000000,
          'max_probability_cells': 2000000, 'max_iterations': 1000}
REFERENCES = [
    {'id': 'McCullagh1980', 'title': 'McCullagh P (1980). Regression Models for Ordinal Data. JRSS B 42:109-142.',
     'url': 'https://doi.org/10.1111/j.2517-6161.1980.tb01109.x',
     'supports': 'Cumulative-link ordinal models and proportional odds interpretation.'},
    {'id': 'Brant1990', 'title': 'Brant R (1990). Assessing proportionality in the proportional odds model for ordinal logistic regression. Biometrics 46:1171-1178.',
     'url': 'https://doi.org/10.2307/2532457',
     'supports': 'Threshold-specific binary regressions as a diagnostic for common slopes; the implementation reports a sample-clustered sandwich Wald variant, not an exact reproduction of the original Brant statistic.'},
    {'id': 'StefanskiBoos2002', 'title': 'Stefanski LA, Boos DD (2002). The calculus of M-estimation. The American Statistician 56:29-38.',
     'url': 'https://doi.org/10.1198/000313002753631330',
     'supports': 'Joint estimating-equation sandwich covariance for dependent binary regressions on the same samples.'},
    {'id': 'AlbertAnderson1984', 'title': 'Albert A, Anderson JA (1984). On the existence of maximum likelihood estimates in logistic regression models. Biometrika 71:1-10.',
     'url': 'https://doi.org/10.1093/biomet/71.1.1',
     'supports': 'Separation and existence of ordinary maximum-likelihood estimates; the ordinal recession-cone check is specified separately in the documentation.'},
    {'id': 'POLMM2021', 'title': 'Bi W et al. (2021). Efficient mixed model approach for large-scale genome-wide association studies of ordinal categorical phenotypes. AJHG 108:825-839.',
     'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC8206161/',
     'supports': 'Ordinal phenotypes and kinship mixed models in GWAS. This fixed-effect implementation is not POLMM and does not reproduce its GRM, variance-component or saddlepoint algorithms.'},
    {'id': 'MASSpolr', 'title': 'MASS: polr — Ordered Logistic or Probit Regression.',
     'url': 'https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/polr.html',
     'supports': 'Independent reference implementation used to check cumulative-link coefficients, threshold signs, likelihoods and fitted category probabilities.'},
]
FORMULAS = [{'id': 'ordinal.cumulative',
  'latex': 'P(Y_i\\leq k)=F(\\alpha_k-x_i^T\\beta),\\quad \\alpha_0<\\cdots<\\alpha_{K-2}',
  'meaning': 'F is the logistic or standard normal CDF. The thresholds provide location; the predictor design '
             'contains no intercept.',
  'symbols': ['i=1,…,n: independent complete observations; Y_i∈{0,…,K−1}: outcome rank induced by the explicit '
              'category_order, not a numeric score or spacing.',
              'k=0,…,K−2: finite cumulative thresholds; α₀<⋯<α_{K−2} are free ordered cutpoints; α_{−1}=−∞ and '
              'α_{K−1}=+∞ are boundary conventions.',
              'x_i∈Rᵈ: supplied nuisance predictors plus the one currently tested genotype column, with no '
              'intercept; β∈Rᵈ: common slopes across thresholds.',
              'F is the logistic CDF with scale one or standard-normal CDF with variance one. Fixing that '
              'latent scale and omitting a separate predictor intercept identifies coefficient/threshold scale '
              'and location.',
              'Positive x_iᵀβ shifts probability toward higher ordered categories because the formula uses '
              'α_k−x_iᵀβ. The optimization parameterizes positive cutpoint gaps by cumulative softplus '
              'increments.'],
  'units': 'α and x_iᵀβ are dimensionless latent-link locations. A slope is latent-link location per original '
           'predictor unit; logit slopes are log odds shifts and probit slopes are standard-normal latent '
           'shifts. Category labels imply order only.',
  'assumptions': ['Independent-sample fixed-effect cumulative-link model with the declared order and common '
                  'threshold slopes; no kinship, repeated-measure or ordinal mixed-model covariance is fitted.',
                  'The link fixes latent scale and thresholds supply location, so a constant/intercept '
                  'predictor is rejected. Complete-case handling is explicit and shared across all submitted '
                  'local markers.',
                  'Changing category order or link changes the estimand; no implicit dichotomization, '
                  'category-distance model or numerical score assumption is introduced.'],
  'reference_urls': ['https://doi.org/10.1111/j.2517-6161.1980.tb01109.x',
                     'https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/polr.html']},
 {'id': 'ordinal.category',
  'latex': 'p_{ik}=F(\\alpha_k-x_i^T\\beta)-F(\\alpha_{k-1}-x_i^T\\beta),\\quad \\ell=\\sum_i\\log p_{i,y_i}',
  'meaning': 'Boundary thresholds are minus and plus infinity. Fit the original, unpenalized category '
             'likelihood.',
  'symbols': ['p_ik=P(Y_i=k|x_i) for k=0,…,K−1; use α_{−1}=−∞ and α_{K−1}=+∞ to include the lowest and highest '
              'categories.',
              'ℓ: sum of original observed-category log probabilities across the n independent complete '
              'observations; y_i is the encoded rank of the supplied outcome label.',
              'β: common cumulative slopes; α: K−1 ordered thresholds. The fit maximizes this unpenalized '
              'category likelihood and computes score and observed-information diagnostics.',
              'Differences of cumulative or survival probabilities are evaluated on the log scale in the '
              'appropriate tail; probabilities sum to one within each observation.'],
  'units': 'p_ik and log p_ik are dimensionless; likelihood differences use the same sample/category '
           'definitions. Predictor coefficients are converted from internal standardized predictors back to '
           'the original supplied units.',
  'assumptions': ['Strictly ordered resolved thresholds, a full-rank predictor span and an existing finite '
                  'maximum are needed for ordinary inference.',
                  'An order-preserving likelihood-recession check can detect separation, while finite score, '
                  'positive observed information and probability normalization provide further acceptance '
                  'checks; unavailable fits retain their status.',
                  'Fitted category probabilities are in-sample model outputs. They are not independent '
                  'predictive validation or proof of a biological mechanism.'],
  'reference_urls': ['https://doi.org/10.1111/j.2517-6161.1980.tb01109.x',
                     'https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/polr.html']},
 {'id': 'ordinal.marker_lrt',
  'latex': 'D_j=2\\{\\ell(C,x_j)-\\ell(C)\\},\\quad D_j\\mathrel{\\dot\\sim}\\chi^2_1',
  'meaning': 'Each supplied marker is tested separately against the same covariate null on the same complete '
             'samples. Inference is asymptotic and presumes a prespecified marker hypothesis.',
  'symbols': ['ℓ(C): maximized cumulative-link log likelihood of the shared nuisance-only null; ℓ(C,x_j): '
              'corresponding likelihood after adding one local marker slope, with thresholds refitted in both '
              'models.',
              'D_j: twice the nested log-likelihood gain. The χ²₁ reference is a large-sample null '
              'approximation for one resolved added slope.',
              'C denotes supplied nuisance predictors without an intercept, and all tested markers use the '
              'same listwise-complete observations and category order.',
              'The local multiplicity family contains every supplied marker hypothesis, including '
              'unavailable/nonestimable tests; Bonferroni uses the full family size and BH represents '
              'unavailable tests by p=1 internally while preserving their displayed missing status.'],
  'units': 'D_j and its p-value are dimensionless. The slope tested is per original genotype unit and its '
           'odds/latent interpretation depends on the chosen link.',
  'assumptions': ['The null is nested in a regular finite maximum of the alternative, information is resolved, '
                  'category counts support the approximation and the marker hypothesis is prespecified.',
                  'Separation, singular information or failed fits do not receive ordinary χ² inference. '
                  'Sparse category counts are explicitly flagged.',
                  'Local multiplicity adjustment is not genome-wide or phenotype-driven-selection calibration. '
                  'Bonferroni presumes valid marginal p-values; BH FDR interpretation additionally needs its '
                  'independence or positive-dependence conditions.'],
  'reference_urls': ['https://doi.org/10.1111/j.2517-6161.1980.tb01109.x',
                     'https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/polr.html']},
 {'id': 'ordinal.odds',
  'latex': '\\frac{P(Y>k\\mid x+1)/P(Y\\leq k\\mid x+1)}{P(Y>k\\mid x)/P(Y\\leq k\\mid '
           'x)}=\\exp(\\beta),\\quad \\mathrm{CI}_{\\beta}=\\hat\\beta\\pm '
           'z_{1-\\alpha/2}\\mathrm{SE}(\\hat\\beta)',
  'meaning': 'Logit only: positive effects increase odds of a higher ordered category. Probit coefficients are '
             'latent standard-normal location shifts, not log odds ratios.',
  'symbols': ['For logit only, β is the one-predictor slope while all other predictors are held fixed; x+1 '
              'denotes one original predictor-unit increase.',
              'The ratio compares odds of Y>k against Y≤k at every cumulative threshold, so exp(β)>1 means a '
              'shift toward higher declared categories.',
              'β̂: maximum-likelihood slope; SE(β̂): square root of its diagonal observed-information '
              'covariance after conversion to original predictor units; α=1−confidence_level.',
              'z_{1−α/2}: standard-normal quantile. Exponentiating both β-interval endpoints gives the '
              'pointwise higher-category odds-ratio interval for logit; probit does not produce an odds '
              'ratio.'],
  'units': 'Logit β is log odds per original predictor unit and exp(β) is dimensionless odds ratio for one '
           'unit. Probit β is standard-normal latent location per predictor unit. SE and interval endpoints '
           'match the chosen slope unit.',
  'assumptions': ['Common logit slopes imply proportional higher-category odds at all thresholds; the probit '
                  'model has parallel latent-normal slopes instead.',
                  'The Wald interval uses asymptotic ordinary maximum-likelihood information with finite '
                  'nonsingular fit and independent observations.',
                  'Intervals are pointwise and their exponentiation does not grant familywise, '
                  'selection-adjusted or causal interpretation. Overflowing odds-ratio conversion is labelled '
                  'unavailable rather than changing the coefficient.'],
  'reference_urls': ['https://doi.org/10.1111/j.2517-6161.1980.tb01109.x',
                     'https://stat.ethz.ch/R-manual/R-devel/library/MASS/html/polr.html']},
 {'id': 'ordinal.parallel_diagnostic',
  'latex': '\\widehat V=A^{-1}\\left(\\sum_i s_i s_i^T\\right)A^{-T},\\quad W=(R\\hat b)^T(R\\widehat V '
           'R^T)^{-1}(R\\hat b)',
  'meaning': 'Fit one binary regression per cumulative threshold; stack scores by original sample. R contrasts '
             'slopes across thresholds. The asymptotic diagnostic retains within-sample dependence.',
  'symbols': ['For each threshold k, fit a binary regression of 1{Y_i>k} on the same predictors and an '
              'intercept; stack all threshold-specific coefficient vectors into b̂.',
              's_i: stacked estimating-equation score contribution from original sample i across all '
              'thresholds; A: block-diagonal total observed score sensitivity (negative derivative) across the '
              'binary fits.',
              'V̂=A⁻¹(Σ_i s_i s_iᵀ)A⁻ᵀ: sample-clustered sandwich covariance, preserving the dependence of '
              'different dichotomizations of the same observation.',
              'R contrasts each threshold slope with the first threshold slope and excludes intercepts; with d '
              'predictor slopes, rank(R)=(K−2)d when resolved.',
              'W: Wald statistic with asymptotic χ²_rank(R) reference under common slopes. For K=2 the '
              'diagnostic is not applicable, and unresolved binary fits or singular contrast covariance return '
              'unavailable.'],
  'units': 'W and its p-value are dimensionless. b̂ and V̂ use the internal common predictor scaling; Rb̂ and '
           'its covariance transform together, so the Wald statistic is invariant to consistent predictor-unit '
           'changes.',
  'assumptions': ['Different original samples are independent; all within-sample threshold dependence is '
                  'retained by the sandwich meat.',
                  'Each threshold-specific binary maximum and observed sensitivity are finite and resolved. '
                  'Probit sensitivity includes its residual-dependent derivative; expected-information '
                  'substitution is not used under misspecification.',
                  'This is an asymptotic stacked-score Wald variant motivated by parallel-slopes diagnostics, '
                  'not an exact reproduction of the original Brant statistic.',
                  'A nonsignificant diagnostic does not establish common slopes. The diagnostic does not '
                  'automatically repair a failed cumulative model or identify an ordinal mixed model.'],
  'reference_urls': ['https://doi.org/10.2307/2532457', 'https://doi.org/10.1198/000313002753631330']}]


def _digest(value):
    encoded = json.dumps(_clean(value), ensure_ascii=False, allow_nan=False,
                         sort_keys=True, separators=(',', ':')).encode('utf8')
    return hashlib.sha256(encoded).hexdigest()


def _csv_cell(value):
    if isinstance(value, str) and (value.lstrip().startswith(('=', '+', '-', '@')) or value.startswith(('\t', '\r', '\n'))):
        return "'" + value
    return value


def _label(value):
    if isinstance(value, bool) or value is None:
        raise ValueError('Ordinal categories require finite numeric or nonempty text labels, not Boolean/missing values')
    if isinstance(value, Real):
        if not math.isfinite(float(value)): raise ValueError('Category labels must be finite')
        return ('number', float(value))
    if isinstance(value, str) and value.strip() and len(value) <= 120 and not any(ord(c) < 32 for c in value):
        return ('text', value)
    raise ValueError('Ordinal categories require finite numeric or nonempty text labels of at most 120 characters')


def _missing(value):
    return value is None or (isinstance(value, Real) and not isinstance(value, bool) and math.isnan(float(value)))


def _ids(values, length, name):
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(name + ' must match its data dimension')
    if any(not isinstance(s, str) or not s.strip() or len(s) > 200 or any(ord(c) < 32 for c in s) for s in values):
        raise ValueError(name + ' must contain nonempty text identifiers without control characters')
    if len(set(values)) != length: raise ValueError(name + ' must be unique')
    return list(values)


def _matrix(raw, name, n=None):
    try: obj = np.asarray(raw, dtype=object)
    except (TypeError, ValueError) as exc: raise ValueError(name + ' must be a rectangular numeric matrix') from exc
    if obj.ndim != 2 or (n is not None and obj.shape[0] != n):
        raise ValueError(name + ' must be a rectangular sample-by-variable matrix in the declared sample order')
    for v in obj.flat:
        if _missing(v): continue
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or not math.isfinite(float(v)):
            raise ValueError(name + ' accepts finite numbers or explicit missing values; no text, Boolean or infinity')
        if abs(float(v)) > 1e12: raise ValueError(name + ' magnitude exceeds the numeric limit')
    return np.asarray([[np.nan if _missing(v) else float(v) for v in row] for row in obj], dtype=float)


def _config(config):
    if config is None: config = {}
    if not isinstance(config, dict) or set(config) - CONFIG_KEYS:
        raise ValueError('Unknown ordinal settings; allowed: ' + ', '.join(sorted(CONFIG_KEYS)))
    cfg = {'link': 'logit', 'confidence_level': .95, 'max_iter': 500, 'tolerance': 1e-7,
           'missing_policy': 'error', 'parallel_slopes_diagnostic': True,
           'independent_samples_confirmed': False}
    cfg.update(config)
    if cfg['link'] not in ('logit', 'probit'): raise ValueError('link must be logit or probit')
    if cfg['missing_policy'] not in ('error', 'complete_case'): raise ValueError('missing_policy must be error or complete_case')
    if not isinstance(cfg['parallel_slopes_diagnostic'], bool): raise ValueError('parallel_slopes_diagnostic must be Boolean')
    if cfg['independent_samples_confirmed'] is not True:
        raise ValueError('Confirm an independent-sample design for ordinal fixed-effect association; related or repeated samples require an ordinal mixed-model engine')
    for key in ('confidence_level', 'tolerance'):
        v = cfg[key]
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) or not math.isfinite(float(v)):
            raise ValueError(key + ' must be a finite number')
        cfg[key] = float(v)
    if not 0 < cfg['confidence_level'] < 1: raise ValueError('confidence_level must lie strictly between zero and one')
    if not 1e-10 <= cfg['tolerance'] <= 1e-3: raise ValueError('tolerance must lie between 1e-10 and 1e-3')
    v = cfg['max_iter']
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral) or not 1 <= v <= LIMITS['max_iterations']:
        raise ValueError('max_iter must be an integer from 1 to 1000')
    cfg['max_iter'] = int(v)
    return cfg


def _rank(design):
    s = np.linalg.svd(design, compute_uv=False)
    tol = np.finfo(float).eps * max(design.shape) * (s[0] if s.size else 1)
    return int(np.count_nonzero(s > tol)), s


def _validate(payload, config):
    cfg = _config(config)
    if not isinstance(payload, dict): raise ValueError('Ordinal payload must be an object')
    if 'kinship' in payload:
        raise ValueError('ordinal_association is an independent-sample fixed-effect model; kinship requires a separate ordinal mixed-model engine')
    if set(payload) - PAYLOAD_KEYS: raise ValueError('Unknown ordinal payload fields: ' + ', '.join(sorted(set(payload) - PAYLOAD_KEYS)))
    for key in ('trait', 'unit'):
        if key in payload and (not isinstance(payload[key], str) or len(payload[key]) > 200 or any(ord(c) < 32 for c in payload[key])):
            raise ValueError(key + ' must be text without control characters of at most 200 characters')
    if 'provenance' in payload:
        if not isinstance(payload['provenance'], dict): raise ValueError('provenance must be an object')
        try: source_bytes = json.dumps(payload['provenance'], ensure_ascii=False, allow_nan=False).encode('utf8')
        except (TypeError, ValueError, OverflowError, RecursionError) as exc:
            raise ValueError('provenance must contain finite JSON values') from exc
        if len(source_bytes) > 1024 ** 2: raise ValueError('provenance exceeds 1 MB')
    X = _matrix(payload.get('genotype'), 'genotype')
    n, m = X.shape
    if not 12 <= n <= LIMITS['max_samples'] or not 1 <= m <= LIMITS['max_markers']:
        raise ValueError('Ordinal local analysis requires 12 to 5000 samples and 1 to 64 prespecified markers')
    if np.any((X < 0) | (X > 2)): raise ValueError('genotype must contain supplied dosage/carrier values between 0 and 2')
    samples = _ids(payload.get('sample_ids'), n, 'sample_ids')
    markers = _ids(payload.get('marker_ids'), m, 'marker_ids')
    order = payload.get('category_order')
    if not isinstance(order, list) or not 2 <= len(order) <= LIMITS['max_categories']:
        raise ValueError('category_order must explicitly list 2 to 10 ordered category labels')
    labels = [_label(v) for v in order]
    if len(set(labels)) != len(labels): raise ValueError('category_order must contain distinct labels')
    lookup = {v: k for k, v in enumerate(labels)}
    outcome = payload.get('outcome')
    if not isinstance(outcome, list) or len(outcome) != n: raise ValueError('outcome must have one ordered label per sample')
    y = np.full(n, -1, dtype=int)
    for i, v in enumerate(outcome):
        if _missing(v): continue
        key = _label(v)
        if key not in lookup: raise ValueError('Every nonmissing outcome must occur in category_order; category order is never inferred')
        y[i] = lookup[key]
    raw_C = payload.get('covariates')
    if raw_C is None or (isinstance(raw_C, list) and len(raw_C) == 0):
        C = np.empty((n, 0)); names = _ids(payload.get('covariate_names', []), 0, 'covariate_names')
    else:
        C = _matrix(raw_C, 'covariates', n)
        if C.shape[1] > LIMITS['max_covariates']: raise ValueError('At most 12 fixed-effect covariates are allowed')
        names = _ids(payload.get('covariate_names'), C.shape[1], 'covariate_names')
    if any(v.lower() in ('intercept', 'constant') for v in names):
        raise ValueError('Cutpoints identify the intercept; do not supply a constant/intercept covariate')
    keep = (y >= 0) & np.isfinite(X).all(axis=1) & np.isfinite(C).all(axis=1)
    if not keep.all() and cfg['missing_policy'] == 'error':
        raise ValueError('Missing outcome, genotype or covariate; choose complete_case explicitly or provide complete data')
    dropped = [samples[i] for i in np.flatnonzero(~keep)]
    X, y, C = X[keep], y[keep], C[keep]
    samples = [samples[i] for i in np.flatnonzero(keep)]
    n = len(y); K = len(order)
    counts = np.bincount(y, minlength=K)
    if n < 12 or n <= K - 1 + C.shape[1] + 2: raise ValueError('Too few complete samples for the declared ordinal model')
    if np.any(counts == 0): raise ValueError('Every declared category must occur after complete-case filtering; no category is silently dropped or merged')
    if C.shape[1]:
        scales = C.std(axis=0)
        if np.any(scales <= np.finfo(float).eps * np.maximum(1, np.abs(C).max(axis=0))):
            raise ValueError('Constant or numerically constant covariate; ordinal thresholds already identify location')
        D = np.column_stack((np.ones(n), (C - C.mean(axis=0)) / scales))
        if _rank(D)[0] != D.shape[1]: raise ValueError('Covariates are rank deficient with the implicit intercept; remove redundant columns')
    dimension = K - 1 + C.shape[1] + 1
    if n * m * dimension ** 2 > LIMITS['max_work_cells'] or n * m * K > LIMITS['max_probability_cells']:
        raise ValueError('Ordinal numerical/output budget exceeded; analyze a smaller prespecified local marker set')
    return X, y, C, samples, markers, copy.deepcopy(order), names, dropped, cfg


def validate_ordinal_association(payload, config=None):
    """Validate without fitting, suitable for a method-service queue."""
    X, y, C, samples, markers, order, names, dropped, cfg = _validate(payload, config)
    return {'samples': len(samples), 'markers': len(markers), 'categories': len(order),
            'covariates': C.shape[1], 'dropped_samples': len(dropped), 'config': cfg}


validate_input = validate_ordinal_association


def _cutpoints(parameters, K):
    a = np.empty(K - 1)
    a[0] = parameters[0]
    if K > 2: a[1:] = a[0] + np.cumsum(np.logaddexp(0., parameters[1:K-1]))
    return a


def _log_components(z, link):
    if link == 'logit':
        return -np.logaddexp(0., -z), -np.logaddexp(0., z), -np.logaddexp(0., -z) - np.logaddexp(0., z)
    return special.log_ndtr(z), special.log_ndtr(-z), -.5 * z * z - .5 * math.log(2 * math.pi)


def _log_probabilities(cuts, eta, link):
    z = np.concatenate((np.full((len(eta), 1), -np.inf), cuts[None, :] - eta[:, None],
                        np.full((len(eta), 1), np.inf)), axis=1)
    lcdf, lsf, _ = _log_components(z, link)
    lo, hi = z[:, :-1], z[:, 1:]
    # Use survival differences in the right tail to avoid subtracting CDFs near 1.
    first = np.where(hi <= 0., lcdf[:, 1:], lsf[:, :-1])
    second = np.where(hi <= 0., lcdf[:, :-1], lsf[:, 1:])
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        lp = first + np.log(-np.expm1(second - first))
    return lp, z


def _objective(parameters, X, y, K, link):
    """Original category negative log likelihood and analytic gradient."""
    cuts = _cutpoints(parameters, K)
    lp, z = _log_probabilities(cuts, X @ parameters[K-1:], link)
    obs = lp[np.arange(len(y)), y]
    if not np.isfinite(obs).all(): return np.inf, np.zeros_like(parameters)
    _, _, logf = _log_components(z, link)
    lower = np.exp(logf[np.arange(len(y)), y] - obs)
    upper = np.exp(logf[np.arange(len(y)), y + 1] - obs)
    grad_cut = np.zeros(K - 1)
    is_upper, is_lower = y < K - 1, y > 0
    np.add.at(grad_cut, y[is_upper], upper[is_upper])
    np.add.at(grad_cut, y[is_lower] - 1, -lower[is_lower])
    grad = np.empty_like(parameters)
    grad[0] = grad_cut.sum()
    if K > 2:
        grad[1:K-1] = special.expit(parameters[1:K-1]) * np.cumsum(grad_cut[:0:-1])[::-1]
    grad[K-1:] = X.T @ (lower - upper)
    return -float(obs.sum()), -grad


def _recession(X, y, K):
    """Sufficient certificate for an increasing-likelihood recession direction.

    Every observed interval expands or stays fixed along this direction. This
    conservative check is not advertised as an exhaustive characterization of
    all irregular ordinal likelihoods; score and information checks also apply.
    """
    n, p = X.shape
    M = np.zeros((int((y < K-1).sum() + (y > 0).sum()), K - 1 + p))
    r = 0
    for i in range(n):
        if y[i] < K - 1:
            M[r, y[i]] = 1.; M[r, K-1:] = -X[i]; r += 1
        if y[i] > 0:
            M[r, y[i]-1] = -1.; M[r, K-1:] = X[i]; r += 1
    order = np.zeros((max(0, K - 2), K - 1 + p))
    for j in range(K - 2): order[j, j:j+2] = [-1., 1.]
    constraints = np.vstack((M, order))
    fit = optimize.linprog(-M.sum(axis=0), A_ub=-constraints,
                           b_ub=np.zeros(len(constraints)), bounds=[(-1., 1.)] * M.shape[1],
                           method='highs', options={'time_limit': 10.})
    if not fit.success: return {'status': 'lp_failed', 'message': str(fit.message), 'detected': None}
    margin = M @ fit.x
    positive = float(margin.sum())
    return {'status': 'complete', 'detected': positive > 1e-7,
            'certificate_margin_sum': positive,
            'strict_observation_constraints': int((margin > 1e-7).sum()),
            'definition': 'ordinal_order_preserving_likelihood_recession_cone'}


def _hessian(parameters, X, y, K, link):
    step = np.cbrt(np.finfo(float).eps) * (1 + np.abs(parameters))
    H = np.empty((len(parameters), len(parameters)))
    for j in range(len(parameters)):
        v = np.zeros(len(parameters)); v[j] = step[j]
        H[:, j] = (_objective(parameters + v, X, y, K, link)[1] -
                   _objective(parameters - v, X, y, K, link)[1]) / (2 * step[j])
    return .5 * (H + H.T)


def _fit(X, y, K, cfg, initial=None):
    separation = _recession(X, y, K)
    if separation['detected'] is not False:
        return {'status': 'separation' if separation['detected'] else 'separation_check_failed', 'separation': separation}
    if initial is None:
        cumulative = np.cumsum(np.bincount(y, minlength=K))[:-1] / len(y)
        cuts = special.logit(cumulative) if cfg['link'] == 'logit' else special.ndtri(cumulative)
        initial = np.zeros(K - 1 + X.shape[1]); initial[0] = cuts[0]
        if K > 2: initial[1:K-1] = np.log(np.expm1(np.diff(cuts)))
    fit = optimize.minimize(_objective, np.asarray(initial), args=(X, y, K, cfg['link']),
                            jac=True, method='BFGS', options={'gtol': cfg['tolerance'], 'maxiter': cfg['max_iter']})
    nll, grad = _objective(fit.x, X, y, K, cfg['link'])
    score = float(np.max(np.abs(grad)))
    diagnostics = {'optimizer_success': bool(fit.success), 'optimizer_message': str(fit.message),
                   'iterations': int(fit.nit), 'score_max_abs': score,
                   'score_max_abs_per_sample': score / len(y), 'separation': separation,
                   'penalty': 'none', 'cutpoint_parameterization': 'first_cutpoint_plus_cumulative_softplus_gaps'}
    score_ok = score <= .001 and score / len(y) <= max(1e-8, 10 * cfg['tolerance'])
    iteration_ok = bool(fit.success) or fit.nit < cfg['max_iter']
    if not math.isfinite(nll) or not score_ok or not iteration_ok:
        return {'status': 'not_converged', 'diagnostics': diagnostics}
    H = _hessian(fit.x, X, y, K, cfg['link'])
    eigen = np.linalg.eigvalsh(H) if np.isfinite(H).all() else np.asarray([np.nan])
    valid_H = np.isfinite(eigen).all() and eigen[-1] > 0 and eigen[0] > eigen[-1] * 1e-10
    diagnostics.update({'information_min_eigenvalue': float(eigen[0]),
                        'information_max_eigenvalue': float(eigen[-1]),
                        'information_condition': float(eigen[-1] / eigen[0]) if eigen[0] > 0 else None,
                        'convergence_criterion': 'finite_likelihood_and_score_and_positive_observed_information'})
    if not valid_H: return {'status': 'singular_information', 'diagnostics': diagnostics}
    cuts = _cutpoints(fit.x, K)
    lp, _ = _log_probabilities(cuts, X @ fit.x[K-1:], cfg['link'])
    probabilities = np.exp(lp)
    diagnostics.update({'minimum_fitted_category_probability': float(probabilities.min()),
                        'maximum_probability_sum_error': float(np.max(np.abs(probabilities.sum(axis=1) - 1.)))})
    if not np.isfinite(probabilities).all() or diagnostics['maximum_probability_sum_error'] > 1e-8:
        return {'status': 'invalid_probabilities', 'diagnostics': diagnostics}
    return {'status': 'complete', 'parameters': fit.x, 'cutpoints': cuts,
            'beta': fit.x[K-1:], 'covariance': np.linalg.inv(H), 'log_likelihood': -nll,
            'probabilities': probabilities, 'diagnostics': diagnostics}


def _parallel_diagnostic(X, y, K, cfg, names, scales):
    if K == 2: return {'status': 'not_applicable_binary', 'test': None}
    if not cfg['parallel_slopes_diagnostic']: return {'status': 'not_requested', 'test': None}
    n, p = X.shape
    D = np.column_stack((np.ones(n), X)); d = D.shape[1]
    coefficients, influences, rows = [], [], []
    for k in range(K - 1):
        binary = (y > k).astype(int)
        result = _fit(X, binary, 2, cfg)
        if result['status'] != 'complete':
            return {'status': 'unavailable_threshold_fit', 'threshold_index': k, 'reason': result['status'], 'test': None}
        # The cumulative model has logit/probit Pr(Y>k) = -cutpoint + X beta.
        b = np.concatenate(([-result['cutpoints'][0]], result['beta']))
        eta = D @ b
        if cfg['link'] == 'logit':
            prob = special.expit(eta); density = prob * (1 - prob)
        else:
            prob = special.ndtr(eta); density = stats.norm.pdf(eta)
        variance = prob * (1 - prob)
        if np.any(variance < 1e-12):
            return {'status': 'unavailable_extreme_binary_probability', 'threshold_index': k, 'test': None}
        # Observed sensitivity is needed for a sandwich under misspecification.
        # For logit it equals the usual Bernoulli expected information. For
        # probit the residual-dependent derivative must also be retained.
        if cfg['link'] == 'logit':
            information_weights = variance
        else:
            density_prime = -eta * density
            variance_prime = density * (1 - 2 * prob)
            information_weights = density ** 2 / variance - (binary - prob) * (
                density_prime / variance - density * variance_prime / variance ** 2)
        A = D.T @ (information_weights[:, None] * D)
        eig = np.linalg.eigvalsh(A)
        if eig[0] <= eig[-1] * 1e-10:
            return {'status': 'unavailable_binary_information', 'threshold_index': k, 'test': None}
        S = D * (((binary - prob) * density / variance)[:, None])
        influences.append(S @ np.linalg.inv(A).T)
        coefficients.append(b)
        for j, name in enumerate(names):
            rows.append({'threshold_index': k, 'predictor': name, 'beta': float(b[j+1] / scales[j])})
    b = np.concatenate(coefficients)
    IF = np.column_stack(influences)
    V = IF.T @ IF
    R = np.zeros(((K - 2) * p, (K - 1) * d))
    for k in range(1, K - 1):
        for j in range(p):
            r = (k - 1) * p + j
            R[r, j+1] = -1.; R[r, k*d+j+1] = 1.
    contrast, VR = R @ b, R @ V @ R.T
    eig = np.linalg.eigvalsh(VR)
    if not np.isfinite(eig).all() or eig[-1] <= 0 or eig[0] <= eig[-1] * 1e-10:
        return {'status': 'unavailable_singular_contrast_covariance', 'threshold_slopes': rows, 'test': None}
    W = max(0., float(contrast @ np.linalg.solve(VR, contrast)))
    return {'status': 'complete', 'threshold_slopes': rows,
            'test': {'name': 'sample_clustered_parallel_slopes_wald', 'statistic': W,
                     'df': len(contrast), 'pvalue': float(stats.chi2.sf(W, len(contrast))),
                     'covariance': 'stacked_binary_score_sandwich_by_original_sample',
                     'interpretation': 'asymptotic diagnostic of common slopes, not an exact Brant implementation'},
            'link_assumption': 'proportional_odds' if cfg['link'] == 'logit' else 'parallel_probit_slopes'}


def _bh(values):
    result = [None] * len(values)
    available = [(i, p) for i, p in enumerate(values) if p is not None]
    available.sort(key=lambda item: item[1])
    current = 1.
    for rank in range(len(available), 0, -1):
        i, p = available[rank-1]
        current = min(current, p * len(available) / rank)
        result[i] = current
    return result


def analyze(payload, config=None, outdir=None):
    """Fit each supplied local marker separately; return JSON-safe result tables.

    All markers share listwise-complete samples. Invalid inputs raise ValueError;
    nonestimable fits are explicit per-marker statuses with no ordinary inference.
    """
    X, y, C, samples, markers, order, names, dropped, cfg = _validate(payload, config)
    before = _digest(payload)
    n, m = X.shape; K = len(order)
    c_mean = C.mean(axis=0); c_scale = C.std(axis=0)
    Cs = (C - c_mean) / c_scale
    null = _fit(Cs, y, K, cfg)
    counts = np.bincount(y, minlength=K)
    rows, coefficients, cutpoints, probabilities, diagnostics = [], [], [], [], []
    zcrit = float(stats.norm.isf((1 - cfg['confidence_level']) / 2))
    for j, marker in enumerate(markers):
        row = {'marker_id': marker, 'n': n, 'link': cfg['link'], 'status': None,
               'beta': None, 'standard_error': None, 'ci_low': None, 'ci_high': None,
               'odds_ratio': None, 'odds_ratio_ci_low': None, 'odds_ratio_ci_high': None,
               'pvalue': None, 'lrt_statistic': None, 'df': 1, 'warnings': []}
        if counts.min() < 5: row['warnings'].append('sparse_outcome_category_asymptotic_inference')
        if dropped: row['warnings'].append('explicit_listwise_complete_case_analysis')
        if null['status'] != 'complete':
            row['status'] = 'null_' + null['status']; rows.append(row); continue
        mean, scale = X[:, j].mean(), X[:, j].std()
        if scale <= np.finfo(float).eps * max(1., np.abs(X[:, j]).max()):
            row['status'] = 'constant_marker'; rows.append(row); continue
        design = np.column_stack((Cs, (X[:, j] - mean) / scale))
        full_D = np.column_stack((np.ones(n), design))
        rank, s = _rank(full_D)
        if rank != full_D.shape[1] or s[-1] / s[0] < 1e-8:
            row['status'] = 'marker_collinear_with_covariates'; rows.append(row); continue
        initial = np.concatenate((null['parameters'], [0.]))
        fit = _fit(design, y, K, cfg, initial)
        diag = {'marker_id': marker, 'fit_status': fit['status'],
                'fit': fit.get('diagnostics', {'separation': fit.get('separation')})}
        if fit['status'] != 'complete':
            row['status'] = fit['status']; rows.append(row); diagnostics.append(diag); continue
        LR = 2 * (fit['log_likelihood'] - null['log_likelihood'])
        if LR < -1e-6:
            row['status'] = 'full_likelihood_below_nested_null'; rows.append(row); diagnostics.append(diag); continue
        scales = np.concatenate((c_scale, [scale])); means = np.concatenate((c_mean, [mean]))
        beta = fit['beta'] / scales
        se = np.sqrt(np.diag(fit['covariance'])[K-1:]) / scales
        lo, hi = beta - zcrit * se, beta + zcrit * se
        row.update({'status': 'complete', 'beta': float(beta[-1]), 'standard_error': float(se[-1]),
                    'ci_low': float(lo[-1]), 'ci_high': float(hi[-1]), 'lrt_statistic': max(0., LR),
                    'pvalue': float(stats.chi2.sf(max(0., LR), 1)),
                    'interval_method': 'unpenalized_observed_information_wald',
                    'effect_direction': 'toward_higher_ordered_category_per_supplied_genotype_unit',
                    'effect_scale': 'log_cumulative_odds' if cfg['link'] == 'logit' else 'latent_standard_normal_location'})
        if cfg['link'] == 'logit':
            for key, val in [('odds_ratio', beta[-1]), ('odds_ratio_ci_low', lo[-1]), ('odds_ratio_ci_high', hi[-1])]:
                row[key] = math.exp(float(val)) if val < math.log(np.finfo(float).max) else None
                if row[key] is None: row['warnings'].append(key + '_overflow_report_log_effect')
        for k, name in enumerate(names + [marker]):
            coefficients.append({'marker_id': marker, 'predictor': name, 'beta': beta[k],
                                 'standard_error': se[k], 'ci_low': lo[k], 'ci_high': hi[k]})
        raw_cuts = fit['cutpoints'] + means @ beta
        for k, a in enumerate(raw_cuts):
            cutpoints.append({'marker_id': marker, 'threshold_index': k, 'category_at_or_below': order[k], 'cutpoint': a})
        for i, sample in enumerate(samples):
            probabilities.append({'marker_id': marker, 'sample_id': sample,
                                  'observed_category': order[y[i]], 'probabilities': fit['probabilities'][i]})
        diag['parallel_slopes'] = _parallel_diagnostic(design, y, K, cfg, names + [marker], scales)
        row['parallel_slopes_status'] = diag['parallel_slopes']['status']
        row['parallel_slopes_pvalue'] = (diag['parallel_slopes'].get('test') or {}).get('pvalue')
        if diag['parallel_slopes']['status'].startswith('unavailable'):
            row['warnings'].append('parallel_slopes_diagnostic_unavailable')
        diagnostics.append(diag); rows.append(row)
    # Both local adjustments count all supplied hypotheses. A nonestimable test
    # remains missing in display and is represented by p=1 for the BH family.
    adjusted = _bh([r['pvalue'] if r['pvalue'] is not None else 1. for r in rows])
    for row, qvalue in zip(rows, adjusted):
        row['pvalue_bonferroni_local_set'] = min(1., row['pvalue'] * m) if row['pvalue'] is not None else None
        row['qvalue_bh_local_set'] = qvalue if row['pvalue'] is not None else None
    good = sum(row['status'] == 'complete' for row in rows)
    result = {'schema': SCHEMA, 'method_id': METHOD_ID,
              'status': 'complete' if good == m else 'partial',
              'rows': rows, 'tables': {'marker_tests': rows, 'coefficients': coefficients,
                                       'cutpoints': cutpoints, 'category_probabilities': probabilities,
                                       'diagnostics': diagnostics},
              'summary': {'n_input': len(payload['sample_ids']), 'n_complete': n,
                          'n_dropped': len(dropped), 'dropped_sample_ids': dropped,
                          'category_order': order, 'category_counts': counts.tolist(),
                          'markers_supplied': m, 'markers_estimable': good,
                          'trait': payload.get('trait', ''), 'unit': payload.get('unit', ''),
                          'model': 'cumulative_' + cfg['link'] + '_independent_fixed_effects',
                          'kinship_adjustment': 'none', 'penalty': 'none',
                          'null_status': null['status'], 'null_log_likelihood': null.get('log_likelihood'),
                          'null_diagnostics': null.get('diagnostics', {'separation': null.get('separation')}),
                          'hypothesis_scope': 'each_prespecified_local_marker_conditioned_on_supplied_covariates',
                          'multiplicity': 'Bonferroni and BH across all supplied local hypotheses; nonestimable tests count in the family; not genome-wide or selective-inference calibration',
                          'prediction_scope': 'in_sample_fitted_probabilities_not_validated_prediction',
                          'inference': 'asymptotic_independent_sample_association_not_causal_effect'},
              'config': cfg, 'limits': copy.deepcopy(LIMITS), 'formulas': copy.deepcopy(FORMULAS),
              'references': copy.deepcopy(REFERENCES),
              'provenance': copy.deepcopy(payload.get('provenance', {})),
              'scope': 'Independent-sample, unpenalized local-marker ordinal association; fitted probabilities are in-sample. No kinship adjustment, Bayesian posterior or causal identification.',
              'diagnostics': {'independent_samples_confirmed': True,
                              'kinship_used': False, 'input_unchanged': _digest(payload) == before,
                              'canonical_input_sha256': before},
              'software': {'numpy': np.__version__, 'scipy': scipy.__version__}}
    result = _clean(result)
    # Prohibit nonstandard NaN/Infinity JSON before exposing or writing a result.
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
    if outdir is not None:
        directory = Path(outdir); directory.mkdir(parents=True, exist_ok=True)
        (directory / 'ordinal_association.json').write_text(encoded + '\n', encoding='utf-8')
        with (directory / 'ordinal_marker_tests.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            fields = list(dict.fromkeys(key for row in result['rows'] for key in row))
            writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
            for row in result['rows']:
                entry = dict(row); entry['warnings'] = ';'.join(entry['warnings'])
                writer.writerow({k: _csv_cell(v) for k, v in entry.items()})
        with (directory / 'ordinal_category_probabilities.csv').open('w', encoding='utf-8-sig', newline='') as handle:
            header = ['marker_id', 'sample_id', 'observed_category'] + ['probability_category_' + str(k) for k in range(K)]
            writer = csv.DictWriter(handle, fieldnames=header); writer.writeheader()
            for row in result['tables']['category_probabilities']:
                entry = {key: row[key] for key in header[:3]}
                entry.update({'probability_category_' + str(k): v for k, v in enumerate(row['probabilities'])})
                writer.writerow({k: _csv_cell(v) for k, v in entry.items()})
    return result


def example():
    """Deterministic synthetic example; category order is part of the design."""
    i = np.arange(180)
    x = (i % 3).astype(float)
    c = np.sin(i * .7)
    u = ((i * 73) % 181 + .5) / 181
    latent = .55 * x + .4 * c + special.logit(u)
    y = np.searchsorted([-.8, .4, 1.5], latent).tolist()
    return {'method_id': METHOD_ID, 'synthetic': True,
            'payload': {'sample_ids': ['synthetic_%03d' % j for j in i],
                        'outcome': y, 'category_order': [0, 1, 2, 3],
                        'genotype': x[:, None].tolist(), 'marker_ids': ['synthetic_dosage'],
                        'covariates': c[:, None].tolist(), 'covariate_names': ['synthetic_baseline'],
                        'trait': 'synthetic_ordinal_response', 'unit': 'ordered_category',
                        'provenance': {'source': 'deterministic_synthetic_example',
                                       'design': 'independent observations',
                                       'selection': 'single prespecified synthetic marker'}},
            'config': {'link': 'logit', 'confidence_level': .95, 'max_iter': 500,
                       'tolerance': 1e-7, 'missing_policy': 'error',
                       'parallel_slopes_diagnostic': True,
                       'independent_samples_confirmed': True}}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Local cumulative logit/probit ordinal association, independent fixed effects')
    parser.add_argument('--input', required=True, help='JSON with payload and optional config')
    parser.add_argument('--outdir', required=True)
    args = parser.parse_args(argv)
    from numeric_json import loads as load_scientific_json
    request = load_scientific_json(Path(args.input).read_text(encoding='utf-8-sig'))
    if not isinstance(request, dict) or set(request) - {'payload', 'config'}:
        raise ValueError('Input document must contain payload and optional config')
    result = analyze(request.get('payload'), request.get('config'), args.outdir)
    print(json.dumps({'method_id': METHOD_ID, 'status': result['status'], 'summary': result['summary']}, ensure_ascii=False, allow_nan=False))


def _native_entry():
    main()

"""Native MCMCglmm models for non-Gaussian, related and repeated observations."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import subprocess
import tempfile
from collections import Counter
from numbers import Real
from pathlib import Path

import numpy as np
from platform_runtime import find_executable, r_environment, r_library_code, run_bounded

HERE = Path(__file__).resolve().parent
METHOD_ID = 'generalized_kinship'
SCHEMA = 'oryvia.generalized_kinship.v1'
NATIVE_VERSION = '2.36'
PAYLOAD_KEYS = {'observation_ids', 'sample_ids', 'outcome', 'fixed_effects',
                'fixed_effect_names', 'kinship_ids', 'kinship', 'block_ids',
                'category_order', 'offset', 'trait', 'unit', 'provenance'}
CONFIG_KEYS = {'family', 'repeat_intercept', 'credible_mass', 'burnin', 'draws',
               'thin', 'chains', 'seed', 'fixed_prior_sd', 'intercept_prior_sd',
               'random_prior_scale', 'random_prior_df', 'residual_prior_scale',
               'residual_prior_df', 'kinship_ridge', 'timeout'}
REFERENCES = [
    {'title': 'Hadfield (2010). MCMC Methods for Multi-Response Generalized Linear Mixed Models: The MCMCglmm R Package',
     'url': 'https://doi.org/10.18637/jss.v033.i02'},
    {'title': 'MCMCglmm 2.36 reference manual: threshold, Poisson, ginverse and parameter-expanded priors',
     'url': 'https://cran.r-project.org/web/packages/MCMCglmm/MCMCglmm.pdf'},
    {'title': 'Vehtari et al. (2021). Rank-Normalization, Folding, and Localization: An Improved R-hat for Assessing Convergence of MCMC',
     'url': 'https://doi.org/10.1214/20-BA1221'},
    {'title': 'posterior package: MCMC summaries and Monte Carlo standard errors',
     'url': 'https://mc-stan.org/posterior/reference/summarise_draws.html'},
]
FORMULAS = [{'id': 'generalized_kinship.linear_predictor',
  'latex': '\\eta_r=\\alpha+x_r^\\top\\beta+a_{s(r)}+u_{s(r)}+b_{j(r)},\\quad a\\sim N(0,\\sigma_a^2\\widetilde '
           'K),\\quad u\\sim N(0,\\sigma_u^2 I),\\quad b\\sim N(0,\\sigma_b^2 I)',
  'meaning': 'The kinship effect is shared by observations from the same material. Independent material and block '
             'intercepts are included only when explicitly selected.',
  'symbols': {'r,s(r),j(r)': 'Observation record r, its retained material s(r) and optional supplied block j(r); '
                             'repeated records retain distinct observation_ids.',
              'n,m,q,B': 'n complete records, m retained K materials, q fixed predictor columns and B distinct block '
                         'labels. Blocks are global supplied groups, not automatically nested in environments.',
              'eta_r,alpha,x_r,beta': 'Conditional link-scale predictor, intercept, q-vector of working predictors '
                                      'and q-vector of coefficients. Working x is centered/scaled with '
                                      'complete-record population SD (ddof=0); the R adapter returns every draw to '
                                      'original predictor units and transforms the intercept.',
              'a': 'm-vector of kinship material effects, shared by every observation of that material; covariance '
                   'sigma_a^2*K_tilde.',
              'u,b': 'Optional independent m-material and B-block intercept vectors; u exists only for '
                     'repeat_intercept=true and b only when block_ids are supplied.',
              'sigma_a^2,sigma_u^2,sigma_b^2': 'Estimated nonnegative latent-scale variances with recorded native '
                                               'parameter-expanded priors; fixed coefficients have recorded '
                                               'zero-mean Normal priors on working standardized predictors.',
              'K_tilde,I': 'm by m effective kinship and identity matrices, or B by B identity for block '
                           'intercepts.'},
  'units': 'eta, alpha, working beta and random effects are dimensionless probit-liability or log-count coordinates. '
           'Exported beta is link-scale change per original predictor unit; random variances are squared link-scale '
           'units.',
  'assumptions': ['Conditional family and random structure are explicitly selected; the related-material effect is '
                  'always included.',
                  'Complete fixed design includes an intercept and must have full rank. Exactly aliased '
                  'material/block covariance structures are rejected.',
                  'This is joint non-Gaussian mixed regression, not a genome-wide scan or a causal adjustment-set '
                  'discovery procedure. Native MCMC diagnostics concern computation, not causal identification.'],
  'reference_urls': ['https://doi.org/10.18637/jss.v033.i02',
                     'https://cran.r-project.org/web/packages/MCMCglmm/MCMCglmm.pdf']},
 {'id': 'generalized_kinship.binary',
  'latex': 'Y_r\\sim\\mathrm{Bernoulli}(\\Phi(\\eta_r))',
  'meaning': 'Binary coefficients are changes in probit liability, not log odds ratios.',
  'symbols': {'Y_r': 'Observed binary outcome 0 or 1 for retained record r; native threshold coding internally uses '
                     'categories 1 and 2.',
              'eta_r': 'Conditional probit predictor including declared fixed and material/block effects from '
                       'generalized_kinship.linear_predictor.',
              'Phi': 'Standard normal CDF; latent residual liability variance is fixed to one and the finite '
                     'threshold is anchored at zero.',
              'beta_j': 'Exported probit-liability slope per one original predictor unit; probabilities depend on '
                        'the full predictor, not beta alone.'},
  'units': 'Y and probabilities are dimensionless; beta is probit-liability change per predictor unit. exp(beta) is '
           'not an odds ratio.',
  'assumptions': ['Bernoulli observations are conditionally independent given the Gaussian shared effects and '
                  'declared predictors.',
                  'The native threshold likelihood is used; it is not a logistic mixed model.',
                  'Missing outcomes/predictors are excluded consistently, and pointwise posterior intervals '
                  'condition on the declared coding, K and priors.'],
  'reference_urls': ['https://doi.org/10.18637/jss.v033.i02',
                     'https://cran.r-project.org/web/packages/MCMCglmm/MCMCglmm.pdf']},
 {'id': 'generalized_kinship.ordinal',
  'latex': 'P(Y_r=k\\mid\\eta_r)=\\Phi(c_k-\\eta_r)-\\Phi(c_{k-1}-\\eta_r),\\quad c_0=-\\infty,\\ c_1=0,\\ '
           'c_C=+\\infty',
  'meaning': 'The declared low-to-high order defines the thresholds; latent residual variance is fixed to one. '
             'Positive coefficients favor higher categories.',
  'symbols': {'Y_r,k,C': 'Y_r takes one of C=3..12 user-declared low-to-high categories; k indexes 1..C. This C is a '
                         'category count, not a design matrix.',
              'eta_r': 'Conditional probit-liability predictor; positive slopes shift mass towards higher declared '
                       'categories.',
              'c_0,c_1,c_C': 'Lower/upper infinite endpoints and fixed first finite cutpoint c_1=0 identify '
                             'location.',
              'c_2,...,c_(C-1)': 'C-2 ordered finite cutpoints sampled by native MCMCglmm; thresholds and outcome '
                                 'labels retain the declared order.',
              'Phi': 'Standard normal CDF; latent observation residual variance is fixed at one.'},
  'units': 'Labels have no assumed numeric spacing. Cutpoints, eta and standardized coefficients are dimensionless '
           'latent-liability coordinates; exported slopes are per original predictor unit.',
  'assumptions': ['User category order is required and is not lexical or inferred spacing.',
                  'A common latent predictor and thresholds imply the stated ordered-probit family; every category '
                  'requires retained observations.',
                  'Threshold intervals and coefficient intervals are conditional posterior summaries, not Gaussian '
                  'outcome coefficients or causal category effects.'],
  'reference_urls': ['https://doi.org/10.18637/jss.v033.i02',
                     'https://cran.r-project.org/web/packages/MCMCglmm/MCMCglmm.pdf']},
 {'id': 'generalized_kinship.poisson',
  'latex': 'Y_r\\mid e_r\\sim\\mathrm{Poisson}(\\exp(\\eta_r+e_r)),\\quad e_r\\sim N(0,\\sigma_e^2)',
  'meaning': 'The native Poisson model estimates observation-level lognormal overdispersion. exp(beta) is a '
             'conditional expected-count ratio for a one-unit predictor change.',
  'symbols': {'Y_r': 'Nonnegative integer count for record r; the adapter accepts zero offsets only.',
              'eta_r': 'Conditional log expected count excluding the observation-level residual, but including '
                       'declared fixed and shared Gaussian effects.',
              'e_r,sigma_e^2': 'Independent Gaussian observation-level lognormal residual and its estimated variance '
                               'under the native R prior; distinct from material/block effects.',
              'exp(eta_r+e_r)': 'Positive conditional expected count. Marginalizing e_r multiplies exp(eta_r) by '
                                'exp(sigma_e^2/2).',
              'exp(beta_j)': 'Conditional expected-count ratio for a one-unit change in original predictor j, '
                             'holding other terms fixed.'},
  'units': 'Y is a count; eta and e are dimensionless log-count coordinates, sigma_e^2 is squared log-scale variance '
           'and exp(beta) is a dimensionless count ratio.',
  'assumptions': ['Conditional Poisson likelihood plus lognormal observation overdispersion; this is not a '
                  'negative-binomial or zero-inflated model.',
                  'Equal exposure durations/areas are required for the implemented zero-offset route; any nonzero '
                  'supplied offset is rejected rather than ignored.',
                  'Reported ratios are conditional associations and do not automatically equal marginal causal rate '
                  'ratios.'],
  'reference_urls': ['https://doi.org/10.18637/jss.v033.i02',
                     'https://cran.r-project.org/web/packages/MCMCglmm/MCMCglmm.pdf']},
 {'id': 'generalized_kinship.kinship',
  'latex': '\\widetilde K=K_{SS}/\\overline{\\mathrm{diag}(K_{SS})}+\\delta I',
  'meaning': 'All supplied K entries are validated before exclusions. The retained-material marginal matrix is '
             'normalized and inverted. Ridge delta defaults to zero and is never chosen from the phenotype.',
  'symbols': {'K': 'Full supplied material covariance in kinship_ids order; symmetry, PSD and positive diagonals are '
                   'checked before observation exclusions.',
              'S,K_SS': 'Materials retaining complete observations and their marginal principal submatrix; not a '
                        'conditional Schur complement.',
              'diag_bar': 'Mean diagonal of the retained marginal K_SS before adding ridge.',
              'delta': 'Explicit kinship_ridge in [0,0.1], default zero; adds independent material variance to the '
                       'covariance shape.',
              'K_tilde,I': 'm by m normalized-plus-ridge covariance and identity; the named inverse of this '
                           'positive-definite matrix is passed as ginverse.'},
  'units': 'K normalization, delta and K_tilde are dimensionless covariance-shape quantities; the material variance '
           'multiplier supplies latent squared units.',
  'assumptions': ['The retained matrix must be invertible and numerically well conditioned; no automatic ridge or '
                  'indefinite-matrix rescue is applied.',
                  'A nonzero ridge changes the scientific covariance model and needs an explicit recorded rationale '
                  'outside the matrix identity.',
                  'The same material effect is reused for repeated records; K does not by itself make an exposure '
                  'effect causal.'],
  'reference_urls': ['https://doi.org/10.18637/jss.v033.i02',
                     'https://cran.r-project.org/web/packages/MCMCglmm/MCMCglmm.pdf']}]


def _number(value, label, low, high, integer=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(label + ' must be a finite number')
    try: x = float(value)
    except (ValueError, OverflowError): raise ValueError(label + ' must be a finite number')
    if not math.isfinite(x) or not low <= x <= high or (integer and not x.is_integer()):
        raise ValueError(label + ' is outside its permitted range')
    return int(x) if integer else x


def parameters(config=None):
    if config is not None and not isinstance(config, dict):
        raise ValueError('Generalized kinship settings must be an object')
    c = dict(config or {})
    if set(c) - CONFIG_KEYS:
        raise ValueError('Unknown generalized kinship settings: ' + ', '.join(sorted(set(c) - CONFIG_KEYS)))
    family = c.get('family', 'binary')
    if family not in ('binary', 'poisson', 'ordinal'):
        raise ValueError('Choose binary, poisson or ordinal family')
    repeat = c.get('repeat_intercept', False)
    if not isinstance(repeat, bool):
        raise ValueError('repeat_intercept must be boolean')
    out = {'family': family, 'repeat_intercept': repeat}
    for key, default, low, high, integer in [
        ('credible_mass', .95, .5, .999, False),
        ('burnin', 5000, 100, 100000, True), ('draws', 2000, 100, 20000, True),
        ('thin', 5, 1, 100, True), ('chains', 4, 2, 8, True),
        ('seed', 37, 0, 2**31 - 20, True), ('timeout', 7200, 30, 86400, True),
        ('fixed_prior_sd', 2.5, .05, 20, False), ('intercept_prior_sd', 5, .1, 30, False),
        ('random_prior_scale', 1, .01, 10, False), ('random_prior_df', 1, .5, 30, False),
        ('residual_prior_scale', 1, .01, 10, False), ('residual_prior_df', 2, .5, 30, False),
        ('kinship_ridge', 0, 0, .1, False),
    ]:
        out[key] = _number(c.get(key, default), key, low, high, integer)
    if out['chains'] * (out['burnin'] + out['draws'] * out['thin']) > 4_000_000:
        raise ValueError('Combined MCMC iteration count exceeds the computation budget')
    return out


def _text(value, label, empty=False):
    if not isinstance(value, str) or (not empty and not value.strip()) or len(value) > 200 or any(ord(x) < 32 for x in value):
        raise ValueError(label + ' must be nonempty text without control characters')
    return value


def _ids(values, n, label, unique=True):
    if not isinstance(values, list) or len(values) != n:
        raise ValueError(label + ' must align with every original observation')
    result = [_text(x, label) for x in values]
    if unique and len(set(result)) != n:
        raise ValueError(label + ' must contain unique identifiers')
    return result


def _numeric(values, shape, label, missing=False):
    if len(shape) == 2:
        if not isinstance(values, list) or len(values) != shape[0] or any(not isinstance(r, list) or len(r) != shape[1] for r in values):
            raise ValueError(label + ' has incorrect dimensions')
        flat = [v for row in values for v in row]
    else:
        if not isinstance(values, list) or len(values) != shape[0]:
            raise ValueError(label + ' has incorrect dimensions')
        flat = values
    def valid(v):
        if v is None: return missing
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, Real): return False
        try: return math.isfinite(float(v))
        except (ValueError, OverflowError): return False
    if any(not valid(v) for v in flat):
        raise ValueError(label + ' must contain finite numbers' + (' or explicit null' if missing else ''))
    return np.array([np.nan if v is None else float(v) for v in flat], float).reshape(shape)


def _prepare(payload, config=None):
    cfg = parameters(config)
    if not isinstance(payload, dict) or set(payload) - PAYLOAD_KEYS:
        raise ValueError('Unknown generalized kinship input fields')
    observations = payload.get('observation_ids')
    if not isinstance(observations, list) or not 20 <= len(observations) <= 2000:
        raise ValueError('Generalized kinship supports 20 to 2000 original observations')
    n = len(observations)
    observations = _ids(observations, n, 'observation_ids')
    samples = _ids(payload.get('sample_ids'), n, 'sample_ids', False)
    kinship_ids = payload.get('kinship_ids')
    if not isinstance(kinship_ids, list) or not 6 <= len(kinship_ids) <= 500:
        raise ValueError('Supply 6 to 500 material identifiers for K')
    kinship_ids = _ids(kinship_ids, len(kinship_ids), 'kinship_ids')
    lookup = {v: i for i, v in enumerate(kinship_ids)}
    if set(samples) - set(kinship_ids):
        raise ValueError('Every observation material must appear in kinship_ids')
    K = _numeric(payload.get('kinship'), (len(kinship_ids), len(kinship_ids)), 'kinship')
    scale = float(np.max(np.abs(K)))
    if scale<=0:
        raise ValueError('The original full kinship matrix must be positive semidefinite with positive diagonal')
    # This is a shape check on the original material universe, before outcome
    # exclusions or an explicitly requested ridge. Keep the scale for receipts.
    K=K/scale
    if not np.allclose(K, K.T, rtol=0, atol=1e-10):
        raise ValueError('The original full kinship matrix must be symmetric')
    eigenvalues = np.linalg.eigvalsh((K + K.T) / 2)
    if float(eigenvalues[0]) < -1e-9 or np.any(np.diag(K) <= 0):
        raise ValueError('The original full kinship matrix must be positive semidefinite with positive diagonal')
    names = payload.get('fixed_effect_names', [])
    if not isinstance(names, list) or len(names) > 32:
        raise ValueError('Supply at most 32 fixed-effect names')
    names = _ids(names, len(names), 'fixed_effect_names')
    if '(Intercept)' in names:
        raise ValueError('The intercept is added automatically')
    X = _numeric(payload.get('fixed_effects', [[] for _ in range(n)]), (n, len(names)), 'fixed_effects', True)
    values = payload.get('outcome')
    if not isinstance(values, list) or len(values) != n:
        raise ValueError('outcome must align with every observation')
    order = payload.get('category_order')
    if cfg['family'] == 'ordinal':
        if not isinstance(order, list) or not 3 <= len(order) <= 12:
            raise ValueError('Ordinal data require 3 to 12 explicitly ordered categories')
        if any(isinstance(v, bool) or not isinstance(v, (str, int, float)) or (isinstance(v, str) and (not v.strip() or len(v) > 200)) or (isinstance(v, (int, float)) and not math.isfinite(v)) for v in order):
            raise ValueError('Ordinal categories must be distinct finite numbers or nonempty text')
        if len(set(order)) != len(order) or (any(isinstance(v, str) for v in order) and not all(isinstance(v, str) for v in order)):
            raise ValueError('Ordinal category order must use one consistent label type without duplicates')
        if any(v is not None and (isinstance(v, bool) or v not in order) for v in values):
            raise ValueError('Every nonmissing ordinal observation must occur in category_order')
        y = np.array([np.nan if v is None else order.index(v) + 1 for v in values], float)
    else:
        if order is not None:
            raise ValueError('category_order is only used for ordinal outcomes')
        y = _numeric(values, (n,), 'outcome', True)
        observed = y[np.isfinite(y)]
        if cfg['family'] == 'binary' and not set(observed).issubset({0., 1.}):
            raise ValueError('Binary outcomes must be 0, 1 or null')
        if cfg['family'] == 'poisson' and (np.any(observed < 0) or np.any(observed > 10_000_000) or np.any(observed != np.floor(observed))):
            raise ValueError('Poisson outcomes must be integer counts between zero and 10 million')
    offsets = _numeric(payload.get('offset', [0] * n), (n,), 'offset')
    # MCMCglmm 2.36 does not add model.offset to its linear predictor. Never
    # silently discard it or call a narrow coefficient prior an exact offset.
    if np.any(offsets != 0):
        raise ValueError('MCMCglmm 2.36 does not support an exact nonzero offset; unequal exposure requires a native offset-capable engine. No offset has been ignored.')
    blocks = None
    if 'block_ids' in payload:
        blocks = _ids(payload['block_ids'], n, 'block_ids', False)
    included = np.isfinite(y) & np.isfinite(X).all(axis=1)
    excluded = [{'observation_id': observations[i], 'sample_id': samples[i], 'reason': 'missing_outcome' if not np.isfinite(y[i]) else 'missing_fixed_effect'} for i in np.flatnonzero(~included)]
    ix = np.flatnonzero(included)
    if len(ix) < max(20, len(names) + 5):
        raise ValueError('At least 20 complete observations and five residual fixed-design degrees are required')
    y = y[ix]; X = X[ix]
    ids = [observations[i] for i in ix]; materials = [samples[i] for i in ix]
    material_ids = [s for s in kinship_ids if s in set(materials)]
    if len(material_ids) < 6:
        raise ValueError('At least six materials must retain observations')
    counts = Counter(y)
    if cfg['family'] == 'binary' and (set(counts) != {0., 1.} or min(counts.values()) < 5):
        raise ValueError('Binary fitting requires at least five complete observations of each outcome')
    if cfg['family'] == 'ordinal' and (set(counts) != set(range(1, len(order) + 1)) or min(counts.values()) < 3):
        raise ValueError('Every declared ordinal category needs at least three complete observations')
    if cfg['family'] == 'poisson' and (len(counts) < 2 or float(y.sum()) == 0):
        raise ValueError('Poisson fitting requires varying nonzero counts')
    means = X.mean(axis=0); scales = X.std(axis=0)
    if np.any(scales <= np.finfo(float).eps * np.maximum(1, np.max(np.abs(X), axis=0))):
        raise ValueError('Fixed predictors must vary; do not supply an intercept column')
    standardized = (X - means) / scales
    if np.linalg.matrix_rank(np.column_stack((np.ones(len(ix)), standardized))) != len(names) + 1:
        raise ValueError('Fixed predictors are linearly dependent; declare an estimable design')
    ki = [lookup[s] for s in material_ids]
    Ks = K[np.ix_(ki, ki)].copy()
    diagonal_mean = float(np.diag(Ks).mean()); Ks /= diagonal_mean
    Ks += cfg['kinship_ridge'] * np.eye(len(ki))
    ke = np.linalg.eigvalsh((Ks + Ks.T) / 2)
    if float(ke[0]) <= max(1., float(ke[-1])) * 1e-10:
        raise ValueError('Retained K is singular or ill-conditioned. Supply an explicit positive kinship_ridge if scientifically justified; no automatic ridge was applied.')
    material_counts = Counter(materials)
    if cfg['repeat_intercept']:
        if sum(v >= 2 for v in material_counts.values()) < 3:
            raise ValueError('An independent material intercept needs repeated observations in at least three materials')
        if np.allclose(Ks, np.eye(len(ki)) * np.diag(Ks).mean(), atol=1e-10, rtol=1e-10):
            raise ValueError('Identity K and an independent material intercept have indistinguishable variance structures')
    selected_blocks = [blocks[i] for i in ix] if blocks else None
    if selected_blocks:
        bc = Counter(selected_blocks)
        if not 2 <= len(bc) <= 100 or min(bc.values()) < 2:
            raise ValueError('Block intercepts require 2 to 100 blocks and at least two complete observations per block')
        if all(len({selected_blocks[i] for i, s in enumerate(materials) if s == m}) == 1 for m in material_ids) and len(set(selected_blocks)) == len(material_ids) and cfg['repeat_intercept']:
            raise ValueError('Block and material intercepts define the same grouping')
    if cfg['chains'] * (cfg['burnin'] + cfg['draws'] * cfg['thin']) * (len(ix) + len(ki)) > 1_500_000_000:
        raise ValueError('MCMC and observation settings exceed the generalized mixed-model budget')
    for key in ('trait', 'unit'):
        if key in payload: _text(payload[key], key, True)
    provenance = payload.get('provenance', {})
    if not isinstance(provenance, dict):
        raise ValueError('provenance must be an object')
    try: json.dumps(provenance, allow_nan=False)
    except (ValueError, TypeError): raise ValueError('provenance must contain finite JSON values')
    native = {'observation_ids': ids, 'sample_ids': materials, 'outcome': y.tolist(),
              'fixed_effects': standardized.tolist(), 'fixed_effect_names': names,
              'means': means.tolist(), 'scales': scales.tolist(), 'kinship_ids': material_ids,
              'kinship': Ks.tolist(), 'block_ids': selected_blocks, 'category_order': order}
    diagnostic = {'input_n': n, 'analysis_n': len(ix), 'material_n': len(ki),
                  'excluded_n': len(excluded), 'block_n': len(set(selected_blocks or [])),
                  'fixed_effect_n': len(names), 'kinship_full_n': len(kinship_ids),
                  'kinship_full_min_eigenvalue': float(eigenvalues[0])*scale,
                  'kinship_validation_scale': scale,
                  'kinship_full_relative_min_eigenvalue': float(eigenvalues[0]),
                  'kinship_retained_min_eigenvalue': float(ke[0]),
                  'kinship_diagonal_normalizer': diagonal_mean*scale, 'kinship_ridge': cfg['kinship_ridge'],
                  'repeat_intercept': cfg['repeat_intercept'], 'kinship_used': True,
                  'observation_ids_unique': True, 'material_observation_counts': dict(material_counts),
                  'outcome_category_counts': [{'category': (order[int(k) - 1] if order else int(k)), 'n': v} for k, v in sorted(counts.items())] if cfg['family'] != 'poisson' else [],
                  'fixed_scaling': [{'term': names[j], 'mean': float(means[j]), 'sd': float(scales[j])} for j in range(len(names))],
                  'offset': 'zero only; no nonzero offset is silently ignored'}
    return native, cfg, diagnostic, excluded


def validate_input(payload, config=None):
    _, cfg, diagnostic, _ = _prepare(payload, config)
    return {'status': 'READY', 'method_id': METHOD_ID, 'family': cfg['family'], **diagnostic}


def availability(root=None):
    base = Path(root or HERE)
    exe = find_executable('Rscript', 'HAP_RSCRIPT', 'runtime/R/bin/Rscript.exe', root=base)
    result = {'available': False, 'package': 'MCMCglmm', 'required_version': NATIVE_VERSION,
              'dependencies': ['Matrix', 'coda', 'ape', 'corpcor', 'tensorA', 'cubature', 'jsonlite', 'posterior'],
              'setup': 'Install MCMCglmm 2.36, jsonlite and posterior into the explicitly selected R library, and configure the platform-native Rscript.'}
    if not exe:
        return {**result, 'reason': 'Native Rscript is not configured'}
    code = r_library_code(base) + 'oryvia_require("MCMCglmm");oryvia_require("posterior");oryvia_require("jsonlite");stopifnot(as.character(packageVersion("MCMCglmm"))=="2.36");cat("ORYVIA_MCMCGLMM_READY")'
    try:
        run = run_bounded([str(exe), '--vanilla', '-e', code], capture_output=True,
                             text=True, encoding='utf8', errors='replace', timeout=45,
                             env=r_environment(base), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.SubprocessError) as exc:
        return {**result, 'reason': str(exc)}
    ok = run.returncode == 0 and 'ORYVIA_MCMCGLMM_READY' in run.stdout
    return {**result, 'available': ok, 'version': NATIVE_VERSION if ok else None,
            'reason': None if ok else (run.stderr + run.stdout)[-2500:]}


def _run_native(payload, config, outdir=None, root=None):
    base = Path(root or HERE)
    ready = availability(base)
    if not ready['available']:
        raise ValueError('Native MCMCglmm is unavailable: ' + str(ready.get('reason')) + '. ' + ready['setup'])
    temp = tempfile.TemporaryDirectory(prefix='oryvia_generalized_') if outdir is None else None
    work = Path(temp.name) if temp else Path(outdir)
    work.mkdir(parents=True, exist_ok=True)
    try:
        bridge = (HERE / 'generalized_kinship.R').read_bytes()
        runtime = (base / 'r_runtime.R').read_bytes()
        (work / 'generalized_kinship_native.R').write_bytes(bridge)
        (work / 'native_runtime.R').write_bytes(runtime)
        implementation = {'adapter_sha256': hashlib.sha256(bridge).hexdigest(),
                          'runtime_sha256': hashlib.sha256(runtime).hexdigest()}
        (work / 'input.json').write_text(json.dumps({'payload': payload, 'config': config}, ensure_ascii=False, allow_nan=False), encoding='utf8')
        exe = find_executable('Rscript', 'HAP_RSCRIPT', 'runtime/R/bin/Rscript.exe', root=base)
        try:
            with (work / 'native.log').open('w', encoding='utf8') as log:
                run = run_bounded([str(exe), '--vanilla', str((work / 'generalized_kinship_native.R').resolve()), str(base), str(work.resolve())],
                                     cwd=work, env=r_environment(base), stdout=log, stderr=subprocess.STDOUT,
                                     timeout=config['timeout'], creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except subprocess.TimeoutExpired as exc:
            raise ValueError('Native MCMCglmm exceeded the configured time budget; no completed fit is reported') from exc
        if run.returncode:
            raise ValueError('Native MCMCglmm failed: ' + (work / 'native.log').read_text(encoding='utf8', errors='replace')[-3500:])
        result = json.loads((work / 'native_result.json').read_text(encoding='utf8'))
        if result.get('native', {}).get('package') != 'MCMCglmm' or result['native'].get('version') != NATIVE_VERSION:
            raise ValueError('Native MCMCglmm package/version result mismatch')
        result['native'].update(implementation)
        result['files'] = [] if temp else [p.name for p in work.iterdir() if p.is_file()]
        return result
    finally:
        if temp: temp.cleanup()


def _diagnostic_passes(row, chains):
    values = [row.get(k) for k in ('rhat', 'ess_bulk', 'ess_tail', 'mcse_mean')]
    return (all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)
            and 0 < values[0] <= 1.01 and min(values[1:3]) >= 100 * chains and values[3] >= 0)


def analyze(payload, config=None, outdir=None):
    native_payload, cfg, diagnostic, excluded = _prepare(payload, config)
    result = _run_native(native_payload, cfg, outdir)
    ds = result.get('chain_diagnostics', [])
    if isinstance(ds, dict): ds = [ds]
    fixed = result.get('rows', [])
    variance = result.get('variance_rows', [])
    cutpoints = result.get('cutpoint_rows', [])
    expected = {'beta:' + n for n in ['(Intercept)'] + native_payload['fixed_effect_names']}
    expected |= {'variance:kinship'}
    if cfg['repeat_intercept']: expected.add('variance:material')
    if native_payload['block_ids']: expected.add('variance:block')
    if cfg['family'] == 'poisson': expected.add('variance:observation')
    if cfg['family'] == 'ordinal': expected |= {'cutpoint:' + str(i) for i in range(2, len(native_payload['category_order']))}
    variables = [r.get('variable') for r in ds]
    complete_diagnostics = len(variables) == len(expected) and set(variables) == expected
    passed = complete_diagnostics and all(_diagnostic_passes(r, cfg['chains']) for r in ds)
    diagnostic.update(mcmc_diagnostics_passed=passed, mcmc_diagnostics_complete=complete_diagnostics,
                      diagnostic_rule='Every reported fixed coefficient, estimated variance and free cutpoint: rank-normalized Rhat <= 1.01 and bulk/tail ESS >= 100 per chain; finite mean MCSE is reported.',
                      expected_diagnostic_variables=sorted(expected),
                      residual_variance_fixed=1 if cfg['family'] in ('binary', 'ordinal') else None,
                      full_gwas_scan=False, causal_identification=False)
    out = {'schema': SCHEMA, 'method_id': METHOD_ID, 'status': 'complete' if passed else 'partial',
           'rows': fixed, 'summary': {'family': cfg['family'], 'link': 'log' if cfg['family'] == 'poisson' else 'probit',
                                    'analysis_n': diagnostic['analysis_n'], 'material_n': diagnostic['material_n'],
                                    'fixed_effect_n': len(native_payload['fixed_effect_names']), 'credible_mass': cfg['credible_mass']},
           'tables': {'fixed_effects': fixed, 'variance_components': variance,
                      'cutpoints': cutpoints, 'chain_diagnostics': ds, 'excluded_observations': excluded},
           'chain_diagnostic_rows': ds, 'variance_rows': variance, 'cutpoint_rows': cutpoints,
           'excluded_rows': excluded, 'diagnostics': diagnostic, 'config': cfg, 'parameters': cfg,
           'native': result['native'], 'formulas': FORMULAS, 'references': REFERENCES,
           'provenance': copy.deepcopy(payload.get('provenance', {})), 'trait': payload.get('trait', ''),
           'unit': payload.get('unit', ''), 'files': result.get('files', []),
           'scope': 'Joint Bayesian generalized mixed model for a declared fixed-effect design. Kinship and explicitly chosen material/block effects are integrated by native MCMCglmm. Coefficients are conditional adjusted associations, not causal effects or an automated genome-wide significance scan. Binary/ordinal effects use the latent probit scale. Poisson includes lognormal observation-level overdispersion and currently requires equal exposure (zero offset).',
           'parameter_origin': 'MCMCglmm 2.36 threshold/Poisson likelihood and ginverse implementation. Fixed predictors are centered and scaled once for stated Normal priors, then coefficient draws are returned to original predictor units. Random components use explicit parameter-expanded priors; Poisson residual prior is inverse-Wishart. All hyperparameters and K ridge are recorded; none is selected from a discovery P-value.'}
    json.dumps(out, allow_nan=False)
    if outdir is not None:
        work = Path(outdir)
        (work / 'result.json').write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        for name, rows in out['tables'].items():
            if not rows: continue
            columns = list(dict.fromkeys(k for row in rows for k in row))
            with (work / (name + '.tsv')).open('w', encoding='utf8', newline='') as stream:
                writer = csv.writer(stream, delimiter='\t'); writer.writerow(columns)
                for row in rows:
                    values = [row.get(k) for k in columns]
                    writer.writerow(["'" + v if isinstance(v, str) and v[:1] in '=+-@' else v for v in values])
        out['files'] = sorted({*out['files'], 'result.json', *(name + '.tsv' for name, rows in out['tables'].items() if rows)})
        (work / 'result.json').write_text(json.dumps(out, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    return out


def example(family='ordinal'):
    if family not in ('binary', 'poisson', 'ordinal'): raise ValueError('Unknown example family')
    rng = np.random.default_rng(812)
    m = 36; repeats = 3; n = m * repeats
    K = .7 * np.eye(m) + .3 * np.kron(np.eye(m // 3), np.ones((3, 3)))
    material_effect = rng.multivariate_normal(np.zeros(m), .35 * K)
    marker = rng.binomial(2, .4, m).astype(float)
    marker = np.repeat(marker, repeats)
    environmental = rng.normal(size=n)
    block = np.tile(np.arange(repeats), m)
    eta = 1.05 * (marker - marker.mean()) + .35 * environmental + np.repeat(material_effect, repeats) + np.array([-.3, 0, .3])[block]
    latent = eta + rng.normal(size=n)
    order = ['low', 'middle', 'high']
    y = [order[i] for i in np.digitize(latent, [-.5, .65])] if family == 'ordinal' else (latent > 0).astype(int).tolist() if family == 'binary' else rng.poisson(np.exp(.2 + .6 * eta)).tolist()
    payload = {'observation_ids': ['OBS_' + str(i + 1) for i in range(n)],
               'sample_ids': ['MAT_' + str(i + 1) for i in range(m) for _ in range(repeats)],
               'outcome': y, 'fixed_effects': np.column_stack((marker, environmental)).tolist(),
               'fixed_effect_names': ['marker_dosage', 'environment'],
               'kinship_ids': ['MAT_' + str(i + 1) for i in range(m)], 'kinship': K.tolist(),
               'block_ids': ['BLOCK_' + str(i + 1) for i in block], 'trait': 'synthetic_' + family,
               'provenance': {'synthetic': True, 'design': '36 related materials, three repeated observations, three crossed blocks'}}
    if family == 'ordinal': payload['category_order'] = order
    return {'method_id': METHOD_ID, 'payload': payload, 'config': {'family': family, 'repeat_intercept': True,
            'burnin': 5000, 'draws': 2000, 'thin': 5, 'chains': 4, 'seed': 37}, 'synthetic': True}

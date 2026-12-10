"""Training-only stacking, independent split calibration and frozen prediction.

The model artifact contains coefficients and training transformations, never raw
training records. Prediction verifies the JSON checksum and the declared input
definition, aligns columns by identifier, and never fits a statistical model.
"""
from __future__ import annotations

import argparse
import copy
from decimal import Decimal, ROUND_CEILING
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import struct

import numpy as np

import nested_stacking as stacking
import pipeline_validation as pipeline
from phenotype_validation import (_clean, _digest, _folds, _identifiers, _integer,
                                  _metrics, _numeric, _predict)
from gxe_mixed import _write
from prediction_design_contract import implementation_fingerprint
from prediction_weight_diagnostics import FORMULAS as WEIGHT_GEOMETRY_FORMULAS

METHOD_ID = 'calibrated_prediction'
METHOD_NAME = 'Calibrated prediction for new samples (split conformal)'
SCHEMA = 'oryvia.calibrated_prediction.v1'
MODEL_SCHEMA = 'oryvia.frozen_calibrated_predictor.v2'
ROLES = ('proper_training', 'calibration', 'test')
LIMITS = {**stacking.LIMITS}
PAYLOAD_KEYS = set(pipeline.PAYLOAD_KEYS) | {'action', 'data_definition', 'roles', 'model'}
PREDICT_KEYS = {'action', 'model', 'sample_ids', 'genotype', 'marker_ids',
                'covariates', 'covariate_names', 'groups', 'data_definition', 'provenance'}
CONFIG_KEYS = (set(stacking.CONFIG_KEYS) - {'outer_folds'}) | {
    'alpha', 'train_fraction', 'calibration_fraction', 'exchangeability_confirmed', 'design_basis',
    'coverage_mode', 'calibration_failure_probability', 'iid_calibration_units_confirmed'}
REFERENCES = [
    {'id': 'Vovk2012', 'title': 'Vovk V (2012). Conditional validity of inductive conformal predictors. Proceedings of Machine Learning Research 25:475–490.',
     'url': 'https://proceedings.mlr.press/v25/vovk12.html',
     'supports': 'Proposition 2b gives a finite-sample binomial bound for training-conditional PAC coverage under iid calibration/future units. ORYVIA inverts this order-statistic bound; it does not claim a new theorem or coverage conditional on arbitrary covariates.'},
    {'id': 'Lei2018', 'title': "Lei J, G'Sell M, Rinaldo A, Tibshirani RJ, Wasserman L (2018). Distribution-Free Predictive Inference for Regression. JASA 113:1094–1111.",
     'url': 'https://doi.org/10.1080/01621459.2017.1307116',
     'supports': 'A predictor fitted without calibration records, absolute-residual scores, and the finite-sample corrected split-conformal order statistic. The paper does not propose this ORYVIA stacking implementation.'},
    {'id': 'Lee2023', 'title': 'Lee Y, Barber RF, Willett R (2023; revised 2025). Distribution-free inference with hierarchical data.',
     'url': 'https://arxiv.org/abs/2306.06342',
     'supports': 'Exchangeability must match the hierarchical observational unit. ORYVIA applies the ordinary split-conformal rank argument to one maximum residual per whole group; it does not implement the paper HCP algorithm.'},
    *copy.deepcopy(stacking.REFERENCES),
]
FORMULAS = [{'id': 'calibrated.training',
  'latex': '\\hat w_T=\\arg\\min_{w\\in\\Delta_K}R_T(w),\\qquad \\hat f_T(x)=\\sum_k\\hat w_{T,k}\\hat '
           'f_{T,k}(x)',
  'meaning': 'Only proper-training inner out-of-fold predictions fit the simplex weights. Candidates then '
             'refit on all proper-training rows. Calibration and test outcomes are absent from both fits.',
  'symbols': {'T': 'proper-training rows excluding calibration and test roles',
              'Delta_K,w': 'simplex of K nonnegative candidate weights',
              'R_T': 'selected pooled/equal-group/minimax squared inner OOF loss',
              'f_hat_{T,k}': 'candidate k refitted on all proper-training rows'},
  'units': 'Predictions have phenotype units; the weight objective has squared internally scaled outcome '
           'units; weights dimensionless.',
  'assumptions': ['All training transformations, selection and weights exclude calibration and test '
                  'outcomes.',
                  'The complete fitting procedure is frozen before calibration.'],
  'reference_urls': ['https://doi.org/10.2202/1544-6115.1309',
                     'https://doi.org/10.1080/01621459.2017.1307116']},
 {'id': 'calibrated.rank',
  'latex': 'r_i=|y_i-\\hat f_T(x_i)|,\\qquad k=\\lceil(m+1)(1-\\alpha)\\rceil,\\qquad q=r_{(k)}',
  'meaning': 'The calibration unit is one independent material, or one maximum residual per complete group. '
             'If k exceeds the number of calibration units, q is positive infinity and finite interval '
             'endpoints are not reported.',
  'symbols': {'m': 'number of admitted calibration units, not records within a group',
              'r_i': 'absolute residual for one material, or maximum residual for a whole group',
              'alpha': 'prespecified marginal noncoverage probability in (0,1)',
              'k': 'finite-sample corrected ascending calibration rank',
              'q': 'kth order statistic, +infinity when k>m'},
  'units': 'r_i, q and interval half-width have phenotype units; alpha dimensionless; m and k counts.',
  'assumptions': ['Calibration/future units exchangeable conditional on the independent proper-training '
                  'procedure.',
                  'A non-finite valid rank is reported as unbounded rather than replaced with the largest '
                  'finite residual.'],
  'reference_urls': ['https://doi.org/10.1080/01621459.2017.1307116', 'https://arxiv.org/abs/2306.06342']},
 {'id': 'calibrated.group',
  'latex': 'R_g=\\max_{i\\in g}|y_i-\\hat f_T(x_i)|,\\qquad C_T(x)=[\\hat f_T(x)-q,\\hat f_T(x)+q]',
  'meaning': 'Under exchangeability of complete calibration and future groups, the group-maximum score '
             'targets simultaneous coverage of all observations in a future complete group. It is not '
             'individual-record exchangeability or arbitrary-distribution conditional coverage.',
  'symbols': {'g': 'a complete calibration/future group',
              'R_g': 'largest absolute residual across all records of group g',
              'f_hat_T': 'frozen proper-training predictor',
              'q': 'quantile of the whole-group calibration scores',
              'C_T(x)': 'prediction set at x using that frozen half-width'},
  'units': 'R_g, q and prediction-set endpoints have phenotype units.',
  'assumptions': ['Exchangeable complete groups with comparable group-generating sampling.',
                  'The event is simultaneous coverage within one future complete group, not arbitrary-X '
                  'conditional coverage.'],
  'reference_urls': ['https://arxiv.org/abs/2306.06342', 'https://doi.org/10.1080/01621459.2017.1307116']},
 {'id': 'calibrated.pac',
  'latex': 'k=\\min\\{j\\in\\{1,\\ldots,m\\}:\\Pr[\\mathrm{Bin}(m,1-\\alpha)\\ge j]\\le\\delta\\},\\quad '
           'q=r_{(k)},\\quad\\Pr_{\\mathrm{cal}}\\{\\Pr_{\\mathrm{new}}(Y\\in C\\mid '
           'T,\\mathrm{cal})\\ge1-\\alpha\\mid T\\}\\ge1-\\delta',
  'meaning': 'Optional PAC mode requires iid calibration and future units conditional on independently fixed '
             'proper training T. Alpha is future miscoverage; delta is the chance over calibration samples '
             'of failing that coverage target. Both are prespecified. If no finite rank qualifies, q is '
             'positive infinity. For complete groups one score is the group maximum; the future event covers '
             'all records in one iid complete group. This is not conditional-on-X coverage or a guarantee '
             'under population drift.',
  'symbols': {'m': 'number of iid calibration units conditional on proper training T',
              'alpha': 'future-unit noncoverage target',
              'delta': 'probability over calibration samples of missing the coverage target',
              'j,k': 'candidate and selected ascending order-statistic ranks',
              'Bin(m,1-alpha)': 'binomial variable counting calibration scores below a target quantile',
              'Pr_cal,Pr_new': 'probability over calibration samples, and a separate future iid unit, '
                               'respectively'},
  'units': 'Probabilities dimensionless; q has phenotype units; k and m are counts.',
  'assumptions': ['Stronger iid calibration/future-unit assumption, conditional on independently fixed T; '
                  'prespecified alpha and delta.',
                  'If no finite rank satisfies the binomial tail inequality, q=+infinity. Group mode uses '
                  'one maximum score per complete iid group.'],
  'reference_urls': ['https://proceedings.mlr.press/v25/vovk12.html']},
 {'id': 'calibrated.frozen',
  'latex': '\\hat f_{T,k}(x,c)=a_k+(\\widetilde x-\\mu_T)^Tb_k+(c-\\mu_{C,T})^Td_k,\\qquad \\widetilde '
           'x_j=\\mu_{T,j}\\ \\mathrm{if}\\ x_j\\ \\mathrm{is\\ missing}',
  'meaning': 'Original-unit coefficients absorb training standardization and training-fitted PCs. The '
             'artifact contains these coefficients and means, without training records; application does not '
             'relearn transformations.',
  'symbols': {'x,c': 'new genotype-feature and observed-covariate vectors aligned by saved IDs',
              'mu_T,mu_{C,T}': 'proper-training imputation/centering means',
              'a_k,b_k,d_k': 'saved original-unit intercept and genotype/covariate coefficients after '
                             'absorbing training transforms and PCs',
              'x_tilde': 'new genotype with missing entries replaced by training marker means',
              'k': 'candidate index, not calibration rank in this equation'},
  'units': 'a and predictions phenotype units; b and d phenotype per original predictor unit.',
  'assumptions': ['Frozen artifact checksum and input definition match; no transformations are relearned '
                  'from new rows.',
                  'Original feature/covariate alignment and units must match the saved model.'],
  'reference_urls': ['https://doi.org/10.1080/01621459.2017.1307116',
                     'https://doi.org/10.2202/1544-6115.1309']}]


FORMULAS.extend(copy.deepcopy(WEIGHT_GEOMETRY_FORMULAS))
FORMULAS.extend(copy.deepcopy([f for f in stacking.FORMULAS if f['id'] in ('stacking.numerical_risk', 'stacking.affine_refinement', 'stacking.dual_scaling')]))


def _finite_json(value, name):
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError, OverflowError):
        raise ValueError(name + ' must contain finite JSON values; numeric missing entries use null') from None
    if len(text) > 32_000_000:
        raise ValueError(name + ' exceeds the local JSON budget')


def _text(value, name, limit=240):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(name + ' requires nonempty text up to ' + str(limit) + ' characters')
    return value


def _definition(raw, markers):
    required = {'trait', 'unit', 'genome_build', 'encoding'}
    if not isinstance(raw, dict) or not required <= set(raw) or set(raw) - required - {'marker_alleles'}:
        raise ValueError('data_definition requires trait, unit, genome_build, encoding and optional marker_alleles')
    result = {key: _text(raw[key], 'data_definition.' + key) for key in sorted(required)}
    if result['encoding'] not in ('diploid_effect_allele_dosage', 'binary_carrier'):
        raise ValueError('Declare diploid_effect_allele_dosage (0–2) or binary_carrier (0/1); encoding is never inferred or converted')
    if 'marker_alleles' in raw:
        alleles = raw['marker_alleles']
        if not isinstance(alleles, dict) or set(alleles) != set(markers):
            raise ValueError('marker_alleles must give an effect-allele label for every original marker ID')
        result['marker_alleles'] = {mid: _text(alleles[mid], 'effect allele', 80) for mid in sorted(markers)}
    return result


def _check_encoding(X, definition):
    if definition['encoding'] == 'binary_carrier' and np.any(np.isfinite(X)&(X!=0)&(X!=1)):
        raise ValueError('binary_carrier values must be exactly 0, 1 or null; dosage values are not automatically converted to carrier status')


def _number(value, name, lower, upper):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(name + f' must be finite in [{lower},{upper}]')
    return float(value)


def _settings(raw, has_groups):
    if raw is None: raw = {}
    if not isinstance(raw, dict) or set(raw) - CONFIG_KEYS:
        raise ValueError('Unknown calibrated prediction settings')
    c = copy.deepcopy(raw)
    c.setdefault('mode', 'default'); c.setdefault('objective', 'pooled')
    c.setdefault('split_mode', 'group' if has_groups else 'material')
    c.setdefault('seed', 20261024); c.setdefault('n_pcs', 0)
    c.setdefault('alpha', .1); c.setdefault('train_fraction', .6); c.setdefault('calibration_fraction', .2)
    c.setdefault('coverage_mode', 'marginal'); c.setdefault('iid_calibration_units_confirmed', False)
    c.setdefault('exchangeability_confirmed', False); c.setdefault('design_basis', '')
    c.setdefault('panel_unselected_confirmed', False)
    c.setdefault('eb_grid_size', 20); c.setdefault('eb_max_iter', 1000); c.setdefault('eb_tolerance', 1e-8)
    c.setdefault('optimizer_tolerance', 1e-12); c.setdefault('optimizer_max_iter', 2000)
    if c['mode'] not in ('default', 'manual', 'data_driven'): raise ValueError('mode must be default, manual or data_driven')
    if c['objective'] not in ('pooled', 'group_equal', 'minimax'): raise ValueError('Unknown prediction risk objective')
    if c['split_mode'] not in ('material', 'group'): raise ValueError('split_mode must be material or group')
    if has_groups and c['split_mode'] != 'group': raise ValueError('Declared groups require whole-group roles and inner validation')
    if c['split_mode'] == 'group' and not has_groups: raise ValueError('Whole-group calibration requires explicit original groups')
    if c['objective'] != 'pooled' and not has_groups: raise ValueError('Group risk objectives require explicit groups')
    if c['exchangeability_confirmed'] is not True:
        raise ValueError('Confirm exchangeability of the declared independent material or whole-group calibration units')
    c['design_basis'] = _text(c['design_basis'], 'design_basis', 2000)
    if c['panel_unselected_confirmed'] is not True: raise ValueError('Confirm that the raw marker panel was not selected on the cohort outcome')
    c['alpha'] = _number(c['alpha'], 'alpha', .001, .5)
    if c['coverage_mode'] not in ('marginal', 'pac'):
        raise ValueError('coverage_mode must be marginal or pac')
    if type(c['iid_calibration_units_confirmed']) is not bool:
        raise ValueError('iid_calibration_units_confirmed must be Boolean')
    if c['coverage_mode'] == 'pac':
        if c['iid_calibration_units_confirmed'] is not True:
            raise ValueError('PAC calibration requires iid calibration and future material or complete-group units, conditional on proper training; exchangeability alone is insufficient')
        c['calibration_failure_probability'] = _number(c.get('calibration_failure_probability', .05), 'calibration_failure_probability', .000001, .5)
    elif 'calibration_failure_probability' in c:
        raise ValueError('calibration_failure_probability applies only to PAC coverage mode')
    c['train_fraction'] = _number(c['train_fraction'], 'train_fraction', .1, .9)
    c['calibration_fraction'] = _number(c['calibration_fraction'], 'calibration_fraction', .01, .8)
    if c['train_fraction'] + c['calibration_fraction'] >= 1:
        raise ValueError('Train and calibration fractions must leave a nonempty test portion')
    c['seed'] = _integer(c['seed'], 'seed', 0, 2147483647)
    c['n_pcs'] = _integer(c['n_pcs'], 'n_pcs', 0, 10)
    c['optimizer_tolerance'] = _number(c['optimizer_tolerance'], 'optimizer_tolerance', 1e-12, 1e-7)
    c['optimizer_max_iter'] = _integer(c['optimizer_max_iter'], 'optimizer_max_iter', 50, 10000)
    c['candidates'] = stacking._library(raw, c['mode'])
    c.pop('top_k_grid', None); c.pop('lambda_grid', None)
    return c


def _assign_roles(ids, groups, cfg, explicit):
    position = {sample: i for i, sample in enumerate(ids)}
    if explicit is not None:
        if not isinstance(explicit, dict) or set(explicit) != set(ROLES):
            raise ValueError('roles requires proper_training, calibration and test sample ID arrays')
        entries = {role: _identifiers(explicit[role], 'roles.' + role) for role in ROLES}
        combined = [sample for role in ROLES for sample in entries[role]]
        if len(combined) != len(set(combined)) or set(combined) != set(ids):
            raise ValueError('Explicit roles must be mutually exclusive and cover every supplied material exactly once')
        mapping = {sample: role for role in ROLES for sample in entries[role]}
        if groups is not None:
            membership = {}
            for sample, group in zip(ids, groups):
                membership.setdefault(group, set()).add(mapping[sample])
            if any(len(roles) != 1 for roles in membership.values()):
                raise ValueError('A declared whole group cannot cross training, calibration or test roles')
    else:
        # Canonical ID ordering before randomization makes row reorder a pure
        # representation change, without consulting any genotype or phenotype.
        units = sorted(set(groups)) if groups is not None else sorted(ids)
        rng = np.random.default_rng(cfg['seed']); order = rng.permutation(len(units))
        nt = int(math.floor(cfg['train_fraction'] * len(units)))
        nc = int(math.floor(cfg['calibration_fraction'] * len(units)))
        if nt < (2 if groups is not None else 1) or nc < 1 or len(units)-nt-nc < 1:
            raise ValueError('The declared split fractions leave too few independent units; supply explicit roles or revise fractions')
        by_unit = {units[int(j)]: role for role, indices in zip(ROLES, (order[:nt], order[nt:nt+nc], order[nt+nc:])) for j in indices}
        mapping = {sample: by_unit[groups[i] if groups is not None else sample] for i, sample in enumerate(ids)}
    arrays = {role: np.asarray([position[sample] for sample in sorted(ids) if mapping[sample] == role], int) for role in ROLES}
    if len(arrays['proper_training']) < 12:
        raise ValueError('At least twelve proper-training materials are required, before accounting for covariates and inner splits')
    return arrays, [{'sample_id': sample, 'group': groups[i] if groups is not None else None, 'role': mapping[sample]} for i, sample in enumerate(ids)]


def _prepare(payload, config=None):
    if not isinstance(payload, dict) or set(payload) - PAYLOAD_KEYS:
        raise ValueError('Unknown calibrated prediction input fields')
    if payload.get('action', 'fit') != 'fit' or 'model' in payload:
        raise ValueError('Fitting accepts action fit and raw data, without a model artifact')
    if config is not None and 'config' in payload: raise ValueError('Supply config inside payload or separately, not both')
    _finite_json(payload, 'payload')
    raw = payload.get('config') if config is None else config
    cfg = _settings(raw, payload.get('groups') is not None)
    base = {key: copy.deepcopy(value) for key, value in payload.items() if key in pipeline.PAYLOAD_KEYS and key != 'config'}
    # Reuse the raw-panel contract; this does not perform fits or assign roles.
    local = {key: cfg[key] for key in ('seed', 'n_pcs', 'eb_grid_size', 'eb_max_iter', 'eb_tolerance', 'panel_unselected_confirmed')}
    local.update(mode='manual', split_mode=cfg['split_mode'], outer_folds=2, inner_folds=2,
                 association_model='GLM', top_k=1, ridge_lambda=1.)
    validated, ids, markers, X, y, C, groups, excluded = pipeline._validate(base, local)
    if excluded: raise ValueError('Outcome and observed covariates must be complete before assigning calibration roles; missing genotypes remain allowed')
    definition = _definition(payload.get('data_definition'), markers)
    _check_encoding(X, definition)
    roles, membership = _assign_roles(ids, groups, cfg, payload.get('roles'))
    train = roles['proper_training']; train_groups = [groups[i] for i in train] if groups is not None else None
    requested = _integer((raw or {}).get('inner_folds', 3), 'inner_folds', 2, 10)
    cfg['inner_folds'] = min(requested, len(set(train_groups))) if train_groups is not None and 'inner_folds' not in (raw or {}) else requested
    inner = _folds(len(train), train_groups, cfg['split_mode'], cfg['inner_folds'], cfg['seed'])
    families = set('plain' if c['kind'] in ('baseline', 'ridge') else c['kind'] for c in cfg['candidates'])
    sizes = [len(train)] + [len(train)-len(v) for v in inner]
    if min(sizes) <= C.shape[1] + cfg['n_pcs'] + 3:
        raise ValueError('An inner training split leaves insufficient information for the declared covariates and PCs')
    work = sum(len(families)*n*len(markers)*min(n,len(markers))*(2 if cfg['n_pcs'] else 1) + n**3*sum(f in ('glm_eb','mlm_eb') for f in families) for n in sizes)
    fits = len(sizes)*len(families); predictions = len(sizes)*len(cfg['candidates'])
    if fits > LIMITS['max_training_fits'] or predictions > LIMITS['max_candidate_predictions'] or work > LIMITS['max_decomposition_work']:
        raise ValueError('Calibrated prediction exceeds the declared local fit or decomposition budget; no candidate or marker was removed')
    cfg['parameter_basis'] = {'split': 'User-declared disjoint roles or label-blind seed split; fractions are editable computation presets, not estimated biological constants',
        'alpha': 'Prespecified miscoverage target, fixed before calibration and test outcomes are inspected',
        'coverage_mode': 'Marginal coverage averages over calibration samples; optional PAC bounds the calibration-sample probability of missing the declared future coverage target under iid units',
        'calibration_failure_probability': 'PAC-only prespecified failure probability delta; 0.05 is an editable decision preset, not a fitted biological parameter',
        'candidates': 'Predeclared library; only proper-training inner OOF predictions learn weights',
        'risk': 'User-declared pooled, group-equal or worst observed training-group target'}
    return dict(config=cfg, ids=ids, markers=markers, X=X, y=y, C=C, groups=groups,
                definition=definition, roles=roles, membership=membership, inner=inner,
                training_context_n=fits, candidate_prediction_n=predictions, estimated_decomposition_work=work,
                covariate_names=copy.deepcopy(payload.get('covariate_names', [])))


def validate_input(payload, config=None):
    if isinstance(payload, dict) and payload.get('action') == 'predict':
        if config not in (None, {}): raise ValueError('A frozen model cannot be retuned during prediction')
        d = _prepare_prediction(payload.get('model'), payload)
        return {'status': 'READY', 'method_id': METHOD_ID, 'action': 'predict', 'sample_n': len(d['ids']),
                'marker_n': len(d['model']['marker_ids']), 'model_sha256': d['model']['model_sha256']}
    d = _prepare(payload, config)
    rows = [{'role': role, 'sample_n': len(d['roles'][role]),
             'unit_n': len(set(d['groups'][i] for i in d['roles'][role])) if d['groups'] is not None else len(d['roles'][role])} for role in ROLES]
    m = next(row['unit_n'] for row in rows if row['role'] == 'calibration')
    k, bound = _calibration_rank(m, d['config']['alpha'], d['config']['coverage_mode'], d['config'].get('calibration_failure_probability'))
    return {'status': 'READY', 'method_id': METHOD_ID, 'action': 'fit', 'sample_n': len(d['ids']), 'marker_n': len(d['markers']),
            'role_counts': rows, 'calibration_unit_n': m, 'calibration_rank': k,
            'coverage_mode': d['config']['coverage_mode'], 'achieved_failure_bound': bound,
            'finite_interval_possible': k <= m, 'training_context_n': d['training_context_n'],
            'candidate_prediction_n': d['candidate_prediction_n'], 'estimated_decomposition_work': d['estimated_decomposition_work'],
            'role_membership': d['membership'], 'config': d['config']}


def _rank(m, alpha):
    # Interpret the user-entered JSON decimal exactly when computing the
    # discrete rank; do not move the target across a rank boundary with a
    # numerical tolerance or truncate an unattainable finite quantile.
    return int((Decimal(m+1)*(Decimal(1)-Decimal(str(alpha)))).to_integral_value(rounding=ROUND_CEILING))


def _calibration_rank(m, alpha, coverage_mode='marginal', delta=None):
    if coverage_mode == 'marginal':
        if delta is not None: raise ValueError('delta is only defined for PAC calibration')
        return _rank(m, alpha), None
    if coverage_mode != 'pac': raise ValueError('Unknown coverage mode')
    m=_integer(m, 'calibration unit count', 1, 500)
    alpha=_number(alpha, 'alpha', .001, .5)
    delta=_number(delta, 'calibration_failure_probability', .000001, .5)
    # Exact rational comparison of the JSON decimal probabilities prevents a
    # rounded binomial CDF from accepting the wrong discrete rank at equality.
    # Failure at rank k is P[Bin(m, alpha) <= m-k]. For k=m+1, q=+infinity.
    a=Fraction(str(alpha)); limit=Fraction(str(delta))
    numerator=a.numerator; complement=a.denominator-numerator
    denominator=a.denominator**m; term=complement**m; total=0
    selected=m+1; selected_total=0
    for j in range(m):
        total+=term
        if total*limit.denominator > limit.numerator*denominator: break
        selected=m-j; selected_total=total
        term=term*(m-j)*numerator//((j+1)*complement)
    return selected, float(Fraction(selected_total,denominator))


def _calibrate(rows, groups, alpha, coverage_mode='marginal', delta=None):
    if groups:
        labels = sorted(set(row['group'] for row in rows))
        scores = [{'unit_id': label, 'score': max(row['absolute_residual'] for row in rows if row['group'] == label),
                   'material_n': sum(row['group'] == label for row in rows)} for label in labels]
        unit = 'whole_group_maximum'
    else:
        scores = [{'unit_id': row['sample_id'], 'score': row['absolute_residual'], 'material_n': 1} for row in rows]
        unit = 'independent_material'
    ordered = sorted(scores, key=lambda row: (row['score'], row['unit_id']))
    for rank, row in enumerate(ordered, 1): row['order_rank'] = rank
    m = len(ordered); k,bound = _calibration_rank(m, alpha, coverage_mode, delta); q = ordered[k-1]['score'] if k <= m else None
    record = {'unit': unit, 'unit_n': m, 'rank': k, 'q': q, 'status': 'finite' if q is not None else 'unbounded',
            'alpha': alpha, 'target_coverage': 1-alpha, 'rank_rule': 'ceil((calibration_unit_n+1)*(1-alpha)); positive infinity when rank exceeds unit count',
            'coverage_mode': coverage_mode,
            'coverage_target': 'all records in one future exchangeable complete group' if groups else 'one future exchangeable independent material'}
    if coverage_mode == 'pac':
        record.update(calibration_failure_probability=delta, achieved_failure_bound=bound, iid_calibration_units_confirmed=True,
                      rank_rule='Smallest k with P[Bin(m,1-alpha)>=k]<=delta, compared exactly at JSON decimal targets; q=positive infinity if no finite rank qualifies',
                      coverage_target='With calibration-sample probability at least 1-delta, coverage at least 1-alpha for '+('all records in one future iid complete group' if groups else 'one future iid material')+' conditional on the frozen predictor and calibration sample')
    return record, ordered


def _compile(states, cfg, markers, covariate_names):
    compiled = []
    for candidate in cfg['candidates']:
        kind = candidate['kind']
        if kind in ('baseline','ridge'):
            state = states['plain']; transform = state['fit']; y = state['y']
            if kind == 'baseline':
                b = np.zeros(transform['Z'].shape[1]); gamma = transform['pinv_D']@y
            else:
                # Requesting a single in-training row only obtains coefficients;
                # no calibration/test observation enters this computation.
                _, _, b, gamma = _predict(transform, y, np.asarray([transform['means']]), np.asarray([transform['covariate_means']]), candidate['ridge_lambda'])
            selected_ids = [] if kind == 'baseline' else [markers[int(j)] for j in transform['selected']]
        else:
            fit = states[kind]; transform = fit['transform']
            _, _, detail = pipeline.predict_training_pipeline(fit, np.asarray([transform['means']]), np.asarray([transform['covariate_means']]), candidate['top_k'], candidate['ridge_lambda'])
            b = np.zeros(transform['Z'].shape[1]); indices = fit['order'][:min(candidate['top_k'],len(fit['order']))]
            b[indices] = np.asarray(detail['joint_coefficients_per_training_sd']); gamma = np.asarray(detail['adjustment_coefficients'])
            selected_ids = detail['selected_marker_ids']
        q = len(covariate_names)
        adjusted = np.asarray(b, float).copy()
        if len(transform['pc_scales']): adjusted += transform['loadings'].T@(gamma[1+q:]/transform['pc_scales'])
        full = np.zeros(len(markers)); full[transform['selected']] = adjusted/transform['scales'][transform['selected']]
        cov = gamma[1:1+q]/transform['covariate_scales'] if q else np.empty(0)
        if not np.isfinite(full).all() or not np.isfinite(cov).all() or not math.isfinite(float(gamma[0])):
            raise ValueError('Original-unit frozen coefficients exceed finite arithmetic')
        compiled.append({'candidate_id': candidate['id'], 'kind': kind, 'intercept_at_training_means': float(gamma[0]),
                         'marker_coefficients': full.tolist(), 'covariate_coefficients': cov.tolist(), 'selected_marker_ids': selected_ids})
    representative = next(iter(states.values()))
    t = representative['fit'] if 'fit' in representative else representative['transform']
    return compiled, t['means'].tolist(), t['covariate_means'].tolist()


def _predict_compiled(model, X, C):
    means = np.asarray(model['marker_means'],dtype=float); cm = np.asarray(model['covariate_means'],dtype=float)
    centered = np.where(np.isfinite(X),X,means)-means
    columns = [float(candidate['intercept_at_training_means']) + centered@np.asarray(candidate['marker_coefficients'],dtype=float) + (C-cm)@np.asarray(candidate['covariate_coefficients'],dtype=float) for candidate in model['candidates']]
    matrix = np.column_stack(columns); combined = matrix@np.asarray(model['weights'],dtype=float)
    if not np.isfinite(matrix).all() or not np.isfinite(combined).all(): raise ValueError('Frozen prediction exceeds finite arithmetic')
    return matrix, combined


def _sample_hash(value):
    return hashlib.sha256(('ORYVIA material ID v1\x00'+value).encode('utf8')).hexdigest()


def _group_hash(value):
    return hashlib.sha256(('ORYVIA group ID v1\x00'+value).encode('utf8')).hexdigest()


def _model_digest(value):
    """Hash model JSON by typed binary64 semantics, not decimal spellings.

    A browser JSON parse/stringify round trip can change 1.0 to 1, -0 to 0,
    and scientific notation to an integer token. All numeric model calculations
    use binary64, so finite numeric values hash their big-endian binary64 bits;
    both zero signs normalize to positive zero. Other JSON types remain distinct.
    This is a transport-stable checksum, not an authenticity signature.
    """
    def canonical(item):
        if item is None: return ['null']
        if type(item) is bool: return ['boolean', item]
        if type(item) in (int, float):
            try: number = float(item)
            except (ValueError, OverflowError):
                raise ValueError('Frozen model numbers must be representable as finite binary64') from None
            if not math.isfinite(number):
                raise ValueError('Frozen model numbers must be finite binary64')
            # JavaScript JSON.stringify uses the shortest decimal token that
            # recovers the same double, even when that token is an integer.
            if number == 0: number = 0.0
            return ['binary64', struct.pack('>d', number).hex()]
        if type(item) is str: return ['string', item]
        if type(item) is list: return ['array', [canonical(v) for v in item]]
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise ValueError('Frozen model object keys must be strings')
            return ['object', [[key, canonical(item[key])] for key in sorted(item)]]
        raise ValueError('Frozen model checksum accepts only JSON value types')
    try:
        encoded = json.dumps(canonical(value), ensure_ascii=True, separators=(',', ':'), allow_nan=False)
    except RecursionError:
        raise ValueError('Frozen model JSON is recursive or too deeply nested') from None
    return hashlib.sha256(encoded.encode('ascii')).hexdigest()


def _predictor_digest(model):
    keys = ('schema','marker_ids','covariate_names','data_definition','marker_means','covariate_means','candidates','weights')
    return _model_digest({key:model[key] for key in keys})


def _verify_model(model):
    expected = {'schema','method_id','marker_ids','covariate_names','data_definition','marker_means','covariate_means',
                'candidates','weights','calibration','split_mode','seen_sample_hashes','seen_group_hashes',
                'training_receipt_sha256','predictor_sha256','model_sha256'}
    if not isinstance(model,dict) or set(model) != expected or model.get('schema') != MODEL_SCHEMA or model.get('method_id') != METHOD_ID:
        raise ValueError('Unsupported frozen predictor schema or fields')
    _finite_json(model,'model')
    if not isinstance(model['model_sha256'],str) or model['model_sha256'] != _model_digest({k:v for k,v in model.items() if k!='model_sha256'}):
        raise ValueError('Frozen model SHA256 integrity check failed')
    mids=_identifiers(model['marker_ids'],'model.marker_ids'); names=model['covariate_names']
    if names: _identifiers(names,'model.covariate_names')
    elif names != []: raise ValueError('model.covariate_names must be an array')
    p,q=len(mids),len(names)
    if p>LIMITS['max_markers'] or q>12: raise ValueError('Frozen model dimensions exceed the local budget')
    if model['data_definition'] != _definition(model['data_definition'],mids): raise ValueError('Frozen data definition is not canonical')
    _numeric(model['marker_means'],'model.marker_means',(p,)); _numeric(model['covariate_means'],'model.covariate_means',(q,))
    upper = 1 if model['data_definition']['encoding'] == 'binary_carrier' else 2
    if any(not 0<=v<=upper for v in model['marker_means']): raise ValueError('Frozen genotype imputation means must remain on the declared encoding scale')
    if not isinstance(model['candidates'],list) or not 2<=len(model['candidates'])<=32: raise ValueError('Frozen candidates require 2–32 declared learners')
    ids=[]
    for c in model['candidates']:
        if not isinstance(c,dict) or set(c) != {'candidate_id','kind','intercept_at_training_means','marker_coefficients','covariate_coefficients','selected_marker_ids'}:
            raise ValueError('Frozen candidate fields do not match the coefficient schema')
        ids.append(_text(c['candidate_id'],'candidate_id',80))
        if not isinstance(c['kind'],str) or c['kind'] not in stacking.KINDS: raise ValueError('Unknown frozen learner kind')
        _number(c['intercept_at_training_means'],'intercept',-1e30,1e30)
        _numeric(c['marker_coefficients'],'marker coefficients',(p,)); _numeric(c['covariate_coefficients'],'covariate coefficients',(q,))
        selected = c['selected_marker_ids']
        if not isinstance(selected,list) or any(not isinstance(v,str) for v in selected) or len(selected) != len(set(selected)) or not set(selected)<=set(mids):
            raise ValueError('Frozen selected marker IDs must belong to the original panel')
    if len(ids) != len(set(ids)): raise ValueError('Frozen candidate identifiers repeat')
    w=_numeric(model['weights'],'weights',(len(ids),))
    if (w<0).any() or abs(float(w.sum())-1)>1e-10: raise ValueError('Frozen prediction weights must be on the simplex')
    cal=model['calibration']; keys={'unit','unit_n','rank','q','status','alpha','target_coverage','rank_rule','coverage_target'}
    if not isinstance(cal,dict): raise ValueError('Invalid frozen calibration record')
    mode=cal.get('coverage_mode','marginal')
    if mode == 'pac':
        keys |= {'coverage_mode','calibration_failure_probability','achieved_failure_bound','iid_calibration_units_confirmed'}
        if cal.get('iid_calibration_units_confirmed') is not True: raise ValueError('Frozen PAC calibration requires the declared iid-unit design')
    elif mode == 'marginal':
        # Existing v2 marginal artifacts remain valid and retain their checksums.
        if 'coverage_mode' in cal: keys.add('coverage_mode')
    else: raise ValueError('Unknown frozen coverage mode')
    if set(cal)!=keys: raise ValueError('Invalid frozen calibration record')
    m=_integer(cal['unit_n'],'calibration unit count',1,500); alpha=_number(cal['alpha'],'alpha',.001,.5)
    rank,bound=_calibration_rank(m,alpha,mode,cal.get('calibration_failure_probability'))
    if mode == 'pac' and (isinstance(cal['achieved_failure_bound'],bool) or cal['achieved_failure_bound'] != bound):
        raise ValueError('Frozen PAC failure bound is inconsistent with its rank and target')
    stored_rank=_integer(cal['rank'],'calibration rank',1,501)
    target=_number(cal['target_coverage'],'target coverage',.5,.999)
    if stored_rank!=rank or target!=1-alpha: raise ValueError('Frozen calibration rank or target is inconsistent')
    _text(cal['rank_rule'],'calibration rank rule',2000); _text(cal['coverage_target'],'calibration coverage target',2000)
    if model['split_mode'] not in ('material','group') or cal['unit']!=('whole_group_maximum' if model['split_mode']=='group' else 'independent_material'):
        raise ValueError('Calibration units do not match the frozen split design')
    if rank>m:
        if cal['status']!='unbounded' or cal['q'] is not None: raise ValueError('An unbounded conformal quantile cannot be replaced by a finite value')
    elif cal['status']!='finite' or isinstance(cal['q'],bool) or not isinstance(cal['q'],(float,int)) or not math.isfinite(cal['q']) or cal['q']<0:
        raise ValueError('A finite conformal quantile must be nonnegative')
    for key in ('seen_sample_hashes','seen_group_hashes'):
        values=model[key]
        if not isinstance(values,list) or len(values)>500 or any(not isinstance(v,str) or not re.fullmatch('[0-9a-f]{64}',v) for v in values) or len(values)!=len(set(values)):
            raise ValueError('Invalid frozen material/group ID hashes')
    if model['predictor_sha256'] != _predictor_digest(model): raise ValueError('Frozen predictor checksum is inconsistent')
    if not isinstance(model['training_receipt_sha256'],str) or not re.fullmatch('[0-9a-f]{64}',model['training_receipt_sha256']): raise ValueError('Invalid training receipt checksum')
    return model


def _prepare_prediction(model, payload):
    _verify_model(model)
    if not isinstance(payload,dict) or set(payload)-PREDICT_KEYS or payload.get('action','predict')!='predict':
        raise ValueError('Prediction accepts a frozen model and new material values, without outcomes or tuning settings')
    _finite_json(payload,'prediction payload')
    ids=_identifiers(payload.get('sample_ids'),'sample_ids'); mids=_identifiers(payload.get('marker_ids'),'marker_ids')
    n,p=len(ids),len(mids)
    if n>LIMITS['max_samples'] or p>LIMITS['max_markers'] or n*p>LIMITS['max_cells']: raise ValueError('New material matrix exceeds the local prediction budget')
    if set(mids)!=set(model['marker_ids']): raise ValueError('New material marker IDs must exactly match the frozen original panel; reorder is allowed, missing or extra columns are not')
    definition=_definition(payload.get('data_definition'),mids)
    if definition!=model['data_definition']: raise ValueError('New material trait, unit, genome build, encoding or effect-allele definition differs from the frozen model')
    if any(_sample_hash(sample) in set(model['seen_sample_hashes']) for sample in ids): raise ValueError('A supplied material ID already occurred in training, calibration or test data')
    X=_numeric(payload.get('genotype'),'genotype',(n,p),True)
    if np.any((X<0)|(X>2)): raise ValueError('New genotypes must count the declared effect allele on the 0–2 dosage scale')
    _check_encoding(X, definition)
    columns={mid:i for i,mid in enumerate(mids)}; X=X[:,[columns[mid] for mid in model['marker_ids']]]
    names=payload.get('covariate_names',[]); q=len(model['covariate_names'])
    if q:
        names=_identifiers(names,'covariate_names',q)
        if set(names)!=set(model['covariate_names']): raise ValueError('New covariate IDs must match the frozen adjustment design')
    elif names!=[]: raise ValueError('The frozen model has no observed covariate columns')
    C=_numeric(payload.get('covariates',[[] for _ in ids]),'covariates',(n,q))
    if np.any(np.abs(C)>1e12): raise ValueError('New covariate magnitude exceeds the supported scale')
    if q: C=C[:,[names.index(name) for name in model['covariate_names']]]
    groups=payload.get('groups')
    if model['split_mode']=='group' and groups is None: raise ValueError('Whole-group predictions require group labels for the new complete groups')
    if groups is not None:
        if not isinstance(groups,list) or len(groups)!=n: raise ValueError('groups must align with new materials')
        groups=[_text(v,'group') for v in groups]
        if any(_group_hash(g) in set(model['seen_group_hashes']) for g in groups): raise ValueError('A new group ID already occurred in fitting or calibration/evaluation; supply previously unseen complete groups')
    if 'provenance' in payload and not isinstance(payload['provenance'],dict): raise ValueError('provenance must be an object')
    return dict(model=model,ids=ids,X=X,C=C,groups=groups)


def _rows(model, ids, groups, predictions, observed=None):
    q=model['calibration']['q']; rows=[]
    for i,(sample,value) in enumerate(zip(ids,predictions)):
        lower=float(value-q) if q is not None else None; upper=float(value+q) if q is not None else None
        if q is not None and (not math.isfinite(lower) or not math.isfinite(upper)): raise ValueError('Finite interval endpoints exceed arithmetic')
        row={'sample_id':sample,'group':groups[i] if groups is not None else None,'prediction':float(value),
             'lower':lower,'upper':upper,'interval_status':model['calibration']['status']}
        if observed is not None:
            row.update(observed=float(observed[i]),covered=True if q is None else bool(abs(observed[i]-value)<=q))
        rows.append(row)
    return rows


def _evaluation(rows, cfg):
    q=cfg['q']; coverage=float(np.mean([row['covered'] for row in rows]))
    result={'material_n':len(rows),'material_coverage':coverage,'mean_width':2*q if q is not None else None,
            'width_status':'finite' if q is not None else 'unbounded','nominal_coverage':cfg['target_coverage']}
    if cfg['unit']=='whole_group_maximum':
        labels=sorted(set(row['group'] for row in rows))
        result['group_n']=len(labels)
        result['simultaneous_group_coverage']=float(np.mean([all(row['covered'] for row in rows if row['group']==g) for g in labels]))
        result['coverage_unit']='complete_test_group'
    else: result['coverage_unit']='independent_test_material'
    return result


def predict(model, payload, outdir=None):
    d=_prepare_prediction(model,payload); matrix,values=_predict_compiled(model,d['X'],d['C'])
    rows=_rows(model,d['ids'],d['groups'],values)
    for row,candidate_values in zip(rows,matrix): row['candidate_predictions']=dict(zip([c['candidate_id'] for c in model['candidates']],map(float,candidate_values)))
    result={'schema':SCHEMA,'method_id':METHOD_ID,'name':METHOD_NAME,'action':'predict','status':'complete',
        'rows':rows,'predictions':rows,'calibration':copy.deepcopy(model['calibration']),
        'model':copy.deepcopy(model),'summary':{'action':'predict','sample_n':len(rows),'marker_n':len(model['marker_ids']),'interval_status':model['calibration']['status']},
        'tables':{'predictions':rows},'provenance':copy.deepcopy(payload.get('provenance',{})),
        'receipt':{'input_sha256':_digest(payload),'model_sha256':model['model_sha256'],'predictor_sha256':model['predictor_sha256'],
                   'source_modified':False,'refitted':False,'columns_aligned_by_id':True,'seen_materials_rejected':True},
        'scope':_scope(model['split_mode'],model['calibration']),'formulas':FORMULAS,'references':REFERENCES,'files':[]}
    if outdir is not None: _save(result,payload,None,outdir)
    return _clean(result)


def _scope(split_mode, calibration=None):
    result = {'estimand':'Continuous phenotype prediction with separately calibrated prediction intervals; not a marginal marker effect or causal estimate',
            'coverage':'Finite-sample marginal over one future independent material under material exchangeability' if split_mode=='material' else 'Finite-sample simultaneous coverage of all records of one future complete group under whole-group exchangeability',
            'design':'Roles are fixed before fitting; calibration and future units must be exchangeable conditional on proper-training data and its independently fixed prediction rule',
            'model_checksum':'Model schema v2 SHA256 hashes typed finite binary64 values, normalizes signed zero and preserves JSON transport; it detects changes in model values, not authenticity, encryption or access control',
            'identity':'Hashed IDs reject declared previously seen labels; renamed or unrecorded related materials cannot be detected from labels alone',
            'application':'Prediction uses stored original-unit linear coefficients and training means, with exact input definitions and identifier alignment',
            'variant_features':'The fitted learner retains original variant columns and their representation weights. Training-only exact-alias diagnostics do not change candidate slots, ridge penalties, PCA or K; calibration does not establish invariance to recoding the marker panel.'}
    if calibration and calibration.get('coverage_mode') == 'pac':
        result.update(coverage=calibration['coverage_target'],
                      design='PAC calibration requires iid calibration and future units conditional on proper training. A unit is one material or one complete group including its size and sampling scheme. Within-group dependence is allowed; arbitrary between-group dependence or population drift is not covered.',
                      guarantee='The probability 1-delta is over independent calibration samples, not a posterior probability assigned to this particular artifact. The bound is not conditional on each genotype/covariate, not simultaneous over repeated future groups, and does not improve point predictions.')
    return result


def analyze(payload, config=None, outdir=None):
    if isinstance(payload,dict) and payload.get('action')=='predict':
        if config not in (None,{}): raise ValueError('A frozen predictor cannot be retuned during prediction')
        return predict(payload.get('model'),payload,outdir)
    original=copy.deepcopy(payload); d=_prepare(payload,config); cfg=d['config']
    X,y,C,ids,markers,groups=(d[key] for key in ('X','y','C','ids','markers','groups'))
    train=d['roles']['proper_training']; cal=d['roles']['calibration']; test=d['roles']['test']; candidate_ids=[v['id'] for v in cfg['candidates']]
    Z=np.empty((len(train),len(candidate_ids))); fits=[]; inner_rows=[]
    for i,val_local in enumerate(d['inner']):
        tr_local=np.setdiff1d(np.arange(len(train)),val_local); tr,val=train[tr_local],train[val_local]
        states,receipts=stacking._fit_candidates(X[tr],y[tr],C[tr],markers,[ids[j] for j in tr],cfg)
        predictions,details=stacking._predict_candidates(states,X[val],C[val],cfg); Z[val_local]=predictions
        for receipt in receipts:
            receipt.update(fit_id='proper_inner_'+str(i+1),held_out_sample_ids=[ids[j] for j in val]); fits.append(receipt)
        inner_rows.extend({'sample_id':ids[j],'inner_fold':i+1,'observed':float(y[j]),'candidate_predictions':dict(zip(candidate_ids,map(float,row)))} for j,row in zip(val,predictions))
    train_groups=[groups[j] for j in train] if groups is not None else None
    solution=stacking._weight_solution(Z,y[train],train_groups,cfg['objective'],cfg['optimizer_tolerance'],cfg['optimizer_max_iter'])
    states,receipts=stacking._fit_candidates(X[train],y[train],C[train],markers,[ids[j] for j in train],cfg)
    for receipt in receipts: receipt.update(fit_id='proper_training_refit'); fits.append(receipt)
    candidates,means,cmeans=_compile(states,cfg,markers,d['covariate_names'])
    model={'schema':MODEL_SCHEMA,'method_id':METHOD_ID,'marker_ids':list(markers),'covariate_names':d['covariate_names'],
           'data_definition':d['definition'],'marker_means':means,'covariate_means':cmeans,'candidates':candidates,
           'weights':solution['weights'],'split_mode':cfg['split_mode'],
           'seen_sample_hashes':sorted(_sample_hash(v) for v in ids),
           'seen_group_hashes':sorted(_group_hash(v) for v in set(groups)) if groups is not None else [],
           'training_receipt_sha256':_digest(fits)}
    model['predictor_sha256']=_predictor_digest(model)
    # Check the compiled representation against the original fitted API on all
    # supplied X values. No held-out outcomes are passed into either predictor.
    reference,_=stacking._predict_candidates(states,X,C,cfg); frozen,values=_predict_compiled(model,X,C)
    scale=max(1.,float(np.max(np.abs(reference))))
    error=float(np.max(np.abs(reference-frozen)))
    if error>1e-9*scale: raise ValueError('Frozen original-unit coefficients do not reproduce the fitted predictor within numerical precision')
    cal_rows=[{'sample_id':ids[j],'group':groups[j] if groups is not None else None,'observed':float(y[j]),
               'prediction':float(values[j]),'absolute_residual':float(abs(y[j]-values[j]))} for j in cal]
    calibration,scores=_calibrate(cal_rows,groups is not None,cfg['alpha'],cfg['coverage_mode'],cfg.get('calibration_failure_probability'))
    model['calibration']=calibration
    model['model_sha256']=_model_digest(model); _verify_model(model)
    test_groups=[groups[j] for j in test] if groups is not None else None
    rows=_rows(model,[ids[j] for j in test],test_groups,values[test],y[test])
    for row,candidate_values in zip(rows,frozen[test]): row['candidate_predictions']=dict(zip(candidate_ids,map(float,candidate_values)))
    weights=[{'candidate_id':candidate['id'],'kind':candidate['kind'],'weight':weight} for candidate,weight in zip(cfg['candidates'],solution['weights'])]
    evaluation=_evaluation(rows,calibration)
    tables={'test_predictions':rows,'calibration_materials':cal_rows,'calibration_scores':scores,'role_membership':d['membership'],'candidate_weights':weights}
    result={'schema':SCHEMA,'method_id':METHOD_ID,'name':METHOD_NAME,'action':'fit','status':'complete','config':cfg,
        'rows':rows,'predictions':rows,'calibration':calibration,'calibration_scores':scores,'calibration_materials':cal_rows,
        'metrics':_metrics(y[test],values[test]),'candidate_metrics':{key:_metrics(y[test],frozen[test,j]) for j,key in enumerate(candidate_ids)},
        'test_evaluation':evaluation,'weights':weights,'weight_fit':solution,'training_fits':fits,'inner_oof_predictions':inner_rows,
        'role_membership':d['membership'],'model':model,'tables':tables,
        'summary':{'action':'fit','sample_n':len(ids),'marker_n':len(markers),'training_n':len(train),'calibration_n':len(cal),'test_n':len(test),
                   'calibration_unit_n':calibration['unit_n'],'interval_status':calibration['status'],'test_rmse':_metrics(y[test],values[test])['rmse'],
                   'test_material_coverage':evaluation['material_coverage'],'mean_interval_width':evaluation['mean_width']},
        'scope':_scope(cfg['split_mode'],calibration),'provenance':copy.deepcopy(payload.get('provenance',{})),
        'receipt':{'input_sha256':_digest(original),'config_sha256':_digest(cfg),'source_modified':False,'model_sha256':model['model_sha256'],
            'predictor_sha256':model['predictor_sha256'],'roles_fixed_before_fitting':True,'calibration_used_for_fitting':False,'test_used_for_fitting_or_calibration':False,
            'training_context_n':len(fits),'candidate_prediction_n':d['candidate_prediction_n'],'estimated_decomposition_work':d['estimated_decomposition_work'],
            'frozen_prediction_max_abs_error':error,'frozen_prediction_scale':scale,'model_contains_training_records':False,
            'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'implementation_sha256_scope':'calibrated_prediction.py wrapper file only; full source and lock identity is implementation_fingerprint',
            'implementation_fingerprint':implementation_fingerprint(['calibrated_prediction.py'])},
        'references':REFERENCES,'formulas':FORMULAS,'files':[]}
    if len(fits)!=d['training_context_n']: raise ValueError('Actual fit count differs from preflight budget')
    if outdir is not None: _save(result,original,config,outdir)
    return _clean(result)


def _save(result,payload,config,outdir):
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    filenames=[name+'.tsv' for name in result['tables']]+['frozen_model.json','calibrated_prediction_replay.json','calibrated_prediction.json']
    if any((out/name).exists() for name in filenames): raise ValueError('Output files already exist; choose a new analysis directory')
    for name,rows in result['tables'].items(): _write(out/(name+'.tsv'),_clean(rows))
    result['files']=filenames
    (out/'frozen_model.json').write_text(json.dumps(result['model'],ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    (out/'calibrated_prediction_replay.json').write_text(json.dumps({'payload':payload,'config':config},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    (out/'calibrated_prediction.json').write_text(json.dumps(_clean(result),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')


def example():
    from platform_runtime import registered_example
    return json.loads((registered_example(METHOD_ID)).read_text(encoding='utf8'))['request']


def _native_entry():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--input',required=True); parser.add_argument('--outdir',required=True)
    from numeric_json import loads as load_scientific_json
    args=parser.parse_args(); document=load_scientific_json(Path(args.input).read_text(encoding='utf8')); request=document.get('request',document)
    result=analyze(request.get('payload',request),request.get('config') if 'payload' in request else None,args.outdir)
    print(json.dumps({'status':result['status'],'action':result['action'],'summary':result['summary']},ensure_ascii=False,allow_nan=False))

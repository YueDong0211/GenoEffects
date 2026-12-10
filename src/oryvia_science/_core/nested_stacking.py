"""Group-robust nested prediction stacking.

The supplied raw panel is refitted within every inner and outer training set.
Convex weights combine predictions, never marginal effects or association P
values. Group-risk objectives apply to the declared training groups; independent
outer group holdout assesses transfer to the supplied held-out groups.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize

import pipeline_validation as pipeline
from phenotype_validation import (_apply, _clean, _digest, _folds, _integer,
                                  _metrics, _predict, _transform_fit, _squared_quantity)
from gxe_mixed import _write
from prediction_design_contract import (training_variant_contract,
                                        selected_variant_contract,
                                        implementation_fingerprint)
import prediction_weight_diagnostics as weight_diagnostics

SCHEMA = 'oryvia.nested_stacking.v1'
METHOD_ID = 'nested_stacking'
METHOD_NAME = 'Group-robust nested stacking'
PAYLOAD_KEYS = set(pipeline.PAYLOAD_KEYS) | {'group_ids'}
LIMITS = {**pipeline.LIMITS, 'max_candidates': 32,
          'max_candidate_predictions': 1024, 'max_decomposition_work': 6000000000}
KINDS = ('baseline', 'ridge', 'glm_eb', 'mlm_eb')
CONFIG_KEYS = {'mode', 'objective', 'split_mode', 'outer_folds', 'inner_folds',
               'seed', 'n_pcs', 'panel_unselected_confirmed', 'candidates',
               'top_k_grid', 'lambda_grid', 'eb_grid_size', 'eb_max_iter',
               'eb_tolerance', 'optimizer_tolerance', 'optimizer_max_iter'}
REFERENCES = [
    {'id': 'BoydVandenberghe2004StackingCertificate',
     'title': 'Boyd S, Vandenberghe L (2004). Convex Optimization. Sections 3.1, 5.1 and 5.5.',
     'url': 'https://web.stanford.edu/~boyd/cvxbook/',
     'supports': 'Convex tangent lower bounds, nonnegative squared-risk lower bounds, and constrained optimality. The numerical relative-risk acceptance policy is an explicitly reported software tolerance, not a statistical or biological threshold.'},
    {'id': 'SuperLearner2007', 'title': 'van der Laan MJ, Polley EC, Hubbard AE (2007). Super Learner. Statistical Applications in Genetics and Molecular Biology 6:25.',
     'url': 'https://doi.org/10.2202/1544-6115.1309',
     'supports': 'Cross-validated prediction combination with a predeclared learner library. ORYVIA fits a squared-loss simplex combination inside an additional outer validation loop.'},
    {'id': 'Sagawa2020', 'title': 'Sagawa S, Koh PW, Hashimoto TB, Liang P (2020). Distributionally Robust Neural Networks for Group Shifts: On the Importance of Regularization for Worst-Case Generalization. ICLR.',
     'url': 'https://arxiv.org/abs/1911.08731',
     'supports': 'Worst declared group loss as a training objective. ORYVIA adapts this objective to a finite convex library of out-of-fold predictions; it does not reproduce the paper neural network algorithm or guarantee performance on unobserved groups.'},
    *copy.deepcopy(pipeline.REFERENCES), *copy.deepcopy(weight_diagnostics.REFERENCES),
]
FORMULAS = [{'id': 'stacking.oof',
  'latex': 'Z_{ik}^{T}=\\hat f_{k,T\\setminus V(i)}(x_i),\\quad i\\in '
           'T;\\qquad\\Delta_K=\\{w\\geq0:\\sum_kw_k=1\\}',
  'meaning': 'Within outer training set T, each inner held-out row is predicted by a candidate whose '
             'preprocessing, covariance, empirical prior and selected markers were fitted without that row '
             'or its whole declared group.',
  'symbols': {'T': 'indices of the current outer training materials',
              'V(i)': 'inner validation fold containing i; a complete declared group under group splitting',
              'i,k': 'material and candidate indices',
              'x_i': 'predictor vector aligned to the training feature definition',
              'f_hat': 'candidate fitting procedure, including every training transformation',
              'Z^T': '|T| by K inner out-of-fold prediction matrix; superscript T labels the training set, '
                     'not a matrix transpose',
              'Delta_K,w': 'K-dimensional probability simplex and nonnegative prediction-combination '
                           'weights'},
  'units': 'Z and predictions have phenotype units; w is dimensionless.',
  'assumptions': ['Library fixed before its outer evaluation; every inner fit excludes V(i).',
                  'Group boundaries are retained in both loops when group splitting is selected.'],
  'reference_urls': ['https://doi.org/10.2202/1544-6115.1309',
                     'https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/',
                     'https://doi.org/10.1111/ecog.02881']},
 {'id': 'stacking.pooled',
  'latex': '\\hat w_T=\\arg\\min_{w\\in\\Delta_K}\\frac{1}{|T|}\\sum_{i\\in T}(y_i-Z_i^Tw)^2',
  'meaning': 'The pooled objective weights each training observation equally. Weights combine prediction '
             'functions and are not posterior probabilities.',
  'symbols': {'y_i': 'observed outcome of training material i',
              'Z_i': 'K-vector of inner out-of-fold predictions for material i',
              'w': 'simplex weights; Z_i^T w is a dot product',
              'T': 'outer training set; |T| is its material count'},
  'units': 'Objective is mean squared phenotype error; weights dimensionless.',
  'assumptions': ['One inner held-out prediction per training material.',
                  'This objective targets the empirical material mixture, not equally weighted groups.'],
  'reference_urls': ['https://doi.org/10.2202/1544-6115.1309']},
 {'id': 'stacking.group_equal',
  'latex': 'L_g(w)=\\frac{1}{n_g}\\sum_{i\\in T_g}(y_i-Z_i^Tw)^2,\\qquad\\hat '
           'w_T=\\arg\\min_{w\\in\\Delta_K}\\frac{1}{|G_T|}\\sum_{g\\in G_T}L_g(w)',
  'meaning': 'An explicit equal-mixture target over the supplied training groups; observations receive '
             'weight 1/(number of groups × group size). This target differs from pooled population risk when '
             'group sizes differ.',
  'symbols': {'T_g,n_g': 'outer training rows in declared group g and their positive count',
              'G_T': 'nonempty group labels present in T',
              'L_g': 'group mean squared inner out-of-fold prediction error',
              'w,Z_i,y_i': 'simplex weights, candidate prediction vector and observed phenotype'},
  'units': 'Each L_g and its equal-group mean have squared phenotype units.',
  'assumptions': ['Every declared training group receives mass 1/|G_T|; row weight is 1/(|G_T| n_g).',
                  'Equal group weighting changes the evaluation population and does not create independent '
                  'records within groups.'],
  'reference_urls': ['https://arxiv.org/abs/1911.08731', 'https://doi.org/10.2202/1544-6115.1309']},
 {'id': 'stacking.minimax',
  'latex': '(\\hat w_T,\\hat t_T)=\\arg\\min_{w\\in\\Delta_K,t}t\\quad\\mathrm{subject\\ to}\\quad '
           'L_g(w)\\leq t\\ \\mathrm{for\\ all}\\ g\\in G_T',
  'meaning': 'A convex epigraph problem minimizes the largest observed training-group OOF mean squared '
             'error, with no user-selected group penalty coefficient.',
  'symbols': {'t': 'epigraph bound on all observed training-group losses',
              'w': 'simplex combination of the fixed K prediction columns',
              'G_T,L_g': 'declared training groups and their convex mean squared prediction losses'},
  'units': 't and group losses have squared phenotype units.',
  'assumptions': ['Feasible simplex and finite fixed prediction matrix make the epigraph objective convex.',
                  'The maximum is over observed training groups, not every possible future group.'],
  'reference_urls': ['https://arxiv.org/abs/1911.08731']},
 {'id': 'stacking.outer',
  'latex': '\\hat y_i=\\sum_k\\hat w_{T,k}\\hat f_{k,T}(x_i),\\quad i\\notin '
           'T;\\qquad\\mathrm{RMSE}=\\sqrt{N^{-1}\\sum_i(y_i-\\hat y_i)^2}',
  'meaning': 'All candidates are refitted on the complete outer training set. Its learned weights are then '
             'frozen for prediction of the untouched outer fold. Outer outcomes enter metrics only.',
  'symbols': {'T': 'outer training set for the fold containing i',
              'f_hat_{k,T}': 'candidate k refitted on all of T',
              'w_hat_{T,k}': 'combination weight learned without the outer fold',
              'N': 'number of retained outer held-out materials; each predicted once',
              'y_hat_i': 'frozen outer prediction of original phenotype'},
  'units': 'Predictions and RMSE retain original phenotype units.',
  'assumptions': ['Neither outer outcomes nor their fitted transformations enter training.',
                  'Outer errors may be dependent across overlapping training folds; no independent-fold '
                  'interval is implied.'],
  'reference_urls': ['https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/',
                     'https://doi.org/10.1111/ecog.02881',
                     'https://doi.org/10.2202/1544-6115.1309']},
 {'id': 'stacking.certificate',
  'latex': '0\\leq L_{\\max}(w)-L^*\\leq L_{\\max}(w)-\\sum_g\\alpha_gL_g(w)+w^Tq-\\min_kq_k,\\quad '
           'q=\\sum_g\\alpha_g\\nabla L_g(w),\\ \\alpha\\in\\Delta_G',
  'meaning': 'For convex squared group losses, a feasible dual mixture gives an upper bound on optimization '
             'error. A small linear program minimizes this certificate; its units are the internally '
             'normalized squared outcome scale.',
  'symbols': {'L_max(w)': 'maximum of the observed training-group quadratic losses',
              'L*': 'minimum achievable maximum over the same simplex and fixed prediction matrix',
              'alpha': 'feasible simplex mixture over G training-group losses',
              'q': 'K-vector, mixture of the group-loss gradients at w',
              'min_k q_k': 'minimum coordinate, the support-function term for the simplex'},
  'units': 'Bound is squared internally normalized outcome units; software records the normalization and '
           'original-unit losses separately.',
  'assumptions': ['Convex differentiable group losses and feasible w and alpha.',
                  'Certificate bounds optimization error for this fixed problem, not generalization error or '
                  'biological model error.'],
  'reference_urls': ['https://arxiv.org/abs/1911.08731', 'https://doi.org/10.2202/1544-6115.1309',
                     'https://web.stanford.edu/~boyd/cvxbook/']},
 {'id': 'stacking.numerical_risk',
  'latex': r'r(w)=(Zw-y)/s,\quad C(w)=\min\{C_{\rm tangent}(w),L(w)\},\quad C(w)\leq[\max(10^{-6},100\varepsilon_{\rm opt})+64\epsilon_{\rm mach}]L_{\rm ref}',
  'meaning': 'Direct residual losses avoid subtraction of large Gram quadratic terms. Convex tangent and nonnegative-risk bounds certify the unchanged simplex target relative to a checked feasible reference, so an unused poor candidate cannot hide optimization error.',
  'symbols': {'s': 'maximum absolute individual-candidate residual; 1 if every candidate is exact',
              'r(w)': 'residual vector from actual combined predictions, divided by s',
              'L(w)': 'pooled, equal-group or maximum-group squared risk in normalized units',
              'C_tangent(w)': 'convex tangent upper bound on suboptimality; for minimax uses a feasible dual group mixture',
              'L_ref': 'smallest normalized risk among equal candidate weights and all simplex vertices before pair-face initialization',
              'epsilon_opt': 'explicit optimizer_tolerance numerical setting',
              'epsilon_mach': 'binary64 machine epsilon; 64 times epsilon provides a risk-relative rounding allowance'},
  'units': 'Normalized squared outcome units; final original-unit MSE is independently recomputed from actual combined-prediction residuals.',
  'assumptions': ['Squared risk is nonnegative; tangent bound requires the same convex loss and feasible weights.',
                  'The 1e-6 and 100 factors are reported numerical acceptance settings, not biological effects, significance cutoffs or out-of-sample accuracy claims.',
                  'Unrepresentable loss or a failed certificate does not produce a complete solution; no candidate is removed to pass the check.'],
  'reference_urls': ['https://web.stanford.edu/~boyd/cvxbook/']},
 {'id': 'stacking.affine_refinement',
  'latex': r's_0=s\sqrt{L_{\rm ref}},\quad a_j=c_j/s_0,\quad w_j=w_j^{(0)}+v_j/a_j,\quad w_b=w_b^{(0)}-\sum_{j\ne b}v_j/a_j;\quad (Zw-y)/s_0=r_0+\sum_{j\ne b}[(Z_{\cdot j}-Z_{\cdot b})/c_j]v_j',
  'meaning': 'If the initial solution misses its unchanged certificate, an invertible affine coordinate change optimizes prediction contributions instead of poorly scaled raw weights. Simplex constraints are transformed exactly, then original prediction residuals and the original certificate are recomputed.',
  'symbols': {'w^(0)': 'current feasible weights before one recorded coordinate-refinement attempt',
              'b': 'index of a largest current weight, used only as a coordinate reference',
              's,L_ref': 'recorded common residual scale and positive feasible reference risk',
              's_0': 'reference root-mean-square risk scale, never a new statistical tuning parameter',
              'c_j': 'root mean square of Z_j-Z_b; use s_0 for an identically zero contrast',
              'a_j': 'positive dimensionless weight-to-contribution conversion factor',
              'v_j': 'dimensionless prediction-contribution correction for j distinct from b',
              'r_0': '(Z w^(0)-y)/s_0, evaluated from actual current predictions'},
  'units': 'w, a and v are dimensionless; s_0 and c have outcome units.',
  'assumptions': ['All conversion factors must be finite and positive; no candidate is removed.',
                  'Mapped weights must satisfy the original simplex and risk/epigraph constraints.',
                  'Refinement uses at most optimizer_max_iter SLSQP iterations with function-change tolerance min(optimizer_tolerance, machine epsilon); the independent acceptance threshold is unchanged.',
                  'Smooth risks can receive feasible column-scaled least-squares corrections on their current active face; every original candidate remains in the final certificate.'],
  'reference_urls': ['https://web.stanford.edu/~boyd/cvxbook/']},
 {'id': 'stacking.dual_scaling',
  'latex': r'A_{gk}=d_g^Tw-L_g(w)-d_{gk},\quad\min_{\alpha\in\Delta_G,\delta\geq0}\delta\quad\mathrm{s.t.}\quad \sum_g\alpha_gA_{gk}+L_{\max}(w)\leq\delta L_{\rm ref}\ \forall k',
  'meaning': 'The minimax dual calculation minimizes the tangent-gap bound in feasible-risk units. Each inequality is divided by a positive row-specific scale to retain numerically useful constraints when one unused candidate has enormous prediction magnitudes. The unscaled bound is recomputed from the feasible group mixture.',
  'symbols': {'d_g': 'gradient of the normalized group squared loss; a shared coordinate constant may be subtracted',
              'A_gk': 'group tangent coefficient for candidate k',
              'alpha': 'feasible group-simplex mixture',
              'delta': 'tangent-gap bound in units of the positive feasible reference risk',
              'row_scale_k': 'max(L_ref,L_max,max_g |A_gk|); strictly positive and divided into both sides',
              'L_ref': 'if zero, use positive L_max, or 1 when both are zero, only as an LP coordinate unit'},
  'units': 'A and group losses have normalized squared outcome units; delta is dimensionless.',
  'assumptions': ['Positive row scaling does not change the linear-program inequalities.',
                  'Any feasible alpha yields a valid exact-arithmetic upper bound; LP success alone does not constitute acceptance.',
                  'When the nonnegative-risk bound already passes, a feasible one-group mixture supplies a stored tangent bound without an unnecessary near-zero-risk LP.'],
  'reference_urls': ['https://web.stanford.edu/~boyd/cvxbook/']},
 *copy.deepcopy(weight_diagnostics.FORMULAS)]


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not 1e-10 <= value <= 1e10:
        raise ValueError(name + ' must be finite and in [1e-10,1e10]')
    return float(value)


def _library(raw, mode):
    if mode == 'manual':
        if 'candidates' not in raw or 'top_k_grid' in raw or 'lambda_grid' in raw:
            raise ValueError('manual mode requires explicit candidates, without tuning grids')
        candidates = copy.deepcopy(raw['candidates'])
    else:
        if 'candidates' in raw:
            raise ValueError('Explicit candidate libraries require manual mode')
        if mode == 'default' and ('top_k_grid' in raw or 'lambda_grid' in raw):
            raise ValueError('Candidate grids require data_driven mode')
        ks = raw.get('top_k_grid', [5, 20, 50]) if mode == 'data_driven' else [20]
        lambdas = raw.get('lambda_grid', [.01, .1, 1., 10.]) if mode == 'data_driven' else [1.]
        if not isinstance(ks, list) or not 1 <= len(ks) <= 8 or not isinstance(lambdas, list) or not 1 <= len(lambdas) <= 8:
            raise ValueError('Each declared candidate grid requires 1–8 values')
        ks = [_integer(k, 'top_k_grid', 1, LIMITS['max_markers']) for k in ks]
        lambdas = [_positive(v, 'lambda_grid') for v in lambdas]
        if len(set(ks)) != len(ks) or len(set(lambdas)) != len(lambdas):
            raise ValueError('Candidate grids must not repeat values')
        candidates = [{'id': 'baseline', 'kind': 'baseline'}]
        for lam in lambdas:
            candidates.append({'id': f'ridge_lambda_{lam:g}', 'kind': 'ridge', 'ridge_lambda': lam})
        for kind in ('glm_eb', 'mlm_eb'):
            for k in ks:
                for lam in lambdas:
                    candidates.append({'id': f'{kind}_k_{k}_lambda_{lam:g}', 'kind': kind,
                                       'top_k': k, 'ridge_lambda': lam})
    if not isinstance(candidates, list) or not 2 <= len(candidates) <= LIMITS['max_candidates']:
        raise ValueError('The complete candidate library requires 2–32 entries; no candidates are silently removed')
    ids = set(); signatures = set()
    for candidate in candidates:
        if not isinstance(candidate, dict) or candidate.get('kind') not in KINDS:
            raise ValueError('Candidate kind must be baseline, ridge, glm_eb or mlm_eb')
        kind = candidate['kind']; fields = {'id', 'kind'}
        if kind != 'baseline': fields.add('ridge_lambda')
        if kind.endswith('_eb'): fields.add('top_k')
        if set(candidate) != fields:
            raise ValueError('Every candidate must declare exactly its identifier, kind and required parameters')
        label = candidate['id']
        if not isinstance(label, str) or not label.strip() or len(label) > 80 or label in ids:
            raise ValueError('Candidate identifiers must be unique nonempty text up to 80 characters')
        ids.add(label)
        if kind != 'baseline': candidate['ridge_lambda'] = _positive(candidate['ridge_lambda'], 'ridge_lambda')
        if kind.endswith('_eb'): candidate['top_k'] = _integer(candidate['top_k'], 'top_k', 1, LIMITS['max_markers'])
        signature = (kind, candidate.get('top_k'), candidate.get('ridge_lambda'))
        if signature in signatures: raise ValueError('Duplicate candidate configurations are not independent learners')
        signatures.add(signature)
    return candidates


def _prepare(payload, config=None):
    if not isinstance(payload, dict): raise ValueError('payload must be an object')
    source = copy.deepcopy(payload)
    if config is not None and 'config' in source: raise ValueError('Supply config inside payload or separately, not both')
    raw = copy.deepcopy(source.pop('config', {}) if config is None else config)
    if not isinstance(raw, dict) or set(raw) - CONFIG_KEYS: raise ValueError('Unknown nested stacking settings')
    if 'group_ids' in source:
        if 'groups' in source: raise ValueError('Supply group_ids or groups, not both')
        source['groups'] = source.pop('group_ids')
    mode = raw.get('mode', 'default')
    if mode not in ('default', 'manual', 'data_driven'): raise ValueError('mode must be default, manual or data_driven')
    objective = raw.get('objective', 'pooled')
    if objective not in ('pooled', 'group_equal', 'minimax'): raise ValueError('objective must be pooled, group_equal or minimax')
    has_groups = source.get('groups') is not None
    split_mode = raw.get('split_mode', 'group' if has_groups else 'material')
    if split_mode not in ('group', 'material'): raise ValueError('split_mode must be material or group')
    if has_groups and split_mode != 'group':
        raise ValueError('Supplied group_ids require whole-group inner and outer holdout; material splitting would leak declared groups')
    if objective != 'pooled' and not has_groups: raise ValueError('Group-balanced and minimax objectives require explicit group_ids')
    if mode == 'manual' and not {'outer_folds', 'inner_folds'} <= set(raw):
        raise ValueError('manual mode requires explicit outer_folds and inner_folds')
    candidates = _library(raw, mode)
    # The established raw-input validator enforces source contracts before any fit.
    base_config = {k: raw[k] for k in ('seed', 'n_pcs', 'eb_grid_size', 'eb_max_iter', 'eb_tolerance', 'panel_unselected_confirmed') if k in raw}
    base_config.update(mode='manual', split_mode=split_mode, outer_folds=2, inner_folds=2,
                       top_k=1, ridge_lambda=1., association_model='GLM')
    base, ids, markers, X, y, C, groups, excluded = pipeline._validate(source, base_config)
    cfg = {k: base[k] for k in ('seed', 'n_pcs', 'eb_grid_size', 'eb_max_iter', 'eb_tolerance', 'panel_unselected_confirmed')}
    cfg.update(mode=mode, objective=objective, split_mode=split_mode, candidates=candidates)
    cfg['optimizer_tolerance'] = raw.get('optimizer_tolerance', 1e-12)
    tol = cfg['optimizer_tolerance']
    if isinstance(tol, bool) or not isinstance(tol, (int, float)) or not 1e-12 <= tol <= 1e-7:
        raise ValueError('optimizer_tolerance must be finite in [1e-12,1e-7]')
    cfg['optimizer_max_iter'] = _integer(raw.get('optimizer_max_iter', 2000), 'optimizer_max_iter', 50, 10000)
    requested_outer = _integer(raw.get('outer_folds', 5), 'outer_folds', 2, 10)
    requested_inner = _integer(raw.get('inner_folds', 3), 'inner_folds', 2, 10)
    group_n = len(set(groups)) if groups is not None else len(ids)
    if groups is not None and group_n < 3: raise ValueError('Nested whole-group holdout needs at least three distinct observed groups')
    outer_n = min(requested_outer, group_n) if 'outer_folds' not in raw and mode != 'manual' else requested_outer
    outer = _folds(len(ids), groups, split_mode, outer_n, cfg['seed'])
    plans = []
    families = set('plain' if c['kind'] in ('baseline', 'ridge') else c['kind'] for c in candidates)
    work = 0; fits = 0; predictions = 0
    for oi, test in enumerate(outer):
        train = np.setdiff1d(np.arange(len(ids)), test)
        train_groups = [groups[j] for j in train] if groups is not None else None
        remaining = len(set(train_groups)) if train_groups is not None else len(train)
        inner_n = min(requested_inner, remaining) if 'inner_folds' not in raw and mode != 'manual' else requested_inner
        if inner_n < 2: raise ValueError('An outer training fold has fewer than two independent groups for inner holdout')
        inner = _folds(len(train), train_groups, split_mode, inner_n, (cfg['seed'] + 1009 * (oi + 1)) % 2147483648)
        sizes = [len(train)] + [len(train)-len(v) for v in inner]
        for size in sizes:
            if size <= C.shape[1] + cfg['n_pcs'] + 3:
                raise ValueError('A training fold leaves insufficient information for the declared covariates and PCs; revise the explicit split')
            work += len(families) * size * len(markers) * min(size, len(markers)) * (2 if cfg['n_pcs'] else 1)
            work += size**3 * sum(f in ('glm_eb', 'mlm_eb') for f in families)
        fits += len(sizes) * len(families); predictions += len(sizes) * len(candidates)
        plans.append({'train': train, 'test': test, 'inner': inner})
    if fits > LIMITS['max_training_fits']:
        raise ValueError(f'{fits} training contexts exceed the 64-fit local budget; explicitly reduce folds or candidate families')
    if predictions > LIMITS['max_candidate_predictions']:
        raise ValueError(f'{predictions} split × candidate predictions exceed the 1024-fit local budget; explicitly reduce the candidate grid')
    if work > LIMITS['max_decomposition_work']:
        raise ValueError('Nested decomposition work exceeds the local budget; explicitly use a smaller predeclared raw panel or fewer folds')
    cfg.update(outer_folds=outer_n, inner_folds_by_outer=[len(p['inner']) for p in plans],
               requested_outer_folds=requested_outer, requested_inner_folds=requested_inner,
               fold_rule='Explicit fold counts are exact; absent default counts use min(5, whole-group count) outside and min(3, remaining whole-group count) inside. The rule never uses outcome values.',
               parameter_basis={'candidates': 'explicit user library' if mode == 'manual' else 'predeclared finite grid; inner OOF weights learn prediction risk' if mode == 'data_driven' else 'four fixed reference learners; lambda=1 on standardized inputs and top_k=20 are editable starting settings, not biological constants or asserted optimal values',
                                'objective': 'user-declared prediction-risk target; never selected from outer outcomes',
                                'optimizer': 'numerical accuracy and iteration settings, not biological parameters'})
    return dict(config=cfg, ids=ids, markers=markers, X=X, y=y, C=C, groups=groups,
                excluded=excluded, plans=plans, training_context_n=fits,
                candidate_prediction_n=predictions, estimated_decomposition_work=work)


def validate_input(payload, config=None):
    d = _prepare(payload, config)
    return {'status': 'READY', 'method_id': METHOD_ID, 'analysis_n': len(d['ids']),
            'sample_n': len(d['ids']), 'marker_n': len(d['markers']),
            'candidate_n': len(d['config']['candidates']), 'training_context_n': d['training_context_n'],
            'candidate_prediction_n': d['candidate_prediction_n'],
            'estimated_decomposition_work': d['estimated_decomposition_work'], 'config': d['config']}


def _weight_solution(predictions, outcome, groups, objective, tolerance=1e-12, max_iter=2000):
    """Convex simplex risk minimization, with an explicit optimality certificate."""
    Z = np.asarray(predictions, float); y = np.asarray(outcome, float)
    if Z.ndim != 2 or y.shape != (len(Z),) or len(Z) == 0 or Z.shape[1] < 2 or not np.isfinite(Z).all() or not np.isfinite(y).all():
        raise ValueError('Weight fitting requires finite, aligned inner out-of-fold predictions and outcomes')
    if objective not in ('pooled', 'group_equal', 'minimax'): raise ValueError('Unknown weight objective')
    if groups is not None and (len(groups) != len(y) or any(not isinstance(g, str) or not g.strip() for g in groups)):
        raise ValueError('Training group labels must align with weight-fitting rows')
    if objective != 'pooled' and groups is None: raise ValueError('The requested weight objective requires groups')
    E = Z-y[:, None]
    scale = float(np.max(np.abs(E)))
    if not math.isfinite(scale): raise ValueError('Weight-fitting residual scale exceeds finite arithmetic')
    if scale == 0: scale = 1.
    E = E/scale
    with np.errstate(over='ignore'):
        contrasts = Z-Z[:, :1]
    contrasts = contrasts/scale if np.isfinite(contrasts).all() else Z/scale-Z[:, :1]/scale
    labels = sorted(set(groups)) if groups is not None else ['all_training_observations']
    masks = [np.asarray([g == label for g in groups], bool) for label in labels] if groups is not None else [np.ones(len(y), bool)]
    k = Z.shape[1]
    row_mass = np.full(len(y), 1./len(y)) if objective == 'pooled' else np.sum(
        [mask.astype(float)/(len(masks)*int(mask.sum())) for mask in masks], axis=0)
    # Evaluate predictions before subtracting y. Forming w'Qw can lose the
    # entire residual loss when large, opposing columns cancel; E@w can also
    # lose a small outcome already rounded away while forming Z-y.
    def residual(w):
        return (Z@w-y)/scale
    def group_loss(w):
        r = residual(w)
        return np.asarray([np.mean(r[mask]**2) for mask in masks])
    def group_gradient(w):
        r = residual(w)
        return np.asarray([2*(contrasts[mask].T@r[mask])/int(mask.sum()) for mask in masks])
    def loss(w):
        return float(np.max(group_loss(w))) if objective == 'minimax' else float(row_mass@residual(w)**2)
    def smooth_gradient(w):
        return 2*contrasts.T@(row_mass*residual(w))
    points = [np.full(k, 1./k), *np.eye(k)]
    initial = min(points, key=loss); feasible_reference = loss(initial)
    # Every pair face is cheap (K <= 32) and provides a deterministic feasible
    # start when one disastrous column compresses all useful gradients. The
    # analytic line solution is exact for the two smooth quadratic targets.
    # For minimax, bisect the monotone subgradient of max_g quadratic_g(t),
    # including both endpoints; only O(G) work per line evaluation is needed.
    pair_checks = 0
    for left in range(k-1):
        for right in range(left+1, k):
            a = E[:, left]; d = E[:, right]-a
            if objective == 'minimax':
                aa = np.asarray([np.mean(d[mask]**2) for mask in masks])
                bb = np.asarray([2*np.mean(a[mask]*d[mask]) for mask in masks])
                cc = np.asarray([np.mean(a[mask]**2) for mask in masks])
                lo, hi = 0., 1.
                for _ in range(54):
                    t = (lo+hi)/2
                    values = (aa*t+bb)*t+cc
                    active = int(np.argmax(values))
                    if 2*aa[active]*t+bb[active] < 0: lo = t
                    else: hi = t
                t = (lo+hi)/2
            else:
                curvature = float(row_mass@(d*d))
                t = float(np.clip(-(row_mass@(a*d))/curvature, 0., 1.)) if curvature else 0.
            pair = np.zeros(k); pair[left] = 1-t; pair[right] = t
            points.append(pair); pair_checks += 1
    initial = min(points, key=loss); feasible_best = loss(initial)
    solver_tolerance = tolerance*max(feasible_reference, np.sqrt(np.finfo(float).eps)) if feasible_reference else tolerance
    equal = {'type': 'eq', 'fun': lambda v: np.sum(v[:k])-1.,
             'jac': lambda v: np.r_[np.ones(k), np.zeros(len(v)-k)]}
    attempts = []
    def retain_attempt(fit, start, label):
        parameters = np.asarray(fit.x, float)
        attempts.append({'start': label, 'initial_parameters': np.asarray(start).tolist(),
            'success': bool(fit.success), 'status': int(getattr(fit, 'status', -1)),
            'message': str(fit.message), 'iterations': int(getattr(fit, 'nit', 0)),
            'final_parameters': parameters.tolist() if np.isfinite(parameters).all() else None})
    def failure(message):
        error = ValueError(message); error.optimizer_attempts = attempts
        return error
    if objective == 'minimax':
        constraints = [equal, {'type': 'ineq',
            'fun': lambda v: v[-1]-group_loss(v[:k]),
            'jac': lambda v: np.column_stack([-group_gradient(v[:k]), np.ones(len(masks))])}]
        def solve(start):
            return optimize.minimize(lambda v: v[-1], start,
                jac=lambda v: np.r_[np.zeros(k), 1.], method='SLSQP',
                constraints=constraints, bounds=[(0., 1.)]*k+[(0., None)],
                options={'ftol': solver_tolerance, 'maxiter': max_iter})
        start = np.r_[initial, feasible_best]
        fit = solve(start); retain_attempt(fit, start, 'best_checked_feasible_point')
        if not fit.success or not np.isfinite(fit.x).all():
            # One deterministic interior epigraph restart of the same convex
            # problem. The unit slack is in normalized numerical loss space;
            # it changes neither the objective nor the acceptance certificate.
            uniform = np.full(k, 1./k)
            start = np.r_[uniform, loss(uniform)+1.]
            fit = solve(start); retain_attempt(fit, start, 'uniform_strict_epigraph')
    else:
        fit = optimize.minimize(loss, initial, jac=smooth_gradient,
            method='SLSQP', constraints=[equal], bounds=[(0., 1.)]*k,
            options={'ftol': solver_tolerance, 'maxiter': max_iter})
        retain_attempt(fit, initial, 'best_checked_feasible_point')
    if not fit.success or not np.isfinite(fit.x).all():
        raise failure('Simplex weight optimization did not converge: ' + str(fit.message))
    w = np.asarray(fit.x[:k]); constraint_error = max(abs(float(w.sum())-1.), float(max(0., -w.min(), w.max()-1.)))
    if constraint_error > 1e-8: raise failure('Weight optimization violates the simplex constraints')
    w = np.clip(w, 0., 1.); w /= w.sum()
    final_loss = loss(w)
    # Accuracy is relative to a checked useful feasible risk, never the worst
    # candidate's squared residual. The rounding allowance also scales with
    # this feasible risk; catastrophic cancellation cannot enlarge acceptance.
    relative_tolerance = max(1e-6, 100*tolerance)
    roundoff_floor = 64*np.finfo(float).eps*feasible_reference
    numerical_tolerance = relative_tolerance*feasible_reference+roundoff_floor
    if final_loss > feasible_best + numerical_tolerance:
        raise failure('Weight optimization is worse than a checked feasible candidate or equal-weight mixture')
    polish_iterations = 0
    if objective != 'minimax':
        # SLSQP's function-change stopping rule need not meet a relative-risk
        # optimality gap. Refine the same quadratic by exact pairwise mass
        # transfers; this changes neither the simplex nor any learner penalty.
        # The independent certificate below remains the acceptance condition.
        for _ in range(max_iter):
            gradient = smooth_gradient(w)
            if min(float(gradient@w-np.min(gradient)), final_loss) <= numerical_tolerance:
                break
            enter = int(np.argmin(gradient)); active = np.flatnonzero(w > 0.)
            leave = int(active[np.argmax(gradient[active])])
            if enter == leave: break
            direction = contrasts[:, enter]-contrasts[:, leave]
            curvature = float(row_mass@(direction*direction))
            step = min(float(w[leave]), float((gradient[leave]-gradient[enter])/(2*curvature))) if curvature else float(w[leave])
            if not math.isfinite(step) or step <= 0: break
            improved = w.copy(); improved[enter] += step; improved[leave] -= step
            candidate_loss = loss(improved)
            if candidate_loss > final_loss or np.array_equal(improved, w): break
            w = improved; final_loss = candidate_loss; polish_iterations += 1
    def certificate(weights):
        losses = group_loss(weights); gradients = group_gradient(weights)
        if objective != 'minimax':
            gradient = smooth_gradient(weights)
            return losses, float(weights@(gradient-np.min(gradient))), None, None
        # Directly minimize the gap, in useful-risk units. Scaling each
        # inequality preserves it but prevents one huge inactive candidate
        # from erasing all active-candidate constraints in the LP tolerance.
        largest = float(np.max(losses))
        if largest <= numerical_tolerance:
            # The nonnegative-risk bound already certifies this solution.
            # A feasible one-group mixture still supplies the stored tangent
            # bound without an ill-scaled LP at an almost exact fit.
            active_group = int(np.argmax(losses)); gradient = gradients[active_group]
            return losses, float(weights@(gradient-np.min(gradient))), {
                label: float(j == active_group) for j, label in enumerate(labels)}, 0.
        gap_scale = feasible_reference or largest or 1.
        tangent = (gradients@weights-losses)[:, None]-gradients
        row_scale = np.maximum(np.max(np.abs(tangent), axis=0), max(gap_scale, largest))
        dual = optimize.linprog(np.r_[np.zeros(len(masks)), 1.],
            A_ub=np.column_stack([tangent.T/row_scale[:, None], -gap_scale/row_scale]),
            b_ub=-largest/row_scale,
            A_eq=np.asarray([np.r_[np.ones(len(masks)), 0.]]), b_eq=[1.],
            bounds=[(0., None)]*(len(masks)+1), method='highs',
            options={'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
        if not dual.success or not np.isfinite(dual.x).all(): raise failure('Minimax optimality certificate could not be computed')
        alpha = np.asarray(dual.x[:-1])
        dual_residual = max(abs(float(alpha.sum())-1.), float(max(0., -alpha.min())))
        if dual_residual > 1e-8: raise failure('Minimax certificate violates the dual group simplex constraints')
        alpha = np.clip(alpha, 0., None); alpha /= alpha.sum()
        gradient = alpha@gradients
        gap = float(alpha@(largest-losses)+weights@(gradient-np.min(gradient)))
        return losses, gap, {label: float(a) for label, a in zip(labels, alpha)}, dual_residual

    pre_polish_constraint_error = constraint_error
    epigraph_bound = float(fit.x[-1]) if objective == 'minimax' else None
    if objective == 'minimax' and float(np.max(group_loss(w))-epigraph_bound) > numerical_tolerance:
        raise failure('Minimax epigraph constraints were not satisfied')
    losses, tangent_gap, dual_weights, dual_residual = certificate(w)
    # Nonnegative squared loss supplies a second exact lower bound L* >= 0.
    # This avoids rejecting an almost exact fit solely because the tangent
    # bound is loose near a highly curved, nearly zero-loss optimum.
    gap = min(tangent_gap, final_loss)
    coordinate_refinement = False
    active_face_steps = 0
    if math.isfinite(gap) and gap > numerical_tolerance and feasible_reference > 0:
        # A reversible affine reparameterization makes tiny weights on very
        # large prediction columns numerically visible. Optimize corrections
        # around the current feasible prediction, not cancelling large offsets.
        anchor = int(np.argmax(w)); free = np.asarray([j for j in range(k) if j != anchor])
        D = contrasts[:, free]-contrasts[:, [anchor]]
        maximum = np.max(np.abs(D), axis=0)
        column_norm = maximum*np.sqrt(np.mean((D/np.where(maximum == 0, 1., maximum))**2, axis=0))
        risk_scale = math.sqrt(feasible_reference)
        column_norm = np.where(column_norm == 0, risk_scale, column_norm)
        factors = column_norm/risk_scale; design = D/column_norm
        base_residual = residual(w)/risk_scale
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            inverse_factors = 1/factors
        if not np.isfinite(factors).all() or not np.isfinite(inverse_factors).all() or not np.isfinite(base_residual).all():
            raise failure('Affine weight refinement exceeds the arithmetic range')
        current = w.copy()
        def refined_residual(v): return base_residual+design@v[:k-1]
        def refined_groups(v):
            r = refined_residual(v)
            return np.asarray([np.mean(r[mask]**2) for mask in masks])
        def refined_gradients(v):
            r = refined_residual(v)
            return np.asarray([2*design[mask].T@r[mask]/int(mask.sum()) for mask in masks])
        def anchor_mass(v): return current[anchor]-np.sum(v[:k-1]/factors)
        affine_constraints = [{'type': 'ineq',
            'fun': lambda v: np.asarray([anchor_mass(v), 1-anchor_mass(v)]),
            'jac': lambda v: np.vstack([np.r_[-inverse_factors, np.zeros(len(v)-k+1)],
                                        np.r_[inverse_factors, np.zeros(len(v)-k+1)]])}]
        bounds = [(-factors[t]*current[j], factors[t]*(1-current[j])) for t, j in enumerate(free)]
        refinement_tolerance = min(tolerance, np.finfo(float).eps)
        if objective == 'minimax':
            affine_constraints.append({'type': 'ineq', 'fun': lambda v: v[-1]-refined_groups(v),
                'jac': lambda v: np.column_stack([-refined_gradients(v), np.ones(len(masks))])})
            start = np.r_[np.zeros(k-1), np.max(refined_groups(np.zeros(k-1)))]
            def refine_minimax(initial):
                return optimize.minimize(lambda v: v[-1], initial, jac=lambda v: np.r_[np.zeros(k-1), 1.],
                    constraints=affine_constraints, bounds=bounds+[(0., None)], method='SLSQP',
                    options={'ftol': refinement_tolerance, 'maxiter': max_iter})
            refinement = refine_minimax(start)
        else:
            start = np.zeros(k-1)
            refinement = optimize.minimize(lambda v: float(row_mass@refined_residual(v)**2), start,
                jac=lambda v: 2*design.T@(row_mass*refined_residual(v)),
                constraints=affine_constraints, bounds=bounds, method='SLSQP',
                options={'ftol': refinement_tolerance, 'maxiter': max_iter})
        retain_attempt(refinement, start, 'scaled_affine_certificate_refinement')
        attempts[-1].update(coordinate_system='Risk-scaled prediction-contribution corrections; final coordinate is epigraph only for minimax',
                            anchor_candidate_index=anchor, free_candidate_indices=free.tolist(), weight_factors=factors.tolist(),
                            function_change_tolerance=refinement_tolerance)
        if objective == 'minimax' and (not refinement.success or not np.isfinite(refinement.x).all()):
            # The affine problem is unchanged. Starting exactly on several
            # epigraph faces can cause SLSQP's line search to fail with a
            # different BLAS reduction order. Restart once with strict
            # epigraph slack in the already normalized risk units. Neither
            # ftol nor the independent original-risk certificate is relaxed.
            start = np.r_[np.zeros(k-1), np.max(refined_groups(np.zeros(k-1)))+1.]
            refinement = refine_minimax(start)
            retain_attempt(refinement, start, 'scaled_affine_certificate_refinement')
            attempts[-1].update(coordinate_system='Risk-scaled prediction-contribution corrections; final coordinate is epigraph only for minimax',
                anchor_candidate_index=anchor, free_candidate_indices=free.tolist(), weight_factors=factors.tolist(),
                function_change_tolerance=refinement_tolerance, restart='strict_epigraph_same_problem_and_certificate')
        if not refinement.success or not np.isfinite(refinement.x).all():
            raise failure('Affine weight optimization did not converge: '+str(refinement.message))
        updated = current.copy(); updated[free] += refinement.x[:k-1]/factors
        updated[anchor] = 1-float(np.sum(updated[free]))
        if max(abs(float(updated.sum())-1.), float(max(0., -updated.min(), updated.max()-1.))) > 1e-8:
            raise failure('Affine weight refinement violates the simplex constraints')
        updated = np.clip(updated, 0., 1.); updated /= updated.sum()
        updated_loss = loss(updated)
        if objective != 'minimax':
            # Solve residual corrections on the current nonnegative face via
            # column-scaled least squares (not normal equations). A boundary
            # hit shortens the feasible step; every original candidate remains
            # present, and the full-library certificate is checked afterwards.
            for _ in range(max_iter):
                gradient = smooth_gradient(updated)
                if min(float(updated@(gradient-np.min(gradient))), updated_loss) <= numerical_tolerance: break
                active = np.flatnonzero(updated > 0.)
                if len(active) < 2: break
                face_anchor = int(active[np.argmax(updated[active])])
                face_free = np.asarray([j for j in active if j != face_anchor])
                face_design = np.sqrt(row_mass)[:, None]*(contrasts[:, face_free]-contrasts[:, [face_anchor]])
                maxima = np.max(np.abs(face_design), axis=0)
                norms = maxima*np.sqrt(np.sum((face_design/np.where(maxima == 0, 1., maxima))**2, axis=0))
                norms = np.where(norms == 0, 1., norms)
                coefficients = np.linalg.lstsq(face_design/norms, -np.sqrt(row_mass)*residual(updated), rcond=None)[0]/norms
                delta = np.zeros(k); delta[face_free] = coefficients; delta[face_anchor] = -float(np.sum(coefficients))
                negative = delta < 0
                step = min(1., float(np.min(-updated[negative]/delta[negative]))) if np.any(negative) else 1.
                proposal = np.clip(updated+step*delta, 0., 1.); proposal /= proposal.sum()
                proposal_loss = loss(proposal)
                if np.array_equal(proposal, updated) or proposal_loss > updated_loss+roundoff_floor: break
                updated = proposal; updated_loss = proposal_loss; active_face_steps += 1
        if updated_loss > min(final_loss, feasible_best)+numerical_tolerance:
            raise failure('Affine refinement does not preserve the original prediction-risk target')
        w = updated; final_loss = updated_loss; fit = refinement; coordinate_refinement = True
        attempts[-1]['final_original_weights'] = w.tolist()
        if objective == 'minimax':
            epigraph_bound = float(refinement.x[-1])*feasible_reference
            if float(np.max(group_loss(w))-epigraph_bound) > numerical_tolerance:
                raise failure('Refined minimax certificate: epigraph constraints were not satisfied in original coordinates')
        losses, tangent_gap, dual_weights, dual_residual = certificate(w)
        gap = min(tangent_gap, final_loss)
    constraint_error = max(abs(float(w.sum())-1.), float(max(0., -w.min(), w.max()-1.)))
    if constraint_error > 1e-8: raise failure('Final weight refinement violates the simplex constraints')
    if not math.isfinite(gap) or gap < -numerical_tolerance or gap > numerical_tolerance:
        raise failure(f'Simplex optimum certificate exceeds numerical tolerance ({gap:.6g}); no complete result is reported')
    raw_residual = Z@w-y
    actual_scale = float(np.max(np.abs(raw_residual)))
    scaled_actual = raw_residual/actual_scale if actual_scale else raw_residual
    actual_group = np.asarray([np.mean(scaled_actual[mask]**2) for mask in masks])
    actual_objective = float(np.max(actual_group)) if objective == 'minimax' else float(row_mass@scaled_actual**2)
    physical_loss, loss_status = _squared_quantity(actual_objective, actual_scale or 1.)
    physical_group = {label: _squared_quantity(float(v), actual_scale or 1.) for label, v in zip(labels, actual_group)}
    if actual_scale and final_loss == 0:
        raise failure('Weight residual loss is below the normalized arithmetic range; no complete result is reported')
    return {'weights': w.tolist(), 'objective': objective, 'inner_objective': physical_loss,
            'squared_error_status': loss_status,
            'inner_group_mse': {label: value for label, (value, status) in physical_group.items()},
            'inner_group_mse_status': {label: status for label, (value, status) in physical_group.items()},
            'scaled_inner_group_mse': {label: float(v) for label, v in zip(labels, losses)},
            'weight_geometry': weight_diagnostics.weight_geometry(Z, w, groups, objective),
            'optimizer': {'algorithm': 'SLSQP convex simplex' if objective != 'minimax' else 'SLSQP convex epigraph; HiGHS linear-program dual certificate',
                          'success': True, 'iterations': int(fit.nit), 'message': str(fit.message),
                          'attempts': attempts, 'attempt_count': len(attempts),
                          'restart_policy': 'At most one uniform strictly feasible epigraph restart after a failed minimax solve; unchanged objective, tolerance and certificate',
                          'coordinate_refinement_policy': 'At most one risk-scaled affine solve after a missed certificate; mapped weights, original risk and original certificate are rechecked',
                          'loss_scale': scale, 'normalized_optimality_gap': max(0., gap),
                          'function_change_tolerance': solver_tolerance,
                          'normalized_tangent_gap': tangent_gap,
                          'certificate_bound': 'Minimum of the convex tangent gap and the nonnegative squared-loss bound',
                          'certificate_tolerance': numerical_tolerance, 'simplex_residual': constraint_error,
                          'pre_polish_simplex_residual': pre_polish_constraint_error,
                          'relative_certificate_tolerance': relative_tolerance,
                          'certificate_reference_loss': feasible_reference, 'certificate_roundoff_floor': roundoff_floor,
                          'certificate_basis': 'Relative to the best original vertex/equal-weight feasible risk; 64*machine_epsilon times that risk for arithmetic rounding',
                          'pair_face_initialization_checks': pair_checks,
                          'pair_face_polish_iterations': polish_iterations,
                          'affine_coordinate_refinement': coordinate_refinement,
                          'active_face_least_squares_steps': active_face_steps,
                          'pair_face_polish_policy': 'At most optimizer_max_iter exact pairwise mass transfers for a successful smooth-objective solve; unchanged objective and acceptance certificate',
                          'dual_simplex_residual': dual_residual,
                          'normalized_feasible_point_best': feasible_best, 'normalized_final_loss': final_loss,
                          'dual_group_weights': dual_weights}}


def _fit_candidates(X, y, C, markers, ids, cfg):
    states = {}; receipts = []
    feature_contract = training_variant_contract(X, markers, ids)
    families = list(dict.fromkeys('plain' if c['kind'] in ('baseline', 'ridge') else c['kind'] for c in cfg['candidates']))
    for family in families:
        if family == 'plain':
            fit = _transform_fit(X, C, markers, cfg['n_pcs'], None)
            states[family] = {'fit': fit, 'y': np.asarray(y)}
            receipt = {'family': family, 'training_sample_ids': list(ids),
                'training_input_sha256': _digest({'sample_ids': ids, 'X': X, 'y': y, 'C': C, 'marker_ids': markers}),
                'transformation': {'features': fit['feature_rows'], 'covariate_means': fit['covariate_means'],
                    'covariate_scales': fit['covariate_scales'], 'pc_loadings': fit['loadings'], 'pc_scales': fit['pc_scales']},
                'steps': ['training imputation and scale', 'training PCA if requested', 'unpenalized adjustment design', 'full-panel ridge or adjustment-only prediction']}
        else:
            local = {**cfg, 'association_model': 'GLM' if family == 'glm_eb' else 'MLM'}
            fit = pipeline.fit_training_pipeline(X, y, C, markers, ids, local)
            states[family] = fit; receipt = copy.deepcopy(fit['receipt']); receipt['family'] = family
        receipt['variant_feature_contract'] = copy.deepcopy(feature_contract)
        if family == 'plain':
            states[family]['variant_feature_contract'] = feature_contract
        else:
            states[family]['receipt']['variant_feature_contract'] = copy.deepcopy(feature_contract)
        receipts.append(receipt)
    return states, receipts


def _predict_candidates(states, X, C, cfg):
    predictions = []; details = []
    for candidate in cfg['candidates']:
        kind = candidate['kind']
        if kind in ('baseline', 'ridge'):
            state = states['plain']; fit = state['fit']
            if kind == 'baseline':
                _, design = _apply(fit, X, C); pred = design@(fit['pinv_D']@state['y'])
                detail = {'selected_marker_ids': [], 'prediction_type': 'training-fitted intercept, observed covariates and requested PCs'}
            else:
                _, pred, _, _ = _predict(fit, state['y'], X, C, candidate['ridge_lambda'])
                detail = {'selected_marker_ids': [row['marker_id'] for row in fit['feature_rows'] if row['selected']],
                          'ridge_lambda': candidate['ridge_lambda'], 'prediction_type': 'full eligible training panel joint ridge fixed-part prediction'}
        else:
            _, pred, detail = pipeline.predict_training_pipeline(states[kind], X, C, candidate['top_k'], candidate['ridge_lambda'])
            # Do not sum base coefficient vectors or relabel them as combined
            # marginal effects; the replay retains their complete fit inputs.
            detail = {key: value for key, value in detail.items() if key not in ('joint_coefficients_per_training_sd', 'adjustment_coefficients')}
        contract = (states['plain']['variant_feature_contract'] if kind in ('baseline', 'ridge')
                    else states[kind]['receipt']['variant_feature_contract'])
        detail['variant_feature_diagnostics'] = selected_variant_contract(contract, detail['selected_marker_ids'])
        if not np.isfinite(pred).all(): raise ValueError('A candidate returned nonfinite held-out predictions')
        predictions.append(pred); details.append({'candidate_id': candidate['id'], 'kind': kind, **detail})
    return np.column_stack(predictions), details


def example():
    document = pipeline.example()
    return {'method_id': METHOD_ID, 'synthetic': True, 'payload': document['payload'],
            'config': {'panel_unselected_confirmed': True, 'mode': 'default', 'objective': 'pooled'}}


def analyze(payload, config=None, outdir=None):
    original = copy.deepcopy(payload); d = _prepare(payload, config); cfg = d['config']
    X, y, C, ids, markers, groups = (d[k] for k in ('X', 'y', 'C', 'ids', 'markers', 'groups'))
    candidates = cfg['candidates']; candidate_ids = [c['id'] for c in candidates]
    rows = []; inner_rows = []; fits = []; memberships = []; fold_results = []; weight_rows = []; selected = []
    for oi, plan in enumerate(d['plans']):
        train, test = plan['train'], plan['test']; Z = np.empty((len(train), len(candidates)))
        seen = np.zeros(len(train), int)
        for ii, val_local in enumerate(plan['inner']):
            tr_local = np.setdiff1d(np.arange(len(train)), val_local); tr, val = train[tr_local], train[val_local]
            states, receipts = _fit_candidates(X[tr], y[tr], C[tr], markers, [ids[j] for j in tr], cfg)
            preds, details = _predict_candidates(states, X[val], C[val], cfg)
            Z[val_local] = preds; seen[val_local] += 1; label = f'outer_{oi+1}_inner_{ii+1}'
            for receipt in receipts:
                receipt.update(fit_id=label, outer_fold=oi+1, inner_fold=ii+1,
                               held_out_sample_ids=[ids[j] for j in val], candidate_models=[v for v in details if ('plain' if v['kind'] in ('baseline', 'ridge') else v['kind']) == receipt['family']])
                fits.append(receipt)
            for j in tr: memberships.append({'fit_id': label, 'sample_id': ids[j], 'group': groups[j] if groups else None, 'role': 'train'})
            for local, j, prediction in zip(val_local, val, preds):
                memberships.append({'fit_id': label, 'sample_id': ids[j], 'group': groups[j] if groups else None, 'role': 'inner_validation'})
                inner_rows.append({'outer_fold': oi+1, 'inner_fold': ii+1, 'sample_id': ids[j],
                    'group': groups[j] if groups else None, 'observed': float(y[j]),
                    'candidate_predictions': dict(zip(candidate_ids, map(float, prediction)))})
        if not np.all(seen == 1): raise ValueError('Every outer-training observation must have exactly one inner held-out prediction')
        train_groups = [groups[j] for j in train] if groups is not None else None
        solution = _weight_solution(Z, y[train], train_groups, cfg['objective'], cfg['optimizer_tolerance'], cfg['optimizer_max_iter'])
        w = np.asarray(solution['weights'])
        states, receipts = _fit_candidates(X[train], y[train], C[train], markers, [ids[j] for j in train], cfg)
        preds, details = _predict_candidates(states, X[test], C[test], cfg); combined = preds@w
        label = f'outer_{oi+1}_refit'
        for receipt in receipts:
            receipt.update(fit_id=label, outer_fold=oi+1, inner_fold=None,
                           held_out_sample_ids=[ids[j] for j in test], candidate_models=[v for v in details if ('plain' if v['kind'] in ('baseline', 'ridge') else v['kind']) == receipt['family']])
            fits.append(receipt)
        for j in train: memberships.append({'fit_id': label, 'sample_id': ids[j], 'group': groups[j] if groups else None, 'role': 'train'})
        for j, prediction, value in zip(test, preds, combined):
            memberships.append({'fit_id': label, 'sample_id': ids[j], 'group': groups[j] if groups else None, 'role': 'outer_test'})
            rows.append({'sample_id': ids[j], 'group': groups[j] if groups else None, 'outer_fold': oi+1,
                         'observed': float(y[j]), 'stacked_prediction': float(value),
                         'candidate_predictions': dict(zip(candidate_ids, map(float, prediction)))})
        for candidate, weight, detail in zip(candidates, w, details):
            weight_rows.append({'outer_fold': oi+1, 'candidate_id': candidate['id'], 'kind': candidate['kind'], 'weight': float(weight)})
            for marker in detail['selected_marker_ids']:
                selected.append({'outer_fold': oi+1, 'candidate_id': candidate['id'], 'marker_id': marker})
        fold_results.append({'outer_fold': oi+1, 'training_sample_ids': [ids[j] for j in train],
            'test_sample_ids': [ids[j] for j in test], 'train_n': len(train), 'test_n': len(test),
            'weights': dict(zip(candidate_ids, map(float, w))), 'weight_fit': solution,
            'weight_training_sha256': _digest({'sample_ids': [ids[j] for j in train], 'inner_oof_predictions': Z, 'outcome': y[train], 'groups': train_groups}),
            'outer_test_used_for_weight_fitting': False, 'refitted_candidates': details,
            'metrics': _metrics(y[test], combined),
            'candidate_metrics': {key: _metrics(y[test], preds[:, i]) for i, key in enumerate(candidate_ids)}})
    positions = {sample: i for i, sample in enumerate(ids)}; rows.sort(key=lambda row: positions[row['sample_id']])
    outcome = np.asarray([row['observed'] for row in rows]); prediction = np.asarray([row['stacked_prediction'] for row in rows])
    group_metrics = {}
    if groups is not None:
        for label in sorted(set(groups)):
            mask = np.asarray([g == label for g in groups]); group_metrics[label] = _metrics(outcome[mask], prediction[mask])
    weight_summary = []
    for candidate in candidates:
        values = [r['weight'] for r in weight_rows if r['candidate_id'] == candidate['id']]
        weight_summary.append({'candidate_id': candidate['id'], 'kind': candidate['kind'],
            'mean_outer_weight': float(np.mean(values)), 'minimum_outer_weight': min(values), 'maximum_outer_weight': max(values),
            'positive_weight_fold_n': sum(v > 1e-8 for v in values), 'outer_fold_n': len(values),
            'positive_weight_frequency': sum(v > 1e-8 for v in values)/len(values)})
    marker_counts = {}
    for row in selected:
        key = (row['candidate_id'], row['marker_id']); marker_counts[key] = marker_counts.get(key, 0)+1
    marker_frequencies = [{'candidate_id': candidate, 'marker_id': marker, 'outer_selection_n': count,
                          'outer_fold_n': len(d['plans']), 'frequency': count/len(d['plans'])}
                         for (candidate, marker), count in sorted(marker_counts.items())]
    result = {'schema': SCHEMA, 'method_id': METHOD_ID, 'name': METHOD_NAME, 'status': 'complete', 'config': cfg,
        'rows': rows, 'predictions': rows, 'metrics': _metrics(outcome, prediction),
        'candidate_metrics': {key: _metrics(outcome, np.asarray([r['candidate_predictions'][key] for r in rows])) for key in candidate_ids},
        'group_metrics': group_metrics, 'outer_folds': fold_results, 'weights': weight_rows,
        'candidate_weight_summary': weight_summary, 'marker_selection_frequency': marker_frequencies,
        'inner_oof_predictions': inner_rows, 'fold_membership': memberships, 'training_fits': fits,
        'excluded_samples': d['excluded'], 'provenance': copy.deepcopy(payload.get('provenance', {})),
        'scope': {'estimand': 'continuous phenotype prediction under the declared holdout and training-risk target',
            'combination': 'convex combination of predictions; weights are not posterior probabilities and no combined marginal effects or P values are constructed',
            'outer_evaluation': 'every retained sample is predicted once; outer outcomes enter evaluation only',
            'group_generalization': 'whole supplied groups are held out in both loops; minimax controls observed training-group OOF loss, not all possible unseen groups',
            'frequency': 'weight support uses numerical threshold 1e-8; marker frequency records outer-refit inclusion, not a significance or causal probability',
            'intervals': 'descriptive outer metrics; correlated folds are not treated as independent replicates for confidence intervals',
            'library': 'all predeclared candidates run; a failed fit or failed optimizer stops the analysis without silently dropping a learner',
            'variant_features': 'Original variant columns define candidate slots, ridge penalties and full-panel structure weights. Training-only exact-pattern diagnostics preserve source members but do not make this learner invariant to duplicated columns.',
            'causality': 'prediction performance does not establish causal effects or calibrate association P values',
            'final_model': 'outer-fold fitted models evaluate the learning procedure; they are not a separately trained deployment model'},
        'receipt': {'input_sha256': _digest(original), 'config_sha256': _digest(cfg), 'source_modified': False,
            'training_context_n': len(fits), 'candidate_prediction_n': d['candidate_prediction_n'],
            'estimated_decomposition_work': d['estimated_decomposition_work'], 'external_K_or_PC_used': False,
            'outer_outcome_tuning': False, 'original_marker_ids': markers,
            'every_material_predicted_once': len(rows) == len(ids) == len(set(r['sample_id'] for r in rows)),
            'covariate_provenance': copy.deepcopy(payload.get('covariate_provenance', [])),
            'implementation_fingerprint': implementation_fingerprint(['nested_stacking.py'])},
        'references': REFERENCES, 'formulas': FORMULAS, 'files': []}
    import multiobjective_loss
    result['outcome_unit'] = payload.get('outcome_unit', 'original phenotype unit')
    result['loss_evaluation'] = multiobjective_loss.from_validation(METHOD_ID, rows, result['outcome_unit'], memberships)
    if len(fits) != d['training_context_n']: raise ValueError('Actual training contexts differ from the declared work plan')
    if outdir is not None:
        out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
        tables = {'stacking_predictions.tsv': rows, 'stacking_weights.tsv': weight_rows,
                  'stacking_fold_membership.tsv': memberships, 'stacking_marker_frequency.tsv': marker_frequencies,
                  'stacking_excluded_samples.tsv': d['excluded']}
        tables['stacking_loss_objectives.tsv'] = result['loss_evaluation']['rows']
        tables['stacking_loss_groups.tsv'] = result['loss_evaluation']['group_losses']
        for name, records in tables.items(): _write(out/name, _clean(records))
        (out/'stacking_replay.json').write_text(json.dumps({'payload': original, 'config': config}, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        result['files'] = [*tables, 'stacking_replay.json', 'nested_stacking.json']
        (out/'nested_stacking.json').write_text(json.dumps(_clean(result), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    return _clean(result)


def _native_entry():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--input', required=True); parser.add_argument('--outdir', required=True)
    from numeric_json import loads as load_scientific_json
    args = parser.parse_args(); request = load_scientific_json(Path(args.input).read_text(encoding='utf8')); request = request.get('request', request)
    result = analyze(request.get('payload', request), request.get('config') if 'payload' in request else None, args.outdir)
    print(json.dumps({'status': result['status'], 'metrics': result['metrics']}, ensure_ascii=False))

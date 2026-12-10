"""Check the sampling-design condition behind a common mash error correlation.

This is an estimability/design check, not a test of Gaussianity, separability or
calibration. No phenotype is imputed, no association coefficient is refitted,
and no independent-trait fallback is silently substituted.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict

import numpy as np


class MashSamplingDesignError(ValueError):
    def __init__(self, message, audit):
        super().__init__(message)
        self.audit = audit


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def coefficient_weights(context, genotype):
    """Original-material linear GLS weights a, so beta_hat = a.T @ y.

    Missing subjects are represented by absence from the context's ordered
    sample IDs; embed with zeros before comparing two different cohorts.
    """
    x = np.asarray(genotype, dtype=float)
    qx = np.asarray(context['Q'], dtype=float) @ x
    information = float(x @ qx)
    if not np.isfinite(information) or information <= 0:
        raise ValueError('A finite positive GLS information is required')
    return qx / information


def sampling_design_audit(rows, contexts, traits, config=None):
    config = dict(config or {})
    policy = config.get('correlation_policy', 'shared_design')
    if policy not in ('shared_design', 'common_v_approximation'):
        raise ValueError('mash.correlation_policy must be shared_design or common_v_approximation')
    rationale = config.get('correlation_rationale', '')
    if not isinstance(rationale, str):
        raise ValueError('mash.correlation_rationale must be text')
    grouped = defaultdict(list)
    designs = []
    for row in rows:
        if row.get('status') != 'OK':
            continue
        reference = contexts.get(row['id'])
        if reference is None:
            raise ValueError('Native matrix mash needs each effect sampling-design context')
        context = reference['ctx']
        ids = list(reference['sample_ids'])
        design = np.ascontiguousarray(context['D'], dtype='<f8')
        record = {'id': row['id'], 'pattern': row['pattern'], 'trait': row['trait'],
                  'sample_n': len(ids), 'sample_ids_sha256': _digest(ids),
                  'fixed_design_sha256': hashlib.sha256(design.tobytes()).hexdigest(),
                  'null_h2': context['h2'], 'residual_df': context['df']}
        designs.append(record)
        grouped[row['pattern']].append(record)
    reasons = []
    paired = []
    for pattern, records in grouped.items():
        if len(records) < 2:
            continue
        paired.extend(records)
        if len({r['sample_ids_sha256'] for r in records}) > 1:
            reasons.append({'pattern': pattern, 'reason': 'different_observed_materials_across_traits'})
        if len({r['fixed_design_sha256'] for r in records}) > 1:
            reasons.append({'pattern': pattern, 'reason': 'different_fixed_designs_across_traits'})
    # A single separable row-covariance shape is the sufficient GLS condition.
    # The tolerance is a solver-scale comparison of a dimensionless fraction,
    # not a phenotype threshold or a test of biological equivalence.
    fractions = [0. if r['null_h2'] is None else float(r['null_h2']) for r in paired]
    if fractions and max(fractions) - min(fractions) > 1e-8:
        reasons.append({'pattern': None, 'reason': 'different_fitted_row_covariance_shapes',
                        'min_h2': min(fractions), 'max_h2': max(fractions)})
    compatible = not reasons
    supplied = None
    if config.get('effect_error_correlation') is not None:
        from mash_effect_covariance import validate_effect_error_correlation
        if policy=='common_v_approximation':
            raise ValueError('Supplied effect V cannot be combined with a common-V approximation policy')
        declaration=config['effect_error_correlation']
        supplied=validate_effect_error_correlation(declaration,declaration.get('pattern_ids',[]) if isinstance(declaration,dict) else [],traits)
        if not set(grouped)<=set(supplied['receipt']['pattern_ids']):
            raise ValueError('Supplied effect V does not cover all estimable patterns')
    result = {'schema': 'oryvia.mash_sampling_design.v1', 'policy': policy,
              'status': 'shared_design_condition_met' if compatible else 'explicit_common_v_approximation',
              'compatible_for_common_v': compatible, 'traits': list(traits),
              'effect_n': len(designs), 'jointly_observed_pattern_n': sum(len(r) >= 2 for r in grouped.values()),
              'designs': designs, 'incompatibilities': reasons,
              'covariance_shape_comparison_tolerance': 1e-8,
              'rationale': rationale.strip() or None,
              'weight_definition': 'a_jt = Q_jt x_j / (x_j.T Q_jt x_j); beta_hat_jt = a_jt.T y_t',
              'cross_trait_covariance': 'Cov(beta_hat_jt,beta_hat_ju) = a_jt.T Sigma_tu a_ju, with absent materials zero-embedded',
              'assumption': 'Common V additionally assumes a separable cross-trait Gaussian error model with a shared row covariance; compatibility does not establish this assumption.',
              'likelihood': 'Normal summary likelihood conditions on estimated SE and fitted V; finite residual_df is not propagated.',
              'posterior_replay': 'Agreement with native marginals checks the specified fitted model, not sampling calibration.'}
    if supplied is not None:
        result.update(policy='supplied_effect_v',status='supplied_effect_error_correlation',
            supplied_effect_error_correlation=supplied['receipt'],
            assumption='Supplied V_j explicitly describes each coefficient error vector in the raw beta coordinate. Design mismatches remain recorded; a common separable model is not asserted or estimated.',
            likelihood='Normal summary likelihood conditions on estimated SE and supplied per-effect V_j; finite residual df is not integrated.')
        return result
    if not compatible and (policy != 'common_v_approximation' or not rationale.strip()):
        result['status'] = 'incompatible_shared_design'
        raise MashSamplingDesignError('MASH_SHARED_ERROR_DESIGN: effects use different material sets or fitted row covariance shapes. '
                         'Use a common analysed cohort and shared covariance design, or single_trait_eb. '
                         'An explicitly justified approximation requires mash.correlation_policy=common_v_approximation '
                         'and mash.correlation_rationale. Native posterior replay alone does not validate this approximation. '
                         f'{len(reasons)} design incompatibilities. First examples: ' + json.dumps(reasons[:8], ensure_ascii=False), result)
    return result

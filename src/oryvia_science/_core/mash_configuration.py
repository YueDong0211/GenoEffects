"""Shared, side-effect-free configuration contract for the native mash bridge.

These settings control the existing R/Python implementation. Validation does
not learn thresholds, change the likelihood or replace sampling-design checks.
Defaults are the current mash_adapter.R/run_mash values, not new optimizers.
"""
from __future__ import annotations

import copy
from fractions import Fraction
from numbers import Integral

from numeric_json import finite_scalar

DEFAULTS = {
    'seed': 1, 'z_threshold': 2, 'learning_lfsr': .05, 'pc_max': 5,
    'em_max_iter': 30, 'em_tol': 1, 'timeout': 7200,
    'delta': 0, 'deltas': {}, 'credible_mass': .9,
    'practical_effect_confirmed': False,
    'correlation_policy': 'shared_design', 'correlation_rationale': '',
    'effect_error_correlation': None,
}
CONFIG_KEYS = frozenset(DEFAULTS)
R_INTEGER_MAX = 2**31 - 1


def validate_config(config=None):
    """Return normalized supplied values, preserving all absent defaults.

    Integer counts/seeds are exact: non-integral numbers cannot be silently
    truncated by R as.integer or Python int. Raw numeric strings remain in the
    owning request; this copy is the effective numerical configuration.
    """
    if config is None:
        return {}
    if not isinstance(config, dict):
        raise ValueError('mash must be a configuration object')
    if {'df', 'degrees_of_freedom'} & set(config):
        raise ValueError('Native bridge uses Gaussian fixed-SE likelihood; finite df conversion/integration is not implemented')
    if set(config) - CONFIG_KEYS:
        raise ValueError('Unknown mash configuration keys: ' + ', '.join(sorted(str(k) for k in set(config)-CONFIG_KEYS)))
    cfg = copy.deepcopy(config)

    def integer(key, low):
        raw = cfg[key]
        number = finite_scalar(raw, 'mash.' + key)
        if isinstance(raw, str):
            exact = Fraction(raw.strip())
        elif isinstance(raw, Integral):
            exact = int(raw)
        else:
            exact = number
        if int(exact) != exact or not low <= exact <= R_INTEGER_MAX:
            raise ValueError(f'mash.{key} must be an integer in {low}..{R_INTEGER_MAX}')
        cfg[key] = int(exact)

    # R accepts negative seeds as well; -2**31 is its NA_integer_ sentinel.
    for key, low in (('seed', -R_INTEGER_MAX), ('pc_max', 0), ('em_max_iter', 1), ('timeout', 1)):
        if key in cfg:
            integer(key, low)
    for key in ('z_threshold', 'em_tol'):
        if key in cfg:
            cfg[key] = finite_scalar(cfg[key], 'mash.' + key)
            if cfg[key] <= 0:
                raise ValueError('mash.' + key + ' must be positive')
    if 'learning_lfsr' in cfg:
        cfg['learning_lfsr'] = finite_scalar(cfg['learning_lfsr'], 'mash.learning_lfsr')
        if not 0 <= cfg['learning_lfsr'] <= 1:
            raise ValueError('mash.learning_lfsr must lie in [0,1]; it selects covariance-learning rows, not final discoveries')
    if 'credible_mass' in cfg:
        cfg['credible_mass'] = finite_scalar(cfg['credible_mass'], 'mash.credible_mass')
        if not .5 < cfg['credible_mass'] < 1:
            raise ValueError('mash.credible_mass must lie strictly between 0.5 and 1')
    if 'delta' in cfg:
        cfg['delta'] = finite_scalar(cfg['delta'], 'mash.delta')
        if cfg['delta'] < 0:
            raise ValueError('mash.delta must be nonnegative in effect units')
    if 'deltas' in cfg:
        if not isinstance(cfg['deltas'], dict) or any(not isinstance(t, str) or not t.strip() for t in cfg['deltas']):
            raise ValueError('mash.deltas must map explicit trait names to effect-unit thresholds')
        cfg['deltas'] = {t: finite_scalar(v, 'mash.deltas[' + t + ']') for t, v in cfg['deltas'].items()}
        if any(v < 0 for v in cfg['deltas'].values()):
            raise ValueError('mash.deltas values must be nonnegative in effect units')
    if 'practical_effect_confirmed' in cfg and type(cfg['practical_effect_confirmed']) is not bool:
        raise ValueError('mash.practical_effect_confirmed must be Boolean')
    if cfg.get('correlation_policy', 'shared_design') not in ('shared_design', 'common_v_approximation'):
        raise ValueError('mash.correlation_policy must be shared_design or common_v_approximation')
    if 'correlation_rationale' in cfg and not isinstance(cfg['correlation_rationale'], str):
        raise ValueError('mash.correlation_rationale must be text')
    supplied = cfg.get('effect_error_correlation')
    if supplied is not None and not isinstance(supplied, dict):
        raise ValueError('mash.effect_error_correlation must be its explicit tensor/declaration object or null')
    if supplied is not None and cfg.get('correlation_policy') == 'common_v_approximation':
        raise ValueError('Supplied effect V cannot be combined with common_v_approximation')
    return cfg

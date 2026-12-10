"""Run selected downstream comparisons on an immutable association snapshot."""
from __future__ import annotations
import copy
import math

METHODS = {'posterior_resolution', 'response_geometry', 'sign_state_agreement'}


def configuration(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {'modules', 'alpha', 'top_k', 'traits', 'commensurate_scale_confirmed', 'subspace_centering'}:
        raise ValueError('Unknown supplementary analysis configuration')
    cfg = copy.deepcopy(value)
    modules = cfg.get('modules', [])
    if not isinstance(modules, list) or any(not isinstance(m, str) or m not in METHODS for m in modules) or len(set(modules)) != len(modules):
        raise ValueError('Choose unique registered supplementary methods')
    if not modules:
        return None
    alpha, top = cfg.get('alpha', .05), cfg.get('top_k', 10)
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError('Supplementary alpha must lie between zero and one')
    if isinstance(top, bool) or not isinstance(top, int) or not 1 <= top <= 10000:
        raise ValueError('Supplementary top_k must be an integer from 1 to 10000')
    traits = cfg.get('traits', [])
    if not isinstance(traits, list) or any(not isinstance(t, str) or not t for t in traits) or len(set(traits)) != len(traits):
        raise ValueError('Choose unique supplementary trait names')
    scale = cfg.get('commensurate_scale_confirmed', False)
    if not isinstance(scale, bool) or cfg.get('subspace_centering', 'none') not in ('none', 'row'):
        raise ValueError('Invalid supplementary scale or centering declaration')
    if 'response_geometry' in modules and not scale:
        raise ValueError('Response geometry requires explicit comparable-scale confirmation')
    return {**cfg, 'modules': modules, 'alpha': float(alpha), 'top_k': top,
            'traits': traits, 'commensurate_scale_confirmed': scale,
            'subspace_centering': cfg.get('subspace_centering', 'none')}


def calculate(result, config, outdir):
    from crossdisciplinary_lab import run_crossdisciplinary, export_crossdisciplinary
    cfg = configuration(config)
    if cfg is None:
        return None
    # Retain the exact marginal mixtures, units, estimands and eligibility flags.
    # Never reconstruct a posterior from a point estimate or a significance test.
    snapshot = copy.deepcopy(result)
    output = run_crossdisciplinary(snapshot, cfg, {'source_stage': 'association_with_saved_posterior'})
    export_crossdisciplinary(output, outdir, source_result=snapshot)
    statuses = output['receipt']['module_statuses']
    return {'schema': 'oryvia.workflow_supplement.v1',
            'status': 'complete' if all(s in ('complete', 'ok') for s in statuses.values()) else 'partial',
            'config': cfg, 'module_statuses': statuses, 'output': output,
            'source_result_sha256': output['receipt']['source_result_sha256'],
            'association_refit': False, 'directory': 'supplementary'}

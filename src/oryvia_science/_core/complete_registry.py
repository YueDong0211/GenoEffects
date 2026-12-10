"""One registry for the extended analyses shared by API, CLI and source joins."""
from __future__ import annotations
import importlib
from pathlib import Path

METHOD_MODULES = {
    'gxe_mixed': 'gxe_mixed',
    'generalized_kinship': 'generalized_kinship',
    'variant_set': 'variant_set',
    'pipeline_validation': 'pipeline_validation',
    'nested_stacking': 'nested_stacking',
    'bayesian_horseshoe': 'bayesian_horseshoe',
    'sparse_calibration': 'sparse_calibration',
    'multitrait_set': 'multitrait_set',
    'regulatory_network': 'regulatory_network',
    'carrier_comparison': 'carrier_comparison',
    'robust_loss': 'robust_loss',
    'distribution_shift': 'distribution_shift',
    'diffusion_validation': 'diffusion_validation',
    'cohort_meta': 'cohort_meta',
    'honest_association': 'honest_association',
    'calibrated_prediction': 'calibrated_prediction',
    'multiobjective_loss': 'multiobjective_loss',
    'coalescent_laplace': 'coalescent_laplace',
    'fixed_graph_risk': 'fixed_graph_risk',
    'regional_colocalization': 'regional_colocalization',
    'hypothesis_family': 'hypothesis_family',
    'inference_diagnostics': 'inference_diagnostics',
    'causal_identification': 'causal_identification',
    'observation_likelihood': 'observation_likelihood',
}

# These methods require external summaries, held-out predictions, a declared
# graph, or explicit observation/causal models. A generic genotype matrix cannot
# fabricate their inputs. Keep the set explicit so new adapters need a review.
EXPLICIT_INPUT_METHODS = frozenset({
    'diffusion_validation', 'cohort_meta', 'multiobjective_loss',
    'coalescent_laplace', 'fixed_graph_risk', 'regional_colocalization',
    'hypothesis_family', 'inference_diagnostics', 'causal_identification',
    'observation_likelihood',
})


def modules():
    root = Path(__file__).resolve().parent
    return {key: importlib.import_module(value) for key, value in METHOD_MODULES.items()
            if (root / (value + '.so')).is_file()}


def registered_example(method):
    import copy, json
    from platform_runtime import registered_example
    path = registered_example(method)
    try: envelope = json.loads(path.read_text(encoding='utf8'))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError('Registered analysis example is missing or unreadable: ' + method) from exc
    request = envelope.get('request') if isinstance(envelope, dict) else None
    if not isinstance(request, dict) or envelope.get('module') != 'method_library' or request.get('method_id') != method or request.get('synthetic') is not True or set(request) != {'method_id', 'synthetic', 'payload', 'config'}:
        raise ValueError('Invalid registered analysis example envelope: ' + method)
    return copy.deepcopy(request)

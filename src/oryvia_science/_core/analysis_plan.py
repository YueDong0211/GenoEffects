"""Run any selected registered analyses without requiring an ash/mash fit.

Each stage declares its own scientific input. A dependency controls execution;
it never implicitly substitutes effect estimates for individual observations.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path


def resolve_request(payload, base):
    """Freeze referenced method requests into the plan before worker execution."""
    from effect_pipeline import configuration
    if set(payload) - {'module', 'name', 'synthetic', 'plan', 'stage_requests', 'study_context', 'schema'}:
        raise ValueError('Unknown analysis_plan request fields')
    if 'schema' in payload and payload['schema'] != 'oryvia.research_task.v1':
        raise ValueError('Unsupported analysis_plan request schema')
    from pipeline_preflight import study_context, normalize_method_request
    study_context(payload.get('study_context'))
    if 'synthetic' in payload and not isinstance(payload['synthetic'], bool):
        raise ValueError('synthetic must be a Boolean declaration')
    plan = copy.deepcopy(payload.get('plan', {'profile': 'custom', 'modules': []}))
    if not isinstance(plan, dict):
        raise ValueError('analysis_plan requires a plan object')
    requests = payload.get('stage_requests', [])
    if not isinstance(requests, list):
        raise ValueError('stage_requests must be a list')
    manifest = []
    for item in requests:
        if not isinstance(item, dict) or set(item) - {'id', 'request_file', 'depends_on'} or not isinstance(item.get('request_file'), str):
            raise ValueError('File stages require id, request_file and optional depends_on')
        path = Path(item['request_file']).expanduser()
        path = path if path.is_absolute() else Path(base)/path
        raw = path.read_bytes()
        from numeric_json import loads as load_scientific_json
        request = load_scientific_json(raw.decode('utf-8-sig'))
        if not isinstance(request, dict) or request.get('module') != 'method_library' or not isinstance(request.get('request'), dict):
            raise ValueError('A stage request file must contain a standard method_library request')
        if set(request) - {'module', 'name', 'synthetic', 'study_context', 'request', 'schema'}:
            raise ValueError('Unknown fields in a stage method_library request')
        if 'schema' in request and request['schema'] != 'oryvia.research_task.v1':
            raise ValueError('Unsupported stage request schema')
        stage_context = study_context(request.get('study_context'))
        if 'synthetic' in request and not isinstance(request['synthetic'], bool):
            raise ValueError('Stage top-level synthetic must be a Boolean declaration')
        body = normalize_method_request(request)
        if set(body) - {'method_id', 'payload', 'config', 'synthetic'}:
            raise ValueError('Use portable supplied inputs in an analysis plan')
        plan.setdefault('extensions', []).append({'id': item.get('id'), 'method_id': body.get('method_id'),
            'source': 'supplied', 'payload': body.get('payload', {}), 'config': body.get('config', {}),
            'depends_on': item.get('depends_on', []),
            **({'synthetic': body['synthetic']} if 'synthetic' in body else {})})
        import hashlib
        manifest.append({'stage_id': item.get('id'), 'request_file': str(path.resolve()),
                         'sha256': hashlib.sha256(raw).hexdigest(), 'synthetic': body.get('synthetic', False),
                         'study_context': stage_context,
                         'study_context_declared': 'study_context' in request})
    cfg = configuration(plan)
    if cfg is None or cfg['modules'] or any(s['source'] != 'supplied' for s in cfg['extensions']):
        raise ValueError('A standalone analysis plan uses supplied stages; a core effect_pipeline provides aligned data and fitted posteriors')
    if not cfg['extensions']:
        raise ValueError('Select at least one analysis stage')
    return cfg, manifest


def run(dest, payload, base):
    from effect_pipeline import calculate
    from workstation_extensions import json_save
    from pipeline_preflight import study_context
    cfg, manifest = resolve_request(payload, base)
    json_save(Path(dest)/'request.json', payload)
    json_save(Path(dest)/'stage_input_manifest.json', manifest)
    output = calculate({}, {}, cfg, Path(dest)/'analysis_plan')
    # A supplied-only plan has no fitted primary analysis to retain when every
    # requested branch fails. Diagnostic files alone are not scientific partial
    # results. Preserve genuinely partial stage outputs and mixed-success plans.
    if output['stages'] and all(stage['status'] in {'failed', 'blocked'}
                                for stage in output['stages']):
        output.update(status='failed', reason_code='all_requested_stages_failed_or_blocked')
        json_save(Path(dest)/'analysis_plan'/'receipt.json',
                  {key: value for key, value in output.items() if key != 'outputs'})
    return {'module': 'analysis_plan', 'name': payload.get('name', 'Analysis plan'),
            'study_context': study_context(payload.get('study_context')),
            'execution_status': output['status'], 'analysis_plan': output,
            'synthetic': payload.get('synthetic') is True,
            'input_origin_scope': 'The top-level flag is a declaration, not empirical validation. Each stage records its own input origin; mixed plans retain distinct stage declarations.',
            'scope': 'Named analyses of explicitly supplied scientific inputs; no common dataset or mandatory primary association fit.'}

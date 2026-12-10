"""Read-only portable request checks, distinct from scientific validation.

The checker deliberately does not fit models, impute values, convert coordinates,
or assert identifiability. Execution remains responsible for numerical checks.
"""
from __future__ import annotations

import copy
import base64
import binascii
import hashlib
from pathlib import Path

from input_options import INPUT_OPTION_KEYS, input_options  # re-exported; defined in the input layer
CORE_FILE_KEYS = frozenset({'role', 'path', 'text', 'base64', 'data_base64',
    'name', 'filename', 'sheet'})




def study_context(value=None):
    """Normalise explicit study declarations without inferring biological facts."""
    value = {} if value is None else value
    if not isinstance(value, dict) or set(value) - {'design', 'genome_scope', 'reference_assembly', 'notes'}:
        raise ValueError('study_context accepts design, genome_scope, reference_assembly and notes')
    design = value.get('design', 'natural_population')
    if design not in ('natural_population', 'dna_pool', 'bsa', 'other'):
        raise ValueError('Choose an explicit natural_population, dna_pool, bsa or other study design')
    pooled = design in ('dna_pool', 'bsa')
    scope = value.get('genome_scope', 'pooled_genome' if pooled else 'individual_genome')
    if scope not in ('individual_genome', 'pooled_genome', 'unspecified'):
        raise ValueError('Unknown genome_scope')
    if pooled != (scope == 'pooled_genome') and design != 'other':
        raise ValueError('DNA pooling/BSA and individual-genome designs require consistent genome_scope')
    assembly = value.get('reference_assembly')
    if assembly is not None and (not isinstance(assembly, str) or not assembly.strip() or len(assembly) > 240):
        raise ValueError('reference_assembly must be an explicit assembly/version identifier or null')
    notes = value.get('notes', '')
    if not isinstance(notes, str) or len(notes) > 2000:
        raise ValueError('Study notes must be text of at most 2000 characters')
    return {'design': design, 'genome_scope': scope,
            'reference_assembly': assembly.strip() if assembly else None,
            'notes': notes, 'declaration_only': True,
            'pooling_selected': pooled or scope == 'pooled_genome',
            'reference_verified': False}


def _file_record(item, base, fingerprint=True):
    if not isinstance(item, dict):
        raise ValueError('Each input file must be an object')
    if 'upload_id' in item:
        raise ValueError('Portable CLI inputs use local files or embedded contents, not web upload IDs (upload_id)')
    # Different existing readers support embedded text or base64, but none
    # should silently prefer one of several conflicting input contents.
    supplied = [key for key in ('path', 'text', 'base64', 'data_base64') if key in item]
    if len(supplied) != 1:
        raise ValueError('Each file requires exactly one path, text or base64 source')
    key = supplied[0]
    if not isinstance(item[key], str) or (key == 'path' and not item[key].strip()):
        raise ValueError('Input file contents/path must be text')
    record = {'role': item.get('role'), 'source_kind': key}
    if key == 'path':
        path = Path(item[key]).expanduser()
        path = (path if path.is_absolute() else base/path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        record.update(path=str(path), bytes=path.stat().st_size)
        if fingerprint:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
                    digest.update(block)
            record['sha256'] = digest.hexdigest()
    else:
        if key in ('base64', 'data_base64'):
            try:
                data = base64.b64decode(item[key], validate=True)
            except (ValueError, binascii.Error) as exc:
                raise ValueError('Input file contains invalid base64') from exc
        else:
            data = item[key].encode('utf8')
        record.update(bytes=len(data))
        if fingerprint:
            record['sha256'] = hashlib.sha256(data).hexdigest()
    record['fingerprint_scope'] = 'decoded_file_bytes' if fingerprint else 'not_requested'
    return record


def normalize_method_request(payload):
    """Preserve a portable method's explicit origin across both request levels.

    A stage file is itself a complete research request, so its top-level origin
    belongs to that method. A containing multi-stage plan's flag is deliberately
    not inherited by its independently supplied stages.
    """
    if not isinstance(payload, dict) or not isinstance(payload.get('request'), dict):
        raise ValueError('method_library requires a request object')
    request = copy.deepcopy(payload['request'])
    for scope, value in (('Top-level', payload), ('Method', request)):
        if 'synthetic' in value and not isinstance(value['synthetic'], bool):
            raise ValueError(scope + ' synthetic must be a Boolean declaration')
    if ('synthetic' in payload and 'synthetic' in request
            and payload['synthetic'] != request['synthetic']):
        raise ValueError('Conflicting top-level and method synthetic declarations')
    if 'synthetic' in payload:
        request['synthetic'] = payload['synthetic']
    return request


def _method(request, *, workstation_methods=False):
    from method_library_service import validate_request
    if not isinstance(request, dict):
        raise ValueError('method_library requires a request object')
    if any(key in request for key in ('dataset_id', 'run_id', 'matrix_run_id')):
        raise ValueError('Export the inputs for this workstation run or dataset. Supply the selected '
                         "method's inputs in request.payload and settings in request.config. Run "
                         'genoeffects example --profile full --directory study and see study/robust_loss.json '
                         'for a complete method_library request.')
    checks = 'registered input keys, configuration keys and request size/shape limits'
    if workstation_methods:
        import workstation_signal_methods as workstation
        if isinstance(request.get('method_id'), str) and request['method_id'] in workstation.methods():
            workstation.prepare(request)
            checks = 'registered workstation method, input and configuration objects, request size; scientific checks run during execution'
        else:
            validate_request(request)
    else:
        validate_request(request)
    return {'method_id': request['method_id'], 'source': 'supplied',
            'input_origin': 'declared_synthetic' if request.get('synthetic') is True else 'not_declared',
            'checks': checks}


def validate_request(payload, base, *, fingerprint_files=True, validate_stage_inputs=True, workstation_methods=False):
    """Return a read-only structural receipt; never promise runtime success."""
    if not isinstance(payload, dict):
        raise ValueError('A research request must be a JSON object')
    base = Path(base).resolve()
    module = payload.get('module')
    supported = {'analysis_plan', 'method_library', 'effect_pipeline', 'haplotype',
                 'population_gwas', 'workflow', 'stress_response', 'perturbation',
                 'population', 'domestication', 'batch_gwas'}
    if module not in supported:
        raise ValueError('Unknown CLI analysis module: ' + str(module))
    common = {'module', 'name', 'synthetic', 'study_context', 'schema'}
    if 'schema' in payload and payload['schema'] != 'oryvia.research_task.v1':
        raise ValueError('Unsupported research request schema')
    owned_keys = {'effect_pipeline': common | {'files', 'input_options', 'config'},
                  'haplotype': common | {'files', 'input_options', 'config'},
                  'method_library': common | {'request'}}
    if module in owned_keys and set(payload) - owned_keys[module]:
        raise ValueError('Unknown ' + module + ' request fields: ' + ', '.join(sorted(set(payload) - owned_keys[module])))
    if 'synthetic' in payload and not isinstance(payload['synthetic'], bool):
        raise ValueError('synthetic must be a Boolean declaration')
    context = study_context(payload.get('study_context'))
    config = payload.get('config', {})
    if not isinstance(config, dict):
        raise ValueError('config must be an object')
    source = payload.get('source', {})
    if not isinstance(source, dict):
        raise ValueError('source must be an object')
    files, stages, pending = [], [], []
    for collection in (payload.get('files', []), source.get('files', [])):
        if not isinstance(collection, list):
            raise ValueError('files must be a list')
        files.extend(_file_record(item, base, fingerprint_files) for item in collection)
    if source.get('kind') == 'file':
        files.append(_file_record({'path': source.get('path')}, base, fingerprint_files))
    if source.get('kind') == 'upload' or 'groups_upload_id' in payload:
        raise ValueError('Portable requests require local files instead of web-session uploads')
    if 'groups_path' in payload:
        files.append(_file_record({'path': payload['groups_path'], 'role': 'groups'}, base, fingerprint_files))
    if module == 'method_library':
        method_request = normalize_method_request(payload)
        stages.append(_method(method_request, workstation_methods=workstation_methods))
    elif module == 'analysis_plan':
        from analysis_plan import resolve_request
        plan, manifest = resolve_request(payload, base)
        files.extend({'role': 'stage_request', **item} for item in manifest)
        for stage in plan['extensions']:
            checked = (_method({k: copy.deepcopy(stage[k]) for k in ('method_id', 'payload', 'config', 'synthetic') if k in stage})
                       if validate_stage_inputs else {'method_id': stage['method_id'], 'source': 'supplied', 'checks': 'stage input checks deferred to its independent execution'})
            stages.append({**checked, 'id': stage['id'], 'depends_on': stage.get('depends_on', [])})
    elif module in ('effect_pipeline', 'haplotype'):
        for entry in payload.get('files', []):
            if set(entry) - CORE_FILE_KEYS:
                raise ValueError('Unknown core input file fields: ' + ', '.join(sorted(set(entry) - CORE_FILE_KEYS)))
            for key in ('role', 'name', 'filename', 'sheet'):
                if key in entry and (not isinstance(entry[key], str) or not entry[key].strip()):
                    raise ValueError('Input file ' + key + ' must be nonempty text')
        roles = [item.get('role') for item in payload.get('files', [])]
        allowed = {'haplotype', 'phenotype', 'covariates', 'kinship', 'groups', 'annotation'}
        if not {'haplotype', 'phenotype'} <= set(roles) or set(roles)-allowed or len(roles) != len(set(roles)):
            raise ValueError('Core input requires distinct haplotype and phenotype file roles')
        input_options(payload.get('input_options', {}), file_roles=roles)
        from engine import validate_config
        validate_config(config)
        from effect_pipeline import configuration
        selected = config.get('effect_pipeline', {'profile': 'integrated'} if module == 'effect_pipeline' else None)
        plan = configuration(selected)
        if plan:
            for method in plan['modules']:
                stage = {'method_id': method, 'source': 'posterior'}
                if method == 'sign_state_agreement' and plan['comparison_policy'] == 'grid_refinement':
                    stage.update(id=method, depends_on=['comparison_refit'],
                        comparison_source='original_and_actually_refitted_trait_specific_prior_grid')
                stages.append(stage)
            if plan['comparison_policy'] == 'grid_refinement':
                stages.append({'id':'comparison_refit', 'method_id':'eb_grid_refinement', 'source':'aligned',
                    'depends_on':[], 'additional_fitting':True,
                    'policy':'grid_refinement', 'checks':'Actual trait-specific saved grids and comparison resource budget checked after the primary fit; at most one retry per trait. No automatic model selection.'})
            for stage in plan['extensions']:
                if stage['source'] == 'supplied' and validate_stage_inputs:
                    _method({k: copy.deepcopy(stage[k]) for k in ('method_id', 'payload', 'config', 'synthetic') if k in stage})
                stages.append({'id': stage['id'], 'method_id': stage['method_id'], 'source': stage['source'], 'depends_on': stage.get('depends_on', [])})
        pending.append('Matrix alignment, settings that depend on the observed traits, model fitting and aligned/posterior adapter checks run during execution.')
    elif module == 'population_gwas':
        from population_workflow import _config as population_config
        population_config(config)
        roles = [item.get('role') for item in payload.get('files', [])]
        if (not {'genotype', 'phenotype'} <= set(roles) or set(roles)-{'genotype', 'phenotype', 'covariates', 'variant_map'}
                or len(roles) != len(set(roles))):
            raise ValueError('population_gwas requires distinct genotype and phenotype roles')
        if any('base64' in item or 'data_base64' in item for item in payload.get('files', [])):
            raise ValueError('population_gwas files use local path or embedded text')
        pending.append('Genotype scan, sample alignment and model checks run during execution')
    else:
        pending.append('This legacy entry has file/context preflight; its scientific configuration is checked during execution')
    pending.extend(['Reference build is a user declaration; coordinates and alleles are not converted or verified by preflight',
                    'Input numeric missingness, identifiability, calibration and generalisation require model-specific execution and validation'])
    return {'schema': 'oryvia.request_preflight.v1', 'status': 'structurally_valid',
            'module': module, 'study_context': context, 'files': files, 'stages': stages,
            'pending_checks': pending, 'analysis_executed': False,
            'supplied_stage_inputs_prechecked': validate_stage_inputs,
            'input_origin': ('declared_synthetic' if (method_request if module == 'method_library' else payload).get('synthetic') is True else 'not_declared'),
            'scope': 'Read-only structural checks; not a statistical, biological or runtime success certificate'}

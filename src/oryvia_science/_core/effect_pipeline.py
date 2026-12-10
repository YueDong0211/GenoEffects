"""Integrated post-fit execution for GenoEffects.

One fitted empirical-Bayes source is shared by the posterior stages. Additional
registered methods explicitly select original aligned data, that posterior, or
their own supplied scientific input. Failed stages remain in the manifest.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import re
import time

SCHEMA = 'oryvia.integrated_effect_pipeline.v1'
DEFAULT_MODULES = ('posterior_value', 'list_risk', 'posterior_check', 'posterior_resolution')
POSTERIOR_MODULES = (*DEFAULT_MODULES, 'ranking_sensitivity', 'response_geometry', 'sign_state_agreement')
RESOLUTION_KEYS = {'alpha', 'top_k', 'traits', 'delta_by_trait', 'practical_selection'}
MAX_EXTENSIONS = 128  # execution/output budget, not a scientific threshold
MAX_COMPARISON_TRAITS = 32
MAX_COMPARISON_GRID = 256
MAX_COMPARISON_EM_ITER = 4000
MAX_COMPARISON_WORK = 1_000_000_000  # conservative component/iteration work estimate
COMPARISON_STAGE = 'comparison_refit'

COMPARISON_FORMULAS = [{
    'id': 'pipeline.eb_grid_refinement',
    'latex': r'G_t^+=G_t\cup\{\sqrt{ab}:a,b>0\text{ adjacent in }G_t\},\quad G_t\subseteq G_t^+,\quad\max_{\pi\in\Delta(G_t^+)}\ell_t(\pi)\ge\max_{\pi\in\Delta(G_t)}\ell_t(\pi)',
    'meaning': 'One declared refinement of each saved trait-specific prior SD grid; refit the same full association panel and compare posterior sign states without choosing a winner.',
    'symbols': {'G_t': 'Saved actual prior standard deviations for trait t, including the exact zero atom.',
        'a,b': 'Adjacent positive original SDs; representable strictly interior geometric midpoints are inserted.',
        'pi,Delta,ell_t': 'Mixture weights, their simplex and the same fixed-summary marginal composite log likelihood as the core EB fit.'},
    'units': 'Grid scales have the original trait slope unit. Log likelihood uses the same fixed effect-unit density measure or dimensionless normalized coordinates in both fits; cross-grid comparisons fix that scale. State-probability sensitivity is dimensionless.',
    'assumptions': ['Original data, observed masks, raw beta/SE, directions and estimands are unchanged.',
        'The nesting inequality is an exact optimum statement: embedding original weights with zero weights on new scales is feasible. Finite solver output is checked with a recorded numerical tolerance and at most one retry.',
        'This is discretization sensitivity of one fitted data source, not independent validation, model selection, a causal result or evidence of improved prediction.'],
    'reference_urls': ['https://doi.org/10.1093/biostatistics/kxw041'],
    'source_anchors': ['effect_pipeline.py::_refined_grid', 'effect_pipeline.py::_grid_refit_comparison', 'engine.py::_mixture_fit']
}]


def _input_sources(entry):
    """Use executable adapters, not example data, to classify valid sources."""
    from method_library_service import PAYLOAD_KEYS, SAVED_MATRIX_METHODS
    if not entry.get('callable'):
        return []
    ident = entry['id']
    sources = ['supplied']
    if PAYLOAD_KEYS.get(ident) is None:
        sources.append('posterior')
    if ident in SAVED_MATRIX_METHODS or ident in ('pair_identifiability', 'bayesian_gformula'):
        sources.append('aligned')
    return sources


def composition_catalog():
    """Expose every registered capability, including non-executable history."""
    from historical_methods import catalog, CONFIG_KEYS
    entries = []
    for entry in catalog()['methods']:
        ident = entry['id']
        entries.append({'id': ident, 'callable': entry.get('callable', False),
            'status': entry['status'], 'title_zh': entry['title_zh'], 'title_en': entry['title_en'],
            'input_sources': _input_sources(entry), 'inputs': entry.get('inputs'), 'outputs': entry.get('outputs'),
            'formula_ids': [item['id'] for item in entry.get('formulas', []) if item.get('id')],
            'formulas': entry.get('formulas', []), 'references': entry.get('references', []),
            'config_keys': sorted(CONFIG_KEYS.get(ident, [])),
            'config_template': copy.deepcopy(entry.get('config_template', {})),
            'input_schema': copy.deepcopy(entry.get('input_schema')),
            'required_inputs': copy.deepcopy(entry.get('required_inputs', [])),
            'dependency_requirements': copy.deepcopy(entry.get('dependency_requirements')),
            'inference_contract': entry.get('inference_contract'),
            'parameter_policy': entry.get('parameter_policy'),
            'continuation': entry.get('continuation')})
    # Design cards are kept visible, but the presence of a family/card is not
    # evidence that every proposed formula or adapter is executable.
    lookup = {entry['id']: entry for entry in entries}
    designs, design_files = [], []
    for path in sorted((Path(__file__).parent/'docs'/'research').glob('design_*.json')):
        try:
            document = json.loads(path.read_text(encoding='utf-8-sig'))
            for section in ('methods', 'core_methods'):
                for card in document.get(section, []):
                    ident = card.get('id')
                    if not isinstance(ident, str):
                        continue
                    registered = lookup.get(ident)
                    designs.append({'id': ident, 'source_file': path.relative_to(Path(__file__).parent).as_posix(),
                        'section': section, 'title': card.get('title', card.get('name', ident)),
                        'formula_ids': card.get('formula_ids', []),
                        'registration': ('callable_method' if registered['callable'] else 'historical_or_external_registration') if registered else 'not_a_separate_registered_method',
                        'design_fully_implemented': 'not_certified',
                        'scope': 'Design/definition record; use methods input_sources to select executable adapters'})
            design_files.append({'file': path.name, 'status': 'read'})
        except (OSError, ValueError, TypeError, AttributeError):
            design_files.append({'file': path.name, 'status': 'unavailable_or_invalid'})
    return {'schema': 'oryvia.composition_catalog.v1', 'methods': entries,
            'shared_posterior_steps': list(POSTERIOR_MODULES),
            'comparison_policies': [{'id':'grid_refinement','default_enabled':False,
                'required_backend':'single_trait_eb','required_step':'sign_state_agreement',
                'source':'original_aligned_data_and_saved_trait_specific_prior_grid',
                'additional_fitting':True,'automatic_model_selection':False,
                'maximum_traits':MAX_COMPARISON_TRAITS,'maximum_refined_grid_size':MAX_COMPARISON_GRID,
                'maximum_estimated_work':MAX_COMPARISON_WORK,
                'scope':'One fixed nested-grid sensitivity comparison; does not replace the primary posterior.'}],
            'design_nodes': designs, 'design_files': design_files,
            'availability_counts': {'registered_methods': len(entries),
                'callable_methods': sum(entry['callable'] for entry in entries),
                'design_records': len(designs)},
            'composition_semantics': 'A dependency orders and gates a stage. Data transfer requires a registered typed adapter; a dependency does not invent one.',
            'scope': 'Registration and input compatibility; availability does not certify runtime installation or scientific validation.'}


# Wall-clock fields are facts about a run, not results: they are left out of every digest, so the same
# numbers always give the same digest. Lists and dicts are hashed piece by piece (the bytes equal those of
# json.dumps(..., sort_keys=True, separators=(',', ':')) with the timing keys removed), which avoids
# building one JSON string for a whole result.
TIMING_KEY = 'seconds'
_CANONICAL = dict(sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _feed(hasher, value):
    if isinstance(value, dict):
        keys = sorted(k for k in value if k != TIMING_KEY)
        if not any(isinstance(value[k], (dict, list, tuple)) for k in keys):
            hasher.update(json.dumps({k: value[k] for k in keys}, **_CANONICAL).encode('utf8'))
            return
        hasher.update(b'{')
        for position, key in enumerate(keys):
            if position:
                hasher.update(b',')
            hasher.update((json.dumps(key, ensure_ascii=False) + ':').encode('utf8'))
            _feed(hasher, value[key])
        hasher.update(b'}')
        return
    if isinstance(value, (list, tuple)):
        if not any(isinstance(item, (dict, list, tuple)) for item in value):
            hasher.update(json.dumps(list(value), **_CANONICAL).encode('utf8'))
            return
        hasher.update(b'[')
        for position, item in enumerate(value):
            if position:
                hasher.update(b',')
            _feed(hasher, item)
        hasher.update(b']')
        return
    hasher.update(json.dumps(value, **_CANONICAL).encode('utf8'))


def digest(value):
    hasher = hashlib.sha256()
    _feed(hasher, value)
    return hasher.hexdigest()


def configuration(value, dataset=None):
    """Validate the plan before fitting; leave scientific prerequisites explicit."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - {'profile', 'modules', 'settings', 'check_seeds', 'trait_metadata', 'extensions', 'comparison_policy'}:
        raise ValueError('Unknown integrated effect pipeline fields')
    from historical_methods import CONFIG_KEYS, catalog
    profile = value.get('profile', 'integrated')
    if profile not in ('integrated', 'custom'):
        raise ValueError('Choose integrated or custom effect pipeline')
    modules = value.get('modules', list(DEFAULT_MODULES) if profile == 'integrated' else [])
    if not isinstance(modules, list) or any(not isinstance(m, str) or m not in POSTERIOR_MODULES for m in modules) or len(set(modules)) != len(modules):
        raise ValueError('Choose unique registered posterior pipeline modules')
    comparison_policy = value.get('comparison_policy', 'none')
    if comparison_policy not in ('none', 'grid_refinement'):
        raise ValueError('comparison_policy must be none or grid_refinement')
    if comparison_policy != 'none' and 'sign_state_agreement' not in modules:
        raise ValueError('grid_refinement requires the selected sign_state_agreement step')
    settings = value.get('settings', {})
    if not isinstance(settings, dict) or set(settings) - set(modules):
        raise ValueError('Settings must belong to selected pipeline modules')
    for method, cfg in settings.items():
        allowed = RESOLUTION_KEYS if method == 'posterior_resolution' else CONFIG_KEYS[method]
        if not isinstance(cfg, dict) or set(cfg) - set(allowed):
            raise ValueError('Unknown pipeline settings for ' + method)
        if method == 'posterior_check' and 'posterior_check_seed' in cfg:
            raise ValueError('Use check_seeds for every posterior numerical replicate')
    seeds = value.get('check_seeds', [1, 17, 73])
    if not isinstance(seeds, list) or not 1 <= len(seeds) <= 32 or any(isinstance(s, bool) or not isinstance(s, int) or not 0 <= s <= 2**32-1 for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError('check_seeds must contain 1 to 32 distinct nonnegative 32-bit integers')
    metadata = value.get('trait_metadata', {})
    if not isinstance(metadata, dict):
        raise ValueError('trait_metadata must map original traits to unit and scale')
    for trait, fields in metadata.items():
        if not isinstance(trait, str) or not trait or not isinstance(fields, dict) or set(fields) != {'unit', 'scale'}:
            raise ValueError('Each trait declaration requires unit and scale')
        if any(not isinstance(v, str) or not v.strip() or len(v) > 200 or v.strip() == 'not_reported' for v in fields.values()):
            raise ValueError('Trait unit and scale must be explicit nonempty text')
    if dataset is not None and set(metadata) - set(dataset.get('trait_names', [])):
        raise ValueError('Trait metadata refers to a trait absent from this input')
    extensions = value.get('extensions', [])
    if not isinstance(extensions, list) or len(extensions) > MAX_EXTENSIONS:
        raise ValueError('At most 128 explicit extension stages may be planned')
    if not modules and not extensions:
        raise ValueError('Select at least one integrated or extension stage')
    callable_entries = {m['id']: m for m in catalog()['methods'] if m.get('callable')}
    ids = set(modules)
    reserved = {'plan', 'stages', 'receipt', COMPARISON_STAGE, 'con', 'prn', 'aux', 'nul', *(f'com{i}' for i in range(1, 10)), *(f'lpt{i}' for i in range(1, 10))}
    for item in extensions:
        if not isinstance(item, dict) or set(item) - {'id', 'method_id', 'source', 'payload', 'config', 'depends_on', 'synthetic'}:
            raise ValueError('Invalid extension stage fields')
        ident, method, source = item.get('id'), item.get('method_id'), item.get('source')
        if not isinstance(ident, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}', ident) or ident.casefold() in {i.casefold() for i in ids} | reserved:
            raise ValueError('Extension IDs must be unique safe identifiers')
        ids.add(ident)
        if not isinstance(method, str) or method not in callable_entries or source not in ('posterior', 'aligned', 'supplied'):
            raise ValueError('Choose an executable method and explicit input source')
        supported = _input_sources(callable_entries[method])
        if source not in supported:
            raise ValueError(method + ' cannot consume ' + source + ' input. Supported sources: ' + ', '.join(supported))
        if 'synthetic' in item and (source != 'supplied' or not isinstance(item['synthetic'], bool)):
            raise ValueError('Only supplied stages may declare synthetic as a Boolean; derived stages inherit their source')
        if not isinstance(item.get('payload', {}), dict) or not isinstance(item.get('config', {}), dict):
            raise ValueError('Extension payload and config must be objects')
        if set(item.get('config', {})) - CONFIG_KEYS[method]:
            raise ValueError('Unknown extension settings for ' + method)
        if source == 'posterior' and item.get('payload'):
            raise ValueError('Posterior stages reuse the fitted result; do not supply another posterior')
        deps = item.get('depends_on', [])
        if not isinstance(deps, list) or any(not isinstance(d, str) for d in deps) or len(set(deps)) != len(deps):
            raise ValueError('depends_on requires distinct stage identifiers')
    for item in extensions:
        if set(item.get('depends_on', [])) - ids or item['id'] in item.get('depends_on', []):
            raise ValueError('Every dependency must refer to another planned stage')
    _ordered([{'id': m} for m in modules] + extensions)
    cfg = {'profile': profile, 'modules': modules, 'settings': settings,
           'check_seeds': seeds, 'trait_metadata': metadata, 'extensions': extensions,
           'comparison_policy': comparison_policy}
    if 'list_risk' in modules:
        cfg['settings'] = copy.deepcopy(settings)
        cfg['settings'].setdefault('list_risk', {}).setdefault('list_risk_compact', True)
    digest(cfg)  # finite JSON; NaN parameters must not silently enter a plan
    return copy.deepcopy(cfg)


def _ordered(stages):
    pending, ordered, done = list(stages), [], set()
    while pending:
        ready = [s for s in pending if set(s.get('depends_on', [])) <= done]
        if not ready:
            raise ValueError('Circular stage dependencies: start a new versioned run for a feedback iteration')
        for stage in ready:
            pending.remove(stage)
            ordered.append(stage)
            done.add(stage['id'])
    return ordered


def _posterior_source(result, metadata):
    """Retain all fit/status fields; add declarations to one immutable snapshot."""
    source = {k: v for k, v in result.items() if k not in ('rows', 'moduleOutputs', 'effect_pipeline')}
    for key in ('components', 'pattern_rows'):
        rows = source.get(key, [])
        # Rows are copied only when a declaration is added to them; otherwise the saved objects are shared.
        # The posterior steps build new records, and calculate() re-checks the source digest after the stages.
        declared = any(metadata.get(row.get('trait')) for row in rows)
        source[key] = [dict(row) for row in rows] if declared else list(rows)
        for row in source.get(key, []):
            fields = metadata.get(row.get('trait'), {})
            for name, value in fields.items():
                aliases = ('unit', 'trait_unit', 'phenotype_unit') if name == 'unit' else ('scale', 'scale_id', 'effect_scale')
                if any(row.get(alias) not in (None, '', 'not_reported', value) for alias in aliases):
                    raise ValueError('Trait declaration conflicts with saved ' + name)
                row[name] = value
    # The existing effect_unit and source association model identify the actual
    # contrast. User metadata cannot relabel it a causal effect or another fit.
    return source


def _upstream_fit_status(source, selected_traits=None):
    """Inspect fit flags and disclose the saved input family's posterior coverage."""
    from posterior_resolution import _status_reasons
    selected = set(selected_traits) if selected_traits else None
    components = [c for c in source.get('components', []) if selected is None or c.get('trait') in selected]
    pattern_rows = [r for r in source.get('pattern_rows', []) if selected is None or r.get('trait') in selected]
    priors = source.get('priors', {})
    receipts = list(priors.values()) if isinstance(priors, dict) else priors if isinstance(priors, list) else []
    lookup = {(r.get('pattern'), r.get('trait')): r for r in pattern_rows}
    issues = []
    for c in components:
        model, trait = c.get('model', 'single_trait_EB'), c.get('trait')
        states = [('source', source), ('component', c), ('row', lookup.get((c.get('pattern'), trait), {}))]
        states += [('upstream', s) for s in source.get('resolution_upstream_statuses', [])]
        if isinstance(priors, dict) and isinstance(priors.get(trait), dict):
            states.append(('prior', priors[trait]))
        elif isinstance(priors, list):
            states += [('prior', p) for p in priors if isinstance(p, dict) and p.get('trait') == trait]
        if str(model).upper() == 'EM':
            for receipt in receipts:
                if isinstance(receipt, dict):
                    if 'error_covariance_em_converged' in receipt:
                        states.append(('EM_prior', {'converged': receipt['error_covariance_em_converged']}))
                    if isinstance(receipt.get('em_diagnostics'), dict):
                        states.append(('EM_prior', receipt['em_diagnostics']))
        reasons = _status_reasons(states, str(model))
        if reasons:
            issues.append({'posterior_id': c.get('id'), 'reasons': reasons})
    declared = source.get('receipt', {}).get('trait_names', [])
    declared = declared if isinstance(declared, list) else []
    traits = set(declared) | {r.get('trait') for r in pattern_rows} | {c.get('trait') for c in components}
    traits.discard(None)
    if selected is not None:
        traits = (traits & selected) | selected
    coverage_rows = []
    for trait in sorted(traits):
        rows = [r for r in pattern_rows if r.get('trait') == trait]
        total = {r.get('pattern') for r in rows}
        estimable = {r.get('pattern') for r in rows if r.get('status') == 'OK'}
        posterior = {c.get('pattern') for c in components if c.get('trait') == trait}
        excluded = total-estimable
        missing = estimable-posterior
        reasons = {}
        for reason in sorted({str(r.get('status', 'not_reported')) for r in rows if r.get('pattern') in excluded}):
            reasons[reason] = len({r.get('pattern') for r in rows
                                  if r.get('pattern') in excluded and str(r.get('status', 'not_reported')) == reason})
        status = 'no_saved_posterior' if not posterior else 'missing_estimable_posterior' if missing else 'covered_estimable_family'
        coverage_rows.append({'trait':trait, 'total_patterns':len(total), 'estimable_patterns':len(estimable),
            'posterior_patterns':len(posterior), 'missing_estimable_patterns':len(missing),
            'excluded_patterns':len(excluded), 'exclusion_reason_counts':reasons, 'status':status})
        if not posterior or missing:
            issues.append({'posterior_id':None, 'trait':trait,
                'reasons':['posterior_coverage:'+status], 'missing_estimable_patterns':len(missing)})
    coverage = {'unit':'unique pattern-by-trait; multiple saved model settings count once',
        'scope':'Declared input traits and saved association rows. Local non-estimable/QC exclusions are disclosed; all-trait missing posteriors and missing estimable posteriors are incomplete.',
        'requested_traits':sorted(traits), 'by_trait':coverage_rows,
        'total_pattern_trait_pairs':sum(r['total_patterns'] for r in coverage_rows),
        'estimable_pattern_trait_pairs':sum(r['estimable_patterns'] for r in coverage_rows),
        'posterior_pattern_trait_pairs':sum(r['posterior_patterns'] for r in coverage_rows),
        'missing_estimable_pattern_trait_pairs':sum(r['missing_estimable_patterns'] for r in coverage_rows),
        'excluded_pattern_trait_pairs':sum(r['excluded_patterns'] for r in coverage_rows),
        'traits_without_posterior':[r['trait'] for r in coverage_rows if not r['posterior_patterns']]}
    return {'status': 'partial' if issues else 'complete' if components else 'unavailable',
            'issues': issues, 'distribution_n': len(components), 'coverage':coverage,
            'scope': 'Saved fit flags and declared input-family coverage; not a new calibration or global-optimum certificate.'}


def _run_saved(method, source, cfg, entries):
    """Trusted in-process source: same work limits, no JSON upload roundtrip."""
    from method_library_service import _limits
    from historical_methods import plain
    _limits(method, {'saved_result': source}, cfg)
    if method in ('posterior_value', 'list_risk', 'posterior_check'):
        import exploration_posterior as E
        analysis = getattr(E, method)(source, cfg)
        if not analysis.get('rows'):
            analysis = {**analysis, 'status': 'unavailable', 'reason': 'No eligible saved distributions were evaluated.'}
    elif method == 'ranking_sensitivity':
        from exploration import ranking_sensitivity
        analysis = ranking_sensitivity(source, cfg)
    else:
        from crossdisciplinary_lab import run_crossdisciplinary
        analysis = run_crossdisciplinary(source, {**cfg, 'modules': [method]})
    entry = entries[method]
    return plain({'method_id': method, 'status': analysis.get('status', 'complete'), 'analysis': analysis,
            'formulas': analysis.get('formulas', entry.get('formulas', [])),
            'references': analysis.get('references', entry.get('references', [])),
            'inference_contract': entry.get('inference_contract'),
            'provenance': {'implementation': entry['implementation'], 'config': cfg,
                           'primary_ranks_changed': False, 'upstream_association_refitted': False}})


# Per-request limits of the saved-result readers. Posterior rows of different
# traits never interact, so whole traits are the smallest exact chunk: each
# chunk is one ordinary call, and no row is truncated.
POSTERIOR_CHUNK_DISTRIBUTIONS = 10000
POSTERIOR_CHUNK_CANDIDATES = 10000
POSTERIOR_CHUNK_MIXTURE_PARTS = 200000
LIST_RISK_FULL_CANDIDATES = 3000


def _posterior_chunks(source, method, cfg):
    """Group whole traits so every call stays inside the per-request limits; None if one call suffices."""
    components, patterns = source.get('components', []), source.get('pattern_rows', [])
    compact = cfg.get('list_risk_compact', False) is True if method == 'list_risk' else True
    candidate_budget = POSTERIOR_CHUNK_CANDIDATES if compact else LIST_RISK_FULL_CANDIDATES
    parts = sum(len(c.get('weights', [])) for c in components)
    if (len(components) <= POSTERIOR_CHUNK_DISTRIBUTIONS and len(patterns) <= candidate_budget
            and parts <= POSTERIOR_CHUNK_MIXTURE_PARTS):
        return None
    counts = {}
    for c in components:
        entry = counts.setdefault(c.get('trait'), [0, 0, 0])
        entry[0] += 1
        entry[2] += len(c.get('weights', []))
    for r in patterns:
        counts.setdefault(r.get('trait'), [0, 0, 0])[1] += 1
    groups, current, used = [], [], [0, 0, 0]
    budget = (POSTERIOR_CHUNK_DISTRIBUTIONS, candidate_budget, POSTERIOR_CHUNK_MIXTURE_PARTS)
    for trait in sorted(counts, key=str):
        need = counts[trait]
        if any(n > b for n, b in zip(need, budget)):
            raise ValueError(f'Trait {trait!r} alone has {need[0]} posterior distributions, {need[1]} candidate rows '
                             f'and {need[2]} mixture components, above the per-request limit; no rows were truncated')
        if current and any(u + n > b for u, n, b in zip(used, need, budget)):
            groups.append(current)
            current, used = [], [0, 0, 0]
        current.append(trait)
        used = [u + n for u, n in zip(used, need)]
    if current:
        groups.append(current)
    return groups


def _chunk_source(source, traits):
    keep = set(traits)
    return {**source,
            'components': [c for c in source.get('components', []) if c.get('trait') in keep],
            'pattern_rows': [r for r in source.get('pattern_rows', []) if r.get('trait') in keep]}


def _merge_status(values):
    values = [str(v) for v in values]
    if all(v == 'complete' for v in values):
        return 'complete'
    if all(v == 'unavailable' for v in values):
        return 'unavailable'
    return 'failed' if any(v == 'failed' for v in values) else 'partial'


def _merge_value(key, values):
    """Combine one field across chunks; unequal scalar summaries stay visible per chunk."""
    if key == 'status':
        return _merge_status(values)
    if all(v == values[0] for v in values):
        return copy.deepcopy(values[0])
    if all(isinstance(v, list) for v in values):
        if key == 'saved_model_settings':
            return sorted({x for v in values for x in v})
        return [copy.deepcopy(x) for v in values for x in v]
    if all(isinstance(v, dict) for v in values):
        names = [set(v) for v in values]
        if all(n == names[0] for n in names):
            # Same fields, some differing (for example the selected trait list): merge field by field.
            return {k: _merge_value(k, [v[k] for v in values]) for k in values[0]}
        if not any(a & b for i, a in enumerate(names) for b in names[i+1:]):
            return {k: copy.deepcopy(x) for v in values for k, x in v.items()}
    return {'by_chunk': copy.deepcopy(values)}


def _global_positions(source, traits):
    """Global list positions of each chunk's records, in the order _chunk_source keeps them."""
    keep = set(traits)
    return {name: [i for i, r in enumerate(source.get(name, [])) if r.get('trait') in keep]
            for name in ('components', 'pattern_rows')}


def _remap_source_indices(value, positions):
    """Rewrite chunk-relative provenance indices to positions in the full saved result."""
    if isinstance(value, dict):
        out = {k: _remap_source_indices(v, positions) for k, v in value.items()}
        if isinstance(out.get('source_row_indices'), list):
            out['source_row_indices'] = [
                {**item, 'index': positions[item['source']][item['index']]}
                if isinstance(item, dict) and item.get('source') in positions else item
                for item in out['source_row_indices']]
        return out
    if isinstance(value, list):
        return [_remap_source_indices(v, positions) for v in value]
    return value


def _merge_analyses(parts, groups):
    if len(parts) == 1:
        return parts[0]
    keys = []
    for part in parts:
        for key in part:
            if key not in keys:
                keys.append(key)
    merged = {k: _merge_value(k, [p[k] for p in parts if k in p]) for k in keys}
    merged['chunking'] = {'mode': 'whole_trait_chunks', 'chunks': [list(g) for g in groups],
        'scope': 'Rows never mix traits. Each chunk is one ordinary call; rows are concatenated in chunk order. Per-call totals (for example input_component_n, source_hash) describe one chunk, and a field that differs between chunks is reported under by_chunk.'}
    return merged


def _chunked(run, source, cfg, method):
    """Run a posterior analysis on whole-trait chunks when one request would exceed its limits."""
    groups = _posterior_chunks(source, method, cfg)
    if groups is None:
        return run(source)
    parts = [_remap_source_indices(run(_chunk_source(source, g)), _global_positions(source, g)) for g in groups]
    return _merge_analyses(parts, groups)


def _chunked_run_saved(method, source, cfg, entries):
    groups = _posterior_chunks(source, method, cfg)
    if groups is None:
        return _run_saved(method, source, cfg, entries)
    parts = [_run_saved(method, _chunk_source(source, g), cfg, entries) for g in groups]
    for part, group in zip(parts, groups):
        part['analysis'] = _remap_source_indices(part['analysis'], _global_positions(source, group))
    merged = _merge_analyses([p['analysis'] for p in parts], groups)
    return {**parts[0], 'status': merged.get('status', 'complete'), 'analysis': merged,
            'provenance': {**parts[0]['provenance'], 'posterior_chunks': len(groups)}}


def _analysis_job(job):
    """One posterior analysis of a whole source or of one whole-trait chunk. Module level: worker processes run it."""
    kind, method, config, part, entries = job
    if kind == 'resolution':
        from posterior_resolution import analyze_resolution
        return analyze_resolution(part, config)
    return _run_saved(method, part, config, entries)


def _merge_posterior_outputs(kind, source, groups, outputs):
    """Merge one configuration's chunk outputs in chunk order, as the serial chunked calls did."""
    if groups is None:
        return outputs[0]
    if kind == 'resolution':
        parts = [_remap_source_indices(out, _global_positions(source, group)) for out, group in zip(outputs, groups)]
        return _merge_analyses(parts, groups)
    for out, group in zip(outputs, groups):
        out['analysis'] = _remap_source_indices(out['analysis'], _global_positions(source, group))
    merged = _merge_analyses([out['analysis'] for out in outputs], groups)
    return {**outputs[0], 'status': merged.get('status', 'complete'), 'analysis': merged,
            'provenance': {**outputs[0]['provenance'], 'posterior_chunks': len(groups)}}


def _posterior_runs(kind, method, source, configs, entries, workers):
    """One posterior step for each configuration (the check seeds, or a single one), all in one ordered pool.

    Every whole-trait chunk is a separate job; outputs are merged per configuration in chunk order.
    The result does not depend on workers: each chunk is computed the same way in any process.
    """
    from ordered_pool import ordered_results
    plans, jobs = [], []
    for config in configs:
        groups = _posterior_chunks(source, method, config)
        config_jobs = [(kind, method, config, source, entries)] if groups is None else [
            (kind, method, config, _chunk_source(source, g), entries) for g in groups]
        plans.append((groups, len(jobs), len(config_jobs)))
        jobs.extend(config_jobs)
    outputs = list(ordered_results(_analysis_job, jobs, workers))
    return [_merge_posterior_outputs(kind, source, groups, outputs[first:first + count])
            for groups, first, count in plans]


def _stage_status(output):
    status = output.get('status', 'unavailable')
    analysis = output.get('analysis', output)
    statuses = [status]
    if isinstance(analysis, dict):
        statuses.append(analysis.get('status', 'complete'))
        statuses.extend(v.get('status', 'unavailable') for v in analysis.get('modules', {}).values() if isinstance(v, dict))
    statuses = [str(s).lower() for s in statuses]
    if any(s in ('failed', 'error') for s in statuses):
        return 'failed'
    accepted = {'complete', 'computed', 'degenerate_margin', 'no_discordant_pairs'}
    if output.get('method_id') == 'functional_evidence':
        accepted.update(('no_eligible_candidates', 'no_eligible_terms'))
    if any(s not in accepted for s in statuses):
        return 'partial'
    if any(_stage_status(r) != 'complete' for r in output.get('replicates', [])):
        return 'partial'
    return 'complete'


def _input_origin(item, dataset, result):
    """Track declarations without treating an absent flag as empirical proof."""
    if item['source'] == 'supplied':
        from historical_methods import example
        ex = example(item['method_id'])
        matches = ex.get('synthetic') is True and digest(ex.get('payload')) == digest(item.get('payload', {}))
        declared = item.get('synthetic') is True
        saved = item.get('payload', {}).get('saved_result', {})
        saved_origin = saved.get('source_provenance', {}) if isinstance(saved, dict) else {}
        inherited = isinstance(saved, dict) and (saved.get('synthetic') is True or (isinstance(saved_origin, dict) and saved_origin.get('synthetic') is True))
        return {'synthetic': declared or matches or inherited, 'synthetic_declared': declared,
                'synthetic_inherited': inherited,
                'matches_registered_example': matches,
                'classification': 'synthetic' if declared or matches or inherited else 'undeclared',
                'origin': 'supplied_stage'}
    originals = (dataset, result) if item['source'] == 'aligned' else (result,)
    inherited = any(o.get('synthetic') is True or o.get('source_provenance', {}).get('synthetic') is True for o in originals)
    return {'synthetic': inherited, 'synthetic_declared': False,
            'synthetic_inherited': inherited, 'classification': 'synthetic' if inherited else 'undeclared',
            'origin': 'original_aligned_data' if item['source'] == 'aligned' else 'fitted_posterior'}


def _refined_grid(values):
    """One nested refinement in the original unit, without forming float a*b."""
    from decimal import Decimal, localcontext
    if not isinstance(values, (list, tuple)) or len(values) > MAX_COMPARISON_GRID:
        raise ValueError('comparison_grid_budget_exceeded')
    grid = list(values)
    if (len(grid) < 2 or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in grid)
            or grid[0] != 0 or grid != sorted(set(grid))):
        raise ValueError('comparison_saved_grid_invalid')
    inserted, unrefinable = [], []
    with localcontext() as ctx:
        ctx.prec = 100
        for left, right in zip(grid[1:-1], grid[2:]):
            middle = float((Decimal.from_float(float(left))*Decimal.from_float(float(right))).sqrt())
            if math.isfinite(middle) and left < middle < right:
                inserted.append(middle)
            else:
                unrefinable.append([left, right])
    refined = sorted(grid + inserted)
    if len(refined) > MAX_COMPARISON_GRID:
        raise ValueError('comparison_grid_budget_exceeded')
    return refined, {'inserted_n':len(inserted), 'unrefinable_intervals':unrefinable,
                     'original_endpoints_preserved': True, 'original_grid_is_subset':True,
                     'midpoint_arithmetic':'Converted back to binary64 after 100-digit Decimal evaluation of exact binary64 input scales'}


def _raw_association_signature(result, trait):
    fields = ('pattern', 'trait', 'members', 'status', 'n', 'carriers', 'noncarriers',
              'minimum_observed_genotype_count', 'coding', 'effect_unit', 'favorable_direction',
              'delta', 'beta', 'se', 'residual_df', 'information')
    return digest({'rows':[{k: row.get(k) for k in fields} for row in result.get('pattern_rows', []) if row['trait'] == trait],
        'observed_cohorts':[{k:model.get(k) for k in ('mask_sha256','n','pattern_count')}
                           for model in result.get('null_models',[]) if model.get('trait') == trait]})


def _require_comparison_posterior_family(rows, expected_keys):
    """A normalized comparison must retain every declared posterior exactly once."""
    keys = [(row.get('pattern'), row.get('trait')) for row in rows]
    if len(keys) != len(expected_keys) or len(set(keys)) != len(keys) or set(keys) != set(expected_keys):
        raise ValueError('comparison_normalized_posterior_coverage_changed')
    for row in rows:
        probabilities = [row.get(name) for name in ('prob_negative', 'prob_zero', 'prob_positive')]
        if (any(isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p)
                or not 0 <= p <= 1 for p in probabilities)
                or not math.isclose(sum(probabilities), 1., rel_tol=0., abs_tol=1e-10)):
            raise ValueError('comparison_sign_state_probabilities_missing_or_invalid')


def _fitted_objective(prior):
    """Normalized value of the objective the EB fit maximized.

    With the null-biased prior this is the penalized likelihood, the quantity
    that cannot decrease when the grid is refined. Unpenalized fits, including
    results saved before the penalty existed, use the plain likelihood.
    """
    value = prior.get('normalized_penalized_log_likelihood')
    return prior.get('normalized_log_likelihood') if value is None else value


def _mixture_prior_settings(prior):
    """Refit with the same weight objective as the saved primary prior."""
    setting = prior.get('mixture_prior')
    if not isinstance(setting, dict) or setting.get('prior') == 'uniform':
        # Results saved before 2026-11-30 have no record and were unpenalized.
        return {'eb_mixture_prior': 'uniform'}
    return {'eb_mixture_prior': 'nullbiased', 'eb_null_weight': setting.get('null_weight')}


def _grid_refit_comparison(dataset, primary, metadata, selected_traits=None):
    """Actually refit EB on each original trait; never replace the primary fit."""
    from engine import run_analysis
    from historical_methods import plain
    from crossdisciplinary_lab import normalize_rows
    before_data, before_primary = digest(plain(dataset)), digest(primary)
    output = {'schema':'oryvia.eb_grid_comparison.v1', 'status':'unavailable',
        'policy':'grid_refinement', 'reason_code':None, 'fits':[], 'actual_core_calls':0,
        'formulas':copy.deepcopy(COMPARISON_FORMULAS), 'source_data_sha256':before_data,
        'primary_result_sha256':before_primary, 'primary_unchanged':True,
        'scope':'Same-data prior-grid discretization sensitivity; no independent validation, winning-setting selection or primary-rank change.',
        'budget':{'maximum_traits':MAX_COMPARISON_TRAITS, 'maximum_refined_grid_size':MAX_COMPARISON_GRID,
                  'maximum_em_iterations_per_call':MAX_COMPARISON_EM_ITER, 'maximum_estimated_work':MAX_COMPARISON_WORK,
                  'workers':1, 'maximum_attempts_per_trait':2,
                  'scope':'Computational limits, not statistical thresholds. No grid or hypothesis truncation.'},
        'provenance':{'upstream_association_refitted':False, 'primary_ranks_changed':False}}
    base_config = copy.deepcopy(primary.get('receipt', {}).get('config', primary.get('config', {})))
    if base_config.get('bayes_backend', 'single_trait_eb') != 'single_trait_eb' or 'native_mash' in primary.get('priors', {}):
        output['reason_code'] = 'comparison_requires_single_trait_eb'
        return output
    names = dataset.get('trait_names', [])
    primary_receipt = primary.get('receipt',{})
    if (primary_receipt.get('sample_ids') != dataset.get('sample_ids',dataset.get('ids',[]))
            or primary_receipt.get('trait_names') != names):
        output['reason_code'] = 'comparison_original_axes_changed'
        return output
    traits = list(selected_traits) if selected_traits else list(names)
    if not traits or len(set(traits)) != len(traits) or set(traits)-set(names):
        output['reason_code'] = 'comparison_original_trait_axes_required'
        return output
    if len(traits) > MAX_COMPARISON_TRAITS:
        output.update(status='resource_limited', reason_code='comparison_trait_budget_exceeded')
        return output
    output['traits'] = traits
    output['original_trait_axes'] = list(names)
    plans, work = [], 0
    for trait in traits:
        prior = primary.get('priors', {}).get(trait)
        if not isinstance(prior, dict) or prior.get('converged') is not True:
            output['reason_code'] = 'comparison_primary_prior_unavailable_or_unconverged'
            return output
        try:
            refined, grid_receipt = _refined_grid(prior.get('tau'))
        except ValueError as exc:
            output.update(status='resource_limited' if 'budget' in str(exc) else 'unavailable', reason_code=str(exc))
            return output
        if not grid_receipt['inserted_n']:
            output.update(reason_code='comparison_no_representable_refinement', trait=trait, grid=grid_receipt)
            return output
        numerical = prior.get('numerical_settings', {})
        iterations = numerical.get('em_max_iter', base_config.get('eb_max_iter', 1000))
        tolerance = numerical.get('em_relative_tolerance', base_config.get('eb_tol', 1e-8))
        if (isinstance(iterations, bool) or not isinstance(iterations, int) or not 1 <= iterations <= MAX_COMPARISON_EM_ITER
                or isinstance(tolerance, bool) or not isinstance(tolerance, (int,float)) or not math.isfinite(tolerance) or tolerance <= 0):
            output.update(status='resource_limited', reason_code='comparison_optimizer_budget_exceeded')
            return output
        pairs = sum(r['trait'] == trait and r['status'] == 'OK' for r in primary.get('pattern_rows', []))
        component_keys = [(c['pattern'],c['trait']) for c in primary.get('components',[]) if c['trait']==trait]
        if len(component_keys) != pairs or len(set(component_keys)) != pairs:
            output['reason_code'] = 'comparison_primary_posterior_coverage_incomplete'
            return output
        retry_iterations = min(MAX_COMPARISON_EM_ITER, max(1000, iterations*4))
        work += pairs*len(refined)*(iterations+500+retry_iterations+500)
        plans.append({'trait':trait, 'trait_index':names.index(trait), 'base_prior':prior,
            'refined_tau':refined, 'grid':grid_receipt, 'estimable_patterns':pairs,
            'expected_component_keys':component_keys,
            'attempt_settings':[{'eb_max_iter':iterations, 'eb_tol':tolerance},
                                {'eb_max_iter':retry_iterations, 'eb_tol':min(tolerance,1e-10)}]})
    output['budget']['estimated_worst_case_work'] = work
    output['expected_matched_pattern_trait_pairs'] = sum(p['estimable_patterns'] for p in plans)
    if work > MAX_COMPARISON_WORK:
        output.update(status='resource_limited', reason_code='comparison_work_budget_exceeded')
        return output
    base_source = _posterior_source(primary, metadata)
    base_rows, _ = normalize_rows(base_source)
    combined = [{**row,'model':'base_primary'} for row in base_rows if row['trait'] in traits]
    _require_comparison_posterior_family(combined,
        [key for plan in plans for key in plan['expected_component_keys']])
    for plan in plans:
        trait, index, prior = plan['trait'], plan['trait_index'], plan['base_prior']
        report = {'trait':trait, 'status':'failed', 'base_tau':copy.deepcopy(prior['tau']),
            'refined_tau':plan['refined_tau'], 'grid':plan['grid'], 'base_pi':copy.deepcopy(prior.get('pi')),
            'base_normalized_log_likelihood':prior.get('normalized_log_likelihood'),
            'base_normalized_objective':_fitted_objective(prior),
            'comparison_objective':('normalized_penalized_log_likelihood' if prior.get('normalized_penalized_log_likelihood') is not None
                                    else 'normalized_log_likelihood'),
            'attempts':[],
            'expected_matched_pattern_trait_pairs':plan['estimable_patterns']}
        output['fits'].append(report)
        single = dict(dataset)
        single['Y'] = [[row[index]] for row in dataset['Y']]
        single['trait_names'] = [trait]
        config = copy.deepcopy(base_config)
        config.update(bayes_backend='single_trait_eb', modules=['association'], robustness={'enabled':False},
                      effect_pipeline=None, prior_sd_grid=plan['refined_tau'])
        config.pop('native_output_dir',None)
        config.pop('eb_null_weight',None)
        config.update(_mixture_prior_settings(prior))
        for key in ('directions','delta'):
            if isinstance(config.get(key),dict):
                config[key] = {trait:config[key][trait]} if trait in config[key] else {}
        primary_raw = _raw_association_signature(primary, trait)
        base_ll = _fitted_objective(prior)
        if not isinstance(base_ll,(int,float)) or not math.isfinite(base_ll):
            report['reason_code'] = 'comparison_primary_objective_unavailable'
            continue
        # The normalized objective retains the density offsets and uses exactly
        # the same response scale and weight penalty for both settings. Nested
        # grids make its maximum nondecreasing; the unpenalized likelihood at a
        # penalized optimum has no such guarantee. It is not the grid-dependent
        # row-offset-removed optimizer stopping objective.
        numerical_tol = 10*min(plan['attempt_settings'][0]['eb_tol'],1e-8)*max(1.,abs(base_ll),plan['estimable_patterns'])
        numerical_tol += 128*2.220446049250313e-16*max(1.,abs(base_ll),plan['estimable_patterns']*len(plan['refined_tau']))
        report['nested_objective_tolerance'] = numerical_tol
        report['nested_objective_tolerance_scope'] = 'Dimensionless numerical comparison: 10*min(primary_EM_tol,1e-8)*max(1,abs(base_LL),J) plus 128*binary64_eps*max(1,abs(base_LL),J*K). Not an inferential threshold.'
        for attempt_index, numerical in enumerate(plan['attempt_settings']):
            fitted = None
            current_config = {**config,**numerical}
            record = {'attempt':attempt_index+1, 'config':current_config, 'config_sha256':digest(current_config),
                      'source_data_sha256':digest(plain(single)), 'status':'failed'}
            report['attempts'].append(record)
            output['actual_core_calls'] += 1
            output['provenance']['upstream_association_refitted'] = True
            try:
                fitted = run_analysis(single, current_config)
                got = fitted.get('priors', {}).get(trait, {})
                ll = _fitted_objective(got)
                record.update(result_sha256=digest(fitted), prior=copy.deepcopy(got),
                              raw_association_sha256=_raw_association_signature(fitted, trait))
                if (record['raw_association_sha256'] != primary_raw or fitted.get('patterns') != primary.get('patterns')
                        or fitted.get('receipt',{}).get('sample_ids') != primary_receipt['sample_ids']
                        or fitted.get('receipt',{}).get('trait_names') != [trait]):
                    record['reason_code'] = 'comparison_association_or_identity_changed'
                    break
                if got.get('tau') != plan['refined_tau'] or got.get('likelihood_response_scale') != prior.get('likelihood_response_scale'):
                    record['reason_code'] = 'comparison_grid_or_likelihood_scale_changed'
                    break
                if _mixture_prior_settings(got) != _mixture_prior_settings(prior):
                    record['reason_code'] = 'comparison_weight_objective_changed'
                    break
                component_keys = [(c['pattern'],c['trait']) for c in fitted.get('components',[])]
                if len(component_keys) != len(plan['expected_component_keys']) or set(component_keys) != set(plan['expected_component_keys']):
                    record['reason_code'] = 'comparison_posterior_coverage_changed'
                    break
                if not isinstance(ll,(int,float)) or not math.isfinite(ll):
                    record['reason_code'] = 'comparison_objective_unavailable'
                elif got.get('converged') is not True:
                    record['reason_code'] = 'comparison_optimizer_unconverged'
                elif ll < base_ll-numerical_tol:
                    record['reason_code'] = 'comparison_nested_objective_decreased'
                else:
                    # Fitting is not a completed comparison until the entire
                    # posterior has survived normalization. Commit the success
                    # state only after every fallible conversion/check below.
                    normalized, _ = normalize_rows(_posterior_source(fitted, {trait:metadata[trait]} if trait in metadata else {}))
                    _require_comparison_posterior_family(normalized, plan['expected_component_keys'])
                    normalized = [{**row,'model':'grid_refined'} for row in normalized]
                    # The unpenalized difference is descriptive only; the check uses the objective.
                    plain_difference = got['normalized_log_likelihood']-prior['normalized_log_likelihood']
                    record.update(status='complete', normalized_objective_difference=ll-base_ll,
                                  normalized_log_likelihood_difference=plain_difference,
                                  nested_objective_check='passed_with_recorded_numerical_tolerance')
                    report.update(status='complete', accepted_attempt=attempt_index+1, refined_pi=copy.deepcopy(got['pi']),
                        refined_prior=copy.deepcopy(got), components=copy.deepcopy(fitted['components']),
                        formulas=copy.deepcopy(fitted.get('methods',{}).get('formulas',[])),
                        source_raw_association_sha256=primary_raw,
                        normalized_objective_difference=ll-base_ll,
                        normalized_log_likelihood_difference=plain_difference,
                        matched_pattern_trait_pairs=len(component_keys))
                    combined.extend(normalized)
                    break
            except Exception as exc:
                record.update(status='failed', reason_code='comparison_refit_failed', error_type=type(exc).__name__, detail=str(exc))
                report['status'] = 'failed'
                break
        if report['status'] != 'complete':
            report['reason_code'] = report['attempts'][-1].get('reason_code','comparison_refit_failed') if report['attempts'] else report.get('reason_code')
    if digest(plain(dataset)) != before_data or digest(primary) != before_primary:
        raise RuntimeError('Grid comparison modified the original data or primary result')
    output['status'] = 'complete' if all(r['status']=='complete' for r in output['fits']) else 'partial'
    if output['status'] == 'complete':
        output['matched_pattern_trait_pairs'] = sum(r['matched_pattern_trait_pairs'] for r in output['fits'])
        output['comparison_source'] = {'schema':'oryvia.crossdisciplinary_input.v1', 'rows':combined,
            'source_provenance':{'source_data_sha256':before_data,'primary_result_sha256':before_primary,
                                 'synthetic':primary.get('synthetic') is True, 'comparison_policy':'grid_refinement'}}
        output['comparison_source_sha256'] = digest(output['comparison_source'])
    else:
        output['reason_code'] = 'comparison_required_trait_fit_incomplete'
    return output


def calculate(dataset, result, value, outdir=None, progress=None, workers=1):
    """Execute planned stages, preserving the shared primary fit.

    Stage failures preserve other results and make the overall scientific status
    partial. No extension consumes a previous stage's selected or denoised rows
    implicitly. Original-data validation therefore cannot train on a full-data
    selected posterior by accident.

    workers: worker processes for the posterior steps (whole-trait chunks, check seeds). It changes
    how the work is scheduled, never the numbers; 1 runs every job in this process.
    """
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError('workers must be a whole number of at least 1.')
    cfg = configuration(value, dataset)
    if cfg is None:
        return None
    from historical_methods import run_method, catalog
    from method_library_service import validate_request, prepare_method_request, execute_method
    source_hash = digest(result)
    source = _posterior_source(result, cfg['trait_metadata'])
    source['effect_pipeline_metadata_declarations'] = cfg['trait_metadata']
    # Hash the actual numerical input, including declarations.
    posterior_hash = digest(source)
    upstream = _upstream_fit_status(source)
    entries = {m['id']: m for m in catalog()['methods']}
    destination = Path(outdir) if outdir is not None else None
    if destination is not None:
        destination.mkdir(parents=True, exist_ok=True)
    plan = [dict(id=m, method_id=m, source='posterior', config=cfg['settings'].get(m, {})) for m in cfg['modules']]
    if cfg['comparison_policy'] == 'grid_refinement':
        plan.append(dict(id=COMPARISON_STAGE, method_id='eb_grid_refinement', source='aligned', config={'policy':'grid_refinement'}))
        next(s for s in plan if s['id'] == 'sign_state_agreement')['depends_on'] = [COMPARISON_STAGE]
    plan += copy.deepcopy(cfg['extensions'])
    plan = _ordered(plan)
    stages, outputs = [], {}
    started = time.perf_counter()

    def write(name, data, prefix=None):
        if destination is not None:
            # Same table paths as the result writer, so each row table is written once.
            from result_tables import externalize
            summary, _ = externalize(destination.parent, data, prefix or ('effect_pipeline', name[:-5]))
            (destination / name).write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')

    write('plan.json', {'schema': SCHEMA, 'config': cfg, 'stages': plan,
                        'source_sha256': source_hash, 'posterior_sha256': posterior_hash})
    for position, item in enumerate(plan):
        ident, method = item['id'], item['method_id']
        stage = {'id': ident, 'method_id': method, 'source': item['source'], 'status': 'running',
                 'source_sha256': posterior_hash if item['source'] == 'posterior' else None,
                 'depends_on': item.get('depends_on', []), 'input_origin': _input_origin(item, dataset, result)}
        tick = time.perf_counter()
        failed_dependencies = [s['id'] for s in stages if s['id'] in stage['depends_on'] and s['status'] != 'complete']
        if failed_dependencies:
            stage.update(status='blocked', reason='Required stages did not complete', blocked_by=failed_dependencies, seconds=0.)
            stages.append(stage)
            write('stages.json', stages)
            continue
        if progress:
            progress(90 + 8*position/max(1, len(plan)), 'Integrated analysis: ' + ident)
        try:
            if ident == COMPARISON_STAGE:
                output = _grid_refit_comparison(dataset, result, cfg['trait_metadata'],
                    cfg['settings'].get('sign_state_agreement',{}).get('traits'))
                stage['source_sha256'] = output['source_data_sha256']
                stage['comparison_reason_code'] = output.get('reason_code')
                stage['actual_core_calls'] = output['actual_core_calls']
            elif ident in cfg['modules']:
                mc = item['config']
                if method == 'posterior_resolution':
                    output = _posterior_runs('resolution', method, source, [mc], entries, workers)[0]
                    if mc.get('practical_selection'):
                        families = output.get('practical_selection_families', [])
                        incomplete = [g for g in families if g.get('practical_selection', {}).get('excluded_n', 0)]
                        if not families or incomplete:
                            stage['practical_selection_status'] = 'incomplete_eligibility'
                            stage['reason'] = 'Practical selection needs positive thresholds and declared units/scales for every claimed family.'
                            output = {**output, 'status': 'partial'}
                else:
                    if method == 'posterior_check':
                        # Same fitted distributions, independent RNG streams;
                        # these are numerical checks, not independent datasets.
                        repeats = _posterior_runs('saved', method, source,
                                                  [{**mc, 'posterior_check_seed': seed} for seed in cfg['check_seeds']],
                                                  entries, workers)
                        output = {'status': 'complete', 'replicates': repeats, 'seeds': cfg['check_seeds'],
                                  'scope': 'Repeated numerical CDF checks of one fixed fitted posterior; not biological replication or posterior predictive validation.',
                                  'best_seed_selected': False}
                    elif method == 'sign_state_agreement' and cfg['comparison_policy'] == 'grid_refinement':
                        comparison = outputs[COMPARISON_STAGE]
                        output = _run_saved(method, comparison['comparison_source'], mc, entries)
                        agreement = output.get('analysis',{}).get('modules',{}).get('sign_state_agreement',{})
                        expected = {(row['pattern'],row['trait']) for row in comparison['comparison_source']['rows']
                                    if row['model'] == 'base_primary'}
                        compared = [(row.get('pattern'),row.get('trait')) for row in agreement.get('rows',[])]
                        correct_models = all(row.get('model_a') == 'base_primary' and row.get('model_b') == 'grid_refined'
                                             for row in agreement.get('rows',[]))
                        coverage_ok = (len(compared) == len(expected) == comparison['expected_matched_pattern_trait_pairs']
                            and len(set(compared)) == len(compared) and set(compared) == expected
                            and correct_models and not agreement.get('excluded'))
                        output['comparison_coverage'] = {'status':'complete' if coverage_ok else 'partial',
                            'expected_pattern_trait_pairs':len(expected), 'actual_compared_pairs':len(compared),
                            'missing_pairs':len(expected-set(compared)), 'unexpected_pairs':len(set(compared)-expected),
                            'duplicate_pairs':len(compared)-len(set(compared)),
                            'excluded_pairs':len(agreement.get('excluded',[])), 'expected_model_pair':correct_models}
                        if not coverage_ok:
                            output.update(status='partial', reason_code='comparison_agreement_coverage_incomplete')
                        output['comparison_refit_receipt'] = {k:comparison[k] for k in ('policy','source_data_sha256','primary_result_sha256','comparison_source_sha256','actual_core_calls')}
                        output['provenance']['comparison_source'] = 'original_and_actually_refitted_trait_specific_prior_grid'
                        stage['source_sha256'] = comparison['comparison_source_sha256']
                    else:
                        output = _posterior_runs('saved', method, source, [mc], entries, workers)[0]
            else:
                request = {'method_id': method, 'payload': copy.deepcopy(item.get('payload', {})), 'config': item.get('config', {})}
                if item['source'] == 'supplied' and 'synthetic' in item:
                    request['synthetic'] = item['synthetic']
                if item['source'] == 'posterior':
                    request['payload'] = {'saved_result': source}
                elif item['source'] == 'aligned':
                    request['dataset_id'] = 'integrated_source'
                    request = prepare_method_request(request, {'integrated_source': dataset})
                    # Re-seal the unchanged resolved request with its original
                    # source declaration. No uploaded label can forge this type.
                    from method_library_service import _PreparedAlignedRequest
                    request = _PreparedAlignedRequest(dict(request), {**request._resolved_source,
                        'synthetic': stage['input_origin']['synthetic'],
                        'synthetic_inherited': stage['input_origin'].get('synthetic_inherited', False)})
                validate_request(request)
                stage['source_sha256'] = digest(request['payload'])
                if destination is not None:
                    output = execute_method(destination / ident, request, Path(__file__).resolve().parent)
                else:
                    output = run_method(method, request['payload'], request['config'])
                stage['input_link'] = 'original_aligned_data' if item['source'] == 'aligned' else item['source']
            output['pipeline_input_origin'] = stage['input_origin']
            stage['status'] = _stage_status(output)
            if item['source'] == 'posterior':
                selected_traits = item.get('config',{}).get('traits')
                scoped_upstream = (_upstream_fit_status(source, selected_traits)
                    if isinstance(selected_traits,list) and selected_traits and all(isinstance(t,str) for t in selected_traits)
                    else upstream)
                stage['source_scientific_status'] = scoped_upstream['status']
                stage['source_coverage_traits'] = scoped_upstream['coverage']['requested_traits']
                if scoped_upstream['status'] != 'complete' and stage['status'] == 'complete':
                    stage['status'] = 'partial'
                    stage['reason'] = 'Saved posterior fit has missing or unresolved eligibility; distribution summaries do not repair it.'
            stage['output_sha256'] = digest(output)
            outputs[ident] = output
            write(ident + '.json', output, ('effect_pipeline', 'outputs', ident))
        except Exception as exc:
            stage.update(status='failed', reason=str(exc), error_type=type(exc).__name__)
        stage['seconds'] = time.perf_counter() - tick
        stages.append(stage)
        write('stages.json', stages)
    if digest(result) != source_hash or digest(source) != posterior_hash:
        raise RuntimeError('Integrated analysis modified its fitted source')
    complete = all(s['status'] == 'complete' for s in stages)
    comparison_calls = outputs.get(COMPARISON_STAGE,{}).get('actual_core_calls',0)
    output = {'schema': SCHEMA, 'status': 'complete' if complete else 'partial', 'plan': cfg,
              'stages': stages, 'outputs': outputs, 'source_sha256': source_hash,
              'posterior_sha256': posterior_hash, 'primary_unchanged': True, 'core_refits': comparison_calls,
              'shared_primary_refits': 0, 'upstream_fit_status': upstream,
              'additional_comparison_core_calls': comparison_calls,
              'shared_primary_fit_present': bool(result.get('components')),
              'extension_refit_stages': [ident for ident, item in outputs.items() if item.get('provenance', {}).get('upstream_association_refitted') is True],
              'execution': {'order': 'stable topological; posterior chunks and check seeds are merged in chunk order (worker count is recorded in run_facts.json, not here)', 'maximum_extension_stages': MAX_EXTENSIONS,
                            'input_alignment_reused': True, 'automatic_selection_feedback': False},
              'seconds': time.perf_counter()-started}
    write('receipt.json', {k: v for k, v in output.items() if k != 'outputs'})
    return output

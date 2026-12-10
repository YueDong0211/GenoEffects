"""Training-only representation diagnostics and reproducible implementation IDs.

These diagnostics describe the original-variant model. They never collapse
features, reweight kinship, or change a prediction, prior or candidate budget.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import scipy


def training_variant_contract(genotype, marker_ids, sample_ids):
    """Describe exact raw training patterns, including their missingness masks.

    There is deliberately no outcome, held-out row or covariate argument. Raw
    equality is narrower than equality after imputation or residualization.
    """
    X = np.asarray(genotype, dtype=float)
    if X.shape != (len(sample_ids), len(marker_ids)) or np.isinf(X).any():
        raise ValueError('Variant diagnostics require aligned finite-or-missing training genotypes')
    if len(set(marker_ids)) != len(marker_ids) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError('Variant diagnostics require unique marker and training sample IDs')
    order = sorted(range(len(sample_ids)), key=lambda i: sample_ids[i])
    names = [sample_ids[i] for i in order]
    groups = {}
    for j, marker in enumerate(marker_ids):
        column = X[order, j]; missing = ~np.isfinite(column)
        values = np.where(missing, 0., column)
        values[values == 0.] = 0.  # Canonicalize signed zero only.
        key = (missing.tobytes(), values.astype('>f8').tobytes())
        groups.setdefault(key, []).append(marker)
    alias_groups = []; membership = {}
    for (mask_bytes, value_bytes), members in groups.items():
        members = sorted(members)
        digest = hashlib.sha256(mask_bytes + value_bytes).hexdigest()
        for member in members:
            membership[member] = digest
        if len(members) > 1:
            alias_groups.append({'pattern_sha256': digest, 'members': members,
                'member_n': len(members),
                'missing_n': int(np.frombuffer(mask_bytes, dtype=bool).sum()),
                'ridge_total_prior_variance_multiplier_if_all_retained': len(members)})
    alias_groups.sort(key=lambda group: group['members'])
    return {'schema': 'oryvia.original_variant_feature_contract.v1',
        'feature_unit': 'original_variant_column', 'fit_scope': 'training_genotypes_only',
        'training_sample_ids': names, 'outcomes_used': False, 'held_out_rows_used': False,
        'original_marker_n': len(marker_ids), 'unique_raw_training_pattern_n': len(groups),
        'duplicate_group_n': len(alias_groups),
        'duplicate_column_n': sum(group['member_n'] - 1 for group in alias_groups),
        'exact_alias_groups': alias_groups, 'member_pattern_sha256': membership,
        'equality': 'Equal original training genotype values and equal missingness masks; signed zeros are equal. No outcome-based, approximate-LD, complementary or covariate-adjusted grouping.',
        'candidate_budget': 'top_k counts original marker columns, including exact aliases; no hidden deduplication or replacement',
        'ridge_penalty': 'Equal penalty per retained standardized original column. q identical retained columns imply minimum group-sum penalty lambda*s^2/q, hence q times the group-total prior variance.',
        'kinship': 'The training full-column kinship retains original variant representation weights. This diagnostic does not change K or replace its definition.',
        'eb_scope': 'EB learns unique imputed standardized training patterns in the existing pipeline; that deduplication does not imply representation invariance of selection, ridge, PCA or K.',
        'interpretation': 'A declared per-variant parameterization, not a pattern-feature learner. Marker density and exact copies may change predictions. Diagnostics preserve all source members.'}


def selected_variant_contract(contract, selected_marker_ids):
    """Retain original-column quota and penalty implications for this selection."""
    selected = set(selected_marker_ids)
    aliases = []
    for group in contract['exact_alias_groups']:
        retained = [member for member in group['members'] if member in selected]
        if retained:
            aliases.append({'pattern_sha256': group['pattern_sha256'],
                'source_members': group['members'], 'selected_members': retained,
                'selected_column_slots': len(retained),
                'ridge_total_prior_variance_multiplier_for_selected_aliases': len(retained)})
    return {'feature_unit': 'original_variant_column',
        'selected_original_column_n': len(selected_marker_ids),
        'selected_unique_raw_training_pattern_n': len({contract['member_pattern_sha256'][member] for member in selected_marker_ids}),
        'selected_exact_alias_groups': aliases,
        'diagnostic_changes_model': False}


def implementation_fingerprint(entrypoints, root=None):
    """Hash static local Python import closure, entry scripts and dependency locks.

    A static closure intentionally includes local imports in optional branches;
    it identifies source available to the procedure, not a runtime call trace.
    """
    base = Path(root) if root is not None else Path(__file__).resolve().parent
    base = base.resolve()
    graph=json.loads((base/'native_imports.json').read_bytes())
    queue=[Path(name).with_suffix('.so').as_posix() for name in entrypoints]+[Path(__file__).name]
    visited={};missing=[]
    while queue:
        name=queue.pop()
        if name in visited:continue
        path=(base/name).resolve()
        if not path.is_relative_to(base):raise ValueError('Implementation entry is outside the native package')
        if not path.is_file():
            missing.append(name);continue
        visited[name]=hashlib.sha256(path.read_bytes()).hexdigest()
        queue.extend(graph.get(name,[]))
    if missing:
        raise ValueError('Implementation fingerprint entries missing: ' + ', '.join(sorted(set(missing))))
    locks = {}
    for pattern in ('requirements*.lock', 'requirements*.txt', 'runtime*.lock.json'):
        for path in base.glob(pattern):
            locks[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    sources = dict(sorted(visited.items())); locks = dict(sorted(locks.items()))
    identity = json.dumps({'source_sha256': sources, 'dependency_file_sha256': locks}, sort_keys=True, separators=(',', ':')).encode('utf8')
    return {'schema': 'oryvia.prediction_implementation_fingerprint.v1',
        'scope': 'Installed native modules, static local import closure including optional branches, support module and root dependency/lock files; not external package binary hashes or runtime call tracing',
        'source_sha256': sources, 'dependency_file_sha256': locks,
        'implementation_sha256': hashlib.sha256(identity).hexdigest(),
        'runtime_versions': {'python': platform.python_version(),
            'implementation': platform.python_implementation(), 'numpy': np.__version__, 'scipy': scipy.__version__}}

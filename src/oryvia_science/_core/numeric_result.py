"""Output boundary: preserve binary64 values and distinguish non-finite states.

This module changes representation, never imputes data or infers a statistical
cause from NaN/Infinity. RFC 8259 does not allow these three numeric values.
Paths in the additive receipt use RFC 6901 JSON Pointer escaping.
"""
from __future__ import annotations
import math
from pathlib import Path


def legacy_json_value(value):
    """Keep the key and null conventions of existing method-specific exports."""
    import numpy as np

    def convert(item):
        if isinstance(item, np.ndarray):
            return convert(item.tolist())
        if isinstance(item, np.generic):
            return convert(item.item())
        if isinstance(item, dict):
            return {str(key): convert(child) for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [convert(child) for child in item]
        if isinstance(item, float) and not math.isfinite(item):
            return None
        return item

    return convert(value)


def legacy_json_value_inplace(value):
    """legacy_json_value without copies: the given dict or list is converted in place (same output).

    Only applies when every key is a string, where the key conversion is the identity; otherwise the
    copying conversion is returned.
    """
    import numpy as np
    if isinstance(value, dict) and not all(isinstance(key, str) for key in value):
        return legacy_json_value(value)
    if not isinstance(value, (dict, list)):
        return legacy_json_value(value)

    def convert(item):
        if isinstance(item, np.ndarray):
            return convert(item.tolist())
        if isinstance(item, np.generic):
            return convert(item.item())
        if isinstance(item, dict):
            for key in list(item):
                item[key] = convert(item[key])
            return item
        if isinstance(item, (list, tuple)):
            if isinstance(item, list):
                for position in range(len(item)):
                    item[position] = convert(item[position])
                return item
            return [convert(child) for child in item]
        if isinstance(item, float) and not math.isfinite(item):
            return None
        return item

    return convert(value)


def result_document(value, inplace=False):
    """Return a JSON-safe result with a receipt for non-finite numeric values.

    Existing null remains null. Existing finite floats are never rounded. An
    upstream numerical state, such as an analytically infinite confidence-set
    endpoint, must still be interpreted from that method's own state fields.

    inplace=True converts the given object itself and returns it (no second copy of a large result).
    The output is the same either way: a container reached twice (shared by reference) gets the same
    entries and the same states at each of its paths, replayed from its first conversion.
    """
    if not isinstance(value, dict):
        raise TypeError('Scientific result must be an object')
    states, log, done = {}, [], {}

    def record(path, state):
        states[path] = state
        log.append((path, state))

    def replay(origin, recorded, path):
        for old_path, state in recorded:
            record(path + old_path[len(origin):], state)

    def convert(x, path):
        if hasattr(x, 'tolist'):
            return convert(x.tolist(), path)
        if inplace and isinstance(x, (dict, list)) and id(x) in done:
            origin, recorded, kept = done[id(x)]
            replay(origin, recorded, path)
            return x
        if isinstance(x, dict):
            if any(not isinstance(k, str) for k in x):
                raise TypeError('Result keys must be strings to preserve identity')
            if inplace:
                start = len(log)
                for k in list(x):
                    x[k] = convert(x[k], path+'/'+k.replace('~', '~0').replace('/', '~1'))
                done[id(x)] = (path, log[start:], x)
                return x
            return {k: convert(v, path+'/'+k.replace('~', '~0').replace('/', '~1')) for k, v in x.items()}
        if isinstance(x, list) and inplace:
            start = len(log)
            for position in range(len(x)):
                x[position] = convert(x[position], path+'/'+str(position))
            done[id(x)] = (path, log[start:], x)
            return x
        if isinstance(x, (list, tuple)):
            return [convert(v, path+'/'+str(i)) for i, v in enumerate(x)]
        if isinstance(x, float) and not math.isfinite(x):
            record(path, 'nan' if math.isnan(x) else ('positive_infinity' if x > 0 else 'negative_infinity'))
            return None
        if isinstance(x, Path):
            return str(x)
        return x
    clean = convert(value, '')
    if states:
        if '_numeric_representation' in value:
            raise ValueError('Cannot overwrite an existing numeric representation receipt')
        clean['_numeric_representation'] = {
            'schema': 'oryvia.numeric_representation.v1',
            'nonfinite_by_pointer': states,
            'interpretation': 'These numeric states are not measurement missingness or biological zero; consult method-specific status fields.',
            'finite_numbers': 'Unrounded binary64; display formatting is separate.'}
    return clean


def scientific_cell(value):
    """Seventeen significant digits round-trip a finite binary64 TSV value.

    Integer counts/IDs remain integers; missingness remains an empty field.
    A nonfinite scalar is unavailable, never zero. Result JSON carries states.
    """
    if hasattr(value, 'item'):
        value = value.item()
    if value is None:
        return ''
    if isinstance(value, float):
        return format(value, '.16e') if math.isfinite(value) else ''
    return value

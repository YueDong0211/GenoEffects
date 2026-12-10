"""Scientific request decoding with explicit nonrepresentable numbers.

Finite JSON floats retain the normal binary64 representation. A nonzero
decimal token must never silently become zero before numerical validation.
String identifiers and integer tokens retain the standard JSON semantics.
"""
from __future__ import annotations
import json
import math
import re
from fractions import Fraction
from numbers import Real


def _float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError('JSON number exceeds finite binary64 arithmetic: ' + token[:80])
    if value == 0.0:
        mantissa = token.lower().split('e', 1)[0]
        if any(c in '123456789' for c in mantissa):
            raise ValueError('Nonzero JSON number underflows binary64 to zero: ' + token[:80])
    return value


def _constant(token):
    raise ValueError('JSON scientific input rejects non-finite values; use explicit null for missing data: ' + token)


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key would overwrite an input or setting: ' + key[:80])
        result[key] = value
    return result


def loads(body):
    return json.loads(body, parse_float=_float, parse_constant=_constant, object_pairs_hook=_object)


def finite_scalar(value, label='value'):
    """Parse an explicitly numerical field, not a genotype call or identifier.

    Decimal/e notation is converted directly without constructing giant powers.
    Integer ratios have bounded token size and retain the raw token in the
    owning request/provenance; the fitting array uses finite binary64.
    """
    if isinstance(value,bool) or value is None:
        raise ValueError(label+' requires a finite numeric value, not missing/boolean')
    if isinstance(value,str):
        token=value.strip()
        if not token or len(token)>512:raise ValueError(label+' numeric token is empty or too long')
        if re.fullmatch(r'[+-]?\d+/[+-]?\d+',token):
            try:
                n,d=token.split('/');exact=Fraction(int(n),int(d));number=float(exact)
            except (ValueError,ZeroDivisionError,OverflowError):raise ValueError(label+' fraction is invalid or outside finite range') from None
            if exact and number==0:raise ValueError(label+' nonzero fraction underflows binary64')
        elif re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',token):
            number=_float(token)
        else:raise ValueError(label+' needs decimal/e notation or an integer ratio')
    elif isinstance(value,Real):
        try:number=float(value)
        except OverflowError:raise ValueError(label+' exceeds finite binary64 range') from None
    else:raise ValueError(label+' must be numeric')
    if not math.isfinite(number):raise ValueError(label+' must be finite')
    return number

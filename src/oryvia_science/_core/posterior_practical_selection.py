"""Conditional selection of favourable effects exceeding declared magnitudes.

Uses saved marginal probabilities, without a new fit or an independence
assumption. The error event for the fixed favourable claim B > delta is
B <= delta, including boundary atoms. No frequentist FDR guarantee is inferred.
"""
from __future__ import annotations

from fractions import Fraction
import math


def parse_selection_config(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != {'max_expected_false_fraction'}:
        raise ValueError('practical_selection requires only max_expected_false_fraction')
    risk = value['max_expected_false_fraction']
    if isinstance(risk, bool) or not isinstance(risk, (int, float)) or not math.isfinite(risk) or not 0 < risk < 1:
        raise ValueError('max_expected_false_fraction must be a finite number in (0,1)')
    return {'max_expected_false_fraction': float(risk)}


def select_practical_claims(rows, config):
    """Annotate a complete resolved family, retaining exact-risk tie blocks.

    All risks are sorted once. Dyadic rational accumulation gives exact prefix
    comparisons for the supplied floating-point risks; it does not certify the
    upstream posterior probabilities. Complexity is O(J log J), not J-squared.
    """
    cfg = parse_selection_config(config)
    if cfg is None:
        return None
    eligible = []
    for row in rows:
        if any(not isinstance(row.get(k), str) or not row[k].strip() or row[k]=='not_reported' for k in ('unit','scale','estimand')):
            row['practical_claim'] = {'eligible': False, 'selected': False,
                                      'reason': 'explicit_unit_scale_and_estimand_required'}
            continue
        if row['delta'] <= 0:
            row['practical_claim'] = {'eligible': False, 'selected': False,
                                      'reason': 'positive_practical_threshold_required'}
            continue
        masses = [row[k] for k in ('mass_below_negative_delta', 'mass_within_delta', 'mass_above_delta')]
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in masses) or abs(math.fsum(masses)-1) > 16*math.ulp(1.):
            raise ValueError('Invalid saved practical-effect probability partition')
        # Direct wrong-or-small mass retains extreme risk that 1 - P(B>delta)
        # would round to zero. Boundary atoms are in the middle range.
        risk = min(1., math.fsum(masses[:2]))
        row['practical_claim'] = {'eligible': True, 'selected': False,
            'local_false_or_small_probability': risk, 'event': 'B <= delta'}
        eligible.append((risk, row))
    eligible.sort(key=lambda pair: pair[0])
    budget = Fraction.from_float(cfg['max_expected_false_fraction'])
    total = Fraction(0)
    selected_n = 0
    start = 0
    while start < len(eligible):
        end = start + 1
        risk = eligible[start][0]
        while end < len(eligible) and eligible[end][0] == risk:
            end += 1
        total += Fraction.from_float(risk) * (end-start)
        prefix_risk = float(total/end)
        for _, row in eligible[start:end]:
            row['practical_claim']['tie_complete_prefix_expected_false_fraction'] = prefix_risk
            row['practical_claim']['tie_complete_prefix_n'] = end
        if total <= budget*end:
            selected_n = end
        start = end
    for _, row in eligible[:selected_n]:
        row['practical_claim']['selected'] = True
    expected_false_n = math.fsum(risk for risk, _ in eligible[:selected_n])
    return {
        'status': 'computed' if eligible else 'unavailable',
        **cfg, 'candidate_n': len(rows), 'eligible_n': len(eligible),
        'excluded_n': len(rows)-len(eligible),
        'zero_threshold_excluded_n': sum(r['practical_claim'].get('reason')=='positive_practical_threshold_required' for r in rows),
        'metadata_excluded_n': sum(r['practical_claim'].get('reason')=='explicit_unit_scale_and_estimand_required' for r in rows),
        'selected_n': selected_n,
        'expected_false_claim_n': expected_false_n,
        'expected_false_fraction': float(sum((Fraction.from_float(q) for q, _ in eligible[:selected_n]), Fraction(0))/selected_n) if selected_n else None,
        'expected_missed_favourable_n': math.fsum(row['mass_above_delta'] for _, row in eligible[selected_n:]),
        'claim': 'B > delta on the saved favourable-effect scale',
        'error_event': 'B <= delta, including boundary atoms',
        'selection_rule': 'largest ascending-risk prefix ending at a complete exact-risk tie block within the declared mean-risk budget',
        'arithmetic': 'exact dyadic prefix comparisons of represented local risks; upstream probabilities remain floating-point approximations',
        'risk_scope': 'conditional on saved fitted posterior and hyperparameters, separately in this resolved family',
        'family_scope': 'all positive-delta eligible deduplicated posterior candidates before rank-interval numerical exclusions; no display-limit or top-k truncation',
        'no_selection_meaning': 'expected_false_fraction is undefined for an empty set, not evidence of zero error',
        'independence_required': False, 'frequentist_fdr_control_established': False,
        'causal_or_mechanistic_claim': False, 'model_refitted': False,
    }

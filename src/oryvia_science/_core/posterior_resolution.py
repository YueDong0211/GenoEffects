"""Simultaneous effect rank ranges from saved marginal Gaussian mixtures.

The union bound requires no independence assumption. Components are already on
the saved favourable-effect scale: direction is a grouping label, not another
sign transformation. This module does not refit or alter the source ranking.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
import math

import numpy as np
from scipy.special import log_ndtr, logsumexp
from posterior_numeric import normal_central_band, _mixture_tail_root, normal_standardized_difference
from posterior_practical_selection import parse_selection_config, select_practical_claims

SCHEMA = "oryvia.posterior_resolution.v1"
MAX_ROWS = 50000
MAX_COMPONENTS_PER_ROW = 4096
MAX_TOTAL_COMPONENTS = 2000000
FAMILY_FIELDS = ("trait", "source_model", "posterior_model", "direction", "unit",
                 "scale", "estimand", "ranking_identity_tier")
REFERENCES = [
    {"id": "RankRegions2020", "title": "A Joint Confidence Region for an Overall Ranking of Populations",
     "doi": "10.1111/rssc.12402", "url": "https://doi.org/10.1111/rssc.12402",
     "supports": "Simultaneous parameter intervals induce possible rank sets. Here the interval-order construction uses saved marginal posterior bands and retains arbitrary tie orderings."},
    {"id": "ShenLouis1998", "title": "Triple-goal estimates in two-stage hierarchical models",
     "doi": "10.1111/1467-9868.00135", "url": "https://doi.org/10.1111/1467-9868.00135",
     "supports": "Effect estimation and ranking have distinct objectives. The bands here are a direct union-bound construction."},
    {"id": "Urbut2019", "title": "Flexible statistical methods for estimating and testing effects in genomic studies with multiple conditions",
     "doi": "10.1038/s41588-018-0268-8", "url": "https://doi.org/10.1038/s41588-018-0268-8",
     "supports": "Model-conditional posterior effect summaries under multivariate adaptive shrinkage."},
]
FORMULAS = [{'id': 'resolution.bands',
  'latex': 'L_j=Q_j(\\alpha/(2J)),\\quad U_j=Q_j(1-\\alpha/(2J))',
  'meaning': 'Equal allocation of family tail mass to exact saved marginal mixtures, including atoms.',
  'symbols': {'j,J': 'Eligible unique candidate and realized family size after metadata/status/mixture/quantile '
                     'checks and duplicate reconciliation; J is not the source row count or a top-N subset.',
              'alpha': 'Declared total posterior tail budget in (0,1) for this one family, default 0.05.',
              'Q_j': 'Quantile of the complete saved marginal Gaussian mixture, including zero-SD point atoms; not a '
                     'Normal approximation reconstructed from P values.',
              'L_j,U_j': 'Lower and upper equal-allocation marginal band endpoints using tail alpha/(2J). Numerical '
                         'tail roots are bracketed; unavailable quantiles are excluded and the remaining J/tails '
                         'recomputed.',
              'family': 'Same trait, source/posterior model, saved favorable direction, unit, scale, estimand and '
                        'ranking identity tier.'},
  'units': 'Effect B_j, quantiles and band endpoints use the same saved effect unit U. alpha and quantile tail '
           'budgets are dimensionless.',
  'assumptions': ['Complete saved marginal distributions and consistent family metadata are required; source '
                  'failure/convergence states are respected.',
                  'The full eligible unique family is retained before top_k display classification; failed/excluded '
                  'original candidates are not covered.',
                  'Hyperparameters and upstream empirical-Bayes/selection choices remain conditioned on. Equal '
                  'allocation is a declared conservative construction, not an optimized biological threshold.'],
  'reference_urls': ['https://doi.org/10.1111/rssc.12402', 'https://doi.org/10.1038/s41588-018-0268-8']},
 {'id': 'resolution.coverage',
  'latex': 'P(\\cap_{j=1}^{J}\\{L_j\\le B_j\\le U_j\\}\\mid D,m)\\ge1-\\alpha',
  'meaning': 'The union bound holds for any joint distribution with these marginals; independence is not assumed.',
  'symbols': {'B_j,D,m': 'Saved favorable-scale effect for eligible candidate j, observed data and fixed fitted '
                         'posterior/hyperparameter model m.',
              'J,L_j,U_j': 'Realized compatible family size and its closed marginal bands with tail alpha/(2J).',
              'intersection': 'Simultaneous event that every effect in this family lies in its band.',
              '1-alpha': 'Lower bound from summing marginal tail probabilities; arbitrary dependence among effects '
                         'is allowed.',
              'posterior_scope': 'A statement conditional on compatible saved marginals, not a generated joint '
                                 'posterior, top-k probability or across-family guarantee.'},
  'units': 'Effects and endpoints have the saved common U; event probabilities and alpha are dimensionless.',
  'assumptions': ['Each exact marginal band has tail mass no greater than alpha/J, including atom boundary '
                  'conventions.',
                  'No independence or arbitrary joint-correlation estimate is assumed; the union bound applies to '
                  'any joint law with these marginals.',
                  'This is conditional posterior coverage for the realized eligible family, not frequentist '
                  'repeated-sampling coverage, causal validity or recovery of unmodelled selection uncertainty.'],
  'reference_urls': ['https://doi.org/10.1111/rssc.12402', 'https://doi.org/10.1038/s41588-018-0268-8']},
 {'id': 'resolution.ranks',
  'latex': 'r_i^{\\rm best}=1+\\sum_{j\\ne i}{\\bf1}(L_j>U_i),\\quad r_i^{\\rm worst}=J-\\sum_{j\\ne '
           'i}{\\bf1}(U_j<L_i)',
  'meaning': 'Strict dominance bounds every tie ordering consistent with the simultaneous bands.',
  'symbols': {'i,j,J': 'Candidate i, another candidate j and full eligible unique family size; rank one is largest '
                       'saved favorable effect.',
              'L_j,U_j': 'Simultaneous band endpoints in the identical family unit and favorable orientation; '
                         'direction is a grouping label, not another sign multiplication.',
              'r_i_best': 'One plus the count of candidates whose lower band is strictly above i upper band.',
              'r_i_worst': 'J minus the count of candidates whose upper band is strictly below i lower band.',
              'strict_comparison': 'Strict >/< retains all possible tie orderings. Overlapping bands need not imply '
                                   'equal effects.',
              'top_k': 'User display/selection budget; certain_top_k means worst rank<=top_k and possible_top_k '
                       'means best rank<=top_k.'},
  'units': 'Ranks and counts are dimensionless; comparisons require common effect units, scale and estimand.',
  'assumptions': ['Logical rank bounds hold when all effects lie in the simultaneous bands; they do not supply '
                  'probabilities for each rank.',
                  'Mean-based ordering shown alongside bounds is descriptive and does not alter the saved source '
                  'ranking.',
                  'No top-N truncation, member-level attribution within an unidentified group or comparison across '
                  'incompatible families is allowed.'],
  'reference_urls': ['https://doi.org/10.1111/rssc.12402', 'https://doi.org/10.1111/1467-9868.00135']},
 {'id': 'resolution.practical',
  'latex': '(P(B<-\\delta),P(-\\delta\\le B\\le\\delta),P(B>\\delta))',
  'meaning': 'Three disjoint practical-effect states; at delta zero the middle state is exactly the atom at zero.',
  'symbols': {'B,delta': 'One saved favorable-scale effect and a finite nonnegative threshold in the same unit; '
                         'delta comes from saved metadata or a declared trait override.',
              'P(B<-delta)': 'Strict lower practical state, excluding any atom at -delta.',
              'P(-delta<=B<=delta)': 'Closed central practical state, including atoms on both boundaries; at delta=0 '
                                     'it is exactly the mass at zero.',
              'P(B>delta)': 'Strict upper favorable practical state, excluding any atom at delta.',
              'mixture': 'All saved positive-weight Gaussian components and point atoms; probabilities are evaluated '
                         'from those components rather than inferred from significance.',
              'default_delta_zero': 'Zero is direction-only, not an estimated minimum biologically important effect. '
                                    'A positive threshold does not acquire a new unit across incompatible trait '
                                    'families.'},
  'units': 'B and delta have the saved effect unit U; three disjoint probabilities are dimensionless and sum to one '
           'within numerical tolerance.',
  'assumptions': ['A compatible complete saved marginal distribution and explicit favorable orientation are '
                  'required.',
                  'Biological importance of a positive delta needs study rationale; this module does not discover a '
                  'universal threshold.',
                  'These are posterior effect-state probabilities, distinct from frequentist P values, causal '
                  'effects and any optional selected-set decision rule.'],
  'reference_urls': ['https://doi.org/10.1038/s41588-018-0268-8', 'https://doi.org/10.1111/1467-9868.00135']}]


def _canonical(value):
    """Stable hash representation; non-finite source numbers remain distinguishable."""
    if isinstance(value, np.ndarray):
        return _canonical(value.tolist())
    if isinstance(value, np.generic):
        return _canonical(value.item())
    if isinstance(value, dict):
        # Wall-clock fields ("seconds") are not part of a source digest; see effect_pipeline.digest.
        return {str(k): _canonical(v) for k, v in value.items() if str(k) != "seconds"}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return {"__oryvia_nonfinite_float__": repr(value)}
    return value


def input_digest(value):
    return hashlib.sha256(json.dumps(_canonical(value), ensure_ascii=False,
        sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(name + " must be a finite number")
    try:
        x = float(value)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(name + " must be a finite number") from None
    if not math.isfinite(x):
        raise ValueError(name + " must be a finite number")
    return x


def _text(value, default="not_reported"):
    if value is None:
        return default
    value = str(value).strip()
    return value or default


def _pick(sources, keys, default=None):
    for source in sources:
        for key in keys:
            value = source.get(key)
            if value is None or isinstance(value, str) and (not value.strip() or value.strip() == "not_reported"):
                continue
            return value, key
    return default, "default"


def _family_conflicts(raw, meta, kind):
    """Keep every explicit family declaration; absence never creates a conflict."""
    aliases = {
        "trait": ("trait", "strain"), "source_model": ("source_model",) if kind == "native" else ("source_model", "model"),
        "posterior_model": ("posterior_model", "model") if kind == "native" else ("posterior_model",),
        "direction": ("direction", "favorable_direction", "effect_direction"),
        "unit": ("unit", "trait_unit", "phenotype_unit") if kind == "native" else ("unit", "effect_unit", "trait_unit", "phenotype_unit"),
        "scale": ("scale", "scale_id", "effect_scale"),
        "estimand": ("estimand", "estimand_id", "effect_unit") if kind == "native" else ("estimand", "estimand_id"),
        "ranking_identity_tier": ("ranking_identity_tier", "identity_tier", "identity"),
    }
    conflicts = []
    for field, keys in aliases.items():
        declarations = []
        for label, source in (("component" if kind == "native" else "row", raw), ("pattern_row", meta)):
            for key in keys:
                value = _text(source.get(key), "")
                if value and value != "not_reported":
                    declarations.append({"source": label, "field": key, "value": value})
        if len({d["value"] for d in declarations}) > 1:
            conflicts.append({"field": field, "declarations": declarations})
    return conflicts


def gwas_comparison_contract(row, scope=None):
    """Preserve the declared test unit and contrast without inventing a locus.

    The free-text beta interpretation is used only if no explicit estimand was
    supplied. Encoding remains part of the estimand even when a generic label
    is shared across source models, because dominant and additive effects are
    different contrasts despite having the same phenotype unit.
    """
    scope = scope if isinstance(scope, dict) else {}
    unit = _text(_pick([row], ("hypothesis_unit",))[0], "")
    if not unit:
        if row.get("entity_type") == "pattern_summary" or row.get("marker_type") == "pattern":
            unit = "pattern"
        elif row.get("marker_type") == "variant":
            unit = "variant"
    encoding = _text(row.get("association_encoding"), "")
    base = _text(_pick([row], ("estimand", "estimand_id", "beta_interpretation"), scope.get("estimand"))[0])
    if base == "not_reported" and row.get("association_unit"):
        base = _text(row["association_unit"])
    estimand = base + ("; association_encoding=" + encoding if encoding else "")
    tier = _text(_pick([row], ("ranking_identity_tier", "identity_tier", "identity"), unit or None)[0])
    return {"hypothesis_unit": unit or None, "association_encoding": encoding or None,
            "estimand": estimand, "ranking_identity_tier": tier}


def _member_payload(sources, pattern, kind, hypothesis_unit):
    """Return lossless source members and stable IDs, never dict repr strings."""
    members, origin = _pick(sources, ("members", "hap_members"))
    errors = []
    if members is None:
        if kind == "gwas" and hypothesis_unit == "pattern":
            members = []
            errors.append("pattern_members_required")
        else:
            fallback = _pick(sources, ("hap", "hap_id"), pattern)[0]
            members = [fallback] if fallback else []
    if isinstance(members, str):
        members = [members]
    if not isinstance(members, (list, tuple)):
        return [], [], ["members_must_be_array"]
    records, identifiers, seen, identified_records = [], [], set(), {}
    for member in members:
        if isinstance(member, dict):
            identifier = _text(_pick([member], ("marker_id", "hap_id", "hap", "id"))[0], "")
            if not identifier:
                errors.append("member_identifier_required")
        elif isinstance(member, str):
            identifier = member.strip()
        else:
            identifier = ""
            errors.append("member_must_be_identifier_or_object")
        token = input_digest(member)
        if identifier in identified_records and identified_records[identifier] != token:
            errors.append("conflicting_member_metadata")
        if identifier:
            identified_records[identifier] = token
        if token not in seen:
            records.append(copy.deepcopy(member)); seen.add(token)
        if identifier and identifier not in identifiers:
            identifiers.append(identifier)
    if kind == "gwas" and hypothesis_unit == "pattern":
        if not identifiers:
            errors.append("pattern_members_required")
        count, _ = _pick(sources, ("member_count",))
        if count is not None and (isinstance(count, bool) or not isinstance(count, (int, float)) or count != len(identifiers)):
            errors.append("member_count_does_not_match_members")
    return records, identifiers, sorted(set(errors))


class MarginalMixture:
    """Finite Gaussian mixture with exact atoms and log-tail quantiles."""

    def __init__(self, components):
        if not isinstance(components, dict):
            raise ValueError("exact_mixture_required")
        try:
            w, mu, sd = (np.asarray(components[k], dtype=float) for k in ("weights", "means", "sds"))
        except (KeyError, TypeError, ValueError):
            raise ValueError("exact_mixture_required") from None
        if not (w.ndim == mu.ndim == sd.ndim == 1 and len(w) == len(mu) == len(sd) and len(w)):
            raise ValueError("mixture_dimensions_invalid")
        if len(w) > MAX_COMPONENTS_PER_ROW:
            raise ValueError("mixture_component_limit_exceeded")
        if not (np.isfinite(w).all() and np.isfinite(mu).all() and np.isfinite(sd).all()) or np.any(w < 0) or np.any(sd < 0):
            raise ValueError("mixture_values_invalid")
        total = math.fsum(map(float, w))
        if not math.isclose(total, 1.0, rel_tol=1e-8, abs_tol=1e-10):
            raise ValueError("mixture_weights_not_normalized")
        # Remove only mathematical zero weights. Tiny positive weights matter in tails.
        positive = w > 0
        self.w, self.mu, self.sd = w[positive] / total, mu[positive].copy(), sd[positive].copy()
        self.logw = np.log(self.w)
        self.continuous = self.sd > 0
        self.atoms = np.unique(self.mu[~self.continuous])
        self.input_weight_sum = total
        self.component_count = int(len(self.w))
        self.input_component_count = int(len(w))
        self.mean = math.fsum(float(a) * float(b) for a, b in zip(self.w, self.mu))
        if not math.isfinite(self.mean):
            raise ValueError("mixture_mean_outside_float_range")

    def log_tail(self, x, *, upper=False, strict=False):
        """CDF or survival. upper=False: <= by default; upper=True: > by default."""
        keep = self.continuous
        z = normal_standardized_difference(float(x),self.mu[keep],self.sd[keep])
        terms = list(self.logw[keep] + log_ndtr(-z if upper else z))
        atoms = ~keep
        if upper:
            mask = self.mu[atoms] >= x if strict else self.mu[atoms] > x
        else:
            mask = self.mu[atoms] < x if strict else self.mu[atoms] <= x
        terms.extend(self.logw[atoms][mask])
        return float(logsumexp(terms)) if terms else -math.inf

    def tail_quantile(self, tail, *, upper=False):
        """Q(tail) or Q(1-tail), without forming a rounded 1-tail probability."""
        tail = _number(tail, "tail")
        return _mixture_tail_root(tail, self.w, self.mu, self.sd, self.atoms,
                                  upper=upper)

    def practical_mass(self, delta):
        delta = _number(delta, "delta")
        if delta < 0:
            raise ValueError("delta must be nonnegative")
        below = math.exp(self.log_tail(-delta, strict=True))
        above = math.exp(self.log_tail(delta, upper=True))
        pieces = [float(w) for w, m, s in zip(self.w, self.mu, self.sd) if s == 0 and -delta <= m <= delta]
        if delta > 0:
            keep = self.continuous
            pieces.extend(map(float,self.w[keep]*normal_central_band(self.mu[keep],self.sd[keep],delta)))
        middle = math.fsum(pieces)
        masses = [min(1., max(0., value)) for value in (below, middle, above)]
        return dict(zip(("mass_below_negative_delta", "mass_within_delta", "mass_above_delta"), masses))


def _flag_state(value):
    """Read explicit status flags without Python truthiness or null coercion."""
    if value is None:
        return "NOT_REPORTED"
    if isinstance(value, (bool, np.bool_)):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float, np.integer, np.floating)):
        if value == 1:
            return "TRUE"
        if value == 0:
            return "FALSE"
        return "INVALID_FLAG"
    if isinstance(value, str):
        value = value.strip().lower()
        if value in ("true", "1"):
            return "TRUE"
        if value in ("false", "0"):
            return "FALSE"
        if value in ("", "none", "null", "unknown", "not_reported"):
            return "NOT_REPORTED"
    return "INVALID_FLAG"


def _status_reasons(sources, posterior_model):
    reasons = []
    for label, source in sources:
        for key in ("status", "posterior_status", "strength_rank_status", "exact_rank_status", "rank_status", "ranking_status"):
            value = source.get(key)
            if isinstance(value, dict):
                value = value.get("status")
            if value is None:
                continue
            code = str(value).upper()
            bad = any(s in code for s in ("WITHHELD", "PENDING", "NOT_CONVERGED", "UNRESOLVED", "FAILED", "ERROR", "INVALID", "UNAVAILABLE", "NOT_ESTIMABLE", "NONESTIMABLE", "SKIP", "ALIAS_NONIDENTICAL", "NOT_FOUND"))
            # Native EM-specific diagnostics concern EM, not the SIMPLE setting.
            if "EM_" in code and posterior_model.upper() != "EM" and key == "posterior_status":
                bad = False
            if key == "status" and code not in ("OK", "COMPLETE", "COMPLETED", "SUCCESS", "PASSED", "READY", "VALID", "MATCHED_COMPLETE_POSTERIOR", "EFFECT_SE_AVAILABLE"):
                bad = True
            if bad:
                reasons.append(label + "." + key + ":" + code)
        flag_keys = ("converged", "optimizer_converged", "posterior_converged",
                     "rank_eligible", "ranking_eligible", "eligible_for_ranking", "posterior_ready")
        if posterior_model.upper() == "EM":
            flag_keys += ("native_em_converged",)
        for key in flag_keys:
            if key in source:
                state = _flag_state(source[key])
                if state != "TRUE":
                    reasons.append(label + "." + key + ":" + state)
        for key in ("reason", "rank_reason", "strength_rank_reason", "exact_rank_reason"):
            if source.get(key) and "ALIAS_NONIDENTICAL" in str(source[key]).upper():
                reasons.append(label + "." + key + ":" + str(source[key]).upper())
    return sorted(set(reasons))


def _extract(result):
    """Yield component + metadata pairs, retaining their original row locations."""
    components = result.get("components", [])
    if components:
        if not isinstance(components, list):
            raise ValueError("components must be a list")
        rows = result.get("pattern_rows", [])
        if not isinstance(rows, list):
            raise ValueError("pattern_rows must be a list")
        lookup = defaultdict(list)
        for i, row in enumerate(rows):
            if isinstance(row, dict):
                lookup[(_text(row.get("pattern"), ""), _text(row.get("trait", row.get("strain")), ""))].append((i, row))
        found = set()
        for i, component in enumerate(components):
            if not isinstance(component, dict):
                yield {"raw": {}, "metadata": {}, "where": [{"source": "components", "index": i}], "kind": "native", "error": "component_must_be_object"}
                continue
            key = (_text(component.get("pattern"), ""), _text(component.get("trait", component.get("strain")), ""))
            matches = lookup.get(key, [])
            found.add(key)
            yield {"raw": component, "metadata": matches[0][1] if len(matches) == 1 else {},
                   "where": [{"source": "components", "index": i}] + [{"source": "pattern_rows", "index": j} for j, _ in matches],
                   "kind": "native", "error": "ambiguous_pattern_metadata" if len(matches) > 1 else None}
        for key, matches in lookup.items():
            if key not in found:
                for i, row in matches:
                    # A pattern-trait pair that is not estimable has no posterior by design; it is
                    # reported as non_estimable, not as a failure. An estimable pair without its
                    # posterior is still exact_mixture_required (a numerical or coverage failure).
                    error = "exact_mixture_required" if row.get("status") == "OK" else "non_estimable"
                    yield {"raw": {}, "metadata": row, "where": [{"source": "pattern_rows", "index": i}], "kind": "native", "error": error}
        return
    rows = result.get("rows", result.get("posterior_rows", result.get("pattern_rows", [])))
    if not isinstance(rows, list):
        raise ValueError("posterior rows must be a list")
    for i, row in enumerate(rows):
        yield {"raw": row if isinstance(row, dict) else {}, "metadata": {},
               "where": [{"source": "rows", "index": i}], "kind": "gwas",
               "error": None if isinstance(row, dict) else "row_must_be_object"}


def analyze_resolution(saved_result, config=None):
    """Return auditable plain JSON rank bands from complete saved marginal mixtures.

    Config: alpha in (0,1), positive-integer top_k (budget), optional actual
    trait names, and finite nonnegative delta_by_trait overrides. The source
    family is never truncated to a top-N list. Unknown config keys are ignored
    because the caller may pass a shared workstation configuration.
    """
    if not isinstance(saved_result, dict):
        raise ValueError("saved_result must be an object")
    cfg = {} if config is None else dict(config)
    practical_selection = parse_selection_config(cfg.get("practical_selection"))
    alpha = _number(cfg.get("alpha", .05), "alpha")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0,1)")
    top_k = cfg.get("top_k", 10)
    if isinstance(top_k, (bool, np.bool_)) or not isinstance(top_k, (int, np.integer)) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    top_k = int(top_k)
    overrides = cfg.get("delta_by_trait", {})
    if not isinstance(overrides, dict):
        raise ValueError("delta_by_trait must be an object")
    overrides = {_text(k, ""): _number(v, "delta_by_trait") for k, v in overrides.items()}
    if any(v < 0 for v in overrides.values()):
        raise ValueError("delta_by_trait must be nonnegative")
    source_hash = input_digest(saved_result)
    extracted = list(_extract(saved_result))
    if len(extracted) > MAX_ROWS:
        raise ValueError(f"At most {MAX_ROWS} saved posterior rows can be resolved in one request; no rows were truncated")
    actual_traits = {_text(_pick([x["raw"], x["metadata"]], ("trait", "strain"), "")[0], "") for x in extracted} - {""}
    traits = cfg.get("traits")
    if traits is None or traits == []:
        selected_traits = actual_traits
    else:
        if not isinstance(traits, (list, tuple)) or any(not isinstance(t, str) for t in traits):
            raise ValueError("traits must be a list of actual trait names")
        if len(set(traits)) != len(traits) or not set(traits) <= actual_traits:
            raise ValueError("traits must be unique and present in the source")
        selected_traits = set(traits)
    if not set(overrides) <= actual_traits:
        raise ValueError("delta_by_trait contains a trait absent from the source")

    methods = saved_result.get("methods") if isinstance(saved_result.get("methods"), dict) else {}
    scope = saved_result.get("scope") if isinstance(saved_result.get("scope"), dict) else {}
    families, excluded, skipped = defaultdict(list), [], []
    total_components = 0
    # Pass the entire source to the status reader: narrowing this dictionary can
    # silently discard a newer eligibility or convergence flag.
    source_status = saved_result
    upstream_states = saved_result.get("resolution_upstream_statuses", [])
    if not isinstance(upstream_states, list) or any(not isinstance(s, dict) for s in upstream_states):
        raise ValueError("resolution_upstream_statuses must be a list of source status objects")
    priors = saved_result.get("priors", {})

    for item in extracted:
        raw, meta, kind = item["raw"], item["metadata"], item["kind"]
        sources = [raw, meta]
        trait = _text(_pick(sources, ("trait", "strain"), "")[0], "")
        if trait and trait not in selected_traits:
            skipped.append({"trait": trait, "source_row_indices": item["where"], "reason": "trait_not_selected"})
            continue
        contract = gwas_comparison_contract(raw, scope) if kind == "gwas" else {}
        pattern = _text(_pick(sources, ("pattern", "pattern_id", "marker_id", "hap_id", "hap"), "")[0], "")
        posterior_model = _text(_pick(sources, ("posterior_model", "model") if kind == "native" else ("posterior_model",), "single_trait_EB" if kind == "native" else None)[0])
        source_model = _text(_pick(sources, ("source_model",) if kind == "native" else ("source_model", "model"), methods.get("association"))[0])
        direction = _text(_pick(sources, ("direction", "favorable_direction", "effect_direction"))[0])
        unit_keys = ("unit", "trait_unit", "phenotype_unit") if kind == "native" else ("unit", "effect_unit", "trait_unit", "phenotype_unit")
        unit = _text(_pick(sources, unit_keys)[0])
        scale = _text(_pick(sources, ("scale", "scale_id", "effect_scale"), "saved_trait_scale" if kind == "native" else None)[0])
        estimand = _text(_pick(sources, ("estimand", "estimand_id", "effect_unit") if kind == "native" else ("estimand", "estimand_id"), scope.get("estimand"))[0])
        tier = _text(_pick(sources, ("ranking_identity_tier", "identity_tier", "identity"))[0])
        if kind == "gwas":
            estimand, tier = contract["estimand"], contract["ranking_identity_tier"]
        metadata = dict(zip(FAMILY_FIELDS, (trait, source_model, posterior_model, direction, unit, scale, estimand, tier)))
        members, member_ids, member_errors = _member_payload(sources, pattern, kind, contract.get("hypothesis_unit"))
        source_ids = list(dict.fromkeys(_text(s.get("id"), "") for s in sources if _text(s.get("id"), "")))
        row = {"row_id": "candidate_" + input_digest({"family": metadata, "pattern": pattern}),
               "source_row_id": source_ids[0] if source_ids else None, "source_row_ids": source_ids,
               "pattern": pattern, "hap_members": member_ids, "members": members,
               "source_row_indices": item["where"], **metadata}
        for field in ("hypothesis_unit", "association_encoding", "beta_interpretation", "association_unit",
                      "entity_type", "marker_type", "pattern_id", "independent_test_id", "member_count"):
            value = raw.get(field, meta.get(field))
            if value is not None:
                row[field] = copy.deepcopy(value)
        for key in ("carriers", "n", "effect_allele", "other_allele", "marker_type", "coding", "rank", "posterior_effect_rank"):
            value = raw.get(key, meta.get(key))
            if isinstance(value, (str, bool, int)) or isinstance(value, float) and math.isfinite(value):
                row["source_" + key] = value
        reasons = ([item["error"]] if item["error"] else []) + member_errors
        if kind == "gwas":
            unit_declarations = {value for value in (raw.get("hypothesis_unit"), raw.get("marker_type"),
                "pattern" if raw.get("entity_type") == "pattern_summary" else "variant" if raw.get("entity_type") == "variant_summary" else None) if value in ("variant", "pattern")}
            if len(unit_declarations) > 1:
                reasons.append("conflicting_candidate_unit")
        if kind == "gwas" and contract.get("hypothesis_unit") == "pattern":
            identifiers = {_text(raw.get(k), "") for k in ("pattern", "pattern_id", "marker_id")} - {""}
            if len(identifiers) > 1:
                reasons.append("conflicting_pattern_identifier")
                row["source_candidate_identifiers"] = {k: raw[k] for k in ("pattern", "pattern_id", "marker_id") if k in raw}
            if raw.get("hypothesis_unit") not in (None, "pattern") or raw.get("marker_type") not in (None, "pattern"):
                reasons.append("conflicting_candidate_unit")
        conflicts = _family_conflicts(raw, meta, kind)
        if conflicts:
            row["metadata_conflicts"] = conflicts
            reasons.extend("conflicting_family_metadata:" + c["field"] for c in conflicts)
        if not trait or not pattern:
            reasons.append("candidate_and_trait_required")
        if direction not in ("lower", "higher"):
            reasons.append("explicit_favourable_direction_required")
        if kind == "gwas" and posterior_model == "not_reported":
            reasons.append("posterior_model_required")
        states = [("source", source_status), ("row", meta), ("component" if kind == "native" else "row", raw)]
        states.extend((f"upstream_source[{i}]", state) for i, state in enumerate(upstream_states))
        if isinstance(priors, dict) and isinstance(priors.get(trait), dict):
            states.append(("prior", priors[trait]))
        elif isinstance(priors, list):
            states.extend(("prior", p) for p in priors if isinstance(p, dict) and p.get("trait") == trait and str(p.get("source_model", source_model)) == source_model)
        if posterior_model.upper() == "EM":
            receipts = list(priors.values()) if isinstance(priors, dict) else priors if isinstance(priors, list) else []
            for receipt in receipts:
                if not isinstance(receipt, dict):
                    continue
                if "error_covariance_em_converged" in receipt:
                    states.append(("EM_prior", {"converged": receipt["error_covariance_em_converged"]}))
                em_diagnostics = receipt.get("em_diagnostics")
                if isinstance(em_diagnostics, dict) and "converged" in em_diagnostics:
                    states.append(("EM_prior", em_diagnostics))
        reasons += _status_reasons(states, posterior_model)
        try:
            if trait in overrides:
                delta, delta_source = overrides[trait], "config.delta_by_trait"
            else:
                value, key = _pick([raw, raw.get("components", {}) if isinstance(raw.get("components"), dict) else {}, meta], ("delta",), 0.)
                delta, delta_source = _number(value, "delta"), "default_zero_direction_only" if key == "default" else "saved.delta"
            if delta < 0:
                raise ValueError("negative_delta")
            mixture = MarginalMixture(raw if kind == "native" else raw.get("components"))
            total_components += mixture.input_component_count
            if total_components > MAX_TOTAL_COMPONENTS:
                raise ValueError("total_component_limit_exceeded")
            row.update(mean=mixture.mean, delta=delta, delta_source=delta_source,
                       mixture_component_count=mixture.component_count,
                       mixture_weight_sum=mixture.input_weight_sum, **mixture.practical_mass(delta))
        except (ValueError, ArithmeticError) as exc:
            if str(exc) == "total_component_limit_exceeded":
                raise ValueError(f"At most {MAX_TOTAL_COMPONENTS} mixture components are supported per request; no rows were truncated") from None
            reasons.append(str(exc))
            mixture = None
        if reasons:
            diagnostic_keys = ("mean", "delta", "delta_source", "mass_below_negative_delta", "mass_within_delta", "mass_above_delta")
            excluded.append({**{k: v for k, v in row.items() if k not in diagnostic_keys},
                             "reason": reasons[0], "reasons": sorted(set(reasons)),
                             "diagnostics": {k: row[k] for k in diagnostic_keys if k in row}})
        else:
            row["_mixture"] = mixture
            row["_mixture_hash"] = input_digest(sorted(zip(mixture.w.tolist(), mixture.mu.tolist(), mixture.sd.tolist())))
            families[tuple(metadata[k] for k in FAMILY_FIELDS)].append(row)

    # A single positive threshold cannot acquire two different unit meanings.
    for trait, delta in overrides.items():
        if delta > 0 and len({(key[4], key[5]) for key in families if key[0] == trait}) > 1:
            raise ValueError("A positive delta_by_trait requires one unit and scale for that trait; run the incompatible groups separately")
        if practical_selection and delta > 0 and len({key[6] for key in families if key[0] == trait}) > 1:
            raise ValueError("A positive practical-selection delta_by_trait requires one estimand; retain each saved threshold or run the groups separately")

    groups, flat, duplicates, practical_families = [], [], [], []
    for key, records in sorted(families.items()):
        unique = defaultdict(list)
        for row in records:
            unique[row["pattern"]].append(row)
        retained = []
        for pattern, rows in sorted(unique.items()):
            signatures = {(r["_mixture_hash"], r["delta"]) for r in rows}
            if len(signatures) > 1:
                for row in rows:
                    excluded.append({k: v for k, v in row.items() if not k.startswith("_")} | {"reason": "conflicting_duplicate_candidate", "reasons": ["conflicting_duplicate_candidate"]})
                continue
            row = rows[0]
            if len(rows) > 1:
                row["source_row_indices"] = [loc for r in rows for loc in r["source_row_indices"]]
                row["source_row_ids"] = list(dict.fromkeys(value for r in rows for value in r["source_row_ids"]))
                row["hap_members"] = list(dict.fromkeys(m for r in rows for m in r["hap_members"]))
                member_records = {input_digest(m): m for r in rows for m in r["members"]}
                row["members"] = list(member_records.values())
                if "member_count" in row:
                    row["member_count"] = len(row["hap_members"])
                row["duplicate_source_count"] = len(rows)
                duplicates.append({"pattern": pattern, "metadata": dict(zip(FAMILY_FIELDS, key)), "source_count": len(rows)})
            retained.append(row)
        if not retained:
            continue
        metadata = dict(zip(FAMILY_FIELDS, key))
        group_id = "family_" + input_digest(metadata)[:16]
        # A valid probability claim must not disappear merely because a very
        # wide rank interval falls outside representable floating-point units.
        probability_rows = [{k: v for k, v in row.items() if not k.startswith('_')}
                            for row in retained] if practical_selection else []
        selection = select_practical_claims(probability_rows, practical_selection)
        if selection is not None:
            practical_families.append({'id': group_id, 'metadata': metadata,
                'practical_selection': selection, 'rows': probability_rows})
        claims = {r['row_id']: r['practical_claim'] for r in probability_rows}
        # A quantile failure excludes that row; recompute the complete remaining family.
        while retained:
            J = len(retained)
            tail = alpha / (2 * J)
            if tail <= 0:
                raise ValueError("alpha is below the representable tail probability for this family")
            valid = []
            for row in retained:
                try:
                    row["lower"] = row["_mixture"].tail_quantile(tail)
                    row["upper"] = row["_mixture"].tail_quantile(tail, upper=True)
                    if row["lower"] > row["upper"]:
                        raise ValueError("quantile_order_invalid")
                    valid.append(row)
                except (ValueError, ArithmeticError) as exc:
                    excluded.append({k: v for k, v in row.items() if not k.startswith("_")} | {"reason": "quantile_unavailable", "reasons": [str(exc)]})
            if len(valid) == len(retained):
                break
            retained = valid
        if not retained:
            continue
        metadata = dict(zip(FAMILY_FIELDS, key))
        group_id = "family_" + input_digest(metadata)[:16]
        lows = np.asarray(sorted(r["lower"] for r in retained))
        highs = np.asarray(sorted(r["upper"] for r in retained))
        means = np.asarray(sorted(r["mean"] for r in retained))
        output_rows = []
        for row in sorted(retained, key=lambda r: (-r["mean"], r["pattern"])):
            best = 1 + J - int(np.searchsorted(lows, row["upper"], side="right"))
            worst = J - int(np.searchsorted(highs, row["lower"], side="left"))
            clean = {k: v for k, v in row.items() if not k.startswith("_")}
            if clean['row_id'] in claims:
                clean['practical_claim'] = claims[clean['row_id']]
            clean.update(group_id=group_id, best_rank=best, worst_rank=worst,
                         rank_lower=best, rank_upper=worst,
                         posterior_mean_rank=1 + J - int(np.searchsorted(means, row["mean"], side="right")),
                         certain_top_k=worst <= top_k, possible_top_k=best <= top_k,
                         definitely_above_n=best - 1, definitely_below_n=J - worst)
            output_rows.append(clean)
        groups.append({"id": group_id, "metadata": metadata, "family_size": J,
                       "alpha": alpha, "simultaneous_credible_mass": 1 - alpha,
                       "marginal_tail_probability": tail, "top_k": top_k,
                       "top_k_effective": min(top_k, J), "rows": output_rows,
                       **({"practical_selection": selection} if selection is not None else {})})
        flat.extend(output_rows)

    if input_digest(saved_result) != source_hash:
        raise RuntimeError("Source result changed during posterior resolution")
    source_summary = {"input_sha256": source_hash, "input_unchanged": True,
                      "source_schema": _text(saved_result.get("schema"), "") or None,
                      "source_sha256": _text(saved_result.get("source_sha256"), "") or None,
                      "source_row_n": len(extracted), "ranked_unique_row_n": len(flat),
                      "excluded_row_n": len(excluded), "trait_filtered_row_n": len(skipped),
                      "family_n": len(groups), "input_component_n": total_components,
                      "duplicate_candidates_collapsed": duplicates,
                      "exclusion_counts": dict(Counter(x["reason"] for x in excluded)),
                      "posterior_scope": "marginal", "joint_posterior_generated": False,
                      "top_k_probability_computed": False,
                      "effect_orientation": "saved_favourable_components_no_additional_sign_transform",
                      "rank_scope": "all eligible unique candidates in each selected source family; no top-N truncation",
                      "coverage_scope": "conditional on each saved fitted posterior and its hyperparameters; per-family, not across families"}
    blocking_excluded = [x for x in excluded if x.get("reason") != "non_estimable"]
    return {"schema": SCHEMA, "schema_version": SCHEMA,
            "status": "complete" if flat and not blocking_excluded else "partial" if flat or any(g['practical_selection']['eligible_n'] for g in practical_families) else "unavailable",
            "non_estimable_n": sum(x["reason"] == "non_estimable" for x in excluded),
            "non_estimable_rule": "Pattern-trait pairs that are not estimable have no posterior by design and are listed with reason non_estimable. They do not make this step partial; only other exclusions (limits exceeded, numerical failure, unresolved coverage) do.",
            "groups": groups, "rows": flat, "excluded": excluded, "filtered": skipped,
            **({'practical_selection_families': practical_families} if practical_selection else {}),
            "formulas": FORMULAS + ([{"id": "resolution.practical_selection", "latex": r"q_j=P(B_j\le\delta_j\mid D),\quad E(\mathrm{FDP}_S\mid D)=|S|^{-1}\sum_{j\in S}q_j",
              "meaning": "For the realised nonempty selected set, conditional expected wrong-or-small fraction follows by linearity; no independence or frequentist FDR claim.",
              "symbols": {
                  "B_j,delta_j": "Saved favorable-scale effect and positive declared practical threshold for eligible unique candidate j, in one compatible unit/scale/estimand family.",
                  "D,m,q_j": "Observed data, fixed saved posterior/hyperparameter model and local wrong-or-small probability P(B_j<=delta_j|D,m), including any boundary atom.",
                  "S,|S|": "Realized nonempty selected candidate set conditional on the observed saved result and its size; empty-set expected fraction is undefined, not zero.",
                  "FDP_S": "Fraction of selected favorable claims B_j>delta_j that are wrong or too small. Its conditional expectation equals the average saved q_j by linearity.",
                  "selection_rule": "Largest ascending-risk prefix ending at a complete exact-risk tie block whose represented mean risk meets the declared max_expected_false_fraction budget.",
                  "family": "Positive-delta, explicit-unit/scale/estimand eligible deduplicated posterior candidates before numerical rank-band exclusions; this risk family is distinct from the later rank-band family J."},
              "units": "B_j and delta_j have common saved effect unit U; q_j, FDP and the declared mean-risk budget are dimensionless.",
              "assumptions": [
                  "Complete compatible saved marginal posterior state probabilities are required; direct wrong-or-small mass retains boundary atoms and avoids cancellation in 1-P(B>delta).",
                  "The identity conditions on the realized selected set and fitted model; no independence across candidate effects is required.",
                  "Exact dyadic prefix comparisons certify only the selection arithmetic on represented local risks, not upstream posterior accuracy or empirical calibration.",
                  "No frequentist FDR, causal/mechanistic validation, unmodeled selection recovery or across-family guarantee follows. Positive-threshold biological meaning remains study-specific."],
              "reference_urls": ["https://doi.org/10.1093/bioinformatics/bty895", "https://doi.org/10.1093/biostatistics/kxw041"]}] if practical_selection else []),
            "references": REFERENCES + ([{"id":"apeglmFSOS2019", "title":"Heavy-tailed prior distributions for sequence count data: removing the noise and preserving large differences", "doi":"10.1093/bioinformatics/bty895", "url":"https://doi.org/10.1093/bioinformatics/bty895", "supports":"False-sign-or-small posterior error as a magnitude-aware decision quantity; ORYVIA uses its saved mixtures, not apeglm fitting or its RNA-seq likelihood."},
              {"id":"ash2017", "title":"False discovery rates: a new deal", "doi":"10.1093/biostatistics/kxw041", "url":"https://doi.org/10.1093/biostatistics/kxw041", "supports":"Local posterior error and aggregate selected-set risk; current claims keep a fixed favourable direction and complete exact-risk ties."}] if practical_selection else []),
            "parameters": {"alpha": alpha, "top_k": top_k, "traits": sorted(selected_traits),
                           "delta_by_trait": overrides,
                           **({"practical_selection": practical_selection} if practical_selection else {}),
                           "alpha_origin": "reporting choice for family credible mass",
                           "top_k_origin": "user budget, not a significance threshold",
                           "delta_origin": "override, saved threshold, or explicit direction-only zero",
                           "family_fields": list(FAMILY_FIELDS),
                           "limits": {"rows": MAX_ROWS, "components_per_row": MAX_COMPONENTS_PER_ROW, "total_components": MAX_TOTAL_COMPONENTS}},
            "source_summary": source_summary}

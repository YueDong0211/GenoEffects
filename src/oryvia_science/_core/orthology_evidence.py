"""Bounds on the sequence evidence for pairwise orthology over a finite candidate tree space."""
from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from itertools import product
import math
from pathlib import Path

from orthology_trees import _newick, _RootedTree, _read_pairs_or_mapping, _reconcile


NEG_INF = -math.inf
LOG10 = math.log(10)
MAX_COUNT_VECTORS = 65_536  # Computational limit. Larger unequal-prior spaces return certified outer bounds.


def logadd(a, b):
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    high, low = max(a, b), min(a, b)
    return high + math.log1p(math.exp(low - high))


def logsum(values):
    total = NEG_INF
    for value in values:
        total = logadd(total, value)
    return total


def relative_log_weight(weight, anchor):
    # Separate the integer base-10 exponents before converting to float.
    # A common multiplier such as 10^1000000000 then cancels exactly.
    def mantissa(value):
        digits = value.as_tuple().digits
        return float(str(digits[0]) + "." + "".join(map(str, digits[1:18])))
    return (weight.adjusted() - anchor.adjusted()) * LOG10 + math.log(mantissa(weight) / mantissa(anchor))


def part_mass(log_weights, log_joint, indices):
    return (logsum(log_weights[i] for i in indices), logsum(log_joint[i] for i in indices))


def signature_and_states(tree, species, mapping, pairs, source):
    gene = _RootedTree(_newick(tree, source), source)
    mapped = _reconcile(gene, species, mapping)
    codes = [None] * len(gene.children)
    for label, node in gene.leaves.items():
        codes[node] = ("leaf", label)
    for i in reversed(range(len(codes))):
        if gene.children[i]:
            codes[i] = ("node", tuple(sorted(codes[j] for j in gene.children[i])))
    events = []
    for a, b in pairs:
        if a not in gene.leaves or b not in gene.leaves:
            events.append("M")
            continue
        node = gene.lca(gene.leaves[a], gene.leaves[b])
        children = gene.children[node]
        if len(children) != 2 or len(species.children[mapped[node]]) > 2:
            events.append("U")
        elif any(mapped[c] == mapped[node] for c in children):
            events.append("D")
        else:
            events.append("S")
    return codes[0], tuple(events)


def sorted_mass_prefix(indices, log_joint):
    prefix = [NEG_INF]
    for i in indices:
        prefix.append(logadd(prefix[-1], log_joint[i]))
    return prefix


def choices_for_weight_class(indices, log_weights, log_joint, log_like):
    order = sorted(indices, key=log_like.__getitem__)
    size = len(order)
    first = sorted_mass_prefix(order, log_joint)
    last = sorted_mass_prefix(reversed(order), log_joint)
    w = log_weights[order[0]]
    choices = []
    for k in range(size + 1):
        prior_in = w + math.log(k) if k else NEG_INF
        prior_out = w + math.log(size - k) if k < size else NEG_INF
        # For fixed prior mass, lower likelihoods in S minimise its Bayes factor.
        choices.append((prior_in, prior_out, first[k], last[size-k], last[k], first[size-k]))
    return choices


def log10_ratio(log_s_likelihood, log_d_likelihood):
    # Converting first keeps large, opposite log inputs representable in base 10.
    return log_s_likelihood / LOG10 - log_d_likelihood / LOG10


def compare_completions(states, weights, logw, logl):
    fixed_s = [i for i, s in enumerate(states) if s == "S"]
    fixed_d = [i for i, s in enumerate(states) if s == "D"]
    unknown = [i for i, s in enumerate(states) if s in ("U", "M")]
    by_weight = {}
    for i in unknown:
        by_weight.setdefault(weights[i], []).append(i)
    combinations = math.prod(len(group) + 1 for group in by_weight.values())
    n = len(states)
    info = dict(speciation_topologies=len(fixed_s), duplication_topologies=len(fixed_d),
                unresolved_topologies=states.count("U"), missing_topologies=states.count("M"),
                candidate_topologies=n, fixed_event=("fixed_speciation" if len(fixed_s) == n else
                 "fixed_duplication" if len(fixed_d) == n else None), unidentifiable_completion_possible=not fixed_s or not fixed_d,
                all_event_calls_unresolved=not fixed_s and not fixed_d,
                exact=True, bound_method="prior_weight_strata")
    if n < 2 or len(fixed_s) == n or len(fixed_d) == n:
        return None, None, info
    if all(x == logl[0] for x in logl):
        return 0.0, 0.0, info
    if combinations > MAX_COUNT_VECTORS:
        # A weighted arithmetic mean is bounded by the extrema of every admissible set.
        ps = [logl[i] for i, s in enumerate(states) if s != "D"]
        pd = [logl[i] for i, s in enumerate(states) if s != "S"]
        def outer(a, b, lower):
            if a == b == NEG_INF:
                return NEG_INF if lower else math.inf
            return log10_ratio(a, b)
        info.update(exact=False, bound_method="likelihood_range_outer_bound")
        return outer(min(ps), max(pd), True), outer(max(ps), min(pd), False), info
    log_joint = [a + b for a, b in zip(logw, logl)]
    s_prior, s_joint = part_mass(logw, log_joint, fixed_s)
    d_prior, d_joint = part_mass(logw, log_joint, fixed_d)
    banks = [choices_for_weight_class(group, logw, log_joint, logl) for group in by_weight.values()]
    low, high = math.inf, NEG_INF
    for choice in product(*banks):
        sin_p, dout_p = s_prior, d_prior
        small_s = large_s = s_joint
        small_d = large_d = d_joint
        for pin, pout, slo, dhi, shi, dlo in choice:
            sin_p, dout_p = logadd(sin_p, pin), logadd(dout_p, pout)
            small_s, large_d = logadd(small_s, slo), logadd(large_d, dhi)
            large_s, small_d = logadd(large_s, shi), logadd(small_d, dlo)
        if sin_p == NEG_INF or dout_p == NEG_INF:
            continue
        low = min(low, log10_ratio(small_s - sin_p, large_d - dout_p))
        high = max(high, log10_ratio(large_s - sin_p, small_d - dout_p))
    return low, high, info


def endpoint(value):
    if value is None:
        return None, "undefined"
    if math.isinf(value):
        return None, "positive_infinity" if value > 0 else "negative_infinity"
    return value, "finite"


def summarize(low, high, structural):
    a, ak = endpoint(low)
    b, bk = endpoint(high)
    # A resolution floor for sign reporting only; the underlying numerical bounds are returned.
    eps = 64 * math.ulp(1.0)
    if low is None:
        status = "structurally_unidentified"
    elif abs(low) <= eps and abs(high) <= eps:
        status = "uninformative"
    elif not structural and low > eps:
        status = "positive_all_models"
    elif not structural and high < -eps:
        status = "negative_all_models"
    else:
        status = "model_or_resolution_sensitive"
    return dict(status=status, min_log10_bf=a, max_log10_bf=b,
                min_log10_bf_kind=ak, max_log10_bf_kind=bk)


def quartet_root_groups(signatures):
    """Recognise all 15 distinct binary rootings on the same four labelled leaves."""
    if len(signatures) != 15:
        return ()
    groups = {}
    reference_leaves = None
    for index, tree in enumerate(signatures):
        cherries = []
        leaves = set()

        def descend(node):
            kind, value = node
            if kind == "leaf":
                leaves.add(value)
                return (value,)
            if len(value) != 2:
                raise ValueError("non-binary")
            names = tuple(sorted(descend(value[0]) + descend(value[1])))
            if len(names) == 2:
                cherries.append(names)
            return names

        try:
            descend(tree)
        except ValueError:
            return ()
        if len(leaves) != 4 or (reference_leaves is not None and leaves != reference_leaves):
            return ()
        reference_leaves = leaves
        side = cherries[0]
        split = tuple(sorted((side, tuple(sorted(leaves.difference(side))))))
        groups.setdefault(split, []).append(index)
    if len(groups) != 3 or any(len(group) != 5 for group in groups.values()):
        return ()
    return tuple(groups.values())


def conditional_root_weights(groups, logw, logl):
    """A reversible likelihood leaves conditional root probabilities unchanged within a split."""
    if not groups or any(any(logl[i] != logl[group[0]] for i in group) for group in groups):
        return ()
    split_weights = [logsum(logw[i] for i in group) for group in groups]
    split_joint = [v + logl[group[0]] for group, v in zip(groups, split_weights)]
    prior_total = logsum(split_weights)
    posterior_total = logsum(split_joint)
    output = []
    for group, weight, joint in zip(groups, split_weights, split_joint):
        prior = math.exp(weight - prior_total)
        posterior = math.exp(joint - posterior_total)
        roots = [math.exp(logw[i] - weight) for i in group]
        log_roots = [logw[i] - weight for i in group]
        output.append((group, prior, posterior, roots, weight-prior_total, joint-posterior_total, log_roots))
    return output


def root_robustness(distribution, states):
    """Sharp sensitivity under an epsilon-mixture of root laws, holding each split's prior mass fixed."""
    if not distribution or any(s not in ("S", "D") for s in states):
        return None
    prior_terms, posterior_terms, observed_terms = [], [], []
    minimal_terms, maximal_terms = [], []
    log_prior_terms, log_posterior_terms = [], []
    for group, prior, posterior, roots, log_prior, log_posterior, log_roots in distribution:
        labels = [int(states[i] == "S") for i in group]
        log_event_given_split = logsum(log_root for log_root, label in zip(log_roots, labels) if label)
        log_prior_terms.append(log_prior + log_event_given_split)
        log_posterior_terms.append(log_posterior + log_event_given_split)
        baseline = math.fsum(mass * label for mass, label in zip(roots, labels))
        difference = posterior - prior
        prior_terms.append(prior * baseline)
        posterior_terms.append(posterior * baseline)
        observed_terms.append(difference * baseline)
        extremes = (difference * min(labels), difference * max(labels))
        minimal_terms.append(min(extremes))
        maximal_terms.append(max(extremes))
    delta = math.fsum(observed_terms)
    low = math.fsum(minimal_terms)
    high = math.fsum(maximal_terms)
    # Absolute resolution for probabilities prevents a tiny cancellation residual defining a direction.
    eps = 64 * math.ulp(1.0)
    crossing = None
    if all(s == states[0] for s in states):
        status = "event_fixed_on_all_roots"
    elif abs(delta) <= eps:
        status = "neutral_at_reference"
    else:
        opposite = low if delta > 0 else high
        if abs(opposite) <= eps:
            opposite = 0.0
        if (delta > 0 and opposite <= 0) or (delta < 0 and opposite >= 0):
            crossing = delta / (delta - opposite)
            status = "direction_can_be_neutralised"
        else:
            status = "direction_persists_under_all_root_priors"
    def probability(terms, logs):
        log_mass = logsum(logs)
        if log_mass == NEG_INF:
            return 0.0, None, "zero"
        value = min(1.0, math.fsum(terms))
        return value if value else None, min(0.0, log_mass / LOG10), "representable" if value else "below_float_range"

    p0, logp0, kind0 = probability(prior_terms, log_prior_terms)
    p1, logp1, kind1 = probability(posterior_terms, log_posterior_terms)
    return dict(prior_speciation=p0, posterior_speciation=p1,
                prior_log10_speciation=logp0, posterior_log10_speciation=logp1,
                prior_probability_kind=kind0, posterior_probability_kind=kind1,
                posterior_shift=delta, freely_reweighted_shift_min=low, freely_reweighted_shift_max=high,
                root_fraction_to_neutral=crossing, root_sensitivity_status=status)


def evaluate_table(table_path, species_tree_path, leaves_path, pairs_path):
    """Evaluate one family's prespecified, mutually exclusive finite topology candidates."""
    label = "Fixed species tree"
    species = _RootedTree(_newick(Path(species_tree_path).read_text(encoding="utf-8-sig"), label), label)
    leaf_rows = _read_pairs_or_mapping(leaves_path, ("leaf_id", "species_id"), optional_id="protein_id")
    mapping = dict(leaf_rows)
    if len(mapping) != len(leaf_rows) or set(mapping.values()) - species.leaves.keys():
        raise ValueError("Each leaf requires a unique mapping to a species in the fixed tree.")
    pairs = _read_pairs_or_mapping(pairs_path, ("leaf_a", "leaf_b"))
    seen = set()
    for a, b in pairs:
        pair = frozenset((a,b))
        if a not in mapping or b not in mapping or a == b or pair in seen:
            raise ValueError("Pairs must be distinct unordered pairs of mapped leaves.")
        seen.add(pair)
    fields = {"model_id", "topology_id", "prior_weight", "log_likelihood", "gene_tree"}
    models, reference, seen_signatures = {}, {}, {}
    data_digest = None
    @lru_cache(maxsize=32)
    def classify(tree):
        return signature_and_states(tree, species, mapping, pairs, "Candidate gene tree")
    with Path(table_path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        headers = reader.fieldnames or []
        if set(headers) not in (fields, fields | {"data_sha256"}) or len(headers) != len(set(headers)):
            raise ValueError("Topology evidence TSV requires " + ", ".join(sorted(fields)) + " and optionally data_sha256.")
        for row in reader:
            if None in row or any(not row.get(k) or not row[k].strip() for k in fields):
                raise ValueError(f"Missing or extra field on line {reader.line_num}.")
            if "data_sha256" in headers:
                value = (row.get("data_sha256") or "").strip().lower()
                if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    raise ValueError("data_sha256 must identify the source observations on every row.")
                if data_digest is not None and data_digest != value:
                    raise ValueError("Models referring to different data must be evaluated separately.")
                data_digest = value
            model, topo = row["model_id"].strip(), row["topology_id"].strip()
            try:
                weight = Decimal(row["prior_weight"].strip())
                ll = float(row["log_likelihood"])
            except (InvalidOperation, ValueError, OverflowError) as exc:
                raise ValueError("Prior weight or log likelihood is invalid.") from exc
            if not weight.is_finite() or weight <= 0 or math.isnan(ll) or ll == math.inf:
                raise ValueError("Prior weights must be positive and finite; log likelihood may be finite or -inf.")
            entries = models.setdefault(model, {})
            if topo in entries:
                raise ValueError(f"Duplicate candidate {topo!r} within model {model!r}.")
            sig, states = classify(row["gene_tree"].strip())
            if topo in reference and reference[topo] != (sig, states):
                raise ValueError(f"Candidate {topo!r} changed rooted topology or leaves between models.")
            if sig in seen_signatures and seen_signatures[sig] != topo:
                raise ValueError("Assign the same ID to equivalent rooted topologies; integrate nuisance parameters first.")
            seen_signatures[sig] = topo
            reference[topo] = (sig, states)
            entries[topo] = (weight, ll)
    if not models:
        raise ValueError("The topology table contains no model.")
    ids = sorted(reference)
    envelope = [[] for _ in pairs]
    root_groups = quartet_root_groups([reference[k][0] for k in ids])
    root_rows = []
    model_rows = []
    for model, entries in models.items():
        if entries.keys() != reference.keys():
            raise ValueError("Each model must cover the same candidate topology IDs.")
        weights, raw_ll = zip(*(entries[k] for k in ids))
        largest_weight = max(weights)
        logw = [relative_log_weight(v, largest_weight) for v in weights]
        peak = max(raw_ll)
        if peak == NEG_INF:
            raise ValueError(f"Every candidate has zero likelihood under model {model!r}.")
        logl = [v - peak for v in raw_ll]
        if any(v != NEG_INF and d == NEG_INF for v, d in zip(raw_ll, logl)):
            raise ValueError("Likelihood range exceeds binary64; use representable relative log likelihoods.")
        root_distribution = conditional_root_weights(root_groups, logw, logl)
        for i, (a, b) in enumerate(pairs):
            states = tuple(reference[k][1][i] for k in ids)
            sensitivity = root_robustness(root_distribution, states)
            if sensitivity is not None:
                root_rows.append(dict(model_id=model, leaf_a=a, leaf_b=b, **sensitivity))
            low, high, info = compare_completions(states, weights, logw, logl)
            row = dict(model_id=model, leaf_a=a, leaf_b=b, **info,
                       **summarize(low, high, info["unidentifiable_completion_possible"]))
            if info["all_event_calls_unresolved"]:
                row["status"] = "all_event_calls_unresolved"
            model_rows.append(row)
            envelope[i].append((low, high, info))
    rows = []
    for (a,b), values in zip(pairs, envelope):
        comparable = [(x,y) for x,y,_ in values if x is not None]
        structural = any(v["unidentifiable_completion_possible"] for _,_,v in values)
        low = min((x for x,_ in comparable), default=None)
        high = max((y for _,y in comparable), default=None)
        all_unresolved = all(v["all_event_calls_unresolved"] for _,_,v in values)
        rows.append(dict(leaf_a=a, leaf_b=b, species_a=mapping[a], species_b=mapping[b],
                         model_count=len(models), comparable_models=len(comparable), fixed_event=values[0][2]["fixed_event"],
                         all_event_calls_unresolved=all_unresolved,
                         all_bounds_exact=all(v["exact"] for _,_,v in values),
                         unidentifiable_completion_possible=structural, **summarize(low, high, structural)))
        if all_unresolved:
            rows[-1]["status"] = "all_event_calls_unresolved"
    return dict(schema="oryvia.orthology_sequence_evidence.v1", rows=rows, models=model_rows, root_sensitivity=root_rows,
                diagnostics=dict(candidate_topologies=len(ids), models=len(models), pairs=len(pairs),
                                 max_exact_count_vectors=MAX_COUNT_VECTORS, log_base_output=10,
                                 model_ids=list(models), finite_space_declared_by_user=True,
                                 data_sha256=data_digest, common_data_basis="supplied_digest" if data_digest else "user_declaration"),
                interpretation="Bayes-factor bounds compare a pair's sequence evidence under a fixed species tree. "
                "Marginal log likelihoods are natural logs. Priors precede the data. The same completion of each "
                "undecided topology is used for both prior and posterior. Exact extrema refer to unrestricted binary "
                "completion in the supplied finite candidate space, separately for each pair. Very large mixed-prior "
                "spaces return labelled outer bounds. A cross-model span is a sensitivity envelope over the named "
                "models on the same alignment, not a confidence interval. Root-implied relations have no Bayes factor.")

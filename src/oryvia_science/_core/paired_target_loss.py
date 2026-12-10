"""Held-out comparison of two frozen predictors on a declared target mixture."""
from collections import defaultdict
import math

REFERENCE = {"id": "Hoeffding1963", "title": "Probability inequalities for sums of bounded random variables",
             "url": "https://doi.org/10.1080/01621459.1963.10500830",
             "supports": "One-sided bound for a weighted sum of independent bounded block losses."}
FORMULA = {"id":"evaluation.target_noninferiority",
           "latex":r"U=\min\!\left\{B,\sum_{s:n_s>0}p_s\bar d_s^{+}+B\sum_{s:n_s=0}p_s+B\sqrt{2\log(1/\alpha)\sum_{s:n_s>0}p_s^2/n_s}\right\}",
           "meaning":"One-sided upper confidence bound on the target mean difference in capped absolute prediction error (candidate minus reference).",
           "symbols":{"B":"Positive prespecified error cap","p_s":"Target probability of stratum s","n_s":"Number of independent observed blocks in s","d_s^+":"Within-stratum mean of independent block upper differences; an absent candidate contributes up to B in capped absolute loss, an absent reference down to zero","alpha":"One-sided error probability"},
           "units":"U, the noninferiority margin, B and each block difference have the original outcome unit.",
           "assumptions":["Two prespecified frozen predictors evaluated against an independent outcome reference", "Blocks are independently sampled within strata and representative for the target stratum; within-block dependence is unrestricted", "Fixed target weights, cap, units, error rate and margin are specified before inspecting this holdout"],
           "reference_urls":[REFERENCE["url"]], "source_anchors":["paired_target_loss.py:_pair"]}


SELECTION_REFERENCE = {"id":"Angelopoulos2025","title":"Learn then Test: Calibrating predictive algorithms to achieve risk control",
                       "url":"https://doi.org/10.1214/24-AOAS1998",
                       "supports":"Prespecified testing of a finite family of candidate rules on independent calibration data."}
SELECTION_FORMULA = {
    "id":"evaluation.ordered_risk_selection",
    "latex":r"U_j=U_j(\alpha/m),\qquad j^*=\min\{j: U_j\le\delta\}",
    "meaning":"Use the first candidate in a frozen preference order whose simultaneous upper risk-difference bound meets the practical margin. If none qualifies, retain the reference.",
    "symbols":{"m":"Number of prespecified alternatives","j":"Preference rank fixed before validation","delta":"Tolerated increase in capped absolute loss","alpha":"Family error budget"},
    "units":"Upper bound and margin have the original outcome unit; alpha is dimensionless.",
    "assumptions":["Candidate functions, preference order, baseline, target mixture, cap and margin fixed before independent validation.","Correlated losses across candidates are allowed; independence is required between sampling blocks."],
    "reference_urls":[REFERENCE["url"],SELECTION_REFERENCE["url"]],"source_anchors":["paired_target_loss.py:evaluate"],
}


def finite(value, name):
    if isinstance(value,bool) or not isinstance(value,(float,int)):
        raise ValueError(name+" must be finite")
    try:
        x = float(value)
    except OverflowError as exc:
        raise ValueError(name+" exceeds numeric range") from exc
    if not math.isfinite(x):
        raise ValueError(name+" must be finite")
    return x


def validate(c, rows, candidates, stage):
    keys = {"reference","candidate","cap","margin","alpha","design_source","predeclared",
            "independent_holdout","block_unit","stratum_by_block","target_weights"}
    if not isinstance(c, dict) or not keys<=set(c) or set(c)-keys-{"selection_order"}:
        raise ValueError("paired_comparison needs exactly these settings: "+", ".join(sorted(keys)))
    if stage != "heldout_test" or c["predeclared"] is not True or c["independent_holdout"] is not True:
        raise ValueError("Use prespecified fixed predictions, independent evaluation outcomes and heldout_test")
    if not isinstance(c["design_source"],str) or not c["design_source"].strip():
        raise ValueError("Describe the design fixing targets, strata, independent blocks, cap and margin")
    if c["reference"] not in candidates or c["candidate"] not in candidates or c["reference"]==c["candidate"]:
        raise ValueError("Choose two distinct declared candidate IDs")
    order = c.get("selection_order")
    if "selection_order" in c and (not isinstance(order,list) or not 1<=len(order)<=32 or
            any(not isinstance(k,str) or k not in candidates or k==c["reference"] for k in order) or
            len(set(order))!=len(order) or c["candidate"] not in order):
        raise ValueError("Supply 1–32 distinct prespecified alternative IDs including the chosen candidate; omit the reference")
    cap, margin, alpha = (finite(c[k],k) for k in ("cap","margin","alpha"))
    if not (0 < cap and 0 <= margin < cap and 0 < alpha < 1):
        raise ValueError("Require cap > margin >= 0 and 0 < alpha < 1")
    if c["block_unit"] not in ("sample_id","group"):
        raise ValueError("block_unit must identify independent sample_id or group units")
    ids = {r.get(c["block_unit"]) for r in rows}
    if None in ids or any(not isinstance(x,str) or not x.strip() for x in ids):
        raise ValueError("All evaluation rows need a declared independent block")
    mapping, target = c["stratum_by_block"], c["target_weights"]
    if not isinstance(mapping,dict) or set(mapping)!=ids:
        raise ValueError("Supply exactly one stratum for each distinct independent block ID")
    if not isinstance(target,dict) or not target or any(not isinstance(x,str) or not x.strip() for x in target):
        raise ValueError("Declare named target strata and their probability masses")
    for item in target.values():
        if not 0 <= finite(item,"target weight") <= 1:
            raise ValueError("Target weights must be probabilities")
    if not math.isclose(math.fsum(target.values()),1,rel_tol=0,abs_tol=1e-12):
        raise ValueError("Target stratum probabilities must sum to one")
    if any(not isinstance(x,str) or x not in target for x in mapping.values()):
        raise ValueError("Each observed stratum must appear in target_weights")


def _pair(c, rows, family_size=1):
    unit, cap = c["block_unit"], c["cap"]
    weights, strata = c["target_weights"], c["stratum_by_block"]
    mass = math.fsum(weights.values())
    blocks = defaultdict(list)
    for r in rows:
        preds = r["predictions"]
        baseline, test = preds.get(c["reference"]), preds.get(c["candidate"])
        # If one prediction is absent, retain the material and bound its difference.
        # Differences are in units of cap until the final conversion.
        a = None if baseline is None else min(1.,abs(r["observed"]-baseline)/cap)
        b = None if test is None else min(1.,abs(r["observed"]-test)/cap)
        blocks[r[unit]].append(((0. if b is None else b)-(1. if a is None else a),
                                (1. if b is None else b)-(0. if a is None else a)))
    by_stratum = defaultdict(list)
    for key,pairs in blocks.items():
        n=len(pairs)
        by_stratum[strata[key]].append((math.fsum(p[0] for p in pairs)/n,math.fsum(p[1] for p in pairs)/n))
    strata_rows, ranges, variances = [], [], []
    for label,p in weights.items():
        p=p/mass
        pairs=by_stratum[label]
        n=len(pairs)
        lo=math.fsum(v[0] for v in pairs)/n if n else -1.
        hi=math.fsum(v[1] for v in pairs)/n if n else 1.
        if n: variances.append(p/math.sqrt(n))
        ranges.append((p*lo,p*hi))
        strata_rows.append({"stratum":label,"target_weight":p,"independent_blocks":n,"lower_difference":lo*cap,"upper_difference":hi*cap})
    # Intersect the confidence set with the support of the estimand.
    high_mean=math.fsum(v[1] for v in ranges)
    radius=math.sqrt(2*(math.log(family_size)-math.log(c["alpha"])))*math.hypot(*variances)
    upper_scaled=min(1.,high_mean+radius)
    upper=upper_scaled*cap
    return {"reference":c["reference"],"candidate":c["candidate"],"block_unit":unit,"independent_blocks":len(blocks),
            "unobserved_target_mass":math.fsum(r["target_weight"] for r in strata_rows if not r["independent_blocks"]),
            "capped_error_difference_lower":max(-1.,math.fsum(v[0] for v in ranges))*cap,
            "capped_error_difference_upper":min(1.,high_mean)*cap, "one_sided_upper":upper,
            "alpha":c["alpha"]/family_size,"confidence":1-c["alpha"]/family_size,"margin":c["margin"],"cap":cap,"noninferiority_supported":upper_scaled<=c["margin"]/cap,
            "strata":strata_rows}

def evaluate(c, rows):
    order = c.get("selection_order")
    if not order:
        return _pair(c, rows)
    family_size = len(order)
    decisions = []
    chosen = None
    for position, candidate in enumerate(order, 1):
        pair = _pair(dict(c, candidate=candidate), rows, family_size)
        if candidate == c["candidate"]:
            shown = pair
        supported = pair["noninferiority_supported"]
        if supported and chosen is None:
            chosen = candidate
        decisions.append({"priority":position,"candidate":candidate,"reference":c["reference"],
                          "upper_difference":pair["one_sided_upper"],"margin":c["margin"],
                          "supported":supported,"independent_blocks":pair["independent_blocks"],
                          "unobserved_target_mass":pair["unobserved_target_mass"]})
    shown["selection"] = {"family_size":family_size,"family_alpha":c["alpha"],
                          "log_member_alpha":math.log(c["alpha"])-math.log(family_size),
                          "recommended":chosen if chosen is not None else c["reference"],
                          "retained_reference":chosen is None,"decisions":decisions}
    return shown

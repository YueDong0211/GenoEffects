"""Observed genotype-profile agreement without changing samples or associations.

Exact profile grouping is linear in matrix size. Pairwise work is budgeted
before execution, streamed to CSV, and never substitutes imputed genotypes.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np

REFERENCES = [
    {"title": "PLINK 2: pairwise genotype and dosage differences", "url": "https://www.cog-genomics.org/plink/2.0/diff", "use": "Shared-observation genotype/dosage discordance; this module is a native implementation, not a PLINK execution."},
    {"title": "Chang et al. (2015). Second-generation PLINK: rising to the challenge of larger and richer datasets", "url": "https://doi.org/10.1186/s13742-015-0047-8", "use": "Genotype data management and sample comparison."},
]
DEFAULT_MAX_PAIRS = 50_000
DEFAULT_MAX_COMPARISONS = 20_000_000
HARD_MAX_PAIRS = 250_000
HARD_MAX_COMPARISONS = 200_000_000
MARKER_BLOCK_SIZE = 4096
PREVIEW_ROWS = 100
PAIR_FIELDS = ["sample_a", "sample_b", "panel_marker_n", "shared_observed_n",
               "shared_fraction", "both_missing_n", "one_missing_n", "discordant_n",
               "dosage_discordance_fraction", "mean_absolute_dosage_difference",
               "normalized_dosage_distance", "maximum_dosage_difference",
               "dosage_tolerance", "comparison_status", "same_complete_profile"]


def _config(config):
    if config is not None and not isinstance(config, dict):
        raise ValueError("sample_identity must be an object")
    cfg = dict(config or {})
    allowed = {"enabled", "max_pairs", "max_comparisons", "dosage_tolerance"}
    if set(cfg) - allowed:
        raise ValueError("Unknown sample_identity setting: " + ", ".join(sorted(set(cfg) - allowed)))
    if not isinstance(cfg.get("enabled", True), bool):
        raise ValueError("sample_identity.enabled must be true or false")
    cfg["enabled"] = cfg.get("enabled", True)
    for key, default, ceiling in [("max_pairs", DEFAULT_MAX_PAIRS, HARD_MAX_PAIRS),
                                  ("max_comparisons", DEFAULT_MAX_COMPARISONS, HARD_MAX_COMPARISONS)]:
        value = cfg.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value != int(value) or not 0 <= value <= ceiling:
            raise ValueError(f"sample_identity.{key} must be an integer from 0 to {ceiling}")
        cfg[key] = int(value)
    value = cfg.get("dosage_tolerance", 0)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value < .5:
        raise ValueError("sample_identity.dosage_tolerance must satisfy 0 <= tolerance < 0.5")
    cfg["dosage_tolerance"] = float(value)
    return cfg


def _identifier(value, label):
    if not isinstance(value, str) or not value.strip() or any(c in value for c in "\t\r\n\x00"):
        raise ValueError(label + " must be nonempty text without control characters")
    return value


def _csv_value(value):
    # JSON preserves original IDs; this public CSV is safe to open in Excel.
    if value is None:
        return ""
    if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + value
    return value


def _writer(stack, path, fields):
    handle = stack.enter_context(path.open("w", encoding="utf-8-sig", newline=""))
    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    return writer


def analyze_sample_identity(matrix, sample_ids, variants, config=None, outdir=None):
    """Return source-bound agreement summaries for one common dosage encoding.

    Input is sample x marker. Each column counts one declared effect allele for
    all samples. No per-sample strand/allele flipping, rounding or imputation is
    performed. NaN denotes missing data. IDs remain unchanged in the returned
    JSON; CSV strings that resemble formulas are escaped for spreadsheet use.
    """
    cfg = _config(config)
    result = {"schema": "oryvia.sample_identity.v1", "status": "not_requested",
              "config": cfg, "files": [], "references": REFERENCES,
              "changes_samples": False, "changes_associations": False,
              "scope": "Agreement on the observed marker panel; neither biological identity nor independent replication is established."}
    if not cfg["enabled"]:
        return result
    X = np.asarray(matrix, dtype=float)
    samples = [_identifier(s, "sample_id") for s in sample_ids]
    if not isinstance(variants, (list, tuple)) or not all(isinstance(v, dict) for v in variants):
        raise ValueError("variants must list marker identities and effect-allele coding")
    if X.ndim != 2 or X.shape != (len(samples), len(variants)) or not all(X.shape):
        raise ValueError("Sample identity matrix dimensions must match nonempty sample and marker labels")
    if len(set(samples)) != len(samples):
        raise ValueError("sample_ids must be unique")
    panel = []
    for variant in variants:
        marker = _identifier(variant.get("marker_id"), "marker_id")
        effect = _identifier(variant.get("effect_allele"), "effect_allele")
        other = variant.get("other_allele")
        if not other:
            ref, alt = variant.get("ref"), variant.get("alt")
            other = alt if effect == ref else ref if effect == alt else None
        other = _identifier(other, "other_allele")
        if effect == other:
            raise ValueError("Effect and other alleles must differ")
        panel.append({"marker_id": marker, "effect_allele": effect, "other_allele": other,
                      "chromosome": str(variant.get("chromosome", "")),
                      "position": str(variant.get("position", ""))})
    if len({v["marker_id"] for v in panel}) != len(panel):
        raise ValueError("marker_ids must be unique")
    panel_bytes = json.dumps(panel, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf8")
    panel_sha = hashlib.sha256(panel_bytes).hexdigest()
    panel_digest = bytes.fromhex(panel_sha)
    buckets, fingerprints, sample_rows = defaultdict(list), [], []
    input_hash = hashlib.sha256(panel_bytes)
    # One row at a time bounds temporary memory independently of cohort size.
    for index, sample in enumerate(samples):
        row = X[index]
        observed = np.isfinite(row)
        if np.isinf(row).any() or np.any((row[observed] < 0) | (row[observed] > 2)):
            raise ValueError("Sample identity requires diploid effect-allele dosages in [0,2], with NaN for missing")
        clean = np.where(observed, row, 0).astype("<f8", copy=True)
        clean[clean == 0] = 0  # canonicalize signed zero
        bits = np.packbits(observed, bitorder="little").tobytes()
        profile = hashlib.sha256(panel_digest + bits + clean.tobytes()).hexdigest()
        fingerprints.append(profile)
        observed_n = int(observed.sum())
        if observed_n:
            buckets[profile].append(index)
        input_hash.update(json.dumps(sample, ensure_ascii=False).encode("utf8"))
        input_hash.update(bytes.fromhex(profile))
        sample_rows.append({"sample_id": sample, "observed_marker_n": observed_n,
                            "missing_marker_n": len(panel) - observed_n,
                            "profile_sha256": profile, "exact_profile_group": None})
    groups = []
    for digest, indexes in buckets.items():
        if len(indexes) < 2:
            continue
        if not all(np.array_equal(X[indexes[0]], X[i], equal_nan=True) for i in indexes[1:]):
            raise ArithmeticError("Fingerprint collision: profile equality could not be verified")
        group_id = f"PROFILE_{len(groups)+1:04d}"
        observed_n = sample_rows[indexes[0]]["observed_marker_n"]
        groups.append({"group_id": group_id, "sample_ids": [samples[i] for i in indexes],
                       "sample_n": len(indexes), "panel_marker_n": len(panel),
                       "observed_marker_n": observed_n, "profile_sha256": digest,
                       "missing_masks_identical": True, "dosages_exactly_equal": True,
                       "interpretation": "identical_observed_profile_in_this_panel"})
        for index in indexes:
            sample_rows[index]["exact_profile_group"] = group_id
    n, m = X.shape
    pair_n = n * (n - 1) // 2
    comparisons = pair_n * m
    reasons = []
    if pair_n > cfg["max_pairs"]:
        reasons.append("max_pairs")
    if comparisons > cfg["max_comparisons"]:
        reasons.append("max_comparisons")
    pair_status = "not_run_resource_limit" if reasons else "complete"
    out = Path(outdir) if outdir is not None else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        if any((out/name).exists() for name in ("sample_profiles.csv", "identical_profiles.csv", "pairwise_agreement.csv", "sample_identity.json")):
            raise FileExistsError("Sample identity outputs already exist; choose a new output directory")
    preview, emitted = [], 0
    counts = {"no_shared_observations": 0, "single_shared_marker": 0,
              "compared": 0, "zero_discordance_pairs": 0, "same_complete_profile_pairs": 0}
    with ExitStack() as stack:
        pair_writer = _writer(stack, out / "pairwise_agreement.csv", PAIR_FIELDS) if out and not reasons else None
        if not reasons:
            for a in range(n):
                for b in range(a + 1, n):
                    shared_n = both_missing = one_missing = discordant = 0
                    distance_sum, maximum = 0., 0.
                    for begin in range(0, m, MARKER_BLOCK_SIZE):
                        left, right = X[a, begin:begin+MARKER_BLOCK_SIZE], X[b, begin:begin+MARKER_BLOCK_SIZE]
                        lf, rf = np.isfinite(left), np.isfinite(right)
                        shared = lf & rf
                        shared_n += int(shared.sum())
                        both_missing += int((~lf & ~rf).sum())
                        one_missing += int((lf ^ rf).sum())
                        diff = np.abs(left[shared] - right[shared])
                        if diff.size:
                            discordant += int((diff > cfg["dosage_tolerance"]).sum())
                            distance_sum += float(diff.sum())
                            maximum = max(maximum, float(diff.max()))
                    state = "no_shared_observations" if not shared_n else "single_shared_marker" if shared_n == 1 else "compared"
                    counts[state] += 1
                    same_profile = bool(shared_n and fingerprints[a] == fingerprints[b])
                    if shared_n and discordant == 0:
                        counts["zero_discordance_pairs"] += 1
                    if same_profile:
                        counts["same_complete_profile_pairs"] += 1
                    row = dict(zip(PAIR_FIELDS, [samples[a], samples[b], m, shared_n, shared_n/m,
                        both_missing, one_missing, discordant if shared_n else None,
                        discordant/shared_n if shared_n else None,
                        distance_sum/shared_n if shared_n else None,
                        distance_sum/(2*shared_n) if shared_n else None,
                        maximum if shared_n else None, cfg["dosage_tolerance"], state, same_profile]))
                    if pair_writer:
                        pair_writer.writerow({k: _csv_value(v) for k, v in row.items()})
                    if len(preview) < PREVIEW_ROWS:
                        preview.append(row)
                    emitted += 1
        if out:
            sample_writer = _writer(stack, out / "sample_profiles.csv", list(sample_rows[0]))
            for row in sample_rows:
                sample_writer.writerow({k: _csv_value(v) for k, v in row.items()})
            group_fields = ["group_id", "sample_id", "group_sample_n", "observed_marker_n", "panel_marker_n", "profile_sha256"]
            group_writer = _writer(stack, out / "identical_profiles.csv", group_fields)
            for group in groups:
                for sample in group["sample_ids"]:
                    group_writer.writerow({k: _csv_value(v) for k, v in dict(zip(group_fields,
                        [group["group_id"], sample, group["sample_n"], group["observed_marker_n"], m, group["profile_sha256"]])).items()})
    result.update(status="complete" if not reasons else "partial", sample_n=n, marker_n=m,
        panel_sha256=panel_sha, input_sha256=input_hash.hexdigest(), profile_grouping_status="complete",
        exact_profile_group_n=len(groups), exact_profile_groups=groups,
        samples_in_exact_groups=sum(g["sample_n"] for g in groups),
        unobserved_sample_ids=[r["sample_id"] for r in sample_rows if not r["observed_marker_n"]],
        sample_profiles=sample_rows, pairwise={"status": pair_status, "required_pairs": pair_n,
            "estimated_marker_comparisons": comparisons, "completed_pairs": emitted,
            "resource_limit_reasons": reasons, "counts": counts, "preview": preview,
            "preview_row_limit": PREVIEW_ROWS, "preview_omitted_pairs": max(0, emitted-len(preview)),
            "complete_csv_written": bool(out and not reasons), "marker_block_size": MARKER_BLOCK_SIZE},
        method={"comparison_stage": "aligned retained genotypes before any imputation; before trait-specific missingness",
            "encoding": "Shared diploid effect-allele coding within each column; no per-sample recoding or rounding.",
            "profile_rule": "All ordered marker values exactly equal and missing masks identical; all-missing rows are not grouped. Dosage tolerance never changes these exact groups.",
            "pairwise_missingness": "Compare only jointly observed values; count one-sided and joint missingness separately. No-overlap fractions and distances are undefined, not zero.",
            "dosage_discordance_fraction": "sum_shared 1[abs(g_aj-g_bj) > tolerance] / n_shared",
            "normalized_dosage_distance": "sum_shared abs(g_aj-g_bj) / (2*n_shared)",
            "low_overlap": "Shared n and fraction accompany every comparison. One shared marker is labelled explicitly; no universal identity threshold is inferred.",
            "resources": "Full-profile hashing is O(n*m). Pairwise work is O(n*(n-1)*m/2), skipped as a whole if either explicit budget is exceeded. No silent marker or pair thinning.",
            "parameter_origin": "max_pairs and max_comparisons bound work; block size and preview limit bound temporary/output memory. Zero tolerance is exact observed-value comparison; a nonzero tolerance is a declared dosage-comparison setting, not learned from phenotypes.",
            "scope": "Finite-panel agreement only. Close relatives, inbred lines and duplicate sample records require source records to distinguish. No sample is automatically excluded or merged."})
    if out:
        result["files"] = ["sample_profiles.csv", "identical_profiles.csv", "sample_identity.json"]
        if not reasons:
            result["files"].append("pairwise_agreement.csv")
        (out / "sample_identity.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    return result

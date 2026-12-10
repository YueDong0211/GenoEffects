#!/usr/bin/env python3
"""Review paired, held-out PC errors and optionally select a projection for new samples."""
import argparse
import csv
from decimal import Decimal, InvalidOperation, localcontext
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

IDENTITY = ("sample_id", "group", "axis_id")
SCORES = ("raw_PC1", "raw_PC2", "masked_PC1", "masked_PC2")
CALIBRATION = IDENTITY + ("ref_PC1", "ref_PC2") + SCORES
TARGET = IDENTITY + SCORES
OUTPUT = ("sample_id", "group", "axis_id", "recommended", "choice", "PC1", "PC2")
EVIDENCE = ("n", "wins", "losses", "ties", "mean_squared_error_gain", "standard_error",
            "one_sided_sign_p", "holm_p", "exceeds_one_standard_error", "choice")
MISSING_GROUP = {"", ".", "NA", "N/A", "UNKNOWN"}
SHA = re.compile(r"[0-9a-f]{64}")
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
SCALE = "reference sample eigenvector units; divides the estimated complete-data projection by reference singular values"
AXIS_FIELDS = ("reference_model_sha256", "algorithm", "scale", "assembly", "ploidy",
               "encoding", "prior", "baseline")


def identifier(value, label):
    if not isinstance(value, str) or not value or value.strip() != value or any(
        ord(c) < 32 or ord(c) == 127 for c in value
    ):
        raise ValueError(f"invalid {label}")
    return value


def axis_hash(value):
    if not isinstance(value, str) or not SHA.fullmatch(value):
        raise ValueError("axis_id must be a lowercase SHA-256 digest")
    return value


def projection_axis_id(receipts, reference_dir=None):
    """Identify a native conditional projection space; optionally verify its frozen fit."""
    receipts = list(receipts)
    if len(receipts) < 2:
        raise ValueError("supply at least two native projection receipts")
    expected = None
    for rec in receipts:
        if not isinstance(rec, dict) or (rec.get("schema"), rec.get("stage"), rec.get("status")) != (
            "oryvia.gwas.v1", "project", "complete"
        ):
            raise ValueError("expected a complete native GWAS projection receipt")
        if rec.get("algorithm") != "conditional" or rec.get("scale") != SCALE:
            raise ValueError("only the native conditional principal_components.tsv in reference eigenvector units is validated")
        if rec.get("encoding") != "dosage" or type(rec.get("ploidy")) is not int or rec["ploidy"] != 2:
            raise ValueError("this paired assay requires the validated diploid dosage encoding")
        for name in ("assembly", "prior", "baseline"):
            identifier(rec.get(name), name)
        axis_hash(rec.get("reference_model_sha256"))
        frame = {key: rec[key] for key in AXIS_FIELDS}
        if expected is not None and frame != expected:
            raise ValueError("projection receipts disagree on the reference, units, model or estimator")
        expected = frame
    if reference_dir is not None:
        def digest(path):
            with path.open("rb") as source:
                h = hashlib.sha256()
                for block in iter(lambda: source.read(1048576), b""):
                    h.update(block)
            return h.hexdigest()
        folder = Path(reference_dir)
        fit_file = folder / "gwas.json"
        if digest(fit_file) != expected["reference_model_sha256"]:
            raise ValueError("frozen PCA fit hash differs from the projection receipts")
        fit = json.loads(fit_file.read_text(encoding="utf-8-sig"))
        if fit.get("stage") != "pca" or any(fit.get(k) != expected[k] for k in ("assembly", "ploidy", "encoding")):
            raise ValueError("PCA fit metadata differs from the projection receipts")
        for name, key in (("pca_loadings.tsv", "pca_loadings_sha256"),
                          ("structure_receipt.json", "structure_receipt_sha256")):
            if digest(folder / name) != axis_hash(fit.get(key)):
                raise ValueError(f"frozen PCA file differs: {name}")
        meta = json.loads((folder / "structure_receipt.json").read_text(encoding="utf-8-sig"))
        if len(meta.get("pca", {}).get("singular_values", [])) < 2:
            raise ValueError("two ranked principal axes are required")
    frame = {"schema": "oryvia.paired_pc_axes.v1", "coordinates": "principal_components.tsv:PC1,PC2", **expected}
    serialized = json.dumps(frame, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def number(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError("PC coordinates must be finite decimal values")
    text = str(value)
    if len(text) > 96 or not NUMBER.fullmatch(text):
        raise ValueError("invalid decimal PC coordinate")
    try:
        d = Decimal(text)
    except InvalidOperation as err:
        raise ValueError("invalid decimal PC coordinate") from err
    if not d.is_finite() or abs(d.as_tuple().exponent) > 350 or abs(d.adjusted()) > 350:
        raise ValueError("PC coordinate outside the supported finite range")
    return Fraction(d)


def decimal_value(value, square_root=False):
    with localcontext() as ctx:
        ctx.prec = 18
        decimal = Decimal(value.numerator) / Decimal(value.denominator)
        return str(decimal.sqrt() if square_root else decimal)


def sign_tail(wins, n):
    """Exact Pr(Binomial(n, 1/2) >= wins), using the shorter tail."""
    if not wins:
        return Fraction(1)
    k = min(wins - 1, n - wins)
    coefficient = total = 1
    for i in range(k):
        coefficient = coefficient * (n - i) // (i + 1)
        total += coefficient
    prob = Fraction(total, 1 << n)
    return 1 - prob if wins - 1 <= n - wins else prob


def group_name(value):
    if value is None or (isinstance(value, str) and value.upper() in MISSING_GROUP):
        return "UNKNOWN"
    return identifier(value, "group")


def row_values(row, fields):
    if not isinstance(row, dict) or set(row) != set(fields):
        raise ValueError(f"expected exactly these columns: {', '.join(fields)}")
    sample = identifier(row["sample_id"], "sample_id")
    frame = axis_hash(row["axis_id"])
    scores = {col: number(row[col]) for col in fields if col not in IDENTITY}
    return sample, group_name(row["group"]), frame, scores


def review(calibration, target, groups, apply=False):
    """Return (report, target coordinate rows). Target accepts predictor columns only."""
    if type(apply) is not bool or isinstance(groups, (str, bytes)):
        raise ValueError("apply must be boolean and groups a sequence of names")
    groups = [identifier(g, "prespecified group") for g in groups]
    if not groups or len(set(groups)) != len(groups) or any(group_name(g) == "UNKNOWN" for g in groups):
        raise ValueError("supply each named, prespecified group once; missing labels have no hypothesis")
    seen = set()
    samples = {g: [] for g in groups}
    frame = None
    unknown_cal = 0
    for row in calibration:
        sample, group, axis, scores = row_values(row, CALIBRATION)
        if sample in seen:
            raise ValueError("duplicate calibration sample ID")
        if frame is not None and frame != axis:
            raise ValueError("calibration mixes projection axes")
        frame = axis
        seen.add(sample)
        if group == "UNKNOWN":
            unknown_cal += 1
            continue
        if group not in samples:
            raise ValueError(f"unregistered calibration group: {group}")
        gain = sum((scores[f"ref_PC{j}"] - scores[f"raw_PC{j}"])**2
                   - (scores[f"ref_PC{j}"] - scores[f"masked_PC{j}"])**2 for j in (1, 2)) / 2
        samples[group].append(gain)
    n_calibration = len(seen)
    if not n_calibration:
        raise ValueError("no paired calibration samples")
    evidence = {}
    pvals = {}
    for group, values in samples.items():
        n = len(values)
        wins = sum(x > 0 for x in values)
        losses = sum(x < 0 for x in values)
        mean = sum(values, Fraction(0)) / n if n else None
        se2 = sum((x - mean)**2 for x in values) / (n * (n - 1)) if n > 1 else None
        pvals[group] = sign_tail(wins, wins + losses)
        evidence[group] = dict(n=n, wins=wins, losses=losses, ties=n-wins-losses,
                               mean_squared_error_gain=decimal_value(mean) if n else None,
                               standard_error=decimal_value(se2, True) if n > 1 else None,
                               one_sided_sign_p=decimal_value(pvals[group]),
                               exceeds_one_standard_error=n > 1 and mean > 0 and mean**2 > se2)
    previous = Fraction(0)
    for j, group in enumerate(sorted(groups, key=lambda g: (pvals[g], g))):
        adjusted = min(Fraction(1), max(previous, (len(groups) - j) * pvals[group]))
        previous = adjusted
        e = evidence[group]
        e["holm_p"] = decimal_value(adjusted)
        e["choice"] = "masked" if adjusted <= Fraction(1, 20) and e["exceeds_one_standard_error"] else "raw"
    rows = []
    for row in target:
        sample, group, axis, _ = row_values(row, TARGET)
        if sample in seen:
            raise ValueError("duplicate target or calibration sample ID")
        if axis != frame:
            raise ValueError("target and calibration use different projection axes")
        seen.add(sample)
        recommendation = evidence[group]["choice"] if group in evidence else "raw"
        choice = recommendation if apply else "raw"
        rows.append(dict(sample_id=sample, group=group, axis_id=frame, recommended=recommendation, choice=choice,
                         PC1=str(row[f"{choice}_PC1"]), PC2=str(row[f"{choice}_PC2"])))
    if not rows:
        raise ValueError("no independent target samples")
    report = dict(schema="oryvia.paired_projection_review.v1", mode="apply" if apply else "report",
                  axis_id=frame, axes=["PC1","PC2"], calibration_samples=n_calibration,
                  calibration_unknown=unknown_cal, target_samples=len(rows), groups=evidence,
                  recommended_masked=sum(row["recommended"] == "masked" for row in rows),
                  selected_masked=sum(row["choice"] == "masked" for row in rows))
    return report, rows


def read_table(reader, path, fields, frame=None):
    with reader(path) as stream:
        records = csv.DictReader(stream, delimiter="\t")
        keys = records.fieldnames or []
        bare = tuple(k for k in fields if k != "axis_id")
        if len(set(keys)) != len(keys) or not (set(keys) == set(fields) or frame and set(keys) == set(bare)):
            raise ValueError(f"{path.name}: incorrect or duplicate columns; target tables cannot contain reference scores")
        for row in records:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path.name}: incorrect row width")
            if frame is not None:
                if "axis_id" in row and row["axis_id"] != frame:
                    raise ValueError(f"{path.name}: declared axes conflict with native receipts")
                row["axis_id"] = frame
            yield row


def write_table(path, keys, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=keys, delimiter="\t", lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def run(args):
    if __package__:
        from .paired_platform_qc import file_hash, publish, reader
    else:
        from paired_platform_qc import file_hash, publish, reader
    analysis = any((args.calibration, args.target, args.groups, args.output, args.apply))
    inputs = {k: getattr(args, k) for k in ("calibration","target","groups") if getattr(args,k)}
    for i, item in enumerate(args.axis_from or []):
        inputs[f"projection_receipt_{i+1}"] = item
    if args.reference_dir:
        if not args.axis_from:
            raise ValueError("--reference-dir requires --axis-from projection receipts")
        for name in ("gwas.json","pca_loadings.tsv","structure_receipt.json"):
            inputs["frozen_fit_"+name] = args.reference_dir/name
    before = {k:file_hash(path) for k,path in inputs.items()}
    frame = None
    if args.axis_from:
        receipts = [json.loads(file.read_text(encoding="utf-8-sig")) for file in args.axis_from]
        frame = projection_axis_id(receipts, args.reference_dir)
    if not analysis:
        if not frame:
            raise ValueError("supply the review inputs or --axis-from")
        if any(before[k] != file_hash(path) for k,path in inputs.items()):
            raise ValueError("a projection receipt or frozen fit changed during review")
        print(frame)
        return
    if not all((args.calibration,args.target,args.groups,args.output)):
        raise ValueError("review requires --calibration, --target, --groups and --output")
    if args.axis_from and len(args.axis_from) != 5:
        raise ValueError("for review supply five receipts: calibration reference/raw/masked, target raw/masked")
    dest = args.output.absolute()
    if os.path.lexists(dest):
        raise FileExistsError(f"output already exists: {dest}")
    with reader(args.groups) as stream:
        groups = [line.rstrip("\r\n") for line in stream]
    report, rows = review(read_table(reader, args.calibration, CALIBRATION, frame),
                          read_table(reader, args.target, TARGET, frame), groups, args.apply)
    report["source_sha256"] = before
    if any(before[k] != file_hash(path) for k,path in inputs.items()):
        raise ValueError("an input changed during review")
    stage = Path(tempfile.mkdtemp(prefix=".paired-projection-", dir=dest.parent))
    try:
        write_table(stage/"coordinates.tsv", OUTPUT, rows)
        write_table(stage/"group_evidence.tsv", ("group", *EVIDENCE), (dict(group=g,**e) for g,e in report["groups"].items()))
        (stage/"run.json").write_text(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False)+"\n", encoding="utf-8")
        publish(stage, dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--calibration", type=Path, help="held-out paired reference, raw and masked PC1/PC2")
    ap.add_argument("--target", type=Path, help="independent target raw and masked PC1/PC2 only")
    ap.add_argument("--groups", type=Path, help="prespecified group names, one per line")
    ap.add_argument("--output", type=Path, help="new directory for report and derived coordinates")
    ap.add_argument("--apply", action="store_true", help="adopt masked coordinates only for groups supported by calibration")
    ap.add_argument("--axis-from", nargs="+", type=Path, metavar="PROJECT_RECEIPT", help="derive the common axis ID from native projection receipts")
    ap.add_argument("--reference-dir", type=Path, help="also verify frozen native PCA model, loadings and scale")
    args = ap.parse_args()
    try:
        run(args)
    except (ValueError, OSError, EOFError, csv.Error) as exc:
        ap.exit(2, f"paired_projection_review: {exc}\n")


def _native_entry():
    main()


"""Prepare exact regional Gaussian sufficient statistics from a sorted sample TSV."""
import argparse
import csv
from decimal import Decimal
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def summarize(blocks, markers, covariates, outcome_unit):
    p, q = len(markers), len(covariates) + 1
    if not 2 <= p <= 512 or q > 65 or not outcome_unit.strip():
        raise ValueError("Declare two to 512 regional markers, at most 64 covariates and an outcome unit")
    names = list(covariates) + list(markers)
    if len(set(names)) != len(names) or any(not str(n).strip() for n in names):
        raise ValueError("Distinct named columns are required")
    triangle, origin, count = None, None, 0
    for block in blocks:
        a = np.asarray(block, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != q + p or not np.isfinite(a).all():
            raise ValueError("Incomplete or nonfinite covariate, dosage or outcome in input")
        if not len(a):
            continue
        if np.any((a[:, q-1:-1] < 0) | (a[:, q-1:-1] > 2)):
            raise ValueError("Regional genotype dosages must be in [0,2]")
        if origin is None:
            origin = a[0].copy()
        centered = np.column_stack((np.ones(len(a)), a - origin))
        stack = centered if triangle is None else np.vstack((triangle, centered))
        triangle = np.linalg.qr(stack, mode="r")
        count += len(a)
    if count <= q + p or triangle is None:
        raise ValueError("This regional route requires more complete observations than fitted columns")
    nuisance = triangle[:q, :q]
    norms = np.linalg.norm(nuisance, axis=0)
    if np.any(norms == 0) or np.linalg.matrix_rank(nuisance / norms) != q:
        raise ValueError("Redundant covariates in the nuisance design")
    genotype = triangle[1:, q:q + p]
    scales = np.linalg.norm(genotype, axis=0) / math.sqrt(count - 1)
    if np.any(scales == 0):
        raise ValueError("A marker has no observed variation")
    marker_norms = np.linalg.norm(genotype, axis=0)
    direction = genotype / marker_norms
    # Equivalent genotype columns require a separate group prior in the individual route.
    cor = direction.T @ direction
    if np.any(np.abs(cor[np.triu_indices(p, 1)]) >= 1 - 64 * np.finfo(float).eps):
        raise ValueError("Indistinguishable marker directions: declare one representative per direction")
    residual = triangle[q:, q:].copy()
    residual[:, :p] /= scales
    gram = residual.T @ residual
    if not np.isfinite(gram).all() or np.any(np.diag(gram) <= 0):
        raise ValueError("Unrepresentable or zero residual energy; check outcome units and design")
    if np.any(np.sqrt(np.diag(gram)[:p]) / math.sqrt(count - 1) < 1e-10):
        raise ValueError("A marker is absorbed by the covariates")
    if np.linalg.norm(residual[:, -1]) <= 64*np.finfo(float).eps*np.linalg.norm(triangle[:, -1]):
        raise ValueError("The outcome has no numerically supported residual variation after adjustment")
    return dict(schema="oryvia.regional_gaussian_ss.v1", sample_n=count,
                nuisance_rank=q, contrast_n=count - q, markers=list(markers),
                covariates=list(covariates), unit=outcome_unit,
                dosage_sd=scales.tolist(), XtX=gram[:p, :p].tolist(),
                Xty=gram[:p, p].tolist(), yty=float(gram[p, p]))


def parse_value(text):
    value = float(text)
    if not math.isfinite(value) or (value == 0 and Decimal(text) != 0):
        raise ValueError("An input value is not representable at the declared units")
    return value


def prepare_table(source, unit, block_size):
    if block_size < 1:
        raise ValueError("Block size must be positive")
    opener = gzip.open if source.name.endswith(".gz") else open
    with opener(source, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not {"sample_id", "phenotype"} <= set(fields):
            raise ValueError("Expected one unique sample_id and phenotype column")
        covs = [f for f in fields if f.startswith("cov_")]
        markers = [f for f in fields if f.startswith("marker_")]
        if len(fields) != len(covs) + len(markers) + 2:
            raise ValueError("Use cov_ and marker_ prefixes for the model columns")

        def blocks():
            prior = None
            chunk = []
            for i, row in enumerate(reader, 2):
                ident = row["sample_id"]
                if None in row or not ident or (prior is not None and ident <= prior):
                    raise ValueError(f"Expected complete, uniquely ID-sorted rows at line {i}")
                prior = ident
                try:
                    chunk.append([parse_value(row[n]) for n in [*covs, *markers, "phenotype"]])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Declare a common complete cohort before fitting: row {i}") from exc
                if len(chunk) == block_size:
                    yield chunk
                    chunk = []
            if chunk:
                yield chunk

        result = summarize(blocks(), markers, covs, unit)
    return result


def _native_entry():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True, type=Path)
    parser.add_argument("--unit", required=True)
    parser.add_argument("--block-size", type=int, default=2048)
    parser.add_argument("--request", action="store_true", help="Write a method request for GenoEffects or ORYVIA Workstation")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with args.table.open("rb") as source:
        before = hashlib.file_digest(source, "sha256").hexdigest()
    result = prepare_table(args.table, args.unit, args.block_size)
    with args.table.open("rb") as source:
        if before != hashlib.file_digest(source, "sha256").hexdigest():
            raise ValueError("Input changed during preparation")
    result["input_sha256"] = before
    if args.request:
        settings = json.loads(Path(__file__).with_name("config.json").read_bytes())
        result = {"method_id": "bayesian_sparse", "payload": {"regional_sufficient": result},
                  "config": {"mode": "manual", "L": settings["L"],
                  "scaled_prior_variance": settings["scaled_prior_variance"],
                  "estimate_residual_variance": settings["estimate_residual_variance"],
                  "estimate_prior_variance": False, "refine": False,
                  "kinship_h2": 0, "credible_mass": settings["mass"],
                  "min_abs_corr": settings["purity"], "max_iter": settings["max_iter"], "tol": settings["tol"]}}
    encoded = json.dumps(result, allow_nan=False) + "\n"
    with args.out.open("x", encoding="utf-8") as output:
        output.write(encoded)

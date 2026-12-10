"""Estimate within-tester marginal marker effects in a genotyped target roster.

This reference regression has no environment interaction. It fits historical
yields on at most 64 principal components of the dosage and heterozygosity
contrasts. All standardization, loadings and regression coefficients are
estimated exclusively from materials with observed historical yields.
"""
import csv
import io
import math
from collections import Counter, defaultdict

import numpy as np


_METHOD = "additive_ols64"
_TRAINING = {"environment", "hybrid", "tester", "yield"}
_ROSTER = {"environment", "hybrid", "tester"}
_MISSING = {"", ".", "na", "nan", "n/a", "null"}
_CALLS = {"0": 0, "1": 1, "2": 2, "0.0": 0, "1.0": 1, "2.0": 2,
          "-1": -1, "-1.0": -1, **dict.fromkeys(_MISSING, -1)}


def _table(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("A non-empty tab-separated table is required.")
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff"), newline=""), delimiter="\t", strict=True)
    header = [name.strip() for name in next(reader)]
    if not all(header) or len(set(header)) != len(header):
        raise ValueError("Column names must be non-empty and unique.")
    def rows():
        for line in reader:
            if not line:
                continue
            if len(line) != len(header):
                raise ValueError(f"Incorrect number of fields on line {reader.line_num}.")
            yield [value.strip() for value in line]
    return header, rows()


def _records(text, training, testers):
    header, lines = _table(text)
    expected = _TRAINING if training else _ROSTER
    if set(header) != expected:
        raise ValueError("Expected exactly these columns: " + ", ".join(sorted(expected)))
    seen = set()
    records = []
    omitted = 0
    for line in lines:
        row = dict(zip(header, line))
        env, hybrid, tester = (row[k] for k in ("environment", "hybrid", "tester"))
        if not (env and hybrid and tester):
            raise ValueError("Environment, hybrid and tester identifiers are required.")
        key = env, hybrid
        if key in seen:
            raise ValueError(f"Duplicate environment/hybrid row: {env}, {hybrid}.")
        seen.add(key)
        if testers.setdefault(hybrid, tester) != tester:
            raise ValueError(f"Inconsistent tester for hybrid {hybrid}.")
        if training:
            if row["yield"].lower() in _MISSING:
                omitted += 1
                continue
            value = float(row["yield"])
            if not math.isfinite(value):
                raise ValueError("Historical yields must be finite or explicitly missing.")
            records.append((env, hybrid, tester, value))
        else:
            records.append((env, hybrid, tester))
    if not records:
        raise ValueError("No usable rows in the historical table or target roster.")
    return records, omitted


def _genotypes(text, required):
    header, lines = _table(text)
    if header[0] != "hybrid" or len(header) < 2:
        raise ValueError("The genotype matrix must start with hybrid, followed by marker IDs.")
    names, values, seen = [], [], set()
    for line in lines:
        hybrid = line[0]
        if not hybrid or hybrid in seen:
            raise ValueError("Empty or duplicate hybrid ID in genotype matrix: " + hybrid)
        seen.add(hybrid)
        if hybrid not in required:
            continue
        try:
            row = np.fromiter((_CALLS[value.lower()] for value in line[1:]),
                              dtype=np.int8, count=len(header)-1)
        except KeyError as exc:
            raise ValueError(f"Unrecognized genotype for {hybrid}: {exc.args[0]!r}. Use hard calls 0, 1, 2 or missing.") from exc
        names.append(hybrid)
        values.append(row)
    absent = sorted(required - set(names))
    if absent:
        raise ValueError("Missing genotype record for hybrid " + absent[0])
    order = sorted(range(len(names)), key=names.__getitem__)
    ids = {names[i]: j for j, i in enumerate(order)}
    return ids, {name: j for j, name in enumerate(header[1:])}, np.stack([values[i] for i in order])


def _loadings(matrix, rank):
    """Randomized SVD, four power iterations, ten oversamples, fixed seed."""
    transposed = matrix.shape[0] < matrix.shape[1]
    a = matrix.T if transposed else matrix
    probe = np.random.RandomState(137).normal(size=(a.shape[1], rank + 10))
    # Orthogonalizing by QR between powers spans the same space as LU normalization.
    for _ in range(4):
        probe = np.linalg.qr(a @ probe, mode="reduced")[0]
        probe = np.linalg.qr(a.T @ probe, mode="reduced")[0]
    q = np.linalg.qr(a @ probe, mode="reduced")[0]
    left, _, right = np.linalg.svd(q.T @ a, full_matrices=False)
    return q @ left[:, :rank] if transposed else right[:rank].T


def _scores(genotypes, training_rows):
    history = genotypes[training_rows]
    valid = history >= 0
    count = valid.sum(axis=0)
    parts = []
    for heterozygosity in (False, True):
        raw = genotypes == 1 if heterozygosity else genotypes
        ref = raw[training_rows]
        mu = np.where(valid, ref, 0).sum(axis=0) / np.maximum(count, 1)
        sd = np.sqrt(np.where(valid, (ref-mu)**2, 0).sum(axis=0) / np.maximum(count, 1))
        keep = (count >= 5) & (sd > 1e-6)
        if keep.any():
            parts.append(np.where(genotypes[:, keep] >= 0,
                                  (raw[:, keep] - mu[keep]) / sd[keep], 0.))
    if not parts:
        raise ValueError("No varying contrast has at least five typed historical hybrids.")
    matrix = np.column_stack(parts)
    rank = min(64, len(training_rows) - 1, max(1, matrix.shape[1] - 1))
    if rank < 1:
        raise ValueError("Insufficient historical hybrids to fit the projection.")
    return matrix @ _loadings(matrix[training_rows], rank) / math.sqrt(matrix.shape[1]), rank


def _historical_precision(text, target_environments):
    header, rows = _table(text)
    if set(header) != {"environment", "marker", "se", "design_se"}:
        raise ValueError("Expected historical precision columns: environment, marker, se, design_se.")
    groups = defaultdict(list)
    seen = set()
    for line in rows:
        row = dict(zip(header, line))
        key = row["environment"], row["marker"]
        if not all(key) or key in seen:
            raise ValueError("Empty or duplicate environment/marker in historical precision table.")
        seen.add(key)
        if key[0] in target_environments:
            raise ValueError("Historical precision must exclude target trial environments.")
        se, design = float(row["se"]), float(row["design_se"])
        if not all(math.isfinite(v) and v > 0 for v in (se, design)):
            raise ValueError("Each historical SE and design factor must be finite and positive.")
        groups[key[0]].append(math.log(se) - math.log(design))
    if len(groups) < 2:
        raise ValueError("Historical precision requires at least two distinct past trial environments.")
    # Every trial contributes one median regardless of its number of reported loci.
    return float(np.median([np.median(values) for values in groups.values()])), len(groups)


def _source_effects(text, target_environments):
    header, rows = _table(text)
    if set(header) != {"environment", "marker", "beta"}:
        raise ValueError("Expected source-effect columns: environment, marker, beta.")
    environment = None
    effects = {}
    for line in rows:
        row = dict(zip(header, line))
        e, m = row["environment"], row["marker"]
        if not e or not m or e in target_environments:
            raise ValueError("The named historical source must be distinct from all target trials.")
        if environment is not None and e != environment:
            raise ValueError("Supply a single historical source environment for the direction comparison.")
        if m in effects:
            raise ValueError("Duplicate source marker: " + m)
        environment = e
        value = None if row["beta"].lower() in _MISSING else float(row["beta"])
        if value is not None and not math.isfinite(value):
            raise ValueError("Source effects must be finite or explicitly missing.")
        effects[m] = value
    if not effects:
        raise ValueError("The historical source-effect table is empty.")
    return environment, effects


def project_baseline(training_tsv, genotypes_tsv, roster_tsv, markers, precision_tsv=None,
                     source_effects_tsv=None):
    """Return point estimates in historical yield units per coded allele."""
    if not isinstance(markers, (list, tuple)) or not markers or not all(
        isinstance(m, str) and m.strip() for m in markers
    ):
        raise ValueError("Supply a non-empty list of focal marker identifiers.")
    markers = [m.strip() for m in markers]
    if len(set(markers)) != len(markers):
        raise ValueError("Duplicate focal marker identifier.")
    testers = {}
    history, missing = _records(training_tsv, True, testers)
    roster, _ = _records(roster_tsv, False, testers)
    historical_hybrids = {r[1] for r in history}
    target_hybrids = {r[1] for r in roster}
    if {(r[0], r[1]) for r in history}.intersection((r[0], r[1]) for r in roster):
        raise ValueError("The same environment/hybrid observation appears in training and target.")
    ids, columns, genotype = _genotypes(genotypes_tsv, historical_hybrids | target_hybrids)
    for m in markers:
        if m not in columns:
            raise ValueError(f"Focal marker {m!r} is absent from the genotype matrix.")
    train_ids = [ids[r[1]] for r in history]
    scores, rank = _scores(genotype, np.unique(train_ids))
    x = scores[train_ids].copy()
    y = np.asarray([r[3] for r in history])
    env_counts = Counter(row[0] for row in history)
    blocks = defaultdict(list)
    for i, (environment, _, tester, _) in enumerate(history):
        blocks[environment, tester].append(i)
    for indices in blocks.values():
        x[indices] -= x[indices].mean(axis=0)
        y[indices] -= y[indices].mean()
    w = np.array([1. / env_counts[r[0]] for r in history])
    sw = np.sqrt(w / w.sum())
    beta, _, regression_rank, _ = np.linalg.lstsq(x * sw[:, None], y * sw, rcond=1e-8)
    if not regression_rank:
        raise ValueError("Historical genotypes have no identifiable within-tester yield contrast.")
    eta = scores @ beta
    target_environments = {r[0] for r in roster}
    source = _source_effects(source_effects_tsv, target_environments) if source_effects_tsv is not None else None
    precision = None
    if precision_tsv is not None:
        precision = _historical_precision(precision_tsv, target_environments)
    sites = defaultdict(list)
    for environment, hybrid, tester in roster:
        sites[environment].append((ids[hybrid], tester))
    results, omitted = [], []
    for environment, members in sorted(sites.items()):
        at = np.array([m[0] for m in members])
        group = np.array([m[1] for m in members])
        for marker in markers:
            dosage = genotype[at, columns[marker]].astype(float)
            ok = dosage >= 0
            tested, counts = np.unique(group[ok], return_counts=True)
            ok &= np.isin(group, tested[counts >= 3])
            n = int(ok.sum())
            base = dict(environment=environment, marker=marker, n=n)
            if n < 35:
                omitted.append(dict(**base, reason="fewer_than_35_informative_hybrids"))
                continue
            contrast = dosage[ok].copy()
            strata = group[ok]
            for tester in np.unique(strata):
                take = strata == tester
                contrast[take] -= contrast[take].mean()
            denominator = float(contrast @ contrast)
            if denominator < 4:
                omitted.append(dict(**base, reason="insufficient_within_tester_dosage_variation"))
                continue
            mean = float(contrast @ eta[at[ok]] / denominator)
            result = dict(**base, mean=mean)
            if precision is not None:
                try:
                    result["measurement_se"] = math.exp(precision[0] - .5 * math.log(denominator))
                except OverflowError as exc:
                    raise ValueError("Historical precision exceeds the numeric range.") from exc
                if result["measurement_se"] == 0:
                    raise ValueError("Historical precision is too small to represent on this scale.")
            if source is not None:
                reference = source[1].get(marker)
                result["source_beta"] = reference
                if reference is None or reference == 0. or mean == 0.:
                    result["direction_change"] = "undetermined"
                else:
                    # Compare the signs directly, including values whose product would underflow.
                    result["direction_change"] = "opposite" if (reference < 0.) != (mean < 0.) else "same"
            results.append(result)
    return dict(method=_METHOD, rank=rank, regression_rank=int(regression_rank),
                results=results, omitted=omitted, n_results=len(results),
                historical_hybrids=len(historical_hybrids),
                historical_target_overlap=len(historical_hybrids & target_hybrids),
                missing_historical_yields=missing, design_markers=len(columns),
                precision_history_environments=precision[1] if precision is not None else 0,
                source_environment=source[0] if source is not None else None)

"""Reproduce the two fixed-design projection coverage panels in the research report."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

for thread_variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[thread_variable] = "1"

import numpy as np


SEEDS = (173, 307, 49111, 49117, 49121, 49123, 49133, 49139, 49141, 49157)
TRAITS = ["signal_higher", "signal_lower"]


def generate(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, 2, 0]))
    n, m = 180, 72
    # The archived multi-scenario design shuffled this vector before drawing
    # covariates, including in its independent-Gaussian scenario.
    groups = np.where(np.arange(n) % 2, 1.0, -1.0)
    rng.shuffle(groups)
    covariate = rng.normal(size=n)
    dosage = rng.binomial(1, np.full((n, m), 0.35)).astype(float)
    effects = np.zeros(m)
    effects[:4] = [0.8, -0.8, 0.8, -0.8]
    effects[4:16] = np.tile([0.1, -0.1], 6)
    score = dosage @ effects
    mean = np.column_stack((score + 0.4 * covariate, -0.8 * score + 0.25 * covariate))
    phenotype = mean + rng.normal(size=(n, 2))
    names = [f"H{i:03d}" for i in range(m)]
    dataset = dict(X=dosage.tolist(), Y=phenotype.tolist(), C=covariate[:, None].tolist(), K=None,
                   sample_ids=[f"SYN_{i:03d}" for i in range(n)], hap_names=names, trait_names=TRAITS,
                   encoding={"mode": "binary"}, metadata={"synthetic": True, "benchmark_seed": seed,
                   "scenario": "independent_gaussian"})
    nuisance = np.column_stack((np.ones(n), covariate))
    targets = {}
    for j, name in enumerate(names):
        x = dosage[:, j]
        residual = x - nuisance @ np.linalg.lstsq(nuisance, x, rcond=None)[0]
        denominator = residual @ residual
        if denominator <= 1e-12:
            raise ValueError(f"Unidentifiable projection for {name} in seed {seed}")
        for k, trait in enumerate(TRAITS):
            targets[name, trait] = float(residual @ mean[:, k] / denominator)
    return dataset, targets


def evaluate(engine, seed, historical):
    dataset, targets = generate(seed)
    config = dict(bayes_backend="single_trait_eb", modules=["association"], min_carriers=3,
                  credible_mass=0.90, delta=0.15, eb_grid_size=30, eb_max_iter=1000, eb_tol=1e-8,
                  reference_confidence_level=0.90, reference_interval_scope="whole_analysis",
                  robustness={"enabled": False}, directions=dict(zip(TRAITS, ("higher", "lower"))))
    if historical:
        config.update(eb_mixture_prior="uniform", eb_se_adjustment="none")
    rows = engine.run_analysis(dataset, config)["pattern_rows"]
    seen = set()
    counts = dict(projections=len(rows), credible=0, pointwise=0, simultaneous=0)
    for row in rows:
        key = (row["hap"], row["trait"])
        if key in seen or key not in targets or row["status"] != "OK":
            raise ValueError(f"Duplicate, unexpected or failed output {key} in seed {seed}")
        seen.add(key)
        truth = targets[key]
        lower, upper = row["benefit_q05"], row["benefit_q95"]
        if row["trait"] == TRAITS[1]:
            lower, upper = -upper, -lower
        counts["credible"] += int(lower <= truth <= upper)
        counts["pointwise"] += int(row["raw_reference_lower"] <= truth <= row["raw_reference_upper"])
        counts["simultaneous"] += int(row["simultaneous_reference_lower"] <= truth <= row["simultaneous_reference_upper"])
    if seen != targets.keys():
        raise ValueError(f"Missing projection output in seed {seed}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core-root", type=Path, help="Override the scientific source directory.")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    core = args.core_root or next((p for p in (root / "application", root / "src/oryvia_science/_core")
                                   if (p / "engine.py").is_file()), None)
    if core is None or not (core / "engine.py").is_file():
        parser.error("Choose the source directory that contains engine.py with --core-root.")
    sys.path.insert(0, str(core.resolve()))
    import engine
    if Path(engine.__file__).resolve().parent != core.resolve():
        raise RuntimeError("The engine did not load from the selected source tree.")
    reference = next(p for p in (root / "publication/SUPPLEMENTARY_COUNTS.tsv",
                                 root / "docs/paper/SUPPLEMENTARY_COUNTS.tsv") if p.is_file())
    with reference.open(encoding="utf-8-sig", newline="") as stream:
        expected = {}
        for row in csv.DictReader(stream, delimiter="\t"):
            if row["experiment"] != "fixed_projection":
                continue
            key = row["setting"], int(row["replicate_or_seed"]), row["measure"]
            if key in expected:
                raise ValueError(f"Duplicate projection reference in {reference.name}: {key}")
            expected[key] = int(row["value"])
    observed = {}
    totals = {}
    seed_rows = []
    for setting in ("current_default", "historical_settings"):
        totals[setting] = {}
        for i, seed in enumerate(SEEDS):
            panel = "original" if i < 2 else "additional"
            counts = evaluate(engine, seed, setting == "historical_settings")
            seed_rows.append({"setting": setting, "panel": panel, "seed": seed, **counts})
            panel_counts = totals[setting].setdefault(panel, {})
            for measure, value in counts.items():
                observed[setting + "_" + panel, seed, measure] = value
                panel_counts[measure] = panel_counts.get(measure, 0) + value
    if observed != expected:
        diffs = [(k, expected.get(k), observed.get(k)) for k in sorted(expected.keys() | observed.keys())
                 if expected.get(k) != observed.get(k)]
        raise SystemExit(f"Projection counts differ from the research supplement: {diffs}")
    print(json.dumps({"seeds": len(SEEDS), "settings": len(totals), "verified_counts": len(observed),
                      "totals": totals, "seed_rows": seed_rows}, indent=2))


if __name__ == "__main__":
    main()

"""GWAS front door sharing the population scanner's file readers and coding rules."""

from __future__ import annotations

import csv
import gc
import time
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sys
import tempfile

from cli_exit_codes import UsageArgumentParser
from gwas_auto import population_defaults, table_rows

# numpy and the shared engine load on first use, so that --help does not wait for them (the scan needs them anyway).
class _Lazy:
    def __init__(self, module):
        self._module = module
    def __getattr__(self, name):
        import importlib
        return getattr(importlib.import_module(self._module), name)


np = _Lazy('numpy')
pop = _Lazy('population_workflow')


def prepare_structure(*args, **kwargs):
    from gwas_models import prepare_structure as implementation
    return implementation(*args, **kwargs)


def write_table(*args, **kwargs):
    from gwas_models import write_table as implementation
    return implementation(*args, **kwargs)


def pairwise_dosage_r(*args, **kwargs):
    from structure_ld import pairwise_dosage_r as implementation
    return implementation(*args, **kwargs)


MAX_PAIRS = 2_000_000  # the same value as structure_ld.MAX_PAIRS (a test checks it)

# Dense reference and target PCA operations materialize several float64 copies.
# LD and association use a mapped dosage file instead.
MAX_PCA_CELLS = 10_000_000


def save_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def sources(args):
    files = [("genotype", args.genotypes), ("variant_map", args.variant_map)]
    if args.stage == "scan":
        files += [("phenotype", args.phenotypes), ("covariates", args.covariates)]
    return [
        {"role": role, "path": path.resolve(), "name": path.name} for role, path in files if path
    ]


class _SamplesByMarkers:
    """The genotype set as samples x markers copies of A1 (NaN for missing), read in place from a 2-bit store.

    Only the blocks that are asked for are decoded; dosages() gives the same values as the memmap of the other stores.
    """

    def __init__(self, store):
        self._store = store
        self.shape = (store.samples, store.markers)
        self.size = store.samples * store.markers

    def __array__(self, dtype=None, copy=None):
        dense = self._store.dosages(np.arange(self.shape[0]), np.arange(self.shape[1]))
        return dense if dtype is None else dense.astype(dtype)

    def __getitem__(self, key):
        rows, cols = key if isinstance(key, tuple) else (key, slice(None))
        chosen_rows = np.arange(self.shape[0])[rows]
        chosen_cols = np.arange(self.shape[1])[cols]
        block = self._store.dosages(np.atleast_1d(chosen_rows), np.atleast_1d(chosen_cols))
        return block.reshape(np.shape(chosen_rows) + np.shape(chosen_cols))


@contextmanager
def genotype_panel(files, config, scratch):
    """Decode each file exactly as in population_workflow.run_population."""
    from oryvia_core import genotype_store

    src = {f["role"]: f for f in files}
    with closing(pop._create_db(scratch)) as db:
        source = src["genotype"]
        reader = pop._import_vcf if pop._is_vcf(source["path"]) else pop._import_matrix
        ids, m, dtype, orientation, filter_qc = reader(source, scratch, db, config, None)
        if "variant_map" in src:
            pop._variant_map(src["variant_map"], db, matrix_counts_alt=True)
        columns = ("marker_id", "chromosome", "position", "effect_allele", "other_allele", "ref", "alt")
        cursor = db.execute(
            "SELECT marker_id,chromosome,position," + pop._allele_select(db) + " FROM variants v ORDER BY idx"
        )
        variants = [dict(zip(columns, row)) for row in cursor]
        store_path = scratch / pop.STORE_FILES[dtype]
        if dtype == pop.BED2:
            store = genotype_store.BedStore(store_path, len(ids), m)
            try:
                yield ids, variants, _SamplesByMarkers(store), filter_qc
            finally:
                store.close()
            return
        shape = (len(ids), m) if orientation == "samples_by_markers" else (m, len(ids))
        mmap = np.memmap(store_path, mode="r", dtype=dtype, shape=shape)
        try:
            matrix = mmap if orientation == "samples_by_markers" else mmap.T
            yield ids, variants, matrix, filter_qc
        finally:
            mmap._mmap.close()


def dosages(matrix):
    x = np.array(matrix, dtype=float, copy=True)
    x[x < 0] = np.nan  # The shared GT decoder reserves -1 for missing hard calls.
    return x


def ld_table(path, panel, variants, args):
    if (
        args.window_bp < 0
        or not 3 <= args.min_pair_n <= panel.shape[0]
        or not 1 <= args.max_pairs <= MAX_PAIRS
    ):
        raise ValueError(
            "LD requires a nonnegative window, at least 3 paired samples and a valid comparison budget."
        )
    for v in variants:
        if not v["chromosome"] or not v["position"]:
            raise ValueError(
                "Physical-window LD requires a positive position and chromosome for every marker."
            )
    order = sorted(
        range(len(variants)),
        key=lambda j: (
            variants[j]["chromosome"],
            variants[j]["position"],
            variants[j]["marker_id"],
        ),
    )
    counts = {"estimated": 0, "constant_on_overlap": 0, "insufficient_pair_n": 0}
    start, total = 0, 0
    labels = [
        "chromosome",
        "marker_a",
        "position_a",
        "effect_allele_a",
        "other_allele_a",
        "marker_b",
        "position_b",
        "effect_allele_b",
        "other_allele_b",
        "n_pair",
        "r",
        "r2",
        "status",
    ]
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(labels)
        for i, j in enumerate(order):
            b = variants[j]
            while start < i:
                a = variants[order[start]]
                if (
                    a["chromosome"] == b["chromosome"]
                    and b["position"] - a["position"] <= args.window_bp
                ):
                    break
                start += 1
            if total + i - start > args.max_pairs:
                raise ValueError(
                    "LD pair budget exceeded; reduce the window or explicitly raise --max-pairs."
                )
            y = dosages(panel[:, j])
            for h in range(start, i):
                k = order[h]
                a = variants[k]
                r, n, status = pairwise_dosage_r(dosages(panel[:, k]), y, args.min_pair_n)
                writer.writerow(
                    [
                        b["chromosome"],
                        a["marker_id"],
                        a["position"],
                        a["effect_allele"],
                        a["other_allele"],
                        b["marker_id"],
                        b["position"],
                        b["effect_allele"],
                        b["other_allele"],
                        n,
                        r,
                        None if r is None else r * r,
                        status,
                    ]
                )
                counts[status] += 1
            total += i - start
    return counts


def projection(args, ids, variants, panel, out):
    """Least-squares projection onto fixed reference axes on observed markers."""
    from scipy.linalg import svd

    ref = args.reference
    receipt = json.loads((ref / "gwas.json").read_text("utf8"))
    if receipt.get("stage") != "pca" or receipt.get("ploidy") != args.ploidy:
        raise ValueError("Projection requires a PCA reference at the same declared ploidy.")
    if receipt.get("encoding") != "dosage":
        raise ValueError("Projection requires an allele-dosage reference.")
    if receipt.get("assembly") != args.assembly or (
        not args.assembly and not args.assume_same_coding
    ):
        raise ValueError(
            "Specify the same reference assembly in PCA and projection, or confirm unlabelled coding for both."
        )
    structure_path = ref / "structure_receipt.json"
    load_path = ref / "pca_loadings.tsv"
    if (
        pop._sha(load_path) != receipt["pca_loadings_sha256"]
        or pop._sha(structure_path) != receipt["structure_receipt_sha256"]
    ):
        raise ValueError(
            "The reference structure or loading file differs from the recorded PCA fit."
        )
    data = json.loads(structure_path.read_text("utf8"))["pca"]
    scales = np.asarray(data["singular_values"], dtype=float)
    if not len(scales):
        raise ValueError("No PC was retained; select reference axes before projection.")
    pc_names = [f"PC{i + 1}" for i in range(len(scales))]
    target = {v["marker_id"]: (j, v) for j, v in enumerate(variants)}
    columns = []
    reversals = []
    means = []
    standardized = []
    vectors = []
    alignment = []
    with load_path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            marker = row["marker_id"]
            matched = target.get(marker)
            if matched is None:
                alignment.append([marker, "absent"])
                continue
            j, v = matched
            if (row["chromosome"] or v["chromosome"]) and (
                row["chromosome"] != v["chromosome"] or row["position"] != str(v["position"])
            ):
                raise ValueError("Coordinate mismatch for " + marker)
            # Older projection files were written under the ALT-counted contract.
            anchor = (row.get("other_allele", row["ref"]).upper(),
                      row.get("effect_allele", row["alt"]).upper())
            other = tuple(str(v[k] or "").upper() for k in ("other_allele", "effect_allele"))
            if all(anchor) and all(other):
                if anchor == other:
                    status = "same"
                elif anchor == other[::-1]:
                    status = "reversed"
                else:
                    raise ValueError("Allele mismatch for " + marker)
            elif args.assume_same_coding:
                status = "user_confirmed_same"
            else:
                raise ValueError(
                    "Alleles unavailable for "
                    + marker
                    + "; independently verify marker coding before using --assume-same-coding."
                )
            columns.append(j)
            reversals.append(status == "reversed")
            means.append(float(row["mean_dosage"]))
            standardized.append(float(row["dosage_scale"]))
            vectors.append([float(row[c]) for c in pc_names])
            alignment.append([marker, status])
    if not columns:
        raise ValueError("No matching reference markers.")
    v = np.array(vectors)
    means = np.array(means)
    standardized = np.array(standardized)
    flips = np.array(reversals)
    write_table(out / "projection_markers.tsv", ["marker_id", "status"], alignment)
    results = []
    baseline = []
    least_squares = []
    support = []
    succeeded = 0
    variance = np.asarray(data["component_variance"])
    residual = data["residual_variance"]
    # If the numerical rank of the fitted matrix equals k, use its low-rank limit.
    signal = np.maximum(0.0, variance - residual)
    active = signal > np.finfo(float).eps * variance[0]
    use_prior = residual > np.finfo(float).eps * variance[0]
    last_key = None
    basis = None
    for i, sample in enumerate(ids):
        x = dosages(panel[i, columns])
        x[flips] = args.ploidy - x[flips]
        use = np.isfinite(x)
        z = (x[use] - means[use]) / standardized[use]
        V = v[use]
        observed_score = z @ V
        baseline.append(
            [sample, *((observed_score / scales) if use.any() else [None] * len(scales))]
        )
        key = use.tobytes()
        if key != last_key:
            if use.sum() >= len(scales):
                u, s, vt = svd(V, full_matrices=False, check_finite=False)
                rank = int(np.count_nonzero(s > s[0] * (np.finfo(float).eps * max(V.shape))))
                gain = float(1 / s[-1]) if rank == len(scales) else None
                basis = (vt.T / s) @ u.T if gain is not None else None
            else:
                rank = int(np.linalg.matrix_rank(V)) if use.any() else 0
                gain = None
                basis = None
            last_key = key
            conditional = None
            if use_prior and active.any() and rank == len(scales):
                W = V[:, active]
                system = W.T @ W + np.diag(residual / signal[active])
                # Conditional expectation of *missing* features only. Measured
                # features contribute with their original observed dosages.
                missing_gram = (np.eye(len(scales)) - V.T @ V)[:, active]
                conditional = np.linalg.solve(system, missing_gram.T).T
        if basis is not None:
            ls = basis @ z
            least_squares.append([sample, *(ls / scales)])
            if args.estimator == "least-squares" or not use_prior:
                t = ls
            else:
                t = observed_score.copy()
                if conditional is not None:
                    t += conditional @ observed_score[active]
            results.append([sample, *(t / scales)])
            status = "estimated"
            succeeded += 1
        else:
            results.append([sample, *([None] * len(scales))])
            status = "unidentifiable"
            least_squares.append([sample, *([None] * len(scales))])
        support.append([sample, int(use.sum()), rank, gain, status])
    write_table(out / "principal_components.tsv", ["sample_id", *pc_names], results)
    write_table(out / "mean_imputed_projection.tsv", ["sample_id", *pc_names], baseline)
    write_table(out / "least_squares_projection.tsv", ["sample_id", *pc_names], least_squares)
    write_table(
        out / "projection_support.tsv",
        [
            "sample_id",
            "observed_reference_markers",
            "observed_loading_rank",
            "max_score_noise_gain",
            "status",
        ],
        support,
    )
    return dict(
        status="complete" if succeeded == len(ids) else "partial",
        estimated=succeeded,
        reference_model_sha256=pop._sha(ref / "gwas.json"),
        reference_markers=len(alignment),
        matched_markers=len(columns),
        algorithm=args.estimator,
        scale="reference sample eigenvector units; divides the estimated complete-data projection by reference singular values",
        prior="PPCA with reference mean discarded eigenvalue; conditional expectation on measured features; rank-deficient observations withheld; zero residual uses the exact low-rank limit",
        baseline="training-mean imputation; estimate = V_observed.T @ standardized_target / reference_singular_values",
        noise_gain="operator norm of the observed-loading pseudoinverse, before division by reference singular values; not a standard error",
    )


def config(args):
    maf_min = getattr(args, "maf_min", 0.0)
    missing_max = getattr(args, "missing_max", 1.0)
    if args.stage == "scan":
        # Unset filters take the two-table plan's defaults, never "no filter" (the rice-panel inflation came from that).
        defaults = population_defaults(table_rows(args.phenotypes))
        maf_min = defaults["maf_min"] if maf_min is None else maf_min
        missing_max = defaults["missing_max"] if missing_max is None else missing_max
    settings = dict(dosage_field=args.dosage_field, vcf_filter_policy=args.vcf_filter,
                    ploidy=args.ploidy, maf_min=maf_min, missing_max=missing_max,
                    reference_label=args.assembly or "no_assembly_declared")
    if args.stage == "scan":
        settings.update(encoding=args.encoding, block_size=args.block_size)
        if args.trait:
            settings["traits"] = args.trait
    return pop._config(settings)


def preflight(args):
    cfg = config(args)
    report = pop.inspect_population(sources(args), cfg)
    genotype = next(item for item in report["files"] if item["role"] == "genotype")
    if cfg["encoding"] == "binary" and genotype["format"] == "VCF":
        raise ValueError("VCF requires dosage mode. Use an explicitly coded table for 0/1 carrier status.")
    traits = report["trait_names"]
    if args.trait and (len(set(args.trait)) != len(args.trait) or any(name not in traits for name in args.trait)):
        raise ValueError("Select distinct traits listed in the phenotype table.")
    return {"status": "ready", "scope": "headers_and_first_six_data_rows",
            "marker_count": genotype["variant_n"], "trait_names": args.trait or traits,
            "covariates": covariate_status(args), "settings": cfg}


def covariate_status(args):
    """`gwas scan` applies no structure correction unless covariates are supplied; say so, never assume it."""
    if args.covariates:
        return "supplied"
    return "none: no population-structure correction (see genoeffects gwas -g ... -p ... -o ... for defaults)"


def run(args, out):
    files = sources(args)
    cfg = config(args)
    if args.stage == "scan":
        if not args.covariates:
            print(
                "warning: gwas scan received no --covariates, so markers are tested without population-structure "
                "correction. The two-table command (genoeffects gwas -g ... -p ... -o ...) adds Tracy-Widom-selected "
                "principal components by default.",
                file=sys.stderr,
            )
        result = pop.run_population(files, cfg, out, matrix_counts_alt=cfg["encoding"] == "dosage")
        # Standalone exports retain the complete association table and receipts.
        # The private decoded matrix and paging DB are only needed while scanning.
        for filename in (
            *sorted(set(pop.STORE_FILES.values())),
            "results.sqlite",
            "results.sqlite-wal",
            "results.sqlite-shm",
        ):
            (out / filename).unlink(missing_ok=True)
        return dict(
            # Command-line contract: any unestimable trait gives the partial exit code 2.
            status="partial" if result["unestimable_traits"] else result["execution_status"],
            summary=result["summary"],
            unestimable_traits=result["unestimable_traits"],
            sources=result["input_report"]["sources"],
            covariates=covariate_status(args),
            # The marker filters actually applied, so the record says what was run (plan defaults unless set).
            filters=dict(maf_min=cfg["maf_min"], missing_max=cfg["missing_max"]),
        )
    hashes = [dict(role=f["role"], name=f["name"], sha256=pop._sha(f["path"])) for f in files]
    # The decoded genotype store is temporary: it lives in the run's temporary folder, which the command removes at its end.
    with tempfile.TemporaryDirectory(prefix="genoeffects-decoded-") as tmp:
        with genotype_panel(files, cfg, Path(tmp)) as (ids, variants, panel, input_qc):
            if args.stage == "ld":
                counts = ld_table(out / "ld.tsv", panel, variants, args)
                specific = dict(
                    status="complete" if counts["estimated"] else "partial",
                    pairs=counts,
                    statistic="signed pairwise-complete correlation of counted dosages and its square; unphased",
                    window_bp=args.window_bp,
                    min_pair_n=args.min_pair_n,
                    max_pairs=args.max_pairs,
                )
            elif args.stage == "project":
                specific = projection(args, ids, variants, panel, out)
            else:
                if panel.size > MAX_PCA_CELLS:
                    raise ValueError(
                        f"Exact reference PCA accepts up to {MAX_PCA_CELLS} genotype cells. Supply a predefined structure panel."
                    )
                settings = dict(
                    pca_mode="auto",
                    pc_count=args.pcs,
                    ploidy=args.ploidy,
                    maf_min=args.maf_min,
                    missing_max=args.missing_max,
                )
                if args.prune_window_bp is not None:
                    settings["ld_pruning"] = dict(
                        enabled=True,
                        window_bp=args.prune_window_bp,
                        r2=args.prune_r2,
                        min_pair_n=args.prune_min_pair_n,
                    )
                pcs, _, detail = prepare_structure(
                    dosages(panel), ids, variants, settings, out, export_projection=True
                )
                specific = dict(
                    status="complete",
                    axes=pcs.shape[1],
                    included_markers=detail["structure_marker_n"],
                    pca_loadings_sha256=pop._sha(out / "pca_loadings.tsv"),
                    structure_receipt_sha256=pop._sha(out / "structure_receipt.json"),
                )
            return dict(
                specific,
                samples=len(ids),
                markers=len(variants),
                sources=hashes,
                vcf_or_matrix_qc=input_qc,
            )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0].startswith("-"):
        # Two tables in, results out: the shared core (same as ORYVIA Workstation).
        # Its help (-h/--help) comes first and lists the stages, so the entry point is visible.
        from gwas_auto import main as two_table_gwas
        return two_table_gwas(argv)
    parser = UsageArgumentParser(
        prog="genoeffects gwas",
        description="Natural-population quantitative GWAS, allele-aware reference axes and signed dosage LD.",
    )
    sub = parser.add_subparsers(dest="stage", required=True)
    for name, help_text in [
        ("pca", "Fit genotype-only reference PCs."),
        ("project", "Project external samples onto fixed reference PCs."),
        ("ld", "Export signed within-window unphased dosage correlations."),
        ("scan", "Scan quantitative traits by complete-case linear regression."),
    ]:
        p = sub.add_parser(name, help=help_text, allow_abbrev=False)
        p.add_argument(
            "-g",
            "--genotypes",
            type=Path,
            required=True,
            help="VCF[.gz] or sample-by-marker dosage table.",
        )
        p.add_argument(
            "--variant-map",
            type=Path,
            help="marker_id, chromosome, position (1-based); optional ref and counted alt.",
        )
        p.add_argument(
            "--assembly",
            help="Reference assembly name, release or study-specific frozen coordinate system.",
        )
        p.add_argument("--ploidy", type=int, default=2, help="Ploidy in copies, a whole number. Default: 2.")
        p.add_argument("--dosage-field", choices=["GT", "DS"], default="GT",
                       help="VCF input only: GT (hard calls, counting ALT copies; default) or DS (expected ALT dosage).")
        p.add_argument(
            "--vcf-filter",
            choices=["retain_all", "pass_only", "pass_or_unfiltered"],
            default="retain_all",
            help="VCF FILTER column: retain_all (default, keep every record), pass_only, or pass_or_unfiltered.",
        )
        p.add_argument("-o", "--output", type=Path, required=name != "scan", help="New output directory.")
        if name in ("pca", "scan"):
            # scan takes the plan's filters unless the user sets them (None here); pca keeps its own unfiltered default.
            filter_default = (None, None) if name == "scan" else (0.0, 1.0)
            p.add_argument("--maf-min", type=float, default=filter_default[0],
                           help="scan: minor allele frequency floor; default as the two-table plan (0.05, or 0.01 from 100,000 samples)." if name == "scan" else None)
            p.add_argument("--missing-max", type=float, default=filter_default[1],
                           help="scan: maximum missing rate per marker; default 0.2 as in the two-table plan." if name == "scan" else None)
            if name == "scan":
                p.add_argument("--no-structure-correction", action="store_true",
                               help="Say explicitly that markers are tested without population-structure correction. "
                                    "Required when no --covariates are given.")
        if name == "pca":
            p.add_argument(
                "--pcs",
                default="auto",
                help="Nonnegative integer or genotype-only broken-stick heuristic (default).",
            )
            p.add_argument(
                "--prune-window-bp",
                type=int,
                help="Enable native physical-window LD thinning of the PCA reference.",
            )
            p.add_argument("--prune-r2", type=float)
            p.add_argument("--prune-min-pair-n", type=int)
        elif name == "ld":
            p.add_argument("--window-bp", type=int, required=True)
            p.add_argument("--min-pair-n", type=int, default=3)
            p.add_argument("--max-pairs", type=int, default=MAX_PAIRS, help="Comparison budget, a whole number. Default: 2000000.")
        elif name == "project":
            p.add_argument(
                "--reference", type=Path, required=True, help="Output directory of gwas pca."
            )
            p.add_argument(
                "--estimator",
                choices=["conditional", "least-squares"],
                default="conditional",
                help="Expected full score under the reference PPCA covariance or observed-loading least squares.",
            )
            p.add_argument(
                "--assume-same-coding",
                action="store_true",
                help="Explicitly confirm matching IDs count the same allele when annotation is unavailable.",
            )
        else:
            p.add_argument(
                "-p",
                "--phenotypes",
                type=Path,
                required=True,
                help="One row per sample, with a unique sample_id, Sample, IID or ID column and numeric traits.",
            )
            p.add_argument(
                "--covariates",
                type=Path,
                help="Labelled table, including principal_components.tsv from pca or project. "
                     "Omitted: no population-structure correction, and a warning is printed.",
            )
            p.add_argument(
                "--trait", action="append", help="Select one trait; repeat for more. Default: all."
            )
            p.add_argument("--block-size", type=int, default=1024, help="Markers per computing block, a whole number. Default: 1024.")
            p.add_argument("--encoding", choices=["dosage", "binary"], default="dosage",
                           help="dosage: declared counted-allele copies (default); binary: a table of 0/1 carrier indicators.")
            p.add_argument("--validate", action="store_true",
                           help="Check settings, input headers and a bounded row preview; write no results.")
    args = parser.parse_args(argv)
    if args.stage == "pca":
        prune = [args.prune_window_bp, args.prune_r2, args.prune_min_pair_n]
        if any(x is not None for x in prune) and any(x is None for x in prune):
            parser.error("Set all three --prune-* parameters together.")
    validate = args.stage == "scan" and args.validate
    if not validate and args.output is None:
        parser.error("Specify --output to run a scan, or use --validate to check inputs.")
    if args.stage == "scan" and not validate and not args.covariates and not args.no_structure_correction:
        # The scan does not compute structure components, so it refuses to guess: the user must say how structure is handled.
        parser.error("scan needs an explicit choice for population structure: give --covariates FILE (for example "
                     "principal_components.tsv from gwas pca), or --no-structure-correction to test markers without it.")
    try:
        if validate:
            print(json.dumps(preflight(args), ensure_ascii=False))
            return 0
        target = args.output.expanduser().resolve()
        if target.exists():
            raise ValueError("Output already exists: " + str(target))
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".oryvia-gwas-", dir=target.parent) as scratch:
            out = Path(scratch) / "result"
            out.mkdir()
            result = run(args, out)
            result.update(
                schema="oryvia.gwas.v1",
                stage=args.stage,
                ploidy=args.ploidy,
                encoding=getattr(args, "encoding", "dosage"),
                assembly=args.assembly,
            )
            save_json(out / "gwas.json", result)
            if target.exists():
                raise ValueError("Output created concurrently: " + str(target))
            # Windows can refuse to rename a folder for a moment after its files were closed (memory maps and database
            # handles are released by the garbage collector, and virus scanners may hold files briefly). Retry briefly.
            for attempt in range(25):
                try:
                    out.rename(target)
                    break
                except PermissionError:
                    if attempt == 24:
                        raise
                    gc.collect()
                    time.sleep(0.2)
        print(
            json.dumps(
                dict(stage=args.stage, status=result["status"], output=str(target)),
                ensure_ascii=False,
            )
        )
        return 0 if result["status"] == "complete" else 2
    except (ValueError, OSError, KeyError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


def _native_entry():
    raise SystemExit(main())

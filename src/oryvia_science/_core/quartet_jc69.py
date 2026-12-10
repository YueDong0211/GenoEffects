"""Compare the three unrooted splits of four DNA sequences under JC69, with a fixed or uncertain root."""
from cli_exit_codes import EXIT_FAILURE, UsageArgumentParser
import csv
from hashlib import sha256
from itertools import combinations, product
import json
from io import StringIO
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import logsumexp


BASES = "ACGT"
UNKNOWN = frozenset("RYSWKMBDHVN?-.")
SPLITS = ((0, 1, 2, 3), (0, 2, 1, 3), (1, 2, 0, 3))


def read_inputs(args):
    try:
        from Bio import Phylo, SeqIO
        from Bio.Phylo.NewickIO import NewickError, tokenizer
    except ImportError as e:
        raise ValueError("DNA quartet input requires Biopython. Install the GenoEffects comparative extra from source or your local wheel.") from e
    sources = {key: getattr(args,key).read_bytes() for key in ("alignment","leaf_map","species_tree")}
    digests = {key: sha256(data).hexdigest() for key,data in sources.items()}
    with StringIO(sources["leaf_map"].decode("utf-8-sig"), newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        header = reader.fieldnames
        expected = ["leaf_id", "species_id"]
        if header not in (expected, expected + ["protein_id"]):
            raise ValueError("Leaf map header must be leaf_id, species_id and optionally protein_id (TSV).")
        rows = list(reader)
    if len(rows) != 4 or any(None in row or any(v is None or not v.strip() for v in row.values()) for row in rows):
        raise ValueError("Supply four complete leaf-map records, one per sequence.")
    leaf_ids = [r["leaf_id"] for r in rows]
    species_ids = [r["species_id"] for r in rows]
    if len(set(leaf_ids)) != 4 or len(set(species_ids)) < 2:
        raise ValueError("Use four distinct leaf IDs assigned to at least two species. Multiple gene copies per species are allowed.")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+", v) for v in leaf_ids + species_ids):
        raise ValueError("Use letters, digits, underscores, hyphens or dots in leaf and species IDs.")
    if args.outgroup is not None and args.outgroup not in leaf_ids:
        raise ValueError("Outgroup must be one of the four sequence leaf IDs.")
    names = leaf_ids if args.outgroup is None else [v for v in leaf_ids if v != args.outgroup] + [args.outgroup]
    by_leaf = dict(zip(leaf_ids, species_ids))
    records = list(SeqIO.parse(StringIO(sources["alignment"].decode("utf-8-sig")), "fasta"))
    if len(records) != 4 or {r.id for r in records} != set(names):
        raise ValueError("Aligned FASTA must contain exactly four records matching the leaf IDs.")
    seqs = {r.id: str(r.seq).upper() for r in records}
    lengths = {len(v) for v in seqs.values()}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("All four sequences must have the same positive aligned length.")
    for name, seq in seqs.items():
        bad = set(seq) - set(BASES) - UNKNOWN
        if bad:
            raise ValueError(f"Unsupported DNA symbols for {name}: {sorted(bad)}")
    cols = np.array([list(seqs[n]) for n in names]).T
    keep = np.isin(cols, list(BASES)).all(axis=1)
    if not keep.all() and args.missing_policy == "reject":
        raise ValueError("Alignment contains gapped or ambiguous columns (missing-policy reject).")
    if not keep.any():
        raise ValueError("No column has a resolved nucleotide in all four sequences.")
    digits = np.searchsorted(np.array(list(BASES)), cols[keep])
    raw_species_tree = sources["species_tree"].decode("utf-8-sig").strip()
    if not raw_species_tree.endswith(";"):
        raise ValueError("The fixed species tree must end with a Newick semicolon.")
    if any(t.startswith("[") and t[1:-1].strip().upper() == "&U"
           for t in (match.group(0) for match in tokenizer.finditer(raw_species_tree))):
        raise ValueError("The supplied species tree is explicitly marked unrooted.")
    try:
        species_tree = Phylo.read(StringIO(raw_species_tree), "newick")
    except (NewickError, ValueError, IndexError, TypeError) as e:
        raise ValueError(f"Invalid fixed species Newick tree: {e}") from e
    species_tips = [t.name for t in species_tree.get_terminals()]
    if (len(set(species_tips)) != len(species_tips) or
        any(not label or not re.fullmatch(r"[A-Za-z0-9_.-]+", label) for label in species_tips) or
        not set(species_ids).issubset(species_tips)):
        raise ValueError("Species-tree tips must have unique valid IDs and include every species in the leaf map.")
    for node in species_tree.find_clades():
        length = node.branch_length
        if length is not None and (not np.isfinite(length) or length < 0):
            raise ValueError("Branch lengths in the fixed species tree must be nonnegative and finite.")
        if not node.is_terminal() and (len(node.clades) != 2 or (node is not species_tree.root and length == 0)):
            raise ValueError("Supply a resolved binary fixed species tree; internal zero-length edges are unresolved.")
    if args.outgroup is not None:
        out_species = by_leaf[args.outgroup]
        if species_ids.count(out_species) != 1:
            raise ValueError("The designated outgroup species has multiple gene copies. A single outgroup leaf cannot identify the root; omit --outgroup to compare all five root edges.")
        if out_species not in [n.name for n in species_tree.root.clades if n.is_terminal()]:
            raise ValueError("The fixed species-tree root must have the declared outgroup as one direct tip.")
    def topology(node):
        return node.name if node.is_terminal() else "(" + ",".join(topology(x) for x in node.clades) + ")"
    return names, header, rows, topology(species_tree.root) + ";\n", digits, keep, digests


def branch_prior(lengths, weights):
    grid = np.asarray(lengths, dtype=float)
    if not np.isfinite(grid).all() or np.any(grid <= 0) or len(set(grid)) != len(grid):
        raise ValueError("Branch-length grid values must be finite, positive and distinct.")
    w = np.ones(len(grid)) if weights is None else np.asarray(weights, dtype=float)
    if w.size != grid.size or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Provide one finite positive prior mass per branch-length grid value.")
    return grid, np.log(w) - logsumexp(np.log(w))


def jc69_pattern_classes(patterns, counts):
    """Collect patterns with identical equality partitions among the four leaves."""
    # Each entry becomes the position of its first equal base. Under equal base frequencies
    # and equal exchangeabilities, renaming the four states changes no site likelihood.
    first_equal = (patterns[:, :, None] == patterns[:, None, :]).argmax(axis=2)
    representatives, groups = np.unique(first_equal, axis=0, return_inverse=True)
    merged = np.zeros(len(representatives), dtype=counts.dtype)
    np.add.at(merged, groups.reshape(-1), counts)
    return representatives, merged


def integrated_evidence(patterns, counts, grid, log_weights, *, return_class_count=False):
    patterns, counts = jc69_pattern_classes(patterns, counts)
    # Off-diagonal JC69 transition is (1-exp(-4t/3))/4; expm1 retains short-edge precision.
    # Keep off-diagonals in log form when a positive short length is subnormal.
    logp = []
    for t in grid:
        if t < np.finfo(float).tiny:
            off = float(np.log(t) - np.log(3))
            diag = 0.0
        else:
            off_probability = -.25 * np.expm1(-(4 / 3) * float(t))
            off = float(np.log(off_probability))
            diag = float(np.log1p(-3 * off_probability))
        mat = np.full((4, 4), off)
        np.fill_diagonal(mat, diag)
        logp.append(mat)
    pm = np.exp(logp)
    use_log = 5 * min(l.min() for l in logp) - np.log(4) < np.log(np.finfo(float).tiny)
    indices = range(len(grid))
    logs = []
    for a, b, c, d in SPLITS:
        def sides(i, j):
            return [(log_weights[u] + log_weights[v],
                     logp[u][patterns[:, i]] + logp[v][patterns[:, j]] if use_log else
                     pm[u][patterns[:, i]] * pm[v][patterns[:, j]]) for u, v in product(indices, repeat=2)]
        left = sides(a, b)
        right = sides(c, d)
        total = -np.inf
        for wab, x in left:
            for t in indices:
                z = (logsumexp(x[:, :, None] + logp[t], axis=1) - np.log(4) if use_log
                     else (x @ pm[t]) * .25)
                for wcd, y in right:
                    log_site = logsumexp(z + y, axis=1) if use_log else np.log((z * y).sum(axis=1))
                    total = np.logaddexp(total, log_site @ counts + wab + log_weights[t] + wcd)
        logs.append(float(total))
    evidence = np.asarray(logs)
    return (evidence, len(patterns)) if return_class_count else evidence


def rooted_candidates(names, outgroup=None):
    """Three unrooted splits, with equal prior mass assigned to the supported root edges of each."""
    if len(names) != 4 or len(set(names)) != 4 or (outgroup is not None and outgroup not in names):
        raise ValueError("Use four distinct leaf IDs and an optional outgroup among them.")
    candidates = []
    for index, (i,j,k,l) in enumerate(SPLITS):
        a,b,c,d = (names[t] for t in (i,j,k,l))
        left,right = sorted((tuple(sorted((a,b))),tuple(sorted((c,d)))))
        split_id = "split=" + ",".join(left) + "|" + ",".join(right)
        if outgroup is None:
            candidates.append(dict(split_index=index, rooted_topology=f"(({a},{b}),({c},{d}));",
                                   topology_id=split_id+";root=internal", root_edge="internal", prior_weight=1/15))
        for tip,same_side,sister1,sister2 in ((a,b,c,d),(b,a,c,d),(c,d,a,b),(d,c,a,b)):
            if outgroup is not None and tip != outgroup:
                continue
            sisters = ",".join(sorted((sister1,sister2)))
            candidates.append(dict(split_index=index,rooted_topology=f"((({sister1},{sister2}),{same_side}),{tip});",
                                  topology_id=f"root={tip};sisters={sisters};remaining={same_side}",
                                  root_edge="leaf:"+tip,prior_weight=1/3 if outgroup is not None else 1/15))
    return candidates


def publish(staging, out):
    # Atomic claim for concurrent commands. Never replace an existing directory, even an empty one.
    out.mkdir()
    created = []
    try:
        for source in sorted(staging.iterdir()):
            target = out / source.name
            with source.open("rb") as src, target.open("xb") as dst:
                created.append(target)
                shutil.copyfileobj(src, dst)
    except BaseException:
        for target in created:
            target.unlink()
        if not any(out.iterdir()):
            out.rmdir()
        raise


def run(args):
    if args.out.exists() or args.out.is_symlink():
        raise ValueError(f"Output already exists: {args.out}")
    if args.draws < 1 or args.seed < 0:
        raise ValueError("Use a positive draw count and a nonnegative seed.")
    names, header, leaf_rows, species, sites, keep, digests = read_inputs(args)
    grid, lw = branch_prior(args.branch_grid, args.branch_weights)
    patterns, counts = np.unique(sites, axis=0, return_counts=True)
    grid_identity = sorted(zip(grid.tolist(), lw.tolist()))
    if args.model_id is not None and (not args.model_id.strip() or any(c in args.model_id for c in "\t\n\r")):
        raise ValueError("Supply a nonempty, single-field model ID.")
    model_id = args.model_id or ("JC69-" + sha256(json.dumps(grid_identity,separators=(",",":")).encode("ascii")).hexdigest()[:16])
    logz, class_count = integrated_evidence(patterns, counts, grid, lw, return_class_count=True)
    candidates = rooted_candidates(names, args.outgroup)
    trees = [v["rooted_topology"] for v in candidates]
    # Under a reversible stationary model, moving the root along any edge leaves the likelihood
    # unchanged. The five lengths parameterise the unrooted tree; rooting does not add a sixth prior.
    root_logz = np.array([logz[v["split_index"]] for v in candidates])
    logpost = root_logz - logsumexp(root_logz)
    probabilities = np.exp(logpost)
    probabilities /= probabilities.sum()
    if not args.out.parent.is_dir():
        raise ValueError("Create the output parent directory first.")
    with TemporaryDirectory(prefix=".quartet-", dir=args.out.parent) as scratch:
        stage = Path(scratch)
        (stage / "species.nwk").write_text(species, "ascii")
        with (stage / "leaves.tsv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=header, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            writer.writerows(leaf_rows)
        with (stage / "pairs.tsv").open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["leaf_a", "leaf_b"])
            writer.writerows(combinations(names, 2))
        rng = np.random.Generator(np.random.PCG64(args.seed))
        sampled = np.zeros(len(candidates), dtype=np.int64)
        with (stage / "posterior_trees.nwk").open("w", encoding="ascii", newline="\n") as f:
            for start in range(0, args.draws, 65536):
                batch = rng.choice(len(candidates), size=min(65536, args.draws-start), p=probabilities)
                sampled += np.bincount(batch, minlength=len(candidates))
                f.writelines(trees[i] + "\n" for i in batch)
        results = []
        for i, candidate in enumerate(candidates):
            other = logsumexp(np.delete(root_logz, i))
            odds = float((root_logz[i]-other)/np.log(10))
            result = {**candidate, "log_marginal_likelihood":float(root_logz[i]),
                      "posterior_probability":float(probabilities[i]), "log_posterior_probability":float(logpost[i]),
                      "log10_posterior_odds_vs_all_other_topologies":odds, "sample_count":int(sampled[i])}
            if len(candidates) == 3:
                result["log10_posterior_odds_vs_other_two"] = odds
            results.append(result)
        with (stage / "topology_evidence.tsv").open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["model_id","topology_id","prior_weight","log_likelihood","gene_tree","data_sha256"])
            for i, candidate in enumerate(candidates):
                writer.writerow([model_id,candidate["topology_id"],format(candidate["prior_weight"],".17g"),
                                 format(root_logz[i],".17g"),trees[i],digests["alignment"]])
        report = {"model_id":model_id,"model":"JC69; shared five unrooted branch lengths across independent sites; a discrete independent prior on each branch and equal prior mass on the three unrooted splits.",
                  "alignment_sha256":digests["alignment"],
                  "species_tree_sha256":digests["species_tree"],
                  "leaf_map_sha256":digests["leaf_map"],
                  "leaf_order":names, "outgroup":args.outgroup, "root_model":"fixed_single_copy_outgroup" if args.outgroup is not None else "uniform_on_five_edges_per_split",
                  "rooted_candidates":len(candidates), "unrooted_splits":3, "source_columns":len(keep),
                  "retained_columns":int(keep.sum()), "dropped_columns":int((~keep).sum()),
                  "missing_policy":args.missing_policy, "site_patterns":len(patterns), "jc69_pattern_classes":class_count,
                  "grid_substitutions_per_site":grid.tolist(),"log_prior_mass_per_grid_value":lw.tolist(),
                  "configurations_per_topology":len(grid)**5,"seed":args.seed,"draws":args.draws,
                  "numpy_version":np.__version__, "topologies":results}
        (stage / "topology_posterior.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n","utf8")
        publish(stage, args.out)
    print(f"{sites.shape[0]}/{len(keep)} columns kept; {args.draws} trees and topology_posterior.json in {args.out}")


def main(argv=None):
    p = UsageArgumentParser(prog="genoeffects quartet", description=__doc__, allow_abbrev=False)
    p.add_argument("-a", "--alignment", type=Path, required=True, help="Aligned DNA FASTA, four sequences.")
    p.add_argument("--species-tree", type=Path, required=True, help="Independent rooted species Newick covering all mapped species.")
    p.add_argument("--leaf-map", type=Path, required=True, help="TSV columns leaf_id, species_id, optionally protein_id.")
    p.add_argument("--model-id", help="Single-field label for this branch-prior model in topology_evidence.tsv; default hashes the grid and masses.")
    p.add_argument("--outgroup", help="External single-copy outgroup leaf ID. Without it compare all five root edges for each unrooted split.")
    p.add_argument("--branch-grid", type=float, nargs="+", default=[.002,.02,.12,.38], help="Positive branch lengths (substitutions/site); default 0.002 0.02 0.12 0.38.")
    p.add_argument("--branch-weights", type=float, nargs="+", help="Prior masses in grid order; default equal.")
    p.add_argument("--missing-policy", choices=["drop","reject"], default="drop", help="Drop or reject any ambiguous/gapped column; default drop.")
    p.add_argument("--seed", type=int, default=391747)
    p.add_argument("--draws", type=int, default=2000)
    p.add_argument("-o", "--output", "--out", dest="out", type=Path, required=True, help="New output directory; existing paths are protected.")
    args = p.parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError) as e:
        p.exit(EXIT_FAILURE, f"{p.prog}: {e}\n")


def _native_entry():
    main()

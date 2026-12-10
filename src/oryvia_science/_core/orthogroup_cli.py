"""Optional native orthogroup inference and reconciliation of supplied rooted gene trees."""
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from cli_exit_codes import UsageArgumentParser
from orthogroup_clustering import (CONSENSUS_FIELDS, _members, _native, _protein_input, _records,
                                   audit_clustering_orders, explain_order_change, reverse_fasta_order)


def read_fasta(path, translate):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    if translate:
        from Bio.Seq import Seq
        from Bio.Data.CodonTable import TranslationError
    def finish(name, parts):
        seq = "".join(parts).upper()
        if translate:
            # Complete, spliced 5' to 3' CDS only. Validate the start, frame and terminal stop.
            if not seq or set(seq) - set("ACGT"):
                raise ValueError(f"{path.name}: {name} needs a complete unambiguous CDS.")
            try:
                seq = str(Seq(seq).translate(table=translate, cds=True))
            except (ValueError, KeyError, TranslationError) as exc:
                raise ValueError(f"{path.name}: invalid CDS for {name}: {exc}") from exc
        return name, seq
    with opener(path, "rt", encoding="utf-8-sig") as inp:
        name, parts = None, []
        for line in inp:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield finish(name, parts)
                header = line[1:].split(None, 1)
                if not header:
                    raise ValueError(f"{path.name}: empty FASTA identifier")
                name, parts = header[0], []
            elif name is None:
                raise ValueError(f"{path.name}: expected a FASTA header")
            else:
                parts.append(line)
        if name is None:
            raise ValueError(f"{path.name}: empty FASTA")
        yield finish(name, parts)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def table(path, fields, rows):
    with path.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def annotate_markers(source, members, dest):
    index = {(r["species_id"], r["protein_id"]): r for r in members}
    seen = set()
    with source.open(encoding="utf-8-sig", newline="") as inp:
        reader = csv.DictReader(inp, delimiter="\t")
        fields = ["hap_id", "species_id", "protein_id"]
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames) or not set(fields) <= set(reader.fieldnames):
            raise ValueError("The marker map needs hap_id, species_id and protein_id columns.")
        rows = []
        for r in reader:
            if None in r or any(not r.get(k) for k in fields):
                raise ValueError("Incomplete marker map row")
            key = r["hap_id"]
            if key in seen:
                raise ValueError("Repeated hap_id in marker map: " + key)
            seen.add(key)
            member = index.get((r["species_id"], r["protein_id"]))
            if member is None:
                raise ValueError("No submitted member for marker " + key)
            rows.append({**{k: r[k] for k in fields}, "og_id": member["orthogroup_id"], "assignment": member["status"]})
        if not rows:
            raise ValueError("The marker map has no data rows.")
    table(dest / "marker_annotation.tsv", [*fields, "og_id", "assignment"], rows)


def cluster(args, tmp, out):
    engine = os.environ.get("ORYVIA_ORTHOFINDER") or shutil.which("orthofinder")
    if not engine:
        raise FileNotFoundError("Install OrthoFinder with DIAMOND and MCL or set ORYVIA_ORTHOFINDER to its executable.")
    records, sources = [], {}
    for role, items in (("protein", args.proteome), ("CDS", args.cds)):
        for spec in items:
            name, sep, filename = spec.partition("=")
            if not sep or not name.strip() or not filename or name != name.strip() or any(ord(c)<32 for c in name):
                raise ValueError("Use one SPECIES=FASTA argument per representative set.")
            if name in sources:
                raise ValueError("Repeated species label: " + name)
            path = Path(filename).expanduser().resolve(strict=True)
            before = digest(path)
            for ident, sequence in read_fasta(path, args.genetic_code if role == "CDS" else None):
                records.append(dict(species_id=name, gene_id=ident, protein_id=ident, sequence=sequence))
            if digest(path) != before:
                raise ValueError("Input changed while reading " + path.name)
            sources[name] = dict(file=path.name, format=role, sha256=before,
                                 genetic_code=args.genetic_code if role == "CDS" else None)
    fasta, species, codes = _protein_input(_records(records))
    config = {"threads":args.threads,"inflation":args.inflation,"timeout":args.timeout}
    blocks, version = _native(engine, fasta, tmp, config)
    groups, members = _members(blocks, species, codes)
    table(out/"members.tsv", ["species_id","gene_id","protein_id","orthogroup_id","status"], members)
    table(out/"groups.tsv", ["orthogroup_id","species_count","member_count","status"],
          ({k:r[k] for k in ("orthogroup_id","species_count","member_count","status")} for r in groups))
    table(out/"copy_counts.tsv", ["orthogroup_id","species_id","copies"],
          (dict(orthogroup_id=r["orthogroup_id"],species_id=k,copies=v) for r in groups for k,v in r["copy_counts"].items()))
    receipt = {"method":"OrthoFinder DIAMOND/MCL graph stage","orthofinder_version":version,
               "engine_status":blocks.get("stage_status","complete"), "inputs":sources,"settings":config,
               "groups":len(groups), "submitted_members":len(members),
               "unassigned":sum(r["status"]=="unassigned" for r in members),
               "missing_interpretation":"Zero copies means no submitted representative assigned in this run.",
               "scope":"Group IDs are local to this run. Members can be paralogs. Gene and protein identifiers refer to the submitted representative FASTA ID."}
    if args.audit_order:
        reverse_root = tmp / "reverse-order"
        reverse_root.mkdir()
        second_fasta = reverse_fasta_order(fasta)
        second, version2 = _native(engine, second_fasta, reverse_root, config)
        if version2 != version:
            raise RuntimeError("The OrthoFinder executable changed between the order checks.")
        _, reverse_members = _members(second, species, codes)
        audit = audit_clustering_orders(members, reverse_members, fasta, second_fasta,
                                        second.get("stage_status", "complete"))
        table(out/"order_sensitivity.tsv", list(audit["rows"][0]), audit["rows"])
        table(out/"consensus_blocks.tsv", CONSENSUS_FIELDS, audit["blocks"])
        receipt["order_sensitivity"] = audit["summary"]
    if args.marker_map:
        annotate_markers(args.marker_map, members, out)
        receipt["marker_map_sha256"] = digest(args.marker_map)
    return receipt


def linked_tree_group(leaf_map, member_table):
    with member_table.open(encoding="utf8", newline="") as source:
        members = {(r["species_id"], r["protein_id"]): r["orthogroup_id"]
                   for r in csv.DictReader(source, delimiter="\t")}
    seen, groups = set(), set()
    with leaf_map.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            protein = row.get("protein_id", row["leaf_id"])
            member = (row["species_id"], protein)
            if member in seen or not members.get(member):
                raise ValueError("Each tree leaf must identify a distinct assigned member of this run: " + repr(member))
            seen.add(member)
            groups.add(members[member])
    if len(groups) != 1:
        raise ValueError("Tree evidence combined with a sequence run requires leaves from one inferred group.")
    return groups.pop()


def main(argv=None):
    p = UsageArgumentParser(prog="genoeffects orthogroups", allow_abbrev=False,
            description="Infer graph-based orthogroups from representative proteomes or complete CDS. Optionally evaluate rooted posterior gene trees for specified pairs.")
    p.add_argument("--proteome", action="append", default=[], metavar="SPECIES=FASTA", help="One representative protein per gene, repeat for each species.")
    p.add_argument("--cds", action="append", default=[], metavar="SPECIES=FASTA", help="Complete oriented spliced CDS, one per gene; requires Biopython.")
    p.add_argument("--genetic-code", type=int, default=1, help="NCBI translation table for all supplied CDS (default 1).")
    p.add_argument("--marker-map",type=Path, help="TSV linking hap_id to species_id and protein_id (representative ID for CDS).")
    p.add_argument("-t", "--threads", type=int, default=min(4,os.cpu_count() or 1))
    p.add_argument("--inflation", type=float, default=1.2, help="MCL inflation (default 1.2).")
    p.add_argument("--timeout", type=int, default=1800, metavar="SECONDS")
    p.add_argument("--audit-order", action="store_true", help="Run the same graph stage twice with forward and reversed within-species FASTA order; report each member's co-membership stability.")
    p.add_argument("--topology-evidence", type=Path, help="Tab-separated finite candidate topologies with explicit model, prior and log evidence. May accompany posterior tree draws.")
    p.add_argument("--gene-trees",type=Path,help="Rooted posterior gene-tree sample, one Newick tree per line, one gene family.")
    p.add_argument("--species-tree",type=Path,help="Fixed rooted binary species tree (Newick).")
    p.add_argument("--leaf-map",type=Path,help="TSV with leaf_id and species_id.")
    p.add_argument("--pairs",type=Path,help="TSV with leaf_a and leaf_b.")
    p.add_argument("-o","--output",type=Path,required=True,help="New result directory.")
    args=p.parse_args(argv)
    shared = (args.species_tree, args.leaf_map, args.pairs)
    has_evidence = args.gene_trees is not None or args.topology_evidence is not None
    seq = bool(args.proteome or args.cds)
    if has_evidence and not all(shared):
        p.error("Both evidence inputs require --species-tree, --leaf-map and --pairs.")
    if not has_evidence and any(shared):
        p.error("Provide --gene-trees or --topology-evidence with the reference tree and tables.")
    if not seq and not has_evidence:
        p.error("Supply representative sequences, posterior trees, or finite topology evidence.")
    if (args.marker_map or args.audit_order) and not seq:
        p.error("--marker-map and --audit-order require representative sequences.")
    if not 1<=args.threads<=1024 or not math.isfinite(args.inflation) or not 1<args.inflation<=20 or args.timeout<1:
        p.error("Use positive thread and timeout settings and 1 < inflation <= 20.")
    if args.genetic_code<=0:p.error("Use a positive NCBI translation table ID.")
    dest=args.output.expanduser().absolute()
    if dest.is_relative_to(Path(__file__).resolve().parents[1]):
        p.error("Choose an output outside the scientific installation.")
    if dest.exists() or dest.is_symlink():p.error("Choose a new output directory.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".oryvia-og-",dir=dest.parent) as stage:
        tmp=Path(stage);out=tmp/"published";out.mkdir()
        receipt={"schema":"oryvia.orthogroups.v1"}
        if seq:receipt["clustering"]=cluster(args,tmp,out)
        if has_evidence:
            sources = {"species_tree":args.species_tree,"leaf_map":args.leaf_map,"pairs":args.pairs}
            if args.gene_trees:
                sources["gene_trees"] = args.gene_trees
            if args.topology_evidence:
                sources["topology_evidence"] = args.topology_evidence
            input_hashes = {role:digest(path) for role,path in sources.items()}
            group = linked_tree_group(args.leaf_map, out/"members.tsv") if seq else None
            if args.gene_trees:
                from orthology_trees import evaluate
                support = evaluate(args.gene_trees, *shared)
                rows = support.pop("rows")
                if group is not None:
                    for row in rows:
                        row["orthogroup_id"] = group
                table(out/"pair_support.tsv",list(rows[0]),rows)
                fields = ("gene_trees","species_tree","leaf_map","pairs")
                receipt["tree_support"] = {**support,"input_sha256":{role:input_hashes[role] for role in fields}}
            if args.topology_evidence:
                from orthology_evidence import evaluate_table
                support = evaluate_table(args.topology_evidence, *shared)
                for key, filename in (("rows","pair_evidence.tsv"),("models","pair_evidence_models.tsv"),
                                      ("root_sensitivity","root_sensitivity.tsv")):
                    rows = support.pop(key)
                    if not rows:
                        continue
                    if group is not None:
                        for row in rows:
                            row["orthogroup_id"] = group
                    table(out/filename,list(rows[0]),rows)
                fields = ("topology_evidence","species_tree","leaf_map","pairs")
                receipt["topology_evidence"] = {**support,"input_sha256":{role:input_hashes[role] for role in fields}}
            if any(digest(path) != input_hashes[role] for role,path in sources.items()):
                raise ValueError("A tree evidence input changed during the calculation.")
        receipt["output_sha256"]={f.name:digest(f) for f in sorted(out.iterdir())}
        (out/"receipt.json").write_text(json.dumps(receipt,ensure_ascii=False,allow_nan=False,indent=2)+"\n","utf8")
        dest.mkdir(exist_ok=False)
        moved=[]
        try:
            for f in sorted(out.iterdir(),key=lambda f:f.name=="receipt.json"):
                target=dest/f.name;f.rename(target);moved.append(target)
        except BaseException:
            for f in moved:f.unlink()
            dest.rmdir()
            raise
    print(dest/"receipt.json")
    return 0


def _native_entry():
    try:
        sys.exit(main())
    except (ValueError,OSError,ImportError,RuntimeError,subprocess.SubprocessError) as exc:
        print(f"orthogroups: {exc}",file=sys.stderr)
        sys.exit(1)

"""Shared, native OrthoFinder graph-stage input and output contracts."""
from collections import Counter
import csv
import hashlib
import io
import re
import subprocess
from platform_runtime import run_bounded


def _records(proteins):
    if not isinstance(proteins, list) or not proteins:
        raise ValueError("Provide the representative protein of each annotated or predicted gene.")
    seen_genes, seen_proteins = set(), set()
    rows = []
    for row in proteins:
        if not isinstance(row, dict):
            raise ValueError("Expected annotated protein records.")
        fields = {key: row.get(key) for key in ("species_id", "gene_id", "protein_id")}
        if any(not isinstance(v, str) or not v.strip() or len(v) > 1024 for v in fields.values()):
            raise ValueError("Each protein must have a species, gene and protein identifier.")
        species, gene, protein = fields.values()
        if (species, gene) in seen_genes or (species, protein) in seen_proteins:
            raise ValueError(
                "Use one representative transcript per gene and unique within-species protein identifiers."
            )
        seen_genes.add((species, gene))
        seen_proteins.add((species, protein))
        seq = row.get("sequence")
        if not isinstance(seq, str):
            raise ValueError("Each representative protein requires an amino acid sequence.")
        sequence = "".join(seq.split()).upper().removesuffix("*")
        if not sequence or not re.fullmatch("[ACDEFGHIKLMNPQRSTVWYBXZJUO]+", sequence):
            raise ValueError("Invalid residue, gap or internal stop in " + protein)
        fields["sequence"] = sequence
        rows.append(fields)
    rows.sort(key=lambda item: (item["species_id"], item["gene_id"], item["protein_id"]))
    return rows


def _protein_input(rows):
    species = sorted({r["species_id"] for r in rows})
    if len(species) < 2:
        raise ValueError("Orthogroup inference needs at least two distinct proteomes.")
    names = {s: f"S{i:05d}" for i, s in enumerate(species)}
    fasta = {code: [] for code in names.values()}
    codes = {}
    for i, row in enumerate(rows):
        code = f"P{i:08d}"
        codes[code] = row
        fasta[names[row["species_id"]]].append(f">{code}\n{row['sequence']}\n")
    return {n: "".join(data).encode("ascii") for n, data in fasta.items()}, names, codes


def _native(native, fasta, tmp, config):
    inputs = tmp / "input"
    inputs.mkdir()
    for code, b in fasta.items():
        (inputs / (code + ".faa")).write_bytes(b)
    dest = tmp / "result"
    args = [
        native,
        "-f",
        str(inputs),
        "-S",
        "diamond",
        "-og",
        "-t",
        str(config["threads"]),
        "-a",
        str(config["threads"]),
        "-I",
        str(config["inflation"]),
        "-o",
        str(dest),
    ]
    run = run_bounded(
        args,
        cwd=tmp,
        capture_output=True,
        timeout=config["timeout"],
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    # OrthoFinder 3.1+ distinguishes early MCL results from reconciled groups.
    found = list(dest.rglob("MCL_Orthogroups.tsv")) or list(dest.rglob("Orthogroups.tsv"))
    if len(found) != 1:
        raise RuntimeError("Native OrthoFinder did not produce one MCL group table. " + (run.stderr + run.stdout)[-1500:].decode("utf8", "replace"))
    blocks = {"GROUPS": found[0].read_text(encoding="utf8")}
    unassigned = found[0].with_name(found[0].stem + "_UnassignedGenes.tsv")
    if unassigned.is_file():
        blocks["UNASSIGNED"] = unassigned.read_text(encoding="utf8")
    if run.returncode:
        log = run.stderr + run.stdout
        if (b"Ran MCL" not in log or b"StopIteration" not in log or len(blocks["GROUPS"].splitlines()) != 1
                or len(blocks.get("UNASSIGNED", "").splitlines()) < 2):
            raise RuntimeError("Native OrthoFinder stopped. "+log[-2000:].decode("utf8","replace"))
        blocks["stage_status"] = "all_unassigned_statistics_undefined"
    version = re.search(rb"OrthoFinder version ([\w.-]+)", run.stdout)
    return blocks, version.group(1).decode() if version else "installed external version"


def _members(tables, species_codes, codes):
    invert = {code: name for name, code in species_codes.items()}
    seen = set()
    groups = []
    records = []
    if "GROUPS" not in tables:
        raise ValueError("The orthogroup stage returned no group table.")
    seen_groups = set()
    for label in ("GROUPS", "UNASSIGNED"):
        if label not in tables:
            continue
        table = csv.DictReader(io.StringIO(tables[label]), delimiter="\t")
        if (
            not table.fieldnames
            or table.fieldnames[0] != "Orthogroup"
            or len(table.fieldnames) != len(invert) + 1
            or set(table.fieldnames[1:]) != set(invert)
        ):
            raise ValueError("The group table does not match the submitted species.")
        for row in table:
            if None in row or any(not isinstance(cell,str) for cell in row.values()):
                raise ValueError("Incorrect number of columns in the orthogroup table.")
            gid = row["Orthogroup"]
            if not gid or gid in seen_groups:
                raise ValueError("Duplicate or empty orthogroup identifier.")
            seen_groups.add(gid)
            counts = {name: 0 for name in species_codes}
            for species_col, species in invert.items():
                for code in [v.strip() for v in row[species_col].split(",") if v.strip()]:
                    if code not in codes or code in seen or codes[code]["species_id"] != species:
                        raise ValueError("Unexpected, repeated or misaligned protein in group output.")
                    seen.add(code)
                    raw = codes[code]
                    record = {k: raw[k] for k in ("species_id", "gene_id", "protein_id")}
                    record.update(
                        orthogroup_id=gid if label == "GROUPS" else None,
                        status="assigned" if label == "GROUPS" else "unassigned",
                    )
                    records.append(record)
                    counts[species] += 1
            positive = [n for n in counts.values() if n]
            if not positive:
                raise ValueError("Empty orthogroup record.")
            if label == "GROUPS":
                state = (
                    "within_species_only"
                    if len(positive) == 1
                    else "multi_copy"
                    if max(positive) > 1
                    else "single_copy_all_sampled_species"
                    if len(positive) == len(invert)
                    else "single_copy_subset"
                )
                groups.append(
                    {
                        "orthogroup_id": gid,
                        "species_count": len(positive),
                        "member_count": sum(positive),
                        "copy_counts": counts,
                        "status": state,
                    }
                )
    if seen != set(codes):
        raise ValueError("OrthoFinder did not account for every submitted representative protein.")
    records.sort(key=lambda x: (x["species_id"], x["gene_id"]))
    return groups, records




def reverse_fasta_order(fasta):
    # These are internally generated, unwrapped two-line FASTA records. Keep each byte of each record.
    return {name: b"".join(b">"+row for row in reversed(contents.split(b">")[1:]))
            for name, contents in fasta.items()}


CONSENSUS_FIELDS = ("consensus_block", "primary_orthogroup_id", "reversed_orthogroup_id",
                    "member_count", "species_count", "shared_pairs")


def _partition(members):
    labels = {}
    for row in members:
        key = (row["species_id"], row["protein_id"])
        if key in labels:
            raise ValueError("Duplicate member in the clustering result: " + repr(key))
        group, status = row["orthogroup_id"], row["status"]
        if status == "assigned" and isinstance(group, str) and group.strip():
            labels[key] = group
        elif status == "unassigned" and group in (None, ""):
            labels[key] = key  # An unresolved protein is its own singleton.
        else:
            raise ValueError("Inconsistent orthogroup assignment for " + repr(key))
    return labels


def _pairs(count):
    return count * (count - 1) // 2


def order_partition_audit(primary, reverse):
    """Meet of two complete partitions of the same qualified protein IDs."""
    a, b = _partition(primary), _partition(reverse)
    if a.keys() != b.keys():
        raise ValueError("The two clustering passes returned different members.")
    size_a, size_b = Counter(a.values()), Counter(b.values())
    joint = Counter((a[k], b[k]) for k in a)
    blocks, species, rows = {}, {}, []
    # The minimum qualified ID determines block order, independently of run-local labels.
    for key in sorted(a):
        ga, gb = cell = a[key], b[key]
        na, nb = size_a[ga] - 1, size_b[gb] - 1
        both = joint[cell] - 1
        union = na + nb - both
        assigned_a, assigned_b = isinstance(ga, str), isinstance(gb, str)
        block = None
        if both:
            if cell not in blocks:
                blocks[cell] = dict(consensus_block=f"CS{len(blocks) + 1:06d}",
                                    primary_orthogroup_id=ga, reversed_orthogroup_id=gb,
                                    member_count=joint[cell], shared_pairs=_pairs(joint[cell]))
                species[cell] = set()
            species[cell].add(key[0])
            block = blocks[cell]["consensus_block"]
        rows.append(dict(species_id=key[0], protein_id=key[1],
                         primary_orthogroup_id=ga if assigned_a else None,
                         reversed_orthogroup_id=gb if assigned_b else None,
                         primary_co_members=na, reversed_co_members=nb, intersection=both,
                         union=union, jaccard=both / union if union else 1.0,
                         same_co_members=both == union, same_assignment_status=assigned_a == assigned_b,
                         consensus_block=block))
    for cell, block in blocks.items():
        block["species_count"] = len(species[cell])
    pa = sum(map(_pairs, size_a.values()))
    pb = sum(map(_pairs, size_b.values()))
    shared = sum(map(_pairs, joint.values()))
    return dict(rows=rows, blocks=list(blocks.values()), summary=dict(
        contrasts=1, orders=2, members=len(rows),
        changed_co_members=sum(not row["same_co_members"] for row in rows),
        changed_assignment_status=sum(not row["same_assignment_status"] for row in rows),
        primary_pairs=pa, reversed_pairs=pb, shared_pairs=shared,
        primary_only_pairs=pa-shared, reversed_only_pairs=pb-shared,
        non_singleton_consensus_blocks=len(blocks),
        members_with_shared_partner=sum(block["member_count"] for block in blocks.values())))


def explain_order_change(primary, reverse):
    """Member-level order sensitivity, including the non-singleton consensus block."""
    return order_partition_audit(primary, reverse)["rows"]


def audit_clustering_orders(members, reversed_members, fasta, second_fasta, reversed_status):
    audit = order_partition_audit(members, reversed_members)
    audit["summary"].update(
        reversed_engine_status=reversed_status,
        primary_fasta_sha256={k: hashlib.sha256(v).hexdigest() for k, v in fasta.items()},
        reversed_fasta_sha256={k: hashlib.sha256(v).hexdigest() for k, v in second_fasta.items()},
        comparison="Canonical and reversed order within each input set, identical IDs and sequences. "
        "A shared pair co-clusters in both runs. Empty partner sets give member Jaccard 1 "
        "and contribute zero shared pairs. Graph co-membership alone cannot resolve pairwise orthology.")
    return audit

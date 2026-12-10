#!/usr/bin/env python3
"""Screen aligned genotype markers on paired materials before cross-array PCA projection."""
import argparse
import contextlib
import csv
import ctypes
import errno
import gzip
import hashlib
import json
import os
import platform
import shutil
import sys
import tempfile
from pathlib import Path

MIN_PAIRS = 50
MIN_PERCENT = 95
DOSAGE = {"0": 0, "1": 1, "2": 2, "NA": 3}
MISSING = 3


def reader(path):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    return opener(path, "rt", encoding="utf-8-sig", newline="")


def atom(value):
    return bool(value and value == value.strip() and not any(c in value for c in "\t\r\n\x00"))


def read_map(path, assembly):
    with reader(path) as f:
        table = csv.DictReader(f, delimiter="\t")
        keys = table.fieldnames or []
        required = {"marker_id", "chromosome", "position", "ref", "alt"}
        if len(set(keys)) != len(keys) or not required.issubset(keys):
            raise ValueError("variant map requires unique marker_id, chromosome, position, ref and alt column names")
        ids, positions, markers = set(), set(), []
        for line, row in enumerate(table, 2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"map line {line}: unexpected column count")
            marker, chrom, pos = row["marker_id"], row["chromosome"], row["position"]
            ref, alt = row["ref"], row["alt"]
            if not atom(marker) or not atom(chrom) or not pos.isascii() or not pos.isdecimal() or int(pos) < 1:
                raise ValueError(f"map line {line}: invalid marker ID, chromosome or one-based position")
            if ref not in {"A","C","G","T"} or alt not in {"A","C","G","T"} or ref == alt or {ref, alt} in ({"A","T"}, {"C","G"}):
                raise ValueError(f"map line {line}: expected a non-palindromic biallelic SNP")
            if "assembly" in row and row["assembly"] != assembly:
                raise ValueError(f"map line {line}: declared assembly differs from --assembly")
            seq = chrom.casefold()
            if seq.startswith("chr") and len(seq) > 3:
                seq = seq[3:]
            if seq.isascii() and seq.isdecimal():
                seq = str(int(seq))
            coordinate = (seq, int(pos))
            if marker in ids or coordinate in positions:
                raise ValueError(f"map line {line}: duplicate marker ID or physical coordinate")
            ids.add(marker)
            positions.add(coordinate)
            markers.append(marker)
    if not markers:
        raise ValueError("variant map has no markers")
    return markers


def matrix(path, markers):
    with reader(path) as f:
        rows = csv.reader(f, delimiter="\t")
        if next(rows, []) != ["sample_id", *markers]:
            raise ValueError(f"{path.name}: expected sample_id followed by exactly the map marker IDs in order")
        seen = set()
        for line, vals in enumerate(rows, 2):
            if len(vals) != len(markers) + 1:
                raise ValueError(f"{path.name}, line {line}: unexpected column count")
            sample = vals[0]
            if not atom(sample) or sample in seen:
                raise ValueError(f"{path.name}, line {line}: missing, ambiguous or repeated sample_id")
            seen.add(sample)
            try:
                calls = bytes(DOSAGE[x] for x in vals[1:])
            except KeyError as exc:
                raise ValueError(f"{path.name}, line {line}: expected ALT counts 0, 1, 2 or NA") from exc
            yield sample, calls
        if not seen:
            raise ValueError(f"{path.name}: empty matrix")


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def publish(stage, destination):
    # Linux rename(2) can replace an empty directory. NOREPLACE preserves even
    # a destination created by another writer between validation and publication.
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL(None, use_errno=True)
        if hasattr(libc, "renameat2"):
            fn = libc.renameat2
            fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            result = fn(-100, os.fsencode(stage), -100, os.fsencode(destination), 1)
        else:
            # musl may export syscall() without the GNU renameat2() wrapper.
            # Linux syscall numbers depend on the userspace ABI, including pointer width.
            machine = platform.machine().lower()
            bits = 8 * ctypes.sizeof(ctypes.c_void_p)
            number = {("x86_64",64):316, ("aarch64",64):276, ("riscv64",64):276,
                      ("i386",32):353, ("i486",32):353, ("i586",32):353,
                      ("i686",32):353}.get((machine,bits))
            if number is None or not hasattr(libc, "syscall"):
                raise OSError(errno.ENOTSUP, f"atomic no-replace rename is unsupported on {machine}/{bits}")
            fn = libc.syscall
            fn.restype = ctypes.c_long
            result = fn(ctypes.c_long(number), ctypes.c_long(-100), ctypes.c_char_p(os.fsencode(stage)),
                        ctypes.c_long(-100), ctypes.c_char_p(os.fsencode(destination)), ctypes.c_long(1))
        if result:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(destination))
    elif sys.platform == "win32":
        os.rename(stage, destination)
    elif sys.platform == "darwin":
        libc = ctypes.CDLL(None, use_errno=True)
        fn = libc.renamex_np
        fn.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        if fn(os.fsencode(stage), os.fsencode(destination), 4):
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code), str(destination))
    else:
        raise OSError(errno.ENOTSUP, "atomic no-replace directory publication is unsupported on this platform")


def run(args):
    if not atom(args.assembly):
        raise ValueError("provide the assembly name used by all three matrices")
    dest = args.output.absolute()
    if os.path.lexists(dest):
        raise FileExistsError(f"output already exists: {dest}")
    if not dest.parent.is_dir():
        raise ValueError("output parent does not exist")
    inputs = {k: getattr(args, k) for k in ("reference_train","target_train","target","variant_map")}
    # Hash and verify both before and after reading. A concurrently edited input
    # cannot produce a report that certifies the hash of a different file.
    hashes = {name: file_hash(p) for name, p in inputs.items()}
    markers = read_map(args.variant_map, args.assembly)
    paired = dict(matrix(args.target_train, markers))
    training_ids = set(paired)
    counts = [0] * len(markers)
    equal = [0] * len(markers)
    for sample, ref in matrix(args.reference_train, markers):
        if sample not in paired:
            raise ValueError(f"training matrices have different samples (reference-only: {sample})")
        tgt = paired.pop(sample)
        for i, (a, b) in enumerate(zip(ref, tgt)):
            if a != MISSING and b != MISSING:
                counts[i] += 1
                equal[i] += a == b
    if paired:
        raise ValueError("training matrices have different samples (target-only records)")
    statuses = ["insufficient_pairs" if n < MIN_PAIRS else
                "discordant" if same * 100 < MIN_PERCENT * n else "pass"
                for n, same in zip(counts, equal)]
    n_pass = statuses.count("pass")
    if args.apply and not n_pass:
        raise ValueError("no supported markers for applying the mask; run without --apply for a report")
    affected_cells, target_n = 0, 0
    stage = Path(tempfile.mkdtemp(prefix=".paired-qc-", dir=dest.parent))
    try:
        with (stage/"marker_qc.tsv").open("w", encoding="utf8", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(["marker_id", "n_pairs", "n_concordant", "status"])
            writer.writerows(zip(markers, counts, equal, statuses))
        mask = [s != "pass" for s in statuses]
        handle = (stage/"masked_target.tsv").open("w", encoding="utf8", newline="") if args.apply else contextlib.nullcontext()
        with handle as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n") if f else None
            if writer:
                writer.writerow(["sample_id", *markers])
            for sample, calls in matrix(args.target, markers):
                if sample in training_ids:
                    raise ValueError(f"target sample overlaps training cohort: {sample}")
                target_n += 1
                affected_cells += sum(x != MISSING and bad for x, bad in zip(calls, mask))
                if writer:
                    writer.writerow([sample, *["NA" if bad or x == MISSING else str(x) for x, bad in zip(calls, mask)]])
        if any(file_hash(path) != hashes[name] for name, path in inputs.items()):
            raise ValueError("an input file changed while the report was being prepared")
        report = dict(schema="oryvia.paired_platform_qc.v1", mode="apply" if args.apply else "report",
                      assembly=args.assembly, encoding="diploid ALT allele count; NA missing",
                      minimum_jointly_observed_pairs=MIN_PAIRS, minimum_exact_agreement_percent=MIN_PERCENT,
                      training_pairs=len(training_ids), target_samples=target_n, markers=len(markers),
                      n_pass=n_pass, n_discordant=statuses.count("discordant"),
                      n_insufficient_pairs=statuses.count("insufficient_pairs"),
                      target_observed_cells_at_flagged_markers=affected_cells, source_sha256=hashes,
                      status="supported" if n_pass else "no_supported_markers")
        (stage/"report.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n",encoding="utf8")
        publish(stage, dest)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference-train", "target-train", "target", "variant-map"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--assembly", required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory with an existing parent")
    parser.add_argument("--apply", action="store_true", help="also write target observations with flagged columns set to NA")
    args = parser.parse_args()
    try:
        run(args)
    except (ValueError, OSError, EOFError, csv.Error) as exc:
        parser.exit(2, f"paired_platform_qc: {exc}\n")


def _native_entry():
    main()


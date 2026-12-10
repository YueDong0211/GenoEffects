"""Read NCBI Datasets genome packages and explicit sequence metadata locally.

Package layout and SequenceInfo fields follow the two NCBI references below.
Only selected annotation/reference members are materialized; the uploaded ZIP
is retained unchanged. No downloading, rehydration or coordinate lift-over occurs.
"""
from __future__ import annotations
import gzip, hashlib, io, json, os, re, stat, zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

REFERENCES = [
    {'title': 'NCBI Datasets Genome Package', 'url': 'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/data-packages/genome/'},
    {'title': 'NCBI Genome sequence report', 'url': 'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/data-reports/genome-sequence/'}]
MAX_MEMBERS = 20000
MAX_TOTAL_BYTES = 12 * 1024**3
MAX_MEMBER_BYTES = 10 * 1024**3
MAX_METADATA_BYTES = 32 * 1024**2
ACCESSION = re.compile(r'GC[AF]_\d+\.\d+\Z')


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def _safe_member(name):
    if not isinstance(name, str) or not name or '\\' in name or '\x00' in name:
        raise ValueError('Invalid path in NCBI ZIP')
    clean = name.rstrip('/')
    parts = clean.split('/')
    if not clean or clean.startswith('/') or any(p in ('', '.', '..') for p in parts):
        raise ValueError('Unsafe path in NCBI ZIP: ' + name)
    for part in parts:
        if ':' in part or part.endswith((' ', '.')) or re.match(r'(?i)^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|$)', part):
            raise ValueError('Unsafe platform path in NCBI ZIP: ' + name)
    return clean


def _members(z):
    entries = z.infolist()
    if len(entries) > MAX_MEMBERS:
        raise ValueError('NCBI ZIP exceeds the 20000-member import limit')
    total = 0
    result, seen = {}, set()
    for item in entries:
        _safe_member(item.orig_filename)
        name = _safe_member(item.filename)
        if name.casefold() in seen:
            raise ValueError('Duplicate or case-colliding ZIP member: ' + name)
        seen.add(name.casefold())
        mode = (item.external_attr >> 16) & 0xffff
        if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
            raise ValueError('ZIP links and special files are not reference inputs')
        if item.flag_bits & 1:
            raise ValueError('Encrypted NCBI ZIP members are unsupported')
        total += item.file_size
        if item.file_size > MAX_MEMBER_BYTES or total > MAX_TOTAL_BYTES:
            raise ValueError('NCBI ZIP exceeds the local uncompressed-size import limit')
        if not item.is_dir():
            result[name] = item
    return result


def _json_member(z, members, name, lines=False):
    info = members[name]
    if info.file_size > MAX_METADATA_BYTES:
        raise ValueError('NCBI JSON metadata exceeds 32 MiB: ' + name)
    content = z.read(info).decode('utf-8-sig')
    try:
        value = [json.loads(line) for line in content.splitlines() if line.strip()] if lines else json.loads(content)
    except (ValueError, UnicodeError) as exc:
        raise ValueError('Invalid NCBI JSON metadata: ' + name) from exc
    if lines and any(not isinstance(row, dict) for row in value):
        raise ValueError('NCBI JSON Lines rows must be objects: ' + name)
    return value


def _inspect(z):
    members = _members(z)
    catalogs = [name for name in members if name.endswith(('ncbi_dataset/data/dataset_catalog.json', 'ncbi_dataset/dataset_catalog.json'))]
    if len(catalogs) != 1:
        raise ValueError('Provide an NCBI Datasets genome ZIP containing one dataset_catalog.json')
    catalog_name = catalogs[0]
    root = catalog_name.split('ncbi_dataset/', 1)[0] + 'ncbi_dataset/data/'
    catalog = _json_member(z, members, catalog_name)
    if not isinstance(catalog, dict):
        raise ValueError('NCBI dataset catalog must be an object')
    groups = defaultdict(list)
    for name in members:
        if name.startswith(root):
            parts = name[len(root):].split('/')
            if len(parts) >= 2 and ACCESSION.fullmatch(parts[0]):
                groups[parts[0]].append(name)
    for record in catalog.get('assemblies', []):
        if isinstance(record, dict) and ACCESSION.fullmatch(str(record.get('accession', ''))):
            groups.setdefault(record['accession'], [])
    report_name = root + 'assembly_data_report.jsonl'
    assembly_rows = _json_member(z, members, report_name, lines=True) if report_name in members else []
    assembly_meta = {}
    for row in assembly_rows:
        acc = str(row.get('accession', row.get('assemblyAccession', '')))
        if ACCESSION.fullmatch(acc):
            if acc in assembly_meta:
                raise ValueError('Duplicate assembly metadata record: ' + acc)
            assembly_meta[acc] = row
            groups.setdefault(acc, [])
    if not groups:
        raise ValueError('No versioned genome assembly was found in the NCBI package')
    assemblies = []
    for accession, names in sorted(groups.items()):
        annotation = [n for n in names if PurePosixPath(n).name.lower() in ('genomic.gff', 'genomic.gff3', 'genomic.gtf', 'genomic.gff.gz', 'genomic.gff3.gz', 'genomic.gtf.gz')]
        fasta = [n for n in names if PurePosixPath(n).name.lower().endswith(('_genomic.fna', '_genomic.fna.gz')) or PurePosixPath(n).name.lower() in ('genomic.fna', 'genomic.fna.gz')]
        sequence = [n for n in names if PurePosixPath(n).name == 'sequence_report.jsonl']
        meta = assembly_meta.get(accession, {})
        assemblies.append({'accession': accession, 'annotation_files': annotation, 'fasta_files': fasta,
                          'sequence_report_files': sequence, 'has_annotation': bool(annotation),
                          'organism': meta.get('organism', {}), 'assembly_info': meta.get('assemblyInfo', {}),
                          'annotation_info': meta.get('annotationInfo', {})})
    dehydrated = any(PurePosixPath(n).name in ('fetch.txt', 'fetch.tsv') for n in members)
    return {'schema': 'oryvia.ncbi_reference_package.v1', 'assemblies': assemblies,
            'assembly_count': len(assemblies), 'selection_required': len(assemblies) != 1,
            'catalog_member': catalog_name, 'assembly_report_member': report_name if report_name in members else None,
            'dehydrated': dehydrated, 'member_count': len(members),
            'uncompressed_bytes': sum(i.file_size for i in members.values()),
            'references': REFERENCES}, members


def inspect_ncbi_package(path):
    try:
        with zipfile.ZipFile(path) as z:
            return _inspect(z)[0]
    except zipfile.BadZipFile as exc:
        raise ValueError('Invalid or incomplete ZIP file') from exc


def parse_sequence_report(path, expected_assembly=None):
    aliases = defaultdict(set)
    rows, accessions, lengths, alternate = [], set(), {}, {}
    opener = gzip.open if str(path).lower().endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if len(line) > MAX_METADATA_BYTES:
                raise ValueError('Sequence report row exceeds the metadata limit')
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError('Invalid sequence_report.jsonl row ' + str(number)) from exc
            if not isinstance(row, dict):
                raise ValueError('Sequence report rows must be objects')
            accession = str(row.get('assemblyAccession', ''))
            if not ACCESSION.fullmatch(accession):
                raise ValueError('Sequence report requires a versioned assemblyAccession')
            accessions.add(accession)
            if expected_assembly and accession != expected_assembly:
                raise ValueError('Sequence report assembly differs from selected assembly')
            refseq, genbank = str(row.get('refseqAccession') or ''), str(row.get('genbankAccession') or '')
            # GCA annotation follows its GenBank sequence accession; GCF follows RefSeq.
            canonical = (genbank or refseq) if accession.startswith('GCA_') else (refseq or genbank)
            if not canonical:
                raise ValueError('Sequence report requires a RefSeq or GenBank sequence accession')
            length = row.get('length')
            if isinstance(length, bool) or not str(length).isdigit() or int(length) < 1:
                raise ValueError('Sequence report requires a positive integer length')
            if canonical in lengths:
                raise ValueError('Duplicate canonical sequence in sequence report: ' + canonical)
            lengths[canonical] = int(length)
            names = [canonical, row.get('sequenceName'), row.get('ucscStyleName')]
            # chrName also occurs on unlocalized scaffolds. It names a chromosome
            # coordinate only when this row describes the assembled molecule.
            if row.get('role') == 'assembled-molecule':
                names.append(row.get('chrName'))
            for name in names:
                if name is not None and str(name) not in ('', 'na', 'Un'):
                    aliases[str(name)].add(canonical)
            alternate[canonical] = [x for x in (refseq, genbank) if x and x != canonical]
            rows.append(row)
    if not rows:
        raise ValueError('Sequence report contains no sequence records')
    if len(accessions) != 1:
        raise ValueError('Use a sequence report for one selected genome assembly')
    return {'aliases': {k: next(iter(v)) for k, v in aliases.items() if len(v) == 1},
            'ambiguous': {k: sorted(v) for k, v in aliases.items() if len(v) > 1},
            'metadata': {'Assembly accession': next(iter(accessions)), 'format': 'NCBI SequenceInfo JSONL'},
            'sequence_lengths': lengths, 'alternate_accessions': alternate, 'rows': rows,
            'alias_policy': 'explicit sequenceName/ucscStyleName and assembled-molecule chrName; alternate RefSeq/GenBank accessions retained as metadata without unverified coordinate substitution'}


def _write_member(z, member, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError('Reference extraction destination already exists: ' + str(target))
    digest = hashlib.sha256()
    md5 = hashlib.md5()
    total = 0
    with z.open(member) as source, target.open('xb') as dest:
        for chunk in iter(lambda: source.read(1024**2), b''):
            total += len(chunk)
            if total > MAX_MEMBER_BYTES or total > member.file_size:
                raise ValueError('NCBI ZIP member exceeds its declared size')
            dest.write(chunk)
            digest.update(chunk)
            md5.update(chunk)
    if total != member.file_size:
        raise ValueError('Incomplete NCBI ZIP member')
    return {'bytes': total, 'sha256': digest.hexdigest(), 'md5': md5.hexdigest()}


def extract_ncbi_package(path, outdir, assembly_id=None):
    path, out = Path(path), Path(outdir).resolve()
    with zipfile.ZipFile(path) as z:
        info, members = _inspect(z)
        choices = [a['accession'] for a in info['assemblies']]
        if assembly_id is None or str(assembly_id).strip() == '':
            if len(choices) != 1:
                raise ValueError('Choose one NCBI assembly accession: ' + ', '.join(choices))
            assembly_id = choices[0]
        if assembly_id not in choices:
            raise ValueError('Selected assembly is absent from the NCBI package: ' + str(assembly_id))
        selected = next(a for a in info['assemblies'] if a['accession'] == assembly_id)
        annotations = selected['annotation_files']
        gff = [n for n in annotations if '.gff' in PurePosixPath(n).name.lower()]
        candidates = gff or annotations
        if len(candidates) > 1:
            raise ValueError('Multiple annotations for the selected assembly; provide one annotation release')
        if not candidates:
            raise ValueError('Selected NCBI package has no genomic.gff or genomic.gtf; download the assembly with GFF3 annotation included' + (' and rehydrate its sequence files' if info['dehydrated'] else ''))
        if len(selected['fasta_files']) > 1 or len(selected['sequence_report_files']) > 1:
            raise ValueError('Multiple reference FASTA or sequence reports for the selected assembly')
        names = [candidates[0], *selected['sequence_report_files'], *selected['fasta_files'], info['catalog_member']]
        if info['assembly_report_member']:
            names.append(info['assembly_report_member'])
        checksum_members = [n for n in members if PurePosixPath(n).name == 'md5sum.txt']
        expected_md5 = {}
        if len(checksum_members) == 1:
            checkinfo = members[checksum_members[0]]
            if checkinfo.file_size > MAX_METADATA_BYTES:
                raise ValueError('NCBI checksum metadata exceeds the import limit')
            prefix = checksum_members[0][:-len('md5sum.txt')]
            for line in z.read(checkinfo).decode('utf-8-sig').splitlines():
                match = re.fullmatch(r'([a-fA-F0-9]{32})\s+\*?(.+)', line.strip())
                if match:
                    name = match.group(2)
                    if name.startswith('./'):
                        name = name[2:]
                    expected_md5[prefix + _safe_member(name)] = match.group(1).lower()
        sources, records = [], []
        for name in names:
            target = (out / PurePosixPath(name)).resolve()
            if out not in target.parents:
                raise ValueError('NCBI extraction path escapes its run directory')
            values = _write_member(z, members[name], target)
            expected = expected_md5.get(name)
            if expected and values['md5'] != expected:
                raise ValueError('NCBI package MD5 mismatch: ' + name)
            records.append({'member': name, 'path': str(target), **values, 'md5_validation': 'matched' if expected else 'not_supplied'})
            if name == candidates[0]:
                kind = 'gtf' if '.gtf' in name.lower() else 'gff3'
                sources.append({'name': target.name, 'path': str(target), 'kind': kind, 'role': 'annotation', 'assembly_id': assembly_id})
            elif name in selected['fasta_files']:
                sources.append({'name': target.name, 'path': str(target), 'kind': 'fasta', 'role': 'reference', 'assembly_id': assembly_id})
            elif name in selected['sequence_report_files']:
                parse_sequence_report(target, assembly_id)
                sources.append({'name': target.name, 'path': str(target), 'kind': 'sequence_report', 'role': 'sequence_report', 'assembly_id': assembly_id})
        manifest = {**info, 'selected_assembly': assembly_id, 'source_zip': str(path), 'source_zip_sha256': _sha(path),
                    'selected_files': records, 'annotation_member': candidates[0], 'reference_scope': 'reference annotation and metadata; population genotypes supplied separately'}
        out.mkdir(parents=True, exist_ok=True)
        (out / 'ncbi_reference_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
        return sources, manifest


def expand_reference_sources(sources, outdir, assembly_id=None):
    """Expand at most one reference package; all paths are server-owned inputs."""
    from genomic_annotation import classify_source
    packages, rest = [], []
    for source in sources:
        kind = source.get('kind')
        if kind in (None, 'auto'):
            kind = classify_source(source['path'])['kind']
        (packages if kind == 'ncbi_reference' or source.get('role') == 'ncbi_reference' else rest).append(source)
    if len(packages) > 1:
        raise ValueError('Choose one NCBI reference package for this analysis')
    if not packages:
        return list(sources), []
    existing_annotation = [s for s in rest if s.get('kind') in ('gff3', 'gtf', 'feature_table', 'bed_annotation') or classify_source(s['path'])['kind'] in ('gff3', 'gtf', 'feature_table', 'bed_annotation')]
    if existing_annotation:
        raise ValueError('Choose the NCBI package annotation or a separate annotation file, not both')
    expanded, manifest = extract_ncbi_package(packages[0]['path'], outdir, assembly_id)
    return rest + expanded, [manifest]

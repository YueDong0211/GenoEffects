"""Audit assembly identities and sequence metadata before coordinate annotation.

Compatibility is a metadata statement, not a whole-sequence identity test.
No coordinate conversion, chromosome-name stripping or silent version upgrade.
"""
from __future__ import annotations
import csv
import gzip
import hashlib
import io
import json
import re
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote

ACCESSION = re.compile(r'GC[AF]_\d+\.\d+\Z')
ACCESSION_IN_TEXT = re.compile(r'(?<![A-Za-z0-9])GC[AF]_\d+\.\d+(?!\d)')
CUSTOM_ID = re.compile(r'custom:[A-Za-z0-9][A-Za-z0-9_.-]{0,119}\Z')
CUSTOM_IN_TEXT = re.compile(r'(?<![A-Za-z0-9])custom:[A-Za-z0-9][A-Za-z0-9_.-]{0,119}(?![A-Za-z0-9_.-])')
SEQUENCE_ACCESSION = re.compile(r'[A-Z]{1,6}_?\d+\.\d+\Z')
REFERENCES = [
    {'title': 'NCBI GFF3 format: assembly accession.version and sequence identifiers', 'url': 'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/file-formats/annotation-files/about-ncbi-gff3/'},
    {'title': 'NCBI Genome sequence report: accessions, aliases and length', 'url': 'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/data-reports/genome-sequence/'},
    {'title': 'NCBI Genome assembly versioning and status', 'url': 'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/policies-annotation/genome-processing/version-status/'},
    {'title': 'NCBI RefSeq and GenBank assembly differences', 'url': 'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/policies-annotation/genome-processing/refseq-genbank-differences/'},
    {'title': 'VCF version 4.5 specification', 'url': 'https://samtools.github.io/hts-specs/VCFv4.5.pdf'}]


def _text(path):
    path = Path(path)
    with path.open('rb') as stream:
        compressed = stream.read(2) == b'\x1f\x8b'
    return gzip.open(path, 'rt', encoding='utf-8-sig') if compressed else path.open('rt', encoding='utf-8-sig')


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _identities(text):
    return ACCESSION_IN_TEXT.findall(str(text)) + CUSTOM_IN_TEXT.findall(str(text))


def _positive(value, label):
    if isinstance(value, bool) or not re.fullmatch(r'\d+', str(value)) or int(value) < 1:
        raise ValueError(label + ' must be a positive integer')
    return int(value)


def _contig_fields(text):
    result = {}
    for match in re.finditer(r'(?:^|,)\s*([^=,]+)=("(?:\\.|[^"\\])*"|[^,]*)', text):
        key, value = match.groups()
        if value.startswith('"'):
            value = value[1:-1].replace('\\"', '"').replace('\\\\', '\\')
        if key.strip() in result:
            raise ValueError('Duplicate VCF contig field: ' + key)
        result[key.strip()] = value
    return result


def _seq(result, ident):
    if not ident or '\x00' in ident:
        raise ValueError('Empty or invalid sequence identifier')
    return result['sequences'].setdefault(ident, {'seqid': ident, 'length': None, 'record_n': 0,
                                                'min_position': None, 'max_end': None, 'region_start': None,
                                                'region_end': None, 'circular': False, 'md5': None})


def _record(result, ident, start, end):
    start, end = _positive(start, 'Coordinate start'), _positive(end, 'Coordinate end')
    if end < start:
        raise ValueError('Coordinate end precedes start: ' + ident)
    seq = _seq(result, ident)
    seq['record_n'] += 1
    seq['min_position'] = start if seq['min_position'] is None else min(start, seq['min_position'])
    seq['max_end'] = end if seq['max_end'] is None else max(end, seq['max_end'])


def inspect_assembly_source(source):
    """Read a single local source. Syntax errors are explicit ValueErrors."""
    path = Path(source['path'])
    kind = source.get('kind', '')
    if kind == 'plink_component':
        kind = 'bim' if path.name.lower().endswith('.bim') else 'pvar' if path.name.lower().endswith('.pvar') else 'unsupported'
    ident = str(source.get('id') or source.get('upload_id') or path.name)
    result = {'id': ident, 'name': source.get('name') or path.name, 'kind': kind,
              'assembly_accessions': [], 'assembly_labels': [], 'sequences': {}, 'aliases': {}, 'ambiguous_aliases': {},
              'annotation_release': None, 'verified_sequence_equivalences': [], 'sha256': _sha(path), 'bytes': path.stat().st_size}
    assemblies = set()
    supplied = source.get('assembly_accession')
    if supplied:
        if not ACCESSION.fullmatch(str(supplied)) and not CUSTOM_ID.fullmatch(str(supplied)):
            raise ValueError('Source assembly identity requires an accession.version or custom:name_version')
        assemblies.add(str(supplied))
    if kind == 'sequence_report':
        from ncbi_reference import parse_sequence_report
        report = parse_sequence_report(path)
        assemblies.add(report['metadata']['Assembly accession'])
        result['aliases'], result['ambiguous_aliases'] = report['aliases'], report['ambiguous']
        for seqid, length in report['sequence_lengths'].items():
            _seq(result, seqid)['length'] = length
    elif kind == 'assembly_report':
        from genomic_annotation import parse_assembly_report
        report = parse_assembly_report(path)
        # A paired GCA/GCF report can list both assembly IDs. Its own provenance
        # must identify one selected assembly; paired IDs are not interchangeable.
        own = report['metadata'].get('Assembly accession')
        if not own:
            preferred = 'GenBank assembly accession' if supplied and supplied.startswith('GCA_') else 'RefSeq assembly accession'
            fallback = 'RefSeq assembly accession' if preferred.startswith('GenBank') else 'GenBank assembly accession'
            own = next((report['metadata'].get(key) for key in (preferred, fallback) if ACCESSION_IN_TEXT.search(str(report['metadata'].get(key, '')))), None)
        if own:
            assemblies.update(ACCESSION_IN_TEXT.findall(str(own)))
        alias_targets = defaultdict(set)
        prefer_genbank = bool((own or supplied) and str(own or supplied).startswith('GCA_'))
        for row in report['rows']:
            order = ('GenBank-Accn', 'RefSeq-Accn', 'Sequence-Name') if prefer_genbank else ('RefSeq-Accn', 'GenBank-Accn', 'Sequence-Name')
            seqid = next((row.get(k) for k in order if row.get(k) not in (None, '', 'na')), None)
            if seqid:
                if seqid in result['sequences']:
                    raise ValueError('Duplicate assembly-report sequence: ' + seqid)
                _seq(result, seqid)['length'] = _positive(row.get('Sequence-Length'), 'Sequence length')
                names = [seqid, row.get('Sequence-Name'), row.get('UCSC-style-name')]
                if row.get('Sequence-Role') == 'assembled-molecule':
                    names.append(row.get('Assigned-Molecule'))
                refseq, genbank = row.get('RefSeq-Accn'), row.get('GenBank-Accn')
                if row.get('Relationship') == '=' and all(x not in (None, '', 'na') for x in (refseq, genbank)):
                    names.extend([refseq, genbank])
                    result['verified_sequence_equivalences'].append([refseq, genbank])
                for name in names:
                    if name not in (None, '', 'na'):
                        alias_targets[name].add(seqid)
        result['aliases'] = {k: next(iter(v)) for k, v in alias_targets.items() if len(v) == 1}
        result['ambiguous_aliases'] = {k: sorted(v) for k, v in alias_targets.items() if len(v) > 1}
    elif kind in ('vcf', 'pvar'):
        seen_contigs, saw_header = set(), False
        with _text(path) as stream:
            for line in stream:
                if line.startswith(('##reference=', '##assembly=')):
                    result['assembly_labels'].append(line.strip().split('=', 1)[1])
                    assemblies.update(_identities(line))
                elif line.startswith('##contig=<'):
                    attrs = _contig_fields(line.strip()[10:-1])
                    seqid = attrs.get('ID')
                    if not seqid or seqid in seen_contigs:
                        raise ValueError('Missing or duplicate VCF contig ID')
                    seen_contigs.add(seqid)
                    seq = _seq(result, seqid)
                    length = attrs.get('length', attrs.get('Length'))
                    if length is not None:
                        seq['length'] = _positive(length, 'VCF contig length')
                    if attrs.get('md5'):
                        if not re.fullmatch(r'[A-Fa-f0-9]{32}', attrs['md5']):
                            raise ValueError('VCF contig md5 must have 32 hexadecimal characters')
                        seq['md5'] = attrs['md5'].lower()
                    if attrs.get('assembly'):
                        result['assembly_labels'].append(attrs['assembly'])
                        assemblies.update(_identities(attrs['assembly']))
                elif line.startswith('#CHROM'):
                    saw_header = True
                elif line.startswith('#') or not line.strip():
                    continue
                else:
                    if not saw_header:
                        raise ValueError('VCF/PVAR column header missing')
                    fields = line.rstrip('\r\n').split('\t')
                    if len(fields) < 5:
                        raise ValueError('VCF/PVAR record has fewer than five columns')
                    pos = _positive(fields[1], 'VCF POS')
                    ref = fields[3]
                    end = pos + len(ref)-1
                    if len(fields) > 7:
                        match = re.search(r'(?:^|;)END=(\d+)(?:;|$)', fields[7])
                        if match:
                            end = max(end, int(match.group(1)))
                    _record(result, fields[0], pos, end)
        if not saw_header:
            raise ValueError('VCF/PVAR column header missing')
    elif kind in ('gff3', 'gtf'):
        with _text(path) as stream:
            for line in stream:
                if line.startswith('##FASTA'):
                    break
                if line.startswith(('#!genome-build', '##genome-build')):
                    assemblies.update(_identities(line))
                    result['assembly_labels'].append(line.strip())
                elif line.startswith(('#!annotation-date', '#!annotation-source')):
                    result['annotation_release'] = (result['annotation_release'] or '') + line.strip() + '\n'
                elif line.startswith('##sequence-region'):
                    fields = line.split()
                    if len(fields) != 4:
                        raise ValueError('Malformed GFF3 sequence-region directive')
                    seq = _seq(result, unquote(fields[1]))
                    start, end = _positive(fields[2], 'GFF region start'), _positive(fields[3], 'GFF region end')
                    if end < start or seq['region_end'] is not None:
                        raise ValueError('Invalid or duplicate GFF3 sequence-region')
                    seq['region_start'], seq['region_end'] = start, end
                elif line.startswith('#') or not line.strip():
                    continue
                else:
                    fields = line.rstrip('\r\n').split('\t')
                    if len(fields) != 9:
                        raise ValueError('GFF/GTF feature must have nine columns')
                    seqid = unquote(fields[0])
                    _record(result, seqid, fields[3], fields[4])
                    if fields[2] == 'region' and re.search(r'(?:^|;)Is_circular=true(?:;|$)', fields[8]):
                        _seq(result, seqid)['circular'] = True
    elif kind == 'fasta':
        current, digest = None, None
        with _text(path) as stream:
            for line in stream:
                if line.startswith('>'):
                    if current is not None:
                        current['md5'] = digest.hexdigest()
                    header = line[1:].split()
                    if not header:
                        raise ValueError('FASTA header requires a sequence identifier')
                    seqid = header[0]
                    if seqid in result['sequences']:
                        raise ValueError('Duplicate FASTA sequence ID: ' + seqid)
                    current = _seq(result, seqid)
                    current['length'], digest = 0, hashlib.md5()
                elif line.strip():
                    if current is None:
                        raise ValueError('FASTA sequence before a header')
                    bases = ''.join(line.split()).upper()
                    current['length'] += len(bases)
                    digest.update(bases.encode('ascii'))
        if current is not None:
            current['md5'] = digest.hexdigest()
    elif kind in ('variant_map', 'bim', 'feature_table', 'bed_annotation'):
        with _text(path) as stream:
            if kind == 'bim':
                for line in stream:
                    if line.strip():
                        fields = line.split()
                        if len(fields) != 6:
                            raise ValueError('BIM records require six fields')
                        _record(result, fields[0], fields[3], fields[3])
            elif kind == 'bed_annotation':
                for line in stream:
                    if line.startswith(('#', 'track ', 'browser ')) or not line.strip():
                        continue
                    fields = line.split('\t')
                    if len(fields) < 3 or not fields[1].isdigit():
                        raise ValueError('BED requires chromosome, zero-based start and exclusive end')
                    _record(result, fields[0], int(fields[1])+1, fields[2].strip())
            else:
                first = stream.readline()
                delimiter = ',' if kind == 'variant_map' and '\t' not in first else '\t'
                reader = csv.DictReader(__import__('itertools').chain([first], stream), delimiter=delimiter)
                for row in reader:
                    if kind == 'variant_map':
                        _record(result, row.get('chromosome'), row.get('position'), row.get('position'))
                    else:
                        _record(result, row.get('genomic_accession'), row.get('start'), row.get('end'))
    else:
        raise ValueError('Unsupported assembly-audit source kind: ' + kind)
    result['assembly_accessions'] = sorted(assemblies)
    result['sequence_count'] = len(result['sequences'])
    if not result['sequence_count']:
        raise ValueError('No sequence metadata or coordinates found')
    return result


def audit_reference_assembly(sources, declarations=None, aliases=None):
    """Compare sources; manual declarations fill missing assembly identity only.

    Declarations: {source_id: {assembly_accession: 'GCF_...version' or
    'custom:lab_build_v1',
    confirmed: true, note: '...'}}. Aliases: {source_id: {input_seqid:
    canonical_seqid}}. Name mappings never permit a sequence-version change.
    Caller passes extracted NCBI files with their selected assembly_accession.
    """
    declarations, aliases = declarations or {}, aliases or {}
    if not isinstance(sources, list) or not isinstance(declarations, dict) or not isinstance(aliases, dict):
        raise ValueError('Sources must be an array; declarations and aliases must be objects')
    inspected, issues, checks = [], [], []
    def issue(code, severity, source_id, message, **details):
        issues.append({'code': code, 'severity': severity, 'source_id': source_id, 'message': message, **details})
    ids = set()
    for source in sources:
        sid = str(source.get('id') or source.get('upload_id') or Path(source['path']).name)
        if sid in ids:
            raise ValueError('Assembly source identifiers must be unique')
        ids.add(sid)
        try:
            item = inspect_assembly_source(source)
        except (ValueError, OSError, UnicodeError) as exc:
            issue('SOURCE_READ_ERROR', 'error', sid, str(exc))
            continue
        item['declared'] = False
        observed = item['assembly_accessions']
        declaration = declarations.get(sid, {})
        if not isinstance(declaration, dict):
            raise ValueError('Each assembly declaration must be an object')
        declared = str(declaration.get('assembly_accession') or '').strip()
        valid_declaration = bool(ACCESSION.fullmatch(declared) or CUSTOM_ID.fullmatch(declared))
        if declared and not valid_declaration:
            issue('ASSEMBLY_VERSION_REQUIRED', 'pending', sid, 'Enter an assembly accession.version or custom:name_version.')
        elif declared and declaration.get('confirmed') is not True:
            issue('DECLARATION_UNCONFIRMED', 'pending', sid, 'Confirm the declared assembly version.')
        elif declared and observed and any(x != declared for x in observed):
            issue('DECLARATION_CONFLICT', 'error', sid, 'The declaration differs from the file metadata.', observed=observed, declared=declared)
        elif declared and not observed:
            item['declared'] = True
            item['assembly_accessions'] = [declared]
            item['declaration_note'] = str(declaration.get('note') or '')
        custom_observed = [x for x in item['assembly_accessions'] if CUSTOM_ID.fullmatch(x)]
        if custom_observed:
            confirmed_custom = len(custom_observed) == 1 and declared == custom_observed[0] and declaration.get('confirmed') is True
            if not confirmed_custom:
                issue('CUSTOM_REFERENCE_UNCONFIRMED', 'pending', sid, 'Confirm the custom reference identifier for this source.')
            item['declared'] = confirmed_custom
            item['identity_kind'] = 'custom_declared' if confirmed_custom else 'custom_unconfirmed'
            item['declaration_note'] = str(declaration.get('note') or '')
        else:
            item['identity_kind'] = 'ncbi_declared' if item['declared'] else 'ncbi_metadata' if item['assembly_accessions'] else 'unresolved'
        if len(item['assembly_accessions']) > 1:
            issue('MULTIPLE_ASSEMBLIES', 'error', sid, 'The source identifies more than one assembly version.', accessions=item['assembly_accessions'])
        elif not item['assembly_accessions']:
            issue('ASSEMBLY_UNDECLARED', 'pending', sid, 'Assembly version is absent; provide a confirmed declaration.')
        inspected.append(item)
    all_assemblies = sorted({a for item in inspected for a in item['assembly_accessions']})
    if len(all_assemblies) > 1:
        issue('ASSEMBLY_MISMATCH', 'error', None, 'Sources use different assembly accessions or versions.', accessions=all_assemblies)
    if not inspected and not issues:
        issue('NO_SOURCES', 'pending', None, 'Provide coordinate or reference sources for assembly review.')
    known_aliases = defaultdict(set)
    equivalent_pairs = set()
    for item in inspected:
        equivalent_pairs.update(frozenset(pair) for pair in item['verified_sequence_equivalences'])
        for source_name, target in item['aliases'].items():
            known_aliases[source_name].add(target)
        for source_name, targets in item['ambiguous_aliases'].items():
            known_aliases[source_name].update(targets)
    # Only exact canonical IDs and explicit mappings are used. No chr stripping.
    per_canonical = defaultdict(list)
    available_ids = {seqid for item in inspected for seqid in item['sequences']} | {target for targets in known_aliases.values() for target in targets}
    for item in inspected:
        manual = aliases.get(item['id'], {})
        if not isinstance(manual, dict) or any(not isinstance(k, str) or not isinstance(v, str) or not v for k, v in manual.items()):
            raise ValueError('Sequence aliases must map input text identifiers to canonical text identifiers')
        unknown_names = set(manual)-set(item['sequences'])
        if unknown_names:
            issue('UNKNOWN_ALIAS_SOURCE', 'pending', item['id'], 'Some manual aliases do not occur in this source.', seqids=sorted(unknown_names))
        unknown_targets = set(manual.values()) - available_ids
        if unknown_targets:
            issue('UNKNOWN_ALIAS_TARGET', 'pending', item['id'], 'Some manual alias targets do not occur in the supplied reference identifiers.', seqids=sorted(unknown_targets))
        resolved_in_source = defaultdict(list)
        for original, seq in item['sequences'].items():
            candidates = known_aliases.get(original, set())
            target = manual.get(original)
            origin = 'manual_alias' if target else 'metadata_alias' if len(candidates) == 1 else 'exact_id'
            if not target and len(candidates) > 1:
                issue('AMBIGUOUS_SEQUENCE_ALIAS', 'pending', item['id'], 'Select the exact sequence accession for this alias.', seqid=original, candidates=sorted(candidates))
                target = original
            if not target:
                target = next(iter(candidates)) if len(candidates) == 1 else original
            if SEQUENCE_ACCESSION.fullmatch(original) and target != original and SEQUENCE_ACCESSION.fullmatch(target):
                if frozenset((original, target)) not in equivalent_pairs or original.rsplit('.', 1)[0] == target.rsplit('.', 1)[0]:
                    issue('SEQUENCE_ACCESSION_REMAP', 'error', item['id'], 'Sequence accessions require explicit sequence equivalence in an assembly report; version changes are not aliases.', seqid=original, target=target)
                else:
                    origin = 'assembly_report_sequence_equivalence'
            resolved_in_source[target].append(original)
            item.setdefault('resolved_aliases', {})[original] = target
            entry = {**seq, 'source_id': item['id'], 'source_kind': item['kind'], 'canonical_seqid': target, 'resolution': origin}
            per_canonical[target].append(entry)
        for target, originals in resolved_in_source.items():
            if len(originals) > 1:
                issue('ALIAS_COLLISION', 'error', item['id'], 'Distinct sequence IDs in one source resolve to the same reference sequence.', seqids=originals, target=target)
    for seqid, entries in per_canonical.items():
        lengths = sorted({row['length'] for row in entries if row['length'] is not None})
        hashes = sorted({row['md5'] for row in entries if row['md5']})
        if len(lengths) > 1:
            issue('SEQUENCE_LENGTH_MISMATCH', 'error', None, 'Sequence lengths differ between sources.', seqid=seqid, lengths=lengths)
        if len(hashes) > 1:
            issue('SEQUENCE_MD5_MISMATCH', 'error', None, 'Sequence checksums differ between sources.', seqid=seqid)
        length = lengths[0] if len(lengths) == 1 else None
        circular = any(row['circular'] for row in entries)
        for row in entries:
            if length is not None and row['max_end'] is not None and row['max_end'] > length:
                circular_annotation = circular and row['source_kind'] in ('gff3', 'gtf')
                issue('CIRCULAR_ORIGIN_SPAN' if circular_annotation else 'COORDINATE_OUT_OF_RANGE', 'pending' if circular_annotation else 'error', row['source_id'],
                      'Circular origin-spanning annotation needs a compatible interval treatment.' if circular_annotation else 'A record extends beyond the reference sequence length.',
                      seqid=seqid, max_end=row['max_end'], length=length)
            if length is not None and row['region_end'] is not None and row['region_end'] > length:
                issue('REGION_OUT_OF_RANGE', 'error', row['source_id'], 'The declared annotation region exceeds the reference sequence.', seqid=seqid, region_end=row['region_end'], length=length)
            if row['region_end'] is not None and row['max_end'] is not None and not circular and (row['max_end'] > row['region_end'] or row['min_position'] < row['region_start']):
                issue('FEATURE_OUTSIDE_REGION', 'error', row['source_id'], 'An annotation feature falls outside its declared sequence region.', seqid=seqid)
        checks.append({'seqid': seqid, 'sources': entries, 'known_length': length, 'length_status': 'conflict' if len(lengths)>1 else 'checked' if lengths else 'not_supplied',
                       'sequence_checksum_status': 'conflict' if len(hashes)>1 else 'matched' if sum(bool(r['md5']) for r in entries)>1 else 'not_compared'})
    # Distinct versions of the same sequence accession cannot silently miss the join.
    accession_groups = defaultdict(set)
    for seqid in per_canonical:
        if SEQUENCE_ACCESSION.fullmatch(seqid):
            accession_groups[seqid.rsplit('.', 1)[0]].add(seqid)
    for base, versions in accession_groups.items():
        if len(versions) > 1:
            issue('SEQUENCE_VERSION_MISMATCH', 'error', None, 'Sources contain different versions of one sequence accession.', accession=base, versions=sorted(versions))
    reference_kinds = {'gff3', 'gtf', 'feature_table', 'bed_annotation', 'fasta', 'sequence_report', 'assembly_report'}
    reference_ids = {seqid for seqid, rows in per_canonical.items() if any(row['source_kind'] in reference_kinds for row in rows)}
    annotation_present = any(item['kind'] in {'gff3', 'gtf', 'feature_table', 'bed_annotation'} for item in inspected)
    for item in inspected:
        if item['kind'] in ('vcf', 'pvar', 'bim', 'variant_map') and reference_ids:
            for seq in item['sequences'].values():
                canonical = item['resolved_aliases'][seq['seqid']]
                if seq['record_n'] and canonical not in reference_ids:
                    issue('UNMATCHED_SEQUENCE', 'pending', item['id'], 'This coordinate sequence is absent from the supplied reference identifiers; provide an explicit mapping or matching reference.', seqid=seq['seqid'])
    errors = [row for row in issues if row['severity'] == 'error']
    pending = [row for row in issues if row['severity'] == 'pending']
    missing_only = all(row['code'] in {'ASSEMBLY_UNDECLARED', 'ASSEMBLY_VERSION_REQUIRED', 'DECLARATION_UNCONFIRMED', 'CUSTOM_REFERENCE_UNCONFIRMED', 'NO_SOURCES'} for row in pending)
    declared_any = any(item['declared'] for item in inspected)
    status = 'CONFLICT' if errors else ('NEEDS_DECLARATION' if missing_only else 'NEEDS_REVIEW') if pending else 'DECLARED_COMPATIBLE' if declared_any else 'COMPATIBLE_METADATA'
    compatible = not errors and not pending and bool(inspected)
    return {'schema': 'oryvia.assembly_audit.v1', 'status': status, 'compatible': compatible,
            'can_annotate': compatible and annotation_present, 'annotation_present': annotation_present,
            'assembly_accessions': all_assemblies, 'sources': inspected, 'sequence_checks': checks, 'issues': issues,
            'identity_kind': 'custom_declared' if compatible and any(CUSTOM_ID.fullmatch(a) for a in all_assemblies) else 'ncbi_declared' if compatible and declared_any else 'ncbi_metadata' if compatible else 'unresolved',
            'declarations': declarations, 'manual_aliases': aliases, 'references': REFERENCES,
            'scope': 'Assembly identity, explicit sequence aliases, supplied lengths/checksums and coordinate bounds. No lift-over or full reference-allele validation.',
            'annotation_version': 'Annotation releases are recorded separately from assembly versions; a newer annotation does not imply a new assembly.',
            'alias_policy': 'Explicit names within the selected reference; no automatic chromosome-name normalization or RefSeq/GenBank substitution.'}


def write_assembly_audit(result, outdir):
    """Write machine-readable provenance and compact issue/sequence tables."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out/'assembly_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    tables = {'assembly_issues.tsv': result['issues'],
              'assembly_sequences.tsv': [{**row, 'source_count': len(row['sources'])} for row in result['sequence_checks']]}
    for name, rows in tables.items():
        columns = list(dict.fromkeys(key for row in rows for key in row)) or (['code', 'severity', 'source_id', 'message'] if name == 'assembly_issues.tsv' else ['seqid', 'known_length'])
        stream = io.StringIO(newline='')
        writer = csv.DictWriter(stream, fieldnames=columns, delimiter='\t', lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(row.get(key), ensure_ascii=False) if isinstance(row.get(key), (dict, list)) else '' if row.get(key) is None else row.get(key) for key in columns})
        (out/name).write_text(stream.getvalue(), encoding='utf8')
    return {name: str(out/name) for name in ['assembly_audit.json', *tables]}

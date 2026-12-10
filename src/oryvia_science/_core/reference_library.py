"""Version-pinned NCBI Datasets catalogue and local reference downloads.

No taxon-wide download is exposed. A reference contains one selected assembly;
it is not a population genotype matrix. Network verification is recorded
separately from archive-structure and downstream sequence-file checks.
"""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import gzip
import io
import http.client
import json
from pathlib import Path
import re
import shutil
import threading
import time
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

API = 'https://api.ncbi.nlm.nih.gov/datasets/v2'
ACCESSION = re.compile(r'GC[AF]_\d+\.\d+\Z')
KEY = re.compile(r'[A-Za-z0-9_]{1,100}\Z')
ALLOWED_HOSTS = {'api.ncbi.nlm.nih.gov', 'ftp.ncbi.nlm.nih.gov'}
MAX_DOWNLOAD_BYTES = 2 * 1024**3
GROUPS = {
    'analysis': ['GENOME_FASTA', 'GENOME_GFF', 'SEQUENCE_REPORT'],
    'annotation': ['GENOME_GFF', 'SEQUENCE_REPORT'],
    'genome': ['GENOME_FASTA', 'SEQUENCE_REPORT']}
FILE_KEYS = {'GENOME_FASTA': 'all_genomic_fasta', 'GENOME_GFF': 'genome_gff', 'SEQUENCE_REPORT': 'sequence_report'}
REFERENCES = [
    {'title': 'NCBI Datasets REST API', 'url': 'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/api/rest-api/'},
    {'title': 'NCBI genome data package', 'url': 'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/data-packages/genome/'},
    {'title': 'Large genome downloads and dehydrated packages', 'url': 'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/how-tos/genomes/large-download/'},
    {'title': 'Download a genome data package', 'url': 'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/how-tos/genomes/download-genome/'},
    {'title': 'Genome assembly versioning', 'url': 'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/data-processing/policies-annotation/genome-processing/version-status/'}]


class ReferenceLibraryError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def accession(value):
    value = str(value or '').strip()
    if not ACCESSION.fullmatch(value):
        raise ReferenceLibraryError('ACCESSION_VERSION_REQUIRED', 'Select one complete GCA_ or GCF_ assembly accession including its version.')
    return value


def safe_key(value):
    value = str(value)
    if not KEY.fullmatch(value):
        raise ReferenceLibraryError('INVALID_ID', 'Invalid local record identifier.')
    return value


def validate_reference_context(value, uploads_root, presets_path=None):
    """Resolve declared coordinates and private uploaded reference attachments.

    This records a coordinate choice, not a coordinate transformation. Preset
    identities come from the local catalogue; custom/NCBI choices remain
    declarations unless checked against a downloaded package by the importer.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ReferenceLibraryError('REFERENCE_CONTEXT_INVALID', 'Reference settings must be an object.')
    allowed = {'schema', 'source', 'preset_id', 'assembly_label', 'assembly_name', 'assembly_accession',
               'organism', 'cultivar', 'annotation', 'files', 'assembly_status',
               'automatic_conversion', 'metadata_validation', 'coordinate_validation'}
    if set(value) - allowed:
        raise ReferenceLibraryError('REFERENCE_CONTEXT_INVALID', 'Unknown reference setting.')
    if value.get('schema', 'oryvia.reference_selection.v1') != 'oryvia.reference_selection.v1':
        raise ReferenceLibraryError('REFERENCE_CONTEXT_INVALID', 'Unsupported reference settings version.')
    def label(v, name, limit=240):
        if v is None:
            return ''
        if not isinstance(v, str) or len(v) > limit or any(ord(c) < 32 for c in v):
            raise ReferenceLibraryError('REFERENCE_LABEL_INVALID', 'Invalid ' + name + '.')
        return v.strip()
    source = value.get('source', 'custom')
    if source not in ('preset', 'ncbi', 'custom', 'none'):
        raise ReferenceLibraryError('REFERENCE_CONTEXT_INVALID', 'Unknown reference source.')
    out = {key: label(value.get(key), key) for key in ('preset_id', 'assembly_label', 'assembly_name',
           'assembly_accession', 'organism', 'cultivar', 'assembly_status')}
    out.update(schema='oryvia.reference_selection.v1', source=source, automatic_conversion=False)
    if out['assembly_accession']:
        out['assembly_accession'] = accession(out['assembly_accession'])
    if source == 'ncbi' and not out['assembly_accession']:
        raise ReferenceLibraryError('ACCESSION_VERSION_REQUIRED', 'Select the full NCBI accession.version.')
    preset = None
    if source == 'preset':
        catalogue = Path(presets_path or Path(__file__).parent / 'static/reference_presets.json')
        presets = json.loads(catalogue.read_text(encoding='utf8'))['presets']
        preset = next((p for p in presets if p['id'] == out['preset_id'] and p['id'] not in ('custom', 'no_coordinates')), None)
        if preset is None:
            raise ReferenceLibraryError('REFERENCE_PRESET_UNKNOWN', 'The coordinate preset is unavailable. Select a preset or enter a custom build.')
        out.update(assembly_label=preset['id'], assembly_name=preset.get('assembly') or preset['id'],
                   assembly_accession=preset.get('accession') or '', organism=preset.get('organism') or '',
                   cultivar=preset.get('cultivar') or '', assembly_status=preset.get('assembly_status') or '')
    if source == 'none':
        if value.get('files') or value.get('annotation'):
            raise ReferenceLibraryError('COORDINATES_REQUIRED', 'Name the coordinate build before attaching reference files or annotation.')
        out.update(assembly_label='no_coordinates', assembly_name='', assembly_accession='', preset_id='')
    elif not out['assembly_label']:
        raise ReferenceLibraryError('REFERENCE_LABEL_REQUIRED', 'Enter the coordinate build used by the data.')
    annotation = value.get('annotation')
    if annotation is not None:
        fields = {'id', 'name', 'release', 'provider', 'source_url', 'assembly_id'}
        if not isinstance(annotation, dict) or set(annotation) - fields:
            raise ReferenceLibraryError('ANNOTATION_INVALID', 'Invalid annotation identity.')
        annotation = {key: label(annotation.get(key), key, 1000 if key == 'source_url' else 240) for key in fields}
        if not annotation['name']:
            raise ReferenceLibraryError('ANNOTATION_NAME_REQUIRED', 'Name the annotation set separately from the assembly.')
        if annotation['source_url']:
            parts = urllib.parse.urlsplit(annotation['source_url'])
            if parts.scheme != 'https' or not parts.hostname or parts.username or parts.password:
                raise ReferenceLibraryError('ANNOTATION_URL_INVALID', 'Annotation source links must use HTTPS.')
        if preset and annotation['id'] not in ('', 'custom'):
            known = next((a for a in preset.get('annotations', []) if a['id'] == annotation['id']), None)
            if known is None:
                raise ReferenceLibraryError('ANNOTATION_BUILD_MISMATCH', 'This annotation preset is not assigned to the selected coordinate build.')
            annotation = {key: str(known.get(key) or '') for key in fields}
        coordinate_ids = {out['assembly_label'], out['assembly_accession']} - {''}
        if annotation['assembly_id'] and annotation['assembly_id'] not in coordinate_ids:
            raise ReferenceLibraryError('ANNOTATION_BUILD_MISMATCH', 'Annotation and variant coordinates must use the same declared build. No conversion was performed.')
        annotation['assembly_id'] = out['assembly_accession'] or out['assembly_label']
    items = value.get('files', [])
    if not isinstance(items, list) or len(items) > 3:
        raise ReferenceLibraryError('REFERENCE_FILES_INVALID', 'Attach at most one genome and one annotation, or one NCBI package.')
    root = Path(uploads_root).resolve()
    files, roles = [], set()
    suffixes = {'fasta': ('.fa', '.fasta', '.fna'), 'gff3': ('.gff', '.gff3'), 'gtf': ('.gtf',), 'ncbi_reference': ('.zip',)}
    for item in items:
        if not isinstance(item, dict) or set(item) - {'upload_id', 'role', 'kind', 'name', 'size', 'sha256', 'assembly_id'}:
            raise ReferenceLibraryError('REFERENCE_FILES_INVALID', 'Invalid reference upload record.')
        if not isinstance(item.get('upload_id'), str):
            raise ReferenceLibraryError('REFERENCE_FILES_INVALID', 'Select a stored reference upload.')
        role, key = item.get('role'), safe_key(item.get('upload_id'))
        if not isinstance(role, str) or role not in suffixes or role in roles:
            raise ReferenceLibraryError('REFERENCE_FILES_INVALID', 'Reference file roles must be unique and supported.')
        roles.add(role)
        folder = root / key
        metadata = folder / 'meta.json'
        if folder.is_symlink() or metadata.is_symlink() or folder.resolve().parent != root or not metadata.is_file():
            raise ReferenceLibraryError('REFERENCE_UPLOAD_UNAVAILABLE', 'Reference upload no longer exists. Upload it again.')
        try:
            meta = json.loads(metadata.read_text(encoding='utf8'))
        except (OSError, ValueError) as exc:
            raise ReferenceLibraryError('REFERENCE_UPLOAD_INVALID', 'Reference upload metadata is unreadable. Upload the file again.') from exc
        if not isinstance(meta, dict):
            raise ReferenceLibraryError('REFERENCE_UPLOAD_INVALID', 'Reference upload metadata is invalid. Upload the file again.')
        name = meta.get('name')
        if not isinstance(name, str) or not name or '/' in name or '\\' in name or Path(name).name != name:
            raise ReferenceLibraryError('REFERENCE_UPLOAD_INVALID', 'Invalid stored reference filename.')
        path = folder / name
        lower = name.lower().removesuffix('.gz') if role != 'ncbi_reference' else name.lower()
        if not lower.endswith(suffixes[role]) or meta.get('status') != 'complete' or path.is_symlink() or path.resolve().parent != folder.resolve() or not path.is_file():
            raise ReferenceLibraryError('REFERENCE_UPLOAD_INVALID', 'Upload a complete FASTA, GFF3, GTF or NCBI ZIP matching its selected role.')
        if path.stat().st_size != meta.get('size') or sha256(path) != meta.get('sha256'):
            raise ReferenceLibraryError('REFERENCE_UPLOAD_CHANGED', 'The reference file differs from its saved checksum. Upload it again.')
        if role == 'ncbi_reference':
            from ncbi_reference import inspect_ncbi_package
            package = inspect_ncbi_package(path)
            if not out['assembly_accession'] or out['assembly_accession'] not in {row['accession'] for row in package['assemblies']}:
                raise ReferenceLibraryError('PACKAGE_ACCESSION_MISMATCH', 'Select the exact assembly accession contained in this NCBI package.')
            if package.get('dehydrated'):
                raise ReferenceLibraryError('DEHYDRATED_PACKAGE', 'Upload a hydrated NCBI package containing the actual reference files.')
        files.append({'upload_id': key, 'role': role, 'kind': role, 'name': name,
                      'size': meta['size'], 'sha256': meta['sha256'],
                      'assembly_id': out['assembly_accession'] or out['assembly_label']})
    if {'gff3', 'gtf'}.issubset(roles) or 'ncbi_reference' in roles and len(roles) > 1:
        raise ReferenceLibraryError('REFERENCE_FILES_CONFLICT', 'Use one annotation file or one NCBI package, without overlapping reference sources.')
    if roles.intersection({'gff3', 'gtf'}) and annotation is None:
        raise ReferenceLibraryError('ANNOTATION_NAME_REQUIRED', 'Name the uploaded annotation and its release before continuing.')
    out.update(annotation=annotation, files=files,
               metadata_validation='local_preset_identity' if preset else 'user_declared_identity',
               coordinate_validation='Recorded identity only; sequence/header compatibility is checked when annotation is imported.')
    return out


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def allowed_url(url):
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != 'https' or parts.hostname not in ALLOWED_HOSTS or parts.username or parts.password or parts.port not in (None, 443):
        raise ReferenceLibraryError('UNEXPECTED_DOWNLOAD_HOST', 'The download left the configured NCBI hosts. Use the official assembly page to inspect the source.')
    return url


class NCBIRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        allowed_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class NCBIClient:
    def __init__(self, opener=None, request_interval=0.4):
        self.opener = opener or urllib.request.build_opener(NCBIRedirect())
        self.request_interval = request_interval
        self.lock = threading.Lock()
        self.last_request = 0.0

    def _open(self, url, timeout=40, headers=None):
        allowed_url(url)
        with self.lock:
            pause = self.request_interval - (time.monotonic() - self.last_request)
            if pause > 0:
                time.sleep(pause)
            self.last_request = time.monotonic()
        request_headers = {'User-Agent': 'ORYVIA-reference-library/1.0', 'Accept': 'application/json, application/zip', 'Accept-Encoding': 'identity'}
        request_headers.update(headers or {})
        req = urllib.request.Request(url, headers=request_headers)
        try:
            response = self.opener.open(req, timeout=timeout)
            allowed_url(response.geturl())
            return response
        except urllib.error.HTTPError as exc:
            code = 'NCBI_RATE_LIMIT' if exc.code == 429 else 'NCBI_HTTP_ERROR'
            raise ReferenceLibraryError(code, 'NCBI returned HTTP ' + str(exc.code) + '. The requested reference version was not changed.') from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ReferenceLibraryError('NCBI_CONNECTION_FAILED', 'NCBI could not be reached. Retry or import an official ZIP downloaded separately.') from exc

    def json(self, url):
        with self._open(url) as response:
            content = response.read(16 * 1024**2 + 1)
        if len(content) > 16 * 1024**2:
            raise ReferenceLibraryError('METADATA_LIMIT', 'NCBI metadata exceeded the local response-size limit.')
        try:
            result = json.loads(content)
        except (ValueError, UnicodeError) as exc:
            raise ReferenceLibraryError('INVALID_METADATA', 'NCBI did not return valid JSON metadata.') from exc
        if not isinstance(result, dict):
            raise ReferenceLibraryError('INVALID_METADATA', 'NCBI metadata must be an object.')
        return result

    def download(self, url, target, progress, cancel, max_bytes=MAX_DOWNLOAD_BYTES):
        with self._open(url, timeout=90) as response:
            value = response.headers.get('Content-Length')
            total = int(value) if value and value.isdigit() else None
            if total and total > max_bytes:
                raise ReferenceLibraryError('DOWNLOAD_LIMIT', 'This package exceeds the 2 GiB local download limit. Use the official link and import a separately downloaded package.')
            received = 0
            with Path(target).open('xb') as stream:
                while True:
                    if cancel.is_set():
                        raise ReferenceLibraryError('CANCELLED', 'Download cancelled.')
                    block = response.read(1024**2)
                    if not block:
                        break
                    received += len(block)
                    if received > max_bytes:
                        raise ReferenceLibraryError('DOWNLOAD_LIMIT', 'This package exceeds the 2 GiB local download limit.')
                    stream.write(block)
                    progress(received, total)
            if total is not None and received != total:
                raise ReferenceLibraryError('INCOMPLETE_DOWNLOAD', 'The received package size differs from the HTTP response length.')
        return received

    def _small(self, url, limit=32*1024**2):
        with self._open(url, timeout=60) as response:
            raw = response.read(limit+1)
            encoding = response.headers.get('Content-Encoding', '').lower()
        if len(raw) > limit:
            raise ReferenceLibraryError('METADATA_LIMIT', 'NCBI transport metadata exceeded its size limit.')
        if encoding == 'gzip':
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as decoded:
                raw = decoded.read(limit+1)
            if len(raw) > limit:
                raise ReferenceLibraryError('METADATA_LIMIT', 'Decoded NCBI metadata exceeded its size limit.')
        return raw

    def _range_file(self, url, target, expected_md5, progress, cancel, max_bytes=MAX_DOWNLOAD_BYTES, chunk_bytes=16*1024**2):
        """Download a stable official file in verified byte ranges.

        Bytes from a failed range are discarded. Content-Range, total length,
        Last-Modified (when supplied), and final official MD5 must agree.
        This method is never used to splice dynamically generated ZIP responses.
        """
        offset, total, modified = 0, None, None
        digest = hashlib.md5()
        ranges = []
        with Path(target).open('xb') as out:
            while total is None or offset < total:
                if cancel.is_set():
                    raise ReferenceLibraryError('CANCELLED', 'Reference download cancelled.')
                end = offset+chunk_bytes-1 if total is None else min(total-1, offset+chunk_bytes-1)
                headers = {'Range': 'bytes='+str(offset)+'-'+str(end)}
                if modified:
                    headers['If-Range'] = modified
                data = None
                for attempt in range(3):
                    try:
                        with self._open(url, timeout=90, headers=headers) as response:
                            if getattr(response, 'status', None) != 206:
                                raise ReferenceLibraryError('RANGE_NOT_SUPPORTED', 'The official file did not return a partial-content response; no ranges were joined.')
                            matched = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range', ''))
                            if not matched:
                                raise ReferenceLibraryError('CONTENT_RANGE_INVALID', 'NCBI returned an invalid Content-Range.')
                            start, stop, length = map(int, matched.groups())
                            if start != offset or length <= 0 or stop != min(end, length-1) or total is not None and length != total:
                                raise ReferenceLibraryError('CONTENT_RANGE_CHANGED', 'NCBI file ranges or total size changed; no inconsistent data were joined.')
                            if length > max_bytes:
                                raise ReferenceLibraryError('DOWNLOAD_LIMIT', 'The official reference file exceeds the local download limit.')
                            stamp = response.headers.get('Last-Modified')
                            if modified and stamp != modified:
                                raise ReferenceLibraryError('REMOTE_FILE_CHANGED', 'The official file changed during range retrieval.')
                            block = response.read(stop-start+2)
                            if len(block) != stop-start+1:
                                raise http.client.IncompleteRead(block)
                            total = length
                            modified = stamp or modified
                            data = block
                        break
                    except (http.client.IncompleteRead, urllib.error.URLError, TimeoutError, OSError):
                        if attempt == 2:
                            raise
                        if cancel.wait(.5*(attempt+1)):
                            raise ReferenceLibraryError('CANCELLED', 'Reference download cancelled.')
                if data is None:
                    raise ReferenceLibraryError('INCOMPLETE_DOWNLOAD', 'A verified file range could not be downloaded.')
                out.write(data); digest.update(data)
                ranges.append({'start': offset, 'end': offset+len(data)-1, 'bytes': len(data), 'attempts': attempt+1})
                offset += len(data); progress(offset, total)
        actual = digest.hexdigest()
        if actual.lower() != expected_md5.lower():
            raise ReferenceLibraryError('OFFICIAL_MD5_MISMATCH', 'Downloaded official file does not match NCBI md5checksums.txt.')
        return {'url': url, 'bytes': offset, 'md5': actual, 'official_md5': expected_md5,
                'last_modified': modified, 'range_count': len(ranges), 'ranges': ranges,
                'content_range_validated': True, 'official_md5_validated': True}

    def download_reference(self, url, target, progress, cancel, max_bytes=MAX_DOWNLOAD_BYTES):
        """Use official range hydration only for the exact genome-only group.

        Analysis/annotation groups retain the ordinary Datasets ZIP transport.
        """
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        types = query.get('include_annotation_type', [])
        if set(types) != set(GROUPS['genome']) or len(types) != 2:
            received = self.download(url, target, progress, cancel, max_bytes)
            return {'strategy': 'official_datasets_zip', 'received_bytes': received, 'source_url': url}
        match = re.fullmatch(r'/datasets/v2/genome/accession/(GC[AF]_\d+\.\d+)/download', urllib.parse.urlsplit(url).path)
        if not match:
            raise ReferenceLibraryError('EXACT_GENOME_URL_REQUIRED', 'Genome hydration requires one exact assembly download URL.')
        selected = accession(match.group(1))
        dehydrated_url = url.replace('hydrated=FULLY_HYDRATED', 'hydrated=DATA_REPORT_ONLY')
        metadata = self._small(dehydrated_url)
        with tempfile.TemporaryDirectory(prefix='reference_transport_', dir=Path(target).parent) as temp:
            temp = Path(temp)
            seed = temp/'metadata.zip'; seed.write_bytes(metadata)
            from ncbi_reference import inspect_ncbi_package, _safe_member
            probe = inspect_ncbi_package(seed)
            if [row['accession'] for row in probe['assemblies']] != [selected] or not probe['dehydrated']:
                raise ReferenceLibraryError('PACKAGE_ACCESSION_MISMATCH', 'The official dehydrated package does not match the selected version.')
            with zipfile.ZipFile(seed) as archive:
                if archive.testzip() is not None:
                    raise ReferenceLibraryError('ZIP_CRC_MISMATCH', 'The official metadata ZIP failed CRC validation.')
                catalog = json.loads(archive.read(probe['catalog_member']))
                row = next((x for x in catalog.get('assemblies', []) if x.get('accession') == selected), {})
                entries = row.get('files', [])
                fasta_rows = [x for x in entries if x.get('fileType') == 'GENOMIC_NUCLEOTIDE_FASTA']
                seq_rows = [x for x in entries if x.get('fileType') == 'SEQUENCE_REPORT']
                if len(fasta_rows) != 1 or len(seq_rows) != 1 or len(entries) != 2:
                    raise ReferenceLibraryError('HYDRATION_LAYOUT_UNSUPPORTED', 'This genome package does not have the supported single-FASTA and sequence-report layout.')
                fasta = fasta_rows[0]
                member = 'ncbi_dataset/data/' + _safe_member(fasta['filePath'])
                expected_bytes = int(fasta.get('uncompressedLengthBytes', 0))
                if expected_bytes <= 0 or expected_bytes > 10*1024**3 or not member.startswith('ncbi_dataset/data/'+selected+'/'):
                    raise ReferenceLibraryError('HYDRATION_SIZE_REQUIRED', 'NCBI did not supply a usable exact FASTA length for this version.')
                filename = member.rsplit('/', 1)[-1]
                if not filename.startswith(selected+'_') or not filename.endswith('_genomic.fna'):
                    raise ReferenceLibraryError('HYDRATION_LAYOUT_UNSUPPORTED', 'The selected FASTA cannot be mapped unambiguously to an official assembly file.')
                assembly_dir = filename[:-len('_genomic.fna')]
                prefix, digits = selected.split('_', 1)
                number = digits.split('.', 1)[0]
                if len(number) != 9:
                    raise ReferenceLibraryError('HYDRATION_LAYOUT_UNSUPPORTED', 'This accession does not use the supported NCBI FTP directory layout.')
                ftp = 'https://ftp.ncbi.nlm.nih.gov/genomes/all/'+prefix+'/'+('/'.join(number[i:i+3] for i in range(0,9,3)))+'/'+urllib.parse.quote(assembly_dir, safe='')+'/'
                compressed_name = filename+'.gz'
                checksum_url = ftp+'md5checksums.txt'
                checksum_text = self._small(checksum_url).decode('utf8')
                official = [line.split()[0] for line in checksum_text.splitlines() if len(line.split()) == 2 and line.split()[1] == './'+compressed_name]
                sums = {}
                for line in archive.read('md5sum.txt').decode('utf8').splitlines():
                    parts = line.split()
                    if len(parts) == 2:
                        sums[parts[1].lstrip('*')] = parts[0]
                raw_md5 = sums.get(member)
                if len(official) != 1 or not re.fullmatch(r'[a-fA-F0-9]{32}', official[0]) or not raw_md5 or not re.fullmatch(r'[a-fA-F0-9]{32}', raw_md5):
                    raise ReferenceLibraryError('OFFICIAL_CHECKSUM_REQUIRED', 'Both compressed and uncompressed official FASTA checksums are required for hydration.')
                for name in archive.namelist():
                    if name in sums and not name.endswith('/'):
                        if hashlib.md5(archive.read(name)).hexdigest() != sums[name].lower():
                            raise ReferenceLibraryError('OFFICIAL_MD5_MISMATCH', 'An official metadata member failed its supplied checksum.')
                compressed = temp/'genome.fna.gz'
                transfer = self._range_file(ftp+urllib.parse.quote(compressed_name, safe=''), compressed, official[0], progress, cancel, max_bytes)
                raw = temp/'genome.fna'
                digest, count = hashlib.md5(), 0
                with gzip.open(compressed, 'rb') as source, raw.open('xb') as out:
                    while True:
                        if cancel.is_set():
                            raise ReferenceLibraryError('CANCELLED', 'Reference download cancelled.')
                        block = source.read(1024**2)
                        if not block: break
                        count += len(block)
                        if count > expected_bytes:
                            raise ReferenceLibraryError('OFFICIAL_LENGTH_MISMATCH', 'The decompressed FASTA exceeds the official length.')
                        digest.update(block); out.write(block)
                if count != expected_bytes or digest.hexdigest() != raw_md5.lower():
                    raise ReferenceLibraryError('OFFICIAL_MD5_MISMATCH', 'The decompressed FASTA differs from the official package length or MD5.')
                fetch_lines = archive.read('ncbi_dataset/fetch.txt').decode('utf8').splitlines()
                seq_member = 'ncbi_dataset/data/'+_safe_member(seq_rows[0]['filePath'])
                wanted = seq_member[len('ncbi_dataset/'):]
                fetch = [line.split('\t') for line in fetch_lines if line.strip()]
                urls = [line[0] for line in fetch if len(line) == 3 and line[1] == '0' and line[2] == wanted]
                if len(urls) != 1 or not urls[0].startswith('https://api.ncbi.nlm.nih.gov/datasets/fetch_h/'):
                    raise ReferenceLibraryError('SEQUENCE_REPORT_SOURCE_REQUIRED', 'The official package did not provide one matching sequence-report URL.')
                sequence_bytes = self._small(urls[0])
                sequence_file = temp/'sequence_report.jsonl'; sequence_file.write_bytes(sequence_bytes)
                from ncbi_reference import parse_sequence_report
                parse_sequence_report(sequence_file, selected)
                if seq_member in sums and hashlib.md5(sequence_bytes).hexdigest() != sums[seq_member].lower():
                    raise ReferenceLibraryError('OFFICIAL_MD5_MISMATCH', 'The sequence report does not match its supplied checksum.')
                transport = {'strategy': 'reconstructed_from_official_files', 'assembly_accession': selected,
                             'scope': 'genome file group only; no annotation-group or analysis-group recovery is implemented',
                             'dehydrated_url': dehydrated_url, 'dehydrated_sha256': hashlib.sha256(metadata).hexdigest(),
                             'official_checksum_url': checksum_url, 'ftp_transfer': transfer,
                             'fasta_member': member, 'uncompressed_bytes': count, 'official_uncompressed_bytes': expected_bytes,
                             'uncompressed_md5': digest.hexdigest(), 'official_uncompressed_md5': raw_md5,
                             'sequence_report_url': urls[0], 'sequence_report_sha256': hashlib.sha256(sequence_bytes).hexdigest(),
                             'retrieved_at': now(), 'zip_note': 'Locally reconstructed ZIP; reference files match the exact official metadata and checksums.'}
                with zipfile.ZipFile(target, 'x', zipfile.ZIP_DEFLATED, compresslevel=5) as out:
                    for name in archive.namelist():
                        if name != 'ncbi_dataset/fetch.txt':
                            out.writestr(name, archive.read(name))
                    out.write(raw, member); out.writestr(seq_member, sequence_bytes)
                    out.writestr('ORYVIA_TRANSPORT_RECEIPT.json', json.dumps(transport, indent=2))
                if Path(target).stat().st_size > max_bytes:
                    raise ReferenceLibraryError('DOWNLOAD_LIMIT', 'The reconstructed package exceeds the local download limit.')
                with zipfile.ZipFile(target) as complete:
                    if complete.testzip() is not None:
                        raise ReferenceLibraryError('ZIP_CRC_MISMATCH', 'The reconstructed reference ZIP failed CRC validation.')
                transport['reconstructed_zip_crc_validated'] = True
                transport['received_bytes'] = transfer['bytes']+len(metadata)+len(sequence_bytes)+len(checksum_text.encode())
                return transport


def _url(endpoint, params=None):
    return API + endpoint + ('?' + urllib.parse.urlencode(params, doseq=True) if params else '')


def download_url(acc, group='analysis'):
    acc = accession(acc)
    if group not in GROUPS:
        raise ReferenceLibraryError('FILE_GROUP_REQUIRED', 'Choose genome, annotation or the complete analysis file group.')
    return _url('/genome/accession/' + acc + '/download', {'include_annotation_type': GROUPS[group], 'hydrated': 'FULLY_HYDRATED'})


def _record(row):
    acc = accession(row.get('accession'))
    organism = row.get('organism') or {}
    info, annotation, stats = row.get('assembly_info') or {}, row.get('annotation_info') or {}, row.get('assembly_stats') or {}
    infra = organism.get('infraspecific_names') or (info.get('biosample') or {})
    return {'accession': acc, 'current_accession': row.get('current_accession'), 'paired_accession': row.get('paired_accession') or (info.get('paired_assembly') or {}).get('accession'),
            'organism': organism.get('organism_name'), 'tax_id': organism.get('tax_id'),
            'cultivar': infra.get('cultivar'), 'isolate': infra.get('isolate'), 'assembly_name': info.get('assembly_name'),
            'assembly_level': info.get('assembly_level'), 'assembly_status': info.get('assembly_status'),
            'release_date': info.get('release_date'), 'source_database': row.get('source_database'),
            'annotation_available': bool(annotation), 'annotation_name': annotation.get('name'),
            'annotation_date': annotation.get('release_date'), 'annotation_provider': annotation.get('provider'),
            'annotation_report_url': annotation.get('report_url'), 'annotation_release': annotation.get('release_version'),
            'sequence_length_bp': stats.get('total_sequence_length'), 'chromosome_count': stats.get('total_number_of_chromosomes'),
            'submitter': info.get('submitter'), 'notes': info.get('genome_notes') or [], 'suppression_reason': info.get('suppression_reason'),
            'paired_assembly_differences': (info.get('paired_assembly') or {}).get('differences'),
            'assembly_url': 'https://www.ncbi.nlm.nih.gov/datasets/genome/' + acc + '/',
            'metadata_scope': 'NCBI metadata for this exact accession; download availability is checked separately.'}


class ReferenceLibrary:
    def __init__(self, library_root, uploads_root, executor=None, client=None):
        self.root, self.uploads = Path(library_root).resolve(), Path(uploads_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.uploads.mkdir(parents=True, exist_ok=True)
        self.executor = executor or ThreadPoolExecutor(max_workers=2, thread_name_prefix='oryvia_reference')
        self.client = client or NCBIClient()
        self.lock = threading.RLock()
        self.cancel_events = {}
        self.cache = {}
        # A previous process cannot continue its network jobs after restart.
        for path in self.root.glob('*/status.json'):
            try:
                state = json.loads(path.read_text(encoding='utf8'))
                if state.get('status') in ('queued', 'running', 'validating'):
                    state.update(status='interrupted', error_code='INTERRUPTED', error='The previous process stopped before the package completed.', updated_at=now())
                    self._save(path, state)
            except (OSError, ValueError):
                continue

    def _save(self, path, value):
        with self.lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
            tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
            tmp.replace(path)

    def _json(self, url):
        with self.lock:
            cached = self.cache.get(url)
            if cached and time.monotonic()-cached[0] < 300:
                return cached[1], cached[2]
        value = self.client.json(url)
        timestamp = now()
        with self.lock:
            self.cache[url] = (time.monotonic(), value, timestamp)
        return value, timestamp

    def catalog(self, payload=None):
        payload = payload or {}
        if not isinstance(payload, dict):
            raise ReferenceLibraryError('QUERY_INVALID', 'Search settings must be an object.')
        query, taxon = str(payload.get('query') or '').strip(), str(payload.get('taxon') or 'Oryza').strip() or 'Oryza'
        page = payload.get('page_size', 12)
        if isinstance(page, bool) or not str(page).isdigit() or not 1 <= int(page) <= 50:
            raise ReferenceLibraryError('PAGE_SIZE', 'Page size must be an integer from 1 to 50.')
        token = str(payload.get('page_token') or '')
        versions = payload.get('assembly_version', 'all')
        if versions not in ('all', 'current'):
            raise ReferenceLibraryError('ASSEMBLY_VERSION_FILTER', 'Choose current assemblies or all assembly versions.')
        if len(taxon) > 150 or len(query) > 200 or len(token) > 6000 or any(ord(c) < 32 for c in taxon+query+token):
            raise ReferenceLibraryError('QUERY_INVALID', 'Search text or page token is invalid.')
        if query.startswith(('GCA_', 'GCF_')):
            acc = accession(query)
            # The API defaults to current versions, silently omitting a precise
            # older accession unless ALL_ASSEMBLIES is requested explicitly.
            url = _url('/genome/accession/' + acc + '/dataset_report', {'filters.assembly_version': 'all_assemblies'})
        else:
            params = {'page_size': int(page), 'filters.assembly_version': 'all_assemblies' if versions == 'all' else 'current'}
            if query:
                params['filters.search_text'] = query
            if token:
                params['page_token'] = token
            if payload.get('annotated_only') is True:
                params['filters.has_annotation'] = 'true'
            source = payload.get('source', 'all')
            if source not in ('all', 'refseq', 'genbank'):
                raise ReferenceLibraryError('SOURCE_INVALID', 'Choose RefSeq, GenBank or both.')
            if source != 'all':
                params['filters.assembly_source'] = source
            url = _url('/genome/taxon/' + urllib.parse.quote(taxon, safe='') + '/dataset_report', params)
        data, timestamp = self._json(url)
        records = [_record(row) for row in data.get('reports', [])]
        if query.startswith(('GCA_', 'GCF_')) and any(row['accession'] != query for row in records):
            raise ReferenceLibraryError('ACCESSION_CHANGED', 'NCBI returned a different assembly accession. No replacement was selected.')
        return {'schema': 'oryvia.reference_catalog.v1', 'records': records, 'total_count': data.get('total_count', len(records)),
                'next_page_token': data.get('next_page_token'), 'retrieved_at': timestamp, 'source_url': url,
                'query': {'taxon': taxon, 'query': query, 'source': payload.get('source', 'all'), 'assembly_version': versions, 'annotated_only': payload.get('annotated_only') is True},
                'scope': 'Live NCBI results, one page at a time; both cultivated and wild Oryza can be searched. Not a static exhaustive list.',
                'references': REFERENCES}

    def preview(self, payload):
        acc, group = accession(payload.get('accession')), payload.get('file_group', 'analysis')
        url = download_url(acc, group)
        record = self.catalog({'query': acc})['records']
        if len(record) != 1:
            raise ReferenceLibraryError('ACCESSION_NOT_FOUND', 'The exact assembly version was not returned by NCBI.')
        summary_url = _url('/genome/accession/' + acc + '/download_summary', {'include_annotation_type': GROUPS[group]})
        summary, timestamp = self._json(summary_url)
        available = summary.get('available_files') or {}
        files = [{'type': typ, 'file_count': int((available.get(FILE_KEYS[typ]) or {}).get('file_count', 0)),
                  'size_mb': (available.get(FILE_KEYS[typ]) or {}).get('size_mb')} for typ in GROUPS[group]]
        missing = [row['type'] for row in files if not row['file_count']]
        estimate = (summary.get('hydrated') or {}).get('estimated_file_size_mb')
        return {'schema': 'oryvia.reference_preview.v1', 'record': record[0], 'accession': acc, 'file_group': group,
                'files': files, 'missing_files': missing, 'downloadable': not missing and summary.get('record_count') == 1,
                'estimated_size_mb': estimate, 'estimate_scope': 'NCBI estimated compressed package size; final received bytes are recorded.',
                'download_url': url, 'summary_url': summary_url, 'retrieved_at': timestamp,
                'local_download_limit_bytes': MAX_DOWNLOAD_BYTES, 'workspace_importable': not missing and 'GENOME_GFF' in GROUPS[group],
                'resource_updated_on': summary.get('resource_updated_on'), 'references': REFERENCES}

    def _folder(self, key):
        path = self.root / safe_key(key)
        if path.parent != self.root:
            raise ReferenceLibraryError('INVALID_ID', 'Invalid reference path.')
        return path

    def job_status(self, key):
        path = self._folder(key) / 'status.json'
        with self.lock:
            if not path.is_file():
                raise ReferenceLibraryError('RECORD_NOT_FOUND', 'Reference record not found.')
            return json.loads(path.read_text(encoding='utf8'))

    def _new_job(self, operation, payload):
        key = uuid.uuid4().hex
        dest = self._folder(key)
        dest.mkdir()
        state = {'id': key, 'status': 'queued', 'operation': operation, 'created_at': now(), 'updated_at': now(),
                 'received_bytes': 0, 'status_url': '/api/reference-library/jobs/' + key,
                 'accession': payload.get('accession'), 'file_group': payload.get('file_group', 'uploaded')}
        self._save(dest/'request.json', payload)
        self._save(dest/'status.json', state)
        event = threading.Event()
        self.cancel_events[key] = event

        def update(**values):
            with self.lock:
                current = self.job_status(key)
                current.update(values, updated_at=now())
                self._save(dest/'status.json', current)

        def work():
            partial = dest/'package.zip.part'
            try:
                update(status='running')
                if operation == 'download':
                    checked = self.preview(payload)
                    self._save(dest/'official_preview.json', checked)
                    if not checked['downloadable']:
                        raise ReferenceLibraryError('REQUESTED_FILES_UNAVAILABLE', 'The selected assembly does not provide every file in this group. Choose an available group or import separate annotation.')
                    if checked.get('estimated_size_mb') and float(checked['estimated_size_mb'])*1024**2 > MAX_DOWNLOAD_BYTES:
                        raise ReferenceLibraryError('DOWNLOAD_LIMIT', 'The NCBI estimate exceeds the 2 GiB local download limit. Use the official link.')
                    if event.is_set():
                        raise ReferenceLibraryError('CANCELLED', 'Reference download cancelled.')
                    last_update = [0.0]
                    def progress(received, total):
                        if time.monotonic()-last_update[0] > .4 or received == total:
                            update(received_bytes=received, total_bytes=total)
                            last_update[0] = time.monotonic()
                    transfer_fn = getattr(self.client, 'download_reference', self.client.download)
                    transport = transfer_fn(checked['download_url'], partial, progress, event)
                    if isinstance(transport, dict):
                        self._save(dest/'transport_receipt.json', transport)
                    original_upload = None
                else:
                    origin = self.uploads / safe_key(payload['upload_id'])
                    meta = json.loads((origin/'meta.json').read_text(encoding='utf8'))
                    name = str(meta.get('name', ''))
                    if meta.get('status') != 'complete' or Path(name).name != name or not name or '\\' in name or '/' in name:
                        raise ReferenceLibraryError('UPLOAD_INCOMPLETE', 'Upload the complete reference ZIP first.')
                    source = origin/name
                    if sha256(source) != meta.get('sha256'):
                        raise ReferenceLibraryError('UPLOAD_CHANGED', 'The uploaded file differs from its saved checksum.')
                    shutil.copyfile(source, partial)
                    original_upload = {'upload_id': payload['upload_id'], 'name': name, 'size': source.stat().st_size, 'sha256': meta['sha256']}
                if event.is_set():
                    raise ReferenceLibraryError('CANCELLED', 'Reference import cancelled.')
                update(status='validating', received_bytes=partial.stat().st_size)
                from ncbi_reference import inspect_ncbi_package
                package = inspect_ncbi_package(partial)
                choices = [r['accession'] for r in package['assemblies']]
                selected = payload.get('accession') or (choices[0] if len(choices) == 1 else None)
                if selected is None:
                    raise ReferenceLibraryError('ASSEMBLY_SELECTION_REQUIRED', 'The uploaded package contains several assemblies. Enter one exact assembly accession.')
                if selected not in choices or operation == 'download' and choices != [selected]:
                    raise ReferenceLibraryError('PACKAGE_ACCESSION_MISMATCH', 'The package does not match the selected assembly version.')
                record = next(r for r in package['assemblies'] if r['accession'] == selected)
                if package.get('dehydrated'):
                    raise ReferenceLibraryError('DEHYDRATED_PACKAGE', 'The ZIP contains download instructions rather than complete reference files. Download the full package first.')
                if operation == 'download':
                    actual = {'GENOME_FASTA': record['fasta_files'], 'GENOME_GFF': record['annotation_files'], 'SEQUENCE_REPORT': record['sequence_report_files']}
                    if any(not actual[key] for key in GROUPS[payload['file_group']]):
                        raise ReferenceLibraryError('PACKAGE_FILES_MISSING', 'The received package is missing a requested reference file.')
                final = dest/(selected + '_reference.zip')
                if event.is_set():
                    raise ReferenceLibraryError('CANCELLED', 'Reference import cancelled.')
                partial.replace(final)
                checksum, size = sha256(final), final.stat().st_size
                if original_upload:
                    if checksum != original_upload['sha256']:
                        raise ReferenceLibraryError('UPLOAD_CHANGED', 'The uploaded package changed during import.')
                    upload = original_upload
                else:
                    upload_id = 'ref_' + key
                    upload_dir = self.uploads/upload_id
                    upload_dir.mkdir()
                    shutil.copyfile(final, upload_dir/final.name)
                    meta = {'name': final.name, 'size': size, 'received': size, 'status': 'complete', 'sha256': checksum,
                            'reference_library_id': key, 'assembly_id': selected}
                    self._save(upload_dir/'meta.json', meta)
                    upload = {'upload_id': upload_id, 'name': final.name, 'size': size, 'sha256': checksum}
                upload.update(role='ncbi_reference', kind='ncbi_reference', assembly_id=selected)
                result = {'schema': 'oryvia.local_reference.v1', 'id': key, 'accession': selected, 'file_group': payload.get('file_group', 'uploaded'),
                          'origin': 'NCBI Datasets API' if operation == 'download' else 'user_upload',
                          'official_metadata': checked['record'] if operation == 'download' else None,
                          'source_url': checked['download_url'] if operation == 'download' else None,
                          'package_sha256': checksum, 'package_bytes': size, 'package_name': final.name,
                          'assembly': record, 'upload': upload, 'workspace_importable': bool(record['annotation_files']),
                          'validation': 'ZIP structure and exact selected assembly checked; sequence-file checksums and coordinate audit run on analysis import.',
                          'reference_scope': 'Reference sequence and annotation; population genotypes and phenotypes are supplied separately.',
                          'created_at': state['created_at'], 'completed_at': now(), 'file_url': '/api/reference-library/file/' + key,
                          'references': REFERENCES}
                if operation == 'download' and isinstance(transport, dict):
                    result['transport'] = transport
                    if transport.get('strategy') == 'reconstructed_from_official_files':
                        result['origin'] = 'NCBI Datasets metadata + NCBI FTP; locally reconstructed ZIP'
                self._save(dest/'result.json', result)
                update(status='complete', accession=selected, result=result, received_bytes=size)
            except Exception as exc:
                code = getattr(exc, 'code', 'REFERENCE_IMPORT_FAILED')
                update(status='cancelled' if code == 'CANCELLED' else 'failed', error_code=code, error=str(exc))
                if partial.is_file():
                    partial.unlink()
            finally:
                self.cancel_events.pop(key, None)
        self.executor.submit(work)
        return state

    def start_download(self, payload):
        acc = accession(payload.get('accession'))
        group = payload.get('file_group', 'analysis')
        download_url(acc, group)
        return self._new_job('download', {'accession': acc, 'file_group': group})

    def import_uploaded(self, upload_id, accession=None):
        selected = globals()['accession'](accession) if accession else None
        return self._new_job('import', {'upload_id': safe_key(upload_id), 'accession': selected})

    def cancel(self, key):
        state = self.job_status(key)
        event = self.cancel_events.get(key)
        if event and state['status'] in ('queued', 'running', 'validating'):
            event.set()
        return self.job_status(key)

    def list_local(self):
        records = []
        jobs = []
        for path in self.root.glob('*/status.json'):
            try:
                item = self.job_status(path.parent.name)
                if item.get('status') != 'complete':
                    jobs.append({key: item[key] for key in ('id', 'status', 'operation', 'accession', 'file_group',
                                'received_bytes', 'total_bytes', 'created_at', 'updated_at', 'error_code', 'error') if key in item})
            except (ValueError, OSError):
                continue
        for path in self.root.glob('*/result.json'):
            try:
                row = json.loads(path.read_text(encoding='utf8'))
                if self.job_status(path.parent.name)['status'] == 'complete':
                    records.append(row)
            except (ValueError, OSError):
                continue
        return {'records': sorted(records, key=lambda row: row['completed_at'], reverse=True),
                'jobs': sorted(jobs, key=lambda row: row.get('created_at', ''), reverse=True)}

    def file_path(self, key):
        state = self.job_status(key)
        if state['status'] != 'complete':
            raise ReferenceLibraryError('PACKAGE_NOT_READY', 'This reference package is not complete.')
        dest = self._folder(key)
        name = state['result']['package_name']
        path = dest/name
        if path.parent != dest or not path.is_file():
            raise ReferenceLibraryError('PACKAGE_NOT_FOUND', 'Reference package not found.')
        return path

    def resolve_mapping_reference(self, reference_id, destination):
        """Materialize one selected assembly's DNA FASTA, without requiring GFF.

        The saved package hash and exact accession are checked again. The return
        value is a regular source record for the read-mapping input adapter.
        This operation never fetches or substitutes another reference version.
        """
        reference_id = safe_key(reference_id)
        state = self.job_status(reference_id)
        package_path = self.file_path(reference_id)
        saved = state['result']
        selected = accession(saved['accession'])
        if sha256(package_path) != saved['package_sha256']:
            raise ReferenceLibraryError('REFERENCE_PACKAGE_CHANGED', 'The local reference package differs from its recorded checksum.')
        from ncbi_reference import inspect_ncbi_package, MAX_MEMBER_BYTES
        inspection = inspect_ncbi_package(package_path)
        assembly = next((row for row in inspection['assemblies'] if row['accession'] == selected), None)
        if inspection.get('dehydrated') or not assembly or len(assembly['fasta_files']) != 1:
            raise ReferenceLibraryError('ONE_GENOME_FASTA_REQUIRED', 'The selected assembly must contain one complete genomic DNA FASTA.')
        member = assembly['fasta_files'][0]
        dest = Path(destination).resolve()
        dest.mkdir(parents=True, exist_ok=True)
        target = dest/(selected + '_reference.fna')
        receipt_path = dest/(selected + '_reference_source.json')
        if target.exists() or receipt_path.exists():
            raise ReferenceLibraryError('REFERENCE_TARGET_EXISTS', 'Reference output already exists; use a new mapping input directory.')
        partial = dest/(target.name + '.' + uuid.uuid4().hex + '.part')
        sequences, bases, written = 0, 0, 0
        ids, current_id, current_bases = set(), None, 0
        try:
            with zipfile.ZipFile(package_path) as archive:
                # inspect_ncbi_package has validated every member path and size.
                with archive.open(member) as archived:
                    stream = gzip.GzipFile(fileobj=archived) if member.lower().endswith('.gz') else archived
                    try:
                        with partial.open('xb') as output:
                            while True:
                                line = stream.readline(4*1024**2 + 1)
                                if not line:
                                    break
                                if len(line) > 4*1024**2:
                                    raise ReferenceLibraryError('FASTA_LINE_LIMIT', 'The reference FASTA exceeds the 4 MiB line-length import limit.')
                                written += len(line)
                                if written > MAX_MEMBER_BYTES:
                                    raise ReferenceLibraryError('FASTA_SIZE_LIMIT', 'The decompressed reference exceeds the 10 GiB FASTA import limit.')
                                value = line.strip()
                                if value.startswith(b'>'):
                                    if current_id is not None and current_bases == 0:
                                        raise ReferenceLibraryError('EMPTY_FASTA_SEQUENCE', 'The reference contains an empty sequence.')
                                    if len(value) > 65536 or len(value) < 2:
                                        raise ReferenceLibraryError('INVALID_FASTA_HEADER', 'The reference has an invalid FASTA header.')
                                    current_id = value[1:].split()[0]
                                    if current_id in ids:
                                        raise ReferenceLibraryError('DUPLICATE_FASTA_SEQUENCE', 'The reference contains duplicate sequence identifiers.')
                                    ids.add(current_id); sequences += 1; current_bases = 0
                                elif value:
                                    if current_id is None or not re.fullmatch(rb'[ACGTRYMKSWBDHVNacgtrymkswbdhvn]+', value):
                                        raise ReferenceLibraryError('DNA_FASTA_REQUIRED', 'The selected reference must be a DNA FASTA with IUPAC nucleotide symbols.')
                                    current_bases += len(value); bases += len(value)
                                output.write(line)
                        if not sequences or not bases or not current_bases:
                            raise ReferenceLibraryError('EMPTY_FASTA_SEQUENCE', 'The reference FASTA has no complete DNA sequences.')
                    finally:
                        if stream is not archived:
                            stream.close()
            partial.replace(target)
            source = {'name': target.name, 'path': str(target), 'kind': 'fasta', 'role': 'reference',
                      'size': target.stat().st_size, 'sha256': sha256(target), 'assembly_id': selected,
                      'reference_library_id': reference_id, 'reference_package_sha256': saved['package_sha256'],
                      'reference_package_name': saved['package_name'], 'fasta_member': member,
                      'sequence_count': sequences, 'total_bases': bases, 'source_url': saved.get('source_url'),
                      'origin': saved['origin'], 'extracted_at': now(),
                      'sequence_content': 'DNA IUPAC alphabet; source identifiers preserved; no coordinate transformation',
                      'source_receipt': str(receipt_path)}
            self._save(receipt_path, source)
            return source
        except Exception:
            if partial.exists():
                partial.unlink()
            raise

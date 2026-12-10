"""Data intake: recognise genotype and phenotype files and write one canonical form.

Accepted genotype inputs
    * numeric matrices in either orientation (samples x markers or markers x samples)
    * nucleotide calls: single-letter IUPAC (A, R, ...), two-letter (AG) or slash/pipe (A/G)
    * HapMap text (rs#, alleles, chrom, pos, ...; as written by TASSEL)
    * PLINK 1 binary (.bed + .bim + .fam), PLINK text (.ped + .map), PLINK additive (.raw)
    * VCF / VCF.gz (passed to the association engine unchanged; GT or DS)
    * GWAS summary statistics (GEMMA, PLINK 1.9/2, rMVP and generic tables) are recognised
      and their columns mapped, then routed to the summary-statistics page

Canonical output (consumed by the association engine)
    genotype.tsv    sample_id, marker_1, ...   allele dosage on [0, P]
    phenotype.tsv   sample_id, trait_1, ...    numeric, NA for missing
    covariates.tsv  optional user covariates and/or genotype principal components
    variant_map.tsv marker_id, chromosome, position[, ref, alt], effect_allele, other_allele.
                    Written whenever coordinates or the counted allele are known; coordinates
                    may be empty when only the counted allele is known.

Counted allele (the allele whose copies the dosage counts; beta is per copy of it)
    PLINK .bed      A1 (.bim column 5)            PLINK .raw   the allele in the column suffix
    VCF             ALT                           numeric      not stated by the file
    nucleotide calls, HapMap, PLINK .ped: the less frequent allele in this data set
                    (ties broken alphabetically)
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import re
import unicodedata
import zlib
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from . import CORE_VERSION
from .provenance import core_fingerprint
from .textio import detect_encoding, is_gzip, open_text
from .genotype_store import MAGIC as BED_MAGIC, BedStore, file_bytes

# Forms a spreadsheet writes over an ID: 1E+05, 1-Mar, 1-3, 1/3/2026 (a whole ID of this form only).
SPREADSHEET_ID = re.compile(r'[+-]?\d+(?:\.\d+)?[eE][+-]?\d+|\d{1,2}-[A-Za-z]{3,9}|\d{1,2}-\d{1,2}|\d{1,2}/\d{1,2}(?:/\d{2,4})?')

MISSING = {'', '.', 'na', 'nan', 'n/a', 'null', 'none', '-', '--', '?', './.', '.|.'}
NUCLEOTIDE_MISSING = {'n', 'nn', '0', '00', '-', '--', '0/0', 'n/n', '.', './.'}
IUPAC_HET = {'R': 'AG', 'Y': 'CT', 'S': 'CG', 'W': 'AT', 'K': 'GT', 'M': 'AC'}
BASES = set('ACGT')
SAMPLE_HEADINGS = ('sample_id', 'sample', 'sampleid', 'sample id', 'iid', '#iid', 'id', 'taxa',
                   'taxon', 'line', 'accession', 'genotype', 'name', 'individual', 'material',
                   '材料编号', '样本编号', '材料', '样本', '品种')
MARKER_HEADINGS = ('marker', 'marker_id', 'markerid', 'snp', 'snp_id', 'snpid', 'rs', 'rs#',
                   'variant', 'variant_id', 'locus', 'id', 'name')
MAP_HEADINGS = {'chr', 'chrom', 'chromosome', 'pos', 'position', 'bp', 'cm', 'alleles', 'allele',
                'ref', 'alt', 'strand', 'assembly#', 'center', 'protlsid', 'assaylsid',
                'panellsid', 'qccode', 'a1', 'a2'}
PLINK_SAMPLE_COLUMNS = {'fid', 'iid', 'pat', 'mat', 'sex', 'phenotype'}
SAMPLE_LIMIT_ROWS = 400          # rows read when describing a file
ENCODING_CELLS = 400_000         # cells inspected when classifying values
SAMPLE_COLUMNS = 400             # cells kept per row when a file is only recognised (wide tables)
TRANSPOSE_CHUNK = 2048           # markers held in memory while transposing
SEEK_SAMPLING_BYTES = 256 * 1024 ** 2   # larger plain or BGZF files are sampled at byte offsets
COUNTED_ALLELE_RULES = {
    'plink_bed': 'A1 allele of the .bim file (column 5)',
    'plink_raw': 'allele named in the .raw column suffix (<marker>_<allele>)',
    'vcf': 'ALT allele',
    'nucleotide': 'less frequent allele in this data set (ties broken alphabetically)',
    'numeric': 'not stated by the file; beta is per unit of the supplied numeric coding',
}
MAX_GENOTYPE_LEVELS = 13         # allele counts 0..12: the largest ploidy offered for polyploid_count
EXPRESSION_NAME = re.compile(r'expr|fpkm|tpm|rpkm|(^|[^a-z])cpm([^a-z]|$)|rna-?seq|rna_seq|transcript')
FEATURE_HEADINGS = ('gene', 'gene_id', 'geneid', 'gene_name', 'feature', 'feature_id', 'transcript', 'transcript_id',
                    'probe', 'probe_id', 'protein', 'protein_id', 'metabolite')
MAP_MARKER = ('marker_id', 'marker', 'snp', 'snp_id', 'snpid', 'rs', 'rs#', 'variant_id', 'variant', 'id', 'name', 'locus')
MAP_CHROM = ('chromosome', 'chrom', '#chrom', 'chr')
MAP_POS = ('position', 'pos', 'bp', 'ps', 'base_pair_location')


class IntakeError(ValueError):
    """Input problem the user can fix; carries a stable code for every language."""

    def __init__(self, code, message, hint='', **params):
        super().__init__(message)
        self.code, self.hint, self.params = code, hint, params

    def as_dict(self):
        return {'code': self.code, 'message': str(self), 'hint': self.hint,
                'params': self.params, 'retryable': False}


# --------------------------------------------------------------------------- reading
_text = open_text   # UTF-8, then GB18030 (oryvia_core/textio.py)


DECIMAL_COMMA = re.compile(r'^[-+]?\d+,\d+(?:[eE][-+]?\d+)?$')


def _delimiter(line):
    """Tab, then whichever of semicolon and comma the header uses more (headers may contain commas)."""
    if '\t' in line:
        return '\t'
    semicolons, commas = line.count(';'), line.count(',')
    if semicolons and semicolons >= commas:
        return ';'
    if commas:
        return ','
    return None  # whitespace


def _decimal_comma_value(cell):
    """'12,5' -> '12.5' in semicolon-separated files (European and Excel exports); other cells unchanged."""
    return cell.replace(',', '.') if DECIMAL_COMMA.match(cell) else cell


def iter_rows(path):
    """Yield non-empty rows as lists of stripped strings (TSV, CSV, whitespace, XLSX, gzip)."""
    path = Path(path)
    if path.suffix.lower() == '.xlsx':
        import openpyxl
        book = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            sheet = book.worksheets[0]
            for row in sheet.iter_rows(values_only=True):
                values = ['' if v is None else str(v).strip() for v in row]
                while values and values[-1] == '':
                    values.pop()
                if any(values):
                    yield values
        finally:
            book.close()
        return
    if path.suffix.lower() == '.xls':
        raise IntakeError('xls_not_supported', 'Old .xls workbooks are not read; save the sheet as .xlsx, .csv or .tsv.')
    with _text(path) as f:
        first = ''
        for line in f:
            if line.strip() and not line.startswith('##'):
                first = line
                break
        delimiter = _delimiter(first)
        f.seek(0)
        if delimiter is None:
            for line in f:
                if line.strip() and not line.startswith('##'):
                    yield line.split()
        else:
            # Semicolon files usually use decimal commas (fr, es, ca, eu Excel exports).
            convert = _decimal_comma_value if delimiter == ';' else (lambda x: x)
            for row in csv.reader(f, delimiter=delimiter):
                if row and any(x.strip() for x in row):
                    yield [convert(x.strip()) for x in row]


def _head(path, limit=SAMPLE_LIMIT_ROWS):
    rows = []
    for row in iter_rows(path):
        rows.append(row)
        if len(rows) > limit:
            break
    return rows


def _sample(path, limit=SAMPLE_LIMIT_ROWS, cols=SAMPLE_COLUMNS):
    """(full header, first data rows cut to `cols` cells, width of the header).

    Recognition of a wide table keeps one full header row and a bounded block of cells, so the
    memory used does not grow with the number of markers.
    """
    header, body = None, []
    for row in iter_rows(path):
        if header is None:
            header = row
            continue
        body.append(row[:cols])
        if len(body) >= limit:
            break
    if header is None:
        return [], [], 0
    return header, body, len(header)


def sha256(path):
    digest = hashlib.sha256()
    try:
        with Path(path).open('rb') as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
                digest.update(block)
    except OSError as error:
        # A file another program holds open (Excel, for example) cannot be read; say so, with the file name.
        if isinstance(error, FileNotFoundError):
            raise IntakeError('file_missing', f'{Path(path).name} was not found at its path; check that it has not been moved or renamed.') from error
        raise IntakeError('file_unreadable', f'{Path(path).name} cannot be read ({error.strerror or error}). '
                          'If another program has it open, close it and check again.') from error
    return digest.hexdigest()


# --------------------------------------------------------------------------- formats
def detect_format(path, name=None):
    name = (name or Path(path).name).lower()
    for suffix, fmt in (('.vcf.gz', 'vcf'), ('.vcf', 'vcf'), ('.bed', 'plink_bed'), ('.bim', 'plink_bim'),
                        ('.fam', 'plink_fam'), ('.raw', 'plink_raw'), ('.ped', 'plink_ped'), ('.map', 'plink_map'),
                        ('.hmp.txt', 'hapmap'), ('.hmp', 'hapmap')):
        if name.endswith(suffix):
            return fmt
    path = Path(path)
    for suffix, description in UNSUPPORTED_SUFFIXES:
        if name.endswith(suffix):
            raise IntakeError('unsupported_genotype_format', f'{Path(name).name} is {description}; this page does not read it.',
                              UNSUPPORTED_HINT)
    if path.suffix.lower() in ('.xlsx', '.xls'):
        return 'table'
    with path.open('rb') as f:
        magic = f.read(3)
        head_bytes = f.read(4096)
    if magic == b'\x6c\x1b\x01':
        return 'plink_bed'
    if b'\x00' in magic + head_bytes and not magic.startswith(b'\x1f\x8b') and magic[:2] not in (b'\xff\xfe', b'\xfe\xff'):
        raise IntakeError('binary_file', f'{Path(name).name} is a binary file, not a text table.',
                          'Save spreadsheets as CSV, TSV or XLSX. PLINK .bed needs its .bim and .fam files; '
                          'other binary formats (BGEN, .pgen, GCTA .grm.bin) must be converted first, '
                          'for example with plink2 --make-bed.')
    try:
        with _text(path) as f:
            first = f.readline()
    except UnicodeDecodeError:
        raise IntakeError('unreadable_file', f'{Path(name).name} is neither UTF-8 nor GB18030 text.',
                          'Save the table as UTF-8 CSV (Excel: "CSV UTF-8") and upload it again.') from None
    if first.startswith('##fileformat=VCF'):
        return 'vcf'
    head = first.strip().split('\t' if '\t' in first else None)
    if head and head[0].lower() in ('rs#', 'rs') and len(head) > 11 and head[1].lower() == 'alleles':
        return 'hapmap'
    if len(head) >= 6 and [h.upper() for h in head[:6]] == ['FID', 'IID', 'PAT', 'MAT', 'SEX', 'PHENOTYPE']:
        return 'plink_raw'
    return 'table'


# --------------------------------------------------------------------------- values
def _is_missing(token):
    return token.strip().lower() in MISSING


def _nucleotide_alleles(token):
    """Return the two alleles of a nucleotide call, None if missing, False if not nucleotide."""
    t = token.strip().upper()
    if t.lower() in NUCLEOTIDE_MISSING:
        return None
    if len(t) == 1:
        if t in BASES:
            return (t, t)
        if t in IUPAC_HET:
            return tuple(IUPAC_HET[t])
        return False
    if len(t) == 2 and set(t) <= BASES:
        return (t[0], t[1])
    if len(t) == 3 and t[1] in '/|' and t[0] in BASES and t[2] in BASES:
        return (t[0], t[2])
    return False


ENCODINGS = {
    # id: engine encoding, ploidy, transform (scale, offset), English label, Chinese label, typical sources
    'allele_count': ('dosage', 2, (1.0, 0.0), 'Allele count 0/1/2 (additive)', '等位基因计数 0/1/2（加性）',
                     'PLINK --recode A, GAPIT and BLINK numeric files'),
    'homozygous_count': ('dosage', 2, (1.0, 0.0), 'Homozygous allele count 0/2', '纯合等位基因计数 0/2',
                         'Inbred-line panels without heterozygous calls'),
    'centered': ('dosage', 2, (1.0, 1.0), 'Centred coding -1/0/1 (converted to 0/1/2)', '中心化编码 -1/0/1（转换为 0/1/2）',
                 'rrBLUP marker matrices'),
    'fraction': ('dosage', 2, (2.0, 0.0), 'Allele fraction 0/0.5/1 (converted to 0/1/2)', '等位基因比例 0/0.5/1（转换为 0/1/2）',
                 'Frequency-scale numeric exports'),
    'dosage': ('dosage', 2, (1.0, 0.0), 'Expected allele dosage on [0, 2]', '期望等位基因剂量 [0, 2]',
               'Imputed dosages (VCF DS, BIMBAM mean genotype)'),
    'carrier': ('binary', 1, (1.0, 0.0), 'Carrier status 0/1 (presence/absence)', '携带状态 0/1（存在/缺失）',
                'Presence/absence variation'),
    'haploid': ('dosage', 1, (1.0, 0.0), 'Haploid allele count 0/1', '单倍体等位基因计数 0/1',
                'Haploid or doubled-haploid calls'),
    'nucleotide': ('dosage', 2, (1.0, 0.0), 'Nucleotide calls (counted as minor-allele copies)', '核苷酸碱基（按次要等位基因拷贝数计）',
                   'HapMap/TASSEL, PLINK .ped'),
    'polyploid_count': ('dosage', None, (1.0, 0.0), 'Allele count for ploidy P', '倍性 P 的等位基因计数',
                        'Polyploid dosage calls'),
}


def classify_values(tokens):
    """Classify genotype cells; returns the suggested encoding and the evidence."""
    numeric, nucleotide, other, missing = Counter(), 0, Counter(), 0
    for token in tokens:
        t = token.strip()
        if _is_missing(t):
            missing += 1
            continue
        try:
            value = float(t)
            if math.isfinite(value):
                numeric[value] += 1
                continue
        except ValueError:
            pass
        alleles = _nucleotide_alleles(t)
        if alleles:
            nucleotide += 1
        elif alleles is None:
            missing += 1
        else:
            other[t] += 1
    observed = sum(numeric.values()) + nucleotide + sum(other.values())
    evidence = {'cells_inspected': observed + missing, 'missing_cells': missing,
                'distinct_numeric': sorted(numeric)[:12], 'nucleotide_cells': nucleotide,
                'other_examples': [k for k, _ in other.most_common(5)]}
    if observed == 0:
        return {'encoding': None, 'needs_confirmation': True, 'evidence': evidence, 'alternatives': []}
    if other and sum(other.values()) > 0.05 * observed:
        return {'encoding': None, 'needs_confirmation': True, 'evidence': evidence, 'alternatives': [],
                'reason': 'labels'}
    if nucleotide >= sum(numeric.values()):
        return _choice('nucleotide', False, evidence, [])
    values = set(numeric)
    integers = all(float(v).is_integer() for v in values)
    if integers and values <= {0, 1, 2} and 2 in values and 1 in values:
        return _choice('allele_count', False, evidence, ['dosage', 'polyploid_count'])
    if integers and values <= {0, 2} and 2 in values:
        return _choice('homozygous_count', False, evidence, ['allele_count'])
    if integers and values <= {-1, 0, 1} and -1 in values:
        return _choice('centered', False, evidence, [])
    if values <= {0, 0.5, 1} and 0.5 in values:
        return _choice('fraction', False, evidence, ['dosage'])
    if integers and values <= {0, 1}:
        return _choice('carrier', False, evidence, ['haploid'])
    if integers and min(values) >= 0 and max(values) > 2 and len(values) > MAX_GENOTYPE_LEVELS:
        # More distinct whole numbers than any declared ploidy allows (0..12): read counts or
        # other measurements, not allele dosages.
        return {'encoding': None, 'needs_confirmation': True, 'evidence': evidence, 'alternatives': [],
                'reason': 'counts_not_genotype'}
    if integers and min(values) >= 0 and max(values) > 2:
        choice = _choice('polyploid_count', True, evidence, [])
        choice['ploidy'] = int(max(values))
        return choice
    if min(values) >= 0 and max(values) <= 2:
        return _choice('dosage', False, evidence, ['allele_count'])
    return {'encoding': None, 'needs_confirmation': True, 'evidence': evidence, 'alternatives': [],
            'reason': 'out_of_range'}


def _choice(encoding, confirm, evidence, alternatives):
    engine, ploidy, _, label_en, label_zh, sources = ENCODINGS[encoding]
    return {'encoding': encoding, 'engine_encoding': engine, 'ploidy': ploidy, 'needs_confirmation': confirm,
            'label': label_en, 'label_zh': label_zh, 'typical_sources': sources,
            'alternatives': alternatives, 'evidence': evidence}


# --------------------------------------------------------------------------- describing one file
def _numeric_share(values):
    present = [v for v in values if not _is_missing(v)]
    if not present:
        return 0.0
    hits = 0
    for v in present:
        try:
            float(v)
            hits += 1
        except ValueError:
            pass
    return hits / len(present)


def _role_from_name(name):
    n = name.lower()
    if re.search(r'kinship|(^|[^a-z])(grm|kin)([^a-z]|$)|relationship', n):
        return 'kinship'
    if re.search(r'(^|[^a-z])(ld|r2)([^a-z]|$)|linkage', n):
        return 'ld_matrix'
    if re.search(r'geno|snp|marker|hmp|hapmap|vcf|dosage|allele', n):
        return 'genotype'
    if EXPRESSION_NAME.search(n):
        return 'phenotype'
    if re.search(r'pheno|trait|blup|blue', n):
        return 'phenotype'
    if re.search(r'covar|(^|[^a-z])pcs?([^a-z]|$)|pca', n):
        return 'covariates'
    if re.search(r'(^|[^a-z])map([^a-z]|$)|position|coord', n):
        return 'variant_map'
    return None


SUMMARY_EFFECT = ('beta', 'b', 'effect', 'estimate')
SUMMARY_SE = ('se', 'stderr', 'standard_error', 'se_beta', 'log(or)_se')
SUMMARY_P = ('p', 'pval', 'p_value', 'pvalue', 'p-value', 'p_wald', 'p_lrt', 'p_score')
SUMMARY_STAT = ('stat', 't_stat', 't', 'z', 'zscore', 'z_stat', 't_or_f_stat')
SUMMARY_Z = ('z', 'zscore', 'z_score', 'z_stat')
RMVP_P = re.compile(r'^(.+)\.(glm|mlm|farmcpu)$', re.I)


def summary_statistics_columns(header):
    """Map a GWAS summary-statistics header to canonical column names; None if it is not one.

    Recognised layouts (column names as written by each program):
      GEMMA (-lm/-lmm .assoc.txt)  chr rs ps n_miss allele1 allele0 af beta se ... p_wald|p_lrt|p_score
      PLINK 2 (--glm .glm.linear)  #CHROM POS ID REF ALT A1 ... OBS_CT BETA SE T_STAT P
      PLINK 1.9 --linear           CHR SNP BP A1 TEST NMISS BETA STAT P      (no SE: SE = BETA/STAT; TEST=ADD rows)
      PLINK 1.9 --assoc (qassoc)   CHR SNP BP NMISS BETA SE R2 T P            (counted allele is A1 of the .bim file)
      rMVP (<trait>.GLM.csv etc.)  SNP CHROM POS ... Effect SE <trait>.GLM|MLM|FarmCPU  (MVP.r writes these names)
    """
    names = [h.strip() for h in header]
    lowered = [h.lower() for h in names]

    def find(options):
        for option in options:
            if option in lowered:
                return names[lowered.index(option)]
        return None
    beta, se, p, stat = find(SUMMARY_EFFECT), find(SUMMARY_SE), find(SUMMARY_P), find(SUMMARY_STAT)
    odds_ratio = find(('or',))
    tool, trait, scale = 'generic', None, 'beta'
    if p is None and beta and se:
        rmvp = [h for h in names if RMVP_P.match(h)]
        if len(rmvp) == 1:
            p, tool, trait = rmvp[0], 'rMVP', RMVP_P.match(rmvp[0]).group(1)
    if beta is None and odds_ratio is not None:
        beta, scale = odds_ratio, 'odds_ratio'     # case-control (--logistic); SE, if given, is of log(OR)
    if beta is None and find(SUMMARY_Z) and find(MAP_MARKER) and (p is not None or find(('n', 'neff', 'n_eff', 'obs_ct'))):
        scale = 'z_only'                           # signed z without an effect size (LDSC .sumstats: Z and N)
    elif beta is None or p is None or (se is None and stat is None):
        return None
    has = set(lowered)
    columns = {'beta': beta, 'se': se, 'statistic': stat, 'p_value': p,
               'marker': find(MAP_MARKER), 'chromosome': find(MAP_CHROM), 'position': find(MAP_POS),
               'effect_allele': find(('effect_allele', 'ea', 'counted_allele')),
               'other_allele': find(('other_allele', 'nea', 'non_effect_allele')), 'n': find(('n', 'obs_ct', 'nmiss'))}
    note, row_filter = 'effect_allele column as supplied', None
    if {'allele1', 'allele0'} <= has and {'p_wald', 'p_lrt', 'p_score'} & has:
        tool = 'GEMMA'
        columns.update(effect_allele=find(('allele1',)), other_allele=find(('allele0',)), n=None)
        note = 'GEMMA: beta is the effect of allele1; allele0 is the other allele'
    elif 'a1' in has and 'obs_ct' in has:
        tool = 'PLINK 2 --glm'
        columns.update(effect_allele=find(('a1',)), other_allele=None)
        note = 'PLINK 2: beta is per copy of A1; the other allele is whichever of REF/ALT is not A1'
        if 'test' in has:
            row_filter = {'column': find(('test',)), 'keep': 'ADD'}
    elif 'test' in has and 'nmiss' in has and 'a1' in has:
        tool = 'PLINK 1.9 --logistic' if scale == 'odds_ratio' else 'PLINK 1.9 --linear'
        columns.update(effect_allele=find(('a1',)))
        row_filter = {'column': find(('test',)), 'keep': 'ADD'}
        note = 'PLINK 1.9: beta is per copy of A1'
    elif {'nmiss', 'r2'} <= has and 'a1' not in has:
        tool = 'PLINK 1.9 --assoc (quantitative)'
        note = 'PLINK 1.9 .qassoc has no allele column: beta is per copy of A1 in the .bim file used'
    elif scale == 'z_only' and 'a1' in has:
        columns.update(effect_allele=find(('a1',)), other_allele=find(('a2',)))
        note = 'LDSC convention: Z refers to A1 (the effect allele)'
    elif tool == 'rMVP':
        note = 'rMVP output does not name the counted allele'
    elif columns['effect_allele'] is None:
        note = 'no effect-allele column; the sign of beta cannot be tied to an allele'
    return {'tool': tool, 'trait': trait, 'columns': columns, 'se_from_statistic': se is None and scale == 'beta',
            'effect_scale': scale, 'row_filter': row_filter, 'effect_allele_note': note,
            'p_value_from_z': scale == 'z_only' and columns['p_value'] is None}


def vcf_declared_fields(path):
    """FORMAT fields declared in the VCF header (GT, DS) and the sample IDs."""
    fields, samples = [], None
    with _text(path) as f:
        for line in f:
            for field in ('GT', 'DS'):
                if line.startswith(f'##FORMAT=<ID={field},') and field not in fields:
                    fields.append(field)
            if line.startswith('#CHROM'):
                samples = line.rstrip('\r\n').split('\t')[9:]
                break
    return fields, samples


MOLECULAR_HEADINGS = ('gene_id', 'phenotype_id', 'molecular_trait_id', 'feature_id')
TIME_HEADINGS = ('generation', 'generations', 'gen', 'time', 'year')
UNSUPPORTED_SUFFIXES = (
    ('.pgen', 'a PLINK 2 binary genotype file (.pgen)'),
    ('.pvar', 'a PLINK 2 variant file (.pvar)'),
    ('.psam', 'a PLINK 2 sample file (.psam)'),
    ('.bgen', 'a BGEN genotype file'),
    ('.grm.bin', 'a GCTA binary relationship matrix'),
)
UNSUPPORTED_HINT = ('Convert it first, for example with PLINK 2: plink2 --pfile PREFIX --make-bed --out PREFIX '
                    '(then upload the .bed, .bim and .fam files), or plink2 --bgen FILE ref-first --export A '
                    '(then upload the exported text table).')


def _text_role(path, name):
    """Annotation, tree and gene-list files, recognised from their first lines. None otherwise."""
    with _text(path) as f:
        head = f.read(65536)
    lines = [line for line in head.splitlines() if line.strip()]
    if not lines:
        return None
    lowered = name.lower()
    first = lines[0]
    if first.startswith('##gff-version'):
        return 'annotation', {'format': 'GFF3'}
    cells = first.split('\t')
    if len(cells) == 9 and 'gene_id "' in cells[8]:
        return 'annotation', {'format': 'GTF'}
    if lowered.endswith('.gmt'):
        if all(len(line.split('\t')) >= 3 for line in lines) and not any(
                _is_number(c) for line in lines for c in line.split('\t')[2:]):
            return 'gene_sets', {'format': 'GMT'}
    if head.lstrip().startswith('(') and not is_gzip(path):
        with Path(path).open('rb') as raw:
            raw.seek(max(0, Path(path).stat().st_size - 256))
            tail = raw.read().strip()
        if tail.endswith(b';'):
            return 'tree', {'format': 'Newick'}
    if re.search(r'(^|[^a-z])(genes?|candidates?)([^a-z]|$)', lowered) and all(
            '\t' not in line and ',' not in line and ';' not in line for line in lines):
        tokens = [line.strip() for line in lines]
        if tokens and all(re.fullmatch(r'[A-Za-z0-9._:\-]+', t) for t in tokens):
            return 'gene_list', {'format': 'one identifier per line'}
    return None


def z_to_p(z):
    """Two-sided p-value of a standard normal statistic: 2 * Phi(-|z|) = erfc(|z| / sqrt 2)."""
    return math.erfc(abs(float(z)) / math.sqrt(2.0))


MISSING_CODE_TOKEN = re.compile(r'[-+]?\d+(?:\.\d+)?|NA|\.')


def validate_missing_codes(codes):
    """Declared missing-value codes: whole cell tokens such as -9, NA or '.'. Returns the list, sorted, without repeats."""
    if codes is None:
        return []
    if isinstance(codes, str) or not isinstance(codes, (list, tuple)):
        raise IntakeError('missing_code_invalid', 'missing_codes must be a list of cell values, for example ["-9"].')
    cleaned = []
    for code in codes:
        token = str(code).strip()
        if not MISSING_CODE_TOKEN.fullmatch(token):
            raise IntakeError('missing_code_invalid', f'{token!r} cannot be declared as a missing-value code; use a whole cell value such as -9, NA or ".".')
        if token not in cleaned:
            cleaned.append(token)
    return sorted(cleaned)


def declared_missing_copy(path, codes, outdir):
    """A copy of a text table in outdir in which every whole cell equal to a declared code reads NA. The original file is
    not changed. With no codes the path itself is returned."""
    codes = validate_missing_codes(codes)
    if not codes or Path(path).suffix.lower() in ('.bed', '.xlsx', '.xls'):   # binary or spreadsheet inputs are not text
        return Path(path)
    alternatives = '|'.join(re.escape(c) for c in codes)
    pattern = re.compile(r'(?<![^\t,; \r\n])(?:' + alternatives + r')(?![^\t,; \r\n])')
    out = Path(outdir) / ('declared_missing_' + Path(path).name)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open_text(path) as source, out.open('w', encoding='utf-8', newline='') as target:
        for line in source:
            target.write(pattern.sub('NA', line))
    return out


def _minus9_counts(path):
    """Cells equal to -9 per trait column of a phenotype table (PLINK writes missing phenotypes as -9)."""
    rows = iter_rows(path)
    header = next(rows, None) or []
    counts = Counter()
    for row in rows:
        for j, cell in enumerate(row[1:], 1):
            if j < len(header) and cell.strip() in ('-9', '-9.0'):
                counts[header[j]] += 1
    return dict(counts)


def describe(path, name, missing_codes=None):
    """Card for one uploaded file: format, likely role, size and a small preview."""
    path = Path(path)
    fmt = detect_format(path, name)
    card = {'name': name, 'format': fmt, 'bytes': path.stat().st_size}
    if fmt != 'plink_bed' and path.suffix.lower() not in ('.xlsx', '.xls'):
        card['text_encoding'] = detect_encoding(path)
    if fmt == 'vcf':
        fields, samples = vcf_declared_fields(path)
        if samples is None:
            raise IntakeError('vcf_without_header', f'{name}: the VCF has no #CHROM header line.')
        source = 'VCF DS (expected ALT dosage)' if fields == ['DS'] else 'VCF GT (ALT allele count)'
        card.update(role='genotype', sample_ids_preview=samples[:8], sample_n=len(samples), declared_fields=fields,
                    encoding=_choice('dosage' if fields == ['DS'] else 'allele_count', False, {'source': source}, ['dosage']))
        return card
    if fmt == 'plink_bed':
        card.update(role='genotype', needs=['plink_bim', 'plink_fam'],
                    encoding=_choice('allele_count', False, {'source': 'PLINK .bed (A1 allele counts)'}, []))
        return card
    if fmt in ('plink_bim', 'plink_map'):
        card.update(role='marker_file')
        return card
    if fmt == 'plink_fam':
        card.update(role='sample_file')
        return card
    if name.lower().endswith('.cxx.txt') or name.lower().endswith('.sxx.txt'):
        card.update(role='kinship', matrix={'size': None, 'labelled': False, 'tool': 'GEMMA',
                                            'note': 'GEMMA writes an unlabelled square matrix; sample order is in the .id file.'})
        return card
    if fmt == 'table' and path.suffix.lower() not in ('.xlsx', '.xls'):
        recognised = _text_role(path, name)
        if recognised:
            card.update(role=recognised[0], text_format=recognised[1])
            return card
    header, body, width = _sample(path)
    if not header:
        raise IntakeError('empty_file', f'{name} contains no rows.')
    card.update(columns=width, header_preview=header[:10], preview=[r[:8] for r in body[:5]],
                rows_previewed=len(body))
    heads = [h.strip().lower() for h in header]
    if width <= 6 and set(heads) & set(TIME_HEADINGS) and any('allele' in h or 'count' in h for h in heads):
        card['role'] = 'allele_time_series'     # generation, allele count, sample size: bayesian_selection
        return card
    if {'ref_count', 'alt_count'} <= set(heads):
        card['role'] = 'allele_counts'          # per-sample allele-specific reads: paired_allelic_balance
        return card
    long_columns = _long_columns(header)
    if long_columns and width <= 8:
        # One observation per row (sample, environment, trait, value): widened to sample x (trait@environment).
        card.update(role='phenotype', data_kind='long_table', long_columns=long_columns)
        return card
    if fmt in ('plink_raw', 'plink_ped', 'hapmap'):
        card['role'] = 'genotype'
        start = {'plink_raw': 6, 'plink_ped': 6, 'hapmap': 11}[fmt]
        cells = [c for r in body for c in r[start:]][:ENCODING_CELLS]
        if fmt == 'plink_ped':
            cells = ['%s%s' % (r[i], r[i + 1]) for r in body for i in range(6, len(r) - 1, 2)][:ENCODING_CELLS]
        card['encoding'] = classify_values(cells)
        return card
    lowered = [h.lower() for h in header]
    summary = summary_statistics_columns(header)
    if summary:
        molecular = next((h for h in header if h.strip().lower() in MOLECULAR_HEADINGS), None)
        card['role'] = 'molecular_qtl_summary' if molecular else 'gwas_summary'
        if molecular:
            card['molecular_feature_column'] = molecular   # one table, many genes: group by this column
        card['summary_statistics'] = summary
        return card
    non_map_columns = [h for h in lowered if h not in MAP_HEADINGS]
    if ({'chromosome', 'position'} <= set(lowered) or {'chr', 'pos'} <= set(lowered)) and len(non_map_columns) <= 2:
        card['role'] = 'variant_map'
        return card
    square = _square_matrix(header, body)
    if square:
        hinted = _role_from_name(name)
        card['role'] = hinted if hinted in ('kinship', 'ld_matrix') else 'kinship'
        card['matrix'] = square
        return card
    value_columns = [j for j in range(1, min(len(header), SAMPLE_COLUMNS)) if lowered[j] not in MAP_HEADINGS]
    declared = set(validate_missing_codes(missing_codes))
    data_cells = [('' if r[j].strip() in declared else r[j]) for r in body for j in value_columns if j < len(r)]
    if value_columns and not declared & {'-9', '-9.0'}:
        # The first -9 cell (where it is): a genotype refuses it, and the refusal says where (see assemble).
        for k, token in enumerate(data_cells[:ENCODING_CELLS]):
            if token.strip() in ('-9', '-9.0'):
                card['minus9_at'] = {'row': k // len(value_columns) + 2,
                                     'column': header[value_columns[k % len(value_columns)]], 'value': token.strip()}
                break
    numeric_share = _numeric_share(data_cells[:ENCODING_CELLS])
    classified = classify_values(data_cells[:ENCODING_CELLS])
    if classified.get('encoding') is None and value_columns:
        # The first value that matches no coding, with its row (file line) and column: a refusal must name where it is.
        for k, token in enumerate(data_cells[:ENCODING_CELLS]):
            t = token.strip()
            try:
                v = float(t)
            except ValueError:
                continue
            if math.isfinite(v) and not _is_missing(t) and v not in (0.0, 1.0, 2.0):
                card['encoding_offending'] = {'row': k // len(value_columns) + 2,
                                              'column': header[value_columns[k % len(value_columns)]], 'value': t}
                break
    discrete = classified.get('encoding') in ('allele_count', 'homozygous_count', 'centered', 'fraction',
                                              'carrier', 'nucleotide', 'polyploid_count')
    wide = len(header) > 40 or len(body) > 40
    expression = bool(EXPRESSION_NAME.search(name.lower())) or lowered[0] in FEATURE_HEADINGS
    role = _role_from_name(name)
    if role in ('kinship', 'ld_matrix'):
        role = None                        # named like a matrix but not square: decide from the content
    if role is None:
        if expression and numeric_share > 0.5:
            role = 'phenotype'
        elif discrete and wide:
            role = 'genotype'
        elif numeric_share > 0.5 and any(h.lower().startswith('pc') for h in header[1:3]):
            role = 'covariates'
        elif numeric_share > 0.5:
            role = 'phenotype'
        else:
            role = 'genotype' if discrete else 'unknown'
    card['role'] = role
    if role == 'genotype':
        card['encoding'] = classified
    if role == 'phenotype' and not expression:
        names = [h for h in header[1:] if METHYLATION_NAME.fullmatch(h.strip())]
        values = [float(v) for v in data_cells if _is_number(v)]
        if (names and len(names) >= 0.5 * max(1, len(header) - 1) and len(values) >= 5
                and all(0.0 <= v <= 1.0 for v in values)):
            card['data_kind'] = 'methylation_beta'
    if role == 'phenotype' and expression:
        # Expression levels as traits (one trait per gene); whole-number tables are raw read counts.
        counts = classified.get('reason') == 'counts_not_genotype' or classified.get('encoding') in (
            'allele_count', 'homozygous_count', 'carrier', 'polyploid_count')
        card['data_kind'] = 'expression_counts' if counts else 'expression'
    return card


def _square_matrix(header, body):
    """Describe a symmetric numeric square matrix (kinship, LD), labelled or not; None otherwise.

    body holds the sampled rows, cut to SAMPLE_COLUMNS cells. A labelled matrix is recognised when
    the first column repeats the header labels; symmetry is then checked on the leading block that
    was sampled. An unlabelled matrix is recognised only when every row was read.
    """
    n = len(body)
    if n < 2 or len(header) < n + 1:
        return None
    if [r[0] for r in body] == header[1:n + 1]:
        k = min(n, min(len(r) for r in body) - 1)
        if k < 2:
            return None
        block = [r[1:k + 1] for r in body[:k]]
        labelled, size, labels = True, len(header) - 1, header[1:]
    elif len(body) == len(header) - 1 and all(len(r) == len(header) for r in body):
        k = len(header)
        block = [header] + body
        labelled, size, labels = False, len(header), None
    else:
        return None
    try:
        x = np.array([[float(v) for v in r[:k]] for r in block[:k]])
    except ValueError:
        return None
    if x.ndim != 2 or x.shape[0] != x.shape[1] or x.shape[0] < 2 or not np.all(np.isfinite(x)):
        return None
    if not np.allclose(x, x.T, rtol=1e-6, atol=1e-8) or np.allclose(x, x[0, 0]):
        return None
    return {'size': size, 'labelled': labelled, 'leading_block_checked': k, 'labels_preview': (labels or [])[:8]}


# --------------------------------------------------------------------------- dataset assembly
def _unique_column(rows, j):
    """A sample-ID column has a value per sample, and no value twice. Dosage columns (0, 1, 2 repeated) never qualify,
    even where their values happen to equal another table's IDs."""
    values = [r[j] for r in rows if j < len(r)]
    return bool(values) and len(values) == len(set(values))


def _id_column(header, rows, peer_ids=None):
    """Pick the sample-ID column: best overlap with the other table, else a known heading, else first."""
    if peer_ids:
        best, best_hits = None, 0
        for j in range(min(len(header), SAMPLE_COLUMNS)):
            if not _unique_column(rows, j):
                continue
            hits = sum(1 for r in rows if j < len(r) and r[j] in peer_ids)
            if hits > best_hits:
                best, best_hits = j, hits
        if best is not None and best_hits > 0:
            return best
    lowered = [h.strip().lower() for h in header]
    for heading in SAMPLE_HEADINGS:
        if heading in lowered:
            return lowered.index(heading)
    return 0


def _genotype_layout(card, path, phenotype_ids):
    """Decide orientation and identifier columns for a genotype table."""
    fmt = card['format']
    if fmt in ('vcf', 'plink_bed'):
        return {'orientation': 'native'}
    if fmt == 'plink_raw':
        return {'orientation': 'samples_by_markers', 'id_column': 1, 'first_value_column': 6}
    if fmt == 'plink_ped':
        return {'orientation': 'samples_by_markers', 'id_column': 1, 'first_value_column': 6}
    if fmt == 'hapmap':
        return {'orientation': 'markers_by_samples', 'marker_column': 0, 'first_value_column': 11,
                'chromosome_column': 2, 'position_column': 3}
    header, body, _width = _sample(path, 200)
    lowered = [h.strip().lower() for h in header]
    meta = [j for j, h in enumerate(lowered) if h in MAP_HEADINGS]
    first_values = max(meta) + 1 if meta and max(meta) < len(header) - 1 and 0 in meta + [0] else 1
    column_hits = sum(1 for h in header[first_values:] if h in phenotype_ids) if phenotype_ids else 0
    row_hits = max((sum(1 for r in body if j < len(r) and r[j] in phenotype_ids)
                    for j in range(min(3, len(header))) if _unique_column(body, j)),
                   default=0) if phenotype_ids else 0
    marker_heading = lowered[0] in MARKER_HEADINGS and lowered[0] not in ('id', 'name')
    if column_hits > row_hits or (not phenotype_ids and (meta or marker_heading)):
        layout = {'orientation': 'markers_by_samples', 'marker_column': 0, 'first_value_column': first_values}
        for key, names in (('chromosome_column', ('chr', 'chrom', 'chromosome')),
                           ('position_column', ('pos', 'position', 'bp'))):
            found = [j for j, h in enumerate(lowered) if h in names]
            if found:
                layout[key] = found[0]
        return layout
    id_col = _id_column(header, body, phenotype_ids)
    return {'orientation': 'samples_by_markers', 'id_column': id_col}


def _sample_ids(card, path, layout, companions):
    fmt = card['format']
    if fmt == 'vcf':
        return vcf_declared_fields(path)[1] or []
    if fmt == 'plink_bed':
        return [row[1] for row in iter_rows(companions['plink_fam'])]
    if fmt == 'plink_ped':   # no header line: every row is a sample (IID in column 2)
        return [row[1] for row in iter_rows(path)]
    if layout['orientation'] == 'markers_by_samples':
        header = next(iter_rows(path))
        return header[layout['first_value_column']:]
    ids = []
    rows = iter_rows(path)
    next(rows)
    for row in rows:
        ids.append(row[layout['id_column']])
    return ids


def _encoding_message(card):
    """One sentence for a genotype whose values match no coding: the file, the row and column of the first value
    that matches none, and the cause (the examples are the fallback when the row is not known)."""
    name = Path(card['name']).name
    where = card.get('encoding_offending')
    if where:
        hint = (" If -9 means missing, declare it with --missing-code -9; otherwise write missing as NA, '.' or an empty cell."
                if where['value'] == '-9' else '')
        return (f"{name}, row {where['row']} (column {where['column']}): the value {where['value']!r} matches no known coding "
                f'(0, 1 and 2 copies, or missing); choose the coding manually.{hint}')
    examples = ((card.get('encoding') or {}).get('evidence') or {}).get('other_examples', [])[:3]
    return (f'{name}: its values, for example {examples}, match no known coding (0, 1 and 2 copies, or missing); '
            'choose the coding manually.')


def _first_non_numeric(path, limit=50):
    """(line, heading, value) of the first cell after the ID column, in the first rows, that is neither a number nor missing."""
    rows = iter_rows(path)
    header = next(rows, None)
    if not header:
        return None
    for line, row in enumerate(rows, 2):
        if line > limit:
            break
        for j, cell in enumerate(row[1:], 1):
            text = cell.strip()
            if not text or _is_missing(text):
                continue
            try:
                float(text)
            except ValueError:
                return line, header[j] if j < len(header) else j, text
    return None


def assemble(files, sample_id_case=None, missing_codes=None):
    """Combine uploaded files into a dataset description.

    files: [{'upload_id', 'path', 'name', 'sha256', 'role'?, 'encoding'?, 'ploidy'?}]
    Returns roles, layouts, sample matching and what can run.
    """
    codes = validate_missing_codes(missing_codes)
    cards = []
    for item in files:
        card = describe(item['path'], item['name'], codes)
        card['upload_id'] = item.get('upload_id')
        card['sha256'] = item.get('sha256')
        card['path'] = str(item['path'])
        if item.get('role'):
            card['role'] = item['role']
            card['role_set_by_user'] = True
        if item.get('library_size_file') or item.get('library_sizes') is not None:
            if item.get('transform') != 'log2_cpm':
                raise IntakeError('library_size_not_applicable', 'Library sizes apply only to the log2_cpm transform.',
                                  'Set transform to log2_cpm, or remove the library sizes.')
            card['library_sizes'] = _read_library_sizes(item)
            card['library_size_source'] = ('user library sizes (' + str(item.get('library_size_file') and Path(item['library_size_file']).name or 'supplied inline') + ')')
        if item.get('transform'):
            wanted = TRANSFORMS.get(item['transform'])
            if wanted is None:
                raise IntakeError('unknown_transform', f'Unknown transform {item["transform"]!r}.',
                                  'Choose log2_cpm for expression counts or m_value for methylation beta values.')
            if card.get('data_kind') != wanted[0]:
                raise IntakeError('transform_not_applicable',
                                  f'{card["name"]}: {item["transform"]} applies to {wanted[0]} tables; '
                                  f'this file was recognised as {card.get("data_kind") or card.get("role")}.',
                                  'Remove the transform, or check the file.')
            card['transform'] = item['transform']
            card['transform_formula'] = wanted[1]
        cards.append(card)
    by_role = {}
    for card in cards:
        role = card['role']
        if role in ('marker_file', 'sample_file'):
            continue
        if role in by_role and role in ('genotype', 'phenotype', 'covariates', 'variant_map', 'gwas_summary'):
            raise IntakeError('duplicate_role', f'Two files were recognised as {role}: {by_role[role]["name"]} and {card["name"]}. '
                              'Mark one of them with another role.', 'Use the role menu next to each file.', role=role)
        by_role[role] = card
    companions = {}
    for card in cards:
        if card['format'] in ('plink_bim', 'plink_fam', 'plink_map'):
            companions[card['format']] = card['path']
    genotype, phenotype = by_role.get('genotype'), by_role.get('phenotype')
    issues = []
    if genotype and genotype['format'] == 'plink_bed':
        missing = [c for c in ('plink_bim', 'plink_fam') if c not in companions]
        if missing:
            issues.append({'code': 'plink_companion_missing', 'message': 'PLINK .bed needs its .bim and .fam files.',
                           'params': {'missing': missing}})
    if genotype and genotype['format'] == 'plink_ped' and 'plink_map' not in companions:
        issues.append({'code': 'plink_companion_missing', 'message': 'PLINK .ped needs its .map file.',
                       'params': {'missing': ['plink_map']}})
    for item in files:
        if genotype and item.get('upload_id') == genotype.get('upload_id'):
            if item.get('encoding'):
                if item['encoding'] not in ENCODINGS:
                    raise IntakeError('unknown_encoding', f'Unknown genotype encoding {item["encoding"]!r}.')
                chosen = _choice(item['encoding'], False, (genotype.get('encoding') or {}).get('evidence', {}), [])
                if item['encoding'] == 'polyploid_count':
                    chosen['ploidy'] = int(item.get('ploidy') or (genotype.get('encoding') or {}).get('ploidy') or 4)
                chosen['set_by_user'] = True
                genotype['encoding'] = chosen
    phenotype_ids, phenotype_layout = set(), None
    blocking_so_far = [i for i in issues if i.get('severity') != 'warning']
    geno_ids_hint = _genotype_id_hint(genotype, companions) if genotype and not blocking_so_far else set()
    if phenotype and phenotype['format'] in ('table', 'plink_fam', 'plink_raw'):
        rows = _phenotype_rows(phenotype)
        orientation = _phenotype_orientation(rows, geno_ids_hint)
        if orientation == 'traits_by_samples':
            rows = _transpose_rows(rows)      # e.g. an expression matrix with genes in rows
        id_col = _id_column(rows[0], rows[1:], geno_ids_hint or None)
        phenotype_layout = {'id_column': id_col, 'orientation': orientation}
        phenotype_ids = {r[id_col] for r in rows[1:] if id_col < len(r)}
        phenotype['traits'] = _numeric_columns(rows, id_col, plink=_is_plink_header(rows[0]))
        phenotype['annotated_values'] = _annotated_cells(rows, id_col, phenotype['traits'])
        if phenotype.get('data_kind') == 'expression_counts':
            issues.append({'code': 'expression_raw_counts', 'severity': 'warning',
                           'message': 'The trait table holds whole-number read counts. Normalise them (for example '
                                      'log-transformed counts per million) before using expression levels as traits.'})
        if len(phenotype['traits']) > 1000:
            issues.append({'code': 'many_traits', 'severity': 'warning', 'params': {'traits': len(phenotype['traits'])},
                           'message': f'{len(phenotype["traits"])} traits: each is scanned separately. Choose the traits '
                                      'you need in the settings to shorten the run.'})
    for card in cards:
        if card['role'] == 'kinship' and card.get('matrix', {}).get('labelled') and geno_ids_hint:
            if not set(card['matrix']['labels_preview']) & geno_ids_hint:
                issues.append({'code': 'matrix_labels_not_samples', 'severity': 'warning',
                               'message': f'{card["name"]}: the matrix labels are not genotype sample IDs; '
                                          'if it is an LD matrix, mark it as LD matrix.'})
    sample_match = None
    if genotype and not blocking_so_far:
        layout = _genotype_layout(genotype, genotype['path'], phenotype_ids)
        genotype['layout'] = layout
        if genotype['format'] == 'plink_ped':
            companions.setdefault('plink_map', None)
        geno_ids = _sample_ids(genotype, genotype['path'], layout, companions)
        genotype['sample_n'] = len(geno_ids)
        if phenotype_ids:
            exact = set(geno_ids) & phenotype_ids
            keyed_geno = {id_key(g) for g in geno_ids}
            keyed_pheno = {id_key(p) for p in phenotype_ids}
            folded = keyed_geno & keyed_pheno
            differing = sorted(g for g in set(geno_ids) - exact if id_key(g) in keyed_pheno)
            # Samples that differ only in case (or spacing, full/half width) are never dropped silently:
            # with no exact match at all they are matched that way (nothing is lost); with some exact
            # matches the caller chooses, and the default keeps the exact matches and warns.
            if sample_id_case not in (None, 'exact', 'ignore_case'):
                raise IntakeError('invalid_sample_id_case', 'sample_id_case must be exact or ignore_case.')
            fold = sample_id_case == 'ignore_case' or (sample_id_case is None and not exact and bool(folded))
            sample_match = {'genotype_n': len(set(geno_ids)), 'phenotype_n': len(phenotype_ids),
                            'matched_n': len(folded) if fold else len(exact), 'case_insensitive_matched_n': len(folded),
                            'exact_matched_n': len(exact),
                            'differ_only_in_case_n': len(differing),
                            'differ_only_in_case_preview': differing[:8],
                            'only_genotype_preview': sorted(set(geno_ids) - phenotype_ids)[:8],
                            'only_phenotype_preview': sorted(phenotype_ids - set(geno_ids))[:8],
                            'case_folding': fold,
                            'case_folding_choice': 'ignore_case' if fold else 'exact'}
            if fold and not exact:
                issues.append({'code': 'ids_match_only_ignoring_case', 'severity': 'warning',
                               'message': 'Sample IDs match only when letter case, spacing or character width is ignored; '
                                          'they will be matched that way.'})
            elif fold:
                issues.append({'code': 'ids_folded_by_choice', 'severity': 'warning', 'params': {'matched': len(folded)},
                               'message': f'Matched ignoring case, spacing and character width: {len(folded)} samples.'})
            elif differing:
                issues.append({'code': 'ids_differ_by_case', 'severity': 'warning',
                               'params': {'differ_only_in_case': len(differing), 'examples': differing[:8],
                                          'choose': ['exact', 'ignore_case']},
                               'message': f'{len(differing)} genotype sample IDs match a phenotype ID only when letter case, spacing '
                                          f'or character width is ignored, for example {", ".join(differing[:4])}. They are NOT matched '
                                          'in the current setting. Choose ignore_case to match them.'})
            # A sample ID that looks like a spreadsheet change (a number in exponent form, or a date) and matches nothing
            # in the other file is refused with its row: the sample would otherwise be dropped without a word.
            gname, pname = Path(genotype['name']).name, Path(phenotype['name']).name
            for row, sid in enumerate(geno_ids, 2):
                if sid not in phenotype_ids and SPREADSHEET_ID.fullmatch(sid.strip()):
                    issues.append({'code': 'spreadsheet_sample_id',
                                   'message': f'{gname}, row {row}: the sample ID {sid!r} looks like a spreadsheet change (a number in '
                                              f'exponent form or a date) and matches no ID in {pname}; keep sample IDs as text in both files.',
                                   'params': {'file': gname, 'row': row, 'value': sid}})
                    break
            if len(exact) < 4 and not fold:
                only_g = sorted(set(geno_ids) - phenotype_ids)[:3]
                only_p = sorted(phenotype_ids - set(geno_ids))[:3]
                issues.append({'code': 'too_few_matched_samples',
                               'message': f'{gname} and {pname} share only {len(exact)} sample IDs (at least 4 are needed); '
                                          f'{gname} has, for example, {only_g}, where {pname} has {only_p}: check leading zeros and ID spelling.',
                               'params': {'matched': len(exact)}})
    if not genotype:
        issues.append({'code': 'genotype_missing', 'message': 'No genotype file yet. Add one, or mark an uploaded file as genotype.'})
    if not phenotype:
        issues.append({'code': 'phenotype_missing', 'message': 'No phenotype file yet. Add one, or mark an uploaded file as phenotype.'})
    if genotype and genotype.get('minus9_at'):   # recorded only for -9 cells that are not declared
        where = genotype['minus9_at']
        issues.append({'code': 'genotype_minus9',
                       'message': f"{Path(genotype['name']).name}, row {where['row']} (column {where['column']}): the value '-9' is not "
                                  'a dosage. If -9 means missing, declare it with --missing-code -9; otherwise write missing as NA, '
                                  "'.' or an empty cell.",
                       'params': {'file': Path(genotype['name']).name, 'row': where['row'], 'column': where['column'],
                                  'value': where['value']}})
    if genotype and genotype.get('encoding') and genotype['encoding'].get('encoding') is None:
        issues.append({'code': 'genotype_encoding_unknown',
                       'message': _encoding_message(genotype),
                       'params': {'examples': genotype['encoding'].get('evidence', {}).get('other_examples', [])}})
    if phenotype is not None and phenotype_layout is not None:
        phenotype['layout'] = phenotype_layout
        annotated = phenotype.get('annotated_values') or {}
        if phenotype.get('transform') == 'log2_cpm' and phenotype.get('library_sizes') is None:
            features = len(phenotype.get('traits') or [])
            phenotype['library_size_source'] = f'sum over the {features} features in this table'
            if features < 1000:
                issues.append({'code': 'cpm_features_few', 'severity': 'warning', 'params': {'features': features},
                               'message': f'CPM computed from {features} features; supply library sizes if this is a subset.',
                               'hint': 'The library size is the sum over the features present. For the full expression matrix '
                                       'this approximates the library; for a subset it does not.'})
        if annotated.get('count'):
            shown = '; '.join(f"{e['trait']} row {e['row']}: {e['value']!r}" for e in annotated['examples'][:5])
            issues.append({'code': 'values_set_missing', 'severity': 'warning', 'params': {'count': annotated['count']},
                           'message': f"{annotated['count']} non-empty phenotype cells are not numbers and will be read as missing "
                                      f"(NA), for example {shown}. Check them before analysis.",
                           'hint': annotated['rule']})
        if not phenotype.get('traits'):
            found = _first_non_numeric(phenotype['path'])
            where = (f'row {found[0]}, column {found[1]}: {found[2]!r} is not a number' if found
                     else 'the first data rows hold no numbers')
            issues.append({'code': 'no_numeric_traits',
                           'message': f'{Path(phenotype["name"]).name}, {where}; no trait column is numeric.',
                           'hint': 'Check that numbers use one decimal symbol and that the columns are separated by the '
                                   'same character throughout. Decimal commas need semicolon-separated columns '
                                   '(Excel "CSV (separated by semicolons)"); with comma-separated columns use decimal points.'})
    if phenotype is not None and '-9' not in codes and '-9.0' not in codes:
        # -9 is a legal number. PLINK writes missing phenotypes as -9: say how many, keep the values, and go on.
        for trait, count in sorted(_minus9_counts(phenotype['path']).items()):
            issues.append({'code': 'phenotype_minus9', 'severity': 'warning', 'params': {'trait': trait, 'count': count},
                           'message': f"{Path(phenotype['name']).name}, trait {trait}: {count} values are -9. PLINK writes missing "
                                      'phenotypes as -9; they are kept as numbers. To treat them as missing, declare -9 '
                                      '(--missing-code -9).'})
    blocking = [i for i in issues if i.get('severity') != 'warning']
    return {'files': cards, 'roles': {k: v.get('upload_id') for k, v in by_role.items()}, 'missing_codes': codes,
            'companions': {k: v for k, v in companions.items() if v},
            'sample_match': sample_match, 'issues': issues,
            'capabilities': capabilities(by_role, blocking, sample_match), 'ready': bool(genotype and phenotype and not blocking)}


def _genotype_id_hint(card, companions):
    """Sample IDs (and, for tables, header cells) of a genotype file, read cheaply, for matching."""
    fmt = card['format']
    if fmt == 'vcf':
        return set(vcf_declared_fields(card['path'])[1] or [])
    if fmt == 'plink_bed':
        return {row[1] for row in iter_rows(companions['plink_fam'])} if companions.get('plink_fam') else set()
    if fmt in ('plink_ped', 'plink_raw'):
        return {row[1] for row in iter_rows(card['path']) if len(row) > 1}   # streamed: IDs only
    header, body, _width = _sample(card['path'], 1000, cols=2)
    if not header:
        return set()
    if fmt == 'hapmap':
        return set(header[11:])
    return set(header) | {r[0] for r in body if r}


def _phenotype_orientation(rows, genotype_ids):
    """samples_by_traits (one row per sample) or traits_by_samples (one row per trait or gene)."""
    header, body = rows[0], rows[1:]
    if genotype_ids:
        column_hits = sum(1 for h in header[1:] if h in genotype_ids)
        row_hits = max((sum(1 for r in body if j < len(r) and r[j] in genotype_ids) for j in range(min(3, len(header)))),
                       default=0)
        if column_hits >= 4 and column_hits > row_hits:
            return 'traits_by_samples'
        if row_hits:
            return 'samples_by_traits'
    if header and header[0].strip().lower() in FEATURE_HEADINGS + ('trait', 'traits', 'phenotype', 'phenotypes'):
        return 'traits_by_samples'
    return 'samples_by_traits'


def _transpose_rows(rows):
    width = max((len(r) for r in rows), default=0)
    return [list(column) for column in zip(*[r + [''] * (width - len(r)) for r in rows])]


LONG_SAMPLE = ('sample_id', 'sample', 'line', 'genotype', 'accession', 'taxa', 'individual', 'iid')
LONG_ENVIRONMENT = ('environment', 'env', 'site', 'location', 'season', 'trial')
LONG_TRAIT = ('trait', 'phenotype', 'variable', 'measure', 'measurement')
LONG_VALUE = ('value', 'y', 'response', 'measurement_value')


def _long_columns(header):
    """Columns of a long table (one observation per row): sample, environment, trait, value; None otherwise."""
    lowered = {h.strip().lower(): h for h in header}

    def pick(options):
        return next((lowered[o] for o in options if o in lowered), None)
    sample, trait, value = pick(LONG_SAMPLE), pick(LONG_TRAIT), pick(LONG_VALUE)
    if sample is None or trait is None or value is None:
        return None
    return {'sample': sample, 'environment': pick(LONG_ENVIRONMENT), 'trait': trait, 'value': value}


def _long_to_wide(path, columns):
    """Wide rows: sample_id, then one column per trait (trait@environment when an environment column exists).

    A (sample, trait, environment) observation given twice is an error; a missing combination is NA.
    """
    rows = iter_rows(path)
    header = next(rows)
    index = {h: j for j, h in enumerate(header)}
    s, tr, v = index[columns['sample']], index[columns['trait']], index[columns['value']]
    e = index[columns['environment']] if columns.get('environment') else None
    names, seen_names, cells, order = [], set(), {}, []
    for n, row in enumerate(rows, 2):
        if len(row) != len(header):
            raise IntakeError('ragged_row', f'{Path(path).name}: row {n} has {len(row)} columns; the header has {len(header)}.')
        key = row[tr] + ('@' + row[e] if e is not None and row[e] else '')
        if key not in seen_names:
            seen_names.add(key)
            names.append(key)
        sample = row[s]
        if not sample:
            continue
        if sample not in cells:
            cells[sample] = {}
            order.append(sample)
        if key in cells[sample]:
            raise IntakeError('duplicate_observation', f'{Path(path).name}: sample {sample!r} has two values for {key!r} (row {n}).',
                              'Keep one value per sample, trait and environment, for example the mean of replicates.', sample=sample)
        cells[sample][key] = row[v]
    out = [['sample_id'] + names]
    for sample in order:
        out.append([sample] + [cells[sample].get(k, 'NA') for k in names])
    return out


def _phenotype_rows(card, limit=100000):
    """Rows of a phenotype table as read by assembly: long tables are widened first."""
    if card.get('data_kind') == 'long_table':
        return _long_to_wide(card['path'], card['long_columns'])
    return _head(card['path'], limit)


def sample_rows(card):
    """Rows of a phenotype or covariate table with one row per sample, transposing when needed."""
    if card.get('data_kind') == 'long_table':
        return iter(_long_to_wide(card['path'], card['long_columns']))
    rows = iter_rows(card['path'])
    if (card.get('layout') or {}).get('orientation') == 'traits_by_samples':
        return iter(_transpose_rows(list(rows)))
    return rows


def _annotated_cells(rows, id_col, traits):
    """Cells in trait columns that are not empty and not numbers ('<0.5', '12.5*', '1,5'): count, examples."""
    columns = {t['column']: t['name'] for t in traits}
    count, examples, per_trait = 0, [], Counter()
    for n, row in enumerate(rows[1:], 2):
        for j, name in columns.items():
            v = row[j] if j < len(row) else ''
            if _is_missing(v) or _is_number(v):
                continue
            count += 1
            per_trait[name] += 1
            if len(examples) < 10:
                examples.append({'row': n, 'sample_id': row[id_col] if id_col < len(row) else '', 'trait': name, 'value': v[:40]})
    return {'count': count, 'examples': examples, 'traits': dict(per_trait),
            'rule': 'Written as NA. Values below a detection limit or with annotations must be converted by hand before analysis.'}


def _is_plink_header(header):
    return {h.lower() for h in header[:2]} == {'fid', 'iid'}


def _numeric_columns(rows, id_col, plink=False):
    header, body = rows[0], rows[1:]
    traits = []
    for j, name in enumerate(header):
        if j == id_col or (plink and name.lower() in PLINK_SAMPLE_COLUMNS - {'phenotype'}):
            continue
        values = [r[j] for r in body if j < len(r)]
        present = [v for v in values if not _is_missing(v) and not (plink and v == '-9')]
        if not present or _numeric_share(present) < 0.9:
            continue
        numbers = []
        for v in present:
            try:
                numbers.append(float(v))
            except ValueError:
                pass
        if len(set(numbers)) < 2:
            continue
        traits.append({'name': name, 'column': j, 'non_missing': len(numbers)})
    return traits


def capabilities(by_role, blocking, sample_match):
    """What the uploaded files can do. 'here' runs on this page; 'view:<id>' opens another workstation page."""
    has = set(by_role)
    both = {'genotype', 'phenotype'} <= has
    items = [
        {'id': 'gwas', 'runnable': both and not blocking, 'where': 'here', 'needs': ['genotype', 'phenotype'],
         'label': 'Genome-wide association scan (GLM)', 'label_zh': '全基因组关联扫描（GLM）'},
        {'id': 'trait_profile', 'runnable': 'phenotype' in has, 'where': 'here', 'needs': ['phenotype'],
         'label': 'Trait distributions and extreme values', 'label_zh': '性状分布与极端值'},
        {'id': 'structure', 'runnable': 'genotype' in has, 'where': 'here', 'needs': ['genotype'],
         'label': 'Population structure (Tracy-Widom test, principal components)', 'label_zh': '群体结构（Tracy-Widom 检验、主成分）'},
        {'id': 'effect_analysis', 'runnable': both, 'where': 'view:data', 'needs': ['genotype', 'phenotype'],
         'label': 'Effect estimation', 'label_zh': '效应估计'},
        {'id': 'gwas_summary_import', 'runnable': 'gwas_summary' in has, 'where': 'view:gwas', 'needs': ['gwas_summary'],
         'label': 'Posterior effects from GWAS summary statistics', 'label_zh': '基于 GWAS 汇总统计的后验效应'},
        {'id': 'allele_time_series', 'runnable': 'allele_time_series' in has, 'where': 'method:bayesian_selection',
         'needs': ['allele_time_series'], 'label': 'Selection inference from allele frequency time series',
         'label_zh': '等位频率时间序列的选择推断'},
        {'id': 'allele_counts', 'runnable': 'allele_counts' in has, 'where': 'method:paired_allelic_balance',
         'needs': ['allele_counts'], 'label': 'Allele-specific expression balance', 'label_zh': '等位特异表达平衡'},
        {'id': 'molecular_qtl', 'runnable': 'molecular_qtl_summary' in has, 'where': 'method:regional_colocalization',
         'needs': ['molecular_qtl_summary'], 'label': 'Molecular QTL summaries, one gene per group',
         'label_zh': '分子 QTL 汇总，每个基因一组'},
        {'id': 'gene_annotation', 'runnable': 'annotation' in has, 'where': 'view:genomic', 'needs': ['annotation'],
         'label': 'Gene annotation (GFF3, GTF)', 'label_zh': '基因注释（GFF3、GTF）'},
        {'id': 'gene_sets', 'runnable': bool({'gene_sets', 'gene_list'} & has), 'where': 'method:functional_evidence',
         'needs': ['gene_sets', 'gene_list'], 'label': 'Gene sets and candidate gene lists', 'label_zh': '基因集合与候选基因列表'},
        {'id': 'phylogenetic_tree', 'runnable': 'tree' in has, 'where': 'method:bayesian_phylogeny', 'needs': ['tree'],
         'label': 'Phylogenetic tree (Newick)', 'label_zh': '系统发育树（Newick）'},
        {'id': 'kinship_mlm', 'runnable': {'kinship', 'genotype', 'phenotype'} <= has, 'where': 'view:workflow',
         'needs': ['kinship', 'genotype', 'phenotype'],
         'label': 'Mixed linear model (MLM) with this kinship matrix', 'label_zh': '使用该亲缘关系矩阵的混合线性模型（MLM）'},
    ]
    return [i for i in items if i['runnable'] or set(i['needs']) & has]


# --------------------------------------------------------------------------- normalisation
def _format_value(value):
    if value != value:
        return 'NA'
    if float(value).is_integer():
        return str(int(value))
    return format(value, '.17g')


class _Transposer:
    """Write a markers x samples stream as a samples x markers table using bounded memory."""

    def __init__(self, workdir, sample_ids):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.sample_ids = sample_ids
        self.markers, self.buffer, self.parts = [], [], []

    def add(self, marker, values):
        self.markers.append(marker)
        self.buffer.append(values)
        if len(self.buffer) >= TRANSPOSE_CHUNK:
            self._flush()

    def _flush(self):
        if not self.buffer:
            return
        part = self.workdir / f'part_{len(self.parts):05d}.tsv'
        columns = list(zip(*self.buffer))
        with part.open('w', encoding='utf-8', newline='') as f:
            for row in columns:
                f.write('\t'.join(row))
                f.write('\n')
        self.parts.append(part)
        self.buffer = []

    def finish(self, out_path):
        self._flush()
        handles = [p.open('r', encoding='utf-8') for p in self.parts]
        try:
            with Path(out_path).open('w', encoding='utf-8', newline='') as out:
                out.write('\t'.join(['sample_id', *self.markers]) + '\n')
                for sid in self.sample_ids:
                    pieces = [h.readline().rstrip('\n') for h in handles]
                    out.write(sid + '\t' + '\t'.join(pieces) + '\n')
        finally:
            for h in handles:
                h.close()
            for p in self.parts:
                p.unlink(missing_ok=True)


def _numeric_converter(encoding):
    _, _, (scale, offset), *_ = ENCODINGS[encoding['encoding']]
    identity = scale == 1.0 and offset == 0.0

    def convert(token):
        t = token.strip()
        if _is_missing(t):
            return 'NA'
        if identity:
            float(t)  # validate
            return t
        return _format_value(float(t) * scale + offset)
    return convert


def _nucleotide_counts(calls):
    """Count minor-allele copies for one marker. Returns (values, counted, other, note)."""
    tally = Counter()
    parsed = []
    for token in calls:
        alleles = _nucleotide_alleles(token)
        if alleles is False:
            raise IntakeError('mixed_genotype_tokens', f'Genotype cell {token[:20]!r} is neither a nucleotide call nor missing.')
        parsed.append(alleles)
        if alleles:
            tally.update(alleles)
    if len(tally) == 0:
        return ['NA'] * len(calls), None, None, 'all_missing'
    if len(tally) > 2:
        return ['NA'] * len(calls), None, None, 'multiallelic'
    ranked = sorted(tally.items(), key=lambda kv: (kv[1], kv[0]))
    counted = ranked[0][0]
    other = ranked[1][0] if len(ranked) > 1 else None
    values = ['NA' if a is None else str(a.count(counted)) for a in parsed]
    return values, counted, other, None


def normalise(dataset, outdir, progress=None, case_folding=None):
    """Write canonical genotype/phenotype/covariate/map files for one dataset.

    case_folding=None follows the matching rule chosen in dataset['sample_match'].
    """
    outdir = Path(outdir)
    if case_folding is None:
        case_folding = bool((dataset.get('sample_match') or {}).get('case_folding'))
    outdir.mkdir(parents=True, exist_ok=True)
    files = {c['role']: c for c in dataset['files'] if c['role'] in ('genotype', 'phenotype', 'covariates', 'variant_map')}
    companions = dataset.get('companions', {})
    genotype, phenotype = files['genotype'], files['phenotype']
    declared = dataset.get('missing_codes') or []
    if declared:   # the declared codes read as missing; the originals are not changed
        genotype = dict(genotype, path=declared_missing_copy(genotype['path'], declared, outdir))
        phenotype = dict(phenotype, path=declared_missing_copy(phenotype['path'], declared, outdir))
    report = {'genotype_format': genotype['format'], 'encoding': genotype.get('encoding'), 'excluded_markers': Counter(),
              'declared_missing_codes': list(declared)}
    sources = []
    alleles_rows = []   # (marker, counted allele, other allele)
    map_rows = []       # (marker, chromosome, position) written in the genotype file itself

    def emit(stage, done, total, message):
        if progress:
            progress({'stage': stage, 'completed': int(done), 'total': total, 'message': message})

    geno_out = outdir / 'genotype.tsv'
    enc = genotype.get('encoding') or {}
    fmt, layout = genotype['format'], genotype.get('layout', {})
    nucleotide = enc.get('encoding') == 'nucleotide'
    if fmt == 'vcf':
        sources.append({'role': 'genotype', 'path': Path(genotype['path']), 'name': genotype['name']})
        report['genotype_passthrough'] = 'VCF read directly by the association engine'
        rule = 'vcf'
    elif fmt == 'plink_bed':
        plink_markers = _plink_bed_plan(genotype['path'], companions['plink_bim'], companions['plink_fam'], map_rows, alleles_rows, emit)
        sources.append({'role': 'genotype', 'path': Path(genotype['path']), 'name': genotype['name'], 'format': 'plink_bed',
                        'bim': Path(companions['plink_bim']), 'fam': Path(companions['plink_fam'])})
        report['genotype_passthrough'] = 'PLINK .bed read in place by the association engine (no copy, no text table)'
        enc = _choice('allele_count', False, {'source': 'PLINK .bed'}, [])
        rule = 'plink_bed'
    elif fmt == 'plink_ped':
        _ped_to_table(genotype['path'], companions['plink_map'], geno_out, map_rows, alleles_rows, report, emit)
        enc = _choice('nucleotide', False, {'source': 'PLINK .ped'}, [])
        rule = 'nucleotide'
    elif layout['orientation'] == 'markers_by_samples':
        rows = iter_rows(genotype['path'])
        header = next(rows)
        first = layout['first_value_column']
        samples = header[first:]
        transposer = _Transposer(outdir / '_transpose', samples)
        convert = None if nucleotide else _numeric_converter(enc)
        for k, row in enumerate(rows, 1):
            if len(row) != len(header):
                raise IntakeError('ragged_row', f'{genotype["name"]}: marker row {k + 1} has {len(row)} columns; the header has {len(header)}.')
            marker = row[layout.get('marker_column', 0)]
            cells = row[first:]
            if convert is None:
                values, counted, other, note = _nucleotide_counts(cells)
                if note:
                    report['excluded_markers'][note] += 1
                alleles_rows.append((marker, counted or '', other or ''))
            else:
                values = [convert(c) for c in cells]
            transposer.add(marker, values)
            if 'chromosome_column' in layout and 'position_column' in layout:
                map_rows.append((marker, row[layout['chromosome_column']], row[layout['position_column']]))
            if k % 5000 == 0:
                emit('normalise', k, None, f'Read {k} markers')
        transposer.finish(geno_out)
        rule = 'nucleotide' if nucleotide else 'numeric'
    else:
        _samples_by_markers(genotype, layout, enc, geno_out, alleles_rows, report, emit)
        rule = 'nucleotide' if nucleotide else 'plink_raw' if fmt == 'plink_raw' else 'numeric'
    if fmt not in ('vcf', 'plink_bed'):
        sources.append({'role': 'genotype', 'path': geno_out, 'name': 'genotype.tsv'})
    pheno_out = outdir / 'phenotype.tsv'
    report['phenotype_values_set_missing'] = _write_samples_table(phenotype, pheno_out, kind='phenotype')
    report['phenotype_transform'] = phenotype.get('transform')
    if phenotype.get('transform') == 'log2_cpm':
        report['library_size'] = phenotype.get('library_size_source')
        report['composition_normalisation'] = 'none (no TMM or other composition normalisation)'
    sources.append({'role': 'phenotype', 'path': pheno_out, 'name': 'phenotype.tsv'})
    if 'covariates' in files:
        cov_out = outdir / 'covariates.tsv'
        _write_samples_table(files['covariates'], cov_out, kind='covariates')
        sources.append({'role': 'covariates', 'path': cov_out, 'name': 'covariates.tsv'})
    markers = None if fmt == 'vcf' else plink_markers if fmt == 'plink_bed' else next(iter_rows(geno_out))[1:]
    supplied = files.get('variant_map')
    map_out = outdir / 'variant_map.tsv'
    report['variant_map'] = _write_variant_map(map_out, markers, map_rows, alleles_rows,
                                               supplied['path'] if supplied else None, supplied['name'] if supplied else '')
    if report['variant_map']['rows']:
        sources.append({'role': 'variant_map', 'path': map_out, 'name': 'variant_map.tsv'})
    if alleles_rows:
        with (outdir / 'marker_alleles.tsv').open('w', encoding='utf-8', newline='') as f:
            f.write('marker_id\tcounted_allele\tother_allele\n')
            for row in alleles_rows:
                f.write('\t'.join(row) + '\n')
    if case_folding:
        _fold_ids(sources)
    report['encoding'] = enc
    report['counted_allele_basis'] = rule
    report['counted_allele_rule'] = COUNTED_ALLELE_RULES[rule]
    report['excluded_markers'] = dict(report['excluded_markers'])
    return {'sources': sources, 'report': report, 'engine_encoding': enc.get('engine_encoding', 'dosage'),
            'ploidy': enc.get('ploidy') or 2}


def _coordinate(chromosome, position):
    """A usable (chromosome, position) pair, or ('', '') when either is unknown."""
    chromosome, position = str(chromosome or '').strip(), str(position or '').strip()
    if not chromosome or chromosome.upper() in ('0', 'NA', '.') or not position.isdigit() or int(position) < 1:
        return '', ''
    return chromosome, str(int(position))


def _read_supplied_map(path, name):
    """A user marker map with any of the usual headings (marker/SNP/rs, chr/chrom, pos/bp, ref/alt)."""
    rows = iter_rows(path)
    header = next(rows, None)
    if not header:
        raise IntakeError('empty_file', f'{name} contains no rows.')
    lowered = [h.strip().lower() for h in header]

    def column(options, default=None):
        return next((lowered.index(o) for o in options if o in lowered), default)
    m, c, p = column(MAP_MARKER, 0), column(MAP_CHROM), column(MAP_POS)
    ref, alt = column(('ref',)), column(('alt',))
    effect, other = column(('effect_allele', 'counted_allele')), column(('other_allele',))
    if c is None or p is None:
        raise IntakeError('variant_map_columns', f'{name}: a marker map needs a chromosome and a position column (for example chr and pos).')
    if (ref is None) != (alt is None):
        raise IntakeError('variant_map_columns', f'{name}: give both ref and alt columns, or neither.')
    out = {}
    for n, row in enumerate(rows, 2):
        def get(j):
            return row[j].strip() if j is not None and j < len(row) else ''
        marker = get(m)
        if not marker:
            continue
        if marker in out:
            raise IntakeError('duplicate_markers', f'{name}: marker {marker!r} appears more than once (row {n}).', marker=marker)
        out[marker] = {'chromosome': get(c), 'position': get(p), 'ref': get(ref), 'alt': get(alt),
                       'effect': get(effect), 'other': get(other)}
    return out, ref is not None


def _write_variant_map(out_path, markers, coord_rows, allele_rows, supplied=None, supplied_name=''):
    """Write one canonical variant_map.tsv from the genotype file and an optional user map.

    The genotype file decides the counted allele when it states one (nucleotide calls, PLINK,
    HapMap); a user map supplies coordinates and REF/ALT and may name the effect allele of a
    numeric matrix. Contradictions stop the run instead of flipping the sign of beta silently.
    """
    coords = {m: _coordinate(c, p) for m, c, p in coord_rows}
    alleles = {m: (a or '', o or '') for m, a, o in allele_rows}
    user, has_ref = _read_supplied_map(supplied, supplied_name) if supplied else ({}, False)
    order = list(markers) if markers is not None else list(dict.fromkeys([*coords, *alleles, *user]))
    known = set(order)
    report = {'rows': 0, 'with_coordinates': 0, 'with_counted_allele': 0, 'supplied': bool(supplied),
              'supplied_rows_not_in_genotype': sum(1 for m in user if m not in known),
              'supplied_coordinates_used': 0}
    lines = []
    for marker in order:
        chrom, pos = coords.get(marker, ('', ''))
        effect, other = alleles.get(marker, ('', ''))
        ref = alt = ''
        u = user.get(marker)
        if u:
            user_chrom, user_pos = _coordinate(u['chromosome'], u['position'])
            if user_chrom:
                chrom, pos = user_chrom, user_pos
                report['supplied_coordinates_used'] += 1
            ref, alt = u['ref'], u['alt']
            if u['effect']:
                if effect and effect.upper() != u['effect'].upper():
                    raise IntakeError('counted_allele_conflict',
                                      f'Marker {marker}: the genotype file counts allele {effect}, but the marker map names '
                                      f'{u["effect"]} as the effect allele.',
                                      'Remove the effect_allele column from the map, or check that both files describe the same alleles.',
                                      marker=marker)
                if not effect:
                    effect, other = u['effect'], u['other']
            if ref and alt and effect:
                pair = {ref.upper(), alt.upper()}
                if effect.upper() not in pair or (other and other.upper() not in pair):
                    raise IntakeError('allele_mismatch',
                                      f'Marker {marker}: counted allele {effect} is not one of REF {ref} / ALT {alt} in the marker map.',
                                      'Check the strand and the marker IDs of the map.', marker=marker)
                other = alt if effect.upper() == ref.upper() else ref
        if not (chrom or effect or ref):
            continue
        report['with_coordinates'] += bool(chrom)
        report['with_counted_allele'] += bool(effect)
        lines.append([marker, chrom, pos] + ([ref, alt] if has_ref else []) + [effect, other])
    if lines:
        with Path(out_path).open('w', encoding='utf-8', newline='') as f:
            f.write('\t'.join(['marker_id', 'chromosome', 'position'] + (['ref', 'alt'] if has_ref else []) +
                              ['effect_allele', 'other_allele']) + '\n')
            for line in lines:
                f.write('\t'.join(line) + '\n')
    report['rows'] = len(lines)
    return report


def _samples_by_markers(genotype, layout, enc, out_path, alleles_rows, report, emit):
    path = genotype['path']
    fmt = genotype['format']
    id_col = layout.get('id_column', 0)
    first = layout.get('first_value_column')
    rows = iter_rows(path)
    header = next(rows)
    if first is None:
        value_cols = [j for j in range(len(header)) if j != id_col]
    else:
        value_cols = list(range(first, len(header)))
    markers = [header[j] for j in value_cols]
    if fmt == 'plink_raw':
        # PLINK --recode A names columns <marker>_<counted allele>; with include-alt the other
        # allele follows in brackets: <marker>_<counted>(/<other>).
        names = []
        for m in markers:
            found = re.fullmatch(r'(.+)_([^_()/]+)(?:\(/([^()]+)\))?', m)
            if found:
                names.append(found.group(1))
                alleles_rows.append((found.group(1), found.group(2), found.group(3) or ''))
            else:
                names.append(m)
                alleles_rows.append((m, '', ''))
        markers = names
    if len(set(markers)) != len(markers):
        raise IntakeError('duplicate_markers', f'{genotype["name"]}: marker names are not unique.')
    if enc.get('encoding') == 'nucleotide':
        tallies = [Counter() for _ in value_cols]
        for row in rows:
            for k, j in enumerate(value_cols):
                alleles = _nucleotide_alleles(row[j])
                if alleles:
                    tallies[k].update(alleles)
        counted = []
        for k, tally in enumerate(tallies):
            if len(tally) == 0 or len(tally) > 2:
                counted.append(None)
                report['excluded_markers']['multiallelic' if len(tally) > 2 else 'all_missing'] += 1
                alleles_rows.append((markers[k], '', ''))
            else:
                ranked = sorted(tally.items(), key=lambda kv: (kv[1], kv[0]))
                counted.append(ranked[0][0])
                alleles_rows.append((markers[k], ranked[0][0], ranked[1][0] if len(ranked) > 1 else ''))
        rows = iter_rows(path)
        next(rows)
    convert = None if enc.get('encoding') == 'nucleotide' else _numeric_converter(enc)
    with Path(out_path).open('w', encoding='utf-8', newline='') as f:
        f.write('\t'.join(['sample_id', *markers]) + '\n')
        for n, row in enumerate(rows, 1):
            if len(row) != len(header):
                raise IntakeError('ragged_row', f'{genotype["name"]}: row {n + 1} has {len(row)} columns; the header has {len(header)}.')
            if convert is None:
                out = []
                for k, j in enumerate(value_cols):
                    alleles = _nucleotide_alleles(row[j])
                    if alleles is False:
                        raise IntakeError('mixed_genotype_tokens', f'Genotype cell {row[j][:20]!r} is neither a nucleotide call nor missing.')
                    out.append('NA' if not alleles or counted[k] is None else str(alleles.count(counted[k])))
            else:
                try:
                    out = [convert(row[j]) for j in value_cols]
                except ValueError:
                    bad = next(row[j] for j in value_cols if not _is_missing(row[j]) and not _is_number(row[j]))
                    raise IntakeError('non_numeric_genotype', f'{genotype["name"]}: value {bad[:20]!r} in row {n + 1} is not a number for the chosen coding.',
                                      'Choose another genotype coding or fix the cell.') from None
            f.write(row[id_col] + '\t' + '\t'.join(out) + '\n')
            if n % 500 == 0:
                emit('normalise', n, None, f'Read {n} samples')


def _is_number(token):
    try:
        float(token)
        return True
    except ValueError:
        return False


TRANSFORMS = {
    'log2_cpm': ('expression_counts', 'log2(1 + counts per million), counts per million = count / library size x 1e6; '
                                      'library size = the supplied per-sample library sizes, else the sum over the features '
                                      'in this table; no TMM or other composition normalisation'),
    'm_value': ('methylation_beta', 'M-value log2(beta / (1 - beta)), beta limited to [0.001, 0.999]'),
}
MVALUE_LIMIT = 0.001
METHYLATION_NAME = re.compile(r'cg\d+', re.IGNORECASE)


def _transform_row(numbers, transform, library=None):
    """Convert one sample's trait values (None = missing). Without a supplied library size, it is the row sum."""
    if transform == 'log2_cpm':
        if library is None:
            library = sum(x for x in numbers if x is not None)
        if library <= 0:
            return list(numbers)
        return [None if x is None else math.log2(1.0 + x / library * 1e6) for x in numbers]
    if transform == 'm_value':
        out = []
        for x in numbers:
            if x is None:
                out.append(None)
                continue
            beta = min(max(x, MVALUE_LIMIT), 1.0 - MVALUE_LIMIT)
            out.append(math.log2(beta / (1.0 - beta)))
        return out
    raise IntakeError('unknown_transform', f'Unknown transform {transform!r}.')


def _read_library_sizes(item):
    """Per-sample library sizes from a two-column table (sample_id, library_size) or an inline mapping."""
    if item.get('library_sizes') is not None:
        pairs = list(item['library_sizes'].items())
    else:
        rows = list(iter_rows(item['library_size_file']))
        if not rows or len(rows[0]) < 2:
            raise IntakeError('library_size_invalid', 'The library size file needs two columns: sample_id and library_size.')
        pairs = [(r[0], r[1]) for r in rows[1:] if len(r) >= 2]
    out = {}
    for sid, size in pairs:
        try:
            value = float(size)
        except (TypeError, ValueError):
            raise IntakeError('library_size_invalid', f'Library size {size!r} for {sid!r} is not a number.') from None
        if not math.isfinite(value) or value <= 0:
            raise IntakeError('library_size_invalid', f'Library size for {sid!r} must be a positive number.')
        out[str(sid)] = value
    return out


def _write_samples_table(card, out_path, kind):
    """Write one row per sample; returns how many non-empty, non-numeric cells became NA (with examples)."""
    rows = sample_rows(card)
    header = next(rows)
    id_col = card.get('layout', {}).get('id_column', 0)
    plink = _is_plink_header(header)
    coerced = {'count': 0, 'examples': []}
    transform = card.get('transform') if kind == 'phenotype' else None
    if kind == 'phenotype' and card.get('traits'):
        columns = [t['column'] for t in card['traits']]
    else:
        columns = [j for j in range(len(header)) if j != id_col and not (plink and header[j].lower() in PLINK_SAMPLE_COLUMNS)]
    seen = set()
    with Path(out_path).open('w', encoding='utf-8', newline='') as f:
        f.write('\t'.join(['sample_id', *[header[j] for j in columns]]) + '\n')
        for n, row in enumerate(rows, 2):
            sid = row[id_col] if id_col < len(row) else ''
            if not sid:
                continue
            if sid in seen:
                raise IntakeError('duplicate_sample_id', f'{card["name"]}: sample {sid!r} appears more than once (row {n}).',
                                  'Keep one row per sample, for example the mean or BLUP of replicates.', sample=sid)
            seen.add(sid)
            raw = [row[j] if j < len(row) else '' for j in columns]
            numbers = []
            for k, v in enumerate(raw):
                if _is_missing(v) or (plink and v == '-9'):
                    numbers.append(None)
                elif not _is_number(v):
                    # Not empty but not a number: '<0.5', '12.5*', '1,5'. Written as NA and counted, never silent.
                    numbers.append(None)
                    coerced['count'] += 1
                    if len(coerced['examples']) < 10:
                        coerced['examples'].append({'row': n, 'sample_id': sid, 'trait': header[columns[k]], 'value': v[:40]})
                else:
                    numbers.append(float(v))
            if transform:
                supplied = card.get('library_sizes')
                library = None
                if transform == 'log2_cpm' and supplied is not None:
                    if sid not in supplied:
                        raise IntakeError('library_size_missing', f'{card["name"]}: no library size for sample {sid!r}.',
                                          'Supply a library size for every sample, or remove the library size file.', sample=sid)
                    library = supplied[sid]
                converted = _transform_row(numbers, transform, library)
                values = ['NA' if x is None else _format_value(x) for x in converted]
            else:
                values = [raw[k] if numbers[k] is not None else 'NA' for k in range(len(raw))]
            f.write(sid + '\t' + '\t'.join(values) + '\n')
    return coerced


def id_key(sample_id):
    """Matching key for sample IDs: compatibility characters (full/half width) folded, spacing trimmed, case ignored."""
    return unicodedata.normalize('NFKC', str(sample_id)).strip().casefold()


def _fold_ids(sources):
    """Rewrite sample IDs of non-genotype tables to the genotype spelling (matched with id_key)."""
    geno = next(s for s in sources if s['role'] == 'genotype')
    canonical = {}
    if geno.get('format') == 'plink_bed':
        ids = [row[1] for row in iter_rows(geno['fam'])]
    elif detect_format(geno['path'], geno['name']) == 'vcf':
        ids = vcf_declared_fields(geno['path'])[1] or []
    else:
        rows = iter_rows(geno['path'])
        next(rows)
        ids = [row[0] for row in rows]
    for sid in ids:
        canonical.setdefault(id_key(sid), sid)
    for source in sources:
        if source['role'] not in ('phenotype', 'covariates'):
            continue
        path = Path(source['path'])
        lines = path.read_text(encoding='utf-8').splitlines()
        out = [lines[0]]
        for line in lines[1:]:
            sid, _, rest = line.partition('\t')
            out.append(canonical.get(id_key(sid), sid) + '\t' + rest)
        path.write_text('\n'.join(out) + '\n', encoding='utf-8')


PED_MISSING = {'0', 'N', '.', '-'}


def _plink_allele(code):
    """PLINK writes 0 (or .) for an allele that is not observed."""
    return '' if code in ('0', '.') else code


def _plink_marker_ids(rows, name, chrom_col, id_col, pos_col, allele_cols=()):
    """Variant IDs of a .bim/.map file; a missing ID (.) becomes chromosome:position[:A1:A2]."""
    ids, seen = [], set()
    for r in rows:
        ident = r[id_col]
        if ident in ('.', ''):
            ident = ':'.join([r[chrom_col], r[pos_col], *(r[j] for j in allele_cols)])
        if ident in seen:
            raise IntakeError('duplicate_markers', f'{name}: variant ID {ident!r} appears more than once.',
                              'Give every variant its own ID, for example with plink2 --set-all-var-ids @:#:$r:$a.', marker=ident)
        seen.add(ident)
        ids.append(ident)
    return ids


def _plink_bed_plan(bed, bim, fam, map_rows, alleles_rows, emit):
    """Check a PLINK .bed against its .bim and .fam, and fill the marker map. Returns the variant IDs.

    The genotypes are not converted here: the association engine reads the uploaded .bed in place, so no copy of
    the genotype matrix is written.
    """
    variants = list(iter_rows(bim))
    names = _plink_marker_ids(variants, Path(bim).name, 0, 1, 3, (4, 5))
    n = sum(1 for _ in iter_rows(fam))
    with open(bed, 'rb') as f:
        if f.read(3) != BED_MAGIC:
            raise IntakeError('plink_bed_mode', 'Only SNP-major PLINK .bed files (PLINK 1.9 default) are supported.')
    if Path(bed).stat().st_size < file_bytes(n, len(names)):
        raise IntakeError('plink_bed_truncated', 'The .bed file is shorter than its .bim file describes.')
    for k, (v, marker) in enumerate(zip(variants, names), 1):
        map_rows.append((marker, v[0], v[3]))
        alleles_rows.append((marker, _plink_allele(v[4]), _plink_allele(v[5])))
        if k % 5000 == 0:
            emit('normalise', k, len(variants), f'Read {k} of {len(variants)} markers')
    return names


def _ped_calls(row, markers, name, line):
    """Allele tokens of one .ped row; accepts space- or tab-separated alleles ("A G" in one tab field)."""
    calls = row[6:] if len(row) == 6 + 2 * markers else ' '.join(row[6:]).split()
    if len(calls) != 2 * markers:
        raise IntakeError('ragged_row', f'{name}: row {line} has {len(calls) // 2} genotypes; the .map file lists {markers} markers.')
    return [c.upper() for c in calls]


def _ped_to_table(ped, map_file, out_path, map_rows, alleles_rows, report, emit):
    markers = list(iter_rows(map_file))
    pos_col = 3 if markers and len(markers[0]) >= 4 else 2   # .map has 4 columns, or 3 without the cM column
    names = _plink_marker_ids(markers, Path(map_file).name, 0, 1, pos_col)
    m, name = len(names), Path(ped).name
    tallies = [Counter() for _ in names]
    for line, row in enumerate(iter_rows(ped), 1):
        calls = _ped_calls(row, m, name, line)
        for k in range(m):
            a, b = calls[2 * k], calls[2 * k + 1]
            if a not in PED_MISSING and b not in PED_MISSING:
                tallies[k].update((a, b))
    counted = []
    for k, tally in enumerate(tallies):
        map_rows.append((names[k], markers[k][0], markers[k][pos_col]))
        if len(tally) == 0 or len(tally) > 2:
            counted.append(None)
            report['excluded_markers']['multiallelic' if len(tally) > 2 else 'all_missing'] += 1
            alleles_rows.append((names[k], '', ''))
            continue
        ranked = sorted(tally.items(), key=lambda kv: (kv[1], kv[0]))
        counted.append(ranked[0][0])
        alleles_rows.append((names[k], ranked[0][0], ranked[1][0] if len(ranked) > 1 else ''))
    with Path(out_path).open('w', encoding='utf-8', newline='') as f:
        f.write('\t'.join(['sample_id', *names]) + '\n')
        for n, row in enumerate(iter_rows(ped), 1):
            calls = _ped_calls(row, m, name, n)
            out = []
            for k in range(m):
                a, b = calls[2 * k], calls[2 * k + 1]
                if a in PED_MISSING or b in PED_MISSING or counted[k] is None:
                    out.append('NA')
                else:
                    out.append(str((a == counted[k]) + (b == counted[k])))
            f.write(row[1] + '\t' + '\t'.join(out) + '\n')
            if n % 500 == 0:
                emit('normalise', n, None, f'Read {n} samples')


# --------------------------------------------------------------------------- equally spaced reading
def spaced_indices(total, k):
    """Up to k indices spread evenly over range(total), first and last included."""
    total, k = int(total), int(k)
    if total <= k:
        return list(range(total))
    if k <= 1:
        return [0][:k]
    return sorted(set(np.linspace(0, total - 1, k).round().astype(int).tolist()))


def _compression(path):
    with Path(path).open('rb') as f:
        head = f.read(16)
    if head[:2] != b'\x1f\x8b':
        return 'plain'
    if len(head) >= 14 and head[3] & 4 and head[12:14] == b'BC':
        return 'bgzf'   # blocked gzip (bgzip, tabix): each block can be decompressed on its own
    return 'gzip'


def spaced_lines(path, k, keep, parse):
    """Parse up to k data lines taken at evenly spaced places through a text file.

    keep(line) says whether a line is a data line (headers and comments are skipped);
    parse(line) returns a record or None to drop that line. Plain files up to
    SEEK_SAMPLING_BYTES and ordinary gzip files are read twice: once to count the data lines,
    once to parse the lines at spaced_indices(count, k), the same rule used for the columns
    of a samples x markers table, so both orientations select the same markers. Larger plain
    files and BGZF files are read at k evenly spaced byte offsets, so a profile of a very
    large file does not read it all. Returns (records in file order, selection receipt).
    """
    compression = _compression(path)
    size = Path(path).stat().st_size
    if compression == 'gzip' or size <= SEEK_SAMPLING_BYTES:
        with _text(path) as f:
            count = sum(1 for line in f if keep(line))
        wanted = set(spaced_indices(count, k))
        records, index = [], 0
        with _text(path) as f:
            for line in f:
                if not keep(line):
                    continue
                if index in wanted:
                    record = parse(line)
                    if record is not None:
                        records.append(record)
                index += 1
        return records, {'method': 'evenly spaced data lines', 'data_lines': count, 'lines_read': len(wanted)}
    records, seen, previous, taken = [], set(), None, 0
    with Path(path).open('rb') as raw:
        for i in range(k):
            anchor = _anchor(raw, size * i // k, compression)
            if anchor is None:
                continue
            # Several offsets inside one BGZF block share its start: take the following lines.
            taken = taken + 1 if anchor == previous else 0
            previous = anchor
            line = _line_at(raw, anchor, compression, keep, skip=taken)
            if line is None:
                continue
            key = hashlib.sha1(line.encode('utf-8', 'replace')).digest()
            if key in seen:
                continue
            seen.add(key)
            record = parse(line)
            if record is not None:
                records.append(record)
    return records, {'method': 'evenly spaced byte offsets', 'file_bytes': size, 'offsets': k,
                     'compression': compression, 'lines_read': len(seen)}


def _anchor(raw, offset, compression):
    """Where reading starts for a byte offset: the offset itself, or the next BGZF block start."""
    if compression != 'bgzf':
        return offset
    raw.seek(offset)
    window = raw.read(1 << 17)
    start = 0
    while True:
        start = window.find(b'\x1f\x8b\x08\x04', start)
        if start < 0 or start + 14 > len(window):
            return None
        if window[start + 12:start + 14] == b'BC':
            return offset + start
        start += 1


def _line_at(raw, anchor, compression, keep, skip=0, limit=1_000_000):
    """The (skip+1)-th complete data line after an anchor from _anchor()."""
    raw.seek(anchor)
    stream = gzip.GzipFile(fileobj=raw, mode='rb') if compression == 'bgzf' else raw
    found = 0
    try:
        if anchor > 0:
            stream.readline()   # the line in progress at the anchor is incomplete
        for _ in range(limit):
            line = stream.readline()
            if not line:
                return None
            text = line.decode('utf-8-sig', 'replace')
            if keep(text):
                if found == skip:
                    return text
                found += 1
    except (OSError, EOFError, zlib.error):
        return None
    return None


def vcf_genotypes(path, sample_ids=None, max_markers=10000, field='GT', ploidy=2):
    """Evenly spaced biallelic VCF records as a samples x markers array (NaN = missing).

    Uses the association engine's own GT/DS rules (same missing calls, same exclusion of
    non-ACGTN or multiallelic records), so components describe the genotypes that are tested.
    Returns (sample ids, array, receipt).
    """
    from .association import GT, MISSING as ENGINE_MISSING, _dosage_token, _gt_dosage
    _, samples = vcf_declared_fields(path)
    if samples is None:
        raise IntakeError('vcf_without_header', 'The VCF has no #CHROM header line.')
    wanted = set(sample_ids) if sample_ids is not None else None
    columns = [j for j, s in enumerate(samples) if wanted is None or s in wanted]
    ids = [samples[j] for j in columns]

    def keep(line):
        return bool(line.strip()) and not line.startswith('#')

    def parse(line):
        cells = line.rstrip('\r\n').split('\t')
        if len(cells) != len(samples) + 9:
            return None
        ref, alt = cells[3], cells[4]
        if not ref or not alt or any(x not in 'ACGTNacgtn' for x in ref + alt):
            return None
        keys = cells[8].split(':')
        if field not in keys:
            return None
        at = keys.index(field)
        out = np.full(len(columns), np.nan, dtype=np.float32)
        for k, j in enumerate(columns):
            parts = cells[9 + j].split(':', at + 1)
            token = parts[at] if len(parts) > at else '.'
            if field == 'GT':
                dosage = GT.get(token) if ploidy == 2 else None
                if dosage is None:
                    dosage, _ = _gt_dosage(token, ploidy)
                if dosage >= 0:
                    out[k] = dosage
            elif token.strip().lower() not in ENGINE_MISSING:
                value, reason = _dosage_token(token, ploidy)
                if not reason:
                    out[k] = value
        return out
    records, receipt = spaced_lines(path, max_markers, keep, parse)
    x = np.array(records, dtype=np.float64).T if records else np.zeros((len(ids), 0))
    receipt.update(field=field, markers_used=int(x.shape[1]))
    return ids, x, receipt


# --------------------------------------------------------------------------- population structure
def top_components(ids, x, k):
    """Top-k principal components of standardised genotypes (Price et al., 2006, Nat Genet 38:904).

    x: samples x markers with NaN for missing; missing values take the marker mean.
    Returns (scores[n, k], explained_variance_ratio[k], markers_with_variation).
    """
    x = np.asarray(x, dtype=np.float64)
    if x.shape[0] < 3 or x.shape[1] < 2:
        return np.zeros((len(ids), 0)), np.zeros(0), 0
    with np.errstate(invalid='ignore'):
        mean = np.nanmean(x, axis=0)
    usable = np.isfinite(mean)
    x, mean = x[:, usable], mean[usable]
    x = np.where(np.isnan(x), mean, x) - mean
    sd = x.std(axis=0)
    keep = sd > 0
    z = x[:, keep] / sd[keep]
    if z.shape[1] < 2:
        return np.zeros((len(ids), 0)), np.zeros(0), int(z.shape[1])
    grm = z @ z.T / max(1, z.shape[1])
    values, vectors = np.linalg.eigh(grm)
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    k = int(max(0, min(k, len(ids) - 2, z.shape[1])))
    vectors = vectors[:, :k]
    # Deterministic sign: the largest-magnitude entry of each component is positive.
    signs = np.sign(vectors[np.argmax(np.abs(vectors), axis=0), np.arange(k)])
    vectors = vectors * np.where(signs == 0, 1, signs)
    scores = vectors * np.sqrt(np.clip(values[:k], 0, None))
    total = values[values > 0].sum()
    ratio = values[:k] / total if total > 0 else np.zeros(k)
    return scores, ratio, int(z.shape[1])


def principal_components(genotype_tsv, sample_ids, k, max_markers=10000, receipt=None):
    """Top-k principal components from a canonical samples x markers genotype.tsv.

    Uses up to `max_markers` markers spread evenly over the whole file (first and last
    included). Returns (ids, scores[n, k], explained_variance_ratio[k]); `receipt`, when
    given, is filled with the markers available and used.
    """
    rows = iter_rows(genotype_tsv)
    header = next(rows)
    m = len(header) - 1
    columns = [j + 1 for j in spaced_indices(m, max_markers)]
    wanted = set(sample_ids)
    ids, data = [], []
    for row in rows:
        if row[0] not in wanted:
            continue
        ids.append(row[0])
        data.append(np.asarray([float('nan') if _is_missing(row[j]) else float(row[j]) for j in columns], dtype=np.float64))
    x = np.vstack(data) if data else np.empty((0, len(columns)))
    scores, ratio, varying = top_components(ids, x, k)
    if receipt is not None:
        receipt.update(markers_available=m, markers_read=len(columns), markers_with_variation=varying,
                       selection='evenly spaced columns of the canonical genotype table', samples=len(ids))
    return ids, scores, ratio


def principal_components_plink(source, sample_ids, k, max_markers=10000, receipt=None):
    """Top-k principal components from a PLINK .bed read in place: the samples and spaced variants that
    principal_components takes from the canonical table. Values are copies of A1, NaN for missing.
    """
    samples = [row[1] for row in iter_rows(source['fam'])]
    m = sum(1 for _ in iter_rows(source['bim']))
    columns = spaced_indices(m, max_markers)
    wanted = set(sample_ids)
    picked = [j for j, sid in enumerate(samples) if sid in wanted]
    ids = [samples[j] for j in picked]
    x = BedStore(source['path'], len(samples), m).dosages(picked, columns) if picked else np.empty((0, len(columns)))
    scores, ratio, varying = top_components(ids, x, k)
    if receipt is not None:
        receipt.update(markers_available=m, markers_read=len(columns), markers_with_variation=varying,
                       selection='evenly spaced variants of the PLINK .bed (the same selection as the canonical genotype table)',
                       samples=len(ids))
    return ids, scores, ratio


def write_covariates(path, ids, scores, existing=None):
    """Write PC1..PCk, merged with an existing covariate table when present."""
    extra_header, extra = [], {}
    if existing is not None and Path(existing).exists():
        rows = iter_rows(existing)
        extra_header = next(rows)[1:]
        extra = {r[0]: r[1:] for r in rows}
    with Path(path).open('w', encoding='utf-8', newline='') as f:
        names = [f'PC{i + 1}' for i in range(scores.shape[1])]
        f.write('\t'.join(['sample_id', *extra_header, *names]) + '\n')
        for sid, row in zip(ids, scores):
            if extra_header and sid not in extra:
                continue
            # 10 significant digits: far below the sampling error of a component score,
            # and the same file on every machine and thread count.
            f.write('\t'.join([sid, *extra.get(sid, []), *(format(v, '.10g') for v in row)]) + '\n')


MERGEABLE = ('genotype', 'phenotype', 'covariates', 'variant_map')


def merge_files(records, role, out_dir):
    """Combine several files declared with the same role into one file.

    genotype     VCFs with the same samples are concatenated; tables with one row per
                 marker are stacked; tables with one row per sample are joined on sample ID
    phenotype    joined on sample ID (outer join; clashing trait names get the file name)
    covariates   as phenotype
    variant_map  rows stacked under one header
    Returns a record for the combined file plus a short report.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(''.join(sorted(r['sha256'] for r in records)).encode()).hexdigest()[:16]
    names = [r['name'] for r in records]
    report = {'role': role, 'files': names}
    formats = {detect_format(r['path'], r['name']) for r in records}
    if role == 'genotype' and formats == {'vcf'}:
        out = out_dir / f'merged_{digest}.vcf'
        header_samples = None
        with out.open('w', encoding='utf-8', newline='') as target:
            for i, r in enumerate(records):
                with _text(r['path']) as f:
                    for line in f:
                        if line.startswith('##'):
                            if i == 0:
                                target.write(line)
                            continue
                        if line.startswith('#CHROM'):
                            samples = line.rstrip('\n').split('\t')[9:]
                            if header_samples is None:
                                header_samples = samples
                                target.write(line)
                            elif samples != header_samples:
                                raise IntakeError('vcf_samples_differ', f'{r["name"]} has different samples from {records[0]["name"]}; '
                                                  'VCFs can be combined only when they list the same samples in the same order.')
                            continue
                        target.write(line)
        report['method'] = 'VCF records concatenated'
    elif role == 'variant_map' or (role == 'genotype' and all(
            _genotype_layout(describe(r['path'], r['name']), r['path'], set()).get('orientation') == 'markers_by_samples'
            for r in records if detect_format(r['path'], r['name']) in ('table', 'hapmap'))) and formats <= {'table', 'hapmap'}:
        out = out_dir / f'merged_{digest}.tsv'
        header = None
        with out.open('w', encoding='utf-8', newline='') as target:
            for r in records:
                rows = iter_rows(r['path'])
                h = next(rows)
                if header is None:
                    header = h
                    target.write('\t'.join(h) + '\n')
                elif h != header:
                    raise IntakeError('headers_differ', f'{r["name"]} has different columns from {records[0]["name"]}; '
                                      'files stacked row by row need the same header.')
                for row in rows:
                    target.write('\t'.join(row) + '\n')
        report['method'] = 'rows stacked under one header'
    elif formats <= {'table', 'plink_raw'}:
        out = out_dir / f'merged_{digest}.tsv'
        tables, order = [], []
        for r in records:
            rows = list(iter_rows(r['path']))
            header, body = rows[0], rows[1:]
            id_col = _id_column(header, body)
            columns = [j for j in range(len(header)) if j != id_col]
            values = {}
            for row in body:
                sid = row[id_col] if id_col < len(row) else ''
                if sid:
                    if sid in values:
                        raise IntakeError('duplicate_sample_id', f'{r["name"]}: sample {sid!r} appears more than once.', sample=sid)
                    values[sid] = [row[j] if j < len(row) else '' for j in columns]
                    if sid not in order:
                        order.append(sid)
            tables.append((Path(r['name']).stem, [header[j] for j in columns], values))
        seen, merged_header = set(), []
        for stem, cols, _ in tables:
            for c in cols:
                name = c if c not in seen else f'{stem}_{c}'
                seen.add(name)
                merged_header.append(name)
        ids = order if role != 'genotype' else [s for s in order if all(s in t[2] for t in tables)]
        with out.open('w', encoding='utf-8', newline='') as target:
            target.write('\t'.join(['sample_id', *merged_header]) + '\n')
            for sid in ids:
                cells = []
                for _, cols, values in tables:
                    cells.extend(values.get(sid, ['NA'] * len(cols)))
                target.write(sid + '\t' + '\t'.join(c if c != '' else 'NA' for c in cells) + '\n')
        report['method'] = 'joined on sample ID' + (' (samples present in every file)' if role == 'genotype' else ' (all samples kept)')
        report['samples'] = len(ids)
        if role == 'genotype':
            report['samples_dropped'] = len(order) - len(ids)
    else:
        raise IntakeError('cannot_merge', f'Files of formats {", ".join(sorted(formats))} cannot be combined for {role}. '
                          'Convert them to one format first, or upload one file.', role=role)
    record = {'upload_id': 'merged' + digest + '0' * (26 - len(digest)), 'path': out,
              'name': f'{len(records)} {role} files combined', 'sha256': sha256(out), 'role': role, 'merge_report': report}
    return record


def dataset_key(files, plan):
    """Idempotency key: identical inputs and settings map to the same run."""
    material = {'files': sorted((f.get('role', ''), f.get('sha256', '')) for f in files), 'plan': plan,
                'core_version': CORE_VERSION, 'core_fingerprint': core_fingerprint()}
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode('utf-8')).hexdigest()

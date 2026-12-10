"""Explicit coordinate harmonization, unphased dosage LD and interval annotation."""
from __future__ import annotations
import csv, gzip, hashlib, io, json, math, re, zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import unquote

VERSION='1.0.0'
DENSE_MAX_VARIANTS=100000
DENSE_MAX_CELLS=5000000
DENSE_MAX_TEXT_BYTES=512*1024**2
DENSE_MAX_LINE_BYTES=32*1024**2
DENSE_MAX_XLSX_MEMBER_BYTES=384*1024**2
DENSE_MAX_XLSX_MEMBERS=4096
DENSE_MAX_SOURCE_RECORDS=250000
DENSE_MAX_METADATA_BYTES=16*1024**2
DENSE_MAX_PREVIEW_BYTES=8*1024**2

def _dense_text_lines(path):
    """Bound decompressed bytes before allocating/decoding a physical line."""
    with Path(path).open('rb') as raw:
        compressed=raw.read(2)==b'\x1f\x8b';raw.seek(0)
        with gzip.GzipFile(fileobj=raw,mode='rb') if compressed else raw as stream:
            total=0;first=True
            while True:
                # The extra byte detects the boundary without reading the rest
                # of a pathological compressed line or a complete source file.
                remaining=DENSE_MAX_TEXT_BYTES-total
                chunk=stream.readline(min(DENSE_MAX_LINE_BYTES,remaining)+1)
                if not chunk:break
                if len(chunk)>DENSE_MAX_LINE_BYTES:
                    raise ValueError(f'Dense genotype text line exceeds the {DENSE_MAX_LINE_BYTES:,} decompressed-byte resource budget; shorten the row or use blockwise GLM.')
                total+=len(chunk)
                if total>DENSE_MAX_TEXT_BYTES:
                    raise ValueError(f'Dense genotype text exceeds the {DENSE_MAX_TEXT_BYTES:,} decompressed-byte resource budget; use blockwise GLM or a declared regional dataset.')
                yield chunk.decode('utf-8-sig' if first else 'utf-8')
                first=False

def _dense_xlsx_preflight(path):
    # read_only worksheets do not make sharedStrings/styles streaming. Inspect
    # declared ZIP expansion before openpyxl loads these members into memory.
    with zipfile.ZipFile(path) as archive:
        members=archive.infolist()
        if len(members)>DENSE_MAX_XLSX_MEMBERS:
            raise ValueError(f'Genotype XLSX exceeds the {DENSE_MAX_XLSX_MEMBERS:,} archive-member resource budget.')
        if len({member.filename for member in members})!=len(members):
            raise ValueError('Genotype XLSX contains duplicate archive member names.')
        total=0
        for member in members:
            if member.flag_bits&1:raise ValueError('Encrypted XLSX archive members are not supported.')
            if member.file_size>DENSE_MAX_XLSX_MEMBER_BYTES:
                raise ValueError(f'Genotype XLSX member exceeds the {DENSE_MAX_XLSX_MEMBER_BYTES:,} decompressed-byte resource budget; save the table as TSV.')
            total+=member.file_size
            if total>DENSE_MAX_TEXT_BYTES:
                raise ValueError(f'Genotype XLSX exceeds the {DENSE_MAX_TEXT_BYTES:,} total decompressed-byte resource budget; save the table as TSV.')
        dimensions={}
        for member in members:
            if member.filename.lower().endswith('.xml'):
                with archive.open(member) as stream:
                    result=_dense_xlsx_dimensions(stream)
                if result is not None:dimensions[member.filename.lstrip('/')]=result
        return dimensions

def _dense_xlsx_dimensions(stream):
    """Check actual worksheet coordinates without constructing its empty grid."""
    namespace='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    bounds=None;stack=[];rows=0;cells=0;actual_row=0;actual_col=0;current_row=0;previous_col=0
    def coordinate(value):
        match=re.fullmatch(r'([A-Z]{1,3})([1-9][0-9]{0,6})',value or '')
        if not match:raise ValueError('Genotype XLSX contains an invalid cell coordinate.')
        col=0
        for char in match[1]:col=col*26+ord(char)-64
        row=int(match[2])
        if col>16384 or row>1048576:raise ValueError('Genotype XLSX cell coordinate exceeds the Excel grid.')
        return row,col
    try:
        for event,element in ET.iterparse(stream,events=('start','end')):
            if event=='start':
                if not stack and element.tag!=namespace+'worksheet':return None
                stack.append(element)
                if element.tag==namespace+'dimension':
                    if bounds is not None:raise ValueError('Genotype XLSX repeats its worksheet dimension.')
                    if rows:raise ValueError('Genotype XLSX dimension must precede its worksheet rows.')
                    parts=element.get('ref','').split(':')
                    if len(parts) not in (1,2):raise ValueError('Genotype XLSX has an invalid worksheet dimension.')
                    low=coordinate(parts[0]);high=coordinate(parts[-1])
                    if any(a>b for a,b in zip(low,high)):raise ValueError('Genotype XLSX has a reversed worksheet dimension.')
                    bounds=(*low,*high)
                    if max(1,high[0]-1)*max(1,high[1]-1)>DENSE_MAX_CELLS:
                        raise ValueError(f'Genotype XLSX declared worksheet range exceeds the {DENSE_MAX_CELLS:,} cell resource budget; save only the used table range or use TSV.')
                elif element.tag in (namespace+'row',namespace+'c'):
                    if element.tag==namespace+'row':
                        value=element.get('r','')
                        if not re.fullmatch(r'[1-9][0-9]{0,6}',value):raise ValueError('Genotype XLSX contains an invalid row coordinate.')
                        row=int(value);rows+=1
                        if row>1048576 or row<=current_row:raise ValueError('Genotype XLSX row coordinates must be unique, ordered and within the Excel grid.')
                        current_row=row;previous_col=0;actual_row=max(actual_row,row)
                        if bounds and (not bounds[0]<=row<=bounds[2] or rows>bounds[2]-bounds[0]+1):
                            raise ValueError('Genotype XLSX actual rows exceed the declared worksheet dimension; resave the complete table to prevent truncated samples.')
                    else:
                        row,col=coordinate(element.get('r'));cells+=1
                        if row!=current_row or col<=previous_col:raise ValueError('Genotype XLSX cell coordinates must follow their containing row without duplicates.')
                        previous_col=col;actual_col=max(actual_col,col)
                        if bounds and (not(bounds[0]<=row<=bounds[2] and bounds[1]<=col<=bounds[3]) or cells>(bounds[2]-bounds[0]+1)*(bounds[3]-bounds[1]+1)):
                            raise ValueError('Genotype XLSX actual cells exceed the declared worksheet dimension; resave the complete table to prevent truncated samples or markers.')
                    if max(1,actual_row-1)*max(1,actual_col-1)>DENSE_MAX_CELLS:
                        raise ValueError(f'Genotype XLSX actual worksheet range exceeds the {DENSE_MAX_CELLS:,} cell resource budget; save the selected table range as TSV.')
            else:
                # Clearing values alone retains empty children. Remove them
                # from their parent too, so XML memory stays bounded by depth.
                stack.pop()
                if stack:stack[-1].remove(element)
                element.clear()
    except ET.ParseError as error:
        raise ValueError('Genotype XLSX worksheet XML is malformed.') from error
    # Valid streaming XLSX writers omit dimension. Its actual ordered XML
    # coordinates provide a verified bound without guessing or dropping rows.
    return bounds or (1,1,max(1,actual_row),max(1,actual_col))

def _dense_budget(samples,markers,max_variants=None):
    """Execution bounds for list-backed genotypes, not a biological filter."""
    limit=DENSE_MAX_VARIANTS if max_variants is None else min(DENSE_MAX_VARIANTS,max_variants)
    if markers>limit:
        raise ValueError(f'Dense genotype input exceeds the {limit:,} variant resource budget. '
                         'Use blockwise GLM or prepare a declared regional dataset; no variants are sampled.')
    if samples*markers>DENSE_MAX_CELLS:
        raise ValueError(f'Dense genotype input exceeds the {DENSE_MAX_CELLS:,} sample × variant cell resource budget. '
                         'Use blockwise GLM or prepare a declared regional dataset; the source file is retained.')

def _dense_rows(path):
    """Stream one delimited/XLSX row; never decode a complete dosage table."""
    p=Path(path)
    if p.suffix.lower()=='.xlsx':
        checked_dimensions=_dense_xlsx_preflight(p)
        import openpyxl
        wb=openpyxl.load_workbook(p,read_only=True,data_only=False)
        try:
            if len(wb.worksheets)!=1:raise ValueError('Genotype XLSX must contain one worksheet.')
            sheet=wb.worksheets[0]
            part=str(getattr(sheet,'_worksheet_path','')).lstrip('/')
            if part not in checked_dimensions:
                raise ValueError('Genotype XLSX worksheet coordinates could not be verified; resave the used table range as TSV or a new XLSX.')
            _,_,row_n,column_n=checked_dimensions[part]
            # A tiny ZIP can advertise the entire Excel grid. read_only still
            # expands missing cells/rows when iter_rows follows that dimension.
            if max(1,row_n-1)*max(1,column_n-1)>DENSE_MAX_CELLS:
                raise ValueError(f'Genotype XLSX declared worksheet range exceeds the {DENSE_MAX_CELLS:,} cell resource budget; save only the used table range or use TSV.')
            for row in sheet.iter_rows(min_row=1,min_col=1,max_row=row_n,max_col=column_n):
                if any(c.data_type=='f' for c in row):raise ValueError('Genotype input cannot contain Excel formulas; save calculated values first.')
                values=['' if c.value is None else str(c.value).strip() for c in row]
                if any(values):yield values
        finally:wb.close()
        return
    if p.suffix.lower()=='.xls':raise ValueError('Save legacy XLS genotype tables as XLSX, TSV or CSV.')
    with closing(_dense_text_lines(p)) as stream:
        first=next((line for line in stream if line.strip()),None)
        if first is None:return
        sep='\t' if '\t' in first else ',' if ',' in first else ';' if ';' in first else None
        from itertools import chain
        lines=chain([first],stream)
        record_bytes=0
        def record_lines():
            nonlocal record_bytes
            for line in lines:
                record_bytes+=len(line.encode('utf-8'))
                if record_bytes>DENSE_MAX_LINE_BYTES:
                    raise ValueError(f'Dense genotype CSV record exceeds the {DENSE_MAX_LINE_BYTES:,} decompressed-byte resource budget, including quoted continuation lines.')
                yield line
        # Bound a quoted multi-line record as well as each physical line. Do
        # not mutate process-global csv.field_size_limit in this threaded app.
        rows=csv.reader(record_lines(),delimiter=sep) if sep else (re.split(r'\s+',line.strip()) for line in lines if line.strip())
        try:
            for row in rows:
                record_bytes=0
                values=[value.strip() for value in row]
                if any(values):yield values
        except csv.Error as error:
            raise ValueError('Genotype CSV syntax or field-size limit: '+str(error)) from error

def _dense_header(iterator,label):
    header=next(iterator,None)
    if not header:raise ValueError(label+' table is empty.')
    if any(not name for name in header) or len(set(header))!=len(header):
        raise ValueError(label+' column names must be non-empty and unique.')
    return header
REFERENCES=[
 {'title':'NCBI GFF3 annotation specification','url':'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/file-formats/annotation-files/about-ncbi-gff3/'},
 {'title':'NCBI assembly sequence report','url':'https://www.ncbi.nlm.nih.gov/datasets/docs/v2/reference-docs/data-reports/genome-sequence/'},
 {'title':'VCF specification','url':'https://samtools.github.io/hts-specs/VCFv4.5.pdf'},
 {'title':'PLINK 2 linkage disequilibrium','url':'https://www.cog-genomics.org/plink/2.0/ld'},
 {'title':'BED coordinates','url':'https://genome.ucsc.edu/FAQ/FAQformat.html#format1'}]

def _text(path):
    p=Path(path)
    with p.open('rb') as f:gz=f.read(2)==b'\x1f\x8b'
    return gzip.open(p,'rt',encoding='utf-8-sig') if gz else p.open('r',encoding='utf-8-sig')
def _sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def _integer(x,label,minimum=1):
    try:v=int(str(x))
    except (ValueError,TypeError):raise ValueError(label+' must be an integer.')
    if v<minimum:raise ValueError(label+f' must be >= {minimum}.')
    return v

def classify_source(path):
    p=Path(path);name=p.name.lower();metadata={}
    with p.open('rb') as probe:magic=probe.read(16)
    if name.endswith(('.xlsx','.xls')):
        kind='spreadsheet';metadata['roles']=['phenotype','covariates','kinship'];metadata['reader']='xlrd' if name.endswith('.xls') else 'openpyxl';metadata['normalization_required']=name.endswith('.xls')
    elif name.endswith('.zip') or magic.startswith(b'PK\x03\x04'):
        from ncbi_reference import inspect_ncbi_package
        try:
            metadata=inspect_ncbi_package(p);kind='ncbi_reference'
        except ValueError as exc:
            kind='classified_unsupported';metadata={'format':'ZIP','reason':str(exc)}
    elif name.endswith(('sequence_report.jsonl','sequence_report.jsonl.gz')):
        from ncbi_reference import parse_sequence_report
        report=parse_sequence_report(p);kind='sequence_report'
        metadata={'assembly_accession':report['metadata']['Assembly accession'],'sequence_count':len(report['rows']),'ambiguous_aliases':report['ambiguous']}
    elif name.endswith(('.bam','.cram','.sam','.sam.gz')) or magic.startswith((b'CRAM',b'BAM\x01')):
        kind='read_alignment';metadata['format']=next((x for x in ('bam','cram','sam') if '.'+x in name),'alignment')
    elif name.endswith(('.bcf','.bcf.gz')) or magic.startswith(b'BCF'):
        kind='bcf';metadata['conversion_required']='export a genotype VCF with an appropriate BCF reader'
    elif name.endswith(('.fastq','.fq','.fastq.gz','.fq.gz')):
        kind='fastq';metadata['purpose']='sequence reads; upstream mapping and genotype calling required'
    elif name.endswith(('.hapmap','.hapmap.txt','.hapmap.txt.gz','.hmp.txt','.hmp.txt.gz')):
        kind='hapmap';metadata['conversion_required']='convert allele calls to a genotype VCF or an explicitly coded dosage matrix'
    elif name.endswith(('.bgen','.bgi','.pvar.zst')):
        kind='classified_unsupported';metadata['format']=name.rsplit('.',1)[-1]
    elif name.endswith(('.bim','.fam','.pgen','.pvar','.psam')) or (name.endswith('.bed') and magic[:2]==b'\x6c\x1b'):
        kind='plink_component'
    else:
        try:
            with closing(_dense_text_lines(p)) as f:
                sample=[];preview_bytes=0
                for _,line in zip(range(100),f):
                    size=len(line.encode('utf-8'))
                    if sample and preview_bytes+size>DENSE_MAX_PREVIEW_BYTES:break
                    sample.append(line.rstrip('\r\n'));preview_bytes+=size
                    # A sequence can be a long unwrapped physical line. Its
                    # preceding FASTA identifier already determines the format.
                    if line.startswith('>'):break
        except UnicodeDecodeError:
            return {'name':p.name,'kind':'binary_unknown','bytes':p.stat().st_size,'sha256':_sha(p),'metadata':{'format':'unrecognized binary'},'processing_status':'classified_unsupported','supported':False}
        joined='\n'.join(sample);first=next((l for l in sample if l.strip()),'')
        delimiter='\t' if '\t' in first else ','
        header=next(csv.reader([first],delimiter=delimiter),[])
        if first.startswith('##fileformat=VCF') or any(x.startswith('#CHROM\tPOS\t') for x in sample):kind='vcf'
        elif first.startswith('>'):kind='fasta'
        elif first.startswith('@') and len(sample)>=3 and sample[2].startswith('+'):kind='fastq'
        elif first.startswith('rs#\talleles\t'):kind='hapmap'
        elif any('Sequence-Name' in x and 'GenBank-Accn' in x for x in sample):kind='assembly_report'
        elif '##gff-version' in joined or any(len(x.split('\t'))==9 and '=' in x.split('\t')[-1] for x in sample if not x.startswith('#')):kind='gff3'
        elif any(len(x.split('\t'))==9 and 'gene_id ' in x.split('\t')[-1] for x in sample if not x.startswith('#')):kind='gtf'
        elif first.lstrip('#').split('\t')[0]=='feature' and 'genomic_accession' in first:kind='feature_table'
        elif name.endswith(('.bed.tsv','.bed')):kind='bed_annotation'
        elif all(x in header for x in ('marker_id','chromosome','position')):kind='variant_map'
        elif header and header[0] in ('sample_id','Sample','IID','marker_id'):kind='dosage_matrix';metadata['orientation']='markers_rows' if header[0]=='marker_id' else 'samples_rows'
        else:kind='table_or_unknown'
    unsupported=kind in ('fastq','read_alignment','bcf','hapmap','classified_unsupported','binary_unknown')
    status='classified_unsupported' if unsupported else 'reference_only' if kind=='fasta' else 'role_required' if kind in ('spreadsheet','table_or_unknown','dosage_matrix') else 'supported'
    return {'name':p.name,'kind':kind,'bytes':p.stat().st_size,'sha256':_sha(p),'metadata':metadata,'processing_status':status,'supported':not unsupported}

def fasta_metadata(path):
    seqs=[];current=None
    with _text(path) as f:
        for line in f:
            if line.startswith('>'):
                current={'seqid':line[1:].split()[0],'header':line[1:].strip(),'length':0};seqs.append(current)
            elif line.strip():
                if current is None:raise ValueError('FASTA sequence before its header.')
                current['length']+=len(''.join(line.split()))
    if len({s['seqid'] for s in seqs})!=len(seqs):raise ValueError('Duplicate FASTA sequence identifiers.')
    return {'kind':'reference_sequence','sequences':seqs,'sequence_count':len(seqs),'total_bases':sum(s['length'] for s in seqs),'association_input':False}

def parse_assembly_report(path):
    aliases=defaultdict(set);rows=[];metadata={};header=None
    with _text(path) as f:
        for line in f:
            if line.startswith('#'):
                clean=line.lstrip('# ').strip()
                if clean.startswith('Sequence-Name\t'):header=clean.split('\t')
                elif ':' in clean:
                    k,v=clean.split(':',1);metadata[k.strip()]=v.strip()
                continue
            if not line.strip():continue
            if not header:raise ValueError('Assembly report header was not found.')
            v=line.rstrip('\r\n').split('\t')
            if len(v)!=len(header):raise ValueError('Assembly report has an inconsistent column count.')
            r=dict(zip(header,v));rows.append(r)
            canonical=next((r.get(k) for k in ('RefSeq-Accn','GenBank-Accn','Sequence-Name') if r.get(k) not in (None,'na','')))
            names=[r.get(k,'') for k in ('Sequence-Name','RefSeq-Accn','UCSC-style-name')]
            if r.get('Relationship')=='=' or r.get('RefSeq-Accn') in ('na','',None):names.append(r.get('GenBank-Accn',''))
            # Assigned-Molecule can also name unlocalized scaffolds: only a full chromosome gets this alias.
            if r.get('Sequence-Role')=='assembled-molecule':names.append(r.get('Assigned-Molecule',''))
            for value in names:
                if value and value!='na':aliases[value].add(canonical)
    ambiguous={k:sorted(v) for k,v in aliases.items() if len(v)>1}
    return {'aliases':{k:next(iter(v)) for k,v in aliases.items() if len(v)==1},'ambiguous':ambiguous,'metadata':metadata,'rows':rows}

def _resolve(seqid,report):
    if seqid in report.get('ambiguous',{}):raise ValueError('Ambiguous sequence alias in assembly report: '+seqid)
    return report.get('aliases',{}).get(seqid,seqid)

VCF_FILTER_POLICIES=('retain_all','pass_only','pass_or_unfiltered')

GT = {'0/0': 0, '0|0': 0, '0/1': 1, '1/0': 1, '0|1': 1,
      '1|0': 1, '1/1': 2, '1|1': 2, './.': -1, '.|.': -1, '.': -1}

def _gt_dosage(value, ploidy):
    """Count biallelic ALT copies; never infer a genotype's declared ploidy.

    VCF 4.5 permits a leading phase indicator and mixed separators. Phase is
    irrelevant to this additive dosage, but missing alleles are not reference
    alleles: a partially observed genotype remains entirely missing.
    """
    if value == '.':
        return -1, 'missing'
    if ploidy == 2 and value in GT:
        dosage = GT[value]
        return dosage, 'missing' if dosage < 0 else None
    if value.startswith(('/', '|')):
        value = value[1:]
    alleles = value.replace('|', '/').split('/')
    if any(a not in ('0', '1', '.') for a in alleles):
        return -1, 'invalid_gt_allele'
    if len(alleles) != ploidy:
        return -1, 'ploidy_mismatch'
    if '.' in alleles:
        return -1, 'missing' if all(a == '.' for a in alleles) else 'partial_missing'
    return alleles.count('1'), None


def _dosage_token(token, upper, *, hardcalls=False):
    """Validate the source domain before binary64 can round onto its boundary."""
    if token in ('0', '1', '2'):
        value = int(token)
        return (float(value), None) if value <= upper else (None, 'outside_dosage_range')
    try:
        value = float(token)
    except (ValueError, OverflowError):
        return None, 'invalid_numeric_dosage'
    if not math.isfinite(value) or not 0 <= value <= upper:
        return None, 'outside_dosage_range'
    if value == 0 or value == upper or hardcalls:
        try:
            exact = Decimal(token)
        except InvalidOperation:
            return None, 'invalid_numeric_dosage'
        if value == 0 and exact != 0:
            return None, 'binary64_underflow'
        if exact > upper:
            return None, 'outside_dosage_range'
        if hardcalls and (not value.is_integer() or exact != int(value)):
            return None, 'not_an_exact_hardcall'
    return value, None


def _vcf_samples(line, previous=None):
    if previous is not None:
        raise ValueError('VCF contains more than one #CHROM sample header; sample order cannot change within a file.')
    cells = line.rstrip('\r\n').split('\t')
    if cells[:9] != ['#CHROM','POS','ID','REF','ALT','QUAL','FILTER','INFO','FORMAT']:
        raise ValueError('VCF requires the standard #CHROM through FORMAT columns in their declared order.')
    samples = cells[9:]
    if not samples or any(not s.strip() or s != s.strip() for s in samples) or len(samples) != len(set(samples)):
        raise ValueError('VCF needs non-empty, unique sample IDs without surrounding whitespace.')
    return samples


def vcf_filter_policy(value='retain_all'):
    if value not in VCF_FILTER_POLICIES:
        raise ValueError('vcf_filter_policy must be retain_all, pass_only or pass_or_unfiltered')
    return value

def parse_vcf(path,region=None,dosage_field='GT',max_variants=None,filter_policy='retain_all',*,require_integer_ds=False):
    """Stream VCF; return variant×sample diploid dosages and explicit exclusions."""
    if dosage_field not in ('GT','DS'):raise ValueError('dosage_field must be GT or DS.')
    filter_policy=vcf_filter_policy(filter_policy)
    samples=None;variants=[];dosages=[];diagnostics=[];metadata=[];seen=set();filter_counts={};filter_exclusions=[]
    source_records=0;metadata_bytes=0;call_reasons=Counter()
    with closing(_dense_text_lines(path)) as f:
        for line_no,line in enumerate(f,1):
            if line.startswith('##'):
                metadata_bytes+=len(line.encode('utf-8'))
                if metadata_bytes>DENSE_MAX_METADATA_BYTES:
                    raise ValueError(f'Dense VCF metadata exceeds the {DENSE_MAX_METADATA_BYTES:,} byte resource budget.')
                metadata.append(line.strip());continue
            if line.startswith('#CHROM'):
                samples=_vcf_samples(line,samples)
                continue
            if line.startswith('#') or not line.strip():continue
            if samples is None:raise ValueError('VCF #CHROM header missing.')
            source_records+=1
            if source_records>DENSE_MAX_SOURCE_RECORDS:
                raise ValueError(f'Dense VCF exceeds the {DENSE_MAX_SOURCE_RECORDS:,} source-record resource budget, including filtered and out-of-region records; use blockwise GLM or a regional VCF. No records were sampled.')
            v=line.rstrip('\r\n').split('\t')
            if len(v)!=9+len(samples):raise ValueError(f'VCF line {line_no}: sample column count differs.')
            chrom,pos,ident,ref,alt=v[:5];pos=_integer(pos,'VCF POS')
            if region and (chrom!=region['chromosome'] or not region['start']<=pos<=region['end']):continue
            ident=ident if ident!='.' else f'{chrom}:{pos}:{ref}:{alt}'
            if ident in seen:raise ValueError('Duplicate VCF marker identifier: '+ident)
            seen.add(ident)
            source_filter=v[6]
            filter_counts[source_filter]=filter_counts.get(source_filter,0)+1
            accepted=filter_policy=='retain_all' or source_filter=='PASS' or (filter_policy=='pass_or_unfiltered' and source_filter=='.')
            if not accepted:
                entry={'line':line_no,'marker_id':ident,'chromosome':chrom,'position':pos,'source_filter':source_filter,'policy':filter_policy,'status':'excluded_by_vcf_filter_policy'}
                filter_exclusions.append(entry);diagnostics.append(entry)
                continue
            if ',' in alt or alt in ('.','*') or alt.startswith('<'):
                diagnostics.append({'line':line_no,'marker_id':ident,'status':'excluded_non_biallelic_sequence_variant'});continue
            format_keys=v[8].split(':')
            if len(set(format_keys))!=len(format_keys):
                raise ValueError(f'VCF line {line_no}: duplicate FORMAT keys.')
            field_index=format_keys.index(dosage_field) if dosage_field in format_keys else None
            if field_index is None:
                diagnostics.append({'line':line_no,'marker_id':ident,'status':'missing_'+dosage_field});continue
            _dense_budget(len(samples),len(variants)+1,max_variants)
            vals=[];phased=0;invalid=0;missing=0;reasons=Counter()
            for cell in v[9:]:
                fs=cell.split(':');value=fs[field_index] if field_index<len(fs) else '.'
                if dosage_field=='GT':
                    copies,reason=_gt_dosage(value,2)
                    if reason is None:
                        vals.append(float(copies));phased+=int('|' in value)
                    else:
                        vals.append(None)
                        if reason in ('missing','partial_missing'):missing+=1
                        else:invalid+=1;reasons[reason]+=1
                elif value.strip().lower() in ('','.','na','nan','n/a','null','none'):
                    vals.append(None);missing+=1
                else:
                    dosage,reason=_dosage_token(value,2,hardcalls=require_integer_ds)
                    if require_integer_ds and reason=='not_an_exact_hardcall':
                        raise ValueError(f'VCF line {line_no}, {ident}: this route requires exact integer DS counts; use the continuous dosage workflow for fractional DS.')
                    vals.append(dosage)
                    if reason:invalid+=1;reasons[reason]+=1
            call_reasons.update(reasons)
            variants.append({'marker_id':ident,'chromosome':chrom,'position':pos,'ref':ref,'alt':alt,'effect_allele':alt,'genotype_coding':'ALT_diploid_dosage','dosage_field':dosage_field,'filter':v[6],'phased_calls':phased,'missing_calls':missing,'invalid_calls':invalid,'source_line':line_no})
            dosages.append(vals)
            if invalid:diagnostics.append({'line':line_no,'marker_id':ident,'status':'invalid_or_nondiploid_calls_missing','count':invalid,'reasons':dict(reasons)})
    if samples is None:raise ValueError('VCF sample header missing.')
    qc={'schema':'oryvia.vcf_filter_qc.v1','policy':filter_policy,'records_seen':sum(filter_counts.values()),'retained_eligible_records':len(variants),
        'excluded_by_filter':len(filter_exclusions),'excluded_by_other_eligibility':sum(filter_counts.values())-len(filter_exclusions)-len(variants),
        'source_filter_counts':dict(sorted(filter_counts.items())),'source_scope':'records_in_requested_region' if region else 'all_source_records',
        'sample_n':len(samples),'call_count_scope':'original VCF samples before analysis-cohort matching','retained_call_count':len(variants)*len(samples),'retained_missing_calls':sum(v['missing_calls'] for v in variants),'retained_invalid_calls':sum(v['invalid_calls'] for v in variants),
        'filter_semantics':{'PASS':'All source site filters passed.','.':'No filtering status supplied; not equivalent to PASS.','other':'Source filter labels; exact original string retained.'},
        'invalid_call_reasons':dict(call_reasons),'genotype_quality_policy':'No DP/GQ/QUAL threshold. GT requires two alleles. DS is read on the declared diploid ALT-count scale independently of GT; its scalar value does not establish ploidy. Invalid calls remain missing.',
        'references':[{'title':'VCF specification: FILTER field','url':'https://samtools.github.io/hts-specs/VCFv4.5.pdf'}]}
    return {'sample_ids':samples,'variants':variants,'dosages':dosages,'diagnostics':diagnostics,'metadata':metadata,'orientation':'variants_by_samples','estimator_scope':'unphased_diploid_dosage_correlation; phase_not_used; site_FILTER_policy='+filter_policy,'vcf_qc':qc,'filter_exclusions':filter_exclusions}

def locate_vcf_marker(path,marker_id):
    found=[]
    with _text(path) as f:
        for line in f:
            if line.startswith('#') or not line.strip():continue
            cols=line.split('\t',5)
            if len(cols)<5:raise ValueError('VCF record has fewer than five columns.')
            ident=cols[2] if cols[2]!='.' else f'{cols[0]}:{cols[1]}:{cols[3]}:{cols[4]}'
            if ident==marker_id:found.append({'chromosome':cols[0],'position':_integer(cols[1],'VCF POS')})
    if len(found)!=1:raise ValueError('Lead marker must occur exactly once in the VCF.')
    return found[0]

def parse_dosage(matrix_path,variant_map_path,*,hardcalls=False):
    # The summary-statistics reader has a separate 20 MiB request bound. A
    # genotype file is instead bounded by explicit matrix dimensions while read.
    variants=[];seen=set()
    iterator=_dense_rows(variant_map_path)
    try:
        mh=_dense_header(iterator,'Variant map')
        if not {'marker_id','chromosome','position'}<=set(mh):raise ValueError('Variant map requires marker_id, chromosome and position.')
        for row in iterator:
            if len(row)!=len(mh):raise ValueError('Variant map row width differs from its header.')
            _dense_budget(0,len(variants)+1)
            item=dict(zip(mh,row));marker=item['marker_id']
            if not marker or marker in seen:raise ValueError('Variant map marker IDs must be non-empty and unique.')
            if not item['chromosome']:raise ValueError('Variant map chromosome must be non-empty.')
            seen.add(marker)
            variants.append({**item,'position':_integer(item['position'],'variant position'),'genotype_coding':'user_declared_diploid_dosage'})
    finally:iterator.close()
    if not variants:raise ValueError('Variant map contains no data rows.')
    ids=[item['marker_id'] for item in variants]
    def number(x,marker,sample):
        if x.lower() in ('','na','nan','.','null','none','n/a'):return None
        value,reason=_dosage_token(x,2,hardcalls=hardcalls)
        if reason:
            raise ValueError(f'Invalid diploid dosage: {marker} / {sample}, {reason} ({x[:80]!r}).')
        return value
    iterator=_dense_rows(matrix_path)
    try:
        headers=_dense_header(iterator,'Dosage matrix')
        if len(headers)<2:raise ValueError('Dosage matrix requires identifiers and numeric columns.')
        if headers[0] in ('sample_id','Sample','IID'):
            _dense_budget(1,len(headers)-1)
            available={name:i for i,name in enumerate(headers[1:],1)}
            if any(marker not in available for marker in ids):raise ValueError('Variant-map marker missing from dosage matrix.')
            columns=[available[marker] for marker in ids]
            samples=[];seen=set();dosages=[[] for _ in ids]
            for row in iterator:
                if len(row)!=len(headers):raise ValueError('Dosage matrix row width differs from its header.')
                _dense_budget(len(samples)+1,len(headers)-1)
                sample=row[0]
                if not sample or sample in seen:raise ValueError('Sample IDs must be non-empty and unique.')
                seen.add(sample);samples.append(sample)
                for marker,column,out in zip(ids,columns,dosages):out.append(number(row[column],marker,sample))
        elif headers[0]=='marker_id':
            samples=headers[1:];_dense_budget(len(samples),len(ids))
            seen=set();by={};wanted=set(ids)
            for row in iterator:
                if len(row)!=len(headers):raise ValueError('Dosage matrix row width differs from its header.')
                _dense_budget(len(samples),len(seen)+1)
                marker=row[0]
                if not marker or marker in seen:raise ValueError('Dosage matrix marker IDs must be non-empty and unique.')
                seen.add(marker)
                if marker in wanted:by[marker]=[number(x,marker,sample) for sample,x in zip(samples,row[1:])]
            if any(marker not in by for marker in ids):raise ValueError('Variant-map marker missing from dosage matrix.')
            dosages=[by[marker] for marker in ids]
        else:raise ValueError('Dosage matrix must start with sample_id or marker_id.')
    finally:iterator.close()
    if not samples:raise ValueError('Dosage matrix contains no sample rows.')
    diagnostics=[]
    return {'sample_ids':samples,'variants':variants,'dosages':dosages,'diagnostics':diagnostics,'orientation':'variants_by_samples','estimator_scope':'unphased_user_declared_diploid_dosage_correlation'}

def _attrs(value,gtf=False):
    if gtf:return {m.group(1):m.group(2) for m in re.finditer(r'(\S+)\s+"([^"]*)"\s*;?',value)}
    result={}
    for part in value.split(';'):
        if '=' in part:
            k,v=part.split('=',1);result[unquote(k)]=v if k=='Parent' else unquote(v)
    return result

def parse_annotation(path,assembly_report_path=None,kind=None,sequence_report_path=None,sequence_aliases=None):
    if assembly_report_path and sequence_report_path:raise ValueError('Provide one assembly sequence report: NCBI JSONL or assembly-report text.')
    if sequence_report_path:
        from ncbi_reference import parse_sequence_report
        report=parse_sequence_report(sequence_report_path)
    else:report=parse_assembly_report(assembly_report_path) if assembly_report_path else {'aliases':{},'ambiguous':{},'metadata':{}}
    if sequence_aliases is not None:
        if not isinstance(sequence_aliases,dict) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in sequence_aliases.items()):raise ValueError('Annotation sequence aliases must map text identifiers.')
        report={**report,'aliases':{**report.get('aliases',{}),**sequence_aliases},'ambiguous':{k:v for k,v in report.get('ambiguous',{}).items() if k not in sequence_aliases}}
    kind=kind or classify_source(path)['kind'];features=[];metadata={};diagnostics=[]
    if kind=='feature_table':
        with _text(path) as f:
            header=None
            for line_no,line in enumerate(f,1):
                if not line.strip():continue
                if header is None:header=line.lstrip('# ').rstrip('\r\n').split('\t');continue
                vals=line.rstrip('\r\n').split('\t')
                if len(vals)!=len(header):raise ValueError('Feature table column mismatch.')
                r=dict(zip(header,vals))
                if r.get('feature')!='gene':continue
                start=_integer(r.get('start'),'feature start');end=_integer(r.get('end'),'feature end')
                if end<start:raise ValueError('Feature-table end precedes start.')
                seq=r.get('genomic_accession','');ident=r.get('GeneID') or r.get('locus_tag') or f'feature_line_{line_no}'
                features.append({'seqid':_resolve(seq,report),'source_seqid':seq,'type':'gene','start':start,'end':end,'strand':r.get('strand','.'),'id':ident,'parents':[],'attributes':r,'name':r.get('symbol') or r.get('name') or ident,'source_line':line_no,'source':'NCBI_feature_table'})
    else:
        with _text(path) as f:
            for line_no,line in enumerate(f,1):
                if line.startswith('##FASTA'):break
                if line.startswith('#'):
                    if line.startswith('#!'):
                        split=line[2:].strip().split(None,1)
                        if len(split)==2:metadata[split[0]]=split[1]
                    continue
                if not line.strip():continue
                v=line.rstrip('\r\n').split('\t')
                if kind=='bed_annotation':
                    if len(v)<3:raise ValueError('BED annotation needs at least three columns.')
                    start=_integer(v[1],'BED start',0)+1;end=_integer(v[2],'BED end');seq=v[0];ident=v[3] if len(v)>3 else f'bed_line_{line_no}';attrs={'ID':ident};ftype='gene';strand=v[5] if len(v)>5 else '.';source='user_BED_interval_annotation'
                else:
                    if len(v)!=9:raise ValueError(f'Annotation line {line_no} needs nine columns.')
                    seq,source,ftype=v[:3];start=_integer(v[3],'annotation start');end=_integer(v[4],'annotation end');strand=v[6];attrs=_attrs(v[8],kind=='gtf');ident=attrs.get('ID') or (attrs.get('gene_id') if ftype=='gene' else attrs.get('transcript_id')) or f'feature_line_{line_no}'
                if end<start:raise ValueError('Annotation end precedes start; split origin-spanning records explicitly.')
                features.append({'seqid':_resolve(seq,report),'source_seqid':seq,'type':ftype,'start':start,'end':end,'strand':strand,'id':ident,'parents':[unquote(x) for x in attrs.get('Parent','').split(',') if x],'attributes':attrs,'name':attrs.get('Name') or attrs.get('gene_name') or attrs.get('gene') or ident,'source_line':line_no,'source':source})
    by=defaultdict(list)
    for f in features:by[f['id']].append(f)
    gene_keys=defaultdict(list)
    for f in features:
        if f['type'] in ('gene','pseudogene') or f['type'].endswith('_gene'):gene_keys[(f['seqid'],f['id'])].append(f)
    if kind=='gtf':
        groups=defaultdict(list)
        for f in features:
            gid=f['attributes'].get('gene_id')
            if gid:groups[(f['seqid'],gid)].append(f)
        for key,fs in groups.items():
            if key not in gene_keys:
                first=fs[0];gene_keys[key]=[{**first,'id':key[1],'type':'gene','start':min(x['start'] for x in fs),'end':max(x['end'] for x in fs),'attributes':{**first['attributes'],'inferred_gene_span':'from_GTF_gene_id_features'}}]
    def ancestors(f,trail=None):
        trail=set(trail or []);out=set()
        if f['id'] in trail:return out
        trail.add(f['id'])
        for parent in f['parents']:
            if (f['seqid'],parent) in gene_keys:out.add((f['seqid'],parent))
            for pf in by.get(parent,[]):out.update(ancestors(pf,trail))
        if kind=='gtf' and f['attributes'].get('gene_id'):out.add((f['seqid'],f['attributes']['gene_id']))
        return out
    child=defaultdict(list)
    for f in features:
        for key in ancestors(f):child[key].append(f)
    genes=[]
    for (seq,ident),fs in gene_keys.items():
        allfs=fs+child.get((seq,ident),[]);products=sorted({x['attributes'].get('product') or x['attributes'].get('name','') for x in allfs}-{''});xrefs=sorted({x['attributes'].get('Dbxref','') for x in allfs}-{''})
        genes.append({'gene_id':ident,'name':fs[0]['name'],'chromosome':seq,'source_seqid':fs[0]['source_seqid'],'start':min(f['start'] for f in fs),'end':max(f['end'] for f in fs),'strand':fs[0]['strand'],'segments':[{'start':f['start'],'end':f['end']} for f in fs],'products':products,'dbxrefs':xrefs,'attributes':[f['attributes'] for f in fs],'child_features':[{'id':x['id'],'type':x['type'],'start':x['start'],'end':x['end'],'parents':x['parents'],'attributes':x['attributes'],'source_line':x['source_line']} for x in child.get((seq,ident),[])],'source_lines':[f['source_line'] for f in fs],'annotation_kind':kind})
    return {'genes':genes,'gene_count':len(genes),'feature_count':len(features),'seqids':sorted({f['seqid'] for f in features}),'metadata':metadata,'assembly_report':report,'diagnostics':diagnostics,'coordinate_system':'1-based-inclusive','conversion':'BED start+1; end unchanged' if kind=='bed_annotation' else 'source 1-based-inclusive preserved'}

def dosage_r2(a,b,min_pair_n=3):
    import numpy as np
    x=np.array([np.nan if v is None else v for v in a],float);y=np.array([np.nan if v is None else v for v in b],float)
    if x.shape!=y.shape:raise ValueError('LD sample order/length mismatch.')
    good=np.isfinite(x)&np.isfinite(y);x=x[good];y=y[good];n=int(good.sum())
    if n<min_pair_n:return {'r2':None,'r':None,'pair_n':n,'status':'insufficient_pairwise_samples'}
    x=x-x.mean();y=y-y.mean();vx=float(x@x);vy=float(y@y)
    if vx<=0 or vy<=0:return {'r2':None,'r':None,'pair_n':n,'status':'monomorphic_pair'}
    r=float(np.clip((x@y)/(math.sqrt(vx)*math.sqrt(vy)),-1,1))
    return {'r2':r*r,'r':r,'pair_n':n,'status':'estimated'}

def analyze_region(sources,options,outdir,reference_audit=None):
    """Sources are server-owned paths, never resolved from an HTTP client path."""
    cfg=dict(options);mode=cfg.get('mode','ld');out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    filter_policy=vcf_filter_policy(cfg.get('vcf_filter_policy','retain_all'))
    from ncbi_reference import expand_reference_sources
    sources,reference_packages=expand_reference_sources(sources,out/'ncbi_reference',cfg.get('assembly_id'))
    if reference_packages:cfg['assembly_id']=reference_packages[0]['selected_assembly']
    if mode not in ('ld','fixed'):raise ValueError('Region mode must be ld or fixed.')
    inventory=[];bykind=defaultdict(list);audit_by_path={}
    if reference_audit is not None and not reference_audit.get('can_annotate'):raise ValueError('Compatible reference metadata is required for candidate-gene annotation.')
    for source in sources:
        path=Path(source['path']);info=classify_source(path)
        if source.get('kind') not in (None,'auto'):info['kind']=source['kind']
        if reference_audit is not None and info['kind'] in {'vcf','pvar','bim','gff3','gtf','fasta','assembly_report','sequence_report','feature_table','bed_annotation','variant_map'}:
            matches=[s for s in reference_audit.get('sources',[]) if s['sha256']==info['sha256'] and s['kind']==info['kind']]
            if len(matches)!=1:raise ValueError('Reference audit does not identify the current source unambiguously: '+path.name)
            audit_by_path[str(path.resolve())]=matches[0]
        inventory.append(info)
        if source.get('role') not in ('phenotype','covariates','kinship'):bykind[info['kind']].append(path)
    annotations=[p for k in ('gff3','gtf','feature_table','bed_annotation') for p in bykind[k]]
    if len(annotations)!=1:raise ValueError('Provide one GFF3, GTF, NCBI feature table or explicitly defined BED annotation.')
    if len(bykind['assembly_report'])+len(bykind['sequence_report'])>1:raise ValueError('Provide one assembly report for the selected assembly.')
    annpath=annotations[0];annkind=next(x['kind'] for x in inventory if x['name']==annpath.name)
    annaliases=audit_by_path.get(str(annpath.resolve()),{}).get('resolved_aliases')
    ann=parse_annotation(annpath,bykind['assembly_report'][0] if bykind['assembly_report'] else None,annkind,bykind['sequence_report'][0] if bykind['sequence_report'] else None,sequence_aliases=annaliases);report=ann['assembly_report']
    def source_report(path):
        row=audit_by_path.get(str(Path(path).resolve()),{});mapping=row.get('resolved_aliases',{})
        return {**report,'aliases':{**report.get('aliases',{}),**mapping},'ambiguous':{k:v for k,v in report.get('ambiguous',{}).items() if k not in mapping}}
    specified=str(cfg.get('assembly_id','')).strip();observed=ann['metadata'].get('genome-build-accession','');assemblies=[x for x in re.findall(r'GC[AF]_\d+\.\d+',observed)]
    if specified and assemblies and specified not in assemblies:raise ValueError('Declared assembly differs from annotation assembly accession.')
    report_accessions=re.findall(r'GC[AF]_\d+\.\d+',json.dumps(report.get('metadata',{})))
    if specified and report_accessions and specified not in report_accessions:raise ValueError('Declared assembly differs from sequence report assembly accession.')
    if assemblies and report_accessions and not set(assemblies)&set(report_accessions):raise ValueError('Assembly report and annotation accession differ.')
    refs=[fasta_metadata(p) for p in bykind['fasta']]
    geno=None;ld=[];sensitivity=[];lead=None
    if mode=='ld':
        if filter_policy!='retain_all' and not bykind['vcf']:
            raise ValueError('VCF FILTER selection requires an original VCF; PLINK and dosage matrices do not preserve the source FILTER field')
        window=_integer(cfg.get('window_bp'),'window_bp',0)
        if not bykind['vcf'] and bykind['plink_component']:
            from generic_workflow import convert_plink
            count=_integer(cfg.get('autosome_count'),'organism autosome_count')
            converted=convert_plink([{'path':str(p)} for p in bykind['plink_component']],out/'plink_conversion',count);bykind['vcf']=[converted]
        if len(bykind['vcf'])==1:
            genotype_report=source_report(bykind['vcf'][0])
            location=locate_vcf_marker(bykind['vcf'][0],cfg.get('lead_marker',''));region={'chromosome':location['chromosome'],'start':max(1,location['position']-window),'end':location['position']+window}
            geno=parse_vcf(bykind['vcf'][0],region=region,dosage_field=cfg.get('dosage_field','GT'),max_variants=int(cfg.get('max_variants',100000)),filter_policy=filter_policy)
        elif len(bykind['dosage_matrix'])==1 and len(bykind['variant_map'])==1:
            genotype_report=source_report(bykind['variant_map'][0]);geno=parse_dosage(bykind['dosage_matrix'][0],bykind['variant_map'][0])
        else:raise ValueError('LD requires a VCF with genotypes, or a dosage matrix and variant map. FASTA supplies a reference sequence.')
        eligible=cfg.get('eligible_marker_ids')
        if eligible is not None:
            if not isinstance(eligible,list) or not eligible or any(not isinstance(k,str) or not k for k in eligible) or len(set(eligible))!=len(eligible):raise ValueError('eligible_marker_ids must be unique nonempty marker IDs')
            allowed=set(eligible);keep=[i for i,v in enumerate(geno['variants']) if v['marker_id'] in allowed]
            geno['variants']=[geno['variants'][i] for i in keep];geno['dosages']=[geno['dosages'][i] for i in keep]
        original_samples=list(geno['sample_ids']);requested=cfg.get('sample_ids')
        if requested is not None:
            if not requested or len(set(requested))!=len(requested):raise ValueError('Analysis sample IDs must be non-empty and unique.')
            missing=[s for s in requested if s not in original_samples]
            if missing:raise ValueError('Analysis samples absent from genotype input: '+', '.join(missing[:5]))
            ix=[original_samples.index(s) for s in requested];geno['dosages']=[[row[i] for i in ix] for row in geno['dosages']];geno['sample_ids']=list(requested)
        ids=[v['marker_id'] for v in geno['variants']];lead_id=cfg.get('lead_marker','')
        if lead_id not in ids:raise ValueError('Lead marker was not found among eligible genotype records.')
        li=ids.index(lead_id);lead=geno['variants'][li];chrom=_resolve(lead['chromosome'],genotype_report);center=lead['position']
        window=_integer(cfg.get('window_bp'),'window_bp',0);min_n=_integer(cfg.get('min_pair_n',3),'min_pair_n',3);threshold=float(cfg.get('r2_threshold'))
        if not math.isfinite(threshold) or not 0<=threshold<=1:raise ValueError('r2_threshold must be between 0 and 1.')
        for i,v in enumerate(geno['variants']):
            if _resolve(v['chromosome'],genotype_report)!=chrom or abs(v['position']-center)>window:continue
            stats=dosage_r2(geno['dosages'][li],geno['dosages'][i],min_n)
            ld.append({**v,'canonical_chromosome':chrom,'distance_bp':v['position']-center,**stats,'passes_r2':stats['r2'] is not None and stats['r2']>=threshold,'is_lead':i==li})
        if not next((x for x in ld if x['is_lead']),{}).get('passes_r2'):raise ValueError('Lead genotype is monomorphic or has insufficient observations.')
        support=[x for x in ld if x['passes_r2']];start=min(x['position'] for x in support);end=max(x['position'] for x in support)
        interval={'chromosome':chrom,'start':start,'end':end,'source':'LD_supported_envelope','lead_marker':lead_id,'lead_position':center,'support_markers':len(support),'window_bp':window,'r2_threshold':threshold,'min_pair_n':min_n,'estimator':'squared_Pearson_correlation_of_unphased_diploid_dosages','sample_n':len(geno['sample_ids']),'source_sample_n':len(original_samples),'excluded_sample_n':len(original_samples)-len(geno['sample_ids']),'sample_ids':geno['sample_ids'],'coordinate_system':'1-based-inclusive'}
        thresholds=cfg.get('sensitivity_thresholds',[.2,.5,.8]);thresholds=sorted(set([threshold]+[float(x) for x in thresholds]))
        for t in thresholds:
            if not math.isfinite(t) or not 0<=t<=1:raise ValueError('Sensitivity r2 thresholds must be between 0 and 1.')
            ps=[x['position'] for x in ld if x['r2'] is not None and x['r2']>=t]
            sensitivity.append({'r2_threshold':t,'start':min(ps),'end':max(ps),'support_markers':len(ps),'role':'user_selected_sensitivity_scenarios_not_universal_cutoffs'})
    else:
        chrom=_resolve(str(cfg.get('chromosome','')),report);start=_integer(cfg.get('start'),'interval start',0 if cfg.get('coordinate_system')=='BED_0based_halfopen' else 1);end=_integer(cfg.get('end'),'interval end')
        if cfg.get('coordinate_system')=='BED_0based_halfopen':start+=1
        if end<start:raise ValueError('Interval end precedes start.')
        interval={'chromosome':chrom,'start':start,'end':end,'source':'user_defined_fixed_interval','coordinate_system':'1-based-inclusive','input_coordinate_system':cfg.get('coordinate_system','1-based-inclusive')}
    if chrom not in ann['seqids']:raise ValueError('No exact annotation sequence match; provide an assembly report with explicit aliases.')
    report_length=report.get('sequence_lengths',{}).get(chrom)
    if reference_audit is not None:
        report_length=next((r['known_length'] for r in reference_audit.get('sequence_checks',[]) if r['seqid']==chrom and r.get('known_length') is not None),report_length)
    if report_length and (end>report_length or any(g['chromosome']==chrom and g['end']>report_length for g in ann['genes'])):raise ValueError('Interval or annotation coordinates exceed the selected sequence-report length.')
    for ref,refpath in zip(refs,bykind['fasta']):
        for seq in ref['sequences']:
            if _resolve(seq['seqid'],source_report(refpath))==chrom:
                if end>seq['length']:raise ValueError('Selected interval exceeds the supplied reference sequence length.')
                if any(g['chromosome']==chrom and g['end']>seq['length'] for g in ann['genes']):raise ValueError('Annotation coordinates exceed the supplied reference sequence length.')
    genes=[]
    for gene in ann['genes']:
        if gene['chromosome']==chrom and any(x['start']<=end and x['end']>=start for x in gene['segments']):
            genes.append({**gene,'selection':'overlap_with_'+interval['source'],'overlap_start':max(start,gene['start']),'overlap_end':min(end,gene['end']),'lead_in_gene':any(x['start']<=lead['position']<=x['end'] for x in gene['segments']) if lead else None})
    genes.sort(key=lambda x:(x['start'],x['end'],x['gene_id']))
    for s in sensitivity:s['overlapping_gene_count']=sum(g['chromosome']==chrom and any(x['start']<=s['end'] and x['end']>=s['start'] for x in g['segments']) for g in ann['genes'])
    result={'schema':'oryvia.genomic_region.v1','status':'COMPLETE','version':VERSION,'interval':interval,'genes':genes,'gene_count':len(genes),'ld_rows':ld,'sensitivity':sensitivity,'plot_data':{'interval':interval,'ld':ld,'genes':genes},
      'inventory':inventory,'reference_packages':reference_packages,'reference_metadata':refs,'genotype_diagnostics':geno['diagnostics'] if geno else [],'genotype_qc':geno.get('vcf_qc') if geno else None,'annotation_metadata':ann['metadata'],'assembly_aliases':report,'options':cfg,'assembly_validation':{'declared':specified or None,'annotation_accessions':assemblies,'report_accessions':report_accessions,'status':'accessions_consistent' if assemblies and (report_accessions or specified) else 'exact_sequence_match_only; assembly_metadata_incomplete'},
      'scope':{'gene_list':'all_annotated_genes_overlapping_interval; no_causal_priority_inferred','ld':'unphased_dosage_correlation_not_phased_haplotype_LD; pairwise_missing_excluded','interval':'envelope_of_threshold_passing_markers; gaps_can_exist; not_fine_mapping','parameters':'window_and_r2_user_defined; sensitivity_thresholds_are_comparisons','assembly':'exact_seqid_or_explicit_report_alias; no_liftover_or_chr_prefix_guess','references':'FASTA_metadata_only; sequences_do_not_provide_population_genotypes'},'references':REFERENCES}
    if reference_audit is not None:
        result['assembly_validation']={'status':reference_audit['status'],'compatible':True,'identity_kind':reference_audit.get('identity_kind'),'assembly_accessions':reference_audit['assembly_accessions'],'scope':reference_audit['scope'],'source_mappings':[{'id':r['id'],'kind':r['kind'],'sha256':r['sha256'],'resolved_aliases':r.get('resolved_aliases',{})} for r in audit_by_path.values()]}
    from gwas_adapter import table_tsv
    if geno and geno.get('vcf_qc'):
        (out/'input_vcf_qc.json').write_text(json.dumps(geno['vcf_qc'],ensure_ascii=False,indent=2),encoding='utf8')
        (out/'excluded_vcf_filter_records.tsv').write_text(table_tsv(geno['filter_exclusions']) if geno['filter_exclusions'] else 'line\tmarker_id\tchromosome\tposition\tsource_filter\tpolicy\tstatus\n',encoding='utf8')
    (out/'candidate_genes.tsv').write_text(table_tsv(genes),encoding='utf-8');(out/'ld_pairs.tsv').write_text(table_tsv(ld),encoding='utf-8');(out/'threshold_sensitivity.tsv').write_text(table_tsv(sensitivity),encoding='utf-8')
    (out/'region_result.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
    return result

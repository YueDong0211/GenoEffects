"""Preview and explicitly map spreadsheets into reproducible canonical tables."""
from __future__ import annotations
import csv, io, hashlib, json, math, datetime
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from genomic_annotation import _dosage_token
from io_tables import _number

LIMIT=2_000_000
MISSING={'','NA','N/A','NaN','nan','null','NULL','.'}

class _ExcelPreviewError(ValueError):
    """A readable workbook whose selected sheet cannot provide a table preview."""
    def __init__(self,message,info):
        super().__init__(message)
        self.info=info

def _source_info(p,raw,names,selected,encoding,delimiter,rows,columns):
    return {'name':p.name,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'sheets':names,'sheet':selected,'encoding':encoding,'delimiter':delimiter,'rows':rows,'columns':columns,'xls_values_only':p.suffix.lower()=='.xls','formula_handling':'XLS cached values read; formulas cannot be reliably detected by this reader' if p.suffix.lower()=='.xls' else 'formula cells rejected' if p.suffix.lower()=='.xlsx' else 'literal text'}

def _index(value,label):
    if isinstance(value,bool):raise ValueError(label+' must be an integer')
    try:
        number=Decimal(str(value))
    except (InvalidOperation,ValueError,TypeError):raise ValueError(label+' must be an integer') from None
    # Preserve the old finite-number range, but never round a coordinate or
    # an index through binary64 before deciding whether it is an integer.
    if not number.is_finite() or number.copy_abs()>Decimal.from_float(float.fromhex('0x1.fffffffffffffp+1023')) or number!=number.to_integral_value():
        raise ValueError(label+' must be an integer')
    return int(number)

def read_grid(path, sheet=None, delimiter='auto', encoding='auto'):
    p=Path(path); names=[]; selected=None
    if p.stat().st_size>100*1024**2:raise ValueError('Table import is limited to 100 MB. Use VCF/PLINK for large genotypes.')
    raw=p.read_bytes()
    preview_rows=preview_columns=0
    def content_error(message):
        if p.suffix.lower() in {'.xlsx','.xls'}:
            return _ExcelPreviewError(message,_source_info(p,raw,names,selected,None,None,preview_rows,preview_columns))
        return ValueError(message)
    if p.suffix.lower()=='.xlsx':
        from openpyxl import load_workbook
        rows=[]
        with io.BytesIO(raw) as source:
            book=load_workbook(source,read_only=True,data_only=False)
            try:
                names=book.sheetnames;selected=sheet or names[0]
                if selected not in names:raise ValueError('Worksheet not found')
                sh=book[selected]
                preview_rows,preview_columns=sh.max_row,sh.max_column
                if sh.max_row*sh.max_column>LIMIT:raise ValueError('Table exceeds 2 million cells')
                cells=0
                for row in sh.iter_rows():
                    if any(c.data_type=='f' for c in row):raise content_error('Excel formula cells found; save calculated values before importing.')
                    if any(c.data_type=='e' for c in row):raise content_error('Spreadsheet error cell found')
                    if any(isinstance(c.value,(datetime.datetime,datetime.date,datetime.time)) for c in row):raise content_error('Date-formatted cells require conversion to explicit values or text IDs')
                    rows.append(['' if c.value is None else str(c.value).strip() for c in row])
                    cells+=len(row)
                    if cells>LIMIT:raise ValueError('Table exceeds 2 million cells')
            finally:book.close()
        encoding=None;delimiter=None
    elif p.suffix.lower()=='.xls':
        import xlrd
        book=xlrd.open_workbook(file_contents=raw,on_demand=True)
        rows=[]
        try:
            names=book.sheet_names();selected=sheet or names[0]
            if selected not in names:raise ValueError('Worksheet not found')
            sh=book.sheet_by_name(selected)
            preview_rows,preview_columns=sh.nrows,sh.ncols
            if sh.nrows*sh.ncols>LIMIT:raise ValueError('Table exceeds 2 million cells')
            for i in range(sh.nrows):
                row=[]
                for cell in sh.row(i):
                    v=cell.value
                    if cell.ctype==xlrd.XL_CELL_ERROR:raise content_error('Spreadsheet error cell found')
                    if cell.ctype==xlrd.XL_CELL_DATE:raise content_error('Date-formatted cells require conversion to explicit values or text IDs')
                    if cell.ctype==xlrd.XL_CELL_BOOLEAN:v=bool(v)
                    row.append(str(int(v)) if isinstance(v,float) and v.is_integer() else str(v).strip())
                rows.append(row)
        finally:book.release_resources()
        encoding=None;delimiter=None
    else:
        tried=(['utf-16'] if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else ['utf-8-sig','gb18030']) if encoding=='auto' else [encoding]
        txt=None
        for enc in tried:
            try:
                candidate=raw.decode(enc)
                if '\x00' in candidate:continue
                txt=candidate;encoding=enc;break
            except (UnicodeError,LookupError):pass
        if txt is None:raise ValueError('Text encoding not recognized; choose UTF-8, UTF-16 or GB18030')
        if delimiter not in ('auto','tab','comma','semicolon'):raise ValueError('Choose auto, tab, comma or semicolon delimiter')
        sep={'tab':'\t','comma':',','semicolon':';'}.get(delimiter)
        if sep is None:
            try:sep=csv.Sniffer().sniff(txt[:20000],delimiters='\t,;').delimiter
            except csv.Error:sep='\t' if '\t' in txt else ','
        rows=[];cells=0;width=0
        for r in csv.reader(io.StringIO(txt),delimiter=sep,strict=True):
            cells+=len(r);width=max(width,len(r))
            if cells>LIMIT or width*(len(rows)+1)>LIMIT:raise ValueError('Table exceeds 2 million cells')
            rows.append([v.strip() for v in r])
        delimiter={'\t':'tab',',':'comma',';':'semicolon'}[sep]
    if not rows:raise content_error('Empty table')
    width=max(map(len,rows))
    if width*len(rows)>LIMIT:raise ValueError('Table exceeds 2 million cells')
    rows=[r+['']*(width-len(r)) for r in rows]
    while rows and not any(rows[-1]):rows.pop()
    while rows and width and all(not r[width-1] for r in rows):
        width-=1;rows=[r[:width] for r in rows]
    preview_rows,preview_columns=len(rows),width
    if width<2 or len(rows)<2:raise content_error('At least two rows and two columns are required')
    info=_source_info(p,raw,names,selected,encoding,delimiter,len(rows),width)
    return rows,info

def inspect_table(path, config=None):
    c=config or {}
    allow_selection=c.get('allow_sheet_selection',False)
    if not isinstance(allow_selection,bool):raise ValueError('Allow sheet selection must be a boolean')
    tokens=c.get('missing_tokens',MISSING)
    if not isinstance(tokens,(list,tuple,set)) or any(not isinstance(v,str) for v in tokens):raise ValueError('Missing tokens must be a list of strings')
    missing={v.strip() for v in tokens}|{''}
    def selection_preview(info,message):
        # This is workbook metadata, never an accepted or partially imported table.
        return {**info,'headers':[],'preview':[],'source_preview_rows':0,'profiled_rows':0,'column_profiles':[],'identifier_profile':None,'declared_role':c.get('role'),'missing_tokens':sorted(missing),'suggested':{'id_column':None,'orientation':None,'role':None,'role_basis':'no table preview; choose a worksheet and header explicitly','reason':'select_worksheet_or_header'},'requires_sheet_selection':True,'preview_error':message}
    try:rows,info=read_grid(path,c.get('sheet'),c.get('delimiter','auto'),c.get('encoding','auto'))
    except _ExcelPreviewError as exc:
        if allow_selection:return selection_preview(exc.info,str(exc))
        raise
    h=_index(c.get('header_row',1),'Header row')-1
    if not 0<=h<len(rows)-1:
        if allow_selection and info['sheets']:return selection_preview(info,'Select a header row followed by data')
        raise ValueError('Select a header row followed by data')
    headers=rows[h]
    aliases={'sample_id','sample','iid','id','taxa','taxon','材料','样本','样本编号','材料编号'}
    ids=[i for i,v in enumerate(headers) if v.lower() in aliases]
    guessed=ids[0] if len(ids)==1 else 0
    data=[r for r in rows[h+1:] if any(r)]
    profiles=[]
    field_names={'sample_id':aliases,'marker_id':{'marker_id','snp','rsid','variant_id','marker'},'chromosome':{'chromosome','chr','chrom','#chrom'},'position':{'position','pos','bp'},'p_value':{'p_value','pvalue','p-value','p','p_wald','p_lrt'},'beta':{'beta','effect','effect_size','b'},'se':{'se','stderr','standard_error'},'ref':{'ref','reference_allele'},'alt':{'alt','alternative_allele'},'effect_allele':{'effect_allele','a1'},'group':{'group','subgroup','population','subpopulation'}}
    for j,name in enumerate(headers):
        observed=[r[j] for r in data if r[j] not in missing]
        nums=[];nonfinite=0;underflow=0
        for value in observed:
            try:number=float(value)
            except (ValueError,TypeError):continue
            if number==0 and any(c in '123456789' for c in value.lower().split('e',1)[0]):
                underflow+=1
            elif math.isfinite(number):nums.append(number)
            else:nonfinite+=1
        counts=Counter(observed)
        profiles.append({'index':j,'name':name,'n_nonmissing':len(observed),'n_missing':len(data)-len(observed),'n_numeric':len(nums),'n_unique':len(counts),'n_unique_numeric':len(set(nums)),'minimum':min(nums) if nums else None,'maximum':max(nums) if nums else None,'numeric_fraction':len(nums)/len(observed) if observed else None,'n_zero':sum(v==0 for v in nums),'n_nonfinite':nonfinite,'n_underflow':underflow,'n_repeated_values':sum(n-1 for n in counts.values()),'suggested_field':next((key for key,names in field_names.items() if name.lower() in names),None)})
    recognized={r['suggested_field'] for r in profiles if r['suggested_field']}
    role='gwas' if 'p_value' in recognized and 'marker_id' in recognized else 'variant_map' if {'marker_id','chromosome','position'}<=recognized else 'groups' if {'sample_id','group'}<=recognized and len(headers)==2 else None
    identifier=None
    if 'id_column' in c:
        value=c['id_column']
        if isinstance(value,str) and value in headers:
            if headers.count(value)>1:raise ValueError('Ambiguous identifier column name')
            identifier=headers.index(value)
        else:identifier=_index(value,'Identifier column')
        if not 0<=identifier<len(headers):raise ValueError('Invalid identifier column')
    elif len(ids)==1:identifier=ids[0]
    id_profile=None
    if identifier is not None:
        # Identifier strings are not missing-data codes; only empty IDs are missing.
        counts=Counter(r[identifier] for r in data if r[identifier]!='')
        id_profile={'index':identifier,'name':headers[identifier],'n_empty':sum(r[identifier]=='' for r in data),'n_unique':len(counts),'n_duplicate_rows':sum(n-1 for n in counts.values()),'duplicate_examples':[{'identifier':name,'count':n} for name,n in counts.items() if n>1][:10],'selection':'declared' if 'id_column' in c else 'recognized_header'}
    return {**info,'preview':rows[:12],'headers':headers,'declared_role':c.get('role'),'profiled_rows':len(data),'profile_scope':'all nonblank data rows after the selected header; finite numeric values only','missing_tokens':sorted(missing),'column_profiles':profiles,'identifier_profile':id_profile,'suggested':{'id_column':guessed,'orientation':'samples_rows' if len(ids)==1 else None,'role':role,'role_basis':'recognized column names only; user selection remains unchanged','reason':'recognized_sample_header' if len(ids)==1 else 'choose_row_and_column_meaning'},'source_preview_rows':min(12,len(rows))}

def normalize_table(path, config):
    c=dict(config);rows,info=read_grid(path,c.get('sheet'),c.get('delimiter','auto'),c.get('encoding','auto'))
    h=_index(c.get('header_row',1),'Header row')-1
    if not 0<=h<len(rows)-1:raise ValueError('Invalid header row')
    headers=rows[h];data=[r for r in rows[h+1:] if any(r)]
    def col(key,default=None):
        v=c.get(key,default)
        if isinstance(v,str) and v in headers:
            if headers.count(v)>1:raise ValueError('Ambiguous duplicate column name; select by column index')
            return headers.index(v)
        i=_index(v,key)
        if not 0<=i<len(headers):raise ValueError('Invalid '+key)
        return i
    idc=col('id_column',0);orientation=c.get('orientation','samples_rows');role=c.get('role','phenotype')
    allowed={'phenotype','genotype','haplotype','covariates','kinship','groups','annotation','variant_map','gwas'}
    if role not in allowed:raise ValueError('Unknown data role')
    tokens=c.get('missing_tokens',MISSING)
    if not isinstance(tokens,(list,tuple,set)) or any(not isinstance(v,str) for v in tokens):raise ValueError('Missing tokens must be a list of strings')
    missing={v.strip() for v in tokens};missing.add('')
    selected=c.get('value_columns')
    if selected is not None and not isinstance(selected,(list,tuple)):raise ValueError('Value columns must be a list of column indexes')
    values=[_index(i,'Value column') for i in selected] if selected is not None else [i for i in range(len(headers)) if i!=idc]
    if orientation!='long' and (not values or len(set(values))!=len(values) or idc in values or any(i<0 or i>=len(headers) for i in values)):raise ValueError('Choose distinct value columns excluding the identifier')
    if not data:raise ValueError('No data rows follow the selected header')
    def unique(items,label):
        if any(not str(v).strip() for v in items):raise ValueError(label+': empty identifier')
        if len(set(items))!=len(items):raise ValueError(label+': duplicate identifiers; resolve repeated measurements explicitly')
    if orientation=='long':
        feature=col('feature_column');value=col('value_column')
        if len({idc,feature,value})!=3:raise ValueError('Sample, feature and value columns must differ')
        sample_ids=[];features=[];cells={}
        for r in data:
            s,f=r[idc],r[feature]
            if not s or not f:raise ValueError('Long table has an empty sample or feature ID')
            if (s,f) in cells:raise ValueError('Repeated sample–feature pair; select or aggregate replicates before import')
            if s not in sample_ids:sample_ids.append(s)
            if f not in features:features.append(f)
            cells[s,f]=r[value]
        if len(sample_ids)*len(features)>LIMIT:raise ValueError('Pivot would exceed 2 million cells')
        oh=['sample_id']+features;out=[[s]+[cells.get((s,f),'') for f in features] for s in sample_ids]
    elif orientation=='samples_columns':
        unique([r[idc] for r in data],'Row feature IDs');unique([headers[j] for j in values],'Column sample IDs')
        oh=['sample_id']+[r[idc] for r in data];out=[[headers[j]]+[r[j] for r in data] for j in values]
    elif orientation=='samples_rows':
        oh=['sample_id']+[headers[j] for j in values];out=[[r[idc]]+[r[j] for j in values] for r in data]
    elif orientation=='table':
        columns=[idc]+values;oh=[headers[j] for j in columns];out=[[r[j] for j in columns] for r in data]
    else:raise ValueError('Choose row/column orientation')
    unique(oh,'Output column names')
    if role in {'groups','annotation'} and c.get('column_mapping'):
        if orientation!='table':raise ValueError('Metadata mapping requires a record-table layout')
        mapping=c['column_mapping']
        if not isinstance(mapping,dict):raise ValueError('Column mapping must be an object')
        required={'sample_id','group'} if role=='groups' else {'hap_id'}
        if not required.issubset(mapping):raise ValueError('Map required metadata fields: '+', '.join(sorted(required)))
        allowed_fields={'sample_id','group'} if role=='groups' else {'hap_id','gene_id','og_id','reference_label'}
        if set(mapping)-allowed_fields:raise ValueError('Unknown metadata field')
        columns=[idc]+values;renames={}
        for key,v in mapping.items():
            if isinstance(v,str) and v in headers:
                if headers.count(v)>1:raise ValueError('Ambiguous duplicate mapped column name; choose an index')
                i=headers.index(v)
            else:i=_index(v,'Mapped column '+key)
            if i not in columns:raise ValueError('Keep the mapped metadata column: '+key)
            if i in renames:raise ValueError('Map each metadata field to a distinct source column')
            renames[i]=key
        oh=[renames.get(i,headers[i]) for i in columns]
        unique(oh,'Output metadata column names')
        identifier='sample_id' if role=='groups' else 'hap_id'
        j=oh.index(identifier)
        unique([r[j] for r in out],identifier)
        # Matrix readers use the first column as the identifier. Preserve every
        # selected metadata field while placing the mapped ID first.
        if j:
            order=[j]+[i for i in range(len(oh)) if i!=j]
            oh=[oh[i] for i in order];out=[[r[i] for i in order] for r in out]
    if c.get('analysis_destination')=='data' and role in {'groups','annotation'}:
        required={'sample_id','group'} if role=='groups' else {'hap_id'}
        if not required.issubset(oh):raise ValueError('Map required metadata fields: '+', '.join(sorted(required)))
        unique([r[oh.index('sample_id' if role=='groups' else 'hap_id')] for r in out],'Metadata identifiers')
    if role not in {'annotation','gwas','variant_map'}:
        id_position=oh.index('sample_id') if role=='groups' and 'sample_id' in oh else 0
        unique([r[id_position] for r in out],'Sample IDs')
    if role=='variant_map':
        mapping=c.get('column_mapping',{})
        required={'marker_id','chromosome','position'}
        if mapping:
            if not isinstance(mapping,dict):raise ValueError('Column mapping must be an object')
            if not required.issubset(mapping):raise ValueError('Map marker_id, chromosome and position')
            mapped=[]
            for key,v in mapping.items():
                if isinstance(v,str) and v in headers:
                    if headers.count(v)>1:raise ValueError('Ambiguous duplicate mapped column name; choose an index')
                    i=headers.index(v)
                else:i=_index(v,'Mapped column '+key)
                if not 0<=i<len(headers):raise ValueError('Mapped column not found: '+key)
                mapped.append(i)
            if len(set(mapped))!=len(mapped):raise ValueError('Map each output field to a distinct input column')
            oh=list(mapping);out=[[r[i] for i in mapped] for r in data]
        if not required.issubset(oh):raise ValueError('Variant map requires marker_id, chromosome, position columns')
        unique([r[oh.index('marker_id')] for r in out],'Marker IDs')
        for r in out:
            if not r[oh.index('chromosome')]:raise ValueError('Variant chromosome must not be empty')
            pos=r[oh.index('position')]
            pos_value=_index(pos,'Variant position')
            if pos_value<1:raise ValueError('Variant positions must be 1-based positive integers')
            r[oh.index('position')]=str(pos_value)
            if 'ref' in oh and 'alt' in oh:
                ref,alt=r[oh.index('ref')],r[oh.index('alt')]
                if not ref or not alt or ref==alt:raise ValueError('Variant REF and ALT must be nonempty and distinct')
                if 'effect_allele' in oh and r[oh.index('effect_allele')] not in (ref,alt):raise ValueError('Effect allele must match declared REF or ALT')
    categorical=role=='haplotype' and c.get('hap_encoding')=='categorical'
    numeric=role in {'phenotype','genotype','haplotype','kinship'} and not categorical
    missing_n=0
    for r in out:
        identifier=(oh.index('marker_id') if role=='variant_map' else
                    oh.index('sample_id') if role=='groups' and 'sample_id' in oh else
                    oh.index('hap_id') if role=='annotation' and 'hap_id' in oh else 0)
        for j in range(len(r)):
            if j==identifier:continue
            if r[j] in missing:r[j]='';missing_n+=1;continue
            if numeric:
                label=f'{r[0]} / {oh[j]}'
                if role in {'genotype','haplotype'}:
                    upper=1 if c.get('hap_encoding')=='binary' else 2
                    hardcalls=role=='haplotype' or c.get('hap_encoding')=='binary'
                    _,reason=_dosage_token(r[j],upper,hardcalls=hardcalls)
                    if reason:
                        raise ValueError(f'{label}: invalid original dosage {r[j]!r} for range [0,{upper}] ({reason})')
                else:
                    _number(r[j],missing,label)
    stream=io.StringIO();w=csv.writer(stream,delimiter='\t',lineterminator='\n');w.writerow(oh);w.writerows(out);text=stream.getvalue()
    receipt={'source':info,'mapping':c,'rows':len(out),'columns':len(oh),'missing_values':missing_n,'output_sha256':hashlib.sha256(text.encode()).hexdigest(),'normalization':'explicit orientation, selected columns and missing tokens; no aggregation or imputation'}
    return {'filename':role+'_standard.tsv','text':text,'headers':oh,'preview':out[:8],'receipt':receipt}

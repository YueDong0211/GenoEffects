"""Explicit, auditable matrix IO for the local haplotype workstation."""
from __future__ import annotations
import base64, csv, hashlib, io, json, math
from collections import Counter
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
import numpy as np
from numeric_json import finite_scalar

DEFAULT_MISSING = ['', 'NA', 'N/A', 'NaN', 'nan', 'NULL', 'null', '.']

def _table(file, kind):
    filename = str(file.get('filename', kind + '.tsv'))
    if 'data_base64' in file:
        try: raw = base64.b64decode(file['data_base64'], validate=True)
        except Exception as exc: raise ValueError(f'{kind}: invalid base64 file') from exc
    elif 'text' in file:
        raw = str(file['text']).encode('utf-8')
    else: raise ValueError(f'{kind}: supply text or data_base64')
    if filename.lower().endswith('.xlsx'):
        from openpyxl import load_workbook
        book = load_workbook(io.BytesIO(raw), read_only=True, data_only=False)
        sheet_name = file.get('sheet')
        if sheet_name and sheet_name not in book.sheetnames: raise ValueError(f'{kind}: sheet not found: {sheet_name}')
        sheet = book[sheet_name] if sheet_name else book.worksheets[0]
        rows=[]
        for row in sheet.iter_rows():
            if any(c.data_type == 'f' for c in row): raise ValueError(f'{kind}: Excel formulas found; export calculated values before import')
            rows.append(['' if c.value is None else str(c.value).strip() for c in row])
        sheet_used = sheet.title
        book.close()
    else:
        try: txt = raw.decode('utf-8-sig')
        except UnicodeDecodeError as exc: raise ValueError(f'{kind}: please save CSV/TSV as UTF-8') from exc
        first = next((line for line in txt.splitlines() if line.strip()), '')
        sep = '\t' if '\t' in first else ','
        rows = [[v.strip() for v in row] for row in csv.reader(io.StringIO(txt), delimiter=sep)]
        sheet_used = None
    rows = [row for row in rows if any(v != '' for v in row)]
    if len(rows) < 2: raise ValueError(f'{kind}: a header and at least one data row are required')
    width = len(rows[0])
    if width < 2: raise ValueError(f'{kind}: at least two columns are required')
    if any(len(row) != width for row in rows): raise ValueError(f'{kind}: inconsistent number of columns')
    header=rows[0]
    if any(not h for h in header): raise ValueError(f'{kind}: empty column name')
    duplicates=[k for k,v in Counter(header).items() if v>1]
    if duplicates: raise ValueError(f'{kind}: duplicate column names: {duplicates}')
    info={'filename':filename,'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw),'rows':len(rows)-1,'columns':width,'sheet':sheet_used}
    if file.get('normalization'):info['normalization']=file['normalization']
    return header,rows[1:],info

def _indexed(header, rows, kind):
    keys=[r[0] for r in rows]
    if any(not k for k in keys): raise ValueError(f'{kind}: empty row identifier')
    duplicates=[k for k,v in Counter(keys).items() if v>1]
    if duplicates: raise ValueError(f'{kind}: duplicate row identifiers: {duplicates}')
    return {r[0]:r[1:] for r in rows}

def _matrix(file, kind, orientation):
    header,rows,info=_table(file,kind)
    if orientation=='samples_columns':
        _indexed(header,rows,kind)
        header,rows=[header[0]]+[r[0] for r in rows], [[header[j]]+[r[j] for r in rows] for j in range(1,len(header))]
    elif orientation!='samples_rows': raise ValueError(f'{kind}: orientation must be samples_rows or samples_columns')
    index=_indexed(header,rows,kind)
    return header[1:],index,info

def _number(value, missing, label):
    if value in missing: return None
    if isinstance(value,str) and '/' in value:
        return finite_scalar(value,label)
    try: number=float(value)
    except (ValueError, TypeError) as exc: raise ValueError(f'{label}: non-numeric value {value!r}') from exc
    if not math.isfinite(number): raise ValueError(f'{label}: infinite or unrecognised non-finite value {value!r}')
    if number == 0:
        # float('1e-400') is zero: distinguish that range loss from a genuine
        # signed zero before binary/categorical rules can mistake it for 0.
        # Decimal construction is exact and does not apply a precision context.
        try: nonzero = Decimal(str(value)) != 0
        except InvalidOperation as exc: raise ValueError(f'{label}: invalid numeric value {value!r}') from exc
        if nonzero:
            raise ValueError(f'{label}: nonzero value {value!r} is below the representable float range; rescale the original data explicitly')
    return number


def _hard_call(token, missing, mode, label):
    """Check categorical support before binary64 can round a nearby value onto it."""
    if token in missing:
        return None
    maximum=1 if mode=='binary' else 2
    if token in ('0','1','2') and int(token)<=maximum:
        return float(token)
    if '/' in token or '|' in token:
        raise ValueError(f'{label}: {token!r} is ambiguous in a hard-call table; supply integer counts for {mode}, or import genetic GT fields through the VCF adapter')
    value=_number(token,missing,label)
    if value not in range(maximum+1):
        raise ValueError(f'{label}: {token!r} invalid for explicit {mode} encoding')
    if Decimal(token)!=int(value):
        raise ValueError(f'{label}: {token!r} is not an exact integer call for explicit {mode} encoding')
    return value

def _finite_mean(values, label='mean'):
    """Mean of admitted binary floats, without an overflowing intermediate sum.

    Accurate summation handles cancellation. Only an overflowing sum needs the
    exact rational fallback; its finite average can still be representable.
    No decimal rounding or scientific threshold is introduced.
    """
    if not values: raise ValueError(f'{label}: at least one value is required')
    try:
        total = math.fsum(values)
        result = total / len(values)
        nonzero = total != 0
    except OverflowError:
        exact = sum((Fraction.from_float(float(v)) for v in values), Fraction()) / len(values)
        result = float(exact)
        nonzero = exact != 0
    if not math.isfinite(result) or (nonzero and result == 0):
        raise ValueError(f'{label}: nonzero mean is outside the representable float range; rescale the original data explicitly')
    return result

# Bound the dense one-versus-rest representation before allocating it.
# This is an execution-resource budget, not a biological category threshold.
MAX_CATEGORICAL_CELLS = 5000000


def categorical_plan(loci, haplotypes, sample_ids, missing, max_cells=None):
    """Inspect literal categories without constructing their indicator matrix.

    Categories retain the uploaded spelling; A/G and G/A are not silently
    equated and no ploidy or allele dosage is inferred. Missing locus calls
    later remain missing in every indicator for that locus.
    """
    budget = MAX_CATEGORICAL_CELLS if max_cells is None else max_cells
    if not isinstance(budget, int) or isinstance(budget, bool) or budget < 1:
        raise ValueError('Categorical matrix cell budget must be a positive integer')
    if not sample_ids:
        raise ValueError('Categorical input requires aligned samples')
    categories=[];expanded=0
    for j,locus in enumerate(loci):
        values=sorted({haplotypes[s][j] for s in sample_ids if haplotypes[s][j] not in missing})
        if not values:
            raise ValueError(f'haplotype: all values missing for categorical locus {locus}')
        expanded += len(values)
        cells=len(sample_ids)*expanded
        if cells > budget:
            raise ValueError(f'Categorical one-versus-rest expansion would exceed the {budget:,} cell memory budget before allocation; '
                             'Category expansion exceeds the memory budget. Original inputs are retained; no categories or loci were dropped.')
        categories.append(values)
    return categories, {'sample_n':len(sample_ids),'source_locus_n':len(loci),
                        'expanded_feature_n':expanded,'expanded_cells':len(sample_ids)*expanded,
                        'cell_budget':budget,'checked_before_indicator_allocation':True,
                        'encoding':'categorical_one_vs_rest','label_identity':'literal_uploaded_labels',
                        'ploidy_inferred':False,'scope':'resource budget; not a biological filter'}


def _categorical_rows(sample_ids, haplotypes, categories, missing):
    return [[value for j,levels in enumerate(categories)
             for value in ([None]*len(levels) if haplotypes[s][j] in missing
                           else [float(haplotypes[s][j]==level) for level in levels])]
            for s in sample_ids]


def load_dataset(files: dict, options: dict | None = None, *, categorical_cell_budget=None) -> dict:
    from pipeline_preflight import input_options
    options={} if options is None else options
    input_options(options, file_roles={role for role, file in files.items() if file})
    for required in ['phenotype','haplotype']:
        if not files.get(required): raise ValueError(f'Missing required matrix: {required}')
    missing=set(options.get('missing_tokens',DEFAULT_MISSING))
    # Empty cells are always missing. -9 is a value unless explicitly included.
    missing.add('')
    traits,phen,pinfo=_matrix(files['phenotype'],'phenotype',options.get('phenotype_orientation','samples_rows'))
    loci,haps,hinfo=_matrix(files['haplotype'],'haplotype',options.get('haplotype_orientation','samples_rows'))
    shared=[s for s in phen if s in haps]
    if not shared:
        raise ValueError('No matching sample IDs. Check explicit row/column orientation; matrices were not automatically transposed.')
    hashes={'phenotype':pinfo,'haplotype':hinfo}
    report={'warnings':[], 'missing_tokens':sorted(missing),'orientation':{'phenotype':options.get('phenotype_orientation','samples_rows'),'haplotype':options.get('haplotype_orientation','samples_rows')},'alignment':{'phenotype_only':[s for s in phen if s not in haps],'haplotype_only':[s for s in haps if s not in phen]},'dropped_samples':[{'sample_id':s,'reason':'absent from haplotype matrix'} for s in phen if s not in haps]+[{'sample_id':s,'reason':'absent from phenotype matrix'} for s in haps if s not in phen],'replicate_unit':'one row per sample; duplicates rejected'}
    covar_names=[];covar=None
    if files.get('covariates'):
        ch,cr,ci=_table(files['covariates'],'covariates');covar=_indexed(ch,cr,'covariates');hashes['covariates']=ci
        lost=[s for s in shared if s not in covar]
        report['alignment']['missing_covariate_rows']=lost
        report['dropped_samples'] += [{'sample_id':s,'reason':'missing covariate row'} for s in lost]
        shared=[s for s in shared if s in covar]
        covar_names=ch[1:]
    kin=None;kin_names=None
    if files.get('kinship'):
        kh,kr,ki=_table(files['kinship'],'kinship');kin=_indexed(kh,kr,'kinship');kin_names=kh[1:];hashes['kinship']=ki
        if len(kin)!=len(kin_names) or set(kin)!=set(kin_names): raise ValueError('kinship: row and column sample IDs must form the same square matrix')
        lost=[s for s in shared if s not in kin]
        report['alignment']['missing_kinship_rows']=lost
        report['dropped_samples'] += [{'sample_id':s,'reason':'missing kinship row/column'} for s in lost]
        shared=[s for s in shared if s in kin]
    if not shared: raise ValueError('No samples remain after required matrix alignment')
    Y=[[_number(v,missing,f'phenotype {s}/{t}') for t,v in zip(traits,phen[s])] for s in shared]
    mode=options.get('hap_encoding','binary')
    names=[];mapping=[]
    if mode in ('binary','dosage'):
        X=[[_hard_call(v,missing,mode,f'haplotype {s}/{h}') for h,v in zip(loci,haps[s])] for s in shared]
        names=loci[:]
        mapping=[{'hap_id':h,'source_locus':h,'encoding':mode,'effect_unit':'per additional copy' if mode=='dosage' else 'carrier versus non-carrier'} for h in names]
    elif mode=='categorical':
        # An adapter may impose a stricter execution budget, never relax the
        # direct-intake ceiling. The check precedes construction of indicators.
        budget = MAX_CATEGORICAL_CELLS
        if categorical_cell_budget is not None:
            if isinstance(categorical_cell_budget, bool) or not isinstance(categorical_cell_budget, int) or categorical_cell_budget < 1:
                raise ValueError('Categorical matrix cell budget must be a positive integer')
            budget = min(budget, categorical_cell_budget)
        categories, expansion = categorical_plan(loci, haps, shared, missing, budget)
        report['categorical_expansion'] = expansion
        for locus,values in zip(loci,categories):
            for val in values:
                name=locus+'::'+val
                names.append(name);mapping.append({'hap_id':name,'source_locus':locus,'category':val,'encoding':'categorical_one_vs_rest','effect_unit':'category versus other observed categories of the same locus'})
        if len(set(names))!=len(names): raise ValueError('Expanded categorical labels collide; rename source loci/categories')
        X=_categorical_rows(shared, haps, categories, missing)
        report['warnings'].append('Categorical loci expanded as one-versus-rest indicators. These indicators are not independent loci; missing locus calls remain missing in every category.')
    else: raise ValueError('hap_encoding must be binary, dosage, or categorical')
    C=[[] for _ in shared];cn=[]
    if covar is not None:
        categorical=set(options.get('categorical_covariates',[]))
        unknown=categorical-set(covar_names)
        if unknown: raise ValueError(f'Unknown categorical_covariates: {sorted(unknown)}')
        for j,name in enumerate(covar_names):
            vals=[covar[s][j] for s in shared]
            if name in categorical:
                levels=sorted({v for v in vals if v not in missing})
                if not levels: raise ValueError(f'covariates: no observed category in {name}')
                if len(levels)==1 and any(v in missing for v in vals):
                    absent=[s for s,v in zip(shared,vals) if v in missing]
                    raise ValueError(f'covariates: {name} has one observed level and {len(absent)} missing value(s), including {absent[0]}; supply or explicitly exclude missing covariates before fitting')
                report.setdefault('covariate_encoding',[]).append({'column':name,'reference':levels[0],'levels':levels})
                for level in levels[1:]:
                    cn.append(name+'::'+level)
                    for i,v in enumerate(vals):C[i].append(None if v in missing else float(v==level))
            else:
                cn.append(name)
                for i,v in enumerate(vals):C[i].append(_number(v,missing,f'covariates {shared[i]}/{name}; categorical columns require explicit categorical_covariates'))
        if len(cn)!=len(set(cn)):
            raise ValueError('Expanded covariate labels collide; rename source columns or category labels')
    K=None
    if kin is not None:
        positions=[kin_names.index(s) for s in shared]
        K=np.asarray([[_number(kin[s][j],missing,'kinship') for j in positions] for s in shared],dtype=float)
        if not np.isfinite(K).all(): raise ValueError('kinship must contain complete finite numeric values after alignment')
        scale=float(np.max(np.abs(K)))
        # Validate shape in relative coordinates before any repair. A change
        # of positive units must not turn structural indefiniteness into noise.
        relative=K/scale if scale>0 else K.copy()
        relative_asym=float(np.max(np.abs(relative-relative.T)))
        relative_tol=1e-8 if scale>0 else 0.
        if relative_asym>relative_tol: raise ValueError(f'kinship is not symmetric (relative maximum difference {relative_asym:g}, tolerance {relative_tol:g})')
        relative=(relative+relative.T)/2
        eig,vec=np.linalg.eigh(relative);relative_etol=1e-8*float(np.max(np.abs(eig)))
        if float(eig.min()) < -relative_etol: raise ValueError(f'kinship is not positive semidefinite (relative minimum eigenvalue {eig.min():g})')
        repaired=bool(np.any(eig<0))
        if repaired:relative=(vec*np.maximum(eig,0))@vec.T
        with np.errstate(over='ignore',invalid='ignore'):K=relative*scale
        if not np.isfinite(K).all():raise ValueError('kinship repair exceeds the original numeric range; rescale the supplied matrix')
        report['kinship_check']={'max_asymmetry':relative_asym*scale,'symmetry_tolerance':relative_tol*scale,'minimum_eigenvalue_before':float(eig.min())*scale,'eigenvalue_tolerance':relative_etol*scale,'tiny_negative_eigenvalues_clipped':int(np.sum(eig<0)),'numerical_repair_applied':repaired or relative_asym>0,'validation_scale':scale,'relative_max_asymmetry':relative_asym,'relative_minimum_eigenvalue_before':float(eig.min()),'relative_eigenvalue_tolerance':relative_etol,'operation':'max-absolute-value relative validation; symmetrize within tolerance; clip only tiny relative negative eigenvalues; restore supplied units'}
        K=K.tolist()
    groups=[None for _ in shared]
    if files.get('groups'):
        gh,gr,gi=_table(files['groups'],'groups');hashes['groups']=gi
        if 'group' not in gh: raise ValueError('groups: required column group not found')
        sid=gh.index('sample_id') if 'sample_id' in gh else 0
        group=gh.index('group')
        if sid==group:raise ValueError('groups: sample identifiers and group labels require distinct columns')
        gidx=_indexed(['sample_id','group'],[[row[sid],row[group]] for row in gr],'groups')
        groups=[None if s not in gidx or gidx[s][0] in missing else gidx[s][0] for s in shared]
        report['alignment']['missing_group_labels']=[s for s,g in zip(shared,groups) if g is None]
    amap={}
    if files.get('annotation'):
        ah,ar,ai=_table(files['annotation'],'annotation');hashes['annotation']=ai
        if 'hap_id' not in ah: raise ValueError('annotation requires a hap_id column; gene_id, og_id and reference labels are optional')
        for row in ar:
            item=dict(zip(ah,row));key=item['hap_id']
            if not key or key in amap: raise ValueError(f'annotation: empty or duplicated hap_id: {key!r}')
            # Earlier ORYVIA assembly carrier exports used group_id for the
            # inferred orthogroup. Recognize their sequence-based identifiers;
            # arbitrary sample groups do not identify orthogroups.
            assembly_group = str(item.get('group_id', '')).strip()
            cds_digest = str(item.get('cds_sha256', '')).strip()
            is_assembly_marker = (len(cds_digest) == 64 and
                                  all(c in '0123456789abcdef' for c in cds_digest) and
                                  assembly_group and key == assembly_group + '_' + cds_digest)
            labels = [[assembly_group]] if is_assembly_marker else []
            for field in ('og_id', 'og', 'OG'):
                value = str(item.get(field, '')).strip()
                parsed = sorted({label.strip() for label in value.split(';') if label.strip() and label.strip() not in missing})
                if parsed:
                    labels.append(parsed)
            if labels and any(group != labels[0] for group in labels[1:]):
                raise ValueError(f'annotation: conflicting orthogroup columns for hap_id {key!r}')
            item['og_id']=';'.join(labels[0]) if labels else ''
            # Preserve the canonical missing marker even when an alias contained the original token.
            for field in ('og', 'OG'):
                if field in item:
                    item[field]=item['og_id']
            amap[key]=item
    annotations=[]
    for info in mapping:
        ann=dict(amap.get(info['hap_id'],amap.get(info['source_locus'],{})))
        if info['encoding']=='categorical_one_vs_rest' and info['hap_id'] not in amap:
            alleles={k:ann.pop(k) for k in ('ref','alt','effect_allele','other_allele') if k in ann}
            if alleles:ann['source_alleles']=alleles
        ann.update(info);ann.setdefault('og_id','');annotations.append(ann)
    report['alignment']['retained_sample_ids']=shared
    report['alignment']['retained_n']=len(shared)
    report['matrix_dimensions']={'Y':[len(shared),len(traits)],'X':[len(shared),len(names)],'C':[len(shared),len(cn)]}
    report['missing_counts']={'phenotype':sum(v is None for row in Y for v in row),'haplotype':sum(v is None for row in X for v in row),'covariates':sum(v is None for row in C for v in row)}
    report['effect_interpretation']='Model-adjusted association on the supplied phenotype scale; phenotype direction is configured in the analysis.'
    return {'Y':Y,'X':X,'sample_ids':shared,'trait_names':traits,'hap_names':names,'C':C,'covariate_names':cn,'K':K,'groups':groups,'annotations':annotations,'input_report':report,'source_hashes':hashes,'encoding':{'mode':mode,'features':mapping,'missing_tokens':sorted(missing)}}

def convert_long(text, kind='phenotype', sample_col='sample_id', feature_col='trait', value_col='value', aggregate='error'):
    header,rows,_=_table({'filename':'long.tsv','text':text},'long table')
    for name in [sample_col,feature_col,value_col]:
        if name not in header: raise ValueError(f'Long table: column not found: {name}')
    if aggregate not in ('error','mean'): raise ValueError('aggregate must be error or mean')
    if kind not in ('phenotype','haplotype'): raise ValueError('kind must be phenotype or haplotype')
    if kind=='haplotype' and aggregate=='mean': raise ValueError('Haplotype replicate averaging is not allowed; reconcile genotype calls explicitly')
    indices=[header.index(name) for name in [sample_col,feature_col,value_col]]
    if len(set(indices))!=3: raise ValueError('Long table sample, feature and value columns must be distinct')
    cells={};samples=[];features=[]
    for row in rows:
        s,f,v=[row[j] for j in indices]
        if not s or not f: raise ValueError('Long table contains an empty sample or feature identifier')
        if f=='sample_id': raise ValueError('Long table feature collides with the output sample_id column')
        if s not in samples:samples.append(s)
        if f not in features:features.append(f)
        cells.setdefault((s,f),[]).append(v)
    duplicates=[{'sample_id':s,'feature':f,'replicates':len(v)} for (s,f),v in cells.items() if len(v)>1]
    if duplicates and aggregate=='error': raise ValueError('Repeated sample-feature observations; explicitly choose phenotype replicate mean or resolve duplicates. First: '+json.dumps(duplicates[0]))
    out=io.StringIO(newline='');writer=csv.writer(out);writer.writerow(['sample_id']+features)
    for s in samples:
        output=[]
        for f in features:
            vs=cells.get((s,f),[])
            if aggregate=='mean' and vs:
                numbers=[_number(v,set(DEFAULT_MISSING),'long phenotype') for v in vs];numbers=[v for v in numbers if v is not None]
                output.append(_finite_mean(numbers, f'long phenotype {s}/{f}') if numbers else '')
            else:output.append(vs[0] if vs else '')
        writer.writerow([s]+output)
    return {'csv':out.getvalue(),'filename':kind+'_matrix.csv','report':{'samples':len(samples),'features':len(features),'input_rows':len(rows),'duplicate_cells':duplicates,'aggregation':aggregate,'replicate_unit':'sample-level mean of supplied observations; no replicate-level precision retained' if aggregate=='mean' else 'one value per sample-feature','missing_output_cells':sum((s,f) not in cells for s in samples for f in features)}}

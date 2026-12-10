"""Lossless GWAS summary harmonization and explicit effect/SE posterior fitting.

Summary associations retain variant identity. An annotation map does not turn a
variant coefficient into a haplotype coefficient or create individual records.
"""
from __future__ import annotations
import csv, hashlib, io, json, math, re, sys
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation, localcontext
from pathlib import Path

VERSION = '1.0.0'
REFERENCES = [
 {'title':'rMVP current output implementation','url':'https://github.com/xiaolei-lab/rMVP/blob/master/R/MVP.r','supports':'Model tables contain Effect, SE and trait.MODEL; full pmap versus selected pmap.signal.'},
 {'title':'rMVP documentation','url':'https://github.com/xiaolei-lab/rMVP','supports':'Report tables may contain only marker, chromosome, position and P.'},
 {'title':'PLINK 2 file formats','url':'https://www.cog-genomics.org/plink/2.0/formats#glm_linear','supports':'BETA, SE, A1, TEST and OR/log-OR SE semantics.'},
 {'title':'GEMMA manual','url':'https://github.com/genetics-statistics/GEMMA/blob/master/doc/manual.pdf','supports':'Association output beta, se, p_wald, p_lrt and p_score remain distinct.'},
 {'title':'Multivariate adaptive shrinkage','url':'https://doi.org/10.1038/s41588-018-0268-8','supports':'Joint shrinkage of effect estimates with standard errors.'},
 {'title':'False discovery rates: a new deal','url':'https://doi.org/10.1093/biostatistics/kxw041','supports':'Adaptive shrinkage and local false sign rate.'},
 {'title':'mashr input and correlations','url':'https://stephenslab.github.io/mashr/articles/intro_correlations.html','supports':'Matched effect/SE arrays and estimation error correlation.'}
]
ALIASES = {
 'marker_id':['marker_id','SNP','SNP_ID','rs','rsid','ID','variant_id','Marker','haplotype_id','HAPLOTYPE','HAP','hap_id'],
 'chromosome':['chromosome','chr','#CHROM','CHROM'],
 'position':['position','pos','ps','bp','base_pair_location'],
 'p_value':['p_value','pvalue','p','p_wald','P.value','P.value.MLM'],
 'beta':['beta','effect','estimate','b'],
 'se':['se','standard_error','stderr','beta_se','LOG(OR)_SE'],
 'residual_df':['residual_df','df_residual'],
 'trait':['trait','phenotype','Trait'], 'model':['model','method'],
 'effect_allele':['effect_allele','A1','allele1','EA'],
 'other_allele':['other_allele','OMITTED','A2','allele0','NEA'],
 'n':['n','N','OBS_CT','n_obs'], 'test':['TEST'],
 'effect_unit':['effect_unit','unit'], 'effect_direction':['effect_direction','favorable_direction'],
 'effect_scale':['effect_scale','beta_scale'], 'se_scale':['se_scale','standard_error_scale','stderr_scale'],
 'odds_ratio':['OR','odds_ratio'], 'neg_log10_p':['NEG_LOG10_P','minus_log10_p','neg_log_10_p_value'],
 'hap_id':['hap_id','Hap'], 'og_id':['og_id','OG'], 'block_id':['block_id','haplotype_block','block'], 'phase':['phase','phasing_status']}
MISSING={'','na','nan','null','none','.','n/a'}
MAX_BYTES=20*1024*1024

def _key(s): return re.sub(r'[^a-z0-9]','',str(s).lower())

def read_table(text):
    if not isinstance(text,str) or not text.strip(): raise ValueError('A header and data rows are required.')
    if len(text.encode('utf-8'))>MAX_BYTES: raise ValueError('The import limit is 20 MB per table.')
    text=text.lstrip('\ufeff'); lines=[x for x in text.splitlines() if x.strip()]
    if not lines: raise ValueError('The table is empty.')
    first=lines[0]
    delimiter='\t' if '\t' in first else ',' if ',' in first else ';' if ';' in first else None
    if delimiter:
        values=list(csv.reader(io.StringIO('\n'.join(lines)),delimiter=delimiter))
    else: values=[re.split(r'\s+',x.strip()) for x in lines]
    headers=[x.strip() for x in values[0]]
    if any(not h for h in headers) or len(set(headers))!=len(headers): raise ValueError('Column names must be non-empty and unique.')
    rows=[]
    for i,v in enumerate(values[1:],2):
        if len(v)!=len(headers): raise ValueError(f'Line {i}: expected {len(headers)} columns, found {len(v)}.')
        rows.append(dict(zip(headers,[x.strip() for x in v])))
    if not rows: raise ValueError('No data rows were found.')
    return headers,rows

def _mapping(headers,explicit):
    out={}; by=defaultdict(list)
    for h in headers: by[_key(h)].append(h)
    for target,aliases in ALIASES.items():
        if target in explicit:
            value=explicit[target]
            if not value: continue
            if value not in headers: raise ValueError(f'Mapped column not found: {value}')
            out[target]=value;continue
        for alias in aliases:
            hits=by.get(_key(alias),[])
            if len(hits)==1:out[target]=hits[0];break
    return out

def _num(value,field,errors,nonnegative=False,positive=False,integer=False):
    if value is None or str(value).lower() in MISSING:return None
    try: x=float(value)
    except (TypeError,ValueError): errors.append(f'invalid_{field}');return None
    # Test the mantissa, not exponent digits: 0e-1000 is an exact zero.
    if x==0 and any(c in '123456789' for c in str(value).lower().split('e',1)[0]):
        errors.append(f'nonzero_{field}_underflows_binary64');return None
    if not math.isfinite(x) or (positive and x<=0) or (nonnegative and x<0) or (integer and not x.is_integer()):
        errors.append(f'invalid_{field}');return None
    return int(x) if integer else x


def _p_error(error):
    return error in ('invalid_p_value','invalid_neg_log10_p',
                     'nonzero_p_value_underflows_binary64','nonzero_neg_log10_p_underflows_binary64')


def _effect_only_error(error):
    """Effect diagnostics do not remove an independently reported association P."""
    return error in ('invalid_effect_unit','invalid_effect_direction','invalid_effect_scale',
                     'invalid_se_scale','effect_and_se_scale_mismatch',
                     'se_scale_conflicts_with_log_OR_SE_column') or any(
               error in (f'invalid_{field}',f'nonzero_{field}_underflows_binary64')
               for field in ('beta','se','odds_ratio','residual_df'))


def _underflow_p_log(value):
    """A decimal P can have a finite log even when binary64 P is unavailable."""
    try:
        exact=Decimal(str(value))
        if not exact.is_finite() or not 0<exact<=1:return None
        with localcontext() as context:
            context.prec=40
            result=float(-exact.log10())
        return result if math.isfinite(result) else None
    except (InvalidOperation,ValueError,OverflowError):return None

def _effect_metadata(get,payload,field,errors,default=''):
    """Resolve row declarations before shared defaults, without inventing labels."""
    for value in (get(field),payload.get(field)):
        if value is None:continue
        if not isinstance(value,str):
            errors.append('invalid_'+field);return default
        value=value.strip()
        if value.lower() not in MISSING:return value
    return default

def _bh(rows):
    # A rounded/reported zero without a saved magnitude has unknown ordering
    # among extreme probabilities. It changes adjusted values for the entire
    # declared family; do not invent infinity or silently remove that member.
    if any(r['p_value']==0 and r.get('neg_log10_p') is None for r in rows):
        for row in rows:
            row['input_subset_bh_n']=len(rows)
            row['input_subset_bh_q']=None
            row['input_subset_bh_neg_log10_q']=None
            row['input_subset_bh_status']='unavailable_reported_zero_without_log'
            row['notes'].append('family_BH_unavailable_supply_original_negative_log10_P_for_reported_zero')
        return
    for row in rows:row['input_subset_bh_status']='computed'
    # Preserve the historical arithmetic when every usable P is representable.
    # Log-only rows remain members of the same family; they must not reduce m.
    if any((r['p_value'] is None or r['p_value'] < sys.float_info.min)
           and r.get('neg_log10_p') is not None for r in rows):
        valid=[r for r in rows if r['p_value'] is not None or r.get('neg_log10_p') is not None]
        def score(r):
            if r.get('neg_log10_p') is not None:return r['neg_log10_p']
            return -math.log10(r['p_value']) if r['p_value'] is not None else r['neg_log10_p']
        ordered=sorted(valid,key=score,reverse=True);n=len(ordered);bound=0.
        for k in range(n-1,-1,-1):
            row=ordered[k];bound=max(bound,score(row)-math.log10(n/(k+1)))
            row['input_subset_bh_n']=n
            row['input_subset_bh_neg_log10_q']=bound if math.isfinite(bound) else None
            q=10.**(-bound)
            row['input_subset_bh_q']=q if q>0 or not math.isfinite(bound) else None
            if q==0 and math.isfinite(bound):row['notes'].append('bh_q_underflows_binary64_log_preserved')
        return
    indexes=sorted([i for i,r in enumerate(rows) if r['p_value'] is not None],key=lambda i:rows[i]['p_value'])
    bound=1.;n=len(indexes)
    for k in range(n-1,-1,-1):
        idx=indexes[k];bound=min(bound,rows[idx]['p_value']*n/(k+1));rows[idx]['input_subset_bh_q']=bound
        rows[idx]['input_subset_bh_n']=n
        rows[idx]['input_subset_bh_neg_log10_q']=-math.log10(bound) if bound>0 else None

def normalize_gwas(payload):
    text=payload.get('text','');headers,source_rows=read_table(text)
    selected=str(payload.get('format','auto'));mapping=_mapping(headers,payload.get('mapping') or {})
    if 'marker_id' not in mapping: raise ValueError('Choose the marker identifier column.')
    dynamic=[h for h in headers if re.search(r'\.(GLM|MLM|FarmCPU)$',h,re.I)]
    if 'p_value' not in mapping and 'neg_log10_p' not in mapping and dynamic:
        if len(dynamic)>1: raise ValueError('Choose one trait.MODEL P column; Effect and SE must come from that same model.')
        mapping['p_value']=dynamic[0]
    has_effect_se='se' in mapping and bool({'beta','odds_ratio'}&mapping.keys())
    if 'p_value' not in mapping and 'neg_log10_p' not in mapping and not has_effect_se:
        raise ValueError('Choose a P column, or provide both effect and standard-error columns.')
    inferred_trait='';inferred_model=''
    pcol=mapping.get('p_value','')
    if re.search(r'\.(GLM|MLM|FarmCPU)$',pcol,re.I): inferred_trait,inferred_model=pcol.rsplit('.',1)
    detected=('rmvp' if dynamic else 'gemma' if 'p_wald' in headers and 'rs' in headers else 'plink2' if 'TEST' in headers and 'A1' in headers else 'standard')
    fmt=detected if selected=='auto' else selected
    marker_type=payload.get('marker_type') or ('haplotype' if _key(mapping['marker_id']) in ('hap','hapid','haplotype','haplotypeid') else 'variant')
    if marker_type not in ('variant','haplotype','pattern'):raise ValueError('marker_type must be variant, haplotype or pattern.')
    annotations=defaultdict(list);map_hash=None
    if payload.get('hap_map_text'):
        mh,mr=read_table(payload['hap_map_text']);mm=_mapping(mh,{})
        if 'marker_id' not in mm or not ({'hap_id','og_id'}&mm.keys()):raise ValueError('The optional map needs marker_id and hap_id or og_id.')
        for row in mr:
            annotations[row[mm['marker_id']]].append({'hap_id':row.get(mm.get('hap_id',''),'') or None,'og_id':row.get(mm.get('og_id',''),'') or None,'source':row})
        map_hash=hashlib.sha256(payload['hap_map_text'].encode()).hexdigest()
    rows=[]
    for source_number,s in enumerate(source_rows,2):
        def get(k,default=''):return s.get(mapping.get(k,''),default)
        errors=[];notes=[];marker=get('marker_id');trait=get('trait') or payload.get('trait') or inferred_trait or '';model=get('model') or payload.get('model') or inferred_model or fmt
        if not marker or marker.lower() in MISSING:errors.append('missing_marker_id')
        if not trait:errors.append('missing_trait')
        test=get('test');included=not test or test.upper() in ('ADD','REPORTED_MARKER_EFFECT')
        if not included:notes.append('non_additive_test_retained_not_fitted')
        p=_num(get('p_value'),'p_value',errors,nonnegative=True)
        if p is not None and p>1:errors.append('invalid_p_value');p=None
        logp=_num(get('neg_log10_p'),'neg_log10_p',errors,nonnegative=True)
        subnormal_text=None
        if p is not None and 0<p<sys.float_info.min:
            subnormal_text=str(Decimal(str(get('p_value'))))
        if p is not None and p>0 and (logp is not None or subnormal_text is not None):
            raw_log=_underflow_p_log(subnormal_text) if subnormal_text is not None else -math.log10(p)
            if logp is not None and logp!=raw_log:
                # The mapped raw P defines the BH family and the plotted score.
                # Its separately reported logarithm remains verbatim in source.
                notes.append('saved_log_p_differs_raw_p_log_used')
            logp=raw_log
        if 'nonzero_p_value_underflows_binary64' in errors:
            exact_log=_underflow_p_log(get('p_value'))
            if exact_log is not None:
                errors.remove('nonzero_p_value_underflows_binary64')
                if logp is not None and logp!=exact_log:
                    # The supplied decimal P is authoritative; a separately
                    # rounded/conflicting log is retained in source, not used
                    # to invent a new statistical exclusion tolerance.
                    notes.append('saved_log_p_differs_raw_p_log_used')
                logp=exact_log;notes.append('nonzero_p_underflows_binary64_raw_and_log_preserved')
        if p is None and logp is not None:
            converted=10.**(-logp)
            p=converted if converted>0 else None
            notes.append('p_from_saved_neg_log10_p' if converted>0 else 'p_unrepresentable_neg_log10_p_preserved')
        if p==0:notes.append('reported_zero_p_preserved_not_exact_zero_probability')
        beta=_num(get('beta'),'beta',errors);se=_num(get('se'),'se',errors,positive=True)
        odds=_num(get('odds_ratio'),'odds_ratio',errors,positive=True)
        unit=_effect_metadata(get,payload,'effect_unit',errors)
        # Existing tables without a scale declaration retain the linear default.
        # A supplied scale column must not be discarded or silently completed.
        scale=_effect_metadata(get,payload,'effect_scale',errors,
                               '' if 'effect_scale' in mapping or 'effect_scale' in payload else 'linear')
        if not scale or scale.lower()=='unknown':errors.append('invalid_effect_scale')
        se_scale=_effect_metadata(get,payload,'se_scale',errors)
        if _key(mapping.get('se',''))=='logorse':
            if se_scale and se_scale!='log_odds':errors.append('se_scale_conflicts_with_log_OR_SE_column')
            se_scale='log_odds'
        if se_scale and scale and se_scale!=scale:errors.append('effect_and_se_scale_mismatch')
        if beta is None and odds is not None:
            if scale=='log_odds' and se_scale=='log_odds':
                beta=math.log(odds);notes.append('beta_log_of_saved_OR');unit=unit or 'log_odds_per_effect_allele'
            else:notes.append('OR_requires_explicit_log_odds_SE_scale')
        direction=_effect_metadata(get,payload,'effect_direction',errors,'unknown')
        if direction not in ('lower','higher','unknown'):errors.append('invalid_effect_direction');direction='unknown'
        pos=_num(get('position'),'position',errors,positive=True,integer=True)
        n=_num(get('n'),'n',errors,positive=True,integer=True)
        residual_df=_num(get('residual_df'),'residual_df',errors,positive=True)
        row={'source_row':source_number,'marker_id':marker,'entity_type':marker_type+'_summary','marker_type':marker_type,'block_id':get('block_id') or None,'phase':get('phase') or None,'chromosome':get('chromosome') or None,'position':pos,
             'trait':str(trait),'model':str(model),'test':test or 'reported_marker_effect','p_value':p,'neg_log10_p':logp,
             'p_magnitude_status':'known_from_saved_log' if p in (None,0) and logp is not None else 'known_positive_probability' if p is not None and p>0 else 'reported_zero_magnitude_unknown' if p==0 else 'unavailable',
             'beta':beta,'se':se,'odds_ratio':odds,'effect_allele':get('effect_allele') or None,'other_allele':get('other_allele') or None,
             'effect_direction':direction,'effect_unit':unit,'effect_scale':scale,'se_scale':se_scale or None,'n':n,'input_subset_bh_q':None,
             'input_subset_bh_neg_log10_q':None,'input_subset_bh_n':None,'input_subset_bh_status':None,
             'annotations':annotations.get(marker,[]),'errors':errors,'notes':notes,'source':s,'included_test':included,
             'effect_se_valid':beta is not None and se is not None and included and not any(not _p_error(x) for x in errors),
             'p_value_valid':(p is not None or logp is not None) and included and all(_effect_only_error(x) for x in errors),'posterior_ready':False}
        if subnormal_text is not None:
            row['p_value_decimal']=subnormal_text
        from variant_tags import classify_variant
        declared=s.get('declared_variant_type') or s.get('variant_type') or None
        if 'residual_df' in mapping:
            row['residual_df']=residual_df
        ref=s.get('ref') or s.get('REF');alt=s.get('alt') or s.get('ALT')
        row.update(classify_variant(ref,alt))
        row.update(ref=ref or None,alt=alt or None,declared_variant_type=declared)
        rows.append(row)
    counts=Counter((r['marker_id'],r['trait'],r['model'],r['effect_allele'] or '',r['test']) for r in rows)
    for r in rows:
        if counts[(r['marker_id'],r['trait'],r['model'],r['effect_allele'] or '',r['test'])]>1:
            r['errors'].append('duplicate_marker_trait_model_allele_test');r['effect_se_valid']=False;r['p_value_valid']=False
        r['status']='invalid' if r['errors'] else 'effect_se_available' if r['effect_se_valid'] else 'association_only'
    grouped=defaultdict(list);p_grouped=defaultdict(list)
    for r in rows:
        if r['included_test'] and not any(not _p_error(x) for x in r['errors']):grouped[(r['trait'],r['model'])].append(r)
        if r['p_value_valid']:p_grouped[(r['trait'],r['model'])].append(r)
    for group in p_grouped.values():_bh(group)
    declared={k:payload.get(k,False) is True for k in ('full_results','effect_coding_confirmed','comparable_effects_confirmed')}
    blocks=[]
    for k,v in declared.items():
        if not v:blocks.append(k+'_required')
    valid=[r for r in rows if r['included_test']]
    if any(any(not _p_error(x) for x in r['errors']) for r in valid):blocks.append('resolve_invalid_or_duplicate_rows')
    if not valid or any(not r['effect_se_valid'] for r in valid):blocks.append('effect_and_positive_se_required_for_all_included_rows')
    if any(r['effect_direction']=='unknown' for r in valid):blocks.append('favorable_direction_required')
    if any(not r['effect_unit'] for r in valid):blocks.append('effect_unit_required')
    for key,group in grouped.items():
        if len(group)<2:blocks.append('at_least_two_markers_per_trait_model')
        if len({(r['effect_unit'],r['effect_direction'],r['effect_scale']) for r in group})>1:blocks.append('inconsistent_within_trait_effect_scale_or_direction')
    blocks=list(dict.fromkeys(blocks))
    for r in rows:r['posterior_ready']=r['effect_se_valid'] and not blocks
    return {'schema':'oryvia.gwas_summary.v1','adapter_version':VERSION,'status':'NORMALIZED','format':fmt,'source_columns':headers,'column_mapping':mapping,
      'rows':rows,'row_count':len(rows),'summary':{'effect_se_rows':sum(r['effect_se_valid'] for r in rows),'invalid_rows':sum(bool(r['errors']) for r in rows),'association_only_rows':sum(r['status']=='association_only' for r in rows),'traits':sorted({r['trait'] for r in rows}),'models':sorted({r['model'] for r in rows})},
      'posterior':{'ready':not blocks,'blockers':blocks,'available_backend':'single_trait_eb','native_mash_helper':'requires_one_model_shared_allele_orientation_and_at_least_two_traits','matrix_modules':'individual_phenotype_and_haplotype_matrices_required_for_carriers_LOO_subgroups'},
      'declarations':declared,'provenance':{'source_name':str(payload.get('source_name','pasted_table')),'source_sha256':hashlib.sha256(text.encode()).hexdigest(),'map_sha256':map_hash,'source_text':text,'map_text':payload.get('hap_map_text',''),'raw_values_preserved':True,'p_to_effect_inference':False,'SNP_to_Hap_effect_inference':False,'marker_type':marker_type,'multiple_testing_scope':'BH reference within uploaded valid additive rows per trait/model; not genome-wide correction if subset uploaded','annotation_scope':'user_provided_links_only; variant effect not reassigned to Hap or OG'},'references':REFERENCES}

def table_tsv(rows):
    stream=io.StringIO();fields=list(dict.fromkeys(k for row in rows for k in row));writer=csv.writer(stream,delimiter='\t',lineterminator='\n');writer.writerow(fields)
    for row in rows:
        vals=[]
        for field in fields:
            v=row.get(field)
            if field=='p_value' and isinstance(v,(int,float)) and 0<v<sys.float_info.min and row.get('neg_log10_p') is not None:
                # Preserve raw decimal tails on re-import. A log-only input
                # keeps its separate log column instead of a rounded P token.
                v=row.get('p_value_decimal')
            if v is None:v=''
            if isinstance(v,(dict,list)):v=json.dumps(v,ensure_ascii=False,separators=(',',':'))
            # Spreadsheet-safe string export; original strings remain exact in JSON.
            if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')):v="'"+v
            vals.append(v)
        writer.writerow(vals)
    return '\ufeff'+stream.getvalue()

def write_import(result,outdir):
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    (out/'normalized_gwas.tsv').write_text(table_tsv(result['rows']),encoding='utf-8')
    (out/'normalized_gwas.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (out/'source_table.txt').write_text(result['provenance']['source_text'],encoding='utf-8')
    (out/'references.json').write_text(json.dumps(REFERENCES,ensure_ascii=False,indent=2),encoding='utf-8')
    if result['provenance'].get('map_text'):(out/'source_annotations.txt').write_text(result['provenance']['map_text'],encoding='utf-8')
    return [str(p) for p in out.iterdir() if p.is_file()]

def validate_summary_se_request(rows, cfg):
    """Validate an explicit SE rule before creating a result or fitting part of a table."""
    from engine import _eb_se_adjustment, _known_df
    requested = _eb_se_adjustment(cfg)
    if requested != 't_tail_match':
        return
    if cfg.get('backend', 'single_trait_eb') != 'single_trait_eb':
        raise ValueError('eb_se_adjustment=t_tail_match requires the single_trait_eb backend for summary data.')
    missing = [r for r in rows if r.get('posterior_ready') and _known_df(r.get('residual_df')) is None]
    if missing:
        examples = ', '.join(str(r['marker_id']) for r in missing[:3])
        raise ValueError(f'eb_se_adjustment=t_tail_match requires a positive finite residual_df from the fitted '
                         f'first-stage model for every fitted row; missing for {len(missing)} row(s) ({examples}). '
                         'The sample size n does not determine residual_df.')


def run_summary_posterior(normalized,outdir,config=None):
    """Fit existing EB or native mash to declared, unselected summary effects.

    Returns a standalone summary result, never an individual-level dataset.
    No missing standard errors, effect signs or haplotypes are fabricated.
    """
    import numpy as np
    from engine import _eb_se_summary, _eb_standard_errors, _mixture_fit, _plain
    from mash_bridge import mixture_summary, run_mash
    cfg=dict(config or {});backend=cfg.get('backend','single_trait_eb')
    if not normalized.get('posterior',{}).get('ready'):raise ValueError('Posterior inputs incomplete: '+', '.join(normalized.get('posterior',{}).get('blockers',[])))
    if backend not in ('single_trait_eb','mashr'):raise ValueError('Unknown summary posterior backend.')
    validate_summary_se_request(normalized['rows'], cfg)
    credible=float(cfg.get('credible_mass',.90));delta=float(cfg.get('delta',0))
    if not .5<credible<1 or not math.isfinite(delta) or delta<0:raise ValueError('Use 0.5 < credible_mass < 1 and a finite nonnegative delta.')
    selected=[dict(r) for r in normalized['rows'] if r['posterior_ready']]; groups=defaultdict(list)
    for r in selected:groups[(r['trait'],r['model'])].append(r)
    delta_by_trait=cfg.get('delta_by_trait',{})
    if not isinstance(delta_by_trait,dict) or set(delta_by_trait)-{r['trait'] for r in selected}:raise ValueError('delta_by_trait must map known traits to nonnegative effect thresholds.')
    for value in delta_by_trait.values():
        if not math.isfinite(float(value)) or float(value)<0:raise ValueError('Every trait-specific delta must be finite and nonnegative.')
    contracts=defaultdict(set)
    for r in selected:contracts[r['trait']].add((r['effect_unit'],r['effect_scale']))
    if delta>0 and len({(r['effect_unit'],r['effect_scale']) for r in selected})>1 and not set(contracts)<=set(delta_by_trait):raise ValueError('Different effect units or scales require an explicit delta_by_trait for positive practical-effect thresholds; alternatively, select a compatible trait-model group and run it separately.')
    for trait,values in contracts.items():
        if float(delta_by_trait.get(trait,delta))>0 and len(values)>1:raise ValueError('Positive practical-effect thresholds for one trait require a common unit and scale across source models; run incompatible model groups separately.')
    result=[];priors=[];out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    if backend=='single_trait_eb':
        for (trait,model),group in groups.items():
            trait_delta=float(delta_by_trait.get(trait,delta))
            B=np.array([r['beta'] for r in group])
            S=_eb_standard_errors(group,cfg)
            for row in group:
                row.setdefault('summary_likelihood','normal_fixed_estimated_se; finite_residual_df_not_integrated')
            w,mu,sd,fit,logw=_mixture_fit(B,S,cfg,return_log_weights=True)
            se_summary=_eb_se_summary(group,cfg)
            fit['assumptions']['standard_errors_fixed']=se_summary['statement']
            fit['eb_se_adjustment']={k:v for k,v in se_summary.items() if k!='statement'}
            unit=normalized.get('provenance',{}).get('hypothesis_unit') or normalized.get('provenance',{}).get('marker_type','variant')
            count=fit.pop('unique_patterns')
            fit[{'pattern':'unique_patterns','haplotype':'unique_haplotypes'}.get(unit,'unique_variants')]=count
            fit['unique_test_units']=count;fit['hypothesis_unit']=unit
            fit['dependence']=unit+'_marginal_composite_likelihood; LD_not_removed; between_test_correlation_not_removed; prior_uncertainty_not_integrated'
            priors.append({'trait':trait,'source_model':model,**_plain(fit)})
            if not fit['converged']:raise ArithmeticError('Mixture optimization did not converge; posterior ranking withheld.')
            for i,r in enumerate(group):
                sign=-1 if r['effect_direction']=='lower' else 1
                result.append({**r,'posterior_model':'single_trait_eb','delta':trait_delta,
                               **mixture_summary(w[i],mu[i]*sign,sd[i],trait_delta,credible,
                                                 log_weights=logw[i],component_support=fit['pi']>0)})
    else:
        if delta_by_trait and any(float(v)!=delta for v in delta_by_trait.values()):raise ValueError('Trait-specific practical-effect thresholds currently use the single-trait EB backend.')
        import pandas as pd
        models={r['model'] for r in selected};traits=sorted({r['trait'] for r in selected})
        if len(models)!=1 or len(traits)<2:raise ValueError('Native mash requires one source model and at least two traits.')
        marker_rows=defaultdict(list)
        for r in selected:marker_rows[r['marker_id']].append(r)
        if any(len({r['effect_allele'] for r in rs})!=1 or not rs[0]['effect_allele'] for rs in marker_rows.values()):raise ValueError('Native mash requires explicit, identical effect-allele coding for each marker across traits.')
        if len({r['effect_scale'] for r in selected})!=1:raise ValueError('Native mash requires a declared common effect scale.')
        ids=sorted(marker_rows);B=pd.DataFrame(np.nan,index=ids,columns=traits);S=B.copy();lookup={}
        for r in selected:
            if (r['marker_id'],r['trait']) in lookup:raise ValueError('Duplicate marker×trait rows cannot enter native mash.')
            B.at[r['marker_id'],r['trait']]=r['beta'];S.at[r['marker_id'],r['trait']]=r['se'];lookup[(r['marker_id'],r['trait'])]=r
        if int(B.notna().all(axis=1).sum())<=len(traits):raise ValueError('Native mash needs more complete markers than traits.')
        direction={t:next(r['effect_direction'] for r in selected if r['trait']==t) for t in traits}
        fit=run_mash(B,S,out/'native_mash',direction,{**cfg,'credible_mass':credible,'delta':delta})
        priors.append(fit['receipt'])
        for r in fit['rows']:
            base=lookup[(r['Pattern'],r['Trait'])]
            result.append({**base,'posterior_model':r['Model'],'delta':delta,**{k:v for k,v in r.items() if k not in ('Pattern','Trait','Model')}})
    ranked=defaultdict(list)
    for r in result:ranked[(r['trait'],r['model'],r['posterior_model'])].append(r)
    for group in ranked.values():
        group.sort(key=lambda r:-r['benefit_mean']);previous=None;rank=0
        for i,r in enumerate(group,1):
            if previous is None or r['benefit_mean']!=previous:rank=i
            r['posterior_effect_rank']=rank;previous=r['benefit_mean']
    final={'schema':'oryvia.gwas_posterior.v1','status':'COMPLETE','backend':backend,'rows':result,'row_count':len(result),'priors':priors,
      'source_sha256':normalized['provenance']['source_sha256'],'config':cfg,'references':REFERENCES,
      'scope':{'estimand':'effect_of_reported_association_unit_coding_on_reported_trait_scale','ranking':'posterior_favorable_mean_descending_within_trait_source_model_posterior_model','uncertainty':'equal_tailed_fitted_mixture_including_point_mass; plug_in_prior','dependence':'source_models_are_not_independent_votes; LD_not_fine_mapped','stability':'individual_material_LOO_and_subgroup_analysis_require_original_matrices','hap_effects':'explicit_source_haplotype_coefficients_retained; annotation_links_do_not_estimate_haplotype_effects'}}
    final['scope']['hypothesis_unit']=normalized.get('provenance',{}).get('hypothesis_unit') or normalized.get('provenance',{}).get('marker_type','variant')
    if final['scope']['hypothesis_unit']=='pattern':
        final['scope']['pattern_members']='one posterior per unique exact design-pattern test; original member positions are aliases, not separate causal effects or independent evidence'
    (out/'posterior_summary.json').write_text(json.dumps(_plain(final),ensure_ascii=False,allow_nan=False),encoding='utf-8')
    (out/'posterior_summary.tsv').write_text(table_tsv(result),encoding='utf-8')
    return _plain(final)

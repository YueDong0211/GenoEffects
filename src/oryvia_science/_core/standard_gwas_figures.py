"""Source-bound GWAS diagnostic figures and a separate posterior effect display.

Question: where are the supplied association signals, how do their P values
compare with a uniform-null reference, and how do effects relate to evidence?
Each figure is one quantitative panel, split by trait and source model.
No association, posterior fit, genomic-control correction or locus inference is
performed by this renderer. All source rows and exclusions accompany exports.
"""
from __future__ import annotations
import copy, csv, hashlib, io, json, math, re, shutil, sys, textwrap, warnings
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
PLOTS=('manhattan','qq','volcano','bayes_effect')
REFERENCES=[
 {'title':'PLINK 2 association analysis and log10 P output','url':'https://www.cog-genomics.org/plink/2.0/assoc','supports':'Reported effect/P semantics, test identity and saved negative-log10 P values.'},
 {'title':'rMVP','url':'https://github.com/xiaolei-lab/rMVP','supports':'GWAS report formats, Manhattan and QQ displays.'},
 {'title':'SciPy beta distribution','url':'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.beta.html','supports':'Beta quantile evaluation for the pointwise uniform order-statistic reference envelope.'},
 {'title':'Matplotlib savefig','url':'https://matplotlib.org/stable/api/_as_gen/matplotlib.figure.Figure.savefig.html','supports':'PNG, SVG and PDF export.'},
 {'title':'Benjamini and Hochberg (1995)','url':'https://doi.org/10.1111/j.2517-6161.1995.tb02031.x','supports':'BH step-up threshold on the explicitly declared testing family.'},
 {'title':'Devlin and Roeder (1999)','url':'https://doi.org/10.1111/j.0006-341X.1999.00997.x','supports':'Genomic-control diagnostic; no correction is applied here.'}
]
LOCALES=['zh-Hans','zh-Hant','en','fr','es','eu-BI','ca']
LABELS={
 'manhattan':['关联位置图','關聯位置圖','Association positions','Positions des associations','Posiciones de asociación','Asoziazinoen kokapenak','Posicions d’associació'],
 'qq':['P 值分布诊断','P 值分布診斷','P-value distribution','Distribution des valeurs P','Distribución de valores P','P balioen banaketea','Distribució dels valors P'],
 'volcano':['效应与关联证据','效應與關聯證據','Effect and association evidence','Effet et association','Efecto y asociación','Efektua eta asoziazinoa','Efecte i associació'],
 'bayes_effect':['后验效应与目标风险','後驗效應與目標風險','Posterior effect and target risk','Effet a posteriori et risque cible','Efecto posterior y riesgo objetivo','A posteriori efektua eta helburuko arriskua','Efecte posterior i risc objectiu'],
 'chromosome':['染色体（已观测坐标范围）','染色體（已觀測座標範圍）','Chromosome (observed coordinate spans)','Chromosome (étendues observées)','Cromosoma (intervalos observados)','Kromosoma (behatutako tarteak)','Cromosoma (intervals observats)'],
 'observed':['观测 −log10(P)','觀測 −log10(P)','Observed −log10(P)','−log10(P) observé','−log10(P) observado','Behatutako −log10(P)','−log10(P) observat'],
 'expected':['均匀零分布下的期望 −log10(P)','均勻虛無分布下的期望 −log10(P)','Expected −log10(P), uniform null','−log10(P) attendu, hypothèse uniforme','−log10(P) esperado, nula uniforme','Espero dan −log10(P), nulu uniformea','−log10(P) esperat, nul·la uniforme'],
 'beta':['原始模型效应','原始模型效應','Reported model effect','Effet du modèle source','Efecto del modelo original','Jatorrizko ereduaren efektua','Efecte del model original'],
 'benefit':['后验有利效应','後驗有利效應','Posterior favourable effect','Effet favorable a posteriori','Efecto favorable posterior','A posteriori aldeko efektua','Efecte favorable posterior'],
 'risk':['后验风险 P(B ≤ δ | 数据)','後驗風險 P(B ≤ δ | 資料)','Posterior risk P(B ≤ δ | data)','Risque a posteriori P(B ≤ δ | données)','Riesgo posterior P(B ≤ δ | datos)','A posteriori arriskua P(B ≤ δ | datuak)','Risc posterior P(B ≤ δ | dades)'],
 'zero':['△：原表 P=0，无精确对数值；仅置于显示上界','△：原表 P=0，無精確對數值；僅置於顯示上界','△: reported P=0 without a saved log value; display ceiling only','△ : P=0 sans valeur logarithmique ; plafond graphique','△: P=0 sin valor logarítmico; límite gráfico','△: P=0, log baliorik barik; bistaratze-muga','△: P=0 sense valor logarítmic; límit gràfic'],
 'qqnote':['阴影：独立均匀零分布的逐点参考包络','陰影：獨立均勻虛無分布的逐點參考包絡','Shade: pointwise reference under independent uniform null','Ombre : référence ponctuelle sous nullité uniforme indépendante','Sombra: referencia puntual bajo nula uniforme independiente','Itzala: nulu uniforme independentearen puntu-erreferentzia','Ombra: referència puntual sota nul·la uniforme independent'],
 'diagnostic':['λGC 为诊断量；未应用校正','λGC 為診斷量；未套用校正','λGC is diagnostic; no correction applied','λGC : diagnostic, aucune correction appliquée','λGC es diagnóstico; no se aplica corrección','λGC diagnostikoa da; ez da zuzenketarik aplikau','λGC és diagnòstic; sense correcció aplicada'],
 'subset':['所上传结果范围','已上傳結果範圍','Uploaded result scope','Portée des résultats importés','Ámbito de resultados importados','Inportautako emaitzen eremua','Abast dels resultats importats'],
 'full':['已声明完整检验范围','已聲明完整檢驗範圍','Declared complete testing family','Famille complète déclarée','Familia completa declarada','Adierazitako proba-familia osoa','Família completa declarada'],
 'reference':['逐点零分布参考','逐點虛無分布參考','Pointwise null reference','Référence nulle ponctuelle','Referencia nula puntual','Puntuko nulu-erreferentzia','Referència nul·la puntual'],
 'zero_short':['△ P=0：显示上界','△ P=0：顯示上界','△ P=0: display ceiling','△ P=0 : plafond graphique','△ P=0: límite gráfico','△ P=0: bistaratze-muga','△ P=0: límit gràfic']}

def _label(key,locale): return LABELS.get(key,[key]*7)[LOCALES.index(locale) if locale in LOCALES else 2]
def _finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(float(x))
def _json(x):return json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))
def _hash(x):return hashlib.sha256(_json(x).encode()).hexdigest()
def _write_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
def _tsv(rows):
 stream=io.StringIO();fields=list(dict.fromkeys(k for row in rows for k in row));writer=csv.writer(stream,delimiter='\t',lineterminator='\n');writer.writerow(fields)
 for row in rows:writer.writerow([_json(row.get(k)) if isinstance(row.get(k),(dict,list)) else '' if row.get(k) is None else row.get(k) for k in fields])
 return '\ufeff'+stream.getvalue()
def _options(config):
 out={'plots':['manhattan','qq','volcano'],'locale':'en','width_mm':183,'dpi':300,'palette':'accessible','include_tiff':True,'threshold':'none','alpha':.05,'full_universe_confirmed':False,'qq_envelope':True,'qq_mass':.95,'lambda_gc':False,'chi_square_1df_confirmed':False,**(config or {})}
 if not isinstance(out['plots'],list) or not out['plots'] or any(p not in PLOTS for p in out['plots']):raise ValueError('Choose one or more supported plots.')
 out['plots']=list(dict.fromkeys(out['plots']))
 if out['locale'] not in LOCALES:raise ValueError('Unsupported figure language.')
 if out['width_mm'] not in (89,183) or out['dpi'] not in (300,600):raise ValueError('Use width 89/183 mm and resolution 300/600 dpi.')
 if out['palette'] not in ('natural','accessible','gray'):raise ValueError('Unknown figure palette.')
 if not isinstance(out['include_tiff'],bool):raise ValueError('TIFF export must be a boolean choice.')
 if out['threshold'] not in ('none','bonferroni','bh'):raise ValueError('Unknown threshold method.')
 if not _finite(out['alpha']) or not 0<float(out['alpha'])<1:raise ValueError('Alpha must be between 0 and 1.')
 if not _finite(out['qq_mass']) or not .5<float(out['qq_mass'])<1:raise ValueError('QQ reference coverage must be between 0.5 and 1.')
 if out['lambda_gc'] and out['chi_square_1df_confirmed'] is not True:raise ValueError('Confirm one-degree-of-freedom chi-square reference before displaying lambda GC.')
 for field in ('trait','model'):
  if out.get(field) is not None and not isinstance(out[field],str):raise ValueError(field+' must be one selected source label.')
 return out

def source_qc(normalized,config=None):
 """Mandatory non-mutating audit; every excluded row retains its source index."""
 opts=_options(config);groups=defaultdict(list);audit=[]
 for i,source in enumerate(normalized.get('rows',[])):
  row=copy.deepcopy(source);reasons=[]
  if opts.get('trait') and str(row.get('trait'))!=opts['trait']:reasons.append('outside_selected_trait')
  if opts.get('model') and str(row.get('model'))!=opts['model']:reasons.append('outside_selected_model')
  if row.get('included_test') is False:reasons.append('not_included_marker_test')
  if row.get('errors') and row.get('p_value_valid') is not True:reasons.append('source_row_errors')
  p=row.get('p_value');logp=row.get('neg_log10_p');score=None;zero=False
  if _finite(p) and 0<float(p)<=1:
   score=-math.log10(float(p))
   if _finite(logp) and float(p)<sys.float_info.min:
    # At the smallest binary64 values, half a spacing can be many percent.
    # Compare in log space so neither boundary rounds back to the same float.
    half_spacing=math.ulp(float(p))/float(p)/2
    lower=score-math.log1p(half_spacing)/math.log(10)
    upper=score-math.log1p(-half_spacing)/math.log(10)
    tol=2*math.ulp(score)
    if lower-tol<=float(logp)<=upper+tol:score=float(logp)
    else:reasons.append('P_and_saved_logP_disagree')
   elif _finite(logp) and abs(float(logp)-score)>max(1e-6,abs(score)*1e-6):reasons.append('P_and_saved_logP_disagree')
  elif _finite(logp) and float(logp)>=0 and (p is None or p==0):score=float(logp)
  elif p==0:zero=True
  else:reasons.append('missing_or_invalid_P')
  row.update(source_index=i,display_neg_log10_p=score,reported_zero_without_log=zero)
  coord=bool(row.get('chromosome') not in (None,'') and _finite(row.get('position')) and float(row['position'])>0 and float(row['position']).is_integer())
  row['coordinate_usable']=coord;row['effect_usable']=_finite(row.get('beta'))
  record={'source_index':i,'source_row':row.get('source_row'),'marker_id':row.get('marker_id'),'trait':row.get('trait'),'model':row.get('model'),'p_value':p,'saved_neg_log10_p':logp,'display_neg_log10_p':score,'reported_zero_without_log':zero,'exclusions':reasons,'manhattan_coordinate_usable':coord,'volcano_effect_usable':row['effect_usable']}
  audit.append(record)
  if not reasons:groups[(str(row.get('trait','')),str(row.get('model','')))].append(row)
 if not groups and any(p!='bayes_effect' for p in opts['plots']):raise ValueError('No usable association records remain after source QC.')
 return {'options':opts,'groups':groups,'rows':audit,'input_rows':len(normalized.get('rows',[])),'included_rows':sum(map(len,groups.values())),'excluded_rows':sum(bool(r['exclusions']) for r in audit),'reported_zero_without_log':sum(r['reported_zero_without_log'] for r in audit)}

def _threshold(group,normalized,opts,qc):
 method=opts['threshold'];result={'method':method,'scope':'none','alpha':opts['alpha'],'family_n':len(group),'neg_log10_cutoff':None,'P_cutoff':None,'discoveries':0}
 if method=='none':return result
 if opts.get('full_universe_confirmed') is not True or normalized.get('declarations',{}).get('full_results') is not True:raise ValueError('Corrected thresholds require the source and figure settings to confirm a complete testing family.')
 trait,model=group[0]['trait'],group[0]['model']
 bad=[r for r in qc['rows'] if r['trait']==trait and r['model']==model and any(x not in ('not_included_marker_test','outside_selected_trait','outside_selected_model') for x in r['exclusions'])]
 if bad:raise ValueError('Resolve invalid or missing P records before applying a complete-family threshold.')
 result['scope']='all imported included marker tests in the selected trait and source model'
 n=len(group);alpha=float(opts['alpha'])
 if method=='bonferroni':cutoff=-math.log10(alpha/n)
 else:
  if any(r['display_neg_log10_p'] is None for r in group):raise ValueError('BH needs saved nonzero P or exact log P for every included row; unresolved reported zeros remain display-only.')
  ordered=sorted([r['display_neg_log10_p'] for r in group],reverse=True)
  hits=[value for i,value in enumerate(ordered,1) if value>=-math.log10(alpha*i/n)]
  cutoff=min(hits) if hits else None
 result['neg_log10_cutoff']=cutoff;result['P_cutoff']=10**(-cutoff) if cutoff is not None and cutoff<324 else None
 result['discoveries']=sum(r['display_neg_log10_p'] is not None and cutoff is not None and r['display_neg_log10_p']>=cutoff for r in group)
 return result

def _chr_key(value):
 key=re.sub(r'^chr','',str(value),flags=re.I)
 return (0,int(key)) if key.isdigit() else (1,{'X':1,'Y':2,'M':3,'MT':3}.get(key.upper(),9),key)

def _plan_coordinates(rows):
 groups=defaultdict(list)
 for r in rows:groups[str(r['chromosome'])].append(r)
 order=sorted(groups,key=_chr_key);spans=[max(r['position'] for r in groups[c])-min(r['position'] for r in groups[c]) for c in order]
 positive=[s for s in spans if s>0];base=sorted(positive)[len(positive)//2] if positive else 1;gap=base*.04;offset=0;metadata=[];mapped=[]
 for c,span in zip(order,spans):
  lo=min(r['position'] for r in groups[c]);hi=max(r['position'] for r in groups[c]);display_span=span if span>0 else base*.02
  for r in groups[c]:mapped.append({**r,'display_x':offset+(r['position']-lo) if span else offset+display_span/2})
  metadata.append({'chromosome':c,'observed_min_bp':lo,'observed_max_bp':hi,'observed_span_bp':span,'display_start':offset,'display_end':offset+display_span,'display_midpoint':offset+display_span/2,'degenerate_span_display_only':span==0})
  offset+=display_span+gap
 return mapped,metadata,{'gap':'4% of median positive observed span; visual separation only','degenerate_span':'2% of that span, or unit1 when all positions identical; no genome length inferred'}

def _qq(rows,mass,lambda_gc):
 import numpy as np
 from scipy.stats import beta as beta_dist,chi2
 from scipy.special import ndtri_exp
 values=sorted([r for r in rows if r['display_neg_log10_p'] is not None],key=lambda r:-r['display_neg_log10_p'])
 n=len(values)
 if n<2:raise ValueError('QQ requires at least two usable P or saved log-P values.')
 rank=np.arange(1,n+1,dtype=float);expected=-np.log10((rank-.5)/n);tail=(1-mass)/2
 lower=-np.log10(beta_dist.ppf(1-tail,rank,n+1-rank));upper=-np.log10(beta_dist.ppf(tail,rank,n+1-rank))
 for i,r in enumerate(values):r.update(qq_order=i+1,qq_expected=float(expected[i]),qq_lower=float(lower[i]),qq_upper=float(upper[i]))
 diagnostic=None
 if lambda_gc:
  logtail=np.array([-r['display_neg_log10_p']*math.log(10)-math.log(2) for r in values]);chisq=ndtri_exp(logtail)**2
  value=float(np.median(chisq)/chi2.ppf(.5,1));diagnostic=value if math.isfinite(value) else None
 return values,{'n':n,'excluded_reported_zero_without_log':sum(r['reported_zero_without_log'] for r in rows),'expected_formula':'-log10((i - 0.5)/n), i=1..n in increasing-P order','envelope_formula':'[-log10(Beta^{-1}(1-a; i,n+1-i)), -log10(Beta^{-1}(a; i,n+1-i))], a=(1-mass)/2','envelope_mass':mass,'envelope_scope':'pointwise independent-uniform-null reference; LD and selected-subset dependence are not modelled','lambda_gc':diagnostic,'lambda_formula':'median(chi2_1.isf(P)) / chi2_1.ppf(0.5); log-P evaluated stably','lambda_scope':'diagnostic only; confounding, polygenicity and sample size can all affect it; no genomic-control correction applied'}

def _legend(plot,group,meta,opts):
 base=f'{plot}: trait={group[0]}; source model={group[1]}. Source records retain marker identity and effect coding. No new model is fitted. Invalid or unsupported records are listed in source_qc.tsv; every original row is retained in source.json. '
 if plot=='manhattan':base+='The horizontal axis concatenates observed within-chromosome coordinate spans. It does not infer assembly or chromosome lengths. Alternating colours distinguish chromosomes; gap and degenerate-span display rules are recorded. '
 if meta.get('hypothesis_unit')=='pattern':
  base+='The testing family contains one test per exact encoded-vector pattern, including its missingness mask. Different patterns can remain correlated. '
  if plot=='manhattan':base+='Every plotted source-member coordinate is an alias of its recorded pattern test; repeated coordinates do not add tests or independent evidence. '
 if plot in ('manhattan','volcano'):base+='P=0 without an exact saved negative-log10 value is shown as an open triangle at a documented display ceiling, not replaced with an invented P. '
 if plot=='volcano':base+='The horizontal axis is the original model coefficient, not necessarily a favourable effect. The vertical axis uses the original association P value. '
 if plot=='qq':base+=f"QQ points use expected -log10((i-0.5)/n). The {opts['qq_mass']*100:g}% beta-order-statistic envelope is pointwise under independent uniform null P values. LD can invalidate that independence reference. QQ is not a validation or causal test. Any lambda GC is a declared one-df chi-square diagnostic only; no correction is applied. "
 if plot=='bayes_effect':base+='The horizontal axis is the saved favourable posterior mean. The vertical axis is the saved posterior probability P(B<=delta|data), on a probability scale. This is not an association P value. Posterior models remain separate; the saved delta and prior/fit record remain in the source. '
 base+='Thresholds: '+_json(meta.get('threshold',{'method':'not_applied'}))+'. Settings, source hash, methods and exact plotting rows accompany each figure.'
 return base

def render_gwas_figures(normalized,config,outdir,source_receipt=None,posterior=None):
 """Export selected plots and mandatory source QC; source dictionaries untouched."""
 if normalized.get('schema')!='oryvia.gwas_summary.v1':raise ValueError('Use a normalized GWAS source table; posterior probabilities are not association P values.')
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.ticker import MaxNLocator
 from publication_figures import _fonts,publication_rc,export_figure,PALETTES,FIGURE_GUIDANCE
 from publication_support.audit_panel_alignment import require_matplotlib_panel_alignment
 from publication_support.audit_pdf_text import audit_pdf as audit_text
 from pdf_geometry import audit_pdf as audit_collisions,exit_code as collision_exit
 original_hash=_hash(normalized);posterior_hash=_hash(posterior) if posterior is not None else None
 qc=source_qc(normalized,config);opts=qc['options'];destination=Path(outdir)
 if destination.exists() and any(destination.iterdir()):raise ValueError('Use an empty figure output directory.')
 destination.mkdir(parents=True,exist_ok=True)
 source_hash=normalized.get('provenance',{}).get('source_sha256')
 if not source_hash:raise ValueError('A normalized source hash is required.')
 if 'bayes_effect' in opts['plots'] and (not posterior or posterior.get('source_sha256')!=source_hash or posterior.get('schema')!='oryvia.gwas_posterior.v1'):raise ValueError('The posterior effect plot requires a saved posterior paired to this exact imported source.')
 groups=list(qc['groups'].items());plans=[];skipped=[]
 for group,allrows in groups:
  threshold=_threshold(allrows,normalized,opts,qc)
  for plot in opts['plots']:
   if plot=='bayes_effect':continue
   rows=copy.deepcopy(allrows);meta={'threshold':threshold,'source_group_n':len(rows)}
   if normalized.get('provenance',{}).get('hypothesis_unit')=='pattern':meta.update(hypothesis_unit='pattern',unique_test_n=len(rows))
   if plot=='manhattan':
    if meta.get('hypothesis_unit')=='pattern':
     members=[]
     for test in rows:
      for member in test.get('members') or []:
       position=member.get('position');chrom=member.get('chromosome')
       usable=chrom not in (None,'') and _finite(position) and float(position)>0 and float(position).is_integer()
       members.append({**test,**copy.deepcopy(member),'pattern_id':test['marker_id'],'independent_test_id':test['independent_test_id'],'coordinate_usable':usable,'display_role':'member_coordinate_alias'})
     rows=members;meta.update(source_member_n=len(rows),coordinate_semantics='source member aliases of unique pattern tests; original coordinates retained')
    rows=[r for r in rows if r['coordinate_usable']];meta['excluded_missing_coordinates']=len(allrows)-len(rows)
    if meta.get('hypothesis_unit')=='pattern':meta['excluded_missing_coordinates']=meta['source_member_n']-len(rows)
    if rows:rows,meta['chromosomes'],meta['coordinate_display_rules']=_plan_coordinates(rows)
   if plot=='volcano':
    rows=[r for r in rows if r['effect_usable']];meta['excluded_missing_effect']=len(allrows)-len(rows)
    units={str(r.get('effect_unit','')) for r in rows};scales={str(r.get('effect_scale','')) for r in rows}
    if len(units)>1 or len(scales)>1:raise ValueError('Volcano effect units/scales must be consistent within a trait and model.')
    meta['effect_unit']=next(iter(units),'');meta['effect_scale']=next(iter(scales),'')
   if plot=='qq':
    if sum(r['display_neg_log10_p'] is not None for r in rows)<2:skipped.append({'plot':plot,'group':group,'reason':'fewer_than_two_exact_P_or_logP'});continue
    rows,meta['qq']=_qq(rows,float(opts['qq_mass']),bool(opts['lambda_gc']))
   if not rows:skipped.append({'plot':plot,'group':group,'reason':'no_usable_records'});continue
   if plot in ('manhattan','volcano'):
    known=[r['display_neg_log10_p'] for r in rows if r['display_neg_log10_p'] is not None];ceiling=max([1.]+known);ceiling+=max(.5,ceiling*.04)
    for r in rows:r['display_y']=ceiling if r['reported_zero_without_log'] else r['display_neg_log10_p']
    meta['reported_zero_without_log']=sum(r['reported_zero_without_log'] for r in rows);meta['display_ceiling_for_reported_zero']=ceiling if meta['reported_zero_without_log'] else None
   plans.append((plot,group,rows,meta))
 if 'bayes_effect' in opts['plots']:
  postgroups=defaultdict(list)
  for i,r in enumerate(posterior.get('rows',[])):
   if opts.get('trait') and r.get('trait')!=opts['trait']:continue
   if opts.get('model') and r.get('model')!=opts['model']:continue
   if not (_finite(r.get('benefit_mean')) and _finite(r.get('risk')) and 0<=r['risk']<=1):skipped.append({'plot':'bayes_effect','source_row':i,'reason':'invalid_saved_mean_or_probability'});continue
   postgroups[(str(r.get('trait')),str(r.get('model'))+' / '+str(r.get('posterior_model')))].append(copy.deepcopy(r))
  for group,rows in postgroups.items():plans.append(('bayes_effect',group,rows,{'source_group_n':len(rows),'delta':sorted({r.get('delta') for r in rows if _finite(r.get('delta'))}),'posterior_source_sha256':posterior_hash}))
 if not plans:raise ValueError('No selected plot has sufficient source data.')
 if len(plans)>96:raise ValueError('Choose fewer traits or models per export (at most 96 figures).')
 locale=opts['locale'];all_text=[str(v) for values in LABELS.values() for v in values]+[str(r.get('chromosome','')) for r in normalized['rows']]+[str(x) for plan in plans for x in plan[1]]
 families,font=_fonts({},all_text);rc=publication_rc(families);primary,neutral,alternate=PALETTES[opts['palette']]
 pages=[];files=[]
 def save(name,value):_write_json(destination/name,value);files.append(name)
 save('source.json',normalized)
 if posterior:save('posterior_source.json',posterior)
 save('settings.json',opts);save('source_receipt.json',source_receipt or {});save('references.json',REFERENCES)
 qcreport={k:v for k,v in qc.items() if k not in ('groups','options')};save('source_qc.json',qcreport);(destination/'source_qc.tsv').write_text(_tsv(qc['rows']),encoding='utf-8');files.append('source_qc.tsv')
 with matplotlib.rc_context(rc):
  for index,(plot,group,rows,meta) in enumerate(plans,1):
   prefix=f'{index:03d}_{plot}';width=opts['width_mm'];height=(92 if width==89 else 132) if plot=='qq' else (92 if width==89 else 98)
   fig=plt.figure(figsize=(width/25.4,height/25.4),facecolor='white');ax=fig.add_axes([.19 if width==89 else .11,.28 if width==89 else .23,.75 if width==89 else .85,.52 if width==89 else .57])
   title=_label(plot,locale);subtitle=f'{group[0]} · {group[1]} · n = {len(rows)}'
   fig.text(.06,.95,title,va='top',fontsize=7,color='#222222')
   fig.text(.06,.90,'\n'.join(textwrap.wrap(subtitle,40 if width==89 else 85)),va='top',fontsize=6.5,color='#555')
   notes=[];raster=len(rows)>15000
   if plot=='manhattan':
    colours=(primary,'#929faa' if opts['palette']!='gray' else '#a3a3a3');chroms=meta['chromosomes'];palette={c['chromosome']:colours[i%2] for i,c in enumerate(chroms)}
    for zero in (False,True):
     rr=[r for r in rows if r['reported_zero_without_log']==zero]
     if rr:ax.scatter([r['display_x'] for r in rr],[r['display_y'] for r in rr],s=11 if zero else 7,marker='^' if zero else 'o',facecolors='none' if zero else [palette[str(r['chromosome'])] for r in rr],edgecolors='#7d4e2d' if zero else 'none',linewidths=.6,rasterized=raster,zorder=2)
    rotation=90 if len(chroms)>12 or any(len(c['chromosome'])>5 for c in chroms) else 0
    ax.set_xticks([c['display_midpoint'] for c in chroms]);ax.set_xticklabels([c['chromosome'] for c in chroms],rotation=rotation,rotation_mode='anchor',ha='right' if rotation else 'center',va='center' if rotation else 'top');ax.set_xlabel(_label('chromosome',locale),labelpad=5)
    ax.set_ylabel(_label('observed',locale));ax.set_ylim(bottom=0)
   elif plot=='qq':
    xx=[r['qq_expected'] for r in rows];yy=[r['display_neg_log10_p'] for r in rows]
    if opts['qq_envelope']:ax.fill_between(xx,[r['qq_lower'] for r in rows],[r['qq_upper'] for r in rows],color='#e1e7eb',alpha=1,linewidth=0,zorder=1);notes.append(_label('reference',locale)+f" {opts['qq_mass']*100:g}%")
    xmax=max(xx)*1.04;ymax=max(yy+[r['qq_upper'] for r in rows] if opts['qq_envelope'] else yy)*1.04;reference_max=min(xmax,ymax);ax.plot([0,reference_max],[0,reference_max],color='#929c98',linewidth=.6,linestyle='--',zorder=1)
    ax.scatter(xx,yy,s=6,color=primary,edgecolors='none',zorder=2,rasterized=raster);ax.set_xlim(0,xmax);ax.set_ylim(0,ymax);ax.set_box_aspect(1)
    meta['qq']['axis_display']='square plotting area, separate observed and expected ranges, reference y=x; source quantiles unchanged'
    ax.set_xlabel(_label('expected',locale),labelpad=5);ax.set_ylabel(_label('observed',locale))
    if opts['lambda_gc']:notes.append(f"λGC = {meta['qq']['lambda_gc']:.3g}")
   elif plot=='volcano':
    cutoff=meta['threshold']['neg_log10_cutoff']
    for zero in (False,True):
     rr=[r for r in rows if r['reported_zero_without_log']==zero];colours=[primary if cutoff is not None and r['display_neg_log10_p'] is not None and r['display_neg_log10_p']>=cutoff and r['beta']>=0 else alternate if cutoff is not None and r['display_neg_log10_p'] is not None and r['display_neg_log10_p']>=cutoff else '#adb6b7' for r in rr]
     if rr:ax.scatter([r['beta'] for r in rr],[r['display_y'] for r in rr],s=10 if zero else 7,marker='^' if zero else 'o',facecolors='none' if zero else colours,edgecolors='#7d4e2d' if zero else 'none',linewidths=.6,rasterized=raster)
    ax.axvline(0,color='#a5afaa',linewidth=.5,linestyle='--');unit=meta.get('effect_unit');ax.set_xlabel(_label('beta',locale)+(f' ({unit})' if unit else ''),labelpad=5);ax.set_ylabel(_label('observed',locale));ax.set_ylim(bottom=0)
   else:
    ax.scatter([r['benefit_mean'] for r in rows],[r['risk'] for r in rows],s=9,color=primary,edgecolors='none',rasterized=raster);ax.axvline(0,color='#a5afaa',linewidth=.5,linestyle='--');ax.set_ylim(-.03,1.03);ax.set_xlabel(_label('benefit',locale),labelpad=5);ax.set_ylabel(_label('risk',locale));notes.append('δ = '+', '.join(map(str,meta['delta'])))
   if plot in ('manhattan','volcano'):
    cutoff=meta['threshold']['neg_log10_cutoff']
    if cutoff is not None:ax.axhline(cutoff,color='#98633f',linestyle='--',linewidth=.7);notes.append(f"{meta['threshold']['method'].upper()}: α = {opts['alpha']:g}, m = {meta['threshold']['family_n']}")
    if meta['reported_zero_without_log']:notes.append(_label('zero_short',locale))
   ax.tick_params(length=2.5,width=.6,pad=3);ax.yaxis.set_major_locator(MaxNLocator(nbins=4));
   if plot!='manhattan':ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
   scope=_label('full' if normalized.get('declarations',{}).get('full_results') else 'subset',locale);notes.append(scope)
   note='\n'.join(textwrap.wrap(' · '.join(notes),47 if width==89 else 105))
   fig.text(.06,.14,note,ha='left',va='top',fontsize=6.5,color='#555',linespacing=1.15)
   fig.canvas.draw();alignment=require_matplotlib_panel_alignment(fig,axes=[ax],panel_ids=['a'],require_panel_labels=False,strict=True)
   with warnings.catch_warnings(record=True) as warned:
    warnings.simplefilter('always')
    formats=export_figure(fig,destination,prefix,opts['dpi'],opts['include_tiff'])
    files.extend(prefix+'.'+fmt for fmt in formats)
   plt.close(fig)
   missing=[str(w.message) for w in warned if 'Glyph' in str(w.message)]
   if missing:raise ValueError('Font coverage failed: '+missing[0])
   textaudit=audit_text((destination/(prefix+'.pdf')).read_bytes(),minimum_pt=5.0);collision=audit_collisions(destination/(prefix+'.pdf'));collision['pdf']=prefix+'.pdf'
   save(prefix+'.alignment.json',alignment);save(prefix+'.text_audit.json',textaudit);save(prefix+'.collision_audit.json',collision)
   if not textaudit.get('auditable') or textaudit.get('below_minimum_count',0):raise ValueError('PDF text audit failed: '+prefix)
   if collision_exit(collision,strict=False):raise ValueError('PDF collision audit failed: '+prefix+' '+str(collision.get('verdict')))
   save(prefix+'.data.json',rows);(destination/(prefix+'.data.tsv')).write_text(_tsv(rows),encoding='utf-8');files.append(prefix+'.data.tsv')
   (destination/(prefix+'.legend.txt')).write_text(_legend(plot,group,meta,opts),encoding='utf-8');files.append(prefix+'.legend.txt')
   pages.append({'page':index,'plot':plot,'trait':group[0],'model':group[1],'n':len(rows),'files':{fmt:prefix+'.'+fmt for fmt in formats},'data':prefix+'.data.tsv','legend':prefix+'.legend.txt','width_mm':width,'height_mm':height,'metadata':meta,'alignment':alignment.get('verdict'),'text_minimum_pt':textaudit.get('minimum_found_pt'),'collision':collision.get('verdict')})
 receipt={'schema':'oryvia.gwas_figures.v1','status':'complete','backend':'Python / Matplotlib','source_sha256':source_hash,'normalized_sha256':original_hash,'posterior_sha256':posterior_hash,'source_unchanged':original_hash==_hash(normalized) and (posterior_hash==_hash(posterior) if posterior is not None else True),'fit_performed':False,'posterior_P_substitution':False,'source_qc':{k:v for k,v in qcreport.items() if k!='rows'},'pages':len(pages),'skipped':skipped,'font':font,'settings':opts}
 receipt['figure_guidance']=FIGURE_GUIDANCE;receipt['export_contract']={'width_mm':opts['width_mm'],'raster_dpi':opts['dpi'],'formats':formats,'tiff_compression':'LZW' if opts['include_tiff'] else None,'editable_svg_text':True,'pdf_fonttype':42}
 save('receipt.json',receipt);save('manifest.json',{'pages':pages,'files':files.copy(),'references':REFERENCES});shutil.copy2(__file__,destination/'standard_gwas_figures.so');files.append('standard_gwas_figures.so')
 return {'status':'complete','pages':pages,'files':files,'receipt':receipt,'source_qc':qcreport,'skipped':skipped}

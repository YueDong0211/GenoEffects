"""Read-only diagnostics of native fitted null models, with source-bound figures.

The marginal response residual and symmetrically whitened residual answer
different questions. No residual threshold removes a material or changes a scan.
"""
from __future__ import annotations
import csv, hashlib, io, json, math, shutil
from pathlib import Path
import numpy as np
from scipy import linalg, stats

REFERENCES = [
    {'title':'NIST: graphical residual analysis for model validation', 'url':'https://www.itl.nist.gov/div898/handbook/pmd/section4/pmd44.htm'},
    {'title':'Statsmodels: generalized least squares and whitening', 'url':'https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.GLS.html'},
    {'title':'Kang et al. (2010): variance-component association model', 'url':'https://doi.org/10.1038/ng.548'},
]

def settings(config=None):
    if config is not None and not isinstance(config,dict):
        raise ValueError('residual_diagnostics must be an object')
    cfg={'enabled':True,'max_contexts':32,'max_contexts_per_trait':4,'max_figures':8,**(config or {})}
    if set(cfg)-{'enabled','max_contexts','max_contexts_per_trait','max_figures'}:
        raise ValueError('Unknown residual_diagnostics setting')
    if not isinstance(cfg['enabled'],bool): raise ValueError('residual_diagnostics.enabled must be boolean')
    for key,lower,upper in [('max_contexts',1,128),('max_contexts_per_trait',1,32),('max_figures',0,32)]:
        v=cfg[key]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or int(v)!=v or not lower<=v<=upper:
            raise ValueError(f'{key} must be an integer in [{lower}, {upper}]')
        cfg[key]=int(v)
    return cfg

def _plain(x):
    if isinstance(x,np.ndarray):return _plain(x.tolist())
    if isinstance(x,np.generic):return _plain(x.item())
    if isinstance(x,dict):return {k:_plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [_plain(v) for v in x]
    if isinstance(x,float) and not math.isfinite(x):return None
    return x

def _tsv(rows, fields):
    stream=io.StringIO(newline='');w=csv.DictWriter(stream,fields,delimiter='\t',lineterminator='\n',extrasaction='ignore');w.writeheader()
    for row in _plain(rows):
        # Escape spreadsheet formulas at export only; the JSON retains original IDs.
        w.writerow({k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v) for k,v in row.items()})
    return stream.getvalue()

def analyze_null_context(context, sample_ids, metadata=None):
    """Reuse fitted P=V^-1; estimate only its existing fixed-effect projection."""
    y=np.asarray(context['y'],float);D=np.asarray(context['D'],float);P=np.asarray(context['P'],float)
    n=len(y);p=D.shape[1] if D.ndim==2 else 0
    if D.ndim!=2 or D.shape[0]!=n or P.shape!=(n,n) or n<=p:
        raise ValueError('Null diagnostic dimensions or residual degrees of freedom are invalid')
    if len(sample_ids)!=n or len(set(sample_ids))!=n or any(not isinstance(s,str) or not s for s in sample_ids):
        raise ValueError('Null diagnostics require unique aligned sample identifiers')
    if not np.isfinite(y).all() or not np.isfinite(D).all() or not np.isfinite(P).all() or np.linalg.matrix_rank(D)!=p:
        raise ValueError('Null diagnostics require finite arrays and a full-rank design')
    if not np.allclose(P,P.T,rtol=1e-9,atol=1e-10):raise ValueError('Precision matrix must be symmetric')
    P=(P+P.T)/2
    is_ols=context.get('h2') is None and np.allclose(P,np.eye(n),rtol=0,atol=1e-12)
    if is_ols:W=np.eye(n)
    else:
        eigen,U=linalg.eigh(P)
        if eigen.min()<=0:raise ValueError('Precision matrix must be positive definite')
        W=(U*np.sqrt(eigen))@U.T
    A=D.T@P@D;Ai=linalg.inv(A);gamma=linalg.solve(A,D.T@P@y,assume_a='pos')
    fitted=D@gamma;raw=y-fitted;starD=W@D;starfit=W@fitted;resid=W@raw
    leverage=np.sum((starD@Ai)*starD,axis=1)
    if leverage.min() < -1e-7 or leverage.max() > 1+1e-7:raise ValueError('Invalid transformed leverage')
    leverage=np.clip(leverage,0,1);df=n-p;rss=float(resid@resid);sigma=math.sqrt(max(0,rss)/df)
    valid=(1-leverage)>1e-12
    z=np.full(n,np.nan)
    if sigma>0:z[valid]=resid[valid]/(sigma*np.sqrt(1-leverage[valid]))
    rows=[]
    for i,s in enumerate(sample_ids):
        rows.append({'sample_id':s,'observed':y[i],'null_fitted':fitted[i],'marginal_residual':raw[i],
            'transformed_fitted':starfit[i],'whitened_residual':resid[i],
            'transformed_leverage':leverage[i],'standardized_whitened_residual':z[i],
            'sqrt_abs_standardized_residual':math.sqrt(abs(z[i])) if np.isfinite(z[i]) else None})
    finite=np.flatnonzero(np.isfinite(z));order=finite[np.argsort(z[finite],kind='stable')]
    expected=stats.norm.ppf((np.arange(1,len(order)+1)-.5)/len(order)) if len(order) else []
    qq=[{'order':k+1,'sample_id':sample_ids[i],'normal_quantile':expected[k],
        'standardized_whitened_residual':z[i]} for k,i in enumerate(order)]
    source_hash=hashlib.sha256(y.astype('<f8').tobytes()+D.astype('<f8').tobytes()+P.astype('<f8').tobytes()+json.dumps(sample_ids,ensure_ascii=False).encode()).hexdigest()
    summary={'schema':'oryvia.null_residuals.v1',**(metadata or {}),'sample_n':n,'fixed_design_rank':p,
        'null_residual_df':df,'h2_null':context.get('h2'),'whitening':'identity' if is_ols else 'symmetric_positive_definite_precision_square_root',
        'null_rss':rss,'null_residual_scale':sigma,'max_transformed_leverage':float(leverage.max()),
        'standardized_residual_n':len(order),'undefined_standardized_n':n-len(order),
        'source_sha256':source_hash,'fixed_coefficients':gamma.tolist(),
        'scope':'Fitted null model without a tested marker. Raw residual = y - D gamma. Whitened rows are linear combinations of materials; leverage and standardized residuals belong to that transformed system. No sample removal or association correction is performed.',
        'covariance_scope':'The already fitted null covariance is held fixed; no uncertainty for its estimation is integrated.',
        'formulas':['gamma = (D^T P D)^-1 D^T P y; e = y - D gamma',
                    'W = P^(1/2) symmetric; e_star = W e; D_star = W D',
                    'h_i = diag[D_star (D_star^T D_star)^-1 D_star^T]_i',
                    's^2 = e_star^T e_star / (n - rank(D)); z_i = e_star_i / (s sqrt(1-h_i))'],
        'references':REFERENCES}
    return _plain({'summary':summary,'rows':rows,'qq':qq})

def render_context(result, outdir, prefix):
    """Three complementary descriptive panels, all observations, no outlier rule."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from publication_figures import publication_rc
    from publication_support.audit_panel_alignment import require_matplotlib_panel_alignment
    from publication_support.audit_pdf_text import audit_pdf as audit_text
    from pdf_geometry import audit_pdf as audit_collisions,exit_code as collision_exit
    out=Path(outdir);summary=result['summary'];rows=result['rows'];qq=result['qq']
    # Method figure labels use English; full original identifiers stay in source
    # tables and the caption. Matplotlib's bundled font makes bold portable.
    families=['DejaVu Sans']
    rc=publication_rc(families)
    rc.update({'font.family':'sans-serif','font.sans-serif':families,'svg.fonttype':'none','pdf.fonttype':42})
    width_mm=183;height_mm=77
    with matplotlib.rc_context(rc):
        fig,axes=plt.subplots(1,3,figsize=(width_mm/25.4,height_mm/25.4),gridspec_kw={'left':.09,'right':.975,'bottom':.25,'top':.73,'wspace':.55})
        try:
            # Fixed-length metadata goes in the caption; full trait names stay in JSON/TSV.
            fig.text(.035,.94,'Null-model residual diagnostics',fontsize=8,va='top')
            fig.text(.035,.87,f"n = {summary['sample_n']}  |  rank(D) = {summary['fixed_design_rank']}  |  {summary.get('model','native model')}",fontsize=6.5,va='top',color='#555555')
            a,b,c=axes;color='#267963'
            a.scatter([r['null_fitted'] for r in rows],[r['marginal_residual'] for r in rows],s=7,c=color,edgecolors='none',rasterized=len(rows)>15000)
            a.axhline(0,color='#929c98',lw=.6,ls='--');a.set_xlabel('Fitted response');a.set_ylabel('Marginal residual')
            if qq:
                xx=[r['normal_quantile'] for r in qq];yy=[r['standardized_whitened_residual'] for r in qq]
                b.scatter(xx,yy,s=7,c=color,edgecolors='none',rasterized=len(rows)>15000)
                lo=min(xx);hi=max(xx);b.plot([lo,hi],[lo,hi],color='#929c98',lw=.6,ls='--')
            b.set_xlabel('Normal quantile');b.set_ylabel('Standardized residual')
            valid=[r for r in rows if r['sqrt_abs_standardized_residual'] is not None]
            c.scatter([r['transformed_fitted'] for r in valid],[r['sqrt_abs_standardized_residual'] for r in valid],s=7,c=color,edgecolors='none',rasterized=len(rows)>15000)
            c.set_xlabel('Transformed fitted response');c.set_ylabel('Square root of |residual|');c.set_ylim(bottom=0)
            for ax,letter in zip(axes,'abc'):
                ax.annotate(letter,xy=(0,1),xycoords='axes fraction',xytext=(-13,7),textcoords='offset points',fontsize=8,fontweight='bold',annotation_clip=False)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3));ax.yaxis.set_major_locator(MaxNLocator(nbins=4));ax.tick_params(length=2.5,width=.6,pad=3)
            fig.text(.035,.09,'a: original response scale.  b–c: standardized residuals in the whitened system.',fontsize=6.5,color='#555555')
            fig.text(.035,.04,'Fitted covariance held fixed; descriptive checks, without automatic exclusions.',fontsize=6.5,color='#555555')
            fig.canvas.draw()
            alignment=require_matplotlib_panel_alignment(fig,axes=list(axes),panel_ids=list('abc'),row_groups=[list('abc')],require_panel_labels=True,strict=True)
            fig.savefig(out/(prefix+'.png'),dpi=600)
            fig.savefig(out/(prefix+'.svg'))
            fig.savefig(out/(prefix+'.pdf'))
            formats=['png','svg','pdf']
        finally:plt.close(fig)
    pdf=out/(prefix+'.pdf');text=audit_text(pdf.read_bytes(),minimum_pt=5);collision=audit_collisions(pdf);collision['pdf']=pdf.name
    audits={'alignment':alignment,'text':text,'collision':collision}
    (out/(prefix+'.figure_audit.json')).write_text(json.dumps(_plain(audits),ensure_ascii=False,indent=2),encoding='utf8')
    if not text.get('auditable') or text.get('below_minimum_count',0) or collision_exit(collision,strict=False):
        raise ValueError('Residual diagnostic figure failed rendered text/collision audit')
    return {'files':{fmt:prefix+'.'+fmt for fmt in formats},'width_mm':183,'height_mm':77,
        'alignment':alignment.get('verdict'),'text_minimum_pt':text.get('minimum_found_pt'),'collision':collision.get('verdict')}

class DiagnosticCollector:
    """Bound export cost independently of P values, effects and candidate ranks."""
    def __init__(self,config=None):
        self.config=settings(config);self.results=[];self.seen=set();self.per_trait={};self.failures=[]
    def add(self,context,sample_ids,metadata):
        cid=metadata['context_id']
        if cid in self.seen:return
        self.seen.add(cid);trait=metadata['trait'];cfg=self.config
        if not cfg['enabled'] or len(self.results)>=cfg['max_contexts'] or self.per_trait.get(trait,0)>=cfg['max_contexts_per_trait']:return
        try:
            self.results.append(analyze_null_context(context,sample_ids,metadata));self.per_trait[trait]=self.per_trait.get(trait,0)+1
        except (ValueError,np.linalg.LinAlgError) as exc:
            self.failures.append({'context_id':cid,'trait':trait,'reason':str(exc)})
    def write(self,outdir,source_model,observed_contexts=None):
        out=Path(outdir);out.mkdir(parents=True,exist_ok=True);records=[];files=[];plots=0
        for i,result in enumerate(self.results,1):
            prefix=f'context_{i:03d}';rows=result['rows'];qq=result['qq']
            for suffix,value in [('.json',result),('.summary.json',result['summary'])]:
                name=prefix+suffix;(out/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8');files.append(name)
            name=prefix+'.residuals.tsv';(out/name).write_text(_tsv(rows,list(rows[0])),encoding='utf8');files.append(name)
            qname=prefix+'.qq.tsv';(out/qname).write_text(_tsv(qq,['order','sample_id','normal_quantile','standardized_whitened_residual']),encoding='utf8');files.append(qname)
            caption=prefix+'.legend.txt';s=result['summary']
            (out/caption).write_text(f"Null-model residual diagnostics. Trait: {s.get('trait','')}; model: {s.get('model','')}; context: {s.get('context_id','')}. n={s['sample_n']} aligned materials; fixed-design rank={s['fixed_design_rank']}; residual df={s['null_residual_df']}. Panel a shows the marginal null residual (y minus fixed-effect fitted response) in the original response scale. Panels b and c use symmetrically whitened, internally standardized residuals. Panel b compares sorted residuals with normal quantiles Phi^-1((i-0.5)/n_valid); its dashed identity line is descriptive, not a calibrated hypothesis test. Panel c shows sqrt(abs(standardized residual)) versus transformed fitted response. Every finite plotted observation is retained. Whitened rows combine materials and are not individual independent biological residuals. Covariance estimation uncertainty is not propagated. No residual-based deletion, association refitting or rank change is performed. Source data: {name}; {qname}.\n"+'\n'.join(r['url'] for r in REFERENCES),encoding='utf8');files.append(caption)
            record={**result['summary'],'data':name,'qq_data':qname,'source':prefix+'.json','legend':caption,'preview':rows[:20],'figure':None}
            if plots<self.config['max_figures']:
                plots+=1
                try:
                    figure=render_context(result,out,prefix);record['figure']=figure;files.extend(figure['files'].values());files.append(prefix+'.figure_audit.json')
                except Exception as exc:
                    record['figure_error']=str(exc);self.failures.append({'context_id':record['context_id'],'trait':record['trait'],'reason':'figure: '+str(exc)})
            records.append(record)
        observed=len(self.seen) if observed_contexts is None else int(observed_contexts)
        status='disabled' if not self.config['enabled'] else 'not_available_for_model' if source_model=='FarmCPU' else 'partial' if self.failures else 'complete'
        receipt={'schema':'oryvia.gwas_null_diagnostics.v1','status':status,'source_model':source_model,
            'observed_contexts':observed,'exported_contexts':len(records),'omitted_contexts':max(0,observed-len(records)),
            'exported_figures':sum(r['figure'] is not None for r in records),'figure_omitted_contexts':sum(r['figure'] is None and 'figure_error' not in r for r in records),
            'settings':self.config,'context_order':'First encountered unique fitted null contexts in source trait and variant order; no effect/P/rank selection.',
            'limit_scope':'Context and figure caps bound output size and rendering cost; they are not statistical thresholds.',
            'scope':'Native fitted null models; not per-marker fitted alternative models or native FarmCPU residuals.',
            'rows':records,'failures':self.failures,'references':REFERENCES,'files':files+['receipt.json','gwas_residual_diagnostics.so']}
        shutil.copy2(__file__,out/'gwas_residual_diagnostics.so')
        (out/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        return receipt

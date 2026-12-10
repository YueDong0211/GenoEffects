"""Genotype-only structure estimates and a real, project-local rMVP adapter."""
from __future__ import annotations
import csv, hashlib, json, math, os, shutil, signal, subprocess, tempfile, threading, time
from pathlib import Path
import numpy as np
from scipy import linalg,optimize
from engine import _plain,dense_cohort_budget
from platform_runtime import find_executable,r_library,r_library_code,r_environment,process_alive,kill_tree,run_bounded

HERE=Path(__file__).resolve().parent
MAX_PC_COUNT=50  # Local-workstation resource bound, not a significance threshold.
H2_UPPER=1-1e-6  # Positive residual variance keeps covariance inversion defined.
DIAGNOSTIC_REFERENCES=[
 {'title':'EMMAX: variance-component model for sample structure (Kang et al. 2010)','url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC3092069/'},
 {'title':'P3D: mixed linear model for GWAS (Zhang et al. 2010)','url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC2931336/'},
 {'title':'SciPy bounded scalar minimization: numerical convergence and bounds','url':'https://docs.scipy.org/doc/scipy/reference/optimize.minimize_scalar-bounded.html'},
 {'title':'On over-fitting in model selection and subsequent selection bias (Cawley and Talbot 2010)','url':'https://www.jmlr.org/papers/v11/cawley10a.html'}]
REFERENCES=[
 {'title':'Principal components analysis corrects for stratification in genome-wide association studies (Price et al. 2006)','url':'https://doi.org/10.1038/ng1847'},
 {'title':'Efficient methods to compute genomic predictions (VanRaden 2008)','url':'https://doi.org/10.3168/jds.2007-0980'},
 {'title':'Stopping rules in principal components analysis (Jackson 1993)','url':'https://doi.org/10.2307/1939574'},
 {'title':'rMVP: A Memory-efficient, Visualization-enhanced, and Parallel-accelerated tool for GWAS (Yin et al. 2021)','url':'https://doi.org/10.1016/j.gpb.2020.10.007'},
 {'title':'Iterative Usage of Fixed and Random Effect Models for Powerful and Efficient GWAS (Liu et al. 2016)','url':'https://doi.org/10.1371/journal.pgen.1005767'},
 {'title':'Official rMVP implementation and parameters','url':'https://github.com/xiaolei-lab/rMVP'}]

def write_table(path,columns,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(columns);w.writerows(rows)

def _integer(value,name,minimum,maximum):
    if isinstance(value,bool):raise ValueError(name+' must be an integer')
    try:v=float(value)
    except (TypeError,ValueError):raise ValueError(name+' must be an integer')
    if not math.isfinite(v) or v!=int(v) or not minimum<=v<=maximum:raise ValueError(f'{name} must be an integer between {minimum} and {maximum}')
    return int(v)

def resolve_model(config,has_kinship):
    requested=config.get('association_model','auto')
    if requested not in ('auto','GLM','MLM','FarmCPU'):raise ValueError('association_model must be auto, GLM, MLM or FarmCPU')
    st=config.get('structure',{})
    if not isinstance(st,dict):raise ValueError('structure must be an object')
    st=dict(st)
    # Legacy configuration keeps its original model; new explicit MLM constructs K.
    model=('MLM' if has_kinship else 'GLM') if requested=='auto' else requested
    kmode=st.get('kinship_mode','uploaded' if has_kinship else ('auto' if model=='MLM' else 'none'))
    if kmode not in ('auto','uploaded','none'):raise ValueError('kinship_mode must be auto, uploaded or none')
    if kmode=='uploaded' and not has_kinship:raise ValueError('Upload a kinship matrix before selecting uploaded kinship')
    if kmode=='auto' and has_kinship:raise ValueError('Uploaded kinship is present: choose uploaded, or remove it before automatic kinship')
    if model in ('GLM','FarmCPU') and kmode!='none':raise ValueError(model+' does not use an uploaded/random-effect K; explicitly choose kinship_mode none')
    if model=='MLM' and kmode=='none':raise ValueError('MLM requires automatic or uploaded kinship')
    pmode=st.get('pca_mode','none')
    if pmode not in ('none','auto'):raise ValueError('pca_mode must be none or auto; uploaded PCs belong in covariates')
    st.update(kinship_mode=kmode,pca_mode=pmode)
    return model,st

GRAM_BLOCK_MARKERS = 256   # columns per block of the Gram accumulation (8 bytes per sample and column)

def _gram_budget_check(k, route):
    """Refuse a dense k x k Gram route only when its memory need exceeds the budget oryvia_core.resources reports.
    The need is 8 k^2 bytes plus one block of GRAM_BLOCK_MARKERS columns; an unknown budget is not a refusal."""
    from oryvia_core import resources
    budget = resources.plan()['memory_budget_bytes']
    needed = 8*k*k + 8*k*GRAM_BLOCK_MARKERS
    if budget is not None and needed > budget:
        raise ValueError(f'{route} needs a {k} x {k} Gram matrix: {needed} bytes including one block of '
                         f'{GRAM_BLOCK_MARKERS} markers, but the memory budget is {budget} bytes. Use fewer samples '
                         'or markers, or a machine with more available memory.')

def prepare_structure(X,sample_ids,variants,settings,outdir,fixed_effect_rank=1,*,export_projection=False):
    """No phenotype values enter QC, allele frequencies, K or PCA selection."""
    X=np.asarray(X,float);n,m=X.shape;cfg=dict(settings);out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    ploidy=_integer(cfg.get('ploidy',2),'ploidy',1,127)
    if cfg.get('pca_mode')=='auto':_gram_budget_check(min(n,m),'Automatic PCA')
    if cfg.get('kinship_mode')=='auto':_gram_budget_check(n,'Automatic kinship')
    if n!=len(sample_ids) or m!=len(variants) or len(set(sample_ids))!=n:raise ValueError('Genotype structure labels and dimensions differ')
    if np.isinf(X).any() or np.any(X[np.isfinite(X)]<0) or np.any(X[np.isfinite(X)]>ploidy):raise ValueError('Structure requires dosages in the declared allele copy range')
    maf=float(cfg.get('maf_min',0));missing=float(cfg.get('missing_max',1))
    if not math.isfinite(maf) or not 0<=maf<.5 or not math.isfinite(missing) or not 0<=missing<=1:raise ValueError('Structure MAF must be in [0,0.5); missingness in [0,1]')
    observed=np.isfinite(X);count=observed.sum(0)
    means=np.divide(np.nansum(X,axis=0),count,out=np.zeros(m),where=count>0);p=means/ploidy
    span=np.max(X,axis=0,where=observed,initial=-np.inf)>np.min(X,axis=0,where=observed,initial=np.inf)
    miss=1-count/n
    keep=(count>=2)&span&(np.minimum(p,1-p)>=maf)&(miss<=missing)
    panel=cfg.get('marker_ids')
    if panel is not None:
        if not isinstance(panel,list) or len(set(panel))!=len(panel) or not set(panel)<={v['marker_id'] for v in variants}:raise ValueError('Structure marker_ids must be a unique list of known marker IDs')
        panel=set(panel)
        keep &= np.array([v['marker_id'] in panel for v in variants])
    from structure_ld import settings as ld_settings,prune as ld_prune
    ld_cfg=ld_settings(cfg.get('ld_pruning'),n)
    needed=cfg.get('pca_mode')=='auto' or cfg.get('kinship_mode')=='auto'
    ld_receipt=None;ld_records=[];before_ld=keep.copy()
    if ld_cfg['enabled']:
        if not needed:raise ValueError('Structure LD thinning requires automatic PCA or automatic kinship')
        # Correlation is scale-invariant: scale to the diploid range the workstation prune accepts.
        keep,ld_records,ld_receipt=ld_prune(X*(2.0/ploidy),variants,keep,ld_cfg)
        cfg['ld_pruning']=ld_cfg
        ld_columns=['marker_id','chromosome','position','status','retained','compared_pair_n','unestimable_pair_n','linked_retained_marker','pair_n','r2']
        write_table(out/'structure_ld_markers.tsv',ld_columns,[[r[k] for k in ld_columns] for r in ld_records])
        (out/'structure_ld_receipt.json').write_text(json.dumps(ld_receipt,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    qc=[]
    for j,v in enumerate(variants):
        reason=[]
        if count[j]<2:reason.append('fewer_than_two_observed')
        elif not span[j]:reason.append('monomorphic')
        if min(p[j],1-p[j])<maf:reason.append('below_structure_maf')
        if miss[j]>missing:reason.append('above_structure_missingness')
        if panel is not None and v['marker_id'] not in panel:reason.append('outside_structure_panel')
        if before_ld[j] and not keep[j]:reason.append('structure_ld_thinning')
        qc.append([v['marker_id'],int(count[j]),float(miss[j]),float(p[j]) if count[j] else None,float(min(p[j],1-p[j])) if count[j] else None,bool(keep[j]),';'.join(reason)])
    write_table(out/'marker_qc.tsv',['marker_id','observed_n','missing_fraction','counted_allele_frequency','maf','structure_included','reason'],qc)
    receipt={'schema':'oryvia.genotype_structure.v1','sample_ids':sample_ids,'sample_n':n,'input_marker_n':m,'structure_marker_n':int(keep.sum()),'settings':cfg,
      'qc_scope':'PCA and automatic kinship only; association tests retain the complete eligible variant universe',
      'missingness':'mean dosage imputation for structure only; association uses its declared model-specific policy',
      'panel':'explicit marker_ids' if panel is not None else 'all eligible markers; no automatic LD pruning',
      'parameter_provenance':{'maf_min':'user setting' if 'maf_min' in cfg else 'retain all nonmonomorphic markers (no MAF cutoff)', 'missing_max':'user setting' if 'missing_max' in cfg else 'retain all markers with two or more observed dosages'},
      'input_sha256':hashlib.sha256(np.asarray(X,dtype='<f8').tobytes()+json.dumps(sample_ids).encode()+json.dumps([v['marker_id'] for v in variants]).encode()).hexdigest(),'references':REFERENCES[:3], 'files':['marker_qc.tsv']}
    receipt['structure_marker_ids']=[v['marker_id'] for j,v in enumerate(variants) if keep[j]]
    if ld_receipt is not None:
        receipt['ld_pruning']=ld_receipt
        receipt['panel']=('explicit marker_ids; ' if panel is not None else '')+'eligible markers followed by native dosage LD thinning'
        receipt['files']+=['structure_ld_markers.tsv','structure_ld_receipt.json']
        receipt['references']+=ld_receipt['references']
    K=None;pcs=None
    if needed:
        if not keep.any():raise ValueError('No variable markers remain for population structure')
        selected=np.flatnonzero(keep)
        if ld_receipt is not None:
            by_id={v['marker_id']:j for j,v in enumerate(variants)}
            selected=np.array([by_id[k] for k in ld_receipt['retained_marker_ids']],dtype=int)
        M=np.where(np.isfinite(X[:,selected]),X[:,selected],means[selected]);Z=M-means[selected]
        variance_scale=means[selected]*((np.nansum(ploidy-X[:,selected],axis=0)/count[selected])/ploidy)
        if np.any(variance_scale<=0):raise ValueError('A nonconstant dosage panel falls outside the representable frequency scale')
        den=float(np.sum(variance_scale))
        if cfg.get('kinship_mode')=='auto':
            K=Z@Z.T/den;write_table(out/'kinship.tsv',['sample_id',*sample_ids],[[s,*K[i].tolist()] for i,s in enumerate(sample_ids)])
            receipt['kinship']={'source':'genotype_VanRaden_method_1','formula':'K = (X - Pp)(X - Pp)^T / sum_j Pp_j(1-p_j); P is declared ploidy','denominator':den,'engine_scaling':'divided by mean diagonal before REML','marker_n':int(keep.sum())};receipt['files'].append('kinship.tsv')
        if cfg.get('pca_mode')=='auto':
            Z/=np.sqrt(variance_scale)
            if n>len(selected):
                U,singular,_=linalg.svd(Z,full_matrices=False,check_finite=False)
                ev=(singular/np.sqrt(len(selected)))**2
                solver='thin_svd'
            else:
                C=Z@Z.T/len(selected);ev,U=np.linalg.eigh(C);order=np.argsort(ev)[::-1];ev=np.maximum(ev[order],0);U=U[:,order]
                solver='sample_gram_eigh'
            r=min(n-1,len(selected))
            if not r or ev[0]<=0:raise ValueError('No numerically resolvable PCA axis')
            positive=int(np.sum(ev[:r]/ev[0]>np.finfo(float).eps*max(Z.shape)))
            fraction=(ev[:r]/ev[0]);fraction/=fraction.sum()
            broken=np.cumsum(1/np.arange(r,0,-1))[::-1]/r
            recommended=0
            for j in range(r):
                if fraction[j]<=broken[j] or j>=positive:break
                recommended+=1
            rank=_integer(fixed_effect_rank,'fixed_effect_rank',1,n if export_projection else n-3)
            cap=min(positive,MAX_PC_COUNT) if export_projection else min(positive,MAX_PC_COUNT,n-rank-3)
            raw=cfg.get('pc_count','auto');chosen=min(recommended,cap) if raw=='auto' else _integer(raw,'pc_count',0,cap)
            path_max=_integer(cfg.get('pc_path_max',10),'pc_path_max',0,MAX_PC_COUNT)
            stages=sorted(set(range(min(path_max,cap)+1))|{chosen,min(recommended,cap)})
            pc_path=[{'pc_count':k,'cumulative_variance_fraction':float(fraction[:k].sum()),'remaining_variance_fraction':float(fraction[k:].sum()),
                      'next_eigenvalue_fraction':float(fraction[k]) if k<r else None,'next_broken_stick_fraction':float(broken[k]) if k<r else None,
                      'recommended':k==min(recommended,cap),'selected':k==chosen,'fixed_design_columns_upper_bound':rank+k,
                      'marker_residual_df_before_trait_missingness':n-rank-k-1} for k in stages]
            for j in range(U.shape[1]):
                if U[np.argmax(np.abs(U[:,j])),j]<0:U[:,j]*=-1
            pcs=U[:,:chosen]
            write_table(out/'principal_components.tsv',['sample_id',*[f'PC{i+1}' for i in range(chosen)]],[[s,*pcs[i].tolist()] for i,s in enumerate(sample_ids)])
            write_table(out/'pca_spectrum.tsv',['component','eigenvalue','variance_fraction','broken_stick_fraction','selected'],[[j+1,float(ev[j]),float(fraction[j]),float(broken[j]),j<chosen] for j in range(r)])
            write_table(out/'pc_parameter_path.tsv',list(pc_path[0]),[list(row.values()) for row in pc_path])
            receipt['pca']={'source':'genotype_frequency_standardized_PCA','formula':'Z_ij = (X_ij-2p_j)/sqrt(2p_j(1-p_j)); eigenvectors of ZZ^T/m','pc_count':chosen,'recommended_pc_count':min(recommended,cap),'unconstrained_recommended_pc_count':recommended,'recommendation_capped':recommended>cap,'maximum_pc_count':cap,'workstation_pc_limit':MAX_PC_COUNT,'baseline_fixed_effect_rank':rank,'count_source':'broken-stick leading consecutive components (Jackson 1993 heuristic)' if raw=='auto' else 'user supplied integer','selection_scope':'genotype-only descriptive structure heuristic; path reports nested genotype subspaces, not repeated GWAS fits; no phenotype or P-value tuning','available_rank':positive,'eigenvalues':ev[:r].tolist(),'variance_fractions':fraction.tolist(),'broken_stick_fractions':broken.tolist(),'parameter_path':pc_path};receipt['files']+=['principal_components.tsv','pca_spectrum.tsv','pc_parameter_path.tsv']
            receipt['pca'].update(solver=solver,ploidy=ploidy,formula='Z_ij=(X_ij-P*p_j)/sqrt(P*p_j*(1-p_j)); eigenvectors of ZZ^T/m', rank_rule='eigenvalue / leading eigenvalue > machine_eps * max(n,m)')
            if export_projection:
                scales=np.sqrt(ev[:chosen])*np.sqrt(len(selected))
                loadings=(Z.T@pcs)/scales if chosen else np.empty((len(selected),0))
                cols=['marker_id','chromosome','position','ref','alt','effect_allele','other_allele','mean_dosage','dosage_scale',*[f'PC{i+1}' for i in range(chosen)]]
                write_table(out/'pca_loadings.tsv',cols,([*(variants[j].get(k) for k in cols[:7]),means[j],np.sqrt(variance_scale[i]),*loadings[i]] for i,j in enumerate(selected)))
                receipt['pca']['singular_values']=scales.tolist()
                receipt['pca']['component_variance']=(scales**2/n).tolist()
                receipt['pca']['residual_variance']=float(ev[chosen:].sum()*len(selected)/(n*(len(selected)-chosen))) if chosen<len(selected) else 0.
                receipt['pca']['residual_model']='Mean discarded eigenvalue of the reference feature covariance (ML divisor n); PLINK-style mean imputation for the reference fit.'
                receipt['files'].append('pca_loadings.tsv')
    (out/'structure_receipt.json').write_text(json.dumps(_plain(receipt),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    return pcs,K,_plain(receipt)

def variance_settings(settings=None):
    if settings is not None and not isinstance(settings,dict):raise ValueError('variance_fit must be an object')
    cfg=dict(settings or {})
    unknown=set(cfg)-{'mode','grid_points','h2'}
    if unknown:raise ValueError('Unknown variance_fit settings: '+', '.join(sorted(unknown)))
    mode=cfg.get('mode','auto')
    if mode not in ('auto','manual'):raise ValueError('variance_fit mode must be auto or manual')
    points=_integer(cfg.get('grid_points',21),'variance grid_points',11,101)
    h2=None
    if mode=='manual':
        try:h2=float(cfg['h2'])
        except (ValueError,TypeError,KeyError):raise ValueError('Manual variance fitting requires h2')
        if not math.isfinite(h2) or not 0<=h2<=H2_UPPER:raise ValueError('Manual h2 must be between 0 and 0.999999')
    return {'mode':mode,'grid_points':points,'h2':h2,'lower':0.,'upper':H2_UPPER,'xatol':1e-7,'maxiter':200}

def null_model_context(y,D,K=None,settings=None):
    """REML covariance with an explicit bounded path; no marker statistics enter fitting.

    Return the engine's unchanged GLS context plus a reproducible null-fit receipt.
    Constants omitted from the profiled REML objective are identical only within
    this response, cohort and fixed design; paths do not compare PC models.
    """
    from engine import _covariance_context, _response_working_values
    y=np.asarray(y,float);D=np.asarray(D,float);n,p=D.shape
    dense_cohort_budget(n)
    if len(y)!=n or not np.isfinite(y).all() or not np.isfinite(D).all():raise ValueError('Null model requires finite, aligned response and fixed design')
    if n<=p+2 or np.linalg.matrix_rank(D)!=p:raise ValueError('insufficient_samples_or_covariate_rank')
    if np.ptp(y)==0:raise ValueError('constant_phenotype')
    common={'sample_n':n,'fixed_design_rank':p,'marker_residual_df':n-p-1,'condition_number_fixed_design':float(np.linalg.cond(D)),
            'response_sha256':hashlib.sha256(np.asarray(y,dtype='<f8').tobytes()).hexdigest(),
            'fixed_design_sha256':hashlib.sha256(np.asarray(D,dtype='<f8').tobytes()).hexdigest()}
    if K is None:
        ctx=_covariance_context(y,D,None)
        return ctx,{**common,'method':'OLS','mode':'not_applicable','h2':None,'objective':None,'boundary':'not_applicable','identifiability':'not_applicable','curve':[]}
    cfg=variance_settings(settings);K=np.asarray(K,float)
    if K.shape!=(n,n) or not np.isfinite(K).all():raise ValueError('Null covariance requires finite aligned K')
    work_y,response_scale,_=_response_working_values(y,linalg.qr(D,mode='economic')[0])
    eigen,u=linalg.eigh(K);eigen=np.maximum(eigen,0);uy=u.T@work_y;ud=u.T@D;evaluations=0
    def objective(h):
        nonlocal evaluations
        evaluations+=1
        v=h*eigen+(1-h)
        if np.min(v)<=0:return np.inf
        inv_sd=1/np.sqrt(v);wd=inv_sd[:,None]*ud
        q,r=linalg.qr(wd,mode='economic');diagonal=np.abs(np.diag(r))
        if np.min(diagonal)<=8*np.finfo(float).eps*max(wd.shape)*linalg.norm(wd):return np.inf
        wy=inv_sd*uy;residual=wy-q@(q.T@wy);rss=float(residual@residual)
        roundoff=8*np.finfo(float).eps*max(wd.shape)*linalg.norm(wy)
        if rss<=roundoff*roundoff:return np.inf
        # Preserve the recorded original-unit objective, using a dimensionless
        # residual calculation and a log-scale correction instead of squaring y.
        return float(.5*(np.log(v).sum()+2*np.log(diagonal).sum()+(n-p)*np.log(rss/(n-p)))+(n-p)*math.log(response_scale))
    grid=np.linspace(0,H2_UPPER,cfg['grid_points']);values=np.array([objective(h) for h in grid]);finite=values[np.isfinite(values)]
    if not len(finite):raise ValueError('No finite REML objective on the bounded variance path')
    flat_tolerance=1e-9*max(1.,float(np.ptp(finite)))
    flat=float(np.ptp(finite))<=flat_tolerance
    candidates=[(float(h),float(v),'grid') for h,v in zip(grid,values) if math.isfinite(v)];refinements=[]
    if cfg['mode']=='auto' and not flat:
        brackets=[]
        for i in range(1,len(grid)-1):
            if values[i]<=values[i-1] and values[i]<=values[i+1]:brackets.append((grid[i-1],grid[i+1]))
        # Boundary minima can have a narrow interior optimum between grid points.
        if values[0]<=values[1]:brackets.append((grid[0],grid[1]))
        if values[-1]<=values[-2]:brackets.append((grid[-2],grid[-1]))
        for lo,hi in brackets:
            fit=optimize.minimize_scalar(objective,bounds=(float(lo),float(hi)),method='bounded',options={'xatol':cfg['xatol'],'maxiter':cfg['maxiter']})
            refinements.append({'lower':float(lo),'upper':float(hi),'success':bool(fit.success),'evaluations':int(fit.nfev),'h2':float(fit.x),'objective':float(fit.fun) if np.isfinite(fit.fun) else None})
            if fit.success and np.isfinite(fit.fun):candidates.append((float(fit.x),float(fit.fun),'bounded_Brent'))
    if cfg['mode']=='manual':h2=cfg['h2'];score=objective(h2);selection='user_fixed'
    elif flat:h2=0.;score=objective(h2);selection='flat_objective_representative_h2_zero'
    else:h2,score,selection=min(candidates,key=lambda item:item[1])
    if not math.isfinite(score):raise ValueError('Chosen h2 has non-finite REML objective')
    # Reuse the same tested projection and SE implementation with the selected ratio.
    ctx=_covariance_context(y,D,K,fixed_h2=h2)
    best=min([v for _,v,_ in candidates]+[score]);curve=[{'h2':float(h),'objective':float(v) if np.isfinite(v) else None,'delta_objective':float(v-best) if np.isfinite(v) else None,'point_type':'grid'} for h,v in zip(grid,values)]
    curve.append({'h2':h2,'objective':score,'delta_objective':float(score-best),'point_type':'selected'})
    shape=h2*eigen+(1-h2);boundary='lower' if h2<=1e-6 else 'upper' if h2>=H2_UPPER-1e-6 else 'interior'
    receipt={**common,'method':'null_REML','mode':cfg['mode'],'h2':h2,'objective':score,'selection':selection,'boundary':boundary,
             'identifiability':'flat_objective' if flat else 'profile_varies','objective_span':float(np.ptp(finite)),
             'variance_shape_condition_number':float(np.max(shape)/np.min(shape)),'settings':cfg,'objective_evaluations':evaluations,
             'refinements':refinements,'all_refinements_converged':all(x['success'] for x in refinements),'curve':curve,
             'objective_scope':'Profiled negative restricted log likelihood up to constants; compare h2 only within this response/cohort/fixed design. Not an interval or a test.',
             'parameter_scope':'h2 is the K covariance fraction for normalized full-cohort K; this null-model estimate is not a marker effect or an externally validated heritability.',
             'selection_target':'null-model REML only; no GWAS P values, hit counts or candidate ranks used','references':DIAGNOSTIC_REFERENCES[:3]}
    return ctx,_plain(receipt)

# ---------------------------------------------------------------- external processes
# The child-process rule (standard input closed, a timeout, the whole process tree ended on timeout) is implemented once,
# in platform_runtime.run_bounded. These names keep the probe and its tests unchanged.
_alive=process_alive

def run_external(argv,*,timeout,env=None,cwd=None):
    """(returncode, stdout, stderr) of an R or other external run; the returncode is None when the timeout ended it."""
    try:done=run_bounded(argv,timeout=timeout,capture_output=True,text=True,encoding='utf8',errors='replace',env=env,cwd=cwd)
    except subprocess.TimeoutExpired as error:return None,error.output or '',error.stderr or ''
    return done.returncode,done.stdout,done.stderr

# ---------------------------------------------------------------- rMVP availability
# Starting R can take a long time on some machines, so the probe never runs on a request. The first request starts it
# in a background thread and answers 'checking'; later requests read the answer, kept in memory and in PROBE_CACHE and
# keyed by the R executable and library paths and their modification times. Only a definitive answer is cached: a probe
# stopped at its timeout is retried after a restart or a change to the library.
PROBE_TIMEOUT_SECONDS=60
PROBE_CACHE=HERE/'workspace_data'/'rmvp_probe.json'
PROBE_PACKAGES=('rMVP','bigmemory','jsonlite')
_PROBE_LOCK=threading.Lock()
_PROBE={'key':None,'result':None,'thread':None}

def _mtime(path):
    try:return Path(path).stat().st_mtime_ns
    except OSError:return 0

def _probe_key(exe,lib):
    return json.dumps({'rscript':str(exe),'rscript_mtime':_mtime(exe),'library':str(lib),'library_mtime':_mtime(lib),
                       'packages':[_mtime(Path(lib)/name/'DESCRIPTION') for name in PROBE_PACKAGES]},sort_keys=True)

def _probe_result(exe,lib,**changes):
    result={'available':False,'status':'not_available','result_import':True,'library':str(lib),'rscript':exe,
            'version':None,'reason':'Rscript unavailable'}
    result.update(changes)
    return result

def _probe_argv(exe,code):
    """Command line of the probe (tests replace it)."""
    return [exe,'--vanilla','-e',code]

def _probe_run(exe,lib):
    """Run the probe now, bounded by PROBE_TIMEOUT_SECONDS."""
    code=r_library_code(HERE)+'oryvia_require("rMVP"); oryvia_require("bigmemory"); oryvia_require("jsonlite"); cat("ORYVIA_RMVP=",as.character(packageVersion("rMVP")),sep="")'
    try:returncode,stdout,stderr=run_external(_probe_argv(exe,code),timeout=PROBE_TIMEOUT_SECONDS,env=r_environment(HERE))
    except Exception as error:return _probe_result(exe,lib,reason=str(error))
    if returncode is None:
        return _probe_result(exe,lib,reason=f'The rMVP check did not finish within {PROBE_TIMEOUT_SECONDS} s and was stopped.',timed_out=True)
    if returncode==0 and 'ORYVIA_RMVP=' in stdout:
        return _probe_result(exe,lib,available=True,status='available',version=stdout.split('ORYVIA_RMVP=')[-1].strip(),reason='',license='Apache License 2.0')
    return _probe_result(exe,lib,reason=stderr[-1500:] or 'rMVP failed to load')

def _cached_probe(key):
    try:data=json.loads(PROBE_CACHE.read_text(encoding='utf8'))
    except (OSError,ValueError):return None
    return data.get('result') if isinstance(data,dict) and data.get('key')==key else None

def _store_probe(key,result):
    with _PROBE_LOCK:_PROBE.update(key=key,result=result)
    if result.get('timed_out'):return
    try:
        PROBE_CACHE.parent.mkdir(parents=True,exist_ok=True)
        temporary=PROBE_CACHE.with_suffix('.tmp')
        temporary.write_text(json.dumps({'key':key,'result':result},ensure_ascii=False,indent=1),encoding='utf8')
        os.replace(temporary,PROBE_CACHE)
    except OSError:pass

def _probe_thread(key,exe,lib):
    _store_probe(key,_probe_run(exe,lib))
    with _PROBE_LOCK:
        if _PROBE['thread'] is threading.current_thread():_PROBE['thread']=None

def _probe_location():
    return find_executable('Rscript','HAP_RSCRIPT','runtime/R/bin/Rscript.exe',HERE),r_library(HERE)

def rmvp_status(force=False):
    """rMVP availability for a request. It never waits for R: the answer is 'checking' while the background probe runs.
    force=True waits for the answer instead (see rmvp_status_blocking)."""
    if force:return rmvp_status_blocking()
    exe,lib=_probe_location()
    if not exe:return _probe_result(None,lib)
    key=_probe_key(exe,lib)
    with _PROBE_LOCK:
        if _PROBE['key']==key and _PROBE['result'] is not None:return dict(_PROBE['result'])
    cached=_cached_probe(key)
    if cached is not None:
        with _PROBE_LOCK:_PROBE.update(key=key,result=cached)
        return dict(cached)
    with _PROBE_LOCK:
        if _PROBE['thread'] is None:
            _PROBE.update(key=key,result=None,thread=threading.Thread(target=_probe_thread,args=(key,exe,lib),name='oryvia-rmvp-probe',daemon=True))
            _PROBE['thread'].start()
    return _probe_result(exe,lib,status='checking',reason='The rMVP check is running in the background; the status updates on the next request.')

def rmvp_status_blocking():
    """rMVP availability with the answer waited for, bounded by PROBE_TIMEOUT_SECONDS. For model runs and the platform
    check; never for a page request."""
    exe,lib=_probe_location()
    if not exe:return _probe_result(None,lib)
    key=_probe_key(exe,lib)
    with _PROBE_LOCK:thread=_PROBE['thread'] if _PROBE['key']==key else None
    if thread is not None:thread.join(PROBE_TIMEOUT_SECONDS+30)
    with _PROBE_LOCK:
        if _PROBE['key']==key and _PROBE['result'] is not None:return dict(_PROBE['result'])
    cached=_cached_probe(key)
    if cached is None:
        cached=_probe_run(exe,lib)
        _store_probe(key,cached)
    else:
        with _PROBE_LOCK:_PROBE.update(key=key,result=cached)
    return dict(cached)

def run_farmcpu(X,Y,D,sample_ids,variants,config,outdir):
    """Call rMVP, preserve its effects, SE and P; never substitute a GLM run."""
    status=rmvp_status_blocking()
    if not status['available']:raise ValueError('FarmCPU unavailable: '+status['reason'])
    cfg=dict(config or {});unknown=set(cfg)-{'max_loop','method_bin','threads','timeout','bin_size','bin_selection','qtn_threshold','converge','p_threshold','bound','seed'}
    if unknown:raise ValueError('Unknown FarmCPU parameters: '+', '.join(sorted(unknown)))
    args={'maxLoop':_integer(cfg.get('max_loop',10),'max_loop',2,100),'method.bin':cfg.get('method_bin','EMMA'),'ncpus':_integer(cfg.get('threads',1),'threads',1,64)}
    if args['method.bin'] not in ('EMMA','static','FaST-LMM'):raise ValueError('Unknown FarmCPU bin method')
    for src,dst in [('bin_size','bin.size'),('bin_selection','bin.selection')]:
        if src in cfg:
            if not isinstance(cfg[src],list) or not cfg[src]:raise ValueError(src+' must be a nonempty list')
            args[dst]=[_integer(v,src,1,10**10) for v in cfg[src]]
    for src,dst in [('qtn_threshold','QTN.threshold'),('converge','converge'),('p_threshold','p.threshold')]:
        if src in cfg:
            value=float(cfg[src])
            if not math.isfinite(value) or not 0<value<=1:raise ValueError(src+' must be in (0,1]')
            args[dst]=value
    if 'bound' in cfg:args['bound']=_integer(cfg['bound'],'bound',1,len(sample_ids)-4)
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True);mask=np.isfinite(Y);x=np.asarray(X)[mask];y=np.asarray(Y)[mask];design=np.asarray(D)[mask]
    if len(y)<=design.shape[1]+3 or np.linalg.matrix_rank(design)!=design.shape[1]:raise ValueError('FarmCPU has insufficient complete phenotype samples or singular covariates')
    counts=np.isfinite(x).sum(0);means=np.divide(np.nansum(x,axis=0),counts,out=np.zeros(x.shape[1]),where=counts>0);keep=(counts>=2)&(np.nansum((x-means)**2,axis=0)>1e-12)
    if keep.sum()<2:raise ValueError('FarmCPU requires at least two variable markers')
    indices=np.flatnonzero(keep);dosage=np.where(np.isfinite(x[:,keep]),x[:,keep],means[keep]);sids=[s for s,ok in zip(sample_ids,mask) if ok]
    # Numeric chromosome codes are a local computational map, original labels stay unchanged.
    chromosomes=list(dict.fromkeys(str(v['chromosome']) for v in variants));chrmap={c:i+1 for i,c in enumerate(chromosomes)}
    write_table(out/'genotype.tsv',[str(j+1) for j in indices],dosage.tolist())
    write_table(out/'phenotype.tsv',['sample_id','trait'],zip(sids,y.tolist()))
    write_table(out/'map.tsv',['marker_id','chromosome','position'],[[variants[j]['marker_id'],chrmap[str(variants[j]['chromosome'])],variants[j]['position']] for j in indices])
    if design.shape[1]>1:write_table(out/'covariates.tsv',[f'C{i}' for i in range(1,design.shape[1])],design[:,1:].tolist())
    runconfig={'args':args,'seed':_integer(cfg.get('seed',0),'seed',0,2147483647)};(out/'config.json').write_text(json.dumps(runconfig),encoding='utf8')
    cmd=[status['rscript'],'--vanilla',str(HERE/'gwas_farmcpu.R'),str(HERE),str(out.resolve())]
    timeout=_integer(cfg.get('timeout',7200),'timeout',1,86400)
    returncode,stdout,stderr=run_external(cmd,timeout=timeout,env=r_environment(HERE))
    (out/'farmcpu_console.txt').write_text(stdout+'\n'+stderr,encoding='utf8')
    if returncode is None:raise ValueError(f'rMVP FarmCPU was stopped after {timeout} s; see farmcpu_console.txt.')
    if returncode:raise ValueError('rMVP FarmCPU failed; see farmcpu_console.txt: '+stderr[-1800:])
    with (out/'farmcpu_results.tsv').open(encoding='utf8') as f:raw=list(csv.DictReader(f,delimiter='\t'))
    if len(raw)!=len(indices):raise ValueError('FarmCPU returned unexpected marker count')
    results=[];excluded=[{'index':int(j),'reason':'FarmCPU fewer than two observed or monomorphic dosages'} for j in np.flatnonzero(~keep)]
    for j,r in zip(indices,raw):
        if r['marker_id']!=variants[j]['marker_id']:raise ValueError('FarmCPU marker order mismatch')
        try:values=[float(r[k]) for k in ('effect','se','p')]
        except ValueError:values=[np.nan]*3
        if not all(math.isfinite(v) for v in values) or values[1]<=0 or not 0<=values[2]<=1:excluded.append({'index':int(j),'reason':'FarmCPU non_estimable_variant'});continue
        results.append({'index':int(j),'beta':values[0],'se':values[1],'p_value':values[2],'n':len(y),'n_observed_genotype':int(counts[j]),'dosage_imputed_n':int(len(y)-counts[j])})
    receipt=json.loads((out/'farmcpu_receipt.json').read_text(encoding='utf8'))
    receipt.update(sample_ids=sids,chromosome_encoding=chrmap,variant_indices=indices.tolist(),imputed_dosage_n=int(np.isnan(x[:,keep]).sum()),missingness='Phenotype-complete cohort; each retained marker mean-imputed within that cohort. No phenotype imputation.',effect_scope='rMVP final conditional effects and SE after pseudo-QTN selection; P values retain native substitution behavior, not recomputed from beta/SE.',parameter_provenance='rMVP documented defaults except one CPU by default; explicit overrides recorded. No uploaded kinship is passed to FarmCPU.',references=REFERENCES[3:])
    (out/'farmcpu_receipt.json').write_text(json.dumps(_plain(receipt),indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    return results,excluded,receipt

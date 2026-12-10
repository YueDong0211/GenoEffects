"""Nested validation of train-only Gaussian scan -> EB -> selection -> ridge.

Every training split relearns genotype transforms, PCs, kinship, null REML,
all-marker association, the empirical prior and candidate ranking. Native mash,
SuSiE and BCF are not silently substituted into this prediction procedure.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
from pathlib import Path
import re

import numpy as np
from scipy import linalg, special
from engine import _scan_context, _mixture_fit
from posterior_numeric import gaussian_mixture_mean_sd
from gwas_models import null_model_context
from phenotype_validation import (_folds, _transform_fit, _apply, _metrics,
    _numeric, _identifiers, _integer, _clean, _digest, _loss_scale, _scaled_sse, _loss_record)
from gxe_mixed import _write

SCHEMA = 'oryvia.pipeline_validation.v1'
METHOD_ID = 'pipeline_validation'
PAYLOAD_KEYS = {'sample_ids','genotype','marker_ids','outcome','covariates','covariate_names',
                'covariate_provenance','groups','provenance','config','outcome_unit'}
CONFIG_KEYS = {'mode','split_mode','outer_folds','inner_folds','seed','n_pcs','association_model',
               'top_k_grid','lambda_grid','top_k','ridge_lambda','eb_grid_size','eb_max_iter',
               'eb_tolerance','panel_unselected_confirmed'}
LIMITS = {'max_samples': 500, 'max_markers': 2048, 'max_cells': 500000, 'max_training_fits': 64}
REFERENCES = [
    {'id': 'VarmaSimon2006', 'title': 'Varma S, Simon R (2006). Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics 7:91.',
     'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/', 'supports': 'Repeat preprocessing and model selection within each outer training split; use untouched outer folds for prediction error.'},
    {'id': 'Roberts2017', 'title': 'Roberts DR et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40:913–929.',
     'url': 'https://doi.org/10.1111/ecog.02881', 'supports': 'Choose group holdout to match the intended transfer task and retain complete groups in both loops.'},
    {'id': 'Kang2010', 'title': 'Kang HM et al. (2010). Variance component model to account for sample structure in genome-wide association studies. Nature Genetics 42:348–354.',
     'url': 'https://pmc.ncbi.nlm.nih.gov/articles/PMC3092069/', 'supports': 'Marker-free covariance adjustment, learned afresh within each training fold in this validator.'},
    {'id': 'Stephens2017', 'title': 'Stephens M (2017). False discovery rates: a new deal. Biostatistics 18:275–294.',
     'url': 'https://doi.org/10.1093/biostatistics/kxw041', 'supports': 'Normal-mixture empirical-Bayes shrinkage of effect estimates with standard errors. ORYVIA uses its own finite-grid mixture implementation.'},
    {'id': 'HoerlKennard1970', 'title': 'Hoerl AE, Kennard RW (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. Technometrics 12:55–67.',
     'url': 'https://doi.org/10.1080/00401706.1970.10488634', 'supports': 'Quadratic regularization; this implementation combines selected markers in a frozen training-covariance GLS loss.'},
]
FORMULAS = [{'id': 'pipeline.eb',
  'latex': '\\hat b_j\\mid b_j\\sim N(b_j,s_j^2),\\quad b_j\\sim\\sum_k\\pi_kN(0,\\tau_k^2)',
  'meaning': 'Learn finite-grid mixture weights from unique exact training genotype patterns, then rank the '
             'complete training scan by absolute posterior mean. This is a correlated-marker marginal '
             'composite likelihood.',
  'symbols': {'j': 'unique exact training genotype-pattern index',
              'b_hat_j,s_j': 'training marginal association estimate and sampling standard error',
              'b_j': 'latent marginal effect under the working normal-means model',
              'pi_k,tau_k^2': 'nonnegative finite-grid mixture masses summing to one and component '
                              'variances; a zero variance is an atom'},
  'units': 'Effects, standard errors and tau have the same current training effect unit; variances have its '
           'square.',
  'assumptions': ['Prior weights learned using training rows only.',
                  'Correlated marginal estimates form a composite working likelihood; this is not a joint '
                  'causal coefficient model.'],
  'reference_urls': ['https://doi.org/10.1093/biostatistics/kxw041']},
 {'id': 'pipeline.ridge',
  'latex': '(\\hat\\gamma,\\hat\\theta)=\\arg\\min_{\\gamma,\\theta}\\{n_T^{-1}(y_T-D_T\\gamma-Z_{T,S}\\theta)^T\\Omega_T^{-1}(y_T-D_T\\gamma-Z_{T,S}\\theta)+\\lambda\\|\\theta\\|_2^2\\}',
  'meaning': 'The selected set S and covariance shape are learned inside this training split. Predict the '
             'fixed part D gamma + Z theta, without a held-out phenotype or a cross-fold BLUP.',
  'symbols': {'T,n_T': 'current training row set and its size',
              'D_T,gamma': 'n_T by q unpenalized fixed design and q-vector coefficient',
              'Z_{T,S},theta': 'training-standardized selected marker matrix and its coefficient vector',
              'S': 'marker set selected only within this training split',
              'Omega_T': 'positive-definite n_T by n_T covariance shape frozen for the fit',
              'lambda': 'positive dimensionless ridge tuning setting on standardized marker columns'},
  'units': 'Residual quadratic mean and penalty both have squared outcome units in the current fit; '
           'standardized marker values and Omega are dimensionless.',
  'assumptions': ['Covariance shape, imputation, scaling, PCs, prior and selection are relearned without the '
                  'validation outcomes.',
                  'Predictions use the fitted fixed part; no held-out response BLUP is supplied.'],
  'reference_urls': ['https://doi.org/10.1080/00401706.1970.10488634',
                     'https://pmc.ncbi.nlm.nih.gov/articles/PMC3092069/',
                     'https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/']},
 {'id': 'pipeline.tuning',
  'latex': '(\\hat '
           'k_T,\\hat\\lambda_T)=\\arg\\min_{k,\\lambda}\\frac{\\sum_{v\\in\\mathrm{inner}(T)}\\sum_{i\\in '
           'v}(y_i-\\hat y_i^{(-v,k,\\lambda)})^2}{\\sum_{v\\in\\mathrm{inner}(T)}|v|}',
  'meaning': 'Each inner training set reruns the entire pipeline. Exact ties choose fewer requested '
             'candidates and stronger regularization.',
  'symbols': {'k,lambda': 'requested top-marker count and positive ridge parameter from the declared finite '
                          'grids',
              'v': 'one inner validation fold, complete groups when selected',
              'y_hat_i^{(-v,k,lambda)}': 'prediction after rerunning all pipeline stages on inner training '
                                         'rows',
              'T': 'outer training set; only its rows enter the inner objective'},
  'units': 'Criterion is mean squared phenotype error; k is a count and lambda is dimensionless.',
  'assumptions': ['Grid and tie rule fixed independently of the outer outcomes.',
                  'All validation rows enter the pooled denominator; smaller requested k then larger lambda '
                  'breaks exact ties.'],
  'reference_urls': ['https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/',
                     'https://doi.org/10.1111/ecog.02881']}]


def _settings(config):
    keys = {'mode','split_mode','outer_folds','inner_folds','seed','n_pcs','association_model',
            'top_k_grid','lambda_grid','top_k','ridge_lambda','eb_grid_size','eb_max_iter','eb_tolerance',
            'panel_unselected_confirmed'}
    if config is None: config = {}
    if not isinstance(config,dict) or set(config)-keys: raise ValueError('Unknown full-pipeline validation settings')
    c = {'mode':'default','split_mode':'material','outer_folds':5,'inner_folds':3,'seed':20261022,
         'n_pcs':0,'association_model':'MLM','eb_grid_size':20,'eb_max_iter':1000,'eb_tolerance':1e-8,
         'panel_unselected_confirmed':False}
    c.update(copy.deepcopy(config))
    if c['panel_unselected_confirmed'] is not True: raise ValueError('Confirm that the supplied raw genotype panel was not selected using this cohort outcome')
    if c['mode'] not in ('default','manual','data_driven'): raise ValueError('mode must be default, manual or data_driven')
    if c['split_mode'] not in ('material','group'): raise ValueError('split_mode must be material or group')
    if c['association_model'] not in ('GLM','MLM'): raise ValueError('association_model must be GLM or MLM')
    for key,low,high in [('outer_folds',2,10),('inner_folds',2,10),('n_pcs',0,10),('seed',0,2147483647),('eb_grid_size',8,50),('eb_max_iter',20,3000)]:
        c[key]=_integer(c[key],key,low,high)
    tol=c['eb_tolerance']
    if isinstance(tol,bool) or not isinstance(tol,(int,float)) or not 1e-11<=tol<=1e-4: raise ValueError('eb_tolerance outside supported range')
    if c['mode']=='manual':
        if 'top_k_grid' in c or 'lambda_grid' in c or 'top_k' not in c or 'ridge_lambda' not in c: raise ValueError('manual mode requires top_k and ridge_lambda, with no tuning grids')
        c['top_k_grid']=[c.pop('top_k')];c['lambda_grid']=[c.pop('ridge_lambda')]
    else:
        if 'top_k' in c or 'ridge_lambda' in c: raise ValueError('Fixed top_k/ridge_lambda require manual mode')
        c.setdefault('top_k_grid',[5,20,50]);c.setdefault('lambda_grid',[.01,.1,1.,10.])
    for key in ('top_k_grid','lambda_grid'):
        values=c[key]
        if not isinstance(values,list) or not 1<=len(values)<=8: raise ValueError(key+' requires 1–8 values')
        if key=='top_k_grid':values=[_integer(v,key,1,LIMITS['max_markers']) for v in values]
        elif any(isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 1e-10<=v<=1e10 for v in values):raise ValueError('lambda_grid values must be positive finite numbers')
        if len(set(values))!=len(values): raise ValueError(key+' must contain unique values')
        c[key]=sorted(values)
    if c['outer_folds']*(c['inner_folds']+1)>LIMITS['max_training_fits']: raise ValueError('Requested training fits exceed the dense local work limit')
    return c


def _validate(payload,config):
    if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS: raise ValueError('Use raw X/y; precomputed kinship, PCA, selected candidate lists, posteriors and unknown input fields are not accepted')
    if config is not None and 'config' in payload: raise ValueError('Supply config either inside payload or separately')
    if 'outcome_unit' in payload and (not isinstance(payload['outcome_unit'],str) or not payload['outcome_unit'].strip()):
        raise ValueError('outcome_unit must name the unit of both observations and predictions')
    c=_settings(payload.get('config') if config is None else config)
    samples=_identifiers(payload.get('sample_ids'),'sample_ids');markers=_identifiers(payload.get('marker_ids'),'marker_ids');n,p=len(samples),len(markers)
    if not 24<=n<=LIMITS['max_samples'] or p>LIMITS['max_markers'] or n*p>LIMITS['max_cells']:raise ValueError('Full-pipeline local validation requires 24–500 materials, up to 2048 markers and 500000 matrix cells')
    X=_numeric(payload.get('genotype'),'genotype',(n,p),True);y=_numeric(payload.get('outcome'),'outcome',(n,),True)
    if np.any(np.abs(y[np.isfinite(y)])>1e12):raise ValueError('outcome magnitude exceeds the supported numerical scale')
    if np.any((X<0)|(X>2)):raise ValueError('genotype must contain original diploid 0–2 dosages or null')
    raw=payload.get('covariates',[[] for _ in samples])
    if not isinstance(raw,list) or len(raw)!=n or any(not isinstance(v,list) for v in raw):raise ValueError('covariates must align with original materials')
    q=len(raw[0]);C=_numeric(raw,'covariates',(n,q),True)
    if np.any(np.abs(C[np.isfinite(C)])>1e12):raise ValueError('covariate magnitude exceeds the supported numerical scale')
    if q>12:raise ValueError('At most twelve observed covariates are supported')
    names=payload.get('covariate_names',[])
    if q:
        names=_identifiers(names,'covariate_names',q)
        sources=payload.get('covariate_provenance')
        if not isinstance(sources,list) or len(sources)!=q:raise ValueError('Declare independent source provenance for every covariate')
        for name,source in zip(names,sources):
            if re.search(r'(^PC(?:A)?[ _-]*\d*$|kinship|posterior|predicted|candidate|gwas|mash|susie|bcf)',name,re.I):raise ValueError('Precomputed cohort-derived adjustment columns are not accepted; request training-fold PCA')
            if not isinstance(source,dict) or set(source)!={'source_kind','available_at_prediction','fitted_on_this_cohort'} or source['source_kind'] not in ('raw_observed','external_fixed') or source['available_at_prediction'] is not True or source['fitted_on_this_cohort'] is not False:
                raise ValueError('Covariates must be observed at prediction or fixed externally, not fitted on this cohort')
    elif names!=[] or payload.get('covariate_provenance',[])!=[]:raise ValueError('Covariate metadata must match supplied columns')
    groups=payload.get('groups')
    if groups is not None:
        if not isinstance(groups,list) or len(groups)!=n or any(not isinstance(g,str) or not g.strip() or len(g)>240 for g in groups):raise ValueError('groups must give one nonempty label for every material')
    if c['split_mode']=='group' and groups is None:raise ValueError('Group holdout requires explicit original group labels')
    keep=np.isfinite(y)&np.isfinite(C).all(axis=1)
    excluded=[{'sample_id':samples[i],'reason':'missing_outcome_or_observed_covariate'} for i in np.flatnonzero(~keep)]
    ids=[s for s,k in zip(samples,keep) if k];groups=[s for s,k in zip(groups,keep) if k] if groups is not None else None
    if len(ids)<24:raise ValueError('Fewer than 24 materials remain after declared outcome/covariate exclusions')
    if 'provenance' in payload and not isinstance(payload['provenance'],dict):raise ValueError('provenance must be an object')
    try:json.dumps(payload,allow_nan=False)
    except (TypeError,ValueError,RecursionError):raise ValueError('Input must contain finite JSON values; missing numeric data use null') from None
    return c,ids,markers,X[keep],y[keep],C[keep],groups,excluded


def _posterior(beta,se,prior):
    tau=np.asarray(prior['tau']);pi=np.asarray(prior['pi'])
    marginal_sd=np.hypot(se[:,None],tau[None,:])
    ll=-.5*np.log(2*np.pi)-np.log(marginal_sd)-.5*(beta[:,None]/marginal_sd)**2
    logpi=np.full(len(pi),-np.inf);positive=pi>0;logpi[positive]=np.log(pi[positive])
    logw=ll+logpi;w=np.exp(logw-special.logsumexp(logw,axis=1)[:,None])
    shrink=(tau[None,:]/marginal_sd)**2;mu=shrink*beta[:,None]
    component_sd=(se[:,None]/marginal_sd)*tau[None,:]
    # Within-component uncertainty plus centered between-component uncertainty.
    # E[b^2]-E[b]^2 loses a small but estimable SD near a nonzero effect.
    moments=np.asarray([gaussian_mixture_mean_sd(wi,mi,si)
                        for wi,mi,si in zip(w,mu,component_sd)])
    return moments[:,0],moments[:,1]


def fit_training_pipeline(X,y,C,marker_ids,sample_ids,config):
    """Fit without any held-out data arguments; return replayable training state."""
    cfg=config;transform=_transform_fit(np.asarray(X,float),np.asarray(C,float),marker_ids,cfg['n_pcs'],None)
    Z=transform['Z'];D=transform['D'];n=len(y)
    K=Z@Z.T/Z.shape[1];K/=np.diag(K).mean()
    ctx,null=null_model_context(np.asarray(y,float),D,K if cfg['association_model']=='MLM' else None)
    beta,se,info,good=_scan_context(ctx,Z);good=good&np.isfinite(beta)&np.isfinite(se)&(se>0)
    if not good.any():raise ValueError('No estimable marker remains in a training-fold scan')
    valid=np.flatnonzero(good)
    # Avoid counting duplicated training dosage vectors as extra EB observations.
    _,unique=np.unique(Z[:,valid].T,axis=0,return_index=True);learn=valid[np.sort(unique)]
    _,_,_,prior=_mixture_fit(beta[learn],se[learn],{'eb_grid_size':cfg['eb_grid_size'],'eb_max_iter':cfg['eb_max_iter'],'eb_tol':cfg['eb_tolerance']})
    if not prior['converged']:raise ValueError('Training-fold empirical-Bayes fit failed to converge')
    post,postsd=_posterior(beta[valid],se[valid],prior)
    score={int(j):float(abs(v)) for j,v in zip(valid,post)}
    order=sorted(valid.tolist(),key=lambda j:(-score[j],int(transform['selected'][j])))
    original=transform['selected'];scan=[];lookup={int(j):a for a,j in enumerate(valid)}
    for j in range(Z.shape[1]):
        k=lookup.get(j);scan.append({'marker_id':marker_ids[int(original[j])],'original_marker_index':int(original[j]),
            'status':'complete' if k is not None else 'not_estimable_after_adjustment',
            'beta_per_training_sd':float(beta[j]) if k is not None else None,'se':float(se[j]) if k is not None else None,
            'posterior_mean':float(post[k]) if k is not None else None,'posterior_sd':float(postsd[k]) if k is not None else None,
            'selection_score':score.get(j)})
    train_payload={'sample_ids':sample_ids,'X':_clean(X),'y':_clean(y),'covariates':_clean(C),'marker_ids':marker_ids}
    receipts={'training_sample_ids':list(sample_ids),'training_input_sha256':_digest(train_payload),
        'preprocessing':{'fit_scope':'training only; no held-out rows supplied','marker_ids':marker_ids,
            'marker_means':_clean(transform['means']),'marker_scales':_clean(transform['scales']),
            'retained_marker_ids':[marker_ids[int(j)] for j in original],'feature_rows':transform['feature_rows'],
            'covariate_means':_clean(transform['covariate_means']),'covariate_scales':_clean(transform['covariate_scales']),
            'pca_loadings':_clean(transform['loadings']),'pca_scales':_clean(transform['pc_scales'])},
        'kinship':{'source':'training-imputed standardized full variable panel; ZZ^T/m then mean diagonal one',
            'training_material_ids':list(sample_ids),'shape':list(K.shape),'sha256':_digest(K.tolist()),'used_in_scan':cfg['association_model']=='MLM'},
        'null_covariance':null,'all_candidate_scan':scan,
        'empirical_prior':{**_clean(prior),'learning_marker_ids':[marker_ids[int(original[j])] for j in learn],
            'learned_unique_patterns':len(learn),'scanned_estimable_markers':len(valid),
            'interpretation':'training-only marginal EB composite-likelihood fit; dependence retained; not a causal or coefficient-coverage validation'},
        'candidate_ranking':[marker_ids[int(original[j])] for j in order],
        'training_steps':['impute_and_scale','PCA','training_kinship','null_covariance','all_marker_scan','EB_prior','candidate_rank']}
    return {'transform':transform,'ctx':ctx,'order':order,'receipt':receipts,'marker_ids':marker_ids,'cache':{}}


def predict_training_pipeline(fit,test_X,test_C,top_k,ridge_lambda):
    """Apply a fitted pipeline without accepting held-out outcomes."""
    Zte,Dte=_apply(fit['transform'],np.asarray(test_X,float),np.asarray(test_C,float))
    ctx=fit['ctx'];D=ctx['D'];y=ctx['y'];P=ctx['P'];Q=ctx['Q'];Zall=fit['transform']['Z'];n=len(y)
    indices=fit['order'][:min(top_k,len(fit['order']))];Z=Zall[:,indices]
    if top_k not in fit['cache']:
        eig,U=linalg.eigh(Q);half=(U*np.sqrt(np.maximum(eig,0)))@U.T
        u,s,vt=linalg.svd(half@Z,full_matrices=False)
        fit['cache'][top_k]=(u,s,vt,half@y)
    u,s,vt,target=fit['cache'][top_k]
    b=vt.T@((s/(s*s+n*ridge_lambda))*(u.T@target))
    solve=lambda response:linalg.solve(D.T@P@D,D.T@P@response,assume_a='pos')
    baseline=Dte@solve(y);gamma=solve(y-Z@b);prediction=Dte@gamma+Zte[:,indices]@b
    if not np.isfinite(prediction).all():raise ValueError('Training-selected prediction exceeded finite arithmetic')
    selected=[fit['marker_ids'][int(fit['transform']['selected'][j])] for j in indices]
    return baseline,prediction,{'requested_top_k':int(top_k),'selected_marker_ids':selected,'ridge_lambda':float(ridge_lambda),
        'joint_coefficients_per_training_sd':b.tolist(),'adjustment_coefficients':gamma.tolist(),
        'prediction_type':'conditional fixed-part GLS ridge; no held-out residual or cross-fold BLUP'}


def validate_input(payload,config=None):
    """Pure preflight: dimensions, declarations and every nested split; no fit."""
    cfg,ids,markers,X,y,C,groups,excluded=_validate(payload,config)
    folds=_folds(len(ids),groups,cfg['split_mode'],cfg['outer_folds'],cfg['seed'])
    for oi,test in enumerate(folds):
        train=np.setdiff1d(np.arange(len(ids)),test)
        train_groups=[groups[j] for j in train] if groups is not None else None
        inner=_folds(len(train),train_groups,cfg['split_mode'],cfg['inner_folds'],cfg['seed']+1009*(oi+1))
        if min(len(train)-len(v) for v in inner)<=C.shape[1]+cfg['n_pcs']+3:
            raise ValueError('Inner training folds leave insufficient residual information for the declared adjustment dimension')
    return {'status':'READY','method_id':METHOD_ID,'analysis_n':len(ids),'sample_n':len(ids),
            'marker_n':len(markers),'training_fit_count':cfg['outer_folds']*(cfg['inner_folds']+1),'config':cfg}


def example():
    from platform_runtime import registered_example
    document=json.loads((registered_example('pipeline_validation')).read_text(encoding='utf8'))
    return {'method_id':METHOD_ID,'synthetic':True,**document.get('request',document)}


def analyze(payload,config=None,outdir=None):
    original=copy.deepcopy(payload);cfg,ids,markers,X,y,C,groups,excluded=_validate(payload,config)
    n=len(ids);outer=_folds(n,groups,cfg['split_mode'],cfg['outer_folds'],cfg['seed'])
    predictions=[];fits=[];tuning=[];memberships=[];outer_results=[]
    choices=[(k,lam) for k in cfg['top_k_grid'] for lam in cfg['lambda_grid']]
    for oi,test in enumerate(outer):
        train=np.setdiff1d(np.arange(n),test);train_groups=[groups[i] for i in train] if groups is not None else None
        inner=_folds(len(train),train_groups,cfg['split_mode'],cfg['inner_folds'],cfg['seed']+1009*(oi+1))
        losses={choice:0. for choice in choices};inner_n=0;comparison_scale=_loss_scale(y[train])
        for ii,val_local in enumerate(inner):
            inner_local=np.setdiff1d(np.arange(len(train)),val_local);tr=train[inner_local];val=train[val_local]
            fit=fit_training_pipeline(X[tr],y[tr],C[tr],markers,[ids[j] for j in tr],cfg)
            label=f'outer_{oi+1}_inner_{ii+1}';receipt=fit['receipt'];receipt.update(fit_id=label,outer_fold=oi+1,inner_fold=ii+1,
                held_out_sample_ids=[ids[j] for j in val],selected_models=[])
            for k,lam in choices:
                _,pred,model=predict_training_pipeline(fit,X[val],C[val],k,lam);losses[k,lam]+=_scaled_sse(y[val]-pred,comparison_scale);receipt['selected_models'].append(model)
            inner_n+=len(val);fits.append(receipt)
            memberships.extend({'fit_id':label,'sample_id':ids[j],'group':groups[j] if groups is not None else None,'role':'train' if j in set(tr) else 'inner_validation'} for j in np.r_[tr,val])
        chosen=min(choices,key=lambda z:(losses[z]/inner_n,z[0],-z[1]))
        for k,lam in choices:
            loss_row=_loss_record(losses[k,lam],inner_n,comparison_scale)
            tuning.append({'outer_fold':oi+1,'requested_top_k':k,'ridge_lambda':lam,
                'inner_mse':loss_row['mse'],'scaled_inner_mse':loss_row['scaled_mse'],
                'loss_scale':comparison_scale,'squared_error_status':loss_row['squared_error_status'],'chosen':(k,lam)==chosen})
        fit=fit_training_pipeline(X[train],y[train],C[train],markers,[ids[j] for j in train],cfg)
        base,pred,model=predict_training_pipeline(fit,X[test],C[test],*chosen)
        label=f'outer_{oi+1}_refit';receipt=fit['receipt'];receipt.update(fit_id=label,outer_fold=oi+1,inner_fold=None,
            held_out_sample_ids=[ids[j] for j in test],selected_models=[model]);fits.append(receipt)
        memberships.extend({'fit_id':label,'sample_id':ids[j],'group':groups[j] if groups is not None else None,'role':'train' if j in set(train) else 'outer_test'} for j in np.r_[train,test])
        for j,b,prediction in zip(test,base,pred):predictions.append({'sample_id':ids[j],'group':groups[j] if groups is not None else None,'outer_fold':oi+1,
            'observed':float(y[j]),'baseline_prediction':float(b),'pipeline_prediction':float(prediction)})
        outer_results.append({'outer_fold':oi+1,'train_n':len(train),'test_n':len(test),'selected_model':model,
            'baseline':_metrics(y[test],base),'pipeline':_metrics(y[test],pred)})
    positions={s:i for i,s in enumerate(ids)};predictions.sort(key=lambda r:positions[r['sample_id']])
    obs=np.array([r['observed'] for r in predictions]);base=np.array([r['baseline_prediction'] for r in predictions]);pred=np.array([r['pipeline_prediction'] for r in predictions])
    result={'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete','config':cfg,'rows':predictions,'predictions':predictions,
        'metrics':{'baseline':_metrics(obs,base),'pipeline':_metrics(obs,pred)},'outer_folds':outer_results,'inner_tuning':tuning,
        'fold_membership':memberships,'training_fits':fits,'excluded_samples':excluded,
        'scope':{'outcome':'one quantitative phenotype; not a multivariate mash fit',
            'validated_pipeline':'training preprocessing/PCA/K/null covariance/all-marker scan/EB learning/selection/joint GLS ridge',
            'outer_test':'prediction only; no outer-fold outcomes enter fitting or hyperparameter selection',
            'association_inference':'training-fold scan coefficients and posteriors are selection ingredients; validation metrics do not validate their P values, intervals or causal meaning',
            'causal_modules':'BCF, g-formula and MR require estimand-specific causal validation and are not converted into phenotype prediction CV',
            'panel_declaration':'all supplied candidates are rescanned; completeness and absence of earlier phenotype filtering are user-declared, not inferable from numeric values',
            'covariates':'declared raw observations/external fixed transforms; provenance is retained, not automatically established',
            'split_interpretation':'material holdout can retain relatives across folds; group transfer is only the supplied grouping task'},
        'receipt':{'input_sha256':_digest(original),'config_sha256':_digest(cfg),'source_modified':False,
            'training_fit_count':len(fits),'every_material_predicted_once':len(predictions)==len(ids)==len(set(r['sample_id'] for r in predictions)),
            'external_K_or_PC_used':False,'outer_outcome_tuning':False,'original_marker_ids':markers,
            'input_panel_unselected_confirmed':True,'covariate_provenance':copy.deepcopy(payload.get('covariate_provenance',[]))},
        'provenance':copy.deepcopy(payload.get('provenance',{})),'references':REFERENCES,'formulas':FORMULAS,'files':[]}
    import multiobjective_loss
    result['outcome_unit'] = payload.get('outcome_unit', 'original phenotype unit')
    result['loss_evaluation'] = multiobjective_loss.from_validation(METHOD_ID, predictions, result['outcome_unit'], memberships)
    if outdir is not None:
        out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
        tables={'pipeline_predictions.tsv':predictions,'pipeline_inner_tuning.tsv':tuning,'pipeline_fold_membership.tsv':memberships,'excluded_samples.tsv':excluded}
        tables['pipeline_loss_objectives.tsv']=result['loss_evaluation']['rows']
        tables['pipeline_loss_groups.tsv']=result['loss_evaluation']['group_losses']
        for name,rows in tables.items():_write(out/name,rows)
        (out/'pipeline_replay.json').write_text(json.dumps({'payload':original,'config':config},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        result['files']=[*tables,'pipeline_replay.json','pipeline_validation.json']
        (out/'pipeline_validation.json').write_text(json.dumps(_clean(result),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    return _clean(result)


def _native_entry():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',required=True);parser.add_argument('--outdir',required=True)
    from numeric_json import loads as load_scientific_json
    args=parser.parse_args();request=load_scientific_json(Path(args.input).read_text(encoding='utf8'));request=request.get('request',request);r=analyze(request.get('payload',request),request.get('config') if 'payload' in request else None,args.outdir)
    print(json.dumps({'status':r['status'],'metrics':r['metrics']},ensure_ascii=False))

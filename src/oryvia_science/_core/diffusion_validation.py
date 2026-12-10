"""Held-out prediction on an independently supplied biological graph.

Heat-kernel interpolation evaluates whether graph locality helps predict withheld
measurements. It is distinct from generative diffusion, observed-signal denoising,
causal network discovery, or a source of new independent phenotype observations.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
from numbers import Real
from pathlib import Path
import numpy as np
from scipy import linalg
from scipy.sparse.csgraph import connected_components
from phenotype_validation import _numeric, _identifiers, _integer, _clean, _digest
from distribution_shift import _save

METHOD_ID='diffusion_validation'
SCHEMA='oryvia.diffusion_validation.v1'
PAYLOAD_KEYS={'node_ids','adjacency','signals','signal_names','validation_node_ids','graph_source','provenance','config'}
CONFIG_KEYS={'mode','tau','tau_grid','inner_folds','seed','independent_graph_confirmed','commensurate_scale_confirmed'}
LIMITS={'max_nodes':200,'max_signals':16,'max_tau_values':16,'max_solver_work':500000000}
REFERENCES=[
 {'id':'KondorLafferty2002','title':'Kondor and Lafferty (2002). Diffusion Kernels on Graphs and Other Discrete Input Spaces. ICML.', 'url':'https://people.cs.uchicago.edu/~risi/papers/diffusion.html', 'supports':'Positive-definite graph heat kernels from the Laplacian matrix exponential.'},
 {'id':'SmolaKondor2003','title':'Smola and Kondor (2003). Kernels and Regularization on Graphs. Learning Theory and Kernel Machines, pp. 144–158.', 'url':'https://doi.org/10.1007/978-3-540-45167-9_12', 'supports':'Graph kernels and minimum-norm kernel interpolation derived from regularization operators.'},
 {'id':'CoifmanLafon2006','title':'Coifman and Lafon (2006). Diffusion maps. Applied and Computational Harmonic Analysis 21:5–30.', 'url':'https://doi.org/10.1016/j.acha.2006.04.006', 'supports':'Background for diffusion geometry; this module uses a fixed graph heat kernel, not a learned diffusion-map embedding.'},
 {'id':'VarmaSimon2006','title':'Varma and Simon (2006). Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics 7:91.', 'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC1397873/', 'supports':'Keep final held-out values outside all hyperparameter selection.'},
 {'id':'AndrewsHemberg2018','title':'Andrews and Hemberg (2018; version 2, 2019). False signals induced by single-cell imputation. F1000Research 7:1740.', 'url':'https://pmc.ncbi.nlm.nih.gov/articles/PMC6415334/', 'supports':'Smoothing/imputation can introduce correlations; predictions do not replace measured values for association testing.'},
]
FORMULAS=[
 {'id':'diffusion.graph','latex':r'L=D-W,\quad\widetilde L=L/\lambda_{\max}(L),\quad K_\tau=\exp(-\tau\widetilde L)', 'meaning':'W is an externally supplied symmetric nonnegative graph with zero diagonal. The normalized spectral scale makes tau dimensionless; the empty graph has L=0.',
  'symbols':{'W':'n by n fixed symmetric adjacency matrix with nonnegative weights and zero diagonal',
   'D':'n by n diagonal matrix with D_ii=sum_j W_ij', 'L':'n by n combinatorial graph Laplacian',
   'lambda_max(L)':'largest Laplacian eigenvalue; when it is zero, tilde L is explicitly zero',
   'tilde L':'spectrally rescaled n by n graph Laplacian', 'tau':'nonnegative dimensionless graph-smoothing parameter',
   'K_tau':'n by n positive-definite graph heat kernel; exp denotes the matrix exponential'},
  'units':'W, D and L share the declared edge-weight unit; tilde L, tau and K_tau are dimensionless.',
  'assumptions':['Graph construction is independent of all signal values used in this analysis, including outer held-out signals.',
   'The fixed graph includes held-out nodes, so the evaluation is transductive and conditional on this graph.',
   'A graph Laplacian is an operator, not a Laplace transform. tau is not inferred elapsed physical time; no generative diffusion process or causal graph is fitted.'],
  'reference_urls':[REFERENCES[0]['url'],REFERENCES[1]['url'],REFERENCES[2]['url']]},
 {'id':'diffusion.predict','latex':r'\hat Y_H=\bar Y_T+K_{HT}K_{TT}^{-1}(Y_T-\bar Y_T)', 'meaning':'Minimum-norm heat-kernel interpolation after training-only centering. The graph can include held-out nodes, but no held-out signal enters fitting.',
  'symbols':{'T,H':'disjoint training and held-out node index sets', 'q':'number of commensurate signal columns',
   'Y_T':'|T| by q measured training signals', 'bar Y_T':'1 by q column means of Y_T, broadcast across the required rows',
   'K_HT':'|H| by |T| heat-kernel submatrix', 'K_TT':'|T| by |T| positive-definite training-kernel submatrix',
   'hat Y_H':'|H| by q predictions for held-out nodes'},
  'units':'Observed, mean-centered and predicted signal columns retain their original units. Kernel matrices are dimensionless.',
  'assumptions':['Only measured training signals determine the centering and interpolation coefficients; K_TT is solved by Cholesky, not explicitly inverted.',
   'The formula is training-centered minimum-norm kernel interpolation without an added ridge parameter.',
   'Disconnected held-out components lacking a training node receive the training-mean reference; their observations are not reconstructed by using hidden values.',
   'Predictions are validation outputs, not replacement observations or extra independent samples for GWAS.'],
  'reference_urls':[REFERENCES[0]['url'],REFERENCES[1]['url'],REFERENCES[4]['url']]},
 {'id':'diffusion.baseline','latex':r'K_0=I,\quad\hat Y_H^{(0)}=\bar Y_T', 'meaning':'Tau zero is the training-mean reference for prediction of distinct withheld nodes. It is not a perfect identity reconstruction of hidden measurements.',
  'symbols':{'K_0':'n by n identity heat kernel at tau=0', 'I':'identity matrix on graph nodes',
   'T,H':'disjoint training and held-out node sets, giving K_HT=0 when tau=0',
   'bar Y_T':'1 by q training-only column means, broadcast across |H| rows',
   'hat Y_H^(0)':'|H| by q mean-only held-out predictions'},
  'units':'K_0 is dimensionless; training means and baseline predictions retain original signal units.',
  'assumptions':['The validation nodes are excluded from the training-node set.',
   'Tau zero is included in each comparison grid as a prediction baseline. It is not an identity fit to unavailable held-out measurements.'],
  'reference_urls':[REFERENCES[0]['url'],REFERENCES[1]['url']]},
 {'id':'diffusion.select','latex':r'\hat\tau=\arg\min_{\tau\in\mathcal T}\frac{\sum_{f}\|Y_{V_f}-\hat Y_{V_f}^{(-f,\tau)}\|_F^2}{\sum_f|V_f|q}', 'meaning':'Only the outer training nodes enter inner validation. Each inner fit recomputes its own training mean. Equal losses prefer smaller tau; every grid includes zero.',
  'symbols':{'mathcal T':'declared finite candidate tau grid including zero; this selection formula applies in data_driven mode',
   'V_f':'inner held-out node subset of the outer training nodes for fold f',
   'hat Y_V_f^(-f,tau)':'|V_f| by q predictions fitted using only the remaining outer training nodes',
   'q':'number of signal columns pooled with equal squared-error weight',
   'hat tau':'candidate minimizing pooled inner held-out squared error; numerical ties prefer the smaller value',
   'norm_F':'Frobenius matrix norm; sum of squared entries before the square root'},
  'units':'tau is dimensionless. Inner loss has squared common signal units; a shared training-only numerical scale preserves the argmin.',
  'assumptions':['Outer held-out measurements never enter the candidate score, centering, numerical loss scale or parameter selection.',
   'All signal columns are confirmed commensurate for the pooled objective; no undisclosed per-signal tuning weights are added.',
   'The graph is fixed independently of measured signals. Inner losses select tau; they do not independently validate the selected interpolator.',
   'Default and manual modes use their declared tau rather than optimizing this expression.'],
  'reference_urls':[REFERENCES[3]['url'],REFERENCES[1]['url']]},
 {'id':'diffusion.loss','latex':r'\mathrm{RMSE}_H=\sqrt{\|Y_H-\hat Y_H\|_F^2/(|H|q)}', 'meaning':'The final error uses the prespecified held-out nodes once. Per-signal errors and the mean-only reference are retained. No independent-node confidence interval is asserted.',
  'symbols':{'Y_H':'|H| by q original observed outer held-out signals', 'hat Y_H':'|H| by q predictions from outer training signals and a fixed or inner-selected tau',
   '|H|':'number of prespecified outer held-out nodes', 'q':'number of commensurate signals', 'RMSE_H':'root mean squared prediction error over the |H|q held-out entries'},
  'units':'RMSE_H has the common signal measurement unit; per-signal RMSE retains each signal’s unit.',
  'assumptions':['Held-out nodes and the evaluation split are declared before fitting; the same held-out entries evaluate the heat-kernel and mean-only reference predictions.',
   'Graph-correlated nodes are not asserted to be independent replicates. This conditional prediction error has no independent-node confidence interval or causal interpretation.',
   'Repeatedly selecting methods on this holdout would require another independent evaluation of the selected procedure.'],
  'reference_urls':[REFERENCES[3]['url'],REFERENCES[4]['url']]},
]


def _tau(v,label):
    if isinstance(v,bool) or not isinstance(v,Real) or not math.isfinite(v) or not 0<=v<=16: raise ValueError(label+' must be finite in [0,16]')
    return float(v)


def _settings(config):
    if config is None: config={}
    if not isinstance(config,dict) or set(config)-CONFIG_KEYS: raise ValueError('Unknown diffusion validation settings')
    c={'mode':'default','inner_folds':3,'seed':20261023,'independent_graph_confirmed':False,'commensurate_scale_confirmed':False}
    c.update(copy.deepcopy(config))
    if c['mode'] not in ('default','manual','data_driven'): raise ValueError('mode must be default, manual or data_driven')
    for key in ('independent_graph_confirmed','commensurate_scale_confirmed'):
        if c[key] is not True: raise ValueError(key+' must be explicitly confirmed')
    c['seed']=_integer(c['seed'],'seed',0,2147483647); c['inner_folds']=_integer(c['inner_folds'],'inner_folds',2,5)
    if c['mode']=='manual':
        if 'tau' not in c: raise ValueError('Manual mode requires tau')
        if 'tau_grid' in c: raise ValueError('tau_grid belongs to data_driven mode')
        c['tau']=_tau(c['tau'],'tau'); c['tau_grid']=sorted(set([0.,c['tau']]))
    elif c['mode']=='data_driven':
        if 'tau' in c: raise ValueError('Data-driven mode selects tau from the training-only grid')
        grid=c.get('tau_grid',[0,.25,.5,1,2,4,8])
        if not isinstance(grid,list) or not 2<=len(grid)<=LIMITS['max_tau_values']: raise ValueError('tau_grid requires 2–16 candidates')
        c['tau_grid']=sorted(set([0.]+[_tau(v,'tau_grid') for v in grid]))
        if len(c['tau_grid'])<2 or len(c['tau_grid'])>LIMITS['max_tau_values']: raise ValueError('tau_grid must contain zero and at least one positive value, up to 16 values')
    else:
        if 'tau' in c or 'tau_grid' in c: raise ValueError('Default mode fixes tau=1; choose manual or data_driven to change it')
        c.update(tau=1.,tau_grid=[0.,1.])
    return c


def _validate(payload,config):
    if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS: raise ValueError('Unknown diffusion validation payload fields')
    if config is not None and 'config' in payload: raise ValueError('Supply config inside payload or separately, not both')
    c=_settings(payload.get('config') if config is None else config)
    ids=_identifiers(payload.get('node_ids'),'node_ids'); names=_identifiers(payload.get('signal_names'),'signal_names'); n,q=len(ids),len(names)
    if not 8<=n<=LIMITS['max_nodes'] or q>LIMITS['max_signals']: raise ValueError('Use 8–200 graph nodes and 1–16 numeric signals')
    W=_numeric(payload.get('adjacency'),'adjacency',(n,n),False); Y=_numeric(payload.get('signals'),'signals',(n,q),False)
    if np.any(W<0) or np.any(W>1e6) or not np.allclose(W,W.T,rtol=0,atol=1e-10) or np.any(np.diag(W)!=0): raise ValueError('adjacency must be symmetric, nonnegative, at most 1000000, with exactly zero diagonal')
    if np.max(np.abs(Y))>1e12: raise ValueError('Signal magnitude exceeds supported numeric scale')
    held=_identifiers(payload.get('validation_node_ids'),'validation_node_ids')
    if not 2<=len(held)<=n-6 or any(v not in ids for v in held): raise ValueError('Select at least two known held-out nodes and retain at least six training nodes')
    H=np.array([i for i,v in enumerate(ids) if v in set(held)]); T=np.array([i for i,v in enumerate(ids) if v not in set(held)])
    if c['inner_folds']>len(T)//2: raise ValueError('Inner folds must each retain at least two validation nodes')
    source=payload.get('graph_source')
    if not isinstance(source,str) or not source.strip() or len(source)>2000: raise ValueError('Describe the independently supplied graph source')
    if 'provenance' in payload and not isinstance(payload['provenance'],dict): raise ValueError('provenance must be an object')
    try: json.dumps(payload,allow_nan=False)
    except (TypeError,ValueError): raise ValueError('Inputs must contain finite JSON values') from None
    work=n**3*len(c['tau_grid'])*(c['inner_folds']+1 if c['mode']=='data_driven' else 1)
    if work>LIMITS['max_solver_work']: raise ValueError('Diffusion solver work exceeds the local budget; reduce nodes, candidate tau values or inner folds')
    return c,ids,names,(W+W.T)/2,Y,T,H,work


def validate_input(payload,config=None):
    c,ids,names,W,Y,T,H,work=_validate(payload,config)
    return {'status':'READY','method_id':METHOD_ID,'node_n':len(ids),'signal_n':len(names),'training_node_n':len(T),'heldout_node_n':len(H),'estimated_solver_work':work,'config':c}


def _heat(eigenvectors,eigenvalues,tau):
    if tau==0: return np.eye(len(eigenvalues))
    K=(eigenvectors*np.exp(-tau*eigenvalues))@eigenvectors.T
    return (K+K.T)/2


def _predict(K,Y,T,H):
    mean=_training_mean(Y[T])
    coefficients=linalg.cho_solve(linalg.cho_factor(K[np.ix_(T,T)],lower=True,check_finite=False),Y[T]-mean,check_finite=False)
    return mean+K[np.ix_(H,T)]@coefficients


def _training_mean(values):
    # A constant decimal signal must have exactly zero centered residual.
    return values[0]+np.mean(values-values[0],axis=0)


def _rms(values):
    """Euclidean RMS without squaring measurements in their physical units."""
    scale=float(np.max(np.abs(values)))
    return scale*float(np.sqrt(np.mean((values/scale)**2))) if scale else 0.


def _restore_squared_units(value,scale):
    """Return null if a nonzero squared quantity cannot be represented.

    Root-scale-first arithmetic avoids underflow before the final conversion.
    RMSE and dimensionless loss comparisons remain available in that case.
    """
    root=math.sqrt(abs(value))*scale
    squared=root*root
    return math.copysign(squared,value) if math.isfinite(squared) and (squared or value==0) else None


def analyze(payload,config=None,outdir=None):
    original=copy.deepcopy(payload); c,ids,names,W,Y,T,H,work=_validate(payload,config)
    L=np.diag(W.sum(axis=1))-W; scale=float(linalg.eigvalsh(L,subset_by_index=[len(ids)-1,len(ids)-1])[0])
    eigenvalues,U=linalg.eigh(L/scale if scale>0 else L); eigenvalues=np.maximum(eigenvalues,0)
    kernels={tau:_heat(U,eigenvalues,tau) for tau in c['tau_grid']}; cv_rows=[]; fold_rows=[]
    # This common scalar changes neither the pooled squared-error objective nor
    # relative signal weights. It is numerical conditioning, not tuning, and
    # uses no outer held-out measurements. Each inner fit still learns its mean.
    training_origin=Y[T[0]]
    loss_scale=float(np.max(np.abs(Y[T]-training_origin))) or 1.
    selection_signal=np.zeros_like(Y)
    selection_signal[T]=(Y[T]-training_origin)/loss_scale
    if c['mode']=='data_driven':
        rng=np.random.default_rng(c['seed']); folds=[np.sort(v) for v in np.array_split(rng.permutation(T),c['inner_folds'])]
        for i,V in enumerate(folds):
            inner=np.setdiff1d(T,V)
            fold_rows.append({'fold':i+1,'training_node_ids':[ids[j] for j in inner],'validation_node_ids':[ids[j] for j in V]})
        scores=[]
        for tau,K in kernels.items():
            total=0
            for i,V in enumerate(folds):
                inner=np.setdiff1d(T,V); pred=_predict(K,selection_signal,inner,V)
                loss=float(np.sum((selection_signal[V]-pred)**2)); total+=loss
                scaled_mse=loss/(len(V)*len(names))
                sse=_restore_squared_units(loss,loss_scale); mse=_restore_squared_units(scaled_mse,loss_scale)
                cv_rows.append({'tau':tau,'fold':i+1,'heldout_n':len(V),'squared_error_sum':sse,'mse':mse,
                    'scaled_mse':scaled_mse,'loss_scale':loss_scale,
                    'squared_error_status':'below_float_range' if sse is None or mse is None else 'complete'})
            scores.append((total/(len(T)*len(names)),tau))
        best=min(v for v,tau in scores)
        # Comparisons use a common training-only scale, retaining the original
        # argmin even when physical squared units underflow floating arithmetic.
        selected=min(tau for loss,tau in scores
                     if loss-best<=64*np.finfo(float).eps*max(abs(loss),abs(best)))
    else: selected=c['tau']
    selected_prediction=_predict(kernels[selected],Y,T,H); baseline=np.tile(_training_mean(Y[T]),(len(H),1))
    components,component=connected_components(W,directed=False); anchored={int(component[i]) for i in T}
    rows=[]; summary_rows=[]
    for j,name in enumerate(names):
        residual=Y[H,j]-selected_prediction[:,j]; base_error=Y[H,j]-baseline[:,j]
        rmse=_rms(residual); baseline_rmse=_rms(base_error)
        metric_scale=max(rmse,baseline_rmse)
        improvement=_restore_squared_units((baseline_rmse/metric_scale)**2-(rmse/metric_scale)**2,metric_scale) if metric_scale else 0.
        ratio=rmse/baseline_rmse if baseline_rmse else None
        reduction=1-ratio*ratio if ratio is not None else None
        summary_rows.append({'signal_id':name,'heldout_n':len(H),'selected_tau':selected,'rmse':rmse,'mae':float(np.mean(np.abs(residual))),
            'baseline_rmse':baseline_rmse,'mse_improvement_over_baseline':improvement,
            'squared_error_status':'below_float_range' if improvement is None else 'complete',
            'relative_mse_reduction':reduction if reduction is None or math.isfinite(reduction) else None})
        for i,node in enumerate(H):
            rows.append({'node_id':ids[node],'signal_id':name,'observed':float(Y[node,j]),'predicted':float(selected_prediction[i,j]),'baseline_predicted':float(baseline[i,j]),'residual':float(residual[i]),'component_has_training_node':int(component[node]) in anchored})
    result={'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete','config':c,'rows':summary_rows,
      'summary':{'node_n':len(ids),'signal_n':len(names),'training_node_n':len(T),'heldout_node_n':len(H),'selected_tau':selected,'mode':c['mode'],'connected_component_n':int(components),'unanchored_heldout_n':int(sum(int(component[i]) not in anchored for i in H)),
      'rmse':_rms(Y[H]-selected_prediction),'baseline_rmse':_rms(Y[H]-baseline)},
      'tables':{'heldout_predictions':rows,'signal_validation':summary_rows,'inner_validation_scores':cv_rows,'inner_fold_membership':fold_rows},
      'graph':{'source':payload['graph_source'],'adjacency_sha256':_digest(W.tolist()),'laplacian_largest_eigenvalue':scale,'scaled_eigenvalues':eigenvalues.tolist()},
      'scope':{'model':'Training-centered minimum-norm heat-kernel interpolation; no generative diffusion model is trained.',
      'graph':'The graph is externally supplied and must be independent of ALL signal values used here. Graph topology includes held-out nodes, making validation transductive.',
      'selection':'Inner validation uses only the outer training nodes. Shared selection minimizes pooled squared error across commensurate signals; final held-out values are not used.',
      'baseline':'Tau zero predicts the training mean for unseen nodes; original withheld values cannot be an identity reference.',
      'interpretation':'Held-out predictive error conditional on this fixed graph and split. Correlated nodes are not independent replicates; no confidence interval or causal conclusion is produced.',
      'data_use':'Predictions remain validation outputs and are never inserted into GWAS or counted as observed phenotypes.'},
      'provenance':copy.deepcopy(payload.get('provenance',{})),
      'receipt':{'input_sha256':_digest(original),'config_sha256':_digest(c),'training_node_ids':[ids[i] for i in T],'heldout_node_ids':[ids[i] for i in H],'source_modified':False,'estimated_solver_work':work,'all_heldout_values_excluded_from_selection':True},
      'formulas':FORMULAS,'references':REFERENCES,'files':[]}
    if outdir is not None: _save(result,original,config,outdir,METHOD_ID)
    return _clean(result)


def example():
    from platform_runtime import registered_example
    return json.loads((registered_example(METHOD_ID)).read_text(encoding='utf8'))['request']


def _native_entry():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--input',required=True); parser.add_argument('--outdir',required=True); args=parser.parse_args()
    from numeric_json import loads as load_scientific_json
    doc=load_scientific_json(Path(args.input).read_text(encoding='utf8')); request=doc.get('request',doc)
    result=analyze(request.get('payload',request),request.get('config') if 'payload' in request else None,args.outdir)
    print(json.dumps({'status':result['status'],'summary':result['summary']},ensure_ascii=False,allow_nan=False))

"""Aligned prediction loss vectors, Pareto comparisons and empirical loss transforms.

This evaluates supplied predictions; it does not refit, retune or certify them.
"""
from __future__ import annotations
import copy, json, math, re
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from gxe_mixed import _write
import paired_target_loss

METHOD_ID='multiobjective_loss'
SCHEMA='oryvia.multiobjective_loss.v1'
PAYLOAD_KEYS={'rows','candidate_ids','evaluation_stage','outcome_unit','provenance'}
CONFIG_KEYS={'reference_prediction','tilts','tilt_source','aggregation','limits','constraint_source','weights','metric_scales','scale_source','weight_source','retain_unit_losses','paired_comparison'}
STAGES={'outer_oof','heldout_test','training_cv','in_sample','simulation'}
METRICS=('mae','rmse','worst_group_mae')
REFERENCES=[
 {'id':'Boyd2004','title':'Convex Optimization, section 4.7: Vector optimization','url':'https://stanford.edu/~boyd/cvxbook/','supports':'Pareto dominance and explicit scalarization; finite candidates need not form a convex attainable set.'},
 {'id':'Li2023Tilted','title':'On Tilted Losses in Machine Learning: Theory and Applications','url':'https://jmlr.org/papers/v24/21-1095.html','supports':'Exponential tilting changes the emphasis on high or low losses; this module evaluates fixed predictions rather than implementing TERM training.'}]
FORMULAS=[
 {'id':'evaluation.weights','latex':r'w_i=1/n\ \text{(material)},\qquad w_i=1/(G n_{g(i)})\ \text{(equal group)},\quad\sum_iw_i=1',
  'meaning':'Weights specify the empirical target population, using either equal admitted materials or equal declared groups. This choice changes evaluation weights without refitting predictions.',
  'symbols':{'i,n':'evaluation material index and common planned material count','G':'number of nonempty declared groups','g(i),n_g':'group containing i and the number of admitted materials in that group','w_i':'positive empirical mass of row i'},
  'units':'Weights are dimensionless; n, G and n_g are counts.',
  'assumptions':['all candidates use the same declared rows','equal-group mode requires a group for every material; group membership is not an independence assertion'], 'reference_urls':[REFERENCES[0]['url']]},
 {'id':'evaluation.objectives','latex':r'\ell_i(a)=|y_i-\widehat y_i(a)|,\quad R_1(a)=\sum_iw_i\ell_i(a),\quad R_2(a)=\sqrt{\sum_iw_i\ell_i(a)^2},\quad R_3(a)=\max_g n_g^{-1}\sum_{i:g(i)=g}\ell_i(a)',
  'meaning':'The three minimization objectives are weighted MAE, weighted RMSE and worst observed-group MAE. A candidate with missing predictions is retained as incomplete rather than ranked on a reduced denominator.',
  'symbols':{'a':'fixed supplied prediction candidate','y_i,y_hat_i(a)':'observed and predicted phenotype on the same material i','ell_i(a)':'absolute prediction error','w_i':'empirical row mass defined in evaluation.weights','g,n_g':'observed group and its admitted material count','R_1,R_2,R_3':'MAE, RMSE and maximum observed-group MAE'},
  'units':'All three objectives and absolute errors retain the original phenotype unit.',
  'assumptions':['same outcome, units and evaluation stage across candidates','R_3 is unavailable without groups and does not bound risk in an unobserved population','no interval or causal evidence is inferred from a point prediction loss'], 'reference_urls':[REFERENCES[0]['url'],REFERENCES[1]['url']]},
 {'id':'evaluation.pareto','latex':r'a\prec b\iff R_j(a)\le R_j(b)\ \forall j,\quad R_k(a)<R_k(b)\text{ for some }k',
  'meaning':'Compare complete candidates on the same declared evaluation rows. Every objective is minimized; ties are nondominated.',
  'symbols':{'R_j':'MAE, RMSE or worst observed-group MAE','a,b':'supplied prediction candidates'},'units':'Each displayed objective retains original phenotype units.',
  'assumptions':['same outcome, rows, units and evaluation stage','no unmeasured objective or causal interpretation'], 'reference_urls':[REFERENCES[0]['url']]},
 {'id':'evaluation.tilt','latex':r'R_t=\frac{1}{t}\log\sum_i w_i e^{t\ell_i},\quad R_0=\sum_i w_i\ell_i,\quad\ell_i=|y_i-\widehat y_i|',
  'meaning':'Positive tilt emphasizes high losses; negative tilt emphasizes low losses. A post-evaluation curve never changes the fitted predictor.',
  'symbols':{'w_i':'declared material or equal-group empirical weights, summing to one','t':'user-declared inverse phenotype-unit tilt','ell_i':'absolute prediction error'},
  'units':'R_t has phenotype units; t has inverse phenotype units.', 'assumptions':['finite nonnegative losses','t fixed by user for a sensitivity curve; no test-set tuning claim'], 'reference_urls':[REFERENCES[1]['url']]},
 {'id':'evaluation.laplace','latex':r'\widehat{\mathcal L}_{\ell}(s)=\sum_iw_i e^{-s\ell_i},\ s\ge0,\quad\widehat{\mathcal L}_{\ell}(0)=1,\qquad R_{-s}=-s^{-1}\log\widehat{\mathcal L}_{\ell}(s)\ (s>0)',
  'meaning':'Laplace transform of the empirical loss distribution. Larger transform at a chosen s favors low losses and is not a tail-risk guarantee or a probability that a model is correct.',
  'symbols':{'s':'nonnegative inverse phenotype-unit transform argument','ell':'empirical absolute loss'},'units':'Transform dimensionless; s inverse phenotype units.',
  'assumptions':['empirical distribution, no automatic extrapolation to future populations','a finite grid does not establish stochastic or Laplace-transform order'], 'reference_urls':[REFERENCES[1]['url']]},
 {'id':'evaluation.fold_partition','latex':r'p_f=\sum_{i\in f}w_i,\quad u_{if}=w_i/p_f,\quad {\rm MAE}=\sum_f p_f{\rm MAE}_f,\quad {\rm RMSE}^2=\sum_f p_f{\rm RMSE}_f^2,\quad {\cal L}(s)=\sum_f p_f{\cal L}_f(s)',
  'meaning':'Condition the original empirical measure on each supplied outer test fold. Pool the Laplace transforms before taking their logarithm. Fold summaries describe heterogeneity among the held-out predictions.',
  'symbols':{'f':'original outer test fold','p_f':'fold mass under the declared material or group weighting','u_if':'conditional empirical weight of evaluation row i in fold f','s':'inverse phenotype-unit tilt magnitude'},
  'units':'MAE and RMSE have phenotype units; masses and transforms are dimensionless.',
  'assumptions':['each sample occurs once with its original fold assignment','overlapping outer training sets do not give independent evaluation replicates; no standard error is inferred across folds'], 'reference_urls':[REFERENCES[1]['url']]},
 {'id':'evaluation.scalarization','latex':r'S(a)=\sum_j\bar v_j R_j(a)/d_j,\quad\bar v_j=v_j/\sum_kv_k,\ d_j>0',
  'meaning':'Optional explicit utility weights and externally specified positive scales. Default output is the loss vector, without a fabricated total score.',
  'symbols':{'v_j':'nonnegative user-specified objective weights','d_j':'positive user-specified objective scales'},'units':'S dimensionless; d_j matches the corresponding objective unit.',
  'assumptions':['weights and scales have recorded sources','ranking on outer/test outcomes is exploratory, not an untouched evaluation of a newly chosen model'], 'reference_urls':[REFERENCES[0]['url']]}]

FORMULAS.extend([paired_target_loss.FORMULA, paired_target_loss.SELECTION_FORMULA])
REFERENCES.extend([paired_target_loss.REFERENCE, paired_target_loss.SELECTION_REFERENCE])

REFERENCES.append({'id':'Taylor2001','title':'Summarizing multiple aspects of model performance in a single diagram',
                   'url':'https://doi.org/10.1029/2000JD900719',
                   'supports':'Decomposition of squared error into mean offset and centered squared error.'})
FORMULAS.append({'id':'evaluation.group_rmse_decomposition',
                 'latex':r'\mathrm{RMSE}_g^2=\bar e_g^2+n_g^{-1}\sum_{i\in g}(e_i-\bar e_g)^2,\quad e_i=y_i-\hat y_i',
                 'meaning':'Positive mean error indicates underprediction. Centered error measures remaining within-group discrepancy.',
                 'symbols':{'g,n_g':'declared group and observed row count','e_i':'observation minus frozen prediction','e_bar_g':'group mean error'},
                 'units':'RMSE, mean error and centered RMSE have the original outcome unit.',
                 'assumptions':['Describes a scored group; the observed offset is unavailable for preseason correction.',
                                'One row cannot assess within-group variation. Repeated plants do not imply independent sites.'],
                 'reference_urls':['https://doi.org/10.1029/2000JD900719']})

def _finite(x,name):
    if isinstance(x,(bool,np.bool_)) or not isinstance(x,(int,float,np.integer,np.floating)) or not math.isfinite(float(x)):
        raise ValueError(name+' must be a finite number')
    return float(x)

def parameters(config=None):
    c=copy.deepcopy({} if config is None else config)
    if not isinstance(c,dict) or set(c)-CONFIG_KEYS:raise ValueError('Unknown multiobjective loss settings')
    c.setdefault('tilts',[0.]);c.setdefault('aggregation','material');c.setdefault('retain_unit_losses',False)
    if not isinstance(c['retain_unit_losses'],bool):raise ValueError('retain_unit_losses must be Boolean')
    if c['aggregation'] not in {'material','equal_group'}:raise ValueError('aggregation must be material or equal_group')
    if not isinstance(c['tilts'],list) or not 1<=len(c['tilts'])<=41:raise ValueError('Provide 1 to 41 explicit tilt values')
    c['tilts']=[_finite(v,'tilt') for v in c['tilts']]
    if len(set(c['tilts']))!=len(c['tilts']):raise ValueError('Tilt values must be unique')
    text=lambda k:isinstance(c.get(k),str) and bool(c[k].strip())
    if any(c['tilts']) and not text('tilt_source'):raise ValueError('Nonzero tilts need their units and rationale in tilt_source')
    for key in ('limits','weights','metric_scales'):
        value=c.setdefault(key,{})
        if not isinstance(value,dict) or set(value)-set(METRICS):raise ValueError('Unknown objective in '+key)
        c[key]={k:_finite(v,key+'.'+k) for k,v in value.items()}
        if any(v<0 or (key=='metric_scales' and v==0) for v in c[key].values()):raise ValueError('Invalid '+key)
    if c['limits'] and not text('constraint_source'):raise ValueError('Objective constraints need constraint_source')
    if c['weights']:
        if max(c['weights'].values(),default=0)<=0:raise ValueError('At least one objective weight must be positive')
        if set(c['weights'])!=set(c['metric_scales']):raise ValueError('Supply a positive scale for every weighted objective')
        if not all(text(k) for k in ('weight_source','scale_source')):raise ValueError('Weights and scales require their sources')
    elif c['metric_scales']:raise ValueError('Scales without a declared scalarization are unused')
    return c

def _mean(a,w):
    scale=float(np.max(a,initial=0.))
    if float(np.min(a))==scale:return scale
    fraction=min(1.,max(0.,float(np.dot(w,a/scale)))) if scale else 0.
    result=float(scale*fraction) if scale else 0.
    if result==0 and scale>0:raise ValueError('Mean loss is below representable positive arithmetic')
    return result

def tilted_loss(loss,weights,t):
    """Stable finite empirical entropic risk; avoids forming exp(t*loss)."""
    a=np.asarray(loss,float);w=np.asarray(weights,float)
    if a.ndim!=1 or w.shape!=a.shape or not len(a) or not np.isfinite(a).all() or np.any(a<0) or not np.isfinite(w).all() or np.any(w<=0):raise ValueError('Invalid loss distribution')
    w=w/np.max(w);w=w/w.sum();t=_finite(t,'tilt');mean=_mean(a,w)
    if np.any(w==0):raise ValueError('Empirical weight dynamic range is not representable; no tilted score is returned')
    # When |t| times the support width is at rounding precision, the
    # entropic tilt changes the (nonnegative) mean by at most O(eps)*mean.
    # Dividing rounded subnormal expm1 terms by t can instead invent a
    # large correction with the wrong sign.
    width = float(a.max()) - float(a.min())
    if t==0 or abs(t)*width <= np.finfo(float).eps/2:return mean
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        u=t*(a-mean)
        if np.max(np.abs(u))<1e-3:
            return float(mean+math.log1p(float(np.dot(w,np.expm1(u))))/t)
        anchor=float(np.max(a) if t>0 else np.min(a))
        terms=np.log(w)+t*(a-anchor)
        result=anchor+float(logsumexp(terms))/t
    if not math.isfinite(result):raise ValueError('Tilted loss exceeds finite arithmetic')
    return float(min(float(np.max(a)),max(float(np.min(a)),result)))

def _rmse(loss, weights):
    scale = float(np.max(loss))
    if scale == 0:
        return 0.
    return scale * math.sqrt(min(1., float(np.dot(weights, (loss / scale) ** 2))))


def _group_errors(observed, predicted):
    """Signed trial shift and within-trial error, both in phenotype units."""
    residual = observed - predicted
    if len(residual) == 1:
        value = float(residual[0])
        return dict(mean_error=value, rmse=abs(value), centered_rmse=None)
    scale = float(np.max(np.abs(residual)))
    if not scale:
        return dict(mean_error=0., rmse=0., centered_rmse=0.)
    scaled = residual / scale
    try:
        bias = math.fsum(value for y, f in zip(observed, predicted) for value in (y, -f)) / len(scaled)
    except OverflowError:
        # Opposite field offsets may cancel after a very large partial sum.
        from fractions import Fraction
        total = sum((Fraction.from_float(float(y)) - Fraction.from_float(float(f))
                     for y, f in zip(observed, predicted)), Fraction())
        bias = float(total / len(residual))
    rmse = math.sqrt(float(np.mean(scaled * scaled))) * scale

    # A large common offset can round distinct y - f values to the same float.
    # Subtract a shared origin in one compensated sum to retain small differences.
    origin = float(residual[0])
    if np.all(residual >= 0) or np.all(residual <= 0):
        deviations = np.fromiter((math.fsum((float(y), -float(f), -origin))
                                  for y, f in zip(observed, predicted)), dtype=float, count=len(residual))
    else:
        deviations = residual
    spread = float(np.max(np.abs(deviations)))
    if not spread:
        centered = 0.
    else:
        normalized = deviations / spread
        normalized -= math.fsum(normalized) / len(normalized)
        centered = math.sqrt(min(1., float(np.mean(normalized * normalized)))) * spread
    return dict(mean_error=bias, rmse=rmse, centered_rmse=centered)


def _curve(loss, weights, tilt):
    risk = tilted_loss(loss, weights, tilt)
    phi = log_phi = numeric_status = None
    if tilt <= 0:
        with np.errstate(over='ignore', under='ignore'):
            exponents = tilt * loss
            if float(np.min(exponents)) > -0.5:
                # exp(x) rounds to 1 near zero; retain the deviation on the log scale.
                log_phi = math.log1p(float(np.dot(weights, np.expm1(exponents))))
            else:
                log_phi = min(0., float(logsumexp(np.log(weights) + exponents)))
        phi = math.exp(log_phi)
        numeric_status = 'finite' if phi > 0 else 'underflow'
        if not math.isfinite(log_phi):
            log_phi = None
    return {'tilt':tilt, 'tilted_absolute_loss':risk, 'laplace_s':-tilt if tilt<=0 else None,
            'laplace_transform':phi, 'log_laplace_transform':log_phi, 'laplace_numeric_status':numeric_status}


def validate_input(payload,config=None):
    if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS:raise ValueError('Unknown evaluation payload fields')
    rows=payload.get('rows');candidate_ids=payload.get('candidate_ids')
    evaluation_stage=payload.get('evaluation_stage');outcome_unit=payload.get('outcome_unit')
    cfg=parameters(config)
    if evaluation_stage not in STAGES:raise ValueError('Unknown evaluation stage')
    if not isinstance(outcome_unit,str) or not outcome_unit.strip():raise ValueError('Declare outcome_unit')
    if not isinstance(candidate_ids,list) or not 1<=len(candidate_ids)<=128 or any(not isinstance(k,str) or not k.strip() for k in candidate_ids) or len(set(candidate_ids))!=len(candidate_ids):raise ValueError('Supply unique candidate IDs')
    if 'reference_prediction' in cfg and (not isinstance(cfg['reference_prediction'],str) or cfg['reference_prediction'] not in candidate_ids):
        raise ValueError('reference_prediction must name a declared candidate')
    if not isinstance(rows,list) or not 1<=len(rows)<=100000:raise ValueError('Supply 1 to 100000 aligned evaluation rows')
    if len(rows)*len(candidate_ids)>2000000:raise ValueError('Evaluation exceeds the explicit 2,000,000 prediction-cell memory budget')
    seen=set();groups=[];ys=[]
    for r in rows:
        if not isinstance(r,dict) or not isinstance(r.get('sample_id'),str) or not r['sample_id'] or r['sample_id'] in seen:raise ValueError('Evaluation sample IDs must be nonempty and unique')
        seen.add(r['sample_id']);ys.append(_finite(r.get('observed'),'observed'));groups.append(r.get('group'))
        if not isinstance(r.get('predictions'),dict) or set(r['predictions'])-set(candidate_ids):raise ValueError('Prediction keys must belong to declared candidates')
    has_groups=any(g is not None for g in groups)
    if has_groups and any(not isinstance(g,str) or not g.strip() for g in groups):raise ValueError('Declare every group or omit groups entirely')
    if cfg['aggregation']=='equal_group' and not has_groups:raise ValueError('equal_group requires group labels')
    group_indices = {}
    if has_groups:
        for index, label in enumerate(groups):
            group_indices.setdefault(label, []).append(index)
    labels = sorted(group_indices)
    counts=Counter(groups)
    w=np.full(len(rows),1./len(rows))
    if cfg['aggregation']=='equal_group':w=np.array([1./(len(labels)*counts[g]) for g in groups])
    w/=w.sum()
    for r in rows:
        for value in r['predictions'].values():
            if value is not None:_finite(value,'prediction')
    if 'paired_comparison' in cfg:
        paired_target_loss.validate(cfg['paired_comparison'],rows,candidate_ids,evaluation_stage)
    partitions = {}
    if any('outer_fold' in row for row in rows):
        if evaluation_stage != 'outer_oof':
            raise ValueError('outer_fold identifies the original outer_oof evaluation partition')
        for index, row in enumerate(rows):
            fold = row.get('outer_fold')
            if type(fold) not in (int,float) or not 1 <= fold <= 2**53-1 or int(fold) != fold:
                raise ValueError('Supply an original positive safe-integer outer_fold for every evaluation row')
            partitions.setdefault(int(fold), []).append(index)
        if len(partitions) * len(candidate_ids) * len(cfg['tilts']) > 2000000:
            raise ValueError('Fold-by-candidate-by-tilt output exceeds the 2,000,000 cell budget')
    folds = []
    for label, indices in sorted(partitions.items()):
        indices = np.asarray(indices, dtype=np.intp)
        mass = float(np.sum(w[indices]))
        folds.append((label, indices, mass, w[indices] / mass))
    return {'config':cfg,'groups':groups,'labels':labels,'group_indices':{g:np.asarray(ix,dtype=np.intp) for g,ix in group_indices.items()},'outcome':np.asarray(ys),'weights':w,'folds':folds}

def _wide_range_gain(outcomes, base, alt, weights):
    from fractions import Fraction
    def exact(v):
        return Fraction.from_float(float(v))
    def exported(v):
        try: x = float(v)
        except OverflowError: return None
        return x if x or not v else None
    mass = base_loss = gain = mean_base = mean_candidate = Fraction(0)
    for y, b, c, weight in zip(outcomes,base,alt,weights):
        w = exact(weight)
        ref, diff = exact(y)-exact(b), exact(c)-exact(b)
        mass += w
        base_loss += w*ref*ref
        gain += w*diff*(2*ref-diff)
        mean_base += w*ref
        mean_candidate += w*(ref-diff)
    mean_base /= mass
    mean_candidate /= mass
    bias = (mean_base-mean_candidate)*(mean_base+mean_candidate)
    return dict(status='complete', skill_mse=exported(gain/base_loss) if base_loss else None,
                mse_gain=exported(gain/mass),bias_squared_gain=exported(bias),
                centered_mse_gain=exported(gain/mass-bias),reference_mean_error=exported(mean_base),
                candidate_mean_error=exported(mean_candidate))


def _baseline_gains(rows, candidate_ids, weights, reference, outcomes):
    """Compare on identical rows. Normalize residuals before differencing squares."""
    computed = []
    for candidate in candidate_ids:
        result = {'reference':reference,'candidate_id':candidate,'n':len(rows)}
        available = all(r['predictions'].get(k) is not None for r in rows for k in (reference,candidate))
        if not available:
            computed.append({**result,'status':'incomplete','skill_mse':None})
            continue
        with np.errstate(over='ignore',invalid='ignore'):
            base_values = np.array([float(r['predictions'][reference]) for r in rows])
            alt_values = np.array([float(r['predictions'][candidate]) for r in rows])
            ref = outcomes-base_values
            alt = outcomes-alt_values
        if any(np.any((np.abs(v)>1e100) | ((v!=0) & (np.abs(v)<1e-100))) for v in (base_values,alt_values,outcomes)):
            computed.append({**result,**_wide_range_gain(outcomes,base_values,alt_values,weights)})
            continue
        scale = max(float(np.max(np.abs(ref))), float(np.max(np.abs(alt))))
        if not math.isfinite(scale):
            computed.append({**result,'status':'unrepresentable_residual','skill_mse':None})
            continue
        factor = scale or 1.
        a,b = ref/factor,alt/factor
        loss = float(np.dot(weights,a*a))
        with np.errstate(over='ignore'):
            raw_delta = alt_values-base_values
        difference = a-b
        finite = np.isfinite(raw_delta)
        difference[finite] = raw_delta[finite]/factor
        gain = math.fsum(float(v) for v in weights*difference*(a+b))
        avg_a,avg_b = float(np.dot(weights,a)),float(np.dot(weights,b))
        mean_difference = math.fsum(float(v) for v in weights*difference)
        bias_gain = mean_difference*(avg_a+avg_b)
        # Center after removing a common origin; preserve small prediction differences
        # when the phenotype and both residuals share a very large offset.
        with np.errstate(over='ignore', invalid='ignore'):
            shifted_ref = ((outcomes-outcomes[0])-(base_values-base_values[0]))/factor
        centered_ref = shifted_ref - np.dot(weights,shifted_ref) if np.isfinite(shifted_ref).all() and np.max(np.abs(shifted_ref))<=4 else a-avg_a
        centered_diff = difference-mean_difference
        centered_gain = math.fsum(float(v) for v in weights*centered_diff*(2*centered_ref-centered_diff))
        def squared_units(x):
            value = (x*factor)*factor
            return value if math.isfinite(value) and (value or x == 0.) else None
        ratio = gain/loss if loss else None
        computed.append({**result,'status':'complete','skill_mse':ratio if ratio is not None and math.isfinite(ratio) else None,
                         'mse_gain':squared_units(gain),'bias_squared_gain':squared_units(bias_gain),
                         'centered_mse_gain':squared_units(centered_gain),
                         'reference_mean_error':avg_a*factor,'candidate_mean_error':avg_b*factor})
    return computed

def evaluate(rows,candidate_ids,config=None,evaluation_stage='outer_oof',outcome_unit='original phenotype unit'):
    prepared=validate_input({'rows':rows,'candidate_ids':candidate_ids,'evaluation_stage':evaluation_stage,'outcome_unit':outcome_unit},config)
    cfg=prepared['config'];groups=prepared['groups'];labels=prepared['labels'];w=prepared['weights'];ys=prepared['outcome']
    has_groups=bool(labels)
    y=np.asarray(ys);metrics=[];curves=[];group_rows=[];loss_rows=[]
    fold_metrics, fold_curves = [], []
    for candidate in candidate_ids:
        values=[r['predictions'].get(candidate) for r in rows];valid=[v is not None for v in values]
        row={'candidate_id':candidate,'requested_n':len(rows),'available_n':sum(valid),'status':'incomplete','mae':None,'rmse':None,'worst_group_mae':None,'pareto':None,'feasible':None,'weighted_score':None}
        # Missing candidates are retained. They cannot obtain a better score by
        # silently dropping difficult observations.
        if not all(valid):metrics.append(row);continue
        p=np.array([_finite(v,'prediction') for v in values])
        with np.errstate(over='ignore',invalid='ignore'):a=np.abs(y-p)
        if not np.isfinite(a).all():row['status']='unrepresentable_residual';metrics.append(row);continue
        row.update(status='complete',mae=_mean(a,w),rmse=_rmse(a,w))
        local=[]
        for g in labels:
            ix=prepared['group_indices'][g]
            n=len(ix)
            v=float(a[ix[0]]) if n==1 else _mean(a[ix],np.full(n,1./n))
            local.append(v)
            group_rows.append({'candidate_id':candidate,'group':g,'n':n,'mae':v,
                               **_group_errors(y[ix], p[ix])})
        if local:row['worst_group_mae']=max(local)
        row['feasible']=all(row[k] is not None and row[k]<=v for k,v in cfg['limits'].items())
        if cfg['weights']:
            if any(v>0 and row[k] is None for k,v in cfg['weights'].items()):raise ValueError('A weighted objective is unavailable for this evaluation')
            positive={k:v for k,v in cfg['weights'].items() if v>0}
            normalizer=float(logsumexp([math.log(v) for v in positive.values()]))
            terms=[math.log(v)-normalizer+math.log(row[k])-math.log(cfg['metric_scales'][k]) for k,v in positive.items() if row[k]>0]
            logscore=float(logsumexp(terms)) if terms else None
            row['weighted_score_log']=logscore
            if logscore is None:row.update(weighted_score=0.,weighted_score_status='finite')
            elif logscore>math.log(np.finfo(float).max):row.update(weighted_score=None,weighted_score_status='overflow_log_retained')
            else:
                score=math.exp(logscore);row.update(weighted_score=score if score else None,weighted_score_status='finite' if score else 'underflow_log_retained')
        for tilt in cfg['tilts']:
            curves.append({'candidate_id':candidate, **_curve(a,w,tilt)})
        for label, indices, mass, conditional_weights in prepared['folds']:
            key = {'candidate_id':candidate, 'outer_fold':label, 'n':len(indices), 'empirical_mass':mass}
            losses = a[indices]
            fold_metrics.append({**key, 'mae':_mean(losses, conditional_weights), 'rmse':_rmse(losses, conditional_weights)})
            for tilt in cfg['tilts']:
                fold_curves.append({**key, **_curve(losses, conditional_weights, tilt)})
        if cfg['retain_unit_losses']:
            for r,v,weight in zip(rows,a,w):loss_rows.append({'candidate_id':candidate,'sample_id':r['sample_id'],'group':r.get('group'),**({'outer_fold':r['outer_fold']} if 'outer_fold' in r else {}),'absolute_loss':float(v),'empirical_weight':float(weight)})
        metrics.append(row)
    objectives=['mae','rmse']+(['worst_group_mae'] if has_groups else [])
    complete=[r for r in metrics if r['status']=='complete']
    for row in complete:
        row['pareto']=not any(all(other[k]<=row[k] for k in objectives) and any(other[k]<row[k] for k in objectives) for other in complete if other is not row)
    paired = paired_target_loss.evaluate(cfg['paired_comparison'],rows) if 'paired_comparison' in cfg else None
    return {**({'paired_comparison':paired,'paired_target_risk':[{k:v for k,v in paired.items() if k not in ('strata','selection')}]} if paired else {}),'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete' if len(complete)==len(candidate_ids) else 'partial','config':cfg,'rows':metrics,'metrics':metrics,'risk_curves':curves,'group_losses':group_rows,'unit_losses':loss_rows,'fold_metrics':fold_metrics,'fold_risk_curves':fold_curves,
      'evaluation_stage':evaluation_stage,'outcome_unit':outcome_unit,'objectives':objectives,
      **({'baseline_gains':_baseline_gains(rows,candidate_ids,w,cfg['reference_prediction'],ys)} if 'reference_prediction' in cfg else {}),
      'scope':{'target':'performance of supplied fixed predictions on aligned evaluation units','selection':'descriptive post-evaluation comparison; selecting a winner here requires new independent evaluation','fitting_performed':False,'probability_interpretation':'empirical loss weights and transforms, not posterior model probabilities or causal evidence','uncertainty':'no independence or confidence interval inferred from overlapping CV folds'},
      'formulas':copy.deepcopy(FORMULAS),'references':copy.deepcopy(REFERENCES)}

def _source_partition(rows, memberships):
    if memberships is None:
        return {}, 'supplied_labels_only' if any('outer_fold' in r for r in rows) else 'not_recorded'
    if not isinstance(memberships, list) or any(not isinstance(record,dict) for record in memberships):
        raise ValueError('Invalid source fold membership records')
    expected = {row['sample_id'] for row in rows}
    held_out = {}
    for member in memberships:
        if member.get('role') != 'outer_test':
            continue
        fit = re.fullmatch(r'outer_([1-9][0-9]*)_refit', str(member.get('fit_id','')))
        sample = member.get('sample_id')
        if not fit or sample not in expected or sample in held_out:
            raise ValueError('Invalid or duplicate outer-test membership in source fit')
        held_out[sample] = int(fit.group(1))
    if expected != set(held_out):
        raise ValueError('Source outer-test membership does not cover the evaluated materials')
    for row in rows:
        if 'outer_fold' in row and (type(row['outer_fold']) not in (int,float) or row['outer_fold'] != held_out[row['sample_id']]):
            raise ValueError('Prediction fold disagrees with its source outer-test membership')
    for member in memberships:
        fold = held_out.get(member.get('sample_id'))
        if fold is not None and member.get('role') in ('train','inner_validation') and str(member.get('fit_id','')).startswith(f'outer_{fold}_'):
            raise ValueError('Outer-test sample appears in training or inner validation of its own outer fold')
    return held_out, 'checked_against_source_memberships'


def from_validation(method,rows,unit='original phenotype unit',memberships=None):
    """Reuse the owner's completed predictions, never refit on outer outcomes."""
    converted=[]
    if method=='nested_stacking':
        candidates=list(dict.fromkeys(key for row in rows for key in row['candidate_predictions']))
        combined='ORYVIA_stacked';suffix=2
        while combined in candidates:combined='ORYVIA_stacked_'+str(suffix);suffix+=1
        ids=candidates+[combined]
        for r in rows:converted.append({'sample_id':r['sample_id'],'observed':r['observed'],'group':r.get('group'),'predictions':{**r['candidate_predictions'],combined:r['stacked_prediction']}})
    elif method=='pipeline_validation':
        ids=['baseline','pipeline']
        for r in rows:converted.append({'sample_id':r['sample_id'],'observed':r['observed'],'group':r.get('group'),'predictions':{'baseline':r['baseline_prediction'],'pipeline':r['pipeline_prediction']}})
    else:raise ValueError('Unsupported validation source')
    checked, status = _source_partition(rows, memberships)
    for record, converted_row in zip(rows, converted):
        if checked:
            converted_row['outer_fold'] = checked[record['sample_id']]
        elif 'outer_fold' in record:
            converted_row['outer_fold'] = record['outer_fold']
    result = evaluate(converted,ids,evaluation_stage='outer_oof',outcome_unit=unit)
    result['source_partition_status'] = status
    return result

def analyze(payload,config=None,outdir=None):
    if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS:raise ValueError('Unknown evaluation payload fields')
    result=evaluate(payload.get('rows'),payload.get('candidate_ids'),config,payload.get('evaluation_stage'),payload.get('outcome_unit'))
    result['provenance']=copy.deepcopy(payload.get('provenance',{}))
    if outdir is not None:
        out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
        tables={'loss_objectives.tsv':result['rows'],'loss_risk_curves.tsv':result['risk_curves'],'loss_group_metrics.tsv':result['group_losses'],'loss_unit_values.tsv':result['unit_losses']}
        if 'paired_comparison' in result:
            tables['paired_target_risk.tsv'] = result['paired_target_risk']
            tables['paired_target_strata.tsv'] = result['paired_comparison']['strata']
            if 'selection' in result['paired_comparison']:
                tables['paired_target_choices.tsv'] = result['paired_comparison']['selection']['decisions']
        if 'baseline_gains' in result: tables['loss_baseline_gains.tsv'] = result['baseline_gains']
        if result['fold_metrics']:
            tables['loss_fold_metrics.tsv'] = result['fold_metrics']
            tables['loss_fold_risk_curves.tsv'] = result['fold_risk_curves']
        for name,records in tables.items():_write(out/name,records)
        result['files']=[*tables,'multiobjective_loss.json','multiobjective_loss_replay.json']
        (out/'multiobjective_loss_replay.json').write_text(json.dumps({'payload':payload,'config':config},ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        (out/'multiobjective_loss.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    return result

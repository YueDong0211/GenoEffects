"""Auditable spectral decompositions; every removed component is retained.

BCV selects a reconstruction rank. GD shrinkage is restricted to a supplied
white-Gaussian noise scale. Neither operation identifies biological noise.
"""
from __future__ import annotations
import copy, hashlib, json, math
import numpy as np

PAYLOAD_KEYS={'matrix','row_ids','condition_ids','provenance'}
CONFIG_KEYS={'algorithm','rank','standardize','row_folds','column_folds','seed',
             'missing_policy','row_groups','condition_groups','loss_weighting','noise_sigma','noise_source',
             'iid_gaussian_noise_confirmed','commensurate_scale_confirmed'}
REFERENCES=[
 {'title':'Owen AB, Perry PO (2009). Bi-cross-validation of the SVD and the nonnegative matrix factorization',
  'url':'https://doi.org/10.1214/08-AOAS227','supports':'Held-out row-column blocks and B D_k^+ C reconstruction rank selection.'},
 {'title':'Gavish M, Donoho DL (2017). Optimal Shrinkage of Singular Values',
  'url':'https://doi.org/10.1109/TIT.2017.2653801','supports':'Asymptotically Frobenius-optimal shrinker for an additive white-noise low-rank matrix.'}]
FORMULAS=[
 {'id':'signal.partition','latex':r'Y=\mathbf 1\bar y^\top+L+R',
  'meaning':'Baseline, structured component and retained residual reconstruct every admitted observation.',
  'symbols':{'Y':'n by p matrix of retained complete observations; n materials and p declared conditions',
   '1':'n by 1 column of ones', 'bar y':'p by 1 vector of admitted-column sample means',
   'L':'n by p retained low-rank component, restored to original column scales',
   'R':'n by p retained centered-observation minus structured-component residual'},
  'units':'Each column of Y, its mean, L and R retains that condition’s original measurement unit. A standardized fitting matrix is dimensionless.',
  'assumptions':['Rows and columns remain aligned by the declared identifiers; incomplete rows are excluded only under the explicit complete-row policy.',
   'This is an algebraic component identity, not an assumption that residuals are pure measurement noise or that rank counts biological mechanisms.',
   'Original-scale joint decompositions require commensurate condition units. Floating-point reconstruction error and separately retained centering coordinates are reported.'],
  'reference_urls':[REFERENCES[0]['url'],REFERENCES[1]['url']]},
 {'id':'signal.bcv','latex':r'Y=\begin{pmatrix}A&B\\C&D\end{pmatrix},\quad\widehat A_k=B D_k^+ C',
  'meaning':'Use the actual row-column block placement A held out, B held rows/training columns, C training rows/held columns.',
  'symbols':{'Y':'n by p fold-specific centered/scaled observation matrix; preprocessing learned from training rows only',
   'A':'h by c held-row, held-column block', 'B':'h by (p-c) held-row, training-column block',
   'C':'(n-h) by c training-row, held-column block', 'D':'(n-h) by (p-c) training-row, training-column block',
   'k':'nonnegative candidate rank, bounded by every training block’s numerical rank',
   'D_k^+':'(p-c) by (n-h) Moore–Penrose inverse of the rank-k truncated SVD of D; zero when k=0',
   'hat A_k':'h by c prediction for the held block; pooled squared losses over all held blocks select k'},
  'units':'With zscore fitting, blocks and selection MSE are dimensionless. With commensurate original-scale fitting, blocks retain measurement units and MSE has squared measurement units.',
  'assumptions':['The observed held block A does not enter its training SVD, means or scales; B and C supply the row/column cross-information required by bi-cross-validation.',
   'Supplied family or environment groups stay intact within each axis; per_cell gives each observation equal weight. equal_groups weights a cell inversely by its row-group and column-group sizes among retained data; each ungrouped ID is its own group.',
   'Fold membership and seed are recorded; rank zero is eligible and equal pooled losses prefer smaller ranks.',
   'The reported loss selects reconstruction complexity. It is not independent validation of the selected rank, a biological factor-count test or GWAS recovery evidence.'],
  'reference_urls':[REFERENCES[0]['url']]},
 {'id':'signal.gd','latex':r'\eta_\beta(y)=\begin{cases}\sqrt{(y^2-\beta-1)^2-4\beta}/y,&y>1+\sqrt\beta\\0,&\text{otherwise}\end{cases}',
  'meaning':'y is a singular value divided by sigma sqrt(max dimension); beta is min/max dimension in orthonormal row contrasts.',
  'symbols':{'n,p':'numbers of retained complete materials and conditions',
   'contrast':'(n-1) by p centered observation matrix in orthonormal row-contrast coordinates',
   'sigma':'strictly positive, independently supplied iid Gaussian measurement-noise standard deviation',
   'M':'max(n-1,p)', 'beta':'min(n-1,p)/max(n-1,p), the contrast-matrix aspect ratio',
   'y':'observed contrast singular value divided by sigma sqrt(M)',
   'eta_beta(y)':'dimensionless shrunk singular value; multiply by sigma sqrt(M) before reconstruction'},
  'units':'y, beta and eta_beta(y) are dimensionless. sigma and restored singular values use the common original measurement unit; sigma sqrt(M) is the spectral noise scale.',
  'assumptions':['Only the white_noise_shrinkage mode uses this formula; BCV/manual-rank decompositions and externally supplied matched templates are separate calculations.',
   'Additive iid Gaussian measurement errors with a known independent scale and commensurate original units are explicitly confirmed; no biological spectrum is used to estimate sigma.',
   'Orthonormal row contrasts remove the fitted intercept while retaining n-1 iid Gaussian noise coordinates.',
   'Frobenius-loss optimality is an asymptotic low-rank white-noise result, not a finite-sample discovery threshold. Subthreshold real structure remains in the exported residual.'],
  'reference_urls':[REFERENCES[1]['url']]}]

FORMULAS.append({
 'id':'signal.validation_loss',
 'latex':r'L_k=\frac{\sum_{ij}w_{ij}(A_{ij}-\widehat A_{ij,k})^2}{\sum_{ij}w_{ij}},\quad w_{ij}=1\ \mathrm{or}\ (n_{g(i)}m_{h(j)})^{-1}',
 'meaning':'Average held-cell reconstruction risk for the chosen target population.',
 'symbols':{'A_ij':'held cell after fold-specific preprocessing','hat A_ij,k':'same-cell rank-k prediction',
            'g(i), h(j)':'predeclared material and condition groups; an ungrouped axis uses one group per ID',
            'n_g, m_h':'sizes of the respective groups among retained material and condition IDs','w_ij':'cell weight; only the evaluation loss is weighted'},
 'units':'Squared measurement units on a common original scale, or dimensionless after fold-specific standardization.',
 'assumptions':['With a complete retained matrix, inverse group sizes give each row-group × condition-group pair equal total weight. Choose the target before comparing ranks.',
                'Centering, scales, singular vectors and rank-k block predictions still use ordinary training-block estimates. Every held cell is scored once.'],
 'reference_urls':[REFERENCES[0]['url'],'https://doi.org/10.1111/ecog.02881']})

def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    return v

def _integer(v,name,lo,hi):
    if isinstance(v,bool) or not isinstance(v,(int,float)) or not lo<=v<=hi or not math.isfinite(v) or int(v)!=v:
        raise ValueError(f'{name} must be an integer in [{lo},{hi}]')
    return int(v)

def _ids(v,n,name):
    if not isinstance(v,list) or len(v)!=n or any(not isinstance(x,str) or not x.strip() or len(x)>200 for x in v) or len(set(v))!=n:
        raise ValueError(name+' must contain aligned unique nonempty identifiers')
    return list(v)

def _group_mapping(table, ids, key):
    """User-supplied two-column TSV. Match by identity before dropping incomplete rows."""
    if not isinstance(table,str) or not table.strip():
        raise ValueError(f'{key}: supply an ID and group separated by a tab on each line.')
    mapping={}
    for line in table.splitlines():
        fields=line.split('\t')
        if len(fields)!=2 or not all(x.strip() for x in fields) or len(fields[1])>200 or fields[0] in mapping:
            raise ValueError(f'{key}: use two nonempty columns and one record per ID.')
        mapping[fields[0]]=fields[1].strip()
    if set(mapping)!=set(ids):
        raise ValueError(f'{key}: IDs must match the input exactly, including incomplete rows.')
    return mapping


def _grouped_parts(labels,fold_count,rng):
    # Balance held-cell counts while keeping predeclared relatives or batches together.
    members={}
    for index,label in enumerate(labels):
        members.setdefault(label,[]).append(index)
    if len(members)<fold_count:
        raise ValueError('Fewer independent groups than requested folds after missing-row exclusion.')
    names=rng.permutation(sorted(members))
    folds=[[] for _ in range(fold_count)]
    for label in sorted(names,key=lambda name:-len(members[name])):
        min(folds,key=len).extend(members[label])
    return [np.asarray(sorted(indices),dtype=int) for indices in folds]


def validate_input(payload,config=None):
    if not isinstance(payload,dict) or set(payload)-PAYLOAD_KEYS:raise ValueError('Unknown spectral input fields')
    if config is not None and not isinstance(config,dict):raise ValueError('Spectral settings must be an object')
    c=copy.deepcopy(config or {})
    if set(c)-CONFIG_KEYS:raise ValueError('Unknown spectral settings')
    rows=payload.get('matrix')
    if not isinstance(rows,list) or not 8<=len(rows)<=6000 or not isinstance(rows[0],list) or not 4<=len(rows[0])<=128:
        raise ValueError('Use 8–6000 rows and 4–128 conditions')
    n,p=len(rows),len(rows[0])
    if n*p>50_000 or any(not isinstance(r,list) or len(r)!=p for r in rows):raise ValueError('Select at most 50000 cells for full component and table exports')
    for row in rows:
        for v in row:
            if v is not None and (isinstance(v,bool) or not isinstance(v,(int,float)) or abs(v)>1e100 or not math.isfinite(v)):
                raise ValueError('Matrix entries must be finite numbers or explicit null missing values')
    ri=_ids(payload.get('row_ids'),n,'row_ids');ci=_ids(payload.get('condition_ids'),p,'condition_ids')
    if 'provenance' in payload and not isinstance(payload['provenance'],dict):raise ValueError('provenance must be an object')
    c.setdefault('algorithm','bcv_svd');c.setdefault('standardize','zscore');c.setdefault('missing_policy','complete_rows')
    c.setdefault('row_folds',3);c.setdefault('column_folds',min(3,p//2));c.setdefault('seed',20261021)
    if c['algorithm'] not in ('bcv_svd','manual_rank','white_noise_shrinkage'):raise ValueError('Unknown spectral algorithm')
    if c['standardize'] not in ('zscore','none'):raise ValueError('standardize must be zscore or none')
    if c['missing_policy'] not in ('complete_rows','error'):raise ValueError('Unknown missing policy')
    for key in ('iid_gaussian_noise_confirmed','commensurate_scale_confirmed'):
        if key in c and not isinstance(c[key],bool):raise ValueError(key+' must be boolean')
    x=np.array(rows,dtype=float);keep=np.isfinite(x).all(axis=1)
    if not keep.all() and c['missing_policy']=='error':raise ValueError('Missing cells require an explicit complete-row policy')
    x=x[keep];nn=len(x)
    if nn<8:raise ValueError('At least eight complete rows are required; missing values are not filled')
    if np.any(np.max(x,axis=0)==np.min(x,axis=0)):raise ValueError('Remove explicitly constant conditions before this decomposition')
    c['seed']=_integer(c['seed'],'seed',0,2**31-1)
    if c['standardize']=='none' and c.get('commensurate_scale_confirmed') is not True:
        raise ValueError('Confirm commensurate units when decomposing original scales')
    if c['algorithm']=='manual_rank':c['rank']=_integer(c.get('rank'),'rank',0,min(nn-1,p))
    if c['algorithm']=='bcv_svd':
        c['row_folds']=_integer(c['row_folds'],'row_folds',2,min(5,nn//2))
        c['column_folds']=_integer(c['column_folds'],'column_folds',2,min(5,p//2))
        if c['row_folds']*c['column_folds']*nn*p*p>150_000_000:raise ValueError('Select fewer conditions or folds for the spectral work budget')
    if 'loss_weighting' in c:
        if c['algorithm']!='bcv_svd' or c['loss_weighting'] not in ('per_cell','equal_groups'):
            raise ValueError('Select a valid bi-cross-validation loss weighting.')
        if c['loss_weighting']=='equal_groups' and not ('row_groups' in c or 'condition_groups' in c):
            raise ValueError('Equal-group loss needs at least one supplied grouping table.')
    for key,identities,retained,folds in [('row_groups',ri,np.flatnonzero(keep),'row_folds'),
                                         ('condition_groups',ci,range(p),'column_folds')]:
        if key in c:
            if c['algorithm']!='bcv_svd':
                raise ValueError('Fold groups apply only to bi-cross-validation.')
            mapping=_group_mapping(c[key],identities,key)
            if len({mapping[identities[j]] for j in retained})<c[folds]:
                raise ValueError(f'{key}: too few retained groups for the requested folds.')
    if c['algorithm']=='white_noise_shrinkage':
        sig=c.get('noise_sigma')
        if isinstance(sig,bool) or not isinstance(sig,(int,float)) or not 1e-100<=sig<=1e100 or not math.isfinite(sig):raise ValueError('Supply a positive finite independent noise standard deviation')
        if c['standardize']!='none' or c.get('iid_gaussian_noise_confirmed') is not True:raise ValueError('White-noise shrinkage requires original commensurate units and a declared iid Gaussian noise model')
        if not isinstance(c.get('noise_source'),str) or not c['noise_source'].strip():raise ValueError('State the independent noise-scale source')
    return x,[ri[i] for i in np.flatnonzero(keep)],ci,[ri[i] for i in np.flatnonzero(~keep)],c

def _center_scale(x,kind):
    # Retain the origin and its mean offset separately. A rounded large mean
    # can otherwise inject an artificial component into perfectly representable
    # small contrasts, and alter both BCV losses and retained singular vectors.
    origin=x[0].copy();shifted=x-origin
    exponent=np.zeros(x.shape[1],dtype=int)
    if kind=='zscore':
        # Enlarge small training contrasts before taking their mean and SD.
        # ldexp uses an exact power of two without materializing 2**1074.
        exponent=np.minimum(np.frexp(np.max(np.abs(shifted),axis=0))[1],0)
    else:
        # Original-unit SVD must preserve the relative scales of the columns.
        # If a training average can enter the subnormal range, use ONE common
        # power of two and restore the physical units of spectra and losses.
        peak=float(np.max(np.abs(shifted)))
        if 0<peak<np.finfo(float).tiny*len(x):
            exponent.fill(math.frexp(peak)[1])
    shifted=np.ldexp(shifted,-exponent)
    mean_offset=np.asarray([math.fsum(column)/len(x) for column in shifted.T])
    z=shifted-mean_offset
    scale=np.ones(x.shape[1])
    if kind=='zscore':
        maximum=np.max(np.abs(z),axis=0);nz=maximum>0
        scale[nz]=maximum[nz]*np.std(z[:,nz]/maximum[nz],axis=0,ddof=1)
        if not nz.all() or np.any(scale<=0) or not np.isfinite(scale).all():
            raise ValueError('A training condition has no representable positive standard deviation.')
    return origin,mean_offset,scale,z,exponent

def bcv_scores(x,config,*,row_groups=None,condition_groups=None):
    """Training-row centering/scaling; held blocks are used only for scoring."""
    n,p=x.shape;rng=np.random.default_rng(config['seed'])
    if ('row_groups' in config and row_groups is None) or ('condition_groups' in config and condition_groups is None):
        raise ValueError('Provide groups aligned to the retained IDs before selecting rank.')
    rparts=(_grouped_parts(row_groups,config['row_folds'],rng) if row_groups is not None
            else np.array_split(rng.permutation(n),config['row_folds']))
    cparts=(_grouped_parts(condition_groups,config['column_folds'],rng) if condition_groups is not None
            else np.array_split(rng.permutation(p),config['column_folds']))
    balanced=config.get('loss_weighting','per_cell')=='equal_groups'
    def axis_weights(labels,size):
        if labels is None:return np.ones(size)
        from collections import Counter
        counts=Counter(labels)
        return np.array([1/counts[label] for label in labels])
    if balanced:
        rw=axis_weights(row_groups,n)
        cw=axis_weights(condition_groups,p)
    fold_records=[];scores=[];dimensions=[]
    for a,heldrows in enumerate(rparts):
        tr=np.setdiff1d(np.arange(n),heldrows)
        if config['standardize']=='zscore' and np.any(np.max(x[tr],axis=0)==np.min(x[tr],axis=0)):
            raise ValueError('BCV training-row condition is constant; a training-only zscore is undefined. Declare commensurate original units or a different prespecified fold design.')
        origin,mean_offset,sd,_,exponent=_center_scale(x[tr],config['standardize'])
        # The origin, mean offset and scale are all fitted on training rows.
        # Transforming in these coordinates avoids subtracting a rounded mean.
        with np.errstate(over='ignore',invalid='ignore'):
            z=(np.ldexp(x-origin,-exponent)-mean_offset)/sd
        loss_exponent=int(exponent[0]) if config['standardize']=='none' else 0
        for b,heldcols in enumerate(cparts):
            tc=np.setdiff1d(np.arange(p),heldcols)
            D=z[np.ix_(tr,tc)]
            B=z[np.ix_(heldrows,tc)]
            C=z[np.ix_(tr,heldcols)]
            A=z[np.ix_(heldrows,heldcols)]
            if not all(np.isfinite(v).all() for v in (A,B,C,D)):raise ValueError('BCV scaling overflow; rescale selected conditions')
            # One training-block scalar changes no BCV prediction: if every
            # block is divided by d, B' D_k'^+ C' = (B D_k^+ C)/d.
            # Work before products/squares so tiny original units cannot erase
            # the cross-products or silently select rank zero.
            numerical_scale=float(np.max(np.abs(D))) or 1.
            with np.errstate(over='ignore',invalid='ignore'):
                A,B,C,D=(v/numerical_scale for v in (A,B,C,D))
            if not all(np.isfinite(v).all() for v in (A,B,C,D)):raise ValueError('BCV training-block numerical scaling overflow; rescale selected conditions')
            u,s,vt=np.linalg.svd(D,full_matrices=False)
            tol=np.finfo(float).eps*max(D.shape)*s[0] if len(s) else 0
            rank=int(np.sum(s>tol));dimensions.append(rank)
            def loss_value(value):
                root=math.hypot(*(float(v) for v in value.flat))
                if not math.isfinite(root):raise ValueError('BCV loss is nonfinite; rescale selected conditions')
                if root==0:return 0.,None,'exact_zero'
                log_root=math.log(root)+math.log(numerical_scale)+loss_exponent*math.log(2.)
                if loss_exponent:
                    r_m,r_e=math.frexp(root);s_m,s_e=math.frexp(numerical_scale)
                    try:physical_root=math.ldexp(r_m*s_m,r_e+s_e+loss_exponent)
                    except OverflowError:physical_root=math.inf
                else:
                    physical_root=root*numerical_scale
                score=physical_root*physical_root
                status='finite' if math.isfinite(score) and score>0 else 'underflow_log_retained' if score==0 else 'overflow_log_retained'
                return score if status=='finite' else None,log_root,status
            if balanced:
                weights=np.outer(rw[heldrows],cw[heldcols]);sqrt_weights=np.sqrt(weights)
            pred=np.zeros_like(A);loss=[loss_value(A)]
            selection=[loss_value(A*sqrt_weights)] if balanced else loss
            for k in range(rank):
                try:
                    with np.errstate(over='raise',invalid='raise',divide='raise'):
                        left=B@vt[k];right=u[:,k]@C
                        pred+=np.outer(left,right)/s[k]
                        error=A-pred
                        loss.append(loss_value(error))
                        if balanced:selection.append(loss_value(error*sqrt_weights))
                except FloatingPointError:raise ValueError('BCV prediction overflow; rescale selected conditions') from None
            mass=math.fsum(weights.flat) if balanced else A.size
            scores.append((selection,mass))
            fold_records.append({'row_fold':a+1,'column_fold':b+1,'held_row_ids_indices':heldrows.tolist(),'held_condition_indices':heldcols.tolist(),'held_cells':A.size,'training_rank':rank,
                'loss_sums':[v[0] for v in loss], 'loss_log_roots':[v[1] for v in loss],
                'loss_numeric_status':[v[2] for v in loss], 'training_block_numerical_scale':numerical_scale})
            if loss_exponent:
                physical_scale=math.ldexp(numerical_scale,loss_exponent)
                fold_records[-1].update(training_block_numerical_scale=physical_scale or None,
                                        training_block_scale_mantissa=numerical_scale,
                                        training_block_scale_exponent=loss_exponent)
            if balanced:
                fold_records[-1].update(weight_sum=mass,weighted_loss_sums=[v[0] for v in selection],
                                        weighted_loss_log_roots=[v[1] for v in selection],weighted_loss_numeric_status=[v[2] for v in selection])
    common=min(dimensions);total=math.fsum(mass for _,mass in scores)
    log_scale=max((loss[k][1] for loss,_ in scores for k in range(common+1) if loss[k][1] is not None),default=0.)
    curve=[]
    for k in range(common+1):
        roots=[loss[k][1] for loss,_ in scores if loss[k][1] is not None]
        # Anchor each candidate independently: a very poor rank must not turn
        # a much smaller nonzero competing loss into an apparent exact zero.
        anchor=max(roots) if roots else None
        log_mse=(2*anchor+math.log(math.fsum(math.exp(2*(v-anchor)) for v in roots))-math.log(total)) if roots else None
        normalized=math.exp(log_mse-2*log_scale) if log_mse is not None else 0.
        try:mse=math.exp(log_mse) if log_mse is not None else 0.
        except OverflowError:mse=math.inf
        status='exact_zero' if log_mse is None else 'finite' if math.isfinite(mse) and mse>0 else 'underflow_log_retained' if mse==0 else 'overflow_log_retained'
        curve.append({'rank':k,'selection_mse':mse if status in ('finite','exact_zero') else None,
            'selection_log_mse':log_mse,'selection_scaled_mse':normalized,
            'selection_common_log_scale':log_scale,'selection_numeric_status':status,'scored_cells':n*p,'weight_sum':total,'loss_weighting':config.get('loss_weighting','per_cell')})
    best=min(curve,key=lambda v:(-math.inf if v['selection_log_mse'] is None else v['selection_log_mse'],v['rank']))['rank']
    return best,curve,fold_records

def analyze_spectral(payload,config=None):
    before=json.dumps(payload,ensure_ascii=False,sort_keys=True,allow_nan=False)
    x,ids,conditions,excluded,c=validate_input(payload,config)
    origin,mean_offset,scale,centered,exponent=_center_scale(x,c['standardize'])
    physical_offset=np.ldexp(mean_offset,exponent)
    physical_scale=np.ldexp(scale,exponent) if c['standardize']=='zscore' else scale
    means=origin+physical_offset;z=centered/scale
    curve=[];folds=[];threshold=None
    if c['algorithm']=='white_noise_shrinkage':
        # Householder contrast removes only the fitted column intercepts.
        # The remaining n-1 coordinates retain iid Gaussian noise exactly.
        v=np.ones(len(x))/math.sqrt(len(x));v[0]+=1;v/=np.linalg.norm(v)
        contrast=(z-2*np.outer(v,v@z))[1:]
        u,s,vt=np.linalg.svd(contrast,full_matrices=False)
        beta=min(contrast.shape)/max(contrast.shape);noise=c['noise_sigma']*math.sqrt(max(contrast.shape))
        threshold=noise*(1+math.sqrt(beta));shrunk=np.zeros_like(s)
        physical_s=np.ldexp(s,int(exponent[0]))
        above=physical_s>threshold
        ratio=noise/physical_s[above];rad=(1-(beta+1)*ratio**2)**2-4*beta*ratio**4
        shrunk[above]=s[above]*np.sqrt(np.maximum(0,rad))
        padded=np.vstack([np.zeros(x.shape[1]),(u*shrunk)@vt]);low=padded-2*np.outer(v,v@padded)
        rank=int(np.sum(above))
    else:
        if c['algorithm']=='bcv_svd':
            def retained_groups(key,all_ids,kept_ids):
                if key not in c:return None
                groups=_group_mapping(c[key],all_ids,key)
                return [groups[i] for i in kept_ids]
            rank,curve,folds=bcv_scores(x,c,row_groups=retained_groups('row_groups',payload['row_ids'],ids),
                                       condition_groups=retained_groups('condition_groups',conditions,conditions))
            for fold in folds:
                fold['held_material_ids']=[ids[j] for j in fold['held_row_ids_indices']]
                fold['held_condition_ids']=[conditions[j] for j in fold['held_condition_indices']]
        else:rank=c['rank']
        u,s,vt=np.linalg.svd(z,full_matrices=False);shrunk=s.copy();shrunk[rank:]=0
        low=(u*shrunk)@vt
    fitted_component=low*scale;baseline=np.broadcast_to(means,x.shape).copy()
    fitted_residual=centered-fitted_component
    structured=np.ldexp(fitted_component,exponent)
    reconstructed=origin+np.ldexp(mean_offset+fitted_component,exponent)
    # Round only when restoring each output to the original physical unit.
    residual=np.ldexp(fitted_residual,exponent)
    if not all(np.isfinite(a).all() for a in (structured,reconstructed,residual)):raise ValueError('Spectral arithmetic overflow; rescale the input')
    spectral_exponent=int(exponent[0]) if c['standardize']=='none' else 0
    spectrum=[{'index':i+1,'observed_singular_value':math.ldexp(float(v),spectral_exponent),
               'retained_singular_value':math.ldexp(float(shrunk[i]),spectral_exponent),'threshold':threshold} for i,v in enumerate(s)]
    if spectral_exponent:
        for entry,observed,retained in zip(spectrum,s,shrunk):
            entry.update(scaled_observed_singular_value=float(observed),scaled_retained_singular_value=float(retained),
                         binary_exponent=spectral_exponent)
    error=float(np.max(np.abs(baseline+structured+residual-x)))
    rows=[{'row_id':ids[i],'condition_id':conditions[j],'observed':float(x[i,j]),'baseline':float(means[j]),'structured':float(structured[i,j]),'reconstruction':float(reconstructed[i,j]),'retained_residual':float(residual[i,j])} for i in range(len(x)) for j in range(x.shape[1])]
    output={'status':'complete','summary':{'rows':len(x),'conditions':len(conditions),'selected_rank':rank,'algorithm':c['algorithm'],'excluded_rows':len(excluded),'max_reconstruction_error':error},
     'scope':'Matrix reconstruction and component audit. Residuals retain unmodelled weak signals, sparse responses and measurement error together. No association, causal effect or denoised truth is inferred.',
     'rows':rows,'spectrum':spectrum,'rank_selection':curve,'folds':folds,'excluded_rows':[{'row_id':v,'reason':'missing_in_selected_conditions'} for v in excluded],
     'matrix_outputs':{'row_ids':ids,'condition_ids':conditions,'baseline':baseline,'structured':structured,'reconstruction':reconstructed,'retained_residual':residual},
     'parameters':c,'formulas':FORMULAS,'references':REFERENCES,
     'diagnostics':{'selected_rank_is_factor_count_hypothesis':False,'noise_sigma_estimated_from_biology':False,'all_components_retained':True,
       'fold_design':({'rows':'grouped' if 'row_groups' in c else 'individual','conditions':'grouped' if 'condition_groups' in c else 'individual','loss_weight':c.get('loss_weighting','per_cell')} if c['algorithm']=='bcv_svd' else None),
       'centering_coordinates':{'origin':origin,'mean_offset':physical_offset,
            'scale':[float(v) if v>0 else None for v in physical_scale],
            'transform':'((x - origin) - mean_offset) / scale'},
       'residual_arithmetic':'centered_observed_minus_structured',
       'held_block_preprocessing':'Means and scale learned from training rows; held cells enter scoring only.',
       'selection_score_scope':'Rank-selection loss, not independent validation of the selected rank or of GWAS performance.',
       'weak_signal_scope':'Subthreshold singular components can contain real effects. No residual or sparse component is labelled erroneous automatically.',
       'original_reconstruction_max_abs_error':error,'input_sha256':hashlib.sha256(before.encode()).hexdigest()}}
    if c['standardize']=='zscore' or np.any(exponent):
        # Decimal exports of physical SDs or components can round to zero
        # below binary64. Keep the fitted coordinates and their shared exponent.
        coordinates=output['diagnostics']['centering_coordinates']
        coordinates.update(binary_exponent=exponent,scaled_mean_offset=mean_offset,scaled_sd=scale,
            stable_transform='(ldexp(x-origin, -binary_exponent) - scaled_mean_offset) / scaled_sd',
            fitting_units='dimensionless z score' if c['standardize']=='zscore' else 'original units divided by 2^binary_exponent')
        tiny=np.finfo(float).tiny
        affected=(physical_scale<tiny) | np.any(((fitted_component!=0)&(np.abs(structured)<tiny))
                   | ((fitted_residual!=0)&(np.abs(residual)<tiny)),axis=0)
        if np.any(affected):
            for i in range(len(x)):
                for j in np.flatnonzero(affected):
                    rows[i*x.shape[1]+j].update(component_binary_exponent=int(exponent[j]),
                        scaled_structured=float(fitted_component[i,j]),scaled_retained_residual=float(fitted_residual[i,j]))
            output['matrix_outputs']['small_components']={
                'condition_ids':[conditions[j] for j in np.flatnonzero(affected)],
                'binary_exponent':exponent[affected],
                'scaled_structured':fitted_component[:,affected],
                'scaled_retained_residual':fitted_residual[:,affected],
                'restore':'Each listed original-unit component equals its scaled value times 2^binary_exponent.'}
    assert json.dumps(payload,ensure_ascii=False,sort_keys=True,allow_nan=False)==before
    return plain(output)

def example():
    rng=np.random.default_rng(20261021);n,p=60,12
    loading=rng.normal(size=(2,p));x=rng.normal(size=(n,2))@loading+.4*rng.normal(size=(n,p))
    x[0,0]+=1.5
    return {'method_id':'spectral_signal','payload':{'matrix':x.tolist(),'row_ids':[f'SIM_{i+1}' for i in range(n)],'condition_ids':[f'condition_{i+1}' for i in range(p)],'provenance':{'synthetic':True,'seed':20261021,'description':'Low-rank response plus noise and a retained isolated response.'}},'config':{'algorithm':'bcv_svd','standardize':'zscore','row_folds':3,'column_folds':3,'seed':20261021,'missing_policy':'complete_rows'},'synthetic':True}

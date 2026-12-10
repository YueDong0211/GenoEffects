"""Signed trait-graph Fourier exploration from explicit observed/effect matrices.

Filters are smooth/residual decompositions on an estimated graph. They do not
change association ranks, identify noise, or create posterior probabilities.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from numeric_result import legacy_json_value as plain

SCHEMA = 'oryvia.phenotype_graph.v1'
MAX_ROWS = 20000
MAX_TRAITS = 150
PREVIEW_ROWS = 200
REFERENCES = [
 {'id':'Shuman2013','title':'The emerging field of signal processing on graphs','url':'https://doi.org/10.1109/MSP.2012.2235192','supports':'Graph Fourier transform, graph spectra and spectral filtering.'},
 {'id':'Kunegis2010','title':'Spectral Analysis of Signed Graphs for Clustering, Prediction and Visualization','url':'https://doi.org/10.1137/1.9781611972801.49','supports':'Signed Laplacian with absolute degrees and non-negative quadratic energy.'},
 {'id':'Golub1979','title':'Generalized Cross-Validation as a Method for Choosing a Good Ridge Parameter','url':'https://doi.org/10.1080/00401706.1979.10489751','supports':'Optional GCV for a fixed linear smoother; here conditional on the data-estimated graph.'},
 {'id':'Jolliffe2016','title':'Principal component analysis: a review and recent developments','url':'https://doi.org/10.1098/rsta.2015.0202','supports':'Centred SVD, component scores, loadings and explained variance.'}
]
FORMULAS = [{'id': 'signed_graph',
  'latex': 'W_{jk}=\\operatorname{cor}(X_{\\cdot j},X_{\\cdot k}),\\quad W_{jj}=0,\\quad D_{jj}=\\sum_k|W_{jk}|,\\quad L=D-W',
  'meaning': 'Pearson correlation, or Pearson correlation of average ranks for Spearman, defines a signed graph.',
  'symbols': {'X': 'n by p retained material-by-trait filter-input matrix; zscores or explicitly commensurate original units',
              'W': 'p by p signed sample trait-correlation adjacency',
              'j_k': 'trait indices; diagonal entries are set to zero',
              'D': 'p by p diagonal matrix of absolute signed degrees',
              'L': 'p by p symmetric positive-semidefinite signed graph Laplacian'},
  'units': 'W, D and L are dimensionless. X is dimensionless after zscoring or retains a common declared original unit.',
  'assumptions': ['The graph is estimated from the same retained complete rows; it is not an independently measured regulatory graph.',
                  'Spearman uses Pearson correlations of within-column average ranks. Nonconstant traits and aligned identifiers are '
                  'required.',
                  'No edge significance, causal direction or sparse-network threshold is inferred. Column zscoring does not whiten '
                  'sampling-noise covariance.'],
  'reference_urls': ['https://doi.org/10.1137/1.9781611972801.49', 'https://doi.org/10.1109/MSP.2012.2235192']},
 {'id': 'scaled_laplacian',
  'latex': '\\widetilde L=L/\\lambda_{\\max}(L)=U\\Lambda U^\\top',
  'meaning': 'Largest-eigenvalue scaling makes the smoothing parameter dimensionless. If L=0, the scaled Laplacian is zero.',
  'symbols': {'L': 'p by p signed Laplacian',
              'lambda_max': 'largest eigenvalue of L; the normalized operator is defined as zero for a numerically zero graph',
              'U': 'p by p orthogonal eigenvector matrix',
              'Lambda': 'p by p diagonal matrix of rescaled nonnegative eigenvalues',
              'tilde_L': 'L divided by its largest eigenvalue, with eigenvalues in [0,1]'},
  'units': 'The Laplacian, eigenvalues and normalized graph operator are dimensionless.',
  'assumptions': ['L is symmetric positive semidefinite under absolute-degree signed-graph construction.',
                  'Eigenvector signs and coordinates within repeated-eigenvalue subspaces are not unique; band energy and spectral filters '
                  'are invariant.',
                  'This graph Laplacian is not a Laplace transform or a measured physical-time generator.'],
  'reference_urls': ['https://doi.org/10.1137/1.9781611972801.49', 'https://doi.org/10.1109/MSP.2012.2235192']},
 {'id': 'graph_fourier',
  'latex': 'F=XU,\\quad X=FU^\\top,\\quad\\|X\\|_F^2=\\|F\\|_F^2',
  'meaning': 'Orthogonal graph Fourier coefficients, exact reconstruction and Parseval energy.',
  'symbols': {'X': 'n by p retained filter-input matrix',
              'U': 'p by p orthogonal eigenbasis of the signed Laplacian',
              'F': 'n by p graph Fourier coefficient matrix',
              'norm_F': 'Frobenius norm; squared norm is the sum of squared entries'},
  'units': 'F and X share the common fitting-scale unit; energies have its square. With zscoring both are dimensionless.',
  'assumptions': ['The complete orthogonal basis is used for reconstruction and Parseval equality; no frequencies are omitted in this '
                  'identity.',
                  'Raw trait mixing requires commensurate units. The basis is a coordinate system estimated from these data, not '
                  'biological noise whitening.',
                  'Repeated eigenvalues permit arbitrary orthogonal rotations; individual coordinates are not uniquely identified '
                  'biological factors.'],
  'reference_urls': ['https://doi.org/10.1109/MSP.2012.2235192']},
 {'id': 'dirichlet',
  'latex': 'x^\\top Lx=\\sum_{j<k}|W_{jk}|\\left(x_j-\\operatorname{sign}(W_{jk})x_k\\right)^2\\geq0',
  'meaning': 'Signed Dirichlet energy measures mismatch with positive and negative trait links.',
  'symbols': {'x': 'p by 1 trait profile of one retained material',
              'W_jk': 'signed trait-correlation edge weight',
              'L': 'p by p unscaled signed Laplacian D-W',
              'sign_W_jk': 'positive or negative edge sign; zero-weight terms contribute zero',
              'xT_L_x': 'nonnegative signed graph roughness'},
  'units': 'L is dimensionless; roughness has squared common trait units, or is dimensionless after zscoring.',
  'assumptions': ['W is symmetric with zero diagonal and D uses absolute edge weights; the unordered-pair sum counts each edge once.',
                  'Negative edges penalize equal-sign rather than opposite-sign profiles. Small roughness is graph agreement, not proof of '
                  'biological validity.',
                  'The formula uses unscaled L; normalized roughness in outputs divides by lambda_max for a nonzero graph.'],
  'reference_urls': ['https://doi.org/10.1137/1.9781611972801.49']},
 {'id': 'heat',
  'latex': 'H_\\tau=U\\operatorname{diag}(e^{-\\tau\\lambda_k})U^\\top,\\quad X_{\\mathrm{smooth}}=XH_\\tau',
  'meaning': 'Heat filtering attenuates high graph frequencies.',
  'symbols': {'U': 'p by p orthogonal graph basis',
              'lambda_k': 'k-th eigenvalue of the spectrally scaled Laplacian',
              'tau': 'user-declared nonnegative dimensionless smoothing amount',
              'H_tau': 'p by p heat-filter matrix',
              'X_smooth': 'n by p graph-smoothed fitting-scale profiles'},
  'units': 'tau, eigenvalues and H_tau are dimensionless; X_smooth shares the fitting-scale units of X.',
  'assumptions': ['The graph is held fixed during evaluation of each filter; high graph frequencies are attenuated by the stated response.',
                  'tau is an exploration parameter, not inferred elapsed time, a physical diffusion constant or a false-discovery '
                  'threshold.',
                  'A weak real response can occupy attenuated frequencies; its removed component remains available as a residual.'],
  'reference_urls': ['https://doi.org/10.1109/MSP.2012.2235192']},
 {'id': 'tikhonov',
  'latex': 'H_\\tau=(I+\\tau\\widetilde L)^{-1},\\quad '
           'X_{\\mathrm{smooth}}=\\arg\\min_Z\\left\\{\\|X-Z\\|_F^2+\\tau\\operatorname{tr}(Z\\widetilde LZ^\\top)\\right\\}',
  'meaning': 'Tikhonov smoothing minimises reconstruction loss plus graph roughness.',
  'symbols': {'I': 'p by p identity matrix',
              'tilde_L': 'p by p normalized positive-semidefinite signed Laplacian',
              'H_tau': 'p by p Tikhonov graph smoother',
              'X_Z': 'n by p input and candidate reconstruction matrices',
              'tau': 'nonnegative dimensionless graph penalty',
              'trace': 'trace of the n by n matrix Z tilde_L Z-transpose'},
  'units': 'Both objective terms have squared common fitting units; tau and H_tau are dimensionless.',
  'assumptions': ['The strictly convex quadratic reconstruction term gives a unique minimizer for every finite nonnegative tau with fixed '
                  'positive-semidefinite graph.',
                  'This minimizes graph-regularized reconstruction loss, not a causal, genetic or posterior recovery loss.',
                  'The selected graph is data-estimated; holding it fixed for this optimization does not integrate its estimation '
                  'uncertainty.'],
  'reference_urls': ['https://doi.org/10.1109/MSP.2012.2235192']},
 {'id': 'residual',
  'latex': 'X_{\\mathrm{residual}}=X-X_{\\mathrm{smooth}}',
  'meaning': 'The residual is the removed component for the chosen graph and smoothing parameter.',
  'symbols': {'X': 'n by p retained filter-input matrix',
              'X_smooth': 'n by p output from the selected graph filter and tau',
              'X_residual': 'n by p removed component satisfying X=X_smooth+X_residual'},
  'units': 'All three matrices share the fitting-scale units. Separately exported original-scale components reconstruct the original '
           'retained matrix.',
  'assumptions': ['The same graph, scale and row/trait alignment are used in both components.',
                  'Removed frequencies can contain weak or sparse real responses, measurement error or graph mismatch; none is '
                  'automatically deleted from source data.',
                  'The identity is an algebraic decomposition, not a posterior noise classification or a newly estimated association.'],
  'reference_urls': ['https://doi.org/10.1109/MSP.2012.2235192']},
 {'id': 'conditional_gcv',
  'latex': '\\operatorname{GCV}(\\tau)=\\frac{\\|X-XH_\\tau\\|_F^2/(np)}{(1-\\operatorname{tr}(H_\\tau)/p)^2}',
  'meaning': 'Optional conditional GCV with the graph held fixed. The identity smoother has an undefined zero-over-zero score.',
  'symbols': {'n_p': 'numbers of complete retained materials and nonconstant traits',
              'X': 'n by p filter-input matrix',
              'H_tau': 'p by p fixed-graph linear smoother',
              'trace_H': 'effective smoother degrees of freedom per material',
              'GCV_tau': 'pooled residual mean square divided by the squared effective residual fraction'},
  'units': 'GCV has squared common fitting units or is dimensionless after zscoring; trace(H_tau)/p is dimensionless.',
  'assumptions': ['The score treats the already estimated graph as fixed; graph construction from the same X is not accounted for by this '
                  'denominator.',
                  'The identity smoother has an undefined zero-over-zero score and is excluded from finite-score minimization.',
                  'The selected tau is a conditional descriptive choice over the declared path, not independent predictive validation or '
                  'an estimate of biological noise.'],
  'reference_urls': ['https://doi.org/10.1080/00401706.1979.10489751']},
 {'id': 'pca',
  'latex': 'X_c=U_p\\Sigma_pV_p^\\top,\\quad T=U_p\\Sigma_p,\\quad v_k=\\sigma_k^2/\\sum_\\ell\\sigma_\\ell^2',
  'meaning': 'Centred PCA provides a separate variance-based representation.',
  'symbols': {'X_c': 'n by p column-centered filter-input matrix; centered even in original-scale mode',
              'U_p': 'n by r left singular-vector matrix, with r=min(n,p) for the thin decomposition',
              'Sigma_p': 'r by r diagonal singular-value matrix',
              'V_p': 'p by r orthonormal trait loading matrix',
              'T': 'n by r PCA score matrix',
              'sigma_k': 'k-th singular value',
              'v_k': 'fraction of centered sum of squares assigned to component k'},
  'units': 'Scores and singular values share the common fitting unit; loadings and explained fractions are dimensionless. Reported '
           'variances are sigma_k squared divided by n-1.',
  'assumptions': ['This is a separate variance-based centered SVD, not the signed-graph eigenbasis and not noise-covariance whitening.',
                  'The input may be zscored or use explicitly commensurate raw traits; these choices define different variance geometries.',
                  'Signs and rotations within tied singular subspaces are coordinate conventions, not identified pathways or significant '
                  'factor counts.'],
  'reference_urls': ['https://doi.org/10.1098/rsta.2015.0202']}]

def digest(value):
    return hashlib.sha256(json.dumps(plain(value),sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def identifiers(values,n,label):
    if not isinstance(values,list) or len(values)!=n: raise ValueError(label+' must match the matrix dimension')
    if any(not isinstance(x,str) or not x.strip() or len(x)>500 for x in values): raise ValueError(label+' must contain non-empty string identifiers')
    if len(set(values))!=n: raise ValueError(label+' must be unique')
    return values

def number(value,label):
    if isinstance(value,bool): raise ValueError(label+' must be numeric')
    try: v=float(value)
    except (ValueError,TypeError): raise ValueError(label+' must be numeric')
    if not math.isfinite(v) or v<0 or v>1e6: raise ValueError(label+' must be finite and between 0 and 1e6')
    return v

def gain(eigenvalues,tau,filter_name):
    return np.exp(-tau*eigenvalues) if filter_name=='heat' else 1/(1+tau*eigenvalues)

def analyze(payload, output_dir=None):
    if not isinstance(payload,dict): raise ValueError('Input must be a JSON object')
    values=payload.get('matrix')
    if not isinstance(values,list) or not 3<=len(values)<=MAX_ROWS: raise ValueError('matrix requires 3 to 20000 rows')
    if not isinstance(values[0],list) or not 3<=len(values[0])<=MAX_TRAITS: raise ValueError('matrix requires 3 to 150 traits')
    n0,p0=len(values),len(values[0])
    if any(not isinstance(row,list) or len(row)!=p0 for row in values): raise ValueError('matrix must be rectangular')
    if any(isinstance(x,(str,bool,list,dict)) for row in values for x in row): raise ValueError('Matrix values must be numbers or null; map text and missing values before analysis')
    try: raw=np.array(values,dtype=float)
    except (ValueError,TypeError,OverflowError) as exc: raise ValueError('Matrix values must be representable numbers') from exc
    row_ids=identifiers(payload.get('row_ids'),n0,'row_ids')
    trait_ids=identifiers(payload.get('trait_ids'),p0,'trait_ids')
    config=payload.get('config') or {}
    if not isinstance(config,dict): raise ValueError('config must be an object')
    standardize=config.get('standardize','zscore')
    if standardize not in ('zscore','none'): raise ValueError('standardize must be zscore or none')
    if standardize=='none' and config.get('commensurate_scale_confirmed') is not True: raise ValueError('Raw-scale geometry requires commensurate_scale_confirmed=true')
    graph=config.get('graph','signed_pearson')
    if graph not in ('signed_pearson','signed_spearman'): raise ValueError('graph must be signed_pearson or signed_spearman')
    filter_name=config.get('filter','heat')
    if filter_name not in ('heat','tikhonov'): raise ValueError('filter must be heat or tikhonov')
    selection=config.get('tau_selection','manual')
    if selection not in ('manual','conditional_gcv'): raise ValueError('tau_selection must be manual or conditional_gcv')
    tau=number(config.get('tau',1),'tau')
    taus=config.get('taus',[0,.25,.5,1,2,4,8])
    if not isinstance(taus,list) or not 1<=len(taus)<=100: raise ValueError('taus must contain 1 to 100 values')
    taus=sorted(set([0.,tau]+[number(v,'taus') for v in taus]))
    if len(taus)>102: raise ValueError('Too many smoothing parameters')
    complete=np.isfinite(raw).all(axis=1)
    excluded_rows=[{'row_id':row_ids[i],'reason':'NONFINITE_OR_MISSING','traits':[trait_ids[j] for j in np.flatnonzero(~np.isfinite(raw[i]))]} for i in np.flatnonzero(~complete)]
    raw=raw[complete]
    retained_ids=[row_ids[i] for i in np.flatnonzero(complete)]
    if len(raw)<3: raise ValueError('At least three complete rows are needed; missing values are not imputed')
    means=np.mean(raw,axis=0);sd=np.std(raw,axis=0,ddof=1)
    if not np.isfinite(means).all() or not np.isfinite(sd).all(): raise ValueError('Matrix magnitude exceeds stable numeric arithmetic')
    constants=np.ptp(raw,axis=0)==0
    excluded_traits=[{'trait_id':trait_ids[j],'reason':'CONSTANT_IN_COMPLETE_ROWS','value':float(raw[0,j])} for j in np.flatnonzero(constants)]
    keep=~constants
    if np.sum(keep)<3: raise ValueError('At least three non-constant traits are needed after complete-row filtering')
    raw=raw[:,keep];means=means[keep];sd=sd[keep]
    traits=[trait_ids[j] for j in np.flatnonzero(keep)]
    if np.any(sd<=0): raise ValueError('Trait variation is below stable numeric precision')
    X=(raw-means)/sd if standardize=='zscore' else raw.copy()
    n,p=X.shape
    graph_values=rankdata(raw,axis=0,method='average') if graph=='signed_spearman' else raw
    W=np.corrcoef(graph_values,rowvar=False)
    if not np.isfinite(W).all(): raise ValueError('Trait correlations are not finite')
    W=np.clip((W+W.T)/2,-1,1);np.fill_diagonal(W,0)
    degrees=np.sum(np.abs(W),axis=1)
    L=np.diag(degrees)-W
    eigenvalues,U=np.linalg.eigh(L)
    numerical_tolerance=np.finfo(float).eps*max(1,p)*max(1.,float(np.max(np.abs(eigenvalues))))*32
    if float(eigenvalues.min()) < -numerical_tolerance: raise ValueError('Signed Laplacian failed the positive-semidefinite check')
    eigenvalues=np.maximum(eigenvalues,0)
    scale=float(eigenvalues[-1]);zero_graph=scale<=numerical_tolerance
    normalized=np.zeros_like(eigenvalues) if zero_graph else eigenvalues/scale
    Ln=np.zeros_like(L) if zero_graph else L/scale
    F=X@U
    reconstructed=F@U.T
    energy=float(np.sum(X*X));spectral_energy=np.sum(F*F,axis=0)
    if not math.isfinite(energy) or not np.isfinite(spectral_energy).all(): raise ValueError('Matrix energy exceeds stable numeric arithmetic; rescale the input')
    reconstruction_error=float(np.max(np.abs(reconstructed-X)))
    parseval_error=abs(energy-float(np.sum(spectral_energy)))/max(energy,1)
    roughness=np.maximum(np.einsum('ij,jk,ik->i',X,Ln,X),0)
    raw_roughness=roughness*scale if not zero_graph else roughness
    second=(X.T@X)/n
    node_energy=.5*(degrees*np.diag(second)+np.abs(W)@np.diag(second)-2*np.sum(W*second,axis=1))
    node_energy=np.maximum(node_energy,0)/(scale if not zero_graph else 1)
    bands=[]
    for j,lam in enumerate(eigenvalues):
        if not bands or abs(float(lam)-bands[-1]['eigenvalue_max'])>numerical_tolerance:
            bands.append({'start_index':j,'end_index':j,'dimension':1,'eigenvalue_min':float(lam),'eigenvalue_max':float(lam),'energy':float(spectral_energy[j])})
        else:
            band=bands[-1];band['end_index']=j;band['dimension']+=1;band['eigenvalue_max']=float(lam);band['energy']+=float(spectral_energy[j])
    for band in bands: band['energy_fraction']=band['energy']/energy if energy else 0
    curve=[]
    for tt in taus:
        h=gain(normalized,tt,filter_name)
        residual_energy=float(np.sum(spectral_energy*(1-h)**2))
        smooth_energy=float(np.sum(spectral_energy*h*h))
        smooth_roughness=float(np.sum(spectral_energy*h*h*normalized)/n)
        df=float(np.sum(h));denom=(1-df/p)**2
        gcv=residual_energy/(n*p)/denom if denom>np.finfo(float).eps**2 else None
        curve.append({'tau':tt,'residual_mean_square':residual_energy/(n*p),'relative_residual_energy':residual_energy/energy if energy else 0,'smooth_energy_fraction':smooth_energy/energy if energy else 0,'smooth_mean_roughness':smooth_roughness,'effective_df_per_row':df,'conditional_gcv':gcv,'gcv_status':'FINITE' if gcv is not None else 'IDENTITY_SMOOTHER_UNDEFINED'})
    if selection=='conditional_gcv':
        usable=[c for c in curve if c['conditional_gcv'] is not None and math.isfinite(c['conditional_gcv'])]
        if not usable: raise ValueError('Conditional GCV is undefined for every supplied smoothing value')
        tau=min(usable,key=lambda c:(c['conditional_gcv'],c['tau']))['tau']
    h=gain(normalized,tau,filter_name)
    smooth=(F*h)@U.T
    residual=X-smooth
    smooth_raw=smooth*sd+means if standardize=='zscore' else smooth
    residual_raw=raw-smooth_raw
    # Centre PCA even when graph filtering preserves original units.
    centered=X-X.mean(axis=0)
    pu,ps,pvt=np.linalg.svd(centered,full_matrices=False)
    pe=ps*ps;ptotal=float(pe.sum());scores=pu*ps
    preview=min(PREVIEW_ROWS,n)
    rows=[{'row_id':name,'energy':float(np.sum(X[i]**2)),'signed_roughness':float(roughness[i]),'signed_roughness_unscaled':float(raw_roughness[i]),'residual_rms':float(np.sqrt(np.mean(residual[i]**2))),'pc1':float(scores[i,0]),'pc2':float(scores[i,1]) if scores.shape[1]>1 else None} for i,name in enumerate(retained_ids)]
    for row in rows:
        row['rayleigh_quotient']=row['signed_roughness']/row['energy'] if row['energy']>0 else None
        row['rayleigh_quotient_unscaled']=row['signed_roughness_unscaled']/row['energy'] if row['energy']>0 else None
    nodes=[{'trait_id':name,'absolute_degree':float(degrees[j]),'positive_degree':float(np.sum(np.maximum(W[j],0))),'negative_degree':float(-np.sum(np.minimum(W[j],0))),'signed_roughness_contribution':float(node_energy[j]),'input_mean':float(means[j]),'input_sd':float(sd[j]),'pc1_loading':float(pvt[0,j]),'pc2_loading':float(pvt[1,j])} for j,name in enumerate(traits)]
    edges=[{'source':traits[j],'target':traits[k],'weight':float(W[j,k]),'absolute_weight':float(abs(W[j,k])),'sign':'positive' if W[j,k]>=0 else 'negative','complete_row_n':n} for j in range(p) for k in range(j+1,p) if W[j,k]!=0]
    selected_row=next(c for c in curve if c['tau']==tau)
    result={
      'schema':SCHEMA,'status':'complete','source':plain(payload.get('source',{})),
      'shape':{'input_rows':n0,'input_traits':p0,'rows':n,'traits':p,'preview_rows':preview},
      'config':{'standardize':standardize,'graph':graph,'filter':filter_name,'tau':tau,'tau_selection':selection,'taus':taus,'commensurate_scale_confirmed':config.get('commensurate_scale_confirmed') is True},
      'row_ids':retained_ids,'trait_ids':traits,'row_metrics':rows,
      'preprocessing':{'missing':'complete_rows','imputation':False,'constant_traits':'excluded_after_complete_rows','trait_means':means,'trait_sd_ddof1':sd,'graph_from':'current_complete_rows','correlation_scale':'average_ranks' if graph=='signed_spearman' else 'input_values','filter_scale':'column_zscores' if standardize=='zscore' else 'declared_commensurate_original_units','pca_centered':True},
      'exclusions':{'rows':excluded_rows,'traits':excluded_traits},
      'network':{'nodes':nodes,'edges':edges,'correlation':W,'laplacian':L,'normalized_laplacian':Ln,'lambda_max':scale,'zero_graph':zero_graph,'threshold_applied':False},
      'fourier':{'eigenvalues':eigenvalues,'normalized_eigenvalues':normalized,'basis':U,'coefficients_preview':F[:preview],'preview_row_ids':retained_ids[:preview],'spectrum':[{'index':j,'lambda':float(eigenvalues[j]),'normalized_lambda':float(normalized[j]),'energy':float(spectral_energy[j]),'energy_fraction':float(spectral_energy[j]/energy) if energy else 0} for j in range(p)],'bands':bands,'basis_interpretation':'Eigenvector signs and bases within repeated eigenvalues are not unique; band energy and filter outputs are invariant.','reconstruction_max_abs_error':reconstruction_error,'parseval_relative_error':parseval_error},
      'filters':{'curve':curve,'selected':{'tau':tau,'gains':h,'metrics':selected_row,'row_ids':retained_ids[:preview],'input_preview':X[:preview],'smooth_preview':smooth[:preview],'residual_preview':residual[:preview],'original_input_preview':raw[:preview],'original_smooth_preview':smooth_raw[:preview],'original_residual_preview':residual_raw[:preview]},'parameter_origin':'User-declared dimensionless exploration path; optional conditional GCV only chooses among supplied taus.','residual_interpretation':'Removed graph-frequency component at the selected tau; not an identified noise component or a recovered causal effect.','gcv_scope':'Conditional fixed-graph smoother score. The graph is estimated from these same rows; score is not independent predictive validation.'},
      'pca':{'spectrum':[{'component':j+1,'singular_value':float(ps[j]),'variance':float(pe[j]/(n-1)),'explained_fraction':float(pe[j]/ptotal) if ptotal else 0} for j in range(len(ps))],'trait_loadings':pvt.T,'scores_preview':scores[:preview,:min(10,len(ps))],'preview_row_ids':retained_ids[:preview]},
      'formulas':FORMULAS,'references':REFERENCES,
      'receipt':{'input_sha256':digest(payload),'computation':'explicit_matrix_signed_graph_spectral_filter','new_association_test':False,'new_candidate_rank':False,'new_posterior_fit':False,'numerical_tolerance':numerical_tolerance,'preview_row_cap':PREVIEW_ROWS,'full_matrices_exported':output_dir is not None,'sample_roughness_mean':float(np.mean(roughness)),'node_roughness_sum':float(node_energy.sum()),'filter_reconstruction_max_abs_error':float(np.max(np.abs(smooth+residual-X))),'original_scale_reconstruction_max_abs_error':float(np.max(np.abs(smooth_raw+residual_raw-raw)))}
    }
    result=plain(result)
    if output_dir is not None:
        out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
        def table(name,header,records):
            with (out/name).open('w',encoding='utf-8',newline='') as f:
                w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow(header);w.writerows(records)
        for name,matrix in [('input_retained.tsv',raw),('filter_input.tsv',X),('graph_smooth.tsv',smooth),('graph_residual.tsv',residual),('original_scale_smooth.tsv',smooth_raw),('original_scale_residual.tsv',residual_raw),('graph_fourier_coefficients.tsv',F)]:
            cols=traits if name!='graph_fourier_coefficients.tsv' else ['mode_'+str(j+1) for j in range(p)]
            table(name,['row_id']+cols,([rid]+matrix[i].tolist() for i,rid in enumerate(retained_ids)))
        table('correlation.tsv',['trait_id']+traits,([rid]+W[i].tolist() for i,rid in enumerate(traits)))
        table('graph_basis.tsv',['trait_id']+['mode_'+str(j+1) for j in range(p)],([rid]+U[i].tolist() for i,rid in enumerate(traits)))
        for name,records in [('network_edges.tsv',edges),('trait_metrics.tsv',nodes),('row_metrics.tsv',rows),('tau_curve.tsv',curve)]:
            headers=list(records[0]) if records else [];table(name,headers,([r.get(k) for k in headers] for r in records))
        table('pca_scores.tsv',['row_id']+['PC'+str(j+1) for j in range(len(ps))],([rid]+scores[i].tolist() for i,rid in enumerate(retained_ids)))
        table('pca_loadings.tsv',['trait_id']+['PC'+str(j+1) for j in range(len(ps))],([rid]+pvt[:,i].tolist() for i,rid in enumerate(traits)))
        (out/'input.json').write_text(json.dumps(plain(payload),ensure_ascii=False,allow_nan=False),encoding='utf-8')
        result['files']=[p.name for p in sorted(out.iterdir()) if p.is_file()]+['result.json']
        (out/'result.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    return result

def _native_entry():
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('input');parser.add_argument('output');args=parser.parse_args()
    from numeric_json import loads as load_scientific_json
    res=analyze(load_scientific_json(Path(args.input).read_text(encoding='utf-8-sig')),args.output)
    print(json.dumps({'status':res['status'],'shape':res['shape'],'receipt':res['receipt']},indent=2))

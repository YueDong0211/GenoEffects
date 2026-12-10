"""Gaussian multiple-trait kernel association for explicit marker sets.

Linear and burden kernels share null simulations. The omnibus probability is
calibrated jointly across both kernels, with phenotype covariance re-estimated
in every draw when it is estimated for the observed data. No OG is required.
"""
from __future__ import annotations

import copy
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import linalg, stats

from variant_set import _plain, _digest, _numeric, _ids, _number, _integer, _adjust

METHOD_ID = 'multitrait_set'
SCHEMA = 'oryvia.multitrait_set.v1'
PAYLOAD_KEYS = {'sample_ids', 'genotype', 'marker_ids', 'phenotypes', 'trait_ids', 'sets',
                'encoding', 'covariates', 'covariate_names', 'kinship', 'trait_units', 'provenance'}
CONFIG_KEYS = {'covariance_mode', 'trait_covariance', 'kinship_h2', 'marker_weights',
               'max_missing', 'null_resamples', 'seed', 'correction'}
LIMITS = {'samples': 1500, 'markers': 2048, 'traits': 12, 'sets': 64, 'set_size': 128,
          'cells': 1000000, 'covariates': 32, 'kinship_samples': 1000,
          'total_memberships': 2048, 'simulation_work': 200000000}
REFERENCES = [
    {'id': 'Dutta2019', 'title': 'Dutta et al. (2019). Multi-SKAT: General framework to test for rare-variant association with multiple phenotypes.',
     'doi': '10.1002/gepi.22156', 'url': 'https://pubmed.ncbi.nlm.nih.gov/30298564/',
     'supports': 'Multivariate kernel association, phenotype covariance and jointly calibrated kernel combinations. This implementation is not the native MultiSKAT package.'},
    {'id': 'Maity2012', 'title': 'Maity, Sullivan and Tzeng (2012). Multivariate phenotype association analysis by marker-set kernel machine regression.',
     'doi': '10.1002/gepi.21663', 'url': 'https://pubmed.ncbi.nlm.nih.gov/22899176/',
     'supports': 'Marker-set kernel association for correlated continuous phenotypes.'},
    {'id': 'Phipson2010', 'title': 'Phipson and Smyth (2010). Permutation P-values should never be zero.',
     'doi': '10.2202/1544-6115.1585', 'url': 'https://doi.org/10.2202/1544-6115.1585',
     'supports': 'Observed-plus-null counting with finite Monte Carlo probability resolution; simulations here are Gaussian null draws, not phenotype permutations.'},
    {'id': 'Holm1979', 'title': 'Holm (1979). A simple sequentially rejective multiple test procedure.',
     'url': 'https://www.jstor.org/stable/4615733', 'supports': 'Familywise correction across all requested set/kernel/omnibus hypotheses.'},
]
FORMULAS = [{'id': 'multiset.null',
  'latex': 'Y=C\\Gamma+E,\\quad E\\sim\\mathrm{MN}_{n,t}(0,\\Omega,\\Sigma),\\quad\\Omega=(1-h)I+hK_0',
  'meaning': 'Separable Gaussian row and trait covariance. h is explicitly fixed; no trait-specific heritability or '
             'binary/ordinal link is fitted.',
  'symbols': {'n,t,C,Gamma': 'n common complete samples, t=2..12 continuous traits, n by c full-rank '
                             'intercept/covariate design and c by t fixed coefficients. Covariates are '
                             'centered/scaled with ddof=0.',
              'Y,E': 'n by t measured trait matrix and Gaussian null errors; trait columns retain their supplied '
                     'original units.',
              'MN_(n,t)': 'Matrix-normal family with Cov(vec(E))=Sigma tensor Omega under column vectorization.',
              'Omega,K_0,h': 'n by n row covariance (1-h)I+h*K_0; K_0 normalized on retained samples. h is '
                             'explicitly fixed, shared across all traits, with no phenotype-specific REML fit.',
              'Sigma': 't by t positive-definite residual trait covariance, supplied in original units or estimated '
                       'under the null.'},
  'units': 'Omega is dimensionless; Sigma_lk has product of trait units U_l*U_k. Y column l and corresponding fitted '
           'means have U_l.',
  'assumptions': ['Separable Gaussian row/trait covariance with fixed full-rank covariate design and genotype panel.',
                  'Every selected trait/covariate is complete on the same rows; missing genotype is separately '
                  'mean-imputed.',
                  'No binary/ordinal link, trait-specific heritability, free cross-environment process or native '
                  'MultiSKAT equivalence is claimed.'],
  'reference_urls': ['https://doi.org/10.1002/gepi.22156', 'https://doi.org/10.1002/gepi.21663']},
 {'id': 'multiset.residual',
  'latex': 'P_C=I-C_w(C_w^TC_w)^{-1}C_w^T,\\quad R=P_CY_w,\\quad\\widehat\\Sigma=R^TR/(n-\\mathrm{rank}(C)),\\quad '
           'S=R\\widehat\\Sigma^{-1/2}',
  'meaning': 'An equivalent Cholesky whitening is used. Fixed supplied trait covariance can replace the estimated '
             'covariance.',
  'symbols': {'Y_w,C_w': 'Row-whitened phenotype and fixed-design matrices, using the same declared Omega for all '
                         'sets.',
              'P_C,R': 'n by n orthogonal nuisance projector and n by t phenotype residual matrix; QR evaluates the '
                       'projection.',
              'r': 'Residual dimension n-rank(C), also denoted residual_df in output; not the number of independent '
                   'outer folds.',
              'Sigma_hat': 'R^T R/r for null_estimated mode, or supplied positive-definite covariance for fixed '
                           'mode.',
              'S': 'n by t trait-whitened residuals. Code uses R*L_Sigma^-T for Sigma=L_Sigma L_Sigma^T, equivalent '
                   'in S*S^T to the symmetric inverse square-root notation.'},
  'units': 'R column l has U_l; Sigma_hat entries have U_l*U_k. S and its kernel quadratic statistics are '
           'dimensionless after trait whitening.',
  'assumptions': ['Residual trait covariance must be positive definite and sufficiently identified; no hidden '
                  'diagonal ridge repairs collinearity.',
                  'With estimated covariance, the statistic is invariant to invertible trait-unit/coordinate changes '
                  'under the stated matrix-normal null.',
                  'The same estimated-versus-fixed covariance rule is retained in the null simulations; an '
                  'outcome-estimated covariance is not falsely held known.'],
  'reference_urls': ['https://doi.org/10.1002/gepi.22156', 'https://doi.org/10.1002/gepi.21663']},
 {'id': 'multiset.kernels',
  'latex': 'Z=P_CG_w\\mathrm{diag}(a),\\quad K_L=ZZ^T/\\mathrm{tr}(ZZ^T),\\quad b=Z\\boldsymbol{1},\\quad '
           'K_B=bb^T/(b^Tb),\\quad Q_k=\\mathrm{tr}(S^TK_kS)',
  'meaning': 'Both kernels have trace one. Linear retains heterogeneous member directions; burden combines declared '
             'genotype directions before forming the kernel.',
  'symbols': {'G_w,a,Z': 'n by p_set row-whitened original carrier/dosage columns, nonnegative declared genotype '
                         'multipliers and nuisance-projected weighted columns. Default multipliers equal one; no '
                         'automatic allele flip.',
              'K_L': 'n by n linear kernel normalized by tr(Z Z^T), retaining separate member directions.',
              'b,K_B': 'n-vector Z*1 and n by n burden kernel b b^T/(b^T b), combining declared member directions '
                       'before squaring.',
              'S,Q_k': 'Trait-whitened n by t residuals and scalar tr(S^T K_k S) for k=linear or burden.',
              'trace': 'Both nondegenerate kernels have unit trace; this removes common kernel scale, not '
                       'confounding or upstream set selection.'},
  'units': 'Carrier/dosage counts, a, normalized kernels, S and Q are dimensionless. Original phenotype scales '
           'reappear only in the separate marginal slope outputs.',
  'assumptions': ['Sets and weights are predeclared and all selected traits use identical samples/covariates.',
                  'Zero-residual genotype or a cancelling burden produces an unresolved kernel; the predeclared '
                  'two-kernel omnibus is not replaced by a surviving kernel.',
                  'Linear/burden statistics measure association of a supplied set and do not give posterior member '
                  'inclusion or a causal mechanism.'],
  'reference_urls': ['https://doi.org/10.1002/gepi.22156', 'https://doi.org/10.1002/gepi.21663']},
 {'id': 'multiset.nullsim',
  'latex': 'E^{*(b)}_{ij}\\sim N(0,1),\\quad R^{*(b)}=P_CE^{*(b)},\\quad '
           'S^{*(b)}=R^{*(b)}[R^{*(b)T}R^{*(b)}/r]^{-1/2}',
  'meaning': 'Estimated trait covariance is re-estimated in every draw. With fixed covariance, R* already has '
             'whitened unit trait covariance and needs no re-estimation.',
  'symbols': {'b,B,E^*(b)': 'Simulation index, prespecified null_resamples B (99..9999) and independent '
                            'standard-normal n by t matrix.',
              'P_C,R^*(b)': 'Same fixed n by n nuisance projector and projected null draw, retaining the original '
                            'residual subspace.',
              'r,S^*(b)': 'n-rank(C) and trait-whitened null draw; estimated covariance is recomputed as R*^T R*/r '
                          'in every draw.',
              'fixed_mode': 'When trait covariance was supplied, draws are already in whitened trait coordinates and '
                            'no covariance is re-estimated.',
              'shared_draws': 'The same simulated residual matrix is used across both kernels and all declared sets, '
                              'preserving their null dependence.'},
  'units': 'Null draws and S* are dimensionless whitened coordinates. B controls attainable probability resolution, '
           'not study replication.',
  'assumptions': ['Gaussian matrix-normal null, correct fixed row covariance and fixed genotype/kernel design.',
                  'Estimated-covariance mode uses the nuisance-invariant statistic with unknown Sigma cancelled; '
                  'fixed mode conditions on a correct supplied Sigma.',
                  'Simulations are Gaussian null draws, not phenotype permutations, independent validation cohorts '
                  'or biological replicates.'],
  'reference_urls': ['https://doi.org/10.1002/gepi.22156',
                     'https://doi.org/10.1002/gepi.21663',
                     'https://doi.org/10.2202/1544-6115.1585']},
 {'id': 'multiset.omnibus',
  'latex': 'p_{ik}=\\frac{\\#\\{j:Q_{jk}\\geq Q_{ik}\\}}{B+1},\\quad m_i=\\min_k p_{ik},\\quad '
           'p_{\\mathrm{omnibus}}=\\frac{\\#\\{j:m_j\\leq m_0\\}}{B+1}',
  'meaning': 'Rows i=0,...,B include the observation and shared null draws. Conservative tied ranks and the same '
             'symmetric transform for every row calibrate the minimum across kernels.',
  'symbols': {'i,j,k': 'Observed/null row indices i,j in 0..B, with row zero observed; k indexes the two declared '
                       'linear and burden kernels.',
              'Q_ik,p_ik': 'Kernel statistic and conservative upper-tail rank among all B+1 rows, counting ties with '
                           '>=.',
              'm_i': 'Minimum of the two kernel ranks for each row, using the identical symmetric operation for '
                     'observed and null rows.',
              'p_omnibus': 'Conservative lower-tail rank of m_0 among all B+1 row minima, counting ties with <=.',
              'B,testing_family': 'Prespecified null draws with probability resolution 1/(B+1); across-set '
                                  'correction includes linear, burden and omnibus for every declared set (3*set_n), '
                                  'with unresolved members retained.'},
  'units': 'All ranks divided by B+1 and adjusted probabilities are dimensionless. The raw minimum rank is not the '
           'jointly calibrated omnibus P.',
  'assumptions': ['Observation and simulated statistics must be exchangeable under the stated fixed null and '
                  'covariance-whitening rule; no independence across kernels is required.',
                  'Both kernels must be estimable for the two-kernel omnibus; a degenerate one does not disappear '
                  'silently.',
                  'Default Holm addresses the reported 3*set_n family separately from the within-set min-rank '
                  'calibration; selection using the same outcomes is not automatically repaired.'],
  'reference_urls': ['https://doi.org/10.1002/gepi.22156', 'https://doi.org/10.2202/1544-6115.1585']},
 {'id': 'multiset.loo',
  'latex': '\\Delta_{jk}=Q_k(G)-Q_k(G_{-j}),\\quad\\widehat\\beta_{j\\ell}=z_j^Tr_\\ell/(z_j^Tz_j)',
  'meaning': 'Leave-one-member-out statistics renormalize the remaining kernel. GLS slopes use unweighted original '
             'genotype units and retain phenotype signs. These are descriptive contributions, not posterior or '
             'conditional causal effects.',
  'symbols': {'j,k,G,G_-j': 'Member j, kernel k, full eligible set genotype and that set with j removed; these G '
                            'symbols are set-restricted inputs.',
              'Delta_jk': 'Full minus leave-one-member-out statistic after recomputing the remaining kernel trace. '
                          'It may be negative and contributions do not sum to Q.',
              'z_j,r_l': 'n-vectors of unweighted original marker and original-unit trait l after row whitening and '
                         'the same nuisance projection; distinct from weighted Z and trait-whitened S.',
              'beta_hat_jl': 'Separate marginal GLS slope z_j^T r_l/(z_j^T z_j), unadjusted for other markers.',
              'no_remaining_kernel': 'If removal leaves no estimable kernel, its statistic and contribution are '
                                     'unavailable rather than assigned zero.'},
  'units': 'Delta is dimensionless; beta_jl has U_l per original dosage unit or carrier contrast and retains the '
           'supplied effect direction.',
  'assumptions': ['LOO uses the same eligible panel, row/trait whitening and nuisance design; membership sensitivity '
                  'is descriptive.',
                  'The slope denominator must be positive, and slopes are not joint coefficients or individually '
                  'calibrated member tests.',
                  'Correlated members can share a signal; these outputs do not infer causal attribution, posterior '
                  'inclusion or evolutionary history.'],
  'reference_urls': ['https://doi.org/10.1002/gepi.22156', 'https://doi.org/10.1002/gepi.21663']}]


def _settings(config, ids, t, has_K):
    config = {} if config is None else config
    if not isinstance(config, dict) or set(config)-CONFIG_KEYS: raise ValueError('Unknown multitrait_set config fields')
    cfg = {'covariance_mode': config.get('covariance_mode', 'null_estimated'),
           'trait_covariance': config.get('trait_covariance'),
           'kinship_h2': _number(config.get('kinship_h2', 0), 'kinship_h2', 0, 1-1e-6),
           'marker_weights': config.get('marker_weights'),
           'max_missing': _number(config.get('max_missing', .15), 'max_missing', 0, .99),
           'null_resamples': _integer(config.get('null_resamples', 999), 'null_resamples', 99, 9999),
           'seed': _integer(config.get('seed', 20261022), 'seed', 0, 2**32-1),
           'correction': config.get('correction', 'holm')}
    if cfg['covariance_mode'] not in ('null_estimated', 'fixed'): raise ValueError('covariance_mode must be null_estimated or fixed')
    if cfg['correction'] not in ('holm', 'bonferroni', 'bh', 'by'): raise ValueError('Unknown correction')
    if has_K and 'kinship_h2' not in config: raise ValueError('Supplied kinship requires an explicit fixed kinship_h2')
    if not has_K and cfg['kinship_h2'] != 0: raise ValueError('kinship_h2 requires kinship')
    covariance = None
    if cfg['covariance_mode'] == 'fixed':
        covariance = _numeric(cfg['trait_covariance'], (t,t), 'trait_covariance', False)
        _covariance_cholesky(covariance)
    elif cfg['trait_covariance'] is not None: raise ValueError('trait_covariance requires covariance_mode=fixed')
    if cfg['marker_weights'] is None: cfg['marker_weights'] = {mid: 1. for mid in ids}
    elif not isinstance(cfg['marker_weights'], dict) or set(cfg['marker_weights']) != set(ids): raise ValueError('marker_weights must map all marker IDs exactly')
    else: cfg['marker_weights'] = {mid: _number(cfg['marker_weights'][mid], 'marker weight', 0, 10000) for mid in ids}
    if not any(cfg['marker_weights'].values()): raise ValueError('At least one marker weight must be positive')
    return cfg, covariance


def _covariance_cholesky(matrix):
    scale = max(float(np.max(np.abs(matrix))), 1e-100)
    if np.max(np.abs(matrix-matrix.T)) > 1e-10*scale: raise ValueError('Trait covariance must be symmetric')
    diag = np.diag(matrix)
    if np.any(diag <= 0): raise ValueError('Traits require positive residual variance')
    root_diag = np.sqrt(diag)
    correlation = matrix/root_diag[:,None]/root_diag[None,:]; ev = linalg.eigvalsh(correlation)
    if ev[0] <= np.finfo(float).eps*len(ev)*64*ev[-1]: raise ValueError('Trait covariance is singular or numerically unidentifiable')
    try: return linalg.cholesky((matrix+matrix.T)/2, lower=True)
    except linalg.LinAlgError as exc: raise ValueError('Trait covariance must be positive definite') from exc


def _validated(payload, config):
    if not isinstance(payload, dict) or set(payload)-PAYLOAD_KEYS: raise ValueError('Unknown multitrait_set payload fields')
    ids, mids, tids = payload.get('sample_ids'), payload.get('marker_ids'), payload.get('trait_ids')
    if not isinstance(ids, list) or not 12 <= len(ids) <= LIMITS['samples']: raise ValueError('Provide 12 to 1500 original samples')
    if not isinstance(mids, list) or not 1 <= len(mids) <= LIMITS['markers']: raise ValueError('Provide 1 to 2048 marker IDs')
    if not isinstance(tids, list) or not 2 <= len(tids) <= LIMITS['traits']: raise ValueError('Provide 2 to 12 continuous trait IDs')
    n,p,t = len(ids),len(mids),len(tids)
    if n*p > LIMITS['cells']: raise ValueError('Genotype exceeds 1000000 cells')
    ids = _ids(ids,n,'sample_ids'); mids = _ids(mids,p,'marker_ids'); tids = _ids(tids,t,'trait_ids')
    encoding = payload.get('encoding')
    if encoding not in ('carrier','dosage'): raise ValueError('Explicit encoding must be carrier or dosage')
    G = _numeric(payload.get('genotype'),(n,p),'genotype'); Y = _numeric(payload.get('phenotypes'),(n,t),'phenotypes')
    observed = G[np.isfinite(G)]
    if encoding == 'carrier' and not np.isin(observed,[0.,1.]).all(): raise ValueError('Carrier matrix must contain only 0/1 or null')
    if encoding == 'dosage' and np.any((observed < 0)|(observed > 2)): raise ValueError('Dosage matrix must be in [0,2]')
    names = payload.get('covariate_names',[])
    if not isinstance(names,list) or len(names) > LIMITS['covariates']: raise ValueError('Provide at most 32 named covariates')
    names = _ids(names,len(names),'covariate_names')
    if any(v.lower()=='intercept' for v in names): raise ValueError('Intercept is added automatically')
    C = _numeric(payload.get('covariates',[[] for _ in ids]),(n,len(names)),'covariates')
    sets = payload.get('sets'); memberships=[]; setids=[]; lookup={v:i for i,v in enumerate(mids)}
    if not isinstance(sets,list) or not 1 <= len(sets) <= LIMITS['sets']: raise ValueError('Provide 1 to 64 explicitly declared sets')
    for row in sets:
        if not isinstance(row,dict) or set(row)!={'set_id','marker_ids'}: raise ValueError('Each set requires exactly set_id and marker_ids')
        sid=row['set_id']; members=row['marker_ids'];_ids([sid],1,'set_id')
        if sid in setids: raise ValueError('Duplicate set IDs')
        if not isinstance(members,list) or not 1 <= len(members) <= LIMITS['set_size']: raise ValueError('A set requires 1 to 128 marker IDs')
        _ids(members,len(members),'set marker_ids')
        if any(mid not in lookup for mid in members): raise ValueError('Unknown set member ID')
        setids.append(sid);memberships.append([lookup[mid] for mid in members])
    if sum(map(len,memberships)) > LIMITS['total_memberships']: raise ValueError('Too many total declared set memberships')
    K=None;kinfo={'provided':False}
    if payload.get('kinship') is not None:
        if n > LIMITS['kinship_samples']: raise ValueError('Dense kinship supports at most 1000 original samples')
        K=_numeric(payload['kinship'],(n,n),'kinship',False);scale=max(float(np.max(np.abs(K))),1e-100)
        if np.max(np.abs(K-K.T)) > 1e-10*scale: raise ValueError('Kinship must be symmetric in original sample order')
        K=(K+K.T)/2;ev,U=linalg.eigh(K);tol=np.finfo(float).eps*n*max(abs(ev[0]),abs(ev[-1]),1e-100)*64
        if ev[0] < -tol or np.trace(K) <= 0: raise ValueError('Kinship must be PSD with positive mean diagonal')
        if np.any(ev < 0):K=(U*np.maximum(ev,0))@U.T
        kinfo={'provided':True,'minimum_input_eigenvalue':float(ev[0]),'roundoff_eigenvalues_clipped':bool(np.any(ev<0)),'alignment':'Original sample_ids order'}
    cfg,covariance=_settings(config,mids,t,K is not None)
    complete=np.isfinite(Y).all(axis=1)&np.isfinite(C).all(axis=1)
    excluded=[{'sample_id':s,'reason':'missing_selected_phenotype' if not np.isfinite(Y[i]).all() else 'missing_covariate'} for i,s in enumerate(ids) if not complete[i]]
    used=int(complete.sum());df=used-len(names)-1
    if df < max(5,t+2): raise ValueError('Insufficient complete-case residual degrees of freedom for trait covariance')
    G,Y,C=G[complete],Y[complete],C[complete];center=C.mean(axis=0);scale=C.std(axis=0)
    if np.any(scale==0):raise ValueError('Remove constant covariates; intercept is automatic')
    D=np.column_stack((np.ones(used),(C-center)/scale));singular=linalg.svdvals(D)
    if singular[-1] <= np.finfo(float).eps*max(D.shape)*64*singular[0]:raise ValueError('Covariate design is rank deficient')
    if K is not None:
        K=K[np.ix_(complete,complete)];diag=float(np.trace(K)/used)
        if diag<=0:raise ValueError('Analysis-sample kinship diagonal is zero')
        K/=diag;kinfo['analysis_mean_diagonal_before_normalization']=diag
    units=payload.get('trait_units',{tid:'original trait unit' for tid in tids})
    if not isinstance(units,dict) or set(units)!=set(tids) or any(not isinstance(v,str) or not v.strip() for v in units.values()):raise ValueError('trait_units must map every trait ID to a nonempty unit')
    work=cfg['null_resamples']*(used*t*(D.shape[1]+p+t)+sum(map(len,memberships))*t)
    if work > LIMITS['simulation_work']:raise ValueError('Joint null simulation exceeds its work budget')
    if used*sum(len(m)**2 for m in memberships)>LIMITS['simulation_work']:raise ValueError('Leave-one-member-out kernel preparation exceeds its work budget')
    provenance=payload.get('provenance',{})
    if not isinstance(provenance,(dict,str)):raise ValueError('provenance must be a source object or description')
    _digest(payload)
    return {'raw_ids':ids,'ids':[s for s,keep in zip(ids,complete) if keep],'mids':mids,'tids':tids,
            'G':G,'Y':Y,'D':D,'K':K,'kinship':kinfo,'config':cfg,'covariance':covariance,
            'setids':setids,'memberships':memberships,'excluded':excluded,'names':names,
            'covariate_center':center,'covariate_scale':scale,'units':units,'encoding':encoding,
            'provenance':copy.deepcopy(provenance),'df':df,'work':work}


def validate_input(payload,config=None):
    d=_validated(payload,config)
    return {'valid':True,'method_id':METHOD_ID,'sample_n':len(d['ids']),'marker_n':len(d['mids']),
            'trait_n':len(d['tids']),'set_n':len(d['setids']),'config':d['config']}


def _trait_whiten(residual,df,covariance=None):
    covariance=residual.T@residual/df if covariance is None else covariance
    root=_covariance_cholesky(covariance)
    return linalg.solve_triangular(root,residual.T,lower=True).T,covariance


def joint_rank_probabilities(observed,simulated):
    """Conservative, exchangeable observation-plus-null min-rank calibration."""
    values=np.vstack((observed,simulated))
    if values.ndim!=2 or values.shape[1]!=2 or not np.isfinite(values).all():raise ValueError('Two finite kernel statistics are required per null draw')
    probabilities=np.column_stack([stats.rankdata(-values[:,k],method='max')/len(values) for k in range(2)])
    minimum=probabilities.min(axis=1)
    omnibus=float(np.count_nonzero(minimum<=minimum[0])/len(values))
    return {'linear':float(probabilities[0,0]),'burden':float(probabilities[0,1]),'omnibus':omnibus,
            'unadjusted_minimum':float(minimum[0]),'null_minimum_ranks':minimum[1:].tolist()}


def _statistics(Z,S,tolerance):
    trace=float(np.sum(Z*Z));b=Z.sum(axis=1);btrace=float(b@b)
    linear=float(np.sum((Z.T@S)**2)/trace) if trace>tolerance else None
    burden=float(np.sum((b@S)**2)/btrace) if btrace>tolerance*max(1,Z.shape[1]) else None
    return linear,burden,trace,btrace


def analyze(payload,config=None,outdir=None):
    d=_validated(payload,config);before=_digest(payload);cfg=d['config'];n,t=d['Y'].shape;G=d['G'].copy();qc=[];eligible=np.ones(G.shape[1],dtype=bool)
    for j,mid in enumerate(d['mids']):
        col=G[:,j];seen=np.isfinite(col);count=int(seen.sum());reasons=[];mean=float(col[seen].mean()) if count else None;missing=1-count/n
        if not count:reasons.append('all_missing')
        if missing>cfg['max_missing']:reasons.append('missing_fraction_exceeds_declared_cutoff')
        if count and np.ptp(col[seen])<=np.finfo(float).eps*16:reasons.append('no_observed_genotype_variation')
        weight=cfg['marker_weights'][mid]
        if weight==0:reasons.append('zero_weight')
        col[~seen]=mean if mean is not None else 0.;G[:,j]=col;eligible[j]=not bool(reasons)
        qc.append({'marker_id':mid,'encoding':d['encoding'],'observed_n':count,'missing_n':n-count,'missing_fraction':missing,
                   'observed_mean_and_imputed_value':mean,'weight':weight,'included':not bool(reasons),'exclusion_reasons':reasons,'automatic_allele_flip':False})
    D,Y=d['D'],d['Y']
    if d['K'] is not None:
        ev,U=linalg.eigh(d['K']);v=1-cfg['kinship_h2']+cfg['kinship_h2']*np.maximum(ev,0)
        wD=(U.T@D)/np.sqrt(v[:,None]);wY=(U.T@Y)/np.sqrt(v[:,None]);wG=(U.T@G)/np.sqrt(v[:,None])
    else:wD,wY,wG=D,Y,G
    basis,_=linalg.qr(wD,mode='economic');R=wY-basis@(basis.T@wY);rawZ=wG-basis@(basis.T@wG)
    S,covariance=_trait_whiten(R,d['df'],d['covariance']);weights=np.array([cfg['marker_weights'][mid] for mid in d['mids']]);Z=rawZ*weights
    tolerances=np.sum((wG*weights)**2,axis=0)*np.finfo(float).eps*max(wG.shape)*64
    for j in range(len(qc)):
        if eligible[j] and np.sum(Z[:,j]**2)<=tolerances[j]:
            eligible[j]=False;qc[j]['included']=False;qc[j]['exclusion_reasons'].append('genotype_explained_by_covariates')
    prepared=[];memberships=[];loo=[];directions=[]
    for sid,members in zip(d['setids'],d['memberships']):
        use=[j for j in members if eligible[j]];local=Z[:,use];tol=max(float(tolerances[use].sum()),np.finfo(float).tiny)
        scores=_statistics(local,S,tol);prepared.append({'set_id':sid,'indices':use,'tolerance':tol,'observed':scores[:2],
                                                       'linear_trace':scores[2],'burden_trace':scores[3]})
        for j in members:memberships.append({'set_id':sid,'marker_id':d['mids'][j],'included':bool(eligible[j]),'exclusion_reasons':qc[j]['exclusion_reasons']})
        member_scores=local.T@S;column_norms=np.sum(local*local,axis=0);burden=local.sum(axis=1)
        burden_cross=local.T@burden;total_score=member_scores.sum(axis=0);linear_numerator=float(np.sum(member_scores**2))
        for pos,j in enumerate(use):
            remaining_linear_trace=scores[2]-column_norms[pos]
            remaining_burden_trace=scores[3]-2*burden_cross[pos]+column_norms[pos]
            rest=(float((linear_numerator-np.sum(member_scores[pos]**2))/remaining_linear_trace) if remaining_linear_trace>tol else None,
                  float(np.sum((total_score-member_scores[pos])**2)/remaining_burden_trace) if remaining_burden_trace>tol*max(1,len(use)-1) else None)
            for k,kernel in enumerate(['linear','burden']):
                loo.append({'set_id':sid,'marker_id':d['mids'][j],'kernel':kernel,'full_statistic':scores[k],
                            'without_member_statistic':rest[k],'difference':scores[k]-rest[k] if scores[k] is not None and rest[k] is not None else None,
                            'scope':'Descriptive kernel change after renormalizing remaining members; may be negative.'})
            denominator=float(rawZ[:,j]@rawZ[:,j]);slopes=rawZ[:,j]@R/denominator
            for k,tid in enumerate(d['tids']):
                value=float(slopes[k]);directions.append({'set_id':sid,'marker_id':d['mids'][j],'trait_id':tid,
                    'covariate_adjusted_marginal_slope':value,'direction':'positive' if value>0 else 'negative' if value<0 else 'zero',
                    'unit':d['units'][tid]+' per '+('carrier contrast' if d['encoding']=='carrier' else 'dosage unit'),
                    'scope':'Separate marginal GLS slope; not adjusted for other markers and not a causal effect.'})
    B=cfg['null_resamples'];rng=np.random.default_rng(cfg['seed']);simulations=np.zeros((B,len(prepared),2))
    covariance_reestimated=cfg['covariance_mode']=='null_estimated'
    for iteration in range(B):
        E=rng.normal(size=(n,t));E-=basis@(basis.T@E)
        E,_=_trait_whiten(E,d['df']) if covariance_reestimated else (E,None)
        all_scores=Z.T@E
        for j,item in enumerate(prepared):
            idx=item['indices'];score=all_scores[idx];trace=item['linear_trace'];btrace=item['burden_trace']
            simulations[iteration,j,0]=float(np.sum(score**2)/trace) if item['observed'][0] is not None else 0.
            simulations[iteration,j,1]=float(np.sum(score.sum(axis=0)**2)/btrace) if item['observed'][1] is not None else 0.
    rows=[];calibration=[]
    for j,item in enumerate(prepared):
        observed=item['observed'];valid=[v is not None for v in observed]
        if all(valid):p=joint_rank_probabilities(observed,simulations[:,j,:])
        else:
            # A degenerate kernel is not silently replaced by the other one.
            p={key:None for key in ['linear','burden','omnibus','unadjusted_minimum']}
            for k,key in enumerate(['linear','burden']):
                if valid[k]:p[key]=float((1+np.count_nonzero(simulations[:,j,k]>=observed[k]*(1-1e-12)))/(B+1))
        for k,key in enumerate(['linear','burden','omnibus']):
            rows.append({'set_id':item['set_id'],'test':key,'status':'ok' if p[key] is not None else 'no_estimable_kernel',
                         'statistic':observed[k] if k<2 else p['unadjusted_minimum'],
                         'statistic_definition':'unit-trace kernel quadratic form' if k<2 else 'minimum conservative kernel tail rank before joint calibration',
                         'pvalue':p[key],'pvalue_adjusted':None,'correction':cfg['correction'],'testing_family_n':3*len(prepared),
                         'sample_n':n,'trait_n':t,'used_member_n':len(item['indices']),'null_resamples':B,
                         'calibration':'Gaussian residual-space joint null simulation'})
        calibration.append({'set_id':item['set_id'],'minimum_resolvable_p':1/(B+1),'seed':cfg['seed'],
                            'null_resamples':B,'shared_draws_across_kernels_and_sets':True,'trait_covariance_reestimated_each_draw':covariance_reestimated,
                            'unadjusted_minimum_kernel_p':p['unadjusted_minimum'],'jointly_calibrated_omnibus_p':p['omnibus'],
                            'linear_null_mean':float(simulations[:,j,0].mean()) if valid[0] else None,
                            'burden_null_mean':float(simulations[:,j,1].mean()) if valid[1] else None})
    for row,p in zip(rows,_adjust([row['pvalue'] for row in rows],cfg['correction'])):row['pvalue_adjusted']=p
    nulltable=[{'sample_id':sid,**{tid:float(value) for tid,value in zip(d['tids'],row)}} for sid,row in zip(d['ids'],d['Y'])]
    result={'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete' if all(row['pvalue'] is not None for row in rows) else 'partial','rows':rows,
            'summary':{'sample_n':n,'source_sample_n':len(d['raw_ids']),'excluded_sample_n':len(d['excluded']),'trait_n':t,
                       'marker_n':len(d['mids']),'eligible_marker_n':int(eligible.sum()),'set_n':len(prepared),
                       'testing_family_n':len(rows),'encoding':d['encoding'],'trait_ids':d['tids'],'kinship_h2':cfg['kinship_h2'],
                       'minimum_resolvable_p':1/(B+1)},'config':cfg,'formulas':FORMULAS,'references':REFERENCES,
            'tables':{'set_tests':rows,'marker_qc':qc,'set_memberships':memberships,'leave_one_member_out':loo,
                      'trait_directions':directions,'null_calibration':calibration,'excluded_samples':d['excluded'],'analysis_observations':nulltable},
            'diagnostics':{'source_sample_ids':d['raw_ids'],'analysis_sample_ids':d['ids'],'kinship':d['kinship'],
                'null_design_rank':D.shape[1],'residual_df':d['df'],'trait_covariance':covariance,'trait_covariance_source':cfg['covariance_mode'],
                'covariate_names':['intercept']+d['names'],'covariate_center':d['covariate_center'],'covariate_scale':d['covariate_scale'],
                'trait_units':d['units'],'simulation_work':d['work'],'limits':LIMITS,
                'null_simulation_sha256':_digest(simulations.tolist()),'trait_covariance_reestimated_each_draw':covariance_reestimated},
            'parameter_origin':{'covariance_mode':'Prespecified supplied trait covariance or null residual covariance; the same estimation rule is applied to every null draw.',
                'kinship_h2':'Explicit fixed row-covariance fraction; no phenotype-specific variance component is estimated.',
                'marker_weights':'Declared exact-ID nonnegative genotype multipliers; default equal weights. No phenotype-driven weight optimization.',
                'max_missing':'Declared QC inclusion threshold before kernel construction; remaining missing genotypes use observed means.',
                'null_resamples':'Prespecified Gaussian null draws and finite Monte Carlo resolution; no significance-dependent stopping.',
                'correction':'One family contains linear, burden and omnibus for every declared set, including unresolved members.'},
            'scope':'Explicit marker-set association with multiple continuous Gaussian phenotypes under separable covariance. Sets may be genes, regions, orthogroups or user lists; no OG requirement. Not the native MultiSKAT implementation. LOO and signed marginal slopes are descriptive, not posterior membership, evolution or causal effects.',
            'provenance':{'input_sha256':before,'input_unchanged':True,'analysis_sample_ids_sha256':_digest(d['ids']),
                'source':d['provenance'],'membership_definition':'Exact declared marker IDs; no inferred group or OG assignment.',
                'genotype_handling':'Original carrier/dosage direction retained; pooled complete-case observed-mean imputation; no automatic allele flips.',
                'testing_family':'Three reported tests per declared set. Unknown or failed members retain their place in correction.',
                'null_method':'Whiten fixed host covariance, remove fixed covariate subspace, generate independent Gaussian columns in the same residual space; repeat trait-covariance estimation when used.'}}
    if _digest(payload)!=before:raise AssertionError('Source input modified')
    result=_plain(result);json.dumps(result,allow_nan=False)
    if outdir is not None:
        folder=Path(outdir);folder.mkdir(parents=True,exist_ok=True)
        (folder/'multitrait_set.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
        for name,records in result['tables'].items():
            columns=list(dict.fromkeys(k for row in records for k in row))
            with (folder/(name+'.tsv')).open('w',encoding='utf8',newline='') as handle:
                writer=csv.writer(handle,delimiter='\t',lineterminator='\n');writer.writerow(columns)
                def cell(v):
                    if isinstance(v,(list,dict)):return json.dumps(v,ensure_ascii=False)
                    if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@')):return "'"+v
                    return v
                writer.writerows([cell(row.get(k)) for k in columns] for row in records)
    return result


def example():
    rng=np.random.default_rng(20261024);n=72;G=rng.binomial(1,[.20,.35,.15,.45],size=(n,4)).astype(float);G[3,1]=np.nan
    c=rng.normal(size=n);errors=rng.normal(size=(n,3))@np.array([[1.,.3,.1],[0.,1.,.2],[0.,0.,.8]])
    Y=errors+c[:,None]*[.2,.1,-.15]+G[:,0,None]*[.5,-.3,.1]+np.nan_to_num(G[:,1,None])*[-.15,.1,.25]
    mids=[f'synthetic_marker_{i+1}' for i in range(4)];tids=['synthetic_trait_A','synthetic_trait_B','synthetic_trait_C']
    return {'method_id':METHOD_ID,'payload':{'sample_ids':[f'synthetic_{i+1:03d}' for i in range(n)],
            'genotype':[[None if not math.isfinite(v) else float(v) for v in row] for row in G],'marker_ids':mids,
            'phenotypes':Y.tolist(),'trait_ids':tids,'sets':[{'set_id':'synthetic_user_set','marker_ids':mids[:3]},
                {'set_id':'synthetic_gene_region','marker_ids':mids[2:]}],'encoding':'carrier','covariates':c[:,None].tolist(),
            'covariate_names':['baseline'],'trait_units':{tid:'synthetic unit' for tid in tids},
            'provenance':{'source':'Declared synthetic example; no study data; no orthogroup requirement'}},
            'config':{'covariance_mode':'null_estimated','kinship_h2':0.,'max_missing':.15,'null_resamples':199,
                      'seed':20261022,'correction':'holm'},'synthetic':True}

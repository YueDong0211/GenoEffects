"""Residual, orthogonal-score and generated-regressor diagnostics.

Natural-population records remain individual observations. These diagnostics
never certify no unmeasured confounding or turn fitted residuals into truth.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import linalg
from numeric_json import loads as scientific_json_loads, finite_scalar

METHOD_ID = 'inference_diagnostics'
SCHEMA = 'oryvia.inference_diagnostics.v1'
PAYLOAD_KEYS = {'sample_ids', 'outcome', 'design', 'design_names', 'observation_covariance',
                'exposure', 'nuisance_exposure', 'nuisance_outcome', 'oracle_exposure',
                'oracle_outcome', 'reference_effect', 'fold_ids', 'training_ids_by_fold',
                'dependence_ids', 'instruments', 'covariates', 'unit', 'provenance'}
CONFIG_KEYS = {'kind', 'independent_units_confirmed', 'known_covariance', 'include_covariance'}
LIMITS = {'max_rows': 20000, 'max_columns': 128, 'max_covariance_rows': 2048,
          'max_cells': 2000000, 'max_work': 100000000}
REFERENCES = [
    {'title': 'Double/debiased machine learning for treatment and structural parameters',
     'url': 'https://arxiv.org/abs/1608.00060', 'supports': 'Orthogonal scores, cross-fitting and explicit nuisance-rate conditions.'},
    {'title': 'What Is Backward Error?', 'url': 'https://nhigham.com/2020/03/25/what-is-backward-error/',
     'supports': 'An equation residual differs from solution error and statistical uncertainty.'},
    {'title': 'Control Functions and Related Methods',
     'url': 'https://users.nber.org/~confer/2007/si2007/WNE/lect_6_controlfuncs.pdf',
     'supports': 'Control-function structural conditions; joint finite-dimensional estimating equations derived explicitly here.'},
    {'title': 'Linear regression: projection geometry and residual covariance',
     'url': 'https://www.stat.cmu.edu/~larry/%3Dstat401/lecture-22.pdf',
     'supports': 'Fixed-design residual covariance sigma squared times (I-H).'},
]
FORMULAS = [
    {'id': 'R.02', 'latex': r'r_{\mathrm{OLS}}=(I-H_D)y,\quad\widetilde r=(I-H_{\widetilde D})L^{-1}y,\quad r_{\mathrm{GLS}}=L\widetilde r,\quad\operatorname{Cov}(\widetilde r)=I-H_{\widetilde D}',
     'meaning': 'OLS uses the raw Euclidean projector. GLS uses the whitened design and maps the residual back by L. The whitened covariance identity requires known SPD observation covariance and fixed design. Estimated scale is separately labelled.'},
    {'id': 'R.06', 'latex': r'\Delta\psi=-ve_\ell+\theta ve_m-e_m\xi+e_me_\ell-\theta e_m^2',
     'meaning': 'Exact algebra when oracle nuisance values and a reference effect are actually supplied.'},
    {'id': 'R.07', 'latex': r'|P_n(e_me_\ell-\theta e_m^2)|\le\|e_m\|_{n,2}(\|e_\ell\|_{n,2}+|\theta|\|e_m\|_{n,2})',
     'meaning': 'Finite empirical bound; it is not certification of an asymptotic population rate.'},
    {'id': 'R.19', 'latex': r'g_i=(H_i v_i,\ X_i(Y_i-X_i^Tb))^T,\quad V=N^{-1}A^{-1}BA^{-T}',
     'meaning': 'Full first/second-stage sandwich for a fixed linear control function with IID records and valid structural conditions.'},
]
FORMULAS[0].update(symbols={'y':'N-vector of outcomes','D':'fixed N-by-p design','H_D':'D D+ raw orthogonal projector',
    'H_tildeD':'tildeD tildeD+ whitened orthogonal projector, tildeD=L^-1 D',
    'r_OLS,r_GLS':'raw residuals for the respective Euclidean and generalized least-squares fits',
    'Omega,L':'supplied N-by-N SPD observation covariance and lower Cholesky factor, Omega=L L^T','tilde':'Cholesky whitening by L^-1'},
    units='Residuals retain outcome units; whitened residuals and covariance are dimensionless for known observation covariance.',
    assumptions=['Fixed design and Cov(y)=Omega for the exact covariance identity. OLS estimated scale is a working plug-in.',
                 'Projection orthogonality is not an independence or no-confounding test.'],reference_urls=[REFERENCES[3]['url']])
FORMULAS[1].update(symbols={'T,Y,C':'exposure, outcome, and conditioning covariates',
    'm(C),ell(C)':'true conditional means E(T|C), E(Y|C)', 'v':'T-m(C)','xi':'Y-ell(C)-theta*v',
    'e_m,e_ell':'estimated nuisance minus true nuisance','theta':'explicit supplied reference effect, outcome units per exposure unit',
    'Delta_psi':'estimated-nuisance score minus true-nuisance score at the same theta'},
    units='Each score term has exposure-unit times outcome-unit.',
    assumptions=['Exact algebra for supplied oracle values, typically only available in simulations.',
                 'Oracle nuisance values and their population convergence rate cannot be inferred from a successful residual diagnostic.'],
    reference_urls=[REFERENCES[0]['url']])
FORMULAS[2].update(symbols={'P_n':'arithmetic mean over the supplied evaluation observations',
    '||e||_(n,2)':'sqrt(P_n e^2)','theta':'same supplied reference effect as R.06'},
    units='Exposure-unit times outcome-unit; no dimensionless scientific threshold is implied.',
    assumptions=['Finite empirical Cauchy--Schwarz inequality. Replacing the empirical mean by a population expectation needs separate sampling assumptions.',
                 'The inequality is not a test of the small-o nuisance-rate condition needed for DML asymptotics.'],reference_urls=[REFERENCES[0]['url']])
FORMULAS[3].update(symbols={'H_i':'excluded instruments, intercept and covariates for individual i','pi':'first-stage least-squares coefficients',
    'v_i':'T_i-H_i^T pi','X_i':'(T_i, intercept, covariates, v_i)', 'b':'second-stage coefficients including scalar control coefficient lambda',
    'g_i':'stacked first- and second-stage estimating moments','A':'empirical mean Jacobian d g_i / d (pi,b)',
    'B':'empirical mean g_i g_i^T','N':'number of independent individuals'},
    units='Covariance entries have the product of the corresponding parameter units.',
    assumptions=['Fixed finite-dimensional linear control-function model; full-rank first/second-stage designs.',
                 'Independent observations and adequate moments for the sandwich asymptotic approximation.',
                 'Instrument exclusion and E(u|v,Z,C)=lambda*v+g(C) are structural assumptions, not verified by these tests.'],
    reference_urls=[REFERENCES[2]['url']])

FORMULAS.append({'id':'R.03','latex':r's=a\sqrt{\frac{\sum_i(r_i/a)^2}{n-\operatorname{rank}(D)}},\quad z_i=\frac{r_i/s}{\sqrt{1-h_i}},\quad a=\max_i|r_i|',
    'meaning':'The residual SD is evaluated before its square. Unit rescaling must not turn nonzero uncertainty into exact zero. For a=0 use s=0; no standardized residual is defined then.',
    'symbols':{'r_i':'OLS residual on the working outcome scale','D':'fixed design matrix','n':'number of admitted observations',
               'h_i':'diagonal leverage of the orthogonal projection onto D','s':'estimated residual standard deviation, not variance',
               'a':'numerical scale computed from residuals; not a tuned scientific parameter','z_i':'internally standardized residual, defined only when s>0 and h_i<1'},
    'units':'s and r use outcome units; z and leverage are dimensionless. s squared and residual covariance use squared outcome units.',
    'assumptions':['Positive residual degrees of freedom for the estimated homoskedastic scale. Known-covariance whitening instead uses unit working scale.',
                   'Squares outside binary64 range are unavailable with an explicit state, never reported as exact zero; the representable SD and standardized residual remain available.',
                   'These diagnostics do not establish normal errors, independence, no confounding or causal identification.'],
    'reference_urls':[REFERENCES[3]['url'],'https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.norm.html']})


FORMULAS.append({'id':'inference_diagnostics.stationarity',
    'latex':r'g_j=A_j^Tr=c_js_r\sum_i(A_{ij}/c_j)(r_i/s_r),\qquad \eta_j=|A_j^Tr|/(\|A_j\|_2\|y\|_2)',
    'meaning':'Columnwise stationarity sums products of the supplied binary64 values with an exact binary integer accumulator, then reports original and normalized magnitudes with explicit range states. It measures the numerical normal-equation residual, not statistical uncertainty.',
    'symbols':{'A,y,r':'working design, outcome and residual; Cholesky-whitened in GLS',
               'c_j':'maximum absolute entry of column j; zero columns have zero original score and undefined relative score',
               's_r':'maximum absolute working residual, replaced by one only if all residuals are zero',
               'g_j':'original-unit normal-equation score; unavailable magnitudes retain sign, log magnitude and range state',
               'eta_j':'dimensionless relative stationarity residual; undefined for zero column or zero outcome norm'},
    'units':'g_j has working design-column units times working outcome units; eta_j is dimensionless.',
    'assumptions':['Finite aligned design, outcome and residual. Column and residual scaling are numerical coordinates, not learned parameters.',
                   'Exact accumulation concerns the already quantized supplied float values, not unknown real inputs or upstream fitted residual error. Norms and final ratios are floating-point evaluations; underflowed or overflowed ratios are unavailable with sign/log/range, not exact zero.',
                   'A small stationarity residual alone does not bound coefficient error; conditioning and the precise perturbation problem matter.',
                   'Algebraic projection orthogonality does not establish no residual confounding or causal identification.'],
    'reference_urls':[REFERENCES[1]['url'],'https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.lstsq.html']})


def array(value, name, ndim=None):
    """Reject missing/boolean entries; never replace them with genotype zero."""
    if value is None:
        raise ValueError(name + ' is required')
    raw = np.asarray(value, dtype=object)
    if raw.size > LIMITS['max_cells']:
        raise ValueError(name + ' exceeds the declared cell budget')
    if any(v is None or isinstance(v, (bool, np.bool_)) or (isinstance(v, str) and not v.strip()) for v in raw.flat):
        raise ValueError(name + ' contains missing or boolean entries; supply an explicitly aligned complete input')
    converted=[finite_scalar(v,name) if isinstance(v,str) else v for v in raw.flat]
    try:
        out = np.asarray(converted, dtype=float).reshape(raw.shape)
    except (ValueError, TypeError, OverflowError):
        raise ValueError(name + ' must be finite numeric values representable without nonzero underflow') from None
    if (ndim is not None and out.ndim != ndim) or not np.isfinite(out).all():
        raise ValueError(name + ' has an invalid dimension or nonfinite value')
    return out


def covariance(value, size, name='covariance', allow_singular=False):
    if size > LIMITS['max_covariance_rows']:
        raise ValueError('Dense covariance exceeds its declared row budget')
    a = array(value, name, 2)
    if a.shape != (size, size):
        raise ValueError(name + ' shape must match ordered observations')
    scale = float(np.max(np.abs(a))) if a.size else 0.
    tol = 128 * np.finfo(float).eps * max(size, 1) * scale
    if np.max(np.abs(a-a.T), initial=0.) > tol:
        raise ValueError(name + ' must be symmetric; no silent asymmetric repair')
    a = a*.5+a.T*.5
    eig = linalg.eigvalsh(a)
    if eig.size and eig[0] < -tol:
        raise ValueError(name + ' must be positive semidefinite')
    if not allow_singular and (not eig.size or eig[0] <= tol):
        raise ValueError(name + ' must be numerically positive definite for whitening')
    return a


def _plain(value):
    if isinstance(value, np.ndarray): return _plain(value.tolist())
    if isinstance(value, np.generic): return _plain(value.item())
    if isinstance(value, dict): return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError('Numerical range exceeded; nonfinite results are not silently converted to missing')
    return value


def export_result(result, payload, config, outdir):
    result = _plain(result)
    result['receipt'] = {'input_sha256': hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest(), 'runtime': 'numpy_scipy',
        'input_modified': False}
    result['files'] = []
    if outdir is not None:
        dest = Path(outdir); dest.mkdir(parents=True, exist_ok=True)
        names = [result['method_id']+'.json', result['method_id']+'_replay.json']
        if any((dest/n).exists() for n in names): raise ValueError('Refusing to overwrite analysis exports')
        result['files'] = names
        (dest/names[0]).write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        (dest/names[1]).write_text(json.dumps({'payload':payload, 'config':config}, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    return result


def _fit(design, y):
    scales = column_norms(design)
    if not np.isfinite(scales).all(): raise ValueError('Design column norm exceeds numerical range')
    scales = np.where(scales > 0, scales, 1.)
    z = design/scales
    u, s, vt = linalg.svd(z, full_matrices=False)
    tol = max(z.shape)*np.finfo(float).eps*s[0] if s.size else 0.
    rank = int(np.sum(s > tol))
    if rank == 0: raise ValueError('Design has no estimable column space')
    u = u[:, :rank]
    # Orthogonal coordinates can exceed the range of individual observations
    # even when the final coefficients and residuals are representable.
    # Normalize the response before the SVD solve, then restore each quantity
    # without forming the potentially overflowing response/design scale ratio.
    response_scale = float(np.max(np.abs(y))) or 1.
    y_work = y / response_scale
    beta_work = vt[:rank].T @ ((u.T @ y_work)/s[:rank])
    beta = _control_restore_scale(beta_work, response_scale, scales,
                                  label='Projection coefficient')
    residual = _control_restore_scale(y_work-z@beta_work, response_scale,
                                      label='Projection residual')
    return beta, residual, u, rank, float(s[0]/s[rank-1])


def column_norms(design):
    """Euclidean column norms without squaring raw extreme observations."""
    maximum=np.max(np.abs(design),axis=0)
    normalized=design/np.where(maximum>0,maximum,1.)
    with np.errstate(over='ignore',invalid='ignore'):
        result=maximum*np.sqrt(np.sum(normalized*normalized,axis=0))
    if not np.isfinite(result).all():raise ValueError('Column norms exceed floating-point range; rescale units')
    return result


def _config(config):
    cfg = dict(config or {})
    if set(cfg)-CONFIG_KEYS: raise ValueError('Unknown inference diagnostic setting')
    cfg.setdefault('kind', 'residual_projection')
    if cfg['kind'] not in ('residual_projection', 'orthogonal_remainder', 'control_function'):
        raise ValueError('Unknown inference diagnostic kind')
    for key in ('independent_units_confirmed','known_covariance','include_covariance'):
        cfg.setdefault(key, False)
        if not isinstance(cfg[key], bool): raise ValueError(key+' must be boolean')
    return cfg


def validate_input(payload, config=None):
    cfg = _config(config)
    if not isinstance(payload, dict) or set(payload)-PAYLOAD_KEYS: raise ValueError('Unknown diagnostic input field')
    y = array(payload.get('outcome'), 'outcome', 1)
    n = y.size
    ids = payload.get('sample_ids')
    if not isinstance(ids, list) or len(ids)!=n or any(not isinstance(x,str) or not x for x in ids) or len(set(ids))!=n:
        raise ValueError('Unique ordered sample_ids are required')
    if not 3 <= n <= LIMITS['max_rows']: raise ValueError('Number of observations is outside the supported budget')
    required = {'residual_projection':['design'], 'orthogonal_remainder':['exposure','nuisance_exposure','nuisance_outcome'],
                'control_function':['exposure','instruments']}[cfg['kind']]
    for name in required:
        a=array(payload.get(name),name,2 if name in ('design','instruments') else 1)
        if a.shape[0]!=n: raise ValueError(name+' must share the sample order')
        if a.ndim==2 and (not 1<=a.shape[1]<=LIMITS['max_columns'] or n*a.shape[1]**2>LIMITS['max_work']):
            raise ValueError(name+' exceeds the declared work budget')
    if payload.get('observation_covariance') is not None:
        covariance(payload['observation_covariance'],n)
    if cfg['known_covariance'] and payload.get('observation_covariance') is None:
        raise ValueError('known_covariance requires an actual covariance matrix')
    if cfg['kind']!='residual_projection' and (payload.get('observation_covariance') is not None or cfg['known_covariance'] or cfg['include_covariance']):
        raise ValueError('Observation covariance and residual covariance export apply only to residual_projection')
    if payload.get('dependence_ids') is not None:
        groups=payload['dependence_ids']
        if not isinstance(groups,list) or len(groups)!=n or any(not isinstance(g,str) or not g for g in groups):
            raise ValueError('dependence_ids must match the ordered sample IDs')
    if payload.get('design_names') is not None:
        names=payload['design_names']
        if cfg['kind']!='residual_projection' or not isinstance(names,list) or len(names)!=len(payload['design'][0]) or any(not isinstance(s,str) or not s for s in names) or len(set(names))!=len(names):
            raise ValueError('design_names must uniquely identify the residual-projection design columns')
    return {'kind':cfg['kind'],'observations':n,'missing_policy':'reject_no_zero_fill'}


def _residual(payload,cfg):
    y=array(payload['outcome'],'outcome',1);a=array(payload['design'],'design',2);n=len(y)
    if 'observation_covariance' in payload:
        omega=covariance(payload['observation_covariance'],n)
        chol=linalg.cholesky(omega,lower=True)
        a_work=linalg.solve_triangular(chol,a,lower=True);y_work=linalg.solve_triangular(chol,y,lower=True)
        cov_kind='known_sampling_covariance' if cfg['known_covariance'] else 'fixed_working_covariance_not_known_truth'
    else:
        omega=None;a_work=a;y_work=y;cov_kind='estimated_homoskedastic_working_scale'
    beta, rw,u,rank,condition=_fit(a_work,y_work)
    # Do not undo the safe SVD solve by recomputing a@beta in raw units.
    # For GLS map the already-computed whitened residual back through L.
    if omega is None:
        residual=rw
    else:
        left_scale=float(np.max(np.abs(chol)))
        right_scale=float(np.max(np.abs(rw))) or 1.
        residual_work=(chol/left_scale)@(rw/right_scale)
        mant,exp=np.frexp(residual_work);lm,le=np.frexp(left_scale);rm,re=np.frexp(right_scale)
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):
            residual=np.ldexp(mant*lm*rm,exp+le+re)
        if not np.isfinite(residual).all() or np.any((residual_work!=0)&(residual==0)):
            raise ValueError('Mapped projection residual is outside floating-point range in the declared units; rescale units')
    leverage=np.sum(u*u,axis=1);df=n-rank
    # Work with the residual SD before squaring. The SD and standardized
    # residual can remain representable when the variance cannot.
    maximum=float(np.max(np.abs(rw)))
    sd=(maximum*float(np.sqrt(np.sum((rw/maximum)**2)/df)) if maximum else 0.) if df>0 and omega is None else 1. if omega is not None else None
    def square(value):
        if value is None:return None,'not_available_no_residual_df'
        result=value*value
        if result==0. and value!=0.:return None,'below_binary64_range'
        if not np.isfinite(result):return None,'above_binary64_range'
        return result,'finite'
    scale2,scale_state=square(sd)
    rows=[]
    for i,ident in enumerate(payload['sample_ids']):
        root_leverage=float(np.sqrt(max(0.,1-leverage[i])))
        row_sd=sd*root_leverage if sd is not None else None
        variance,variance_state=square(row_sd)
        rows.append({'sample_id':ident,'fitted':float(y[i]-residual[i]),'residual':float(residual[i]),
                     'whitened_residual':float(rw[i]),'leverage':float(leverage[i]),
                     'working_residual_variance':variance,'working_residual_variance_state':variance_state,
                     'working_residual_sd':row_sd,
                     'standardized_residual':float((rw[i]/sd)/root_leverage) if sd is not None and sd>0 and root_leverage>0 else None})
    stationarity = _projection_stationarity(a_work, y_work, rw)
    out={'rows':rows,'summary':{'observations':n,'rank':rank,'columns':a.shape[1],'residual_df':df,
         'column_scaled_condition':condition,'coefficient_identifiability':'full_rank' if rank==a.shape[1] else 'not_unique',
         'residual_scale_squared':scale2,'residual_standard_deviation':sd,
         'residual_scale_squared_state':scale_state},'coefficients':beta,'covariance_kind':cov_kind,
         'normal_equation_residual':[item['value'] for item in stationarity['original_unit_reports']],
         'normal_equation_diagnostic':stationarity,
         'interpretation':'Projection orthogonality is an algebraic property, not evidence of absence of residual confounding.',
         'uncertainty_scope':'Residual covariance I-H on the whitened working scale; fixed known covariance gives the model identity. Estimated scale is a plug-in and is not proof of the model.'}
    if cfg['include_covariance']:
        if n>512: raise ValueError('Full residual covariance export is limited to 512 observations')
        out['working_residual_covariance']=scale2*(np.eye(n)-u@u.T) if scale2 is not None else None
        out['working_residual_covariance_state']=scale_state
    return out


def _projection_stationarity(design, outcome, residual):
    """Evaluate A.T r without losing finite products to intermediate range.

    The normalized stationarity residual is a numerical equation diagnostic,
    not an estimator error bound or a statistical test. It is undefined for a
    zero design column or zero outcome norm; original zero scores remain zero.
    """
    import math
    from fractions import Fraction

    def exact_dot(left, right):
        # Every binary64 denominator is a power of two. Align integer products
        # before summation, avoiding both product rounding and cancellation.
        total, common_power = 0, 0
        for a, b in zip(left, right):
            na, da = float(a).as_integer_ratio()
            nb, db = float(b).as_integer_ratio()
            product = na * nb
            if product == 0:
                continue
            power = -(da.bit_length() - 1) - (db.bit_length() - 1)
            if total == 0:
                total, common_power = product, power
            elif power < common_power:
                total = (total << (common_power - power)) + product
                common_power = power
            else:
                total += product << (power - common_power)
        return Fraction(total, 1 << -common_power) if common_power < 0 else Fraction(total << common_power)

    def ratio_report(value, denominator=()):
        for divisor in denominator:
            if not math.isfinite(float(divisor)) or divisor <= 0:
                raise ValueError('Stationarity denominator must be finite and positive')
            value /= Fraction.from_float(float(divisor))
        if value == 0:
            return {'value':0., 'state':'exact_zero', 'sign':0, 'log_abs':None}
        try:
            restored = float(value)
        except OverflowError:
            restored = math.inf if value > 0 else -math.inf
        state = ('above_binary64_range' if not math.isfinite(restored)
                 else 'below_binary64_range' if restored == 0 else 'finite')
        log_abs = (math.log(abs(restored)) if state == 'finite'
                   else math.log(abs(value.numerator))-math.log(value.denominator))
        return {'value':restored if state == 'finite' else None,
                'state':state, 'sign':1 if value > 0 else -1, 'log_abs':log_abs}

    design, outcome, residual = map(lambda x:np.asarray(x, dtype=float), (design, outcome, residual))
    if (design.ndim != 2 or outcome.shape != (len(design),) or residual.shape != outcome.shape
            or not len(design) or not all(np.isfinite(x).all() for x in (design,outcome,residual))):
        raise ValueError('Stationarity requires finite aligned design, outcome and residual')
    column_scale=np.max(np.abs(design),axis=0)
    safe_column=np.where(column_scale>0,column_scale,1.)
    residual_scale=float(np.max(np.abs(residual))) or 1.
    outcome_scale=float(np.max(np.abs(outcome))) or 1.
    z=design/safe_column
    outcome_coordinates=outcome/outcome_scale
    exact_scores=[exact_dot(column, residual) for column in design.T]
    original=[ratio_report(score) for score in exact_scores]
    scaled=[ratio_report(score, (float(scale),residual_scale))
            for score,scale in zip(exact_scores,safe_column)]
    outcome_norm=math.hypot(*map(float,outcome_coordinates))
    relative=[]
    for score,column,scale in zip(exact_scores,z.T,column_scale):
        if scale==0 or outcome_norm==0:
            relative.append({'value':None, 'state':'undefined_zero_column_or_outcome_norm', 'sign':None, 'log_abs':None})
            continue
        relative.append(ratio_report(abs(score), (float(scale),math.hypot(*map(float,column)),outcome_scale,outcome_norm)))
    return {'column_scales':column_scale,'residual_scale':residual_scale,
            'scaled_scores':[item['value'] for item in scaled],
            'scaled_score_reports':scaled,'original_unit_reports':original,
            'relative_stationarity_by_column':[item['value'] for item in relative],
            'relative_stationarity_reports':relative,
            'accumulation':'exact_binary64_product_sum_by_integer_power_of_two_alignment',
            'definition':'abs(A_j.T @ r) / (norm(A_j,2) * norm(y,2)); A, y and r are whitened in the GLS branch.',
            'restoration':'Original score j = scaled_scores[j] * column_scales[j] * residual_scale.',
            'interpretation':'Numerical stationarity only; neither a coefficient forward-error bound nor evidence for no confounding or model correctness.'}


def _crossfit(payload):
    ids=payload['sample_ids'];folds=payload.get('fold_ids');training=payload.get('training_ids_by_fold')
    if folds is None or training is None: return 'not_verified'
    if not isinstance(folds,list) or len(folds)!=len(ids) or any(not isinstance(x,str) or not x for x in folds):
        raise ValueError('fold_ids must be ordered nonempty strings')
    if not isinstance(training,dict) or set(training)!=set(folds): raise ValueError('Declare training IDs for every fold')
    for fold in set(folds):
        t=training[fold]
        if not isinstance(t,list) or any(not isinstance(x,str) for x in t) or len(set(t))!=len(t):raise ValueError('Invalid training IDs')
        if set(t)&{i for i,f in zip(ids,folds) if f==fold}:raise ValueError('A validation sample appears in its own training fold')
    groups=payload.get('dependence_ids')
    if groups is not None:
        if len(groups)!=len(ids) or any(not isinstance(g,str) or not g for g in groups):raise ValueError('Invalid dependence_ids')
        for g in set(groups):
            if len({f for f,x in zip(folds,groups) if x==g})>1:raise ValueError('A declared dependence group crosses folds')
    return 'declared_id_disjointness_verified_not_proof_of_independence'


FORMULAS.append({'id':'inference_diagnostics.orthogonal_scaling',
    'latex':r'v_i=T_i-\widehat m_i,\ u_i=Y_i-\widehat\ell_i,\ a_i=v_i/s_v,\ b_i=u_i/s_u,\ q_*=P_na_i^2,\ \theta_*=(P_na_ib_i)/q_*,\ \widehat\theta=(s_u/s_v)\theta_*,\ \widehat{SE}=(s_u/s_v)\|a_i(b_i-\theta_*a_i)\|_2/(nq_*)',
    'meaning':'Separate residual exposure and outcome coordinates preserve the same orthogonal moment and conditional IID influence SE when their dimensional product cannot be represented.',
    'symbols':{'s_v,s_u':'maximum absolute residual exposure and outcome; require s_v>0 and use s_u=1 only when all outcome residuals are zero',
               'P_n,n':'mean over the same n aligned evaluation records and their count','q_star':'dimensionless residual exposure information',
               'theta_star':'dimensionless moment estimate in normalized coordinates','a_i(b_i-theta_star*a_i)':'normalized score; original score multiplies this by s_v*s_u'},
    'units':'theta and SE use outcome per exposure units; original scores use exposure times outcome units. Numerical scales and their logarithms are recorded, not interpreted as scientific parameters.',
    'assumptions':['SE still requires declared cross-fitting, independent units, adequate moments and unverified nuisance-rate/structural conditions; scaling adds no causal certification.',
                   'Products/ratios are restored with separate binary exponents. Nonzero unavailable scores retain null, sign, log magnitude, normalized value and range state rather than a fabricated zero.',
                   'The original residual-information range guard remains explicit. Optional oracle R.06/R.07 terms use their own common exposure/outcome coordinates; normalized identity and bound are retained with original-unit range reports.'],
    'reference_urls':[REFERENCES[0]['url']]})


def _orthogonal_scaled_number(value,numerators=(),denominators=()):
    """Restore signed products/ratios without an intermediate unit overflow."""
    import math
    if not math.isfinite(float(value)):raise ValueError('Orthogonal normalized quantity exceeds numeric range')
    if value==0 or any(v==0 for v in numerators):
        return {'value':0.,'state':'exact_zero','sign':0,'log_abs':None}
    mantissa,exponent=math.frexp(float(value))
    for factors,direction in ((numerators,1),(denominators,-1)):
        for factor in factors:
            if not math.isfinite(float(factor)) or factor<=0:raise ValueError('Orthogonal numerical scale must be positive and finite')
            part,power=math.frexp(float(factor))
            mantissa=mantissa*part if direction==1 else mantissa/part
            exponent+=direction*power
            mantissa,shift=math.frexp(mantissa);exponent+=shift
    log_abs=math.log(abs(mantissa))+exponent*math.log(2.)
    try:restored=math.ldexp(mantissa,exponent)
    except OverflowError:restored=math.copysign(math.inf,mantissa)
    state='finite' if math.isfinite(restored) and restored!=0 else 'below_binary64_range' if restored==0 else 'above_binary64_range'
    return {'value':restored if state=='finite' else None,'state':state,'sign':1 if mantissa>0 else -1,'log_abs':log_abs}


def _orthogonal_product(*values):
    """A normalized product must not silently erase a nonzero component."""
    result=np.asarray(values[0],dtype=float)
    for value in values[1:]:
        other=np.asarray(value,dtype=float)
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):product=result*other
        if not np.isfinite(product).all() or np.any((result!=0)&(other!=0)&(product==0)):
            raise ValueError('Orthogonal normalized product is outside binary64 range; revise input dynamic range or use higher-precision analysis')
        result=product
    return result


def _orthogonal(payload,cfg):
    import math
    y=array(payload['outcome'],'outcome',1);t=array(payload['exposure'],'exposure',1)
    mh=array(payload['nuisance_exposure'],'nuisance_exposure',1);lh=array(payload['nuisance_outcome'],'nuisance_outcome',1)
    with np.errstate(over='ignore',invalid='ignore'):v=t-mh;u=y-lh
    if not np.isfinite(v).all() or not np.isfinite(u).all():raise ValueError('Orthogonal nuisance residuals exceed numerical range; rescale units')
    crossfit=_crossfit(payload);n=len(v);vscale=float(np.max(np.abs(v)));uscale=float(np.max(np.abs(u))) or 1.
    if vscale==0:return {'status':'not_identified','rows':[],'summary':{'reason':'zero_residual_exposure_information'},'rate_status':'not_certified'}
    vn=v/vscale;un=u/uscale
    if np.any((v!=0)&(vn==0)) or np.any((u!=0)&(un==0)):raise ValueError('Orthogonal residual normalization loses a nonzero component; revise input dynamic range')
    qn=math.fsum(float(a)*float(a) for a in vn)/n
    qreport=_orthogonal_scaled_number(qn,(vscale,vscale));q=qreport['value']
    if qreport['state']=='below_binary64_range':raise ValueError('Nonzero residual exposure information underflows; rescale exposure units')
    if q is None:raise ValueError('Residual exposure information exceeds numerical range; rescale exposure units')
    theta_normalized=math.fsum(map(float,_orthogonal_product(vn,un)))/(n*qn)
    theta_report=_orthogonal_scaled_number(theta_normalized,(uscale,),(vscale,));theta=theta_report['value']
    if theta is None:raise ValueError('Orthogonal effect is outside the original-unit numeric range; rescale exposure/outcome units')
    score_normalized=_orthogonal_product(vn,un-_orthogonal_product(theta_normalized,vn))
    score_reports=[_orthogonal_scaled_number(float(value),(vscale,uscale)) for value in score_normalized]
    iid_ok=cfg['independent_units_confirmed'] and crossfit!='not_verified' and len(set(payload.get('dependence_ids',payload['sample_ids'])))==len(y)
    se_normalized=math.hypot(*(float(value) for value in score_normalized))/(n*qn)
    se_report=_orthogonal_scaled_number(se_normalized,(uscale,),(vscale,)) if iid_ok else None
    se=se_report['value'] if iid_ok else None
    if iid_ok and se is None:raise ValueError('Orthogonal sampling SE is outside the original-unit numeric range; rescale exposure/outcome units')
    out={'rows':[{'sample_id':s,'residual_exposure':float(a),'score':report['value'],
                 'score_state':report['state'],'score_sign':report['sign'],'score_log_abs':report['log_abs'],
                 'normalized_score':float(normalized)} for s,a,report,normalized in zip(payload['sample_ids'],v,score_reports,score_normalized)],
         'summary':{'effect':theta,'residual_information':q,'sampling_se':se},'crossfit_status':crossfit,
         'numerical_coordinates':{'residual_exposure_scale':vscale,'residual_outcome_scale':uscale,
             'normalized_information':qn,'normalized_effect':theta_normalized,'normalized_sampling_se':se_normalized if iid_ok else None,
             'score_restoration':'score = normalized_score * residual_exposure_scale * residual_outcome_scale',
             'effect_and_se_restoration':'normalized value * residual_outcome_scale / residual_exposure_scale; exponent-based restoration avoids intermediate products',
             'residual_information_log':qreport['log_abs'],'effect_state':theta_report['state'],
             'sampling_se_state':se_report['state'] if iid_ok else 'not_available_without_independent_crossfit_design'},
         'uncertainty_status':'asymptotic_iid_conditional_on_unverified_rate_and_moment_conditions' if iid_ok else 'not_available_without_independent_crossfit_design',
         'rate_status':'not_empirically_certified','causal_identification':'not_certified',
         'interpretation':'An orthogonal moment estimate. A causal interpretation needs separate structural assumptions; CV prediction error cannot certify nuisance L2 convergence rates.'}
    has=[k in payload for k in ['oracle_exposure','oracle_outcome','reference_effect']]
    if any(has) and not all(has):raise ValueError('Oracle diagnostic requires both nuisance truths and the reference effect')
    if all(has):
        m=array(payload['oracle_exposure'],'oracle_exposure',1);ell=array(payload['oracle_outcome'],'oracle_outcome',1)
        if m.shape!=t.shape or ell.shape!=y.shape:raise ValueError('Oracle input order must match observations')
        b=float(array(payload['reference_effect'],'reference_effect',0))
        with np.errstate(over='ignore',invalid='ignore'):vo=t-m;em=mh-m;el=lh-ell;yu=y-ell
        if not all(np.isfinite(a).all() for a in (vo,em,el,yu)):raise ValueError('Oracle residual coordinates exceed numeric range; rescale units')
        oscale=max(float(np.max(np.abs(vo))),float(np.max(np.abs(em)))) or 1.
        lscale=max(float(np.max(np.abs(yu))),float(np.max(np.abs(el)))) or 1.
        bn_report=_orthogonal_scaled_number(b,(oscale,),(lscale,));bn=bn_report['value']
        if bn is None:raise ValueError('Oracle reference effect is outside normalized arithmetic range; rescale or revise the declared oracle scenario')
        von=vo/oscale;emn=em/oscale;eln=el/lscale;yun=yu/lscale
        if any(np.any((original!=0)&(normalized==0)) for original,normalized in ((vo,von),(em,emn),(el,eln),(yu,yun))):
            raise ValueError('Oracle normalization loses a nonzero component; revise oracle dynamic range')
        with np.errstate(over='ignore',invalid='ignore'):
            xin=yun-_orthogonal_product(bn,von)
            terms=np.column_stack([-_orthogonal_product(von,eln),_orthogonal_product(bn,von,emn),
                -_orthogonal_product(emn,xin),_orthogonal_product(emn,eln),-_orthogonal_product(bn,emn,emn)])
            delta=_orthogonal_product(von-emn,yun-eln-_orthogonal_product(bn,von-emn))-_orthogonal_product(von,xin)
        if not np.isfinite(terms).all() or not np.isfinite(delta).all():raise ValueError('Oracle normalized terms exceed numerical range')
        means=[math.fsum(map(float,column))/n for column in terms.T]
        second=math.fsum(float(a)+float(b) for a,b in terms[:,3:])/n
        em_norm=math.hypot(*map(float,emn))/math.sqrt(n);el_norm=math.hypot(*map(float,eln))/math.sqrt(n)
        bound=em_norm*(el_norm+abs(bn)*em_norm)
        discrepancy=float(np.max(np.abs(delta-np.asarray([math.fsum(map(float,row)) for row in terms]))))
        normalized={'empirical_score_change':math.fsum(map(float,delta))/n,'five_term_means':means,
                    'empirical_second_order_term':second,'empirical_cauchy_bound':bound,'max_algebra_discrepancy':discrepancy}
        reports={key:([_orthogonal_scaled_number(float(v),(oscale,lscale)) for v in value] if isinstance(value,list)
                      else _orthogonal_scaled_number(float(value),(oscale,lscale))) for key,value in normalized.items()}
        out['oracle_diagnostic']={key:([r['value'] for r in value] if isinstance(value,list) else value['value']) for key,value in reports.items()}
        out['oracle_diagnostic'].update({'original_unit_reports':reports,
            'normalized':normalized,'normalization':{'exposure_scale':oscale,'outcome_scale':lscale,'reference_effect':bn,
                'restoration':'Every original score-change term and bound equals its normalized value times exposure_scale times outcome_scale'},
            'scope':'Supplied oracle values, usually synthetic truth; no claim the oracle or population rate can be recovered from ordinary data.'}
        )
    return out


def _control_restore_scale(value, numerator, denominator=1., *, label='Control-function result'):
    """Restore parameter/residual units without overflowing a scale ratio."""
    value=np.asarray(value,dtype=float)
    mv,ev=np.frexp(value);mn,en=np.frexp(np.asarray(numerator,dtype=float));md,ed=np.frexp(np.asarray(denominator,dtype=float))
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        restored=np.ldexp(mv*mn/md,ev+en-ed)
    if not np.isfinite(restored).all() or np.any((value!=0)&(restored==0)):
        raise ValueError(label + ' is outside floating-point range in the declared units; rescale units')
    return restored


def _control_covariance(influence, standard_errors):
    """Form covariance after computing SDs; expose range failure as unavailable."""
    work_sd=column_norms(influence.T)
    normalized=influence/np.where(work_sd>0,work_sd,1.)[:,None]
    correlation=normalized@normalized.T
    mc,ec=np.frexp(correlation);ms,es=np.frexp(standard_errors)
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        covariance=np.ldexp(mc*ms[:,None]*ms[None,:],ec+es[:,None]+es[None,:])
    if not np.isfinite(covariance).all():return None,'above_binary64_range'
    if np.any((correlation!=0)&(standard_errors[:,None]>0)&(standard_errors[None,:]>0)&(covariance==0)):
        return None,'below_binary64_range'
    return covariance,'finite'


def _control(payload,cfg):
    y=array(payload['outcome'],'outcome',1);t=array(payload['exposure'],'exposure',1);z=array(payload['instruments'],'instruments',2);n=len(y)
    c=array(payload.get('covariates',[[] for _ in y]),'covariates',2)
    if c.shape[0]!=n or c.shape[1]+z.shape[1]+1>LIMITS['max_columns'] or n*(z.shape[1]+2*c.shape[1]+4)**2>LIMITS['max_work']:
        raise ValueError('Covariate shape/work budget exceeded')
    c=np.column_stack([np.ones(n),c]);h=np.column_stack([z,c])
    # Rescale the complete estimating equations before any score or Jacobian
    # products. Scaling an already underflowed score cannot recover its variance.
    t_scale=float(np.max(np.abs(t))) or 1.;y_scale=float(np.max(np.abs(y))) or 1.
    h_scale=np.max(np.abs(h),axis=0);h_scale=np.where(h_scale>0,h_scale,1.)
    c_scale=h_scale[z.shape[1]:]
    tw=t/t_scale;yw=y/y_scale;h_work=h/h_scale;c_work=c/c_scale
    pi,v,_,rank,_=_fit(h_work,tw)
    if rank!=h.shape[1]:
        return {'status':'not_identified','rows':[],'summary':{'reason':'rank_deficient_first_stage','first_stage_rank':rank}}
    residual_resolution=64*np.finfo(float).eps*max(h.shape)*(float(linalg.norm(tw))+float(linalg.norm(h_work@pi)))
    if linalg.norm(v)<=residual_resolution:
        return {'status':'not_identified','rows':[],'summary':{
            'reason':'control_regressor_below_first_stage_numerical_resolution',
            'first_stage_residual_norm':float(_control_restore_scale(linalg.norm(v),t_scale)),
            'backward_error_resolution_bound':float(_control_restore_scale(residual_resolution,t_scale))},
            'interpretation':'A numerically zero generated residual cannot identify its control coefficient. This does not imply that the exposure effect is unidentified under a different model.'}
    x=np.column_stack([tw,c_work,v]);b,res,_,rankx,cond=_fit(x,yw)
    if rank!=h.shape[1] or rankx!=x.shape[1]:
        return {'status':'not_identified','rows':[],'summary':{'reason':'rank_deficient_first_or_second_stage','first_stage_rank':rank,'second_stage_rank':rankx}}
    if n<=x.shape[1]:
        return {'status':'not_identified','rows':[],'summary':{'reason':'no_outcome_residual_degrees_of_freedom'}}
    hp=h.shape[1];xp=x.shape[1];scores=np.column_stack([h_work*v[:,None],x*res[:,None]])
    jac=np.zeros((hp+xp,hp+xp));jac[:hp,:hp]=-h_work.T@h_work/n;jac[hp:,hp:]=-x.T@x/n
    # d(X e)/d pi = -e_v e H^T + lambda X H^T.
    cross=b[-1]*(x.T@h_work)/n;cross[-1]-=(res@h_work)/n;jac[hp:,:hp]=cross
    vcov=None;ses=None;covariance_state='not_available_without_independent_units';state='not_available_without_independent_units'
    if cfg['independent_units_confirmed']:
        if payload.get('dependence_ids') is not None and len(set(payload['dependence_ids']))!=n:
            raise ValueError('IID control-function sandwich cannot ignore repeated/dependent units')
        try:
            row_scale=np.max(np.abs(jac),axis=1)
            if np.any(row_scale==0):raise linalg.LinAlgError('Zero Jacobian equation')
            normalized=jac/row_scale[:,None];column_scale=np.max(np.abs(normalized),axis=0)
            if np.any(column_scale==0):raise linalg.LinAlgError('Zero Jacobian parameter')
            normalized/=column_scale[None,:]
            influence=linalg.solve(normalized,scores.T/row_scale[:,None])/column_scale[:,None]
            scaled_influence=influence/n
            parameter_numerators=np.r_[np.full(hp,t_scale),np.full(xp,y_scale)]
            parameter_denominators=np.r_[h_scale,t_scale,c_scale,t_scale]
            ses=_control_restore_scale(column_norms(scaled_influence.T),parameter_numerators,parameter_denominators)
            vcov,covariance_state=_control_covariance(scaled_influence,ses)
        except linalg.LinAlgError:
            return {'status':'not_identified','rows':[],'summary':{'reason':'singular_joint_estimating_equations'}}
        state='asymptotic_joint_two_stage_sandwich_not_causal_certificate'
    original_v=_control_restore_scale(v,t_scale);original_res=_control_restore_scale(res,y_scale)
    return {'rows':[{'sample_id':s,'first_stage_residual':float(vv),'outcome_residual':float(e)} for s,vv,e in zip(payload['sample_ids'],original_v,original_res)],
            'summary':{'effect':float(_control_restore_scale(b[0],y_scale,t_scale)),
                       'control_coefficient':float(_control_restore_scale(b[-1],y_scale,t_scale)),'column_scaled_condition':cond,
                       'sampling_se':float(ses[hp]) if ses is not None else None},
            'joint_sampling_covariance':vcov,'joint_sampling_standard_errors':ses,
            'joint_sampling_covariance_state':covariance_state,'uncertainty_status':state,
            'working_scale':{'exposure':t_scale,'outcome':y_scale,'first_stage_columns':h_scale,
                             'role':'deterministic_max_abs_numerical_coordinates; original parameter units restored'},
            'identification_assumptions':['linear additive outcome and scalar linear control function',
                'E(u|v,Z,C)=lambda*v plus the declared conditional mean in C','valid excluded instrument and independent units for sandwich'],
            'interpretation':'A generated-residual control-function fit with full cross-stage covariance. First-stage residual orthogonality does not prove instrument validity.'}


def analyze(payload,config=None,outdir=None):
    validate_input(payload,config);cfg=_config(config)
    handler={'residual_projection':_residual,'orthogonal_remainder':_orthogonal,'control_function':_control}[cfg['kind']]
    out=handler(payload,cfg)
    result={'schema':SCHEMA,'method_id':METHOD_ID,'status':'complete','config':cfg,'scope':{'population':'natural_population_individual_records','causal_assumptions_verified':False},
            'references':REFERENCES,'formulas':FORMULAS,'provenance':copy.deepcopy(payload.get('provenance',{})),**out}
    return export_result(result,payload,cfg,outdir)


def example():
    return {'method_id':METHOD_ID,'synthetic':True,'payload':{'sample_ids':['demo_'+str(i) for i in range(6)],
            'outcome':[1.,2.1,2.8,4.2,4.8,6.1],'design':[[1.,float(i)] for i in range(6)],'unit':'synthetic_units'},
            'config':{'kind':'residual_projection'}}


def describe():
    return {'method_id':METHOD_ID,'schema':SCHEMA,
        'kinds':['residual_projection','orthogonal_remainder','control_function'],
        'config_keys':sorted(CONFIG_KEYS),'payload_keys':sorted(PAYLOAD_KEYS),'limits':LIMITS,
        'default_scope':'Natural-population individual observations; no automatic missing-value zero imputation.',
        'formulas':FORMULAS,'references':REFERENCES,'example':example()}


def _native_entry():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--input',required=True);parser.add_argument('--outdir',required=True)
    args=parser.parse_args();request=scientific_json_loads(Path(args.input).read_text(encoding='utf8'));request=request.get('request',request)
    result=analyze(request['payload'],request.get('config'),args.outdir)
    print(json.dumps({'status':result['status'],'summary':result['summary']},ensure_ascii=False,allow_nan=False))

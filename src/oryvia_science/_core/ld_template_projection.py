"""One-region LD-forward projection in a declared standardized fixed design.

This is the Gaussian genetic-score/burden projection, not deconvolution or a
per-variant joint-effect estimate. No covariance or template is learned here.
"""
from __future__ import annotations

from copy import deepcopy
from numbers import Real
import numpy as np
from scipy.linalg import norm as stable_norm
from scipy.stats import norm

MAX_VARIANTS = 128
COORDINATE = 'marginal_beta_standardized_fixed_design'
STANDARDIZATION = 'centered_covariate_residualized_columns_sumsq_n'
LEGACY_KEYS = frozenset({'profiles','row_ids','condition_ids','template','noise_covariance',
                         'nuisance','nuisance_names','covariance_origin'})
FORWARD_KEYS = frozenset({'coordinate','region_id','variant_ids','effect_alleles',
 'ld_variant_ids','ld_effect_alleles','marginal_effects','joint_template','ld_correlation',
 'ld_measure','sample_size','noise_variance','noise_variance_role','noise_variance_source',
 'trait_unit','standardization','covariate_adjustment','same_covariate_design_confirmed',
 'same_cohort_confirmed','summary_cohort_id','ld_cohort_id','summary_source',
 'ld_reference_source','ld_reference_version'})
ORIGINS = {'predefined','external','independent_training','same_data_exploratory'}
REFERENCES = [
 {'id':'ZhuStephens2017RSS','title':'Zhu and Stephens (2017). Bayesian large-scale multiple regression with summary statistics from genome-wide association studies.',
  'doi':'10.1214/17-AOAS1046','url':'https://doi.org/10.1214/17-AOAS1046',
  'supports':'Distinguishes marginal estimates from joint coefficients through an LD-forward sampling model. This route uses exact standardized fixed-design sufficient statistics, not the general RSS approximation.'},
 {'id':'Zou2022SuSiERSS','title':'Zou et al. (2022). Fine-mapping from summary data with the Sum of Single Effects model.',
  'doi':'10.1371/journal.pgen.1010299','url':'https://doi.org/10.1371/journal.pgen.1010299',
  'supports':'Sufficient-statistic likelihoods, noninvertible LD, and the importance of compatible allele coding and LD. No SuSiE fit is performed by this projection.'}]
FORMULAS = [
 {'id':'ld_forward_sampling','label':'Standardized fixed-design marginal effects',
  'latex':r'X^TX=nR,\quad m=X^Ty/n\sim N(R\beta,\sigma^2R/n)'},
 {'id':'ld_forward_template','label':'Joint template mapped into marginal coordinates',
  'latex':r'\beta=a t,\quad q=Rt,\quad\widehat a=t^Tm/(t^TRt),\quad SE(\widehat a)=\sigma/\sqrt{n t^TRt}'},
 {'id':'ld_forward_partition','label':'Retained marginal-coordinate decomposition',
  'latex':r'm=\widehat a Rt+r;\quad r\ \text{may contain real off-template effects}'}]


def _number(value, name):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real):
        raise ValueError(name+' must contain finite real numbers')
    try: result=float(value)
    except (OverflowError,ValueError):
        raise ValueError(name+' must contain finite real numbers') from None
    if not np.isfinite(result):raise ValueError(name+' must contain finite real numbers')
    return result


def _text(data, key):
    value=data.get(key)
    if not isinstance(value,str) or not value.strip():
        raise ValueError(key+' requires an explicit nonempty declaration')
    return value


def _strings(data, key, n, unique=False):
    value=data.get(key)
    if not isinstance(value,list) or len(value)!=n or any(not isinstance(v,str) or not v.strip() for v in value):
        raise ValueError(key+' must have one nonempty string per aligned variant')
    if unique and len(set(value))!=n:
        raise ValueError(key+' must be unique')
    return list(value)


def _vector(data, key, n):
    value=data.get(key)
    if not isinstance(value,list) or len(value)!=n:
        raise ValueError(key+' must have one number per aligned variant')
    return np.array([_number(v,key) for v in value],dtype=float)


def prepare_forward(payload):
    """Validate declarations and numerical geometry; cannot verify their truth."""
    if set(payload)-{'genetic_forward','template_origin','template_description','provenance'}:
        raise ValueError('genetic_forward cannot coexist with legacy template/profile/covariance or unknown fields')
    g=payload.get('genetic_forward')
    if not isinstance(g,dict) or set(g)!=FORWARD_KEYS:
        raise ValueError('genetic_forward requires exactly the documented forward-input fields')
    if g['coordinate']!=COORDINATE or g['standardization']!=STANDARDIZATION or g['ld_measure']!='signed_r':
        raise ValueError('Only declared standardized fixed-design marginal beta and signed_r LD are supported')
    if g['same_cohort_confirmed'] is not True or g['same_covariate_design_confirmed'] is not True:
        raise ValueError('The same cohort and covariate-adjusted design must be explicitly confirmed')
    for key in ('region_id','noise_variance_source','trait_unit','covariate_adjustment',
                'summary_cohort_id','ld_cohort_id','summary_source','ld_reference_source','ld_reference_version'):
        _text(g,key)
    if g['summary_cohort_id']!=g['ld_cohort_id']:
        raise ValueError('Summary and LD cohort declarations must match; external-reference approximation is not supported')
    ids=g.get('variant_ids')
    if not isinstance(ids,list) or not 1<=len(ids)<=MAX_VARIANTS:
        raise ValueError('Use one region with 1 to 128 variants')
    p=len(ids);ids=_strings(g,'variant_ids',p,True)
    alleles=_strings(g,'effect_alleles',p)
    if _strings(g,'ld_variant_ids',p,True)!=ids or _strings(g,'ld_effect_alleles',p)!=alleles:
        raise ValueError('LD variant IDs and effect alleles must exactly match the declared marginal-effect order')
    count=_number(g['sample_size'],'sample_size')
    if count<2 or count>1e9 or int(count)!=count:
        raise ValueError('sample_size must be an integer from 2 to 1000000000')
    variance=_number(g['noise_variance'],'noise_variance')
    if variance<=0 or g['noise_variance_role'] not in ('supplied_known','declared_plugin'):
        raise ValueError('Declare positive noise_variance and supplied_known or declared_plugin role')
    m=_vector(g,'marginal_effects',p);t=_vector(g,'joint_template',p)
    raw=g['ld_correlation']
    if not isinstance(raw,list) or len(raw)!=p or any(not isinstance(row,list) or len(row)!=p for row in raw):
        raise ValueError('ld_correlation must be an aligned square matrix')
    R=np.array([[_number(v,'ld_correlation') for v in row] for row in raw])
    eps=np.finfo(float).eps;tol=64*eps*p
    if np.max(np.abs(R-R.T))>tol or np.max(np.abs(np.diag(R)-1))>tol or np.max(np.abs(R))>1+tol:
        raise ValueError('signed_r LD must be symmetric with unit diagonal and correlations in [-1,1]')
    R=(R+R.T)*.5
    ev,U=np.linalg.eigh(R);spectral_tol=tol*max(float(np.max(np.abs(ev))),1.)
    if ev[0]<-spectral_tol:
        raise ValueError('LD must be positive semidefinite; no ridge or jitter is added')
    numerical_rank=int(np.sum(ev>spectral_tol))
    if numerical_rank>int(count)-1:
        raise ValueError('impossible_centered_design_rank: centered n-sample design requires LD rank <= n-1')
    scale=float(np.max(np.abs(t)))
    if scale==0:
        raise ValueError('The joint template has no identifiable information')
    ts=t/scale;qscaled=R@ts;information=float(ts@qscaled)
    resolution=spectral_tol*float(ts@ts)
    if not np.isfinite(information) or information<=resolution:
        raise ValueError('unresolved_geometry: template information is zero or below numerical resolution; no evidence is created by jitter')
    noise_level=np.sqrt(variance)/np.sqrt(count)
    if not np.isfinite(noise_level) or noise_level<=0 or noise_level**2==0:
        raise ValueError('Noise scale is outside numerical resolution; rescale declared trait units')
    # A small eigenvalue is not a proof of a deterministic null relation.
    # Check only relations proved by exactly equal/opposite supplied rows.
    # For each row use its first earlier match; these alias constraints are
    # independent. This does not claim to verify a general nullspace.
    m_norm=float(stable_norm(m))
    if not np.isfinite(m_norm):
        raise ValueError('unresolved_geometry: marginal vector norm exceeds numerical range; rescale trait units')
    gamma2=2*eps/(1-2*eps)
    constraints=[];errors=[];bounds=[]
    for i in range(p):
        for j in range(i):
            sign=1 if np.array_equal(R[i],R[j]) else -1 if np.array_equal(R[i],-R[j]) else None
            if sign is None:continue
            pair_scale=max(abs(float(m[i])),abs(float(m[j])))
            if pair_scale:
                left=float(m[i])/pair_scale;right=float(m[j])/pair_scale
                error=abs(left-sign*right)
                bound=gamma2*(abs(left)+abs(right))
                if not np.isfinite([error,bound]).all() or error>bound:
                    raise ValueError('exact_alias_conflict: equal/opposite LD rows require matching signed marginal effects within arithmetic roundoff')
                errors.append(pair_scale*error);bounds.append(pair_scale*bound)
            else:errors.append(0.);bounds.append(0.)
            constraints.append({'variant_index':i,'reference_index':j,'sign':sign,
                'relation':'m[i] = sign * m[j]','check':'exact_row_alias_with_arithmetic_roundoff_only'})
            break
    support_error=float(stable_norm(errors)) if errors else 0.
    support_tol=float(stable_norm(bounds)) if bounds else 0.
    if not np.isfinite([support_error,support_tol]).all():
        raise ValueError('unresolved_geometry: alias-check numerical bounds are nonfinite; rescale trait units')
    unresolved=(p-numerical_rank)>len(constraints)
    origin=payload.get('template_origin')
    if not isinstance(origin,str) or origin not in ORIGINS:
        raise ValueError('template_origin requires a supported explicit origin')
    description=_text(payload,'template_description')
    provenance=payload.get('provenance',{})
    if not isinstance(provenance,dict):raise ValueError('provenance must be an object')
    return {'g':deepcopy(g),'R':R,'m':m,'t':t,'template_scale':scale,'ts':ts,
            'scaled_information':information,'resolution':resolution,'noise_level':float(noise_level),
            'eigenvalues':ev,'spectral_tolerance':spectral_tol,'null_support_error':support_error,
            'null_support_tolerance':support_tol,'numerical_rank':numerical_rank,
            'exact_null_constraints':constraints,'unresolved_geometry':unresolved,
            'origin':origin,'description':description,
            'provenance':deepcopy(provenance)}


def project_forward(d, credible_mass):
    g=d['g'];R,m,t=d['R'],d['m'],d['t'];p=len(t)
    with np.errstate(over='raise',invalid='raise',divide='raise'):
        try:
            numerator=float(d['ts']@m);denom=d['scaled_information'];scale=d['template_scale']
            amplitude=(numerator/denom)/scale
            se=(d['noise_level']/np.sqrt(denom))/scale
            snr=numerator/(d['noise_level']*np.sqrt(denom))
            q=R@t;component=amplitude*q;residual=m-component
            covariance=(d['noise_level']**2)*R
            information=denom*scale*scale
            critical=float(norm.isf((1-credible_mass)/2))
            lower,upper=amplitude-critical*se,amplitude+critical*se
        except (FloatingPointError,OverflowError):
            raise ValueError('Forward projection exceeds numerical range; rescale declared units/template') from None
    if not np.isfinite([amplitude,se,snr,information,lower,upper]).all() or se<=0 or not all(np.isfinite(a).all() for a in (q,component,residual,covariance)):
        raise ValueError('Forward projection is numerically nonfinite; rescale declared units/template')
    plugin=g['noise_variance_role']=='declared_plugin';exploratory=d['origin']=='same_data_exploratory'
    scope=('conditional_on_declared_plugin_noise_variance_and_fixed_template' if plugin else
           'conditional_on_supplied_known_noise_variance_and_fixed_template')
    warnings=[
        'All cohort, allele, LD-source and design metadata are user declarations, not independently verified truths. Numerical checks cannot identify every hidden allele flip or r-squared input.',
        'The estimate is one genetic-score/template projection amplitude, not per-variant joint true effects, deconvolution or gene discovery.',
        'Off-template residuals may contain real weak effects, additional signals or template mismatch; they are retained, not classified as noise.',
        'No P values, q values, selection-adjusted intervals, causal effects or discovery threshold are supplied.',
        'This exact fixed-design route requires the same cohort and adjusted standardized design. External LD, variable per-variant samples, arbitrary SE and general RSS approximation are not implemented.'
    ]
    if plugin:warnings.insert(0,'Noise variance is a declared plug-in value. Its estimation uncertainty is excluded; nominal Normal interval calibration is not established by this result.')
    if exploratory:warnings.insert(0,'The template was obtained from the same data; the result is exploratory and not selection-adjusted.')
    if d['unresolved_geometry']:warnings.insert(0,'unresolved_geometry: small/zero LD eigenvalues are not fully resolved by strict alias relations. No observation-based near-null rejection is performed; general nullspace support and interval calibration are not established.')
    receipt={
        'schema':'oryvia.ld_forward_receipt.v1','model':'m_given_beta ~ N(R beta, noise_variance R / sample_size)',
        'coordinate':COORDINATE,'forward_operator':'R','forward_template':q.tolist(),
        'joint_template':t.tolist(),'marginal_effects':m.tolist(),'noise_covariance':covariance.tolist(),
        'marginal_standard_errors':[d['noise_level']]*p,'template_information':float(information),
        'amplitude_unit':'dimensionless multiplier of the declared joint-effect template',
        'effect_unit':g['trait_unit']+' per one declared standardized genotype coordinate',
        'joint_template_unit':g['trait_unit']+' per one declared standardized genotype coordinate',
        'marginal_effect_unit':g['trait_unit']+' per one declared standardized genotype coordinate',
        'covariance_unit':g['trait_unit']+' squared per standardized genotype coordinate squared',
        'input_declarations':deepcopy(g),'declaration_verification':'user_declared_not_independently_verified',
        'template_origin':d['origin'],'template_description':d['description'],
        'ld_eigenvalues':d['eigenvalues'].tolist(),'ld_numerical_rank':d['numerical_rank'],
        'centered_design_rank_upper_bound':int(g['sample_size'])-1,
        'additional_covariate_rank_check':'not_independently_checked_rank_not_supplied',
        'ld_geometry_status':'unresolved_geometry' if d['unresolved_geometry'] else 'well_resolved_or_strict_alias',
        'exact_null_constraints':deepcopy(d['exact_null_constraints']),
        'null_support_check_scope':'strict_equal_or_opposite_row_aliases_only; general_nullspace_not_verified',
        'null_support_roundoff_bound':'gamma_2=2*eps/(1-2*eps), on the sum of absolute pair-scaled operands; arithmetic representation only, independent of noise variance',
        'ld_rank_tolerance':float(d['spectral_tolerance']),'scaled_template_information':denom,
        'scaled_information_resolution':d['resolution'],'null_support_error':d['null_support_error'],
        'null_support_tolerance':d['null_support_tolerance'],'solver':'scalar_score_no_LD_inverse',
        'jitter_added':False,'ridge_added':False,'interval_scope':scope,
        'interval_calibration':('not_established_after_same_data_template_selection' if exploratory else
            'not_established_for_plugin_variance' if plugin else
            'not_established_for_unresolved_ld_geometry' if d['unresolved_geometry'] else
            'exact_under_declared_fixed_template_Gaussian_model'),
        'calibration_limitations':(['noise_variance_estimation_uncertainty_excluded'] if plugin else [])+
            (['same_data_template_selection_not_adjusted'] if exploratory else [])+
            (['ld_geometry_unresolved'] if d['unresolved_geometry'] else []),
        'assumptions':['X and y use the same covariate-residualized fixed design; each X column is centered with squared norm n.',
            'LD is signed X-transpose-X/n from the same cohort and allele coding.',
            'Gaussian independent residual errors with the supplied noise variance; its estimation uncertainty is not integrated.',
            'The fixed template model beta=a*t is needed for template-model amplitude interpretation; otherwise the target is t-transpose-R-beta / t-transpose-R-t.',
            'Data-driven template/region selection is not adjusted; same_data_exploratory remains exploratory.']}
    row={'row_id':g['region_id'],'amplitude':float(amplitude),'conditional_se':float(se),'signed_snr':float(snr),
         'lower':float(lower),'upper':float(upper),'credible_mass':float(credible_mass),'interval_scope':scope,
         'amplitude_unit':'dimensionless multiplier of the declared joint-effect template',
         'template_component':component.tolist(),'nuisance_component':[0.]*p,'nuisance_coefficients':[],
         'off_template_residual':residual.tolist()}
    return {'schema':'oryvia.matched_filter.v1','status':'complete','rows':[row],
        'condition_ids':list(g['variant_ids']),'nuisance_names':[],
        'parameters':{'credible_mass':float(credible_mass),'template_origin':d['origin'],
            'template_description':d['description'],'covariance_origin':g['noise_variance_source'],
            'input_coordinate':COORDINATE,'noise_variance_role':g['noise_variance_role'],
            'covariance_treatment':'declared_plugin_conditional' if plugin else 'supplied_known_conditional',
            'covariance_shared_across_rows':True,'interval_scope':scope,'implicit_intercept':False},
        'summary':{'row_n':1,'condition_n':p,'nuisance_rank':0,'exploratory':exploratory,'conditional_se':float(se)},
        'diagnostics':{'noise_covariance_strictly_positive_definite':bool(np.all(d['eigenvalues']>d['spectral_tolerance'])),
            'noise_covariance_jitter_added':False,'ld_positive_semidefinite_within_tolerance':True,
            'maximum_reconstruction_error':float(np.max(np.abs(m-component-residual))),'warnings':warnings},
        'forward_receipt':receipt,'provenance':d['provenance'],
        'scope':'One-region standardized fixed-design LD-forward genetic-score projection. All marginal components are retained; no per-variant joint-effect recovery, biological noise deletion or causal identification.',
        'formulas':deepcopy(FORMULAS),'references':deepcopy(REFERENCES)}


def example_forward():
    return {'method_id':'matched_filter','payload':{'genetic_forward':{
        'coordinate':COORDINATE,'region_id':'synthetic_LD_region','variant_ids':['V1','V2'],
        'effect_alleles':['A','G'],'ld_variant_ids':['V1','V2'],'ld_effect_alleles':['A','G'],
        'marginal_effects':[.2,.18],'joint_template':[1.,0.],'ld_correlation':[[1.,.9],[.9,1.]],
        'ld_measure':'signed_r','sample_size':100,'noise_variance':1.,'noise_variance_role':'supplied_known',
        'noise_variance_source':'Known residual variance in this synthetic fixed-design example',
        'trait_unit':'synthetic trait unit','standardization':STANDARDIZATION,
        'covariate_adjustment':'Centered design; no additional covariates in this synthetic illustration',
        'same_covariate_design_confirmed':True,'same_cohort_confirmed':True,
        'summary_cohort_id':'synthetic_fixed_design','ld_cohort_id':'synthetic_fixed_design',
        'summary_source':'Synthetic marginal sufficient statistics, not observed study data',
        'ld_reference_source':'The same synthetic standardized fixed design','ld_reference_version':'synthetic-v1'},
        'template_origin':'predefined','template_description':'Fixed one-marker joint template mapped through signed LD before observing outcomes',
        'provenance':{'synthetic':True,'description':'Input-schema illustration; no user research data'}},
        'config':{'credible_mass':.95},'synthetic':True}

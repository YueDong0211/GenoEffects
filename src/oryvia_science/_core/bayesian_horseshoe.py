"""Native global-local horseshoe regression in alias-aware GLS contrasts."""
from __future__ import annotations
import copy
import csv
import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy import linalg
import bayesian_sparse as sparse
from platform_runtime import find_executable, r_environment, r_library_code, run_bounded

HERE = Path(__file__).resolve().parent
METHOD_ID = 'bayesian_horseshoe'
SCHEMA = 'oryvia.bayesian_horseshoe.v1'
NATIVE_VERSION = '0.2.0'
PAYLOAD_KEYS = set(sparse.PAYLOAD_KEYS)
CONFIG_KEYS = {'tau_prior', 'tau', 'sigma_prior', 'sigma2', 'credible_mass',
               'burnin', 'draws', 'thin', 'chains', 'seed', 'kinship_h2', 'timeout'}
REFERENCES = [
    {'title': 'Carvalho, Polson and Scott (2010). The horseshoe estimator for sparse signals', 'url': 'https://doi.org/10.1093/biomet/asq017'},
    {'title': 'Bhattacharya, Chakraborty and Mallick (2016). Fast sampling with Gaussian scale mixture priors in high-dimensional regression', 'url': 'https://doi.org/10.1093/biomet/asw042'},
    {'title': 'horseshoe 0.2.0 archived source', 'url': 'https://cran.r-project.org/src/contrib/Archive/horseshoe/horseshoe_0.2.0.tar.gz'},
    {'title': 'horseshoe native model, scale-prior options and sampler implementation', 'url': 'https://raw.githubusercontent.com/cran/horseshoe/master/R/horseshoe.R'},
    {'title': 'Vehtari et al. (2021). Rank-Normalization, Folding, and Localization: An Improved R-hat for Assessing Convergence of MCMC', 'url': 'https://doi.org/10.1214/20-BA1221'},
]
FORMULAS = [{'id': 'horseshoe.model',
  'latex': 'y^*=X^*\\theta+\\epsilon,\\quad\\epsilon\\sim '
           'N(0,\\sigma^2I),\\quad\\theta_j\\mid\\lambda_j,\\tau,\\sigma\\sim '
           'N(0,\\sigma^2\\tau^2\\lambda_j^2),\\quad\\lambda_j\\sim C^+(0,1)',
  'meaning': 'Native global-local shrinkage shares a learned global scale while retaining a separate heavy-tailed '
             'local scale for each unique candidate column.',
  'symbols': {'r,p,y*,X*,theta': 'r=n-rank(C) residual contrasts, p retained unique candidate groups, response '
                                 'r-vector, standardized genotype r by p matrix and joint coefficient p-vector.',
              'epsilon,sigma^2': 'Independent Gaussian contrast residuals with positive variance in original '
                                 'phenotype-squared units.',
              'lambda_j,tau': 'Positive local and global shrinkage scales; C+(0,1) is a standard half-Cauchy '
                              'distribution.',
              'theta_j': 'Effect per one retained-sample genotype SD; exact identical columns share one group-total '
                         'coefficient and one prior, without member allocation.',
              'native_update': 'horseshoe0.2.0 uses Bhattacharya2016 when p>r, otherwise its Rue-style Cholesky '
                               'update; no outcome-selected algorithm switching.'},
  'units': 'y*, theta and sigma have phenotype unit U; X*, lambda and tau are dimensionless. Coefficient intervals '
           'are transformed to U per original predictor unit.',
  'assumptions': ['Gaussian additive model on the declared unique candidate universe after GLS nuisance elimination.',
                  'Full retained joint draws supply marginal posterior summaries; these are not PIPs, causal effects '
                  'or guaranteed active-signal repeated-sampling coverage.',
                  'Upstream phenotype-driven candidate selection and frozen covariance uncertainty are not '
                  'integrated back into the posterior.'],
  'reference_urls': ['https://doi.org/10.1093/biomet/asq017',
                     'https://doi.org/10.1093/biomet/asw042',
                     'https://raw.githubusercontent.com/cran/horseshoe/master/R/horseshoe.R']},
 {'id': 'horseshoe.contrasts',
  'latex': '\\Omega=(1-h)I+hK,\\quad W\\Omega W^\\top=I,\\quad y^*=Q_2^\\top Wy,\\quad X^*=Q_2^\\top WZ,\\quad '
           'Q_2^\\top WC=0',
  'meaning': 'The original covariance is whitened and nuisance columns, including the intercept, are integrated out '
             'through orthonormal residual contrasts. K and h are frozen before sampling.',
  'symbols': {'n,C,q,r': 'n complete subjects, full-rank intercept-plus-raw-covariate design n by q, q fixed columns '
                         'and r=n-q residual dimension.',
              'K,h,Omega': 'Retained-sample normalized K, fixed or null-REML covariance fraction h and n by n '
                           'dimensionless shape; no K means h=0.',
              'W,Q_2': 'Invertible n by n row whitening W=L^-1 and n by r orthonormal complement of W C, obtained by '
                       'full QR.',
              'Z,X*': 'Original genotype groups centered and divided by sample SD (ddof=1), then projected as '
                      'X*=Q_2^T WZ. Genotypes must be finite; missingness is handled upstream.',
              'y*': 'Q_2^T Wy retains original phenotype units and is not recentered or assigned another intercept '
                    'in the native sampler.'},
  'units': 'Whitening, K and Z are dimensionless; y* retains U. Contrast-space Gaussian variance has U^2.',
  'assumptions': ['Whitening is invertible and nuisance columns have full rank; exact aliases are grouped and '
                  'covariate-absorbed columns excluded with original IDs retained.',
                  'If null_reml estimates h from the phenotype, coefficient inference conditions on that fitted '
                  'shape; it does not integrate covariance uncertainty.',
                  'Residual contrasts eliminate nuisance means under the stated Gaussian model. Recovered nuisance '
                  'coefficients are conditional point estimates, not sampled nuisance posterior intervals.'],
  'reference_urls': ['https://doi.org/10.1093/biomet/asq017',
                     'https://doi.org/10.1093/biomet/asw042',
                     'https://raw.githubusercontent.com/cran/horseshoe/master/R/horseshoe.R']},
 {'id': 'horseshoe.original_units',
  'latex': '\\beta_j^{(s)}=\\theta_j^{(s)}/s_j',
  'meaning': 'Every draw is returned from standardized genotype units to the original genotype/phenotype units '
             'before summaries and MCMC diagnostics.',
  'symbols': {'s,j': 'Retained MCMC draw index s and retained unique candidate-group index j; distinct from genotype '
                     'scale s_j.',
              'theta_j^(s)': 'Joint coefficient draw on the complete-sample standardized genotype scale.',
              's_j': 'Positive sample SD (ddof=1) of the representative original genotype column on retained '
                     'phenotype/covariate-complete subjects, calculated before whitening.',
              'beta_j^(s)': 'Every draw divided by s_j before posterior means, equal-tail quantiles, posterior SD, '
                            'sign summaries and Monte Carlo diagnostics.',
              'aliases': 'All exact duplicate members retain the representative group-total coefficient; no '
                         'individual member effect is identified by copying the group coefficient.'},
  'units': 's_j has original predictor units; beta_j has U per dosage unit or carrier contrast. Genotype centering '
           'is absorbed into the recovered intercept.',
  'assumptions': ['Scale is finite and positive; constant and nuisance-absorbed columns are excluded.',
                  'Transformation is applied to retained draws, not merely point estimates or interval widths.',
                  'Posterior summaries remain model-conditional; correct unit transformation does not repair '
                  'upstream selection or interval miscalibration.'],
  'reference_urls': ['https://doi.org/10.1093/biomet/asq017',
                     'https://raw.githubusercontent.com/cran/horseshoe/master/R/horseshoe.R']},
 {'id': 'horseshoe.scale_priors',
  'latex': '\\tau\\sim C^+(0,1),\\qquad p(\\sigma^2)\\propto1/\\sigma^2',
  'meaning': 'Default native scale priors. The truncated global prior restricts tau to [1/p,1]; fixed tau and fixed '
             'sigma squared are explicit alternatives.',
  'symbols': {'tau,C+(0,1)': 'Global dimensionless half-Cauchy scale under default tau_prior=halfCauchy.',
              'sigma^2': 'Contrast residual variance in original phenotype-squared units; default '
                         'sigma_prior=Jeffreys uses density proportional to 1/sigma^2.',
              'p': 'Retained unique candidate count, at least two for the native adapter; truncatedCauchy restricts '
                   'tau support to [1/p,1].',
              'tau,sigma2_settings': 'Explicit fixed modes require supplied values. In learned modes these settings '
                                     'initialize the sampler rather than becoming biological constants.',
              'burnin,draws,thin,chains': 'Discarded iterations, retained draws per chain, thinning interval and '
                                          'independently seeded chains; burnin must be divisible by thin.'},
  'units': 'tau is dimensionless; sigma2 must be in U^2. Priors change shrinkage and are not significance '
           'thresholds.',
  'assumptions': ['Half-Cauchy, truncated and fixed alternatives define different models; defaults are not asserted '
                  'optimal for a new study.',
                  'The Jeffreys variance prior is improper; a proper well-defined posterior and adequate sampling '
                  'remain requirements, not guaranteed by its formula.',
                  'Fixed scales have no fabricated Rhat/ESS. Sampled coefficient/global/variance diagnostics and '
                  'interval sensitivity must be assessed separately from model validity.'],
  'reference_urls': ['https://doi.org/10.1093/biomet/asq017',
                     'https://raw.githubusercontent.com/cran/horseshoe/master/R/horseshoe.R']}]


def parameters(config=None):
    if config is not None and not isinstance(config, dict): raise ValueError('Horseshoe settings must be an object')
    c = dict(config or {})
    if set(c)-CONFIG_KEYS: raise ValueError('Unknown horseshoe settings: '+', '.join(sorted(set(c)-CONFIG_KEYS)))
    out = {'tau_prior': c.get('tau_prior', 'halfCauchy'), 'sigma_prior': c.get('sigma_prior', 'Jeffreys'),
           'kinship_h2': c.get('kinship_h2', 'null_reml')}
    if out['tau_prior'] not in ('halfCauchy', 'truncatedCauchy', 'fixed'): raise ValueError('Choose halfCauchy, truncatedCauchy or fixed tau_prior')
    if out['sigma_prior'] not in ('Jeffreys', 'fixed'): raise ValueError('Choose Jeffreys or fixed sigma_prior')
    if out['tau_prior']=='fixed' and 'tau' not in c: raise ValueError('A fixed tau must be supplied explicitly')
    if out['sigma_prior']=='fixed' and 'sigma2' not in c: raise ValueError('A fixed sigma2 in phenotype variance units must be supplied explicitly')
    for key, default, lo, hi, integer in [
        ('tau', 1, 1e-6, 100, False), ('sigma2', 1, 1e-12, 1e12, False),
        ('credible_mass', .95, .5, .999, False), ('burnin', 5000, 100, 100000, True),
        ('draws', 4000, 100, 20000, True), ('thin', 5, 1, 100, True),
        ('chains', 4, 2, 8, True), ('seed', 37, 0, 2**31-20, True),
        ('timeout', 7200, 30, 86400, True),
    ]: out[key] = sparse.number(c.get(key, default), key, lo, hi, integer)
    if out['kinship_h2'] != 'null_reml': out['kinship_h2'] = sparse.number(out['kinship_h2'], 'kinship_h2', 0, .999)
    if out['tau_prior'] == 'truncatedCauchy' and out['tau'] > 1: raise ValueError('Initial tau must lie within the truncated prior support')
    if out['burnin'] % out['thin']: raise ValueError('Native horseshoe burnin must be an exact multiple of thin to preserve retained-draw indices')
    if out['chains']*(out['burnin']+out['draws']*out['thin']) > 1_000_000: raise ValueError('Horseshoe MCMC settings exceed the iteration budget')
    return out


def _prepare(payload, config=None):
    cfg = parameters(config)
    if not isinstance(payload, dict) or set(payload)-PAYLOAD_KEYS: raise ValueError('Unknown horseshoe input fields')
    # Use exactly the established source accounting, full original-K validation,
    # genotype standardization, alias grouping and GLS residual space.
    prep_config = sparse.parameters({'kinship_h2': cfg['kinship_h2']})
    d = sparse._prepare(payload, prep_config)
    r, p = d['X'].shape
    _check_budget(cfg, r, p)
    if not np.isfinite(d['X']).all() or not np.isfinite(d['y']).all(): raise ValueError('GLS contrast values are nonfinite')
    native = {'X': d['X'].tolist(), 'y': d['y'].tolist(), 'scales': d['scales'].tolist(),
              'marker_ids': [payload['marker_ids'][g[0]] for g in d['groups']]}
    return d, cfg, native


def _check_budget(cfg, r, p):
    if p < 2: raise ValueError('Native horseshoe 0.2.0 needs at least two varying, non-absorbed candidate groups; use the single-effect model for a one-column design')
    if cfg['tau_prior'] == 'truncatedCauchy' and not 1/p <= cfg['tau'] <= 1: raise ValueError('Initial tau must lie in [1/p,1] for the retained unique candidate count')
    if p*cfg['draws']*cfg['chains'] > 20_000_000: raise ValueError('Horseshoe posterior coefficient draws exceed the memory budget')
    work = cfg['chains']*(cfg['burnin']+cfg['draws']*cfg['thin'])*min(r,p)**2*max(r,p)
    if work > 500_000_000_000: raise ValueError('Horseshoe dimensions and MCMC settings exceed the native computation budget')


def validate_input(payload, config=None):
    cfg = parameters(config)
    if not isinstance(payload, dict) or set(payload)-PAYLOAD_KEYS: raise ValueError('Unknown horseshoe input fields')
    # Pre-queue validation must not estimate h or construct its full residual
    # basis. Exact rank/alias conditions can be checked in the raw nuisance
    # space: invertible whitening cannot change whether X is in span(C).
    sparse.validate_input(payload, sparse.parameters({'kinship_h2': cfg['kinship_h2']}))
    y=np.asarray(payload['phenotype'],float)
    C=np.asarray(payload.get('covariates',[[] for _ in payload['sample_ids']]),float)
    keep=np.isfinite(y)&np.isfinite(C).all(axis=1)
    X=np.asarray(payload['genotype'],float)[keep]
    D=np.column_stack((np.ones(int(keep.sum())),C[keep]))
    scales=X.std(axis=0,ddof=1);groups={}
    for j in range(X.shape[1]):
        if scales[j]>1e-12:
            values=X[:,j].copy();values[values==0]=0.
            groups.setdefault(values.tobytes(),j)
    indices=list(groups.values())
    if indices:
        Z=(X[:,indices]-X[:,indices].mean(axis=0))/scales[indices]
        Q=linalg.qr(D,mode='economic')[0]
        residual=Z-Q@(Q.T@Z)
        count=int(np.sum(np.sum(residual*residual,axis=0)>1e-12))
    else:count=0
    dimension=int(keep.sum())-D.shape[1]
    _check_budget(cfg,dimension,count)
    has_K=payload.get('kinship')is not None
    if has_K and np.diag(np.asarray(payload['kinship'],float)[np.ix_(keep,keep)]).mean()<=0:
        raise ValueError('Retained-sample kinship must have positive mean diagonal')
    h=cfg['kinship_h2'] if has_K else 0.
    return {'status': 'READY', 'method_id': METHOD_ID, 'analysis_n': int(keep.sum()),
            'input_marker_n': len(payload['marker_ids']), 'unique_marker_n': count,
            'residual_dimension': dimension, 'kinship_h2': None if h=='null_reml' else h,
            'kinship_h2_setting': h, 'null_reml_deferred': h=='null_reml',
            'native_algorithm': 'Bhattacharya2016' if count>dimension else 'Rue2001',
            'config': cfg}


def availability(root=None):
    base = Path(root or HERE)
    ready = {'available': False, 'package': 'horseshoe', 'required_version': NATIVE_VERSION,
             'setup': 'Install horseshoe 0.2.0, jsonlite and posterior into the explicitly selected R library, and configure the platform-native Rscript. The standalone scientific tool does not require a workstation installation.'}
    exe = find_executable('Rscript', 'HAP_RSCRIPT', 'runtime/R/bin/Rscript.exe', root=base)
    if not exe: return {**ready, 'reason': 'Native Rscript is not configured'}
    code = r_library_code(base)+'oryvia_require("horseshoe");oryvia_require("posterior");oryvia_require("jsonlite");stopifnot(as.character(packageVersion("horseshoe"))=="0.2.0");cat("ORYVIA_HORSESHOE_READY")'
    try:
        run = run_bounded([str(exe), '--vanilla', '-e', code], env=r_environment(base), capture_output=True, text=True,
                             encoding='utf8', errors='replace', timeout=45, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.SubprocessError) as exc: return {**ready, 'reason': str(exc)}
    ok = run.returncode == 0 and 'ORYVIA_HORSESHOE_READY' in run.stdout
    return {**ready, 'available': ok, 'version': NATIVE_VERSION if ok else None, 'reason': None if ok else (run.stderr+run.stdout)[-2500:]}


def _run_native(payload, config, outdir=None, root=None):
    base = Path(root or HERE); ready = availability(base)
    if not ready['available']: raise ValueError('Native horseshoe is unavailable: '+str(ready.get('reason'))+'. '+ready['setup'])
    temp = tempfile.TemporaryDirectory(prefix='oryvia_horseshoe_') if outdir is None else None
    directory = Path(temp.name) if temp else Path(outdir); directory.mkdir(parents=True, exist_ok=True)
    try:
        bridge = (HERE/'bayesian_horseshoe.R').read_bytes(); runtime = (base/'r_runtime.R').read_bytes()
        (directory/'bayesian_horseshoe_native.R').write_bytes(bridge); (directory/'native_runtime.R').write_bytes(runtime)
        (directory/'input.json').write_text(json.dumps({'payload': payload, 'config': config}, ensure_ascii=False, allow_nan=False), encoding='utf8')
        exe = find_executable('Rscript', 'HAP_RSCRIPT', 'runtime/R/bin/Rscript.exe', root=base)
        try:
            with (directory/'native.log').open('w', encoding='utf8') as log:
                run = run_bounded([str(exe), '--vanilla', str((directory/'bayesian_horseshoe_native.R').resolve()), str(base), str(directory.resolve())],
                                     cwd=directory, env=r_environment(base), stdout=log, stderr=subprocess.STDOUT,
                                     timeout=config['timeout'], creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except subprocess.TimeoutExpired as exc: raise ValueError('Native horseshoe exceeded its configured time budget; no completed fit is reported') from exc
        if run.returncode: raise ValueError('Native horseshoe failed: '+(directory/'native.log').read_text(encoding='utf8', errors='replace')[-3500:])
        result = json.loads((directory/'native_result.json').read_text(encoding='utf8'))
        if result.get('native', {}).get('package') != 'horseshoe' or result['native'].get('version') != NATIVE_VERSION: raise ValueError('Native horseshoe package/version result mismatch')
        result['native'].update(adapter_sha256=hashlib.sha256(bridge).hexdigest(), runtime_sha256=hashlib.sha256(runtime).hexdigest())
        result['files'] = [] if temp else sorted(p.name for p in directory.iterdir() if p.is_file())
        return result
    finally:
        if temp: temp.cleanup()


def _diagnostic_passes(row, chains):
    values = [row.get(k) for k in ('rhat', 'ess_bulk', 'ess_tail', 'mcse_mean')]
    return (all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)
            and 0 < values[0] <= 1.01 and min(values[1:3]) >= 100*chains and values[3] >= 0)


def analyze(payload, config=None, outdir=None):
    d, cfg, native = _prepare(payload, config)
    result = _run_native(native, cfg, outdir)
    rows = result.get('rows', []); expected_count = len(d['groups'])
    if not isinstance(rows, list) or len(rows) != expected_count: raise ValueError('Native horseshoe coefficient count mismatch')
    for k, (row, group) in enumerate(zip(rows, d['groups'])):
        if row.get('marker_id') != payload['marker_ids'][group[0]]: raise ValueError('Native horseshoe coefficient identity mismatch')
        for key in ('effect', 'lower', 'upper', 'posterior_sd', 'probability_positive'):
            if not isinstance(row.get(key), (int, float)) or not math.isfinite(row[key]): raise ValueError('Native horseshoe posterior summary is nonfinite')
        row.update(mean=row['effect'], sd=row['posterior_sd'],
                   members=[payload['marker_ids'][i] for i in group], alias_n=len(group),
                   member_attribution='group_total' if len(group)>1 else 'individual_column',
                   effect_scale='original_genotype_and_phenotype_units',
                   input_marker_index=int(d['indices'][k]))
    ds = result.get('chain_diagnostics', []); ds = [ds] if isinstance(ds, dict) else ds
    expected = {'beta:'+row['marker_id'] for row in rows}
    if cfg['tau_prior'] != 'fixed': expected.add('tau')
    if cfg['sigma_prior'] != 'fixed': expected.add('sigma2')
    actual = [row.get('variable') for row in ds]
    full = len(actual) == len(expected) and set(actual) == expected
    quality = full and all(_diagnostic_passes(row, cfg['chains']) for row in ds)
    beta_original = np.array([r['effect'] for r in rows])
    beta_standardized = beta_original*d['scales']
    gamma = linalg.lstsq(d['WC'], d['Wy']-d['WZ']@beta_standardized)[0]
    intercept = float(gamma[0]-d['means']@beta_original)
    cov_names = payload.get('covariate_names', ['C'+str(i+1) for i in range(d['C'].shape[1]-1)])
    nuisance = [{'term': '(Intercept)', 'estimate': intercept, 'inference': 'conditional_point_estimate_only'}]
    nuisance += [{'term': name, 'estimate': float(value), 'inference': 'conditional_point_estimate_only'} for name, value in zip(cov_names, gamma[1:])]
    excluded_observations = [{'sample_id': payload['sample_ids'][i], 'reason': 'missing_phenotype_or_covariate'} for i in np.flatnonzero(~d['keep'])]
    hyper = result.get('hyperparameter_rows', [])
    diagnostic = {'input_n': len(payload['sample_ids']), 'analysis_n': int(d['keep'].sum()),
                  'residual_dimension': len(d['y']), 'input_marker_n': len(payload['marker_ids']),
                  'unique_marker_n': len(rows), 'kinship_h2': float(d['h2']),
                  'kinship_normalization': 'mean retained diagonal = 1',
                  'covariance_uncertainty': 'fixed identity or plug-in/manual kinship shape; h uncertainty is not sampled',
                  'mcmc_diagnostics_complete': full, 'mcmc_diagnostics_passed': quality,
                  'diagnostic_rule': 'Every reported beta and each sampled tau/sigma2: rank-normalized Rhat <= 1.01 and bulk/tail ESS >= 100 per chain; finite mean MCSE reported.',
                  'expected_diagnostic_variables': sorted(expected),
                  'alias_handling': 'Exact columns share a single group coefficient and prior; no arbitrary within-group attribution',
                  'coefficient_interval_scope': 'pointwise equal-tail marginal posterior, conditional on candidate universe, nuisance design and covariance shape',
                  'nuisance_inference': 'GLS point solution conditional on posterior mean beta; no nuisance credible interval is reported',
                  'active_signal_coverage_validated': False, 'causal_identification': False}
    out = {'schema': SCHEMA, 'method_id': METHOD_ID, 'status': 'complete' if quality else 'partial',
           'rows': rows, 'summary': {'analysis_n': diagnostic['analysis_n'], 'unique_marker_n': len(rows),
                                   'credible_mass': cfg['credible_mass'], 'tau_prior': cfg['tau_prior'], 'sigma_prior': cfg['sigma_prior']},
           'tables': {'marker_effects': rows, 'scale_parameters': hyper, 'chain_diagnostics': ds,
                      'nuisance_point_estimates': nuisance, 'excluded_markers': d['excluded'], 'excluded_samples': excluded_observations},
           'hyperparameter_rows': hyper, 'chain_diagnostic_rows': ds, 'nuisance_rows': nuisance,
           'excluded_rows': d['excluded'], 'excluded_sample_rows': excluded_observations,
           'model': {'intercept': intercept, 'covariate_coefficients': gamma[1:].tolist(),
                     'marker_coefficients': beta_original.tolist(), 'marker_indices': d['indices'].tolist(),
                     'nuisance_inference': 'conditional_point_estimates_only'},
           'config': cfg, 'parameters': cfg, 'diagnostics': diagnostic, 'native': result['native'],
           'provenance': copy.deepcopy(payload.get('provenance', {})), 'trait': payload.get('trait', 'phenotype'),
           'formulas': FORMULAS, 'references': REFERENCES, 'files': result.get('files', []),
           'scope': 'Native global-local horseshoe Gaussian regression on unique candidate columns after GLS nuisance elimination. Full beta draws yield model-conditional marginal posterior intervals, not PIPs, causal effects or a guarantee of nominal active-signal coverage. Exact aliases share one group-level prior and coefficient. Kinship shape and selected candidate universe are conditioned on; unmodelled upstream selection uncertainty is not restored.',
           'parameter_origin': 'Native horseshoe 0.2.0 uses the Bhattacharya et al. 2016 update when p exceeds the GLS residual dimension, and its Rue-style Cholesky update otherwise. The default half-Cauchy global prior and Jeffreys sigma-squared prior are learned jointly; fixed and truncated options are explicit. Posterior quantiles and MCSE are recomputed from retained draws rather than reconstructed from a significance statistic.'}
    json.dumps(out, allow_nan=False)
    if outdir is not None:
        directory = Path(outdir)
        for name, table in out['tables'].items():
            if not table: continue
            columns = list(dict.fromkeys(k for row in table for k in row))
            with (directory/(name+'.tsv')).open('w', encoding='utf8', newline='') as stream:
                writer = csv.writer(stream, delimiter='\t'); writer.writerow(columns)
                for row in table:
                    values = [json.dumps(row.get(k), ensure_ascii=False) if isinstance(row.get(k), (list, dict)) else row.get(k) for k in columns]
                    writer.writerow(["'"+v if isinstance(v, str) and v[:1] in '=+-@' else v for v in values])
        out['files'] = sorted({*out['files'], 'result.json', *(name+'.tsv' for name, table in out['tables'].items() if table)})
        (directory/'result.json').write_text(json.dumps(out, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf8')
    return out


def example():
    rng = np.random.default_rng(114)
    n = 70; p = 24; X = rng.binomial(2, .35, (n, p)); X[:,1] = X[:,0]
    C = rng.normal(size=(n, 2)); y = .6*C[:,0]+1.3*X[:,0]-.8*X[:,7]+rng.normal(size=n)
    return {'method_id': METHOD_ID, 'payload': {'sample_ids': ['MAT_'+str(i+1) for i in range(n)],
            'marker_ids': ['V'+str(i+1) for i in range(p)], 'genotype': X.tolist(), 'phenotype': y.tolist(),
            'covariates': C.tolist(), 'covariate_names': ['baseline1', 'baseline2'], 'trait': 'synthetic_continuous_trait',
            'provenance': {'synthetic': True, 'design': 'Two active effects and one declared exact column alias'}},
            'config': {'tau_prior': 'halfCauchy', 'sigma_prior': 'Jeffreys', 'burnin': 5000, 'draws': 4000,
                       'thin': 5, 'chains': 4, 'credible_mass': .95, 'kinship_h2': 0, 'seed': 37}, 'synthetic': True}

"""Explicit diploid variant-set burden and SKAT score tests.

The Gaussian route may use a declared fixed kinship covariance. The binary
route fits an independent-observation logistic null and optionally refits
that null under a parametric bootstrap. No SKAT-O search is performed.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from fractions import Fraction
from numbers import Real
from pathlib import Path

import numpy as np
from scipy import integrate, linalg, optimize, special, stats

METHOD_ID = 'variant_set'
SCHEMA = 'oryvia.variant_set.v1'
PAYLOAD_KEYS = {'sample_ids', 'outcome', 'genotype', 'variant_ids', 'variant_annotations',
                'sets', 'trait_type', 'genotype_encoding', 'genome_build', 'covariates',
                'covariate_names', 'kinship', 'trait', 'unit', 'provenance'}
CONFIG_KEYS = {'weight_mode', 'manual_weights', 'max_maf', 'max_missing', 'allele_orientation',
               'kinship_h2', 'residual_variance', 'correction', 'binary_resamples', 'seed',
               'integration_tolerance'}
LIMITS = {'samples': 3000, 'variants': 8192, 'cells': 1000000, 'covariates': 32,
          'sets': 128, 'set_size': 256, 'kinship_samples': 1000,
          'linear_algebra_work': 200000000, 'resampling_work': 200000000}
REFERENCES = [
    {'id': 'Wu2011', 'title': 'Wu et al. (2011). Rare-variant association testing for sequencing data with the sequence kernel association test.',
     'doi': '10.1016/j.ajhg.2011.05.029', 'url': 'https://pubmed.ncbi.nlm.nih.gov/21737059/',
     'supports': 'Covariate-adjusted variance-component score test and weighted chi-square null distribution.'},
    {'id': 'Lee2012', 'title': 'Lee, Wu and Lin (2012). Optimal tests for rare variant effects in sequencing association studies.',
     'doi': '10.1093/biostatistics/kxs014', 'url': 'https://doi.org/10.1093/biostatistics/kxs014',
     'supports': 'Burden and SKAT test complementary effect architectures. This module computes both separately, not SKAT-O.'},
    {'id': 'SKATmanual', 'title': 'SKAT package reference manual', 'url': 'https://cran.r-project.org/web/packages/SKAT/SKAT.pdf',
     'supports': 'Beta(1,25) dosage-multiplier weights, fixed mean imputation, explicit variant sets and binary resampling distinction.'},
    {'id': 'Chen2016', 'title': 'Chen et al. (2016). Small-sample kernel association tests for human genetic and microbiome association studies.',
     'doi': '10.1002/gepi.21934', 'url': 'https://doi.org/10.1002/gepi.21934',
     'supports': 'Finite-sample Gaussian kernel score conditional on the null residual sum of squares.'},
    {'id': 'Imhof1961', 'title': 'Imhof (1961). Computing the distribution of quadratic forms in normal variables.',
     'doi': '10.1093/biomet/48.3-4.419', 'url': 'https://doi.org/10.1093/biomet/48.3-4.419',
     'supports': 'Characteristic-function inversion for the survival probability of a weighted sum of central chi-square variables.'},
    {'id': 'SciPyQuad', 'title': 'SciPy QUADPACK integration reference',
     'url': 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html',
     'supports': 'Finite-interval and oscillatory infinite-interval quadrature, error estimates and convergence messages.'},
    {'id': 'Holm1979', 'title': 'Holm (1979). A simple sequentially rejective multiple test procedure.',
     'url': 'https://www.jstor.org/stable/4615733',
     'supports': 'Default familywise correction includes both tests for every declared set.'},
]
FORMULAS = [{'id': 'set.weights',
  'latex': 'a_j=\\mathrm{BetaPDF}(\\mathrm{MAF}_j;1,25),\\quad Z_{ij}=a_jG_{ij},\\quad K_G=ZZ^T',
  'meaning': 'a is the genotype multiplier; kernel diagonal weights are a squared. Missing dosage is imputed to the '
             'observed analysis-sample mean before covariate projection.',
  'symbols': {'i,j,n,p': 'Analysis-sample index, supplied variant index, common complete-case sample count and '
                         'variant count.',
              'MAF_j': 'min(f_j,1-f_j), f_j=mean(nonmissing ALT dosage)/2 within outcome/covariate-complete samples; '
                       'frequencies are pooled across binary groups.',
              'G_ij': 'Diploid dosage after observed-mean imputation; minor orientation optionally replaces ALT '
                      'dosage by 2-G when f_j>1/2. Original alleles and flips are retained.',
              'a_j': 'Default Beta(1,25) density as a dosage multiplier; manual mode instead supplies a nonnegative '
                     'exact-ID multiplier. Zero weights exclude a variant.',
              'Z,K_G': 'n by p weighted dosage matrix and n by n kernel. Kernel diagonal feature weights are a_j '
                       'squared, not a_j.'},
  'units': 'Dosage counts and multipliers are dimensionless. K_G has squared weighted-dosage scale; common overall '
           'kernel scaling cancels only when statistic and null eigenvalues are scaled together.',
  'assumptions': ['Explicit biallelic dosage annotations and set memberships precede the test; no phasing or '
                  'annotation-derived set construction occurs.',
                  'Imputation uses observed genotype means from the common analysis samples; it does not use '
                  'phenotype values to fill a dosage.',
                  'MAF/missingness/variation filters and directions are recorded; zero or non-estimable sets retain '
                  'their place in the declared testing family.'],
  'reference_urls': ['https://doi.org/10.1016/j.ajhg.2011.05.029',
                     'https://cran.r-project.org/web/packages/SKAT/SKAT.pdf']},
 {'id': 'set.gaussian',
  'latex': '\\Omega=(1-h)I+hK_0,\\quad P_C=I-C_w(C_w^TC_w)^{-1}C_w^T,\\quad U=Z_w^TP_Cy_w/\\widehat\\sigma,\\quad '
           'A=Z_w^TP_CZ_w',
  'meaning': 'Whitening uses the same declared fixed covariance for every set. The residual variance is supplied or '
             'estimated once from the null model.',
  'symbols': {'n,C,C_w': 'n complete samples; C is n by c full-rank intercept-plus-covariate design, with '
                         'nonintercept covariates centered/scaled using ddof=0. C_w is its row-whitened version.',
              'K_0,h,Omega': 'Retained-sample K normalized to mean diagonal one; explicitly fixed h in [0,1); '
                             'dimensionless positive-definite n by n row covariance shape. Without K, h=0.',
              'y_w,Z_w': 'Row-whitened centered phenotype and weighted/imputed dosage matrix; response centering is '
                         'absorbed by the intercept.',
              'P_C': 'n by n orthogonal projector onto the complement of C_w; code uses QR rather than '
                     'normal-equation inversion.',
              'widehat_sigma': 'Positive residual SD: supplied known SD or sqrt(null RSS/(n-rank(C))), fitted once '
                               'and frozen across sets.',
              'U,A': 'p_set-vector of standardized genotype scores and p_set by p_set score covariance for the '
                     'eligible members of the current set.'},
  'units': 'y_w and sigma have phenotype unit U; standardized scores, A and row covariance shapes use dimensionless '
           'dosage coordinates. Supplied residual_variance must have U^2.',
  'assumptions': ['Gaussian null with correct fixed row covariance and fixed genotype/covariate design.',
                  'A supplied known residual variance gives the Gaussian quadratic-form reference. Estimating '
                  'variance from the same null residuals requires the residual-sphere distribution for the primary P value. The older plug-in '
                  'chi-square result is reported separately as an '
                  'approximation.',
                  'h is not estimated or searched using set P values; this route does not fit a binary kinship '
                  'GLMM.'],
  'reference_urls': ['https://doi.org/10.1016/j.ajhg.2011.05.029',
                     'https://cran.r-project.org/web/packages/SKAT/SKAT.pdf']},
 {'id': 'set.binary',
  'latex': '\\mu=\\mathrm{logit}^{-1}(C\\widehat\\gamma),\\quad V=\\mathrm{diag}\\{\\mu_i(1-\\mu_i)\\},\\quad '
           'U=Z^T(y-\\mu),\\quad A=Z^T[V-VC(C^TVC)^{-1}C^TV]Z',
  'meaning': 'Independent-observation logistic null. No ordinal link, random effect or binary kinship model is '
             'fitted.',
  'symbols': {'y,mu': 'n binary responses and fitted Bernoulli probabilities from one independent-observation '
                      'logistic null.',
              'C,gamma_hat': 'n by c full-rank intercept-plus-standardized-covariate design and its ordinary finite '
                             'MLE; no prior or separation remedy is silently substituted.',
              'V': 'n by n diagonal Bernoulli variance matrix mu_i*(1-mu_i), distinct from a kinship covariance.',
              'Z,U,A': 'n by p_set weighted genotype design, p_set score vector and p_set by p_set '
                       'covariate-adjusted score covariance.',
              'V-VC(C^TVC)^-1C^TV': 'Nuisance-adjusted score variance; implemented through weighted QR factors.'},
  'units': 'Binary responses, probabilities, scores and genotype multipliers are dimensionless; gamma is log odds '
           'per standardized covariate SD.',
  'assumptions': ['Independent Bernoulli observations conditional on C; Gaussian residual_variance and kinship are '
                  'rejected on this route.',
                  'The logistic null must have a finite nonseparated MLE and stable information matrix.',
                  'Weighted-chi-square/chi-square score references are asymptotic; sparse cases or low counts '
                  'require separately assessed finite-sample calibration.'],
  'reference_urls': ['https://doi.org/10.1016/j.ajhg.2011.05.029',
                     'https://cran.r-project.org/web/packages/SKAT/SKAT.pdf']},
 {'id': 'set.tests',
  'latex': 'Q_{\\mathrm{SKAT}}=U^TU\\sim\\sum_k\\lambda_k(A)\\chi^2_{1,k},\\quad '
           'T_{\\mathrm{burden}}=\\frac{(\\boldsymbol{1}^TU)^2}{\\boldsymbol{1}^TA\\boldsymbol{1}}\\sim\\chi^2_1',
  'meaning': 'The shared factor one half is omitted from both statistic and eigenvalues, leaving tail probabilities '
             'unchanged. These are association tests, not causal effects.',
  'symbols': {'U,A': 'Score vector and score covariance on the same set/design and scale, from the selected Gaussian '
                     'or logistic null.',
              'lambda_k(A)': 'Strictly positive eigenvalues above the recorded tolerance measured against original '
                             'kernel scale; degenerate directions are omitted.',
              'chi^2_(1,k)': 'Independent central one-df chi-square variables in the mathematical null mixture.',
              'Q_SKAT': 'Squared score norm; the common one-half convention is omitted from both statistic and '
                        'eigenvalues.',
              '1,T_burden': 'All-ones member vector and signed-score sum squared divided by its variance; burden has '
                            'one degree of freedom only when its variance is positive.',
              'testing_family': 'Burden and SKAT for every declared set (2*set_n), with unresolved members kept at '
                                'one during adjustment only; default Holm, with explicit Bonferroni/BH/BY '
                                'alternatives.'},
  'units': 'Statistics, eigenvalue-weighted score coordinates and P values are dimensionless; the two separate tests '
           'do not estimate a set effect in phenotype units.',
  'assumptions': ['Known Gaussian variance and fixed covariance shape provide the Gaussian mixture reference; '
                  'with estimated Gaussian variance this is the comparison only. Logistic scores use an asymptotic reference.',
                  'A cancelling or unestimable burden is not substituted by SKAT. This module does not implement the '
                  'adaptively combined SKAT-O test.',
                  'Familywise interpretation requires valid marginal tests and a declared selection family; BH '
                  'additionally needs its independence/PRDS condition.'],
  'reference_urls': ['https://doi.org/10.1016/j.ajhg.2011.05.029',
                     'https://doi.org/10.1093/biostatistics/kxs014',
                     'https://cran.r-project.org/web/packages/SKAT/SKAT.pdf']},
 {'id': 'set.residual_sphere',
  'latex': r'Q\ \overset{d}{=}\ \nu\frac{\sum_{j=1}^{\nu}\lambda_j Z_j^2}{\sum_{j=1}^{\nu}Z_j^2},\quad P(Q\ge q)=P\!\left[\sum_{j=1}^{\nu}(\lambda_j-q/\nu)Z_j^2\ge0\right]',
  'meaning': 'Estimating variance from the same Gaussian residuals fixes their length. The remaining direction is uniform on the residual sphere. For a burden, Q/nu follows Beta(1/2,(nu-1)/2) when nu>1.',
  'units': 'Q has the scale of the kernel eigenvalues. P is dimensionless.',
  'symbols': {'nu': 'Sample count minus the rank of the whitened covariates.',
              'lambda_j': 'Eigenvalues of the fixed projected kernel, padded with zeros to residual dimension nu. For a standardized burden the sole positive eigenvalue is one.',
              'Z_j': 'Independent standard normal variables in the residual coordinates.',
              'q': 'Observed studentized quadratic score; the upper-tail comparison includes ties.'},
  'assumptions': ['Conditional Gaussian null with fixed covariance shape, design and prespecified kernel. The null variance is estimated as RSS/nu.',
                  'A kernel constant on the residual subspace yields P=1. A floating-point observation on the nonconstant upper boundary is reported as numerically unresolved.',
                  'Quadrature error measures numerical precision conditional on the model. Binary logistic scores retain their own reference.'],
  'source_anchors': ['variant_set.py:residual_sphere_sf', 'variant_set.py:analyze'],
  'reference_urls': ['https://doi.org/10.1002/gepi.21934', 'https://doi.org/10.1534/genetics.117.300395']},
 {'id': 'set.imhof',
  'latex': '\\Pr(Q>q)=\\frac12+\\frac1\\pi\\int_0^\\infty\\frac{\\sin[\\frac12\\sum_k\\arctan(\\lambda_ku)-\\frac12qu]}{u\\prod_k(1+\\lambda_k^2u^2)^{1/4}}\\,du',
  'meaning': 'Imhof inversion with recorded QUADPACK error estimates. Unresolved tails have no numerical P value; no '
             'moment approximation is silently substituted.',
  'symbols': {'Q,q': 'Positive central chi-square mixture random variable and observed nonnegative quadratic '
                     'statistic, distinct from the nuisance design.',
              'lambda_k': 'Positive mixture eigenvalues; common rescaling of all lambda and q leaves the tail '
                          'unchanged.',
              'u': 'Nonnegative characteristic-function integration variable; u*lambda_k and u*q are dimensionless.',
              'Pr(Q>q)': 'Survival probability, evaluated by finite-interval plus Fourier-tail QUADPACK integration; '
                         'one/equal-eigenvalue cases use scaled chi-square tails.',
              'integration_tolerance': 'Requested numerical absolute probability tolerance; not a test threshold, '
                                       'confidence interval or rigorous quadrature bound.'},
  'units': 'Q, q and lambda share the dimensionless score-square scale. The integral and resulting survival '
           'probability are dimensionless.',
  'assumptions': ['The formula is for independent central one-df chi-square components with positive weights, not a '
                  'noncentral or indefinite quadratic form.',
                  'General-mixture P is withheld unless integration converges and the tail exceeds both tolerance '
                  'and ten times the recorded error estimate.',
                  'Unresolved/underflow tails retain numerical diagnostics and are not replaced by zero or a hidden '
                  'moment approximation.'],
  'reference_urls': ['https://doi.org/10.1093/biomet/48.3-4.419',
                     'https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.quad.html']},
 {'id': 'set.bootstrap',
  'latex': 'y_i^{*(b)}\\sim\\mathrm{Bernoulli}(\\widehat\\mu_i),\\quad p_{\\mathrm{boot}}=\\frac{1+\\sum_{b=1}^B '
           'I(T_b^*\\geq T_{\\mathrm{obs}})}{B+1}',
  'meaning': 'Each binary null replicate is refitted, using the same complete-case samples, covariates, genotype '
             'weights and set definitions. This is a plug-in parametric bootstrap.',
  'symbols': {'y_i^*(b),mu_hat_i': 'Independent Bernoulli draw at fitted original logistic-null probability for '
                                   'analysis sample i and simulation b.',
              'B,T_obs,T_b^*': 'Prespecified binary_resamples (99..10000), observed burden/SKAT statistic and the '
                               'same statistic after refitting the null on each simulated response.',
              'exceedances': 'Count using the recorded relative roundoff comparison T_b^*>=T_obs*(1-1e-12), shared '
                             'simulated responses across sets.',
              'p_boot': '(1+exceedances)/(B+1), minimum resolution 1/(B+1); replaces the displayed binary P while '
                        'preserving its original asymptotic value.',
              'mcse': 'Reported sqrt(p_boot*(1-p_boot)/(B+1)) is a Monte Carlo precision estimate, not phenotype or '
                      'nuisance-estimation uncertainty.'},
  'units': 'Responses, statistics and tail probabilities are dimensionless; B is a simulation count, not an '
           'effective sample size.',
  'assumptions': ['Complete-case samples, genotype weights, imputation and set definitions stay fixed in every draw.',
                  'Every nonconstant logistic null is refitted; a failed fit stops calculation. Constant-outcome '
                  'draws have zero score and are counted explicitly.',
                  'This is a fitted-null parametric approximation, not exact permutation, SKATBinary moment/SPA/ER '
                  'calibration or whole-study selection repetition.'],
  'reference_urls': ['https://doi.org/10.1016/j.ajhg.2011.05.029',
                     'https://cran.r-project.org/web/packages/SKAT/SKAT.pdf',
                     'https://doi.org/10.2202/1544-6115.1585']}]


def _plain(value):
    if isinstance(value, np.ndarray): return _plain(value.tolist())
    if isinstance(value, np.generic): return _plain(value.item())
    if isinstance(value, dict): return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value): raise ArithmeticError('Non-finite result')
    return value


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode('utf8')).hexdigest()


def _number(value, name, low, high):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} must be a finite number in [{low}, {high}]')
    return float(value)


def _integer(value, name, low, high):
    v = _number(value, name, low, high)
    if int(v) != v: raise ValueError(name+' must be an integer')
    return int(v)


def _ids(value, n, name):
    if not isinstance(value, list) or len(value) != n or any(not isinstance(v, str) or not v.strip() or len(v) > 500 for v in value) or len(set(value)) != n:
        raise ValueError(name+' requires unique nonempty text IDs matching its dimension')
    return value.copy()


def _numeric(value, shape, name, missing=True):
    try: raw = np.asarray(value, dtype=object)
    except (ValueError, TypeError) as exc: raise ValueError(name+' must be rectangular') from exc
    if raw.shape != shape: raise ValueError(name+' dimensions do not match IDs')
    for v in raw.flat:
        if v is None and missing: continue
        _number(v, name, -1e100, 1e100)
    return np.asarray(value, dtype=float)


def _settings(config, variant_ids, has_K, trait_type):
    config = {} if config is None else config
    if not isinstance(config, dict) or set(config)-CONFIG_KEYS: raise ValueError('Unknown variant_set config fields')
    cfg = {'weight_mode': config.get('weight_mode', 'beta_1_25'), 'manual_weights': config.get('manual_weights'),
           'max_maf': _number(config.get('max_maf', .5), 'max_maf', 1e-8, .5),
           'max_missing': _number(config.get('max_missing', .15), 'max_missing', 0, .99),
           'allele_orientation': config.get('allele_orientation', 'minor'),
           'correction': config.get('correction', 'holm'),
           'binary_resamples': _integer(config.get('binary_resamples', 0), 'binary_resamples', 0, 10000),
           'seed': _integer(config.get('seed', 20261022), 'seed', 0, 2**32-1),
           'integration_tolerance': _number(config.get('integration_tolerance', 1e-9), 'integration_tolerance', 1e-12, 1e-4),
           'kinship_h2': _number(config.get('kinship_h2', 0.), 'kinship_h2', 0, 1-1e-6),
           'residual_variance': config.get('residual_variance')}
    if cfg['weight_mode'] not in ('beta_1_25', 'manual'): raise ValueError('weight_mode must be beta_1_25 or manual')
    if cfg['allele_orientation'] not in ('minor', 'alt'): raise ValueError('allele_orientation must be minor or alt')
    if cfg['correction'] not in ('holm', 'bonferroni', 'bh', 'by'): raise ValueError('Unknown multiple-testing correction')
    if cfg['weight_mode'] == 'manual':
        weights = cfg['manual_weights']
        if not isinstance(weights, dict) or set(weights) != set(variant_ids): raise ValueError('manual_weights must map every supplied variant ID exactly once')
        cfg['manual_weights'] = {v: _number(weights[v], 'manual weight', 0, 10000) for v in variant_ids}
        if not any(cfg['manual_weights'].values()): raise ValueError('At least one manual weight must be positive')
    elif cfg['manual_weights'] is not None: raise ValueError('manual_weights requires weight_mode=manual')
    if cfg['binary_resamples'] and not 99 <= cfg['binary_resamples'] <= 10000: raise ValueError('Use 0 or 99 to 10000 binary resamples')
    if not has_K and cfg['kinship_h2'] != 0: raise ValueError('kinship_h2 requires a supplied kinship')
    if has_K and 'kinship_h2' not in config: raise ValueError('Supplied Gaussian kinship requires an explicit fixed kinship_h2')
    if trait_type == 'binary' and (has_K or cfg['kinship_h2'] != 0 or cfg['residual_variance'] is not None): raise ValueError('Binary route fits logistic null without kinship or Gaussian variance')
    if trait_type == 'quantitative' and cfg['binary_resamples']: raise ValueError('binary_resamples requires a binary outcome')
    if cfg['residual_variance'] is not None: cfg['residual_variance'] = _number(cfg['residual_variance'], 'residual_variance', 1e-100, 1e100)
    return cfg


def _validated(payload, config):
    if not isinstance(payload, dict) or set(payload)-PAYLOAD_KEYS: raise ValueError('Unknown variant_set payload fields')
    ids = payload.get('sample_ids'); variants = payload.get('variant_ids')
    if not isinstance(ids, list) or not 12 <= len(ids) <= LIMITS['samples']: raise ValueError('Provide 12 to 3000 samples')
    if not isinstance(variants, list) or not 1 <= len(variants) <= LIMITS['variants']: raise ValueError('Provide 1 to 8192 variant IDs')
    n, p = len(ids), len(variants)
    if n*p > LIMITS['cells']: raise ValueError('Genotype matrix exceeds 1000000 cells')
    ids = _ids(ids, n, 'sample_ids'); variants = _ids(variants, p, 'variant_ids')
    if payload.get('genotype_encoding') != 'diploid_alt_dosage': raise ValueError('Explicit genotype_encoding=diploid_alt_dosage is required; carrier or haplotype matrices are not diploid dosages')
    build = payload.get('genome_build')
    if not isinstance(build, str) or not build.strip() or len(build) > 500: raise ValueError('Declare the source genome_build')
    typ = payload.get('trait_type')
    if typ not in ('quantitative', 'binary'): raise ValueError('trait_type must be quantitative or binary; ordinal traits need their own model')
    y = _numeric(payload.get('outcome'), (n,), 'outcome')
    if typ == 'binary' and not np.isin(y[np.isfinite(y)], [0., 1.]).all(): raise ValueError('Binary outcomes must use explicit 0/1 coding')
    G = _numeric(payload.get('genotype'), (n, p), 'genotype')
    if np.any((G[np.isfinite(G)] < 0)|(G[np.isfinite(G)] > 2)): raise ValueError('Diploid ALT dosage must be in [0,2]')
    annotations = payload.get('variant_annotations')
    if not isinstance(annotations, list) or len(annotations) != p: raise ValueError('Every variant requires variant_annotations with explicit REF and ALT alleles')
    meta = {}
    for row in annotations:
        if not isinstance(row, dict) or set(row)-{'variant_id', 'ref', 'alt', 'chromosome', 'position'}: raise ValueError('Unknown variant annotation fields')
        vid = row.get('variant_id')
        if not isinstance(vid, str) or vid not in variants or vid in meta: raise ValueError('variant_annotations must cover exact unique variant IDs')
        for key in ('ref', 'alt'):
            v = row.get(key)
            if not isinstance(v, str) or not v.strip() or ',' in v or len(v) > 10000: raise ValueError('Each variant requires a single explicit REF and ALT allele')
        if row['ref'] == row['alt']: raise ValueError('REF and ALT must differ')
        if 'chromosome' in row and (not isinstance(row['chromosome'], str) or not row['chromosome'].strip()): raise ValueError('chromosome must be text')
        if 'position' in row: _integer(row['position'], 'position', 1, 2**53-1)
        meta[vid] = copy.deepcopy(row)
    sets = payload.get('sets')
    if not isinstance(sets, list) or not 1 <= len(sets) <= LIMITS['sets']: raise ValueError('Provide 1 to 128 explicit variant sets')
    lookup = {v: j for j, v in enumerate(variants)}; set_ids = []; memberships = []
    for row in sets:
        if not isinstance(row, dict) or set(row) != {'set_id', 'variant_ids'}: raise ValueError('Each set requires exactly set_id and variant_ids')
        sid = row['set_id']; members = row['variant_ids']
        _ids([sid], 1, 'set_id')
        if sid in set_ids: raise ValueError('Duplicate set_id')
        if not isinstance(members, list) or not 1 <= len(members) <= LIMITS['set_size']: raise ValueError('A set requires 1 to 256 explicit variant IDs')
        _ids(members, len(members), 'set variant IDs')
        if any(v not in lookup for v in members): raise ValueError('A set refers to an unknown variant ID')
        set_ids.append(sid); memberships.append([lookup[v] for v in members])
    names = payload.get('covariate_names', [])
    if not isinstance(names, list) or len(names) > LIMITS['covariates']: raise ValueError('Provide at most 32 named covariates')
    names = _ids(names, len(names), 'covariate_names')
    if any(v.lower() == 'intercept' for v in names): raise ValueError('The intercept is added automatically')
    C = _numeric(payload.get('covariates', [[] for _ in ids]), (n, len(names)), 'covariates')
    K = None; kinfo = {'provided': False}
    if payload.get('kinship') is not None:
        if n > LIMITS['kinship_samples']: raise ValueError('Dense kinship supports at most 1000 original samples')
        K = _numeric(payload['kinship'], (n, n), 'kinship', False)
        scale = max(float(np.max(np.abs(K))), 1e-100)
        if np.max(np.abs(K-K.T)) > 1e-10*scale: raise ValueError('Kinship must be symmetric in original sample order')
        K = (K+K.T)/2
        eig, U = linalg.eigh(K); tol = np.finfo(float).eps*n*max(abs(eig[0]), abs(eig[-1]), 1e-100)*64
        if eig[0] < -tol: raise ValueError('Kinship must be positive semidefinite including excluded samples')
        diag = float(np.trace(K)/n)
        if diag <= 0: raise ValueError('Kinship must have a positive mean diagonal')
        kinfo = {'provided': True, 'original_mean_diagonal': diag, 'minimum_eigenvalue': float(eig[0]),
                 'roundoff_eigenvalues_clipped': bool(np.any(eig < 0)), 'alignment': 'Original sample_ids order'}
        if np.any(eig < 0): K = (U*np.maximum(eig, 0))@U.T
    cfg = _settings(config, variants, K is not None, typ)
    complete = np.isfinite(y)&np.isfinite(C).all(axis=1)
    excluded = [{'sample_id': s, 'reason': 'missing_outcome' if not np.isfinite(y[i]) else 'missing_covariate'} for i, s in enumerate(ids) if not complete[i]]
    if complete.sum() < max(12, len(names)+5): raise ValueError('Insufficient complete-case samples or residual degrees of freedom')
    n_used = int(complete.sum()); y = y[complete]; C = C[complete]; G = G[complete]
    if typ == 'binary' and min(int(y.sum()), int(n_used-y.sum())) < 2: raise ValueError('Binary null requires at least two cases and two controls')
    center = C.mean(axis=0); scale = C.std(axis=0)
    if np.any(scale == 0): raise ValueError('Remove constant covariates; the intercept is automatic')
    D = np.column_stack((np.ones(n_used), (C-center)/scale))
    singular = linalg.svdvals(D); ranktol = np.finfo(float).eps*max(D.shape)*64*singular[0]
    if np.any(singular <= ranktol): raise ValueError('Covariates are rank deficient')
    if K is not None:
        K = K[np.ix_(complete, complete)]; kinfo['analysis_mean_diagonal'] = float(np.trace(K)/n_used)
        if kinfo['analysis_mean_diagonal'] <= 0: raise ValueError('Analysis-sample kinship must have a positive mean diagonal')
        K = K/kinfo['analysis_mean_diagonal']
    work = sum(n_used*len(m)**2+len(m)**3 for m in memberships)
    if work > LIMITS['linear_algebra_work']: raise ValueError('Set decomposition exceeds its work budget')
    bwork = cfg['binary_resamples']*n_used*(D.shape[1]**2*100+sum(len(m) for m in memberships))
    if bwork > LIMITS['resampling_work']: raise ValueError('Binary null-refitting exceeds its resampling work budget')
    provenance = payload.get('provenance', {})
    if not isinstance(provenance, (dict, str)): raise ValueError('provenance must be an object or source description')
    _digest(payload)
    info = {}
    for key, default in [('trait', 'phenotype'), ('unit', 'original phenotype unit')]:
        val = payload.get(key, default)
        if not isinstance(val, str) or not val.strip() or len(val) > 500: raise ValueError(key+' must be nonempty text')
        info[key] = val
    return {'raw_ids': ids, 'ids': [s for s, keep in zip(ids, complete) if keep], 'variants': variants,
            'G': G, 'y': y, 'D': D, 'K': K, 'kinship': kinfo, 'config': cfg, 'meta': meta,
            'set_ids': set_ids, 'memberships': memberships, 'excluded': excluded, 'names': names,
            'covariate_center': center, 'covariate_scale': scale, 'trait_type': typ, 'info': info,
            'genome_build': build, 'provenance': copy.deepcopy(provenance), 'work': work, 'bootstrap_work': bwork}


def validate_input(payload, config=None):
    d = _validated(payload, config)
    return {'valid': True, 'method_id': METHOD_ID, 'sample_n': len(d['ids']),
            'source_sample_n': len(d['raw_ids']), 'variant_n': len(d['variants']),
            'set_n': len(d['set_ids']), 'config': d['config'], 'trait_type': d['trait_type']}


def weighted_chi_square_sf(q, eigenvalues, tolerance=1e-9):
    """Imhof central positive-mixture survival, with explicit numerical status.

    QUADPACK estimates are numerical error estimates, not confidence intervals
    or mathematical error bounds. Exact one/equal-eigenvalue cases avoid the
    subtraction in characteristic-function inversion.
    """
    q = _number(q, 'quadratic statistic', 0, 1e300)
    lam = np.asarray(eigenvalues, dtype=float)
    if lam.ndim != 1 or not len(lam) or len(lam) > 256 or not np.isfinite(lam).all() or np.any(lam <= 0): raise ValueError('Provide 1 to 256 positive finite eigenvalues')
    tolerance = _number(tolerance, 'integration tolerance', 1e-12, 1e-4)
    scale = float(lam.max()); lam = lam/scale; q = q/scale
    if q == 0: return {'pvalue': 1., 'estimate': 1., 'absolute_error_estimate': 0., 'status': 'ok', 'method': 'support_boundary', 'evaluations': 0}
    if len(lam) == 1 or np.ptp(lam) <= np.finfo(float).eps*16:
        p = float(stats.chi2.sf(q/lam[0], len(lam)))
        return {'pvalue': p if p > 0 else None, 'estimate': p, 'absolute_error_estimate': 0.,
                'status': 'ok' if p > 0 else 'floating_point_tail_underflow', 'method': 'exact_scaled_chi_square', 'evaluations': 0}
    def parts(u):
        v = lam*u
        return .5*float(np.arctan(v).sum()), math.exp(-.25*float(np.log1p(v*v).sum()))/u
    def integrand(u):
        if u == 0: return .5*(float(lam.sum())-q)
        theta, amplitude = parts(u)
        return math.sin(theta-.5*q*u)*amplitude
    def cosine(u):
        theta, amplitude = parts(u)
        return math.sin(theta)*amplitude
    def sine(u):
        theta, amplitude = parts(u)
        return math.cos(theta)*amplitude
    # Separate the tail into Fourier cosine and sine integrals. This avoids
    # missing remote oscillations in a generic infinite-interval transform.
    results = [integrate.quad(integrand, 0., 1., epsabs=tolerance*.25, epsrel=tolerance*.25, limit=500, full_output=1),
               integrate.quad(cosine, 1., np.inf, weight='cos', wvar=.5*q, epsabs=tolerance*.25, limit=500, limlst=500, full_output=1),
               integrate.quad(sine, 1., np.inf, weight='sin', wvar=.5*q, epsabs=tolerance*.25, limit=500, limlst=500, full_output=1)]
    messages = [str(row[3]) for row in results if len(row) > 3]
    estimate = .5+(results[0][0]+results[1][0]-results[2][0])/math.pi
    error = float(sum(row[1] for row in results)/math.pi+np.finfo(float).eps*16)
    good = not messages and math.isfinite(estimate) and error <= tolerance and -error <= estimate <= 1+error
    resolved = good and estimate > max(tolerance, 10*error)
    return {'pvalue': float(min(1., estimate)) if resolved else None,
            'estimate': float(estimate) if math.isfinite(estimate) else None,
            'absolute_error_estimate': error if math.isfinite(error) else None,
            'status': 'ok' if resolved else 'tail_below_numerical_resolution' if good else 'quadrature_not_converged',
            'method': 'Imhof_QUADPACK_QAGSE_QAWFE', 'requested_absolute_tolerance': tolerance,
            'evaluations': sum(row[2]['neval'] for row in results), 'messages': messages,
            'error_scope': 'QUADPACK absolute numerical error estimate; not a statistical interval or rigorous bound.'}


def residual_sphere_sf(statistic, eigenvalues, degrees, tolerance):
    """Upper tail of nu * sum(lambda_i * Z_i**2) / sum(Z_i**2), Z iid N(0,1).

    The residual-space spectrum is padded with zeros. For two distinct roots
    the fraction on the higher eigenspace is Beta. Otherwise invert the signed
    quadratic form at zero. Exponential tilting on the small-probability side
    avoids subtracting nearly equal numbers. No saddlepoint approximation is used.
    """
    roots = np.asarray(eigenvalues, dtype=float)
    if not len(roots) or len(roots) > degrees or degrees < 1 or np.any(roots <= 0):
        raise ValueError('Positive kernel spectrum must fit within the residual space')
    values, counts = np.unique(roots, return_counts=True)
    if len(roots) < degrees:
        values = np.r_[0., values]
        counts = np.r_[degrees - len(roots), counts]

    def result(prob, method, error=0., log_p=None, status='ok'):
        return {'pvalue': prob, 'estimate': prob, 'log_pvalue': log_p,
                'status': status, 'method': method, 'residual_df': degrees,
                'absolute_error_estimate': error}

    if len(values) == 1:
        # All directions give the same statistic. Inclusive tail for a null draw.
        return result(1., 'constant_on_residual_sphere', log_p=0.)
    # Only three binary64 values enter the exact affine coordinate. Keeping
    # this ratio exact until its final division resolves clustered eigenvalues.
    q = Fraction.from_float(float(statistic))
    qmin = degrees*Fraction.from_float(float(values[0]))
    qmax = degrees*Fraction.from_float(float(values[-1]))
    if q <= qmin:
        return result(1., 'lower_support', log_p=0.)
    if q >= qmax:
        # A statistic computed from the same floating-point data can round
        # onto the upper support. A continuous zero tail cannot be certified.
        return result(None, 'upper_support', status='at_numerical_upper_support')
    # Translate before scaling so that representable gaps between nearly equal
    # roots survive. The null distribution is invariant to this affine change.
    lower = values[0]
    span = values[-1] - lower
    upper_fraction = float((qmax - q) / (qmax - qmin))
    x = float((q - qmin) / (qmax - qmin))
    values = (values - lower) / span
    if len(values) == 2:
        frac = upper_fraction
        prob = float(special.betainc(counts[0]/2, counts[1]/2, frac))
        return result(prob if prob > 0 else None, 'residual_sphere_beta',
                      log_p=math.log(prob) if prob > 0 else None,
                      status='ok' if prob > 0 else 'floating_point_tail_underflow')

    # Bound the small lower tail before rescaling a subnormal observation.
    # The total direction weight above the minimum has an exact beta law.
    gap = values[1] - values[0]
    if x < values[1]:
        bound = float(special.betainc((degrees-counts[0])/2, counts[0]/2,
                                      (x-values[0])/gap))
        if bound <= np.finfo(float).eps/4:
            return result(1., 'lower_tail_rounding_bound', error=bound, log_p=0.)
    coef = values - x
    coef[-1] = upper_fraction
    reverse = float(counts @ coef) > 0
    if reverse:
        coef = -coef
    # Work in units of the largest positive coefficient, putting the MGF
    # pole at 1/2 and retaining precision close to the support.
    coef = coef / float(np.max(coef))
    mean = float(counts @ coef)
    sd = math.sqrt(2 * float(counts @ (coef**2)))
    if abs(mean) <= 0.25 * sd:
        def integrand(u):
            if u == 0:
                return float(counts @ coef)
            z = 2*u*coef
            angle = 0.5 * float(counts @ np.arctan(z))
            amplitude = math.exp(-0.5 * float(counts @ np.log(np.hypot(1., z))))
            return amplitude * math.sin(angle) / u
        integral = integrate.quad(integrand, 0., np.inf, epsabs=tolerance/4,
                                  epsrel=tolerance/4, full_output=1, limit=450)
        tail = .5 + integral[0]/math.pi
        log_scale = 0.
    else:
        tilt = optimize.brentq(lambda s: float(counts @ (coef/(1-2*s*coef))),
                               0., np.nextafter(.5, 0.), xtol=1e-300,
                               rtol=4*np.finfo(float).eps)
        scaled = 2*tilt*coef/(1-2*tilt*coef)
        log_scale = -0.5 * float(counts @ np.log1p(-2*tilt*coef))
        def integrand(u):
            z = scaled*u
            angle = 0.5 * float(counts @ np.arctan(z))
            amplitude = math.exp(-0.5 * float(counts @ np.log(np.hypot(1., z))))
            return amplitude * (math.cos(angle) + u*math.sin(angle))/(1+u*u)
        integral = integrate.quad(integrand, 0., np.inf, epsabs=tolerance/4,
                                  epsrel=tolerance/4, full_output=1, limit=450)
        tail = integral[0]/math.pi
    err = float(integral[1]/math.pi + 16*np.finfo(float).eps)
    if len(integral) > 3 or not math.isfinite(tail) or tail <= 10*err or err > tolerance:
        return result(None, 'residual_sphere_fourier', error=err*math.exp(log_scale),
                      status='quadrature_not_resolved')
    log_tail = min(0., log_scale + math.log(tail))
    p = -math.expm1(log_tail) if reverse else math.exp(log_tail)
    log_p = math.log(p) if p > 0 else log_tail if not reverse else None
    return result(p if p > 0 else None, 'residual_sphere_fourier',
                  err*math.exp(log_scale), log_p,
                  'ok' if p > 0 else 'floating_point_tail_underflow')


def _logistic_null(y, D):
    if np.all(y == y[0]): return {'mu': np.full(len(y), y[0]), 'residual': np.zeros(len(y)), 'coef': None, 'iterations': 0, 'boundary': True}
    b = np.zeros(D.shape[1]); b[0] = special.logit(float(y.mean()))
    for iteration in range(1, 101):
        eta = D@b; mu = special.expit(eta); w = mu*(1-mu); score = D.T@(y-mu)
        if float(np.max(np.abs(score))) <= 1e-9*max(1, len(y)):
            # A small score also occurs when coefficients diverge under
            # separation. Resolve that case by a geometric feasibility check,
            # rather than declaring an infinite MLE numerically converged.
            if np.min(w) < math.sqrt(np.finfo(float).eps):
                signed = (2*y-1)[:, None]*D
                dimension = D.shape[1]
                separation = optimize.linprog(-np.r_[signed.sum(axis=0), -signed.sum(axis=0)],
                    A_ub=np.vstack((np.column_stack((-signed, signed)), np.ones((1, 2*dimension)))),
                    b_ub=np.r_[np.zeros(len(y)), 1.], bounds=(0, None), method='highs')
                if not separation.success: raise ValueError('Logistic null separation check did not converge')
                if -float(separation.fun) > math.sqrt(np.finfo(float).eps): raise ValueError('Logistic null has complete or quasi-complete separation; no finite ordinary MLE')
            if np.min(w) < np.finfo(float).eps*64: raise ValueError('Logistic null is numerically at its boundary')
            return {'mu': mu, 'residual': y-mu, 'coef': b, 'iterations': iteration, 'boundary': False}
        H = D.T@(w[:, None]*D)
        try: step = linalg.solve(H, score, assume_a='pos')
        except linalg.LinAlgError as exc: raise ValueError('Logistic null information matrix is singular') from exc
        old = float(np.sum(np.logaddexp(0, eta)-y*eta)); alpha = 1.
        for _ in range(40):
            candidate = b+alpha*step; z = D@candidate
            value = float(np.sum(np.logaddexp(0, z)-y*z))
            if value <= old-1e-4*alpha*float(score@step)+1e-12: break
            alpha *= .5
        else: raise ValueError('Logistic null line search failed')
        b = candidate
    raise ValueError('Logistic null did not converge in 100 iterations')


def _adjust(pvalues, method):
    # Null/unresolved hypotheses remain members of the declared family.
    raw = np.array([1. if p is None else p for p in pvalues]); m = len(raw)
    order = np.argsort(raw, kind='stable'); ranked = raw[order]
    if method == 'bonferroni': adjusted = raw*m
    else:
        if method == 'holm': tmp = np.maximum.accumulate(ranked*np.arange(m, 0, -1))
        else:
            factor = sum(1/j for j in range(1, m+1)) if method == 'by' else 1.
            tmp = np.minimum.accumulate((ranked*m*factor/np.arange(1, m+1))[::-1])[::-1]
        adjusted = np.empty(m); adjusted[order] = tmp
    return [None if p is None else float(min(1., a)) for p, a in zip(pvalues, adjusted)]


def _prepare_variants(d):
    G, cfg = d['G'].copy(), d['config']; qc = []; usable = np.ones(G.shape[1], dtype=bool)
    for j, vid in enumerate(d['variants']):
        column = G[:, j]; observed = np.isfinite(column); count = int(observed.sum()); reasons = []
        frequency = float(column[observed].mean()/2) if count else None
        maf = min(frequency, 1-frequency) if frequency is not None else None
        missing = 1-count/len(column); flip = frequency is not None and frequency > .5 and cfg['allele_orientation'] == 'minor'
        if not count: reasons.append('all_missing')
        if missing > cfg['max_missing']: reasons.append('missing_fraction_exceeds_declared_cutoff')
        if count and float(np.ptp(column[observed])) <= np.finfo(float).eps*16: reasons.append('no_observed_dosage_variation')
        if maf is not None and maf > cfg['max_maf']: reasons.append('maf_exceeds_declared_cutoff')
        weight = cfg['manual_weights'][vid] if cfg['weight_mode'] == 'manual' else float(stats.beta.pdf(maf, 1, 25)) if maf is not None else 0.
        if weight == 0: reasons.append('zero_weight')
        if count:
            column[~observed] = 2*frequency
            if flip: column[:] = 2-column
        else: column[:] = 0.
        if reasons: usable[j] = False
        qc.append({**d['meta'][vid], 'source_alt_frequency': frequency, 'maf': maf,
                   'observed_samples': count, 'missing_samples': len(column)-count, 'missing_fraction': missing,
                   'alt_to_ref_flipped': flip, 'effect_allele': d['meta'][vid]['ref' if flip else 'alt'],
                   'orientation': cfg['allele_orientation'], 'dosage_multiplier': weight, 'kernel_diagonal_weight': weight**2,
                   'imputed_source_alt_dosage': 2*frequency if count else None,
                   'minor_allele_count_observed': 2*count*maf if count else None,
                   'included': not bool(reasons), 'exclusion_reasons': reasons})
        G[:, j] = column*weight
    return G, usable, qc


def _score_covariance(Z, residual, D, mu=None):
    if mu is None:
        Uc, _ = linalg.qr(D, mode='economic'); projected = Z-Uc@(Uc.T@Z)
        A = projected.T@projected
    else:
        root = np.sqrt(mu*(1-mu)); Uc, _ = linalg.qr(D*root[:, None], mode='economic')
        zroot = Z*root[:, None]; projected = zroot-Uc@(Uc.T@zroot)
        A = projected.T@projected
    U = Z.T@residual
    return U, (A+A.T)/2


def analyze(payload, config=None, outdir=None):
    d = _validated(payload, config); original = _digest(payload); cfg = d['config']; n = len(d['ids'])
    G, usable, qc = _prepare_variants(d); y, D = d['y'], d['D']; typ = d['trait_type']; sigma2 = None
    if typ == 'binary':
        null = _logistic_null(y, D); mu = null['mu']; residual = null['residual']; Z = G
        model = {'model': 'logistic independent observations', 'iterations': null['iterations'], 'coef': null['coef'],
                 'cases': int(y.sum()), 'controls': int(n-y.sum()), 'covariance_fraction': None}
        fitted = mu; null_D = D
    else:
        # An intercept is already in D. Centre the response before whitening
        # to avoid losing a small measured variation behind a large offset.
        response_center = float(y.mean()); centered_y = y-response_center
        if d['K'] is not None:
            ev, U = linalg.eigh(d['K']); variance = 1-cfg['kinship_h2']+cfg['kinship_h2']*np.maximum(ev, 0)
            wy = (U.T@centered_y)/np.sqrt(variance); null_D = (U.T@D)/np.sqrt(variance[:, None]); Z = (U.T@G)/np.sqrt(variance[:, None])
        else: wy, null_D, Z = centered_y, D, G
        coef, _, rank, _ = linalg.lstsq(null_D, wy); residual = wy-null_D@coef
        rss = float(residual@residual)
        numerical_rss_floor = (np.finfo(float).eps*max(null_D.shape)*64)**2*float(wy@wy)
        if cfg['residual_variance'] is None and rss <= numerical_rss_floor: raise ValueError('Gaussian null residual variation is numerically zero after covariate adjustment')
        sigma2 = cfg['residual_variance'] if cfg['residual_variance'] is not None else float(residual@residual/(n-rank))
        if sigma2 <= np.finfo(float).tiny or not math.isfinite(sigma2): raise ValueError('Gaussian null has no stable residual variation')
        residual = residual/math.sqrt(sigma2); mu = None; coef[0] += response_center; fitted = D@coef
        model = {'model': 'Gaussian fixed covariance', 'coef': coef, 'residual_variance': sigma2,
                 'variance_source': 'supplied_known' if cfg['residual_variance'] is not None else 'null_RSS_over_residual_df',
                 'residual_df': n-int(rank), 'covariance_fraction': cfg['kinship_h2'],
                 'response_center_for_numerics': response_center, 'numerical_null_rss_floor': numerical_rss_floor,
                 'null_reference': 'Gaussian weighted chi-square with supplied variance' if cfg['residual_variance'] is not None else 'Finite-sample residual-sphere law conditional on the null RSS and fixed Gaussian covariance shape'}
    rows = []; memberships = []; spectral = []; prepared = []; integral_receipts = []
    for sid, declared in zip(d['set_ids'], d['memberships']):
        use = [j for j in declared if usable[j]]; local = Z[:, use]
        for j in declared: memberships.append({'set_id': sid, 'variant_id': d['variants'][j], 'included': bool(usable[j]), 'exclusion_reasons': qc[j]['exclusion_reasons']})
        scores, A = _score_covariance(local, residual, null_D, mu)
        sphere = typ == 'quantitative' and cfg['residual_variance'] is None
        if sphere and len(use):
            eigen, eigenvectors = linalg.eigh(A)
        else:
            eigen = linalg.eigvalsh(A) if len(use) else np.array([])
        # Compare residual eigenvalues with the original kernel scale. A
        # projected genotype exactly explained by C can leave only roundoff;
        # scaling tolerance to that roundoff would incorrectly call it rank 1.
        kernel_scale = float(np.sum(local*local))
        threshold = max(kernel_scale, 1e-300)*np.finfo(float).eps*max(n, len(use), 1)*64
        positive = eigen[eigen > threshold]
        for k, value in enumerate(eigen): spectral.append({'set_id': sid, 'index': k+1, 'eigenvalue': float(value), 'retained': bool(value > threshold), 'rank_tolerance': threshold})
        qs = float(scores@scores); variance = float(A.sum()); qb = float(scores.sum()**2/variance) if variance > threshold*max(1, len(use)) else None
        if sphere and len(positive) < len(eigen):
            retained_scores = eigenvectors[:, eigen > threshold].T @ scores
            qs = float(retained_scores @ retained_scores)
        if len(positive): receipt = weighted_chi_square_sf(qs, positive, cfg['integration_tolerance'])
        else: receipt = {'pvalue': None, 'status': 'no_estimable_variant_subspace', 'absolute_error_estimate': None, 'method': 'not_run'}
        comparison_skat = receipt['pvalue']
        prepared.append({'set_id': sid, 'indices': use, 'skat': qs, 'burden': qb})
        burden_p = float(stats.chi2.sf(qb, 1)) if qb is not None else None
        burden_status = 'no_estimable_burden' if qb is None else 'floating_point_tail_underflow' if burden_p == 0 else 'ok'
        if burden_p == 0: burden_p = None
        comparison_burden = burden_p
        if sphere:
            df = model['residual_df']
            if len(positive):
                receipt = residual_sphere_sf(qs, positive, df, cfg['integration_tolerance'])
            if qb is not None:
                burden_tail = residual_sphere_sf(qb, [1.], df, cfg['integration_tolerance'])
                burden_p, burden_status = burden_tail['pvalue'], burden_tail['status']
        integral_receipts.append({'set_id': sid, **receipt})
        for test, statistic, p, status in [('burden', qb, burden_p, burden_status),
                                          ('skat', qs if len(positive) else None, receipt['pvalue'], receipt['status'])]:
            rows.append({'set_id': sid, 'test': test, 'status': status, 'sample_n': n,
                         'declared_variant_n': len(declared), 'used_variant_n': len(use), 'effective_kernel_rank': len(positive),
                         'statistic': statistic, 'pvalue': p, 'asymptotic_pvalue': comparison_burden if test == 'burden' else comparison_skat,
                         'calibration': 'logistic_asymptotic' if typ == 'binary' else 'Gaussian_known_variance' if cfg['residual_variance'] is not None else 'Gaussian_residual_sphere',
                         'pvalue_adjusted': None, 'correction': cfg['correction'], 'testing_family_n': 2*len(d['set_ids'])})
    calibration = []; B = cfg['binary_resamples']
    if B:
        rng = np.random.default_rng(cfg['seed']); exceed = np.zeros(len(rows), dtype=int); boundaries = 0
        for _ in range(B):
            simulated = rng.binomial(1, mu).astype(float); boot = _logistic_null(simulated, D)
            boundaries += int(boot['boundary'])
            for j, setdata in enumerate(prepared):
                U, A = _score_covariance(G[:, setdata['indices']], boot['residual'], D, boot['mu'])
                values = [float(U.sum()**2/A.sum()) if A.sum() > np.finfo(float).tiny else 0., float(U@U)]
                for k, val in enumerate(values):
                    observed = rows[2*j+k]['statistic']
                    if observed is not None: exceed[2*j+k] += int(val >= observed*(1-1e-12))
        for i, row in enumerate(rows):
            if row['statistic'] is None: continue
            p = (1+int(exceed[i]))/(B+1)
            row.update({'pvalue': p, 'status': 'ok', 'calibration': 'logistic_refitted_parametric_bootstrap'})
            calibration.append({'set_id': row['set_id'], 'test': row['test'], 'replicates': B,
                                'exceedances': int(exceed[i]), 'pvalue': p, 'minimum_resolvable_p': 1/(B+1),
                                'monte_carlo_standard_error': math.sqrt(p*(1-p)/(B+1)),
                                'constant_outcome_replicates': boundaries, 'null_refitted': True, 'seed': cfg['seed']})
    for row, corrected in zip(rows, _adjust([r['pvalue'] for r in rows], cfg['correction'])): row['pvalue_adjusted'] = corrected
    complete = all(row['pvalue'] is not None for row in rows)
    sample_table = [{'sample_id': sid, 'outcome': float(observed), 'null_fitted': float(fit)} for sid, observed, fit in zip(d['ids'], y, fitted)]
    result = {'schema': SCHEMA, 'method_id': METHOD_ID, 'status': 'complete' if complete else 'partial',
              'rows': rows, 'summary': {**d['info'], 'trait_type': typ, 'genome_build': d['genome_build'],
                  'sample_n': n, 'source_sample_n': len(d['raw_ids']), 'excluded_sample_n': len(d['excluded']),
                  'variant_n': len(d['variants']), 'eligible_variant_n': int(usable.sum()), 'set_n': len(d['set_ids']),
                  'testing_family_n': len(rows), 'resolved_tests': sum(row['pvalue'] is not None for row in rows),
                  'binary_resamples': B, 'kinship_h2': cfg['kinship_h2']},
              'config': cfg, 'formulas': FORMULAS, 'references': REFERENCES,
              'tables': {'set_tests': rows, 'variant_qc': qc, 'set_memberships': memberships,
                         'eigenvalues': spectral, 'numerical_integration': integral_receipts,
                         'binary_calibration': calibration, 'excluded_samples': d['excluded'], 'null_observations': sample_table},
              'diagnostics': {'null_model': model, 'kinship': d['kinship'], 'source_sample_ids': d['raw_ids'],
                  'analysis_sample_ids': d['ids'], 'covariate_names': ['intercept']+d['names'],
                  'covariate_center': d['covariate_center'], 'covariate_scale': d['covariate_scale'],
                  'linear_algebra_work': d['work'], 'resampling_work': d['bootstrap_work'], 'limits': LIMITS,
                  'binary_small_sample': bool(typ == 'binary' and min(int(y.sum()), int(n-y.sum())) < 20),
                  'reference_scope': 'Binary chi-square references are asymptotic; parametric bootstrap is a fitted-null calibration, not SKATBinary moment/SPA/ER calibration.' if typ == 'binary' else model['null_reference']},
              'parameter_origin': {'weight_mode': 'Prespecified Beta(1,25) genotype multipliers from SKAT; manual positive/zero weights are supplied by exact variant ID.',
                  'max_maf': 'Declared inclusion cutoff; default 0.5 includes common and rare variants. Use 0.01 or 0.05 only when defined by the study design.',
                  'max_missing': 'Declared sample-completeness filter; default 0.15 matches SKAT package missing-cutoff convention.',
                  'allele_orientation': 'Default minor-allele orientation from analysis-sample dosage frequency. Original REF/ALT, frequency and flips are retained.',
                  'kinship_h2': 'Explicitly fixed Gaussian covariance fraction; never estimated using set-test P values.',
                  'residual_variance': 'Known Gaussian phenotype variance in original squared units, or one null RSS estimate frozen across sets.',
                  'correction': 'One family contains burden and SKAT for every declared set, including unresolved tests. Holm is valid under arbitrary dependence; BH assumes independence/PRDS; BY permits arbitrary dependence.',
                  'binary_resamples': 'Prespecified null-bootstrap count; minimum attainable Monte Carlo P is 1/(B+1). No outcome-driven stopping.',
                  'integration_tolerance': 'Numerical absolute probability precision; not an association threshold.'},
              'scope': 'Explicit biallelic diploid dosage sets with quantitative Gaussian or independent binary logistic outcomes. Association, not causal inference; no phase inference, ordinal/kinship GLMM, SKAT-O, SPA or annotation-derived set construction.',
              'provenance': {'input_sha256': original, 'input_unchanged': True, 'source': d['provenance'],
                  'analysis_sample_ids_sha256': _digest(d['ids']), 'genotype_encoding': 'diploid_alt_dosage',
                  'frequency_source': 'Nonmissing dosages in complete outcome/covariate analysis samples, pooled over binary outcome groups.',
                  'missing_genotype_handling': 'Fixed observed-mean dosage imputation within analysis sample; no phenotype or carrier recoding.',
                  'multiple_testing_family': 'Both burden and SKAT for every explicitly declared set; failed/unresolved members retained at P=1 only during adjustment.'}}
    if _digest(payload) != original: raise AssertionError('Source input changed')
    result = _plain(result); json.dumps(result, allow_nan=False)
    if outdir is not None:
        folder = Path(outdir); folder.mkdir(parents=True, exist_ok=True)
        (folder/'variant_set.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
        for name, records in result['tables'].items():
            columns = list(dict.fromkeys(key for row in records for key in row))
            with (folder/(name+'.tsv')).open('w', encoding='utf8', newline='') as handle:
                writer = csv.writer(handle, delimiter='\t', lineterminator='\n'); writer.writerow(columns)
                def cell(v):
                    if isinstance(v, (list, dict)): return json.dumps(v, ensure_ascii=False)
                    if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@')): return "'"+v
                    return v
                writer.writerows([cell(row.get(key)) for key in columns] for row in records)
    return result


def example():
    rng = np.random.default_rng(20261023); n = 96
    G = rng.binomial(2, [.035, .06, .12, .20, .70, .035], size=(n, 6)).astype(float)
    G[2, 0] = np.nan; c = rng.normal(size=n)
    y = 2+.3*c+.35*np.nan_to_num(G[:, 0])-.25*G[:, 1]+rng.normal(size=n)
    variants = [f'synthetic_v{j+1}' for j in range(G.shape[1])]
    return {'method_id': METHOD_ID, 'payload': {'sample_ids': [f'synthetic_{i+1:03d}' for i in range(n)],
            'outcome': y.tolist(), 'genotype': [[None if not math.isfinite(v) else float(v) for v in row] for row in G],
            'variant_ids': variants, 'variant_annotations': [{'variant_id': v, 'ref': 'A', 'alt': 'G', 'chromosome': 'synthetic_chr1', 'position': 1000+j*100} for j, v in enumerate(variants)],
            'sets': [{'set_id': 'synthetic_gene_A', 'variant_ids': variants[:3]}, {'set_id': 'synthetic_region_B', 'variant_ids': variants[2:]}],
            'trait_type': 'quantitative', 'genotype_encoding': 'diploid_alt_dosage', 'genome_build': 'synthetic_assembly_v1',
            'covariates': c[:, None].tolist(), 'covariate_names': ['baseline'], 'trait': 'synthetic quantitative phenotype',
            'unit': 'synthetic unit', 'provenance': {'source': 'Declared synthetic example; no study data'}},
            'config': {'weight_mode': 'beta_1_25', 'max_maf': .5, 'max_missing': .15, 'allele_orientation': 'minor',
                       'kinship_h2': 0., 'correction': 'holm', 'binary_resamples': 0, 'seed': 20261022, 'integration_tolerance': 1e-9},
            'synthetic': True}

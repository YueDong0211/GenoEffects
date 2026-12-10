"""Covariance-aware projections onto an explicitly supplied condition template.

This is a conditional Gaussian linear model, not signal deletion, gene fine
mapping, posterior inclusion inference, or causal identification. No covariance,
template, row selection, or nuisance column is learned implicitly.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
import math
from numbers import Real

import numpy as np
from scipy.linalg import cholesky, norm, qr, solve_triangular
from scipy.stats import norm as normal
from scipy.stats import chi2


MAX_ROWS = 20000
MAX_CONDITIONS = 128
MAX_MATRIX_CELLS = 2000000
TEMPLATE_ORIGINS = frozenset({'predefined', 'external', 'independent_training', 'same_data_exploratory'})
PAYLOAD_KEYS = frozenset({'profiles', 'row_ids', 'condition_ids', 'template', 'noise_covariance',
                          'nuisance', 'nuisance_names', 'provenance', 'template_origin',
                          'template_description', 'covariance_origin', 'genetic_forward'})
CONFIG_KEYS = frozenset({'credible_mass', 'gaussian_residual_reference_confirmed'})
SCOPE_EN = ('Covariance-weighted projection onto an explicitly supplied condition template, with Normal uncertainty '
            'conditional on that template and one supplied noise covariance shared across rows. Original-unit template, nuisance and '
            'off-template components are retained. Same-data templates are exploratory; scores do not identify causal genes.')
SCOPE_ZH = ('对明确输入的条件模板作协方差加权投影，正态不确定性条件于该模板和各行共用的输入噪声协方差。'
            '保留原单位的模板分量、干扰分量和模板外残差。同数据学习的模板仅作探索，分数不识别因果基因。')

FORMULAS = [{'id': 'template_model',
  'label': 'Declared template and nuisance model',
  'latex': '\\mathbf{b}_j=a_j\\mathbf{t}+\\mathbf{B}\\boldsymbol{\\gamma}_j+\\boldsymbol{\\epsilon}_j,\\quad\\boldsymbol{\\epsilon}_j\\sim '
           'N(0,\\boldsymbol{\\Omega})',
  'symbols': {'b_j': 'p by 1 observed profile for row j across explicitly aligned conditions',
              't': 'p by 1 supplied condition template',
              'B': 'p by q supplied nuisance design; q may be zero and no intercept is added implicitly',
              'a_j': 'scalar template amplitude for profile j',
              'gamma_j': 'q by 1 nuisance coefficients for that row',
              'epsilon_j': 'p by 1 conditional error',
              'Omega': 'p by p supplied strictly positive-definite noise covariance, shared across rows'},
  'units': 'b_j, a_j times t and B gamma_j share the declared profile measurement units. Omega has their pairwise '
           'products; amplitude units depend on the supplied template scale.',
  'assumptions': ['This formula describes the legacy full-rank condition-profile path, not the separate '
                  'genetic_forward LD projection.',
                  'Template, nuisance columns and condition covariance are explicit inputs, not learned automatically. '
                  'Their Gaussian sampling interpretation is conditional on the supplied model.',
                  'A shared covariance is not automatically valid for effect rows with different standard-error '
                  'patterns; neither causal identity nor posterior gene inclusion is inferred.'],
  'reference_urls': ['https://doi.org/10.1103/PhysRevX.6.041015', 'https://doi.org/10.1103/PhysRevResearch.2.043298'],
  'meaning': 'Describe each supplied profile as a template amplitude, declared nuisance components and remaining '
             'error. The linear decomposition alone does not identify a causal signal; Normal references additionally '
             'require the stated Gaussian and known-covariance conditions.'},
 {'id': 'nuisance_precision',
  'label': 'Precision after removing declared nuisances',
  'latex': '\\mathbf{P}=\\boldsymbol{\\Omega}^{-1}-\\boldsymbol{\\Omega}^{-1}\\mathbf{B}(\\mathbf{B}^{\\top}\\boldsymbol{\\Omega}^{-1}\\mathbf{B})^{-1}\\mathbf{B}^{\\top}\\boldsymbol{\\Omega}^{-1}',
  'symbols': {'Omega': 'p by p supplied positive-definite covariance',
              'B': 'p by q nuisance design whose whitened columns have full rank',
              'P': 'p by p symmetric nuisance-adjusted precision operator; P B=0',
              'B_transpose_Omega_inverse_B': 'q by q invertible nuisance information matrix; the nuisance subtraction '
                                             'is absent when q=0'},
  'units': 'P has reciprocal covariance units; t-transpose P t has inverse-squared amplitude units.',
  'assumptions': ['The expression is evaluated by Cholesky whitening, column-normalized QR and orthogonal projection '
                  'rather than explicit inverses or normal equations.',
                  'Changing nuisance-column units does not change their span; zero or dependent nuisance columns '
                  'remain invalid.',
                  'Template amplitude requires the whitened template to lie outside the nuisance span; no added jitter '
                  'or penalty creates identifiability.'],
  'reference_urls': ['https://doi.org/10.1109/TAES.2017.2766538'],
  'meaning': 'Project away the declared nuisance design in the supplied covariance metric. A direction confounded with '
             'that design cannot be assigned an independent template amplitude.'},
 {'id': 'matched_amplitude',
  'label': 'Conditional template amplitude and signed SNR',
  'latex': '\\widehat{a}_j=\\frac{\\mathbf{t}^{\\top}\\mathbf{P}\\mathbf{b}_j}{\\mathbf{t}^{\\top}\\mathbf{P}\\mathbf{t}},\\quad\\mathrm{SE}(\\widehat{a}_j)=(\\mathbf{t}^{\\top}\\mathbf{P}\\mathbf{t})^{-1/2},\\quad '
           'Z_j=\\widehat{a}_j/\\mathrm{SE}(\\widehat{a}_j)',
  'symbols': {'hat_a_j': 'conditional generalized-least-squares template amplitude for profile j',
              't_P_b_j': 'covariance-weighted template/profile inner product after nuisance projection',
              't_P_t': 'strictly positive scalar information for template amplitude',
              'SE_hat_a': 'conditional amplitude standard error with supplied covariance treated as exact',
              'Z_j': 'dimensionless signed template signal-to-noise ratio'},
  'units': 'Amplitude and its SE share the template-amplitude unit; Z is dimensionless. Rescaling t changes '
           'amplitude/SE reciprocally while preserving its fitted component.',
  'assumptions': ['The supplied template is identifiable after nuisance adjustment and covariance is strictly positive '
                  'definite.',
                  'The SE and Normal interpretation condition on the supplied template, nuisance design and exact '
                  'covariance; estimation and selection uncertainty are not integrated.',
                  'A signed SNR is not a discovery-calibrated P value, a causal-effect probability or evidence of a '
                  'specific gene.'],
  'reference_urls': ['https://doi.org/10.1103/PhysRevX.6.041015', 'https://doi.org/10.1103/PhysRevResearch.2.043298'],
  'meaning': 'Estimate the signed template amplitude by generalized least squares and report its model-based sampling '
             'SE and amplitude-to-SE ratio, conditional on the supplied template, covariance and nuisances.'},
 {'id': 'conditional_interval',
  'label': 'Known-covariance Normal interval',
  'latex': '\\widehat{a}_j\\ \\pm\\ \\Phi^{-1}((1+c)/2)\\,\\mathrm{SE}(\\widehat{a}_j)',
  'symbols': {'hat_a_j': 'conditional template-amplitude estimate',
              'c': 'requested interval mass in (0,1)',
              'Phi_inverse': 'standard-Normal quantile function',
              'SE_hat_a': 'known-covariance conditional amplitude standard error'},
  'units': 'Estimate, SE and interval endpoints share amplitude units; c and the quantile are dimensionless.',
  'assumptions': ['The interval is conditional on the fixed Gaussian linear model with correctly supplied covariance; '
                  'it is not an interval integrating covariance or template-estimation uncertainty.',
                  'Same-data learned templates produce exploratory intervals without selection adjustment.',
                  'This Normal interval belongs to the legacy condition-profile model and is distinct from uncertainty '
                  'in the genetic_forward LD model.'],
  'reference_urls': ['https://doi.org/10.1103/PhysRevResearch.2.043298'],
  'meaning': 'Construct a central Normal-model interval for the amplitude at the declared coverage c, conditional on a '
             'fixed template/design and correct known Gaussian sampling covariance. It is not a model-free interval '
             'for an original biological or causal effect.'},
 {'id': 'component_reconstruction',
  'label': 'Original-unit reconstruction',
  'latex': '\\mathbf{b}_j=\\widehat{a}_j\\mathbf{t}+\\mathbf{B}\\widehat{\\boldsymbol{\\gamma}}_j+\\mathbf{r}_j',
  'symbols': {'b_j': 'p by 1 original observed profile',
              'hat_a_j_t': 'p by 1 fitted template component',
              'B_hat_gamma_j': 'p by 1 fitted nuisance component',
              'r_j': 'p by 1 retained off-template residual'},
  'units': 'Every component retains the original observed profile units on each condition axis.',
  'assumptions': ['Reconstruction uses the same supplied alignment, template and nuisance model; no original '
                  'observation is overwritten.',
                  'Off-template residuals can contain real weak/sparse effects or template mismatch and are not '
                  'classified or deleted as noise.',
                  'This additive component audit does not identify a causal mechanism.'],
  'reference_urls': ['https://doi.org/10.1103/PhysRevX.6.041015'],
  'meaning': 'Retain the fitted template component, nuisance component and residual in the original profile units. The '
             'removed or residual components are not automatically classified as experimental noise.'},
 {'id': 'residual_geometry',
  'label': 'Whitened residual model check',
  'latex': '\\mathbf{D}=[L^{-1}\\mathbf{B},L^{-1}\\mathbf{t}],\\quad '
           'Q_j=\\|(I-H_{\\mathbf{D}})L^{-1}\\mathbf{b}_j\\|_2^2,\\quad\\nu=p-q-1',
  'symbols': {'L': 'p by p lower Cholesky factor with L L-transpose=Omega',
              'D': 'p by (q+1) full-rank whitened design formed from nuisance columns and template',
              'H_D': 'p by p orthogonal projector onto the whitened design span',
              'Q_j': 'dimensionless squared norm of profile j in the whitened design’s orthogonal complement',
              'p_q': 'number of conditions and nuisance columns',
              'nu': 'p-q-1 residual degrees of freedom'},
  'units': 'Whitened residual coordinates, Q and residual degrees of freedom are dimensionless.',
  'assumptions': ['Only the full-rank condition-profile branch uses this formula. Genetic-forward projections may have '
                  'singular LD and a different effective-rank model.',
                  'Full QR computes the orthogonal complement without subtracting large fitted profiles; scaled '
                  'log-energy arithmetic preserves representable information at numeric extremes.',
                  'Q and its degrees of freedom are descriptive geometry by default. A chi-square reference needs the '
                  'separate explicit sampling assumptions.'],
  'reference_urls': ['https://doi.org/10.1017/S0305004100016595'],
  'meaning': 'Measure residual energy after whitening and projection onto the full fitted design. The residual degrees '
             'of freedom use the number of coordinates minus the full-rank nuisance columns and estimable template '
             'column.'},
 {'id': 'template_information_retained',
  'label': 'Template information retained after nuisance adjustment',
  'latex': '\\eta=\\frac{\\|(I-H_{L^{-1}\\mathbf{B}})L^{-1}\\mathbf{t}\\|_2^2}{\\|L^{-1}\\mathbf{t}\\|_2^2}\\in(0,1],\\quad\\mathrm{SE}(\\widehat '
           'a)/\\mathrm{SE}_0(\\widehat a)=\\eta^{-1/2}',
  'symbols': {'t_w': 'p by 1 covariance-whitened template L-inverse t',
              'B_w': 'p by q covariance-whitened nuisance matrix',
              'H_B_w': 'orthogonal nuisance-span projector, zero when q=0',
              'eta': 'positive fraction of whitened template squared norm retained after nuisance adjustment',
              'SE_0': 'conditional amplitude SE if nuisance coefficients were known rather than estimated',
              'SE': 'conditional amplitude SE when the declared nuisance coefficients are estimated'},
  'units': 'eta and SE/SE_0 are dimensionless; both SE values use amplitude units.',
  'assumptions': ['The template and covariance remain fixed in the comparison; eta measures precision lost to nuisance '
                  'geometry, not a biological importance or gene-inclusion weight.',
                  'A template exactly or numerically in the nuisance span is rejected, rather than assigned a '
                  'meaningful zero-information effect.',
                  'Norm ratios avoid squaring extreme template scales or using ill-conditioned normal equations.'],
  'reference_urls': ['https://doi.org/10.1017/S0305004100016595'],
  'meaning': 'Compare weighted template information after and before removing nuisances. The corresponding SE '
             'inflation measures loss of template separability, not explained biological variation or a gene-discovery '
             'probability.'},
 {'id': 'residual_reference',
  'label': 'Optional fixed Gaussian model-check reference',
  'latex': 'Q_j\\mid\\{\\text{fixed design, correct known }\\Omega,\\epsilon_j\\sim '
           'N(0,\\Omega)\\}\\sim\\chi^2_\\nu,\\quad\\nu>0',
  'symbols': {'Q_j': 'whitened residual energy for one supplied profile',
              'nu': 'positive residual projection rank p-q-1',
              'chi2_nu': 'chi-square reference distribution with nu degrees of freedom',
              'Omega': 'correct exactly known sampling covariance, shared by profiles in this declared model',
              'epsilon_j': 'Gaussian per-profile errors under the declared sampling model'},
  'units': 'Residual energy and reference probabilities are dimensionless; nu is a count.',
  'assumptions': ['No reference probability is supplied by default. A true Boolean confirmation declares Gaussian '
                  'errors, correct known covariance and template, nuisance columns, condition axes and row family '
                  'fixed independently of responses.',
                  'Under the model-check null, the conditional mean lies in the declared template-plus-nuisance span. '
                  'Same-data templates or recorded same-data selection remain descriptive; nu=0 has no reference '
                  'probability.',
                  'Reference probabilities are unadjusted model checks across every supplied profile, not discovery P '
                  'values, causal probabilities or automatic noise-deletion rules. Cross-profile independence and '
                  'multiplicity adjustment are not asserted.'],
  'reference_urls': ['https://doi.org/10.1017/S0305004100016595', 'https://doi.org/10.1103/PhysRevResearch.2.043298'],
  'meaning': 'Provide an optional upper-tail chi-square model-check reference only for a fixed external design, '
             'positive residual degrees of freedom and correct known Gaussian covariance. Data-estimated templates or '
             'covariance do not inherit this reference automatically.'}]
FORMULAS.append({
    'id': 'matched.component_closure', 'label': 'Independent residual reconstruction',
    'latex': r'z=L^{-1}b,\quad r_*=LUU^\top z,\quad r=b-\hat a t-B\hat\gamma,\quad \Delta_k=|r_k-r_{*,k}|',
    'meaning': 'Compare the exported component residual with the orthogonal-complement projection. Absolute error uses the original units. The scaled diagnostic compares conditions of different magnitudes.',
    'symbols': {'L': 'lower Cholesky factor of the noise covariance', 'U': 'orthonormal complement of the whitened design', 'k': 'condition', 'b': 'one supplied profile'},
    'units': 'Absolute discrepancy has the input units; the scaled discrepancy is dimensionless.',
    'assumptions': ['The supplied covariance is positive definite and the template is identifiable after adjustment.', 'Numerical agreement tests decomposition, not biological fit.'],
    'reference_urls': ['https://www.netlib.org/lapack/lug/node39.html'],
})

REFERENCES = [
    {'id': 'Abbott2016Matched', 'title': 'Abbott et al. (2016). Binary Black Hole Mergers in the First Advanced LIGO Observing Run',
     'doi': '10.1103/PhysRevX.6.041015', 'url': 'https://doi.org/10.1103/PhysRevX.6.041015',
     'supports': 'Appendix A: noise-weighted template filtering and separate empirical background calibration. The present module uses finite-dimensional supplied covariance, not gravitational-wave data or a time-series search.'},
    {'id': 'Kammoun2018ANMF', 'title': 'Kammoun et al. (2018). Optimal Design of the Adaptive Normalized Matched Filter Detector Using Regularized Tyler Estimators',
     'doi': '10.1109/TAES.2017.2766538', 'url': 'https://doi.org/10.1109/TAES.2017.2766538',
     'supports': 'Dependence of adaptive template detection on covariance estimation and calibration. This module does not fit a Tyler estimator or import radar false-alarm thresholds.'},
    {'id': 'Talbot2020Noise', 'title': 'Talbot and Thrane (2020). Gravitational-wave astronomy with an uncertain noise power spectral density',
     'doi': '10.1103/PhysRevResearch.2.043298', 'url': 'https://doi.org/10.1103/PhysRevResearch.2.043298',
     'supports': 'Estimated noise uncertainty changes the likelihood even for underlying Gaussian noise. Conditional Normal intervals here do not integrate uncertainty in the supplied covariance.'},
    {'id': 'Cochran1934Quadratic', 'title': 'Cochran (1934). The distribution of quadratic forms in a normal system, with applications to the analysis of covariance',
     'doi': '10.1017/S0305004100016595', 'url': 'https://doi.org/10.1017/S0305004100016595',
     'supports': 'An orthogonal projection of fixed-design standardized Gaussian errors has a chi-square squared norm with degrees of freedom equal to the projection rank. This is a conditional model check, not a biological discovery probability.'},
]


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(name + ' must contain real numeric values, not booleans or strings')
    try:
        result = float(value)
    except (OverflowError,ValueError):
        raise ValueError(name + ' must contain finite real values') from None
    if not np.isfinite(result):
        raise ValueError(name + ' must contain finite values')
    return result


def _sequence(value, name):
    if not isinstance(value, (list, tuple, np.ndarray)) or isinstance(value, np.ndarray) and value.ndim != 1:
        raise ValueError(name + ' must be a one-dimensional sequence')
    return value


def _ids(value, length, name):
    items = list(_sequence(value, name))
    if len(items) != length or any(not isinstance(v, str) or not v.strip() for v in items):
        raise ValueError(name + ' must contain one nonempty string identifier per aligned row or condition')
    if len(set(items)) != len(items):
        raise ValueError(name + ' must be unique; identifiers are not inferred or rewritten')
    return items


def _matrix(value, rows, cols, name):
    if not isinstance(value, (list, tuple, np.ndarray)) or isinstance(value, np.ndarray) and value.ndim != 2:
        raise ValueError(name + ' must be a rectangular numeric matrix')
    if len(value) != rows:
        raise ValueError(name + ' has an incompatible row count')
    result = []
    for row in value:
        items = _sequence(row, name)
        if len(items) != cols:
            raise ValueError(name + ' has an incompatible column count')
        result.append([_number(v, name) for v in items])
    return np.asarray(result, dtype=float).reshape(rows, cols)


def _description(payload, key):
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(key + ' requires a nonempty explicit source description')
    return value


def validate_input(payload, config=None):
    """Validate alignment and identifiability without changing supplied objects."""
    if not isinstance(payload, dict):
        raise ValueError('payload must be an object')
    unknown = set(payload).difference(PAYLOAD_KEYS)
    if unknown:
        raise ValueError('Unknown matched-filter payload keys: ' + ', '.join(sorted(map(str, unknown))))
    if config is not None and not isinstance(config, dict):
        raise ValueError('config must be an object')
    cfg = dict(config or {})
    unknown = set(cfg).difference(CONFIG_KEYS)
    if unknown:
        raise ValueError('Unknown matched-filter config keys: ' + ', '.join(sorted(map(str, unknown))))
    mass = _number(cfg.get('credible_mass', .95), 'credible_mass')
    if not 0 < mass < 1:
        raise ValueError('credible_mass must lie strictly between zero and one')
    reference_confirmed = cfg.get('gaussian_residual_reference_confirmed', False)
    if not isinstance(reference_confirmed, bool):
        raise ValueError('gaussian_residual_reference_confirmed must be a Boolean')
    if 'genetic_forward' in payload:
        if reference_confirmed:
            raise ValueError('gaussian_residual_reference_confirmed applies only to full-rank condition profiles, not genetic_forward LD projections')
        from ld_template_projection import prepare_forward
        return {'genetic_forward': prepare_forward(payload), 'credible_mass': mass}
    values = payload.get('profiles')
    if not isinstance(values, (list, tuple, np.ndarray)) or isinstance(values, np.ndarray) and values.ndim != 2:
        raise ValueError('profiles must be a rectangular numeric matrix')
    n = len(values)
    if not 1 <= n <= MAX_ROWS:
        raise ValueError('profiles must have 1 to ' + str(MAX_ROWS) + ' rows')
    p = len(_sequence(values[0], 'profiles'))
    if not 1 <= p <= MAX_CONDITIONS or n*p > MAX_MATRIX_CELLS:
        raise ValueError('profiles exceeds the condition or matrix-cell limit')
    profiles = _matrix(values, n, p, 'profiles')
    row_ids = _ids(payload.get('row_ids'), n, 'row_ids')
    condition_ids = _ids(payload.get('condition_ids'), p, 'condition_ids')
    template_values = _sequence(payload.get('template'), 'template')
    if len(template_values) != p:
        raise ValueError('template must align to condition_ids')
    template = np.asarray([_number(v, 'template') for v in template_values])
    covariance = _matrix(payload.get('noise_covariance'), p, p, 'noise_covariance')
    variances = covariance.diagonal()
    if np.any(variances <= 0):
        raise ValueError('noise_covariance must be strictly positive definite; each condition needs positive variance')
    sd = np.sqrt(variances)
    correlation_tolerance = 64*np.finfo(float).eps*p
    # A single high-variance condition cannot relax the test for a different pair.
    # Divide by the smaller SD first to avoid losing a representable discrepancy.
    i, j = np.triu_indices(p, 1)
    unequal = covariance[i, j] != covariance[j, i]
    i, j = i[unequal], j[unequal]
    max_correlation_asymmetry = 0.
    if i.size:
        upper, lower = covariance[i, j], covariance[j, i]
        with np.errstate(over='ignore', under='ignore'):
            difference = np.abs(upper-lower)
            discrepancy = (difference / np.minimum(sd[i], sd[j])) / np.maximum(sd[i], sd[j])
        max_correlation_asymmetry = float(np.max(discrepancy))
        if max_correlation_asymmetry > correlation_tolerance:
            raise ValueError('noise_covariance must be symmetric in correlation units for every pair of conditions')
        # Preserve exactly symmetric (including subnormal) entries without halving.
        # For each remaining pair compute its midpoint once, in the original units.
        high = np.maximum(np.abs(upper), np.abs(lower)) > np.finfo(float).max/2
        midpoint = np.empty_like(upper)
        midpoint[high] = upper[high]*.5 + lower[high]*.5
        midpoint[~high] = (upper[~high]+lower[~high])*.5
        covariance[i, j] = covariance[j, i] = midpoint
    # Upper bound in input covariance units, retained for existing result readers.
    tolerance = correlation_tolerance*float(variances.max())
    try:
        factor = cholesky(covariance, lower=True, check_finite=True)
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError('noise_covariance must be strictly positive definite; no jitter is added') from exc
    origin = payload.get('template_origin')
    if not isinstance(origin, str) or origin not in TEMPLATE_ORIGINS:
        raise ValueError('template_origin must be predefined, external, independent_training or same_data_exploratory')
    description = _description(payload, 'template_description')
    covariance_origin = _description(payload, 'covariance_origin')
    provenance = payload.get('provenance', {})
    if not isinstance(provenance, dict):
        raise ValueError('provenance must be an object')
    supplied_nuisance = payload.get('nuisance')
    if supplied_nuisance is None:
        nuisance = np.empty((p, 0))
        names = _ids(payload.get('nuisance_names', []), 0, 'nuisance_names')
    else:
        if not isinstance(supplied_nuisance, (list, tuple, np.ndarray)) or len(supplied_nuisance) != p:
            raise ValueError('nuisance must contain one row per condition')
        q = len(_sequence(supplied_nuisance[0], 'nuisance'))
        if q > p:
            raise ValueError('nuisance cannot have more columns than conditions')
        nuisance = _matrix(supplied_nuisance, p, q, 'nuisance')
        names = _ids(payload.get('nuisance_names', []), q, 'nuisance_names')
    whitened_template = solve_triangular(factor, template, lower=True, check_finite=False)
    whitened_nuisance = solve_triangular(factor, nuisance, lower=True, check_finite=False)
    if not np.all(np.isfinite(whitened_template)) or not np.all(np.isfinite(whitened_nuisance)):
        raise ValueError('Whitening is numerically nonfinite; rescale the declared units or covariance')
    q = nuisance.shape[1]
    if q:
        # Nuisance coefficients are unpenalized: changing a column's unit
        # cannot change its span or the information for the template. Work
        # with unit columns, retaining both factors to recover original units
        # without squaring an extreme scale or forming an overflowing norm.
        nuisance_scale = np.max(np.abs(whitened_nuisance), axis=0)
        if np.any(nuisance_scale == 0):
            raise ValueError('nuisance must have full column rank after covariance whitening')
        normalized_nuisance = whitened_nuisance/nuisance_scale
        nuisance_norm = np.linalg.norm(normalized_nuisance, axis=0)
        normalized_nuisance /= nuisance_norm
        singular = np.linalg.svd(normalized_nuisance, compute_uv=False)
        cutoff = np.finfo(float).eps*max(p, q)*singular[0]
        if int(np.count_nonzero(singular > cutoff)) != q:
            raise ValueError('nuisance must have full column rank after covariance whitening')
        basis, triangular = qr(normalized_nuisance, mode='economic', check_finite=False)
        residual_template = whitened_template-basis@(basis.T@whitened_template)
    else:
        basis, triangular = np.empty((p, 0)), np.empty((0, 0))
        nuisance_scale, nuisance_norm = np.empty(0), np.empty(0)
        residual_template = whitened_template.copy()
    template_norm = float(norm(whitened_template))
    residual_norm = float(norm(residual_template))
    rank_tolerance = 32*np.finfo(float).eps*max(p, q, 1)*template_norm
    if not np.isfinite(template_norm) or not np.isfinite(residual_norm) or template_norm == 0 or residual_norm <= rank_tolerance:
        raise ValueError('template is zero or lies in the nuisance span; its amplitude is not identifiable')
    return {'profiles': profiles, 'row_ids': row_ids, 'condition_ids': condition_ids,
            'template': template, 'noise_covariance': covariance, 'factor': factor,
            'nuisance': nuisance, 'nuisance_names': names, 'basis': basis, 'triangular': triangular,
            'nuisance_scale': nuisance_scale, 'nuisance_norm': nuisance_norm,
            'whitened_template': whitened_template, 'residual_template': residual_template,
            'residual_template_norm': residual_norm, 'credible_mass': mass,
            'template_norm': template_norm, 'gaussian_residual_reference_confirmed': reference_confirmed,
            'template_origin': origin, 'template_description': description,
            'covariance_origin': covariance_origin, 'provenance': deepcopy(provenance),
            'symmetry_tolerance': float(tolerance),
            'symmetry_tolerance_correlation': float(correlation_tolerance),
            'max_asymmetry_correlation': max_correlation_asymmetry}


def _component_closure(residual, complement_coordinates, complement, row_scale, factor):
    """Compare the delivered residual to independent orthogonal-complement coordinates.

    The factor is divided by row maxima before mapping from whitened to original
    units. Aligning binary exponents keeps the relative check defined even when
    the product of the response scale and the Cholesky scale cannot be formed.
    """
    axis_scale = np.max(np.abs(factor), axis=1)
    normalized_map = complement.T @ (factor / axis_scale[:, None]).T
    axis_mantissa, axis_exponent = np.frexp(axis_scale)
    max_absolute = max_relative = 0.0
    for start in range(0, len(residual), 256):
        section = slice(start, start + 256)
        scale_m, scale_e = np.frexp(row_scale[section, None])
        base_m = scale_m * axis_mantissa
        base_e = scale_e + axis_exponent
        observed_m, observed_e = np.frexp(residual[section])
        predicted_m, predicted_e = np.frexp(complement_coordinates[section] @ normalized_map)
        predicted_m *= base_m
        predicted_e += base_e
        # Subtract at the residual's exponent. A large normalization unit alone
        # must never erase an absolute discrepancy against a zero projection.
        common_e = np.where(observed_m == 0, predicted_e, np.where(
            predicted_m == 0, observed_e, np.maximum(observed_e, predicted_e)))
        observed = np.ldexp(observed_m, observed_e - common_e)
        projected = np.ldexp(predicted_m, predicted_e - common_e)
        delta = np.abs(observed - projected)
        denom_e = np.where(base_m == 0, common_e, np.maximum(base_e, common_e))
        with np.errstate(under='ignore'):
            scaled_delta = np.ldexp(delta, common_e - denom_e)
            magnitude = np.maximum(np.ldexp(base_m, base_e - denom_e),
                                   np.ldexp(np.maximum(np.abs(projected), np.abs(observed)), common_e - denom_e))
        relative = np.divide(scaled_delta, magnitude, out=np.zeros_like(delta), where=magnitude != 0)
        max_relative = max(max_relative, float(relative.max()))
        with np.errstate(over='ignore', under='ignore'):
            max_absolute = max(max_absolute, float(np.ldexp(delta, common_e).max()))
    return {'maximum_reconstruction_error': max_absolute if np.isfinite(max_absolute) else None,
            'maximum_scaled_reconstruction_error': max_relative,
            'reconstruction_reference': 'independent_whitened_orthogonal_complement'}


def _binary_span(values):
    """Rowwise exponent range of finite nonzero doubles, ignoring structural zeros."""
    magnitude = np.abs(values)
    smallest = np.min(magnitude, axis=1, where=magnitude != 0, initial=np.inf)
    largest = np.max(magnitude, axis=1, initial=0.)
    return np.where(largest != 0, np.frexp(largest)[1] - np.frexp(smallest)[1], 0)


def _integer_representation(values):
    """Encode a finite binary64 array as integers times one common power of two."""
    ratios = [float(v).as_integer_ratio() for v in values.flat]
    shift = max((d.bit_length()-1 for _, d in ratios), default=0)
    integers = np.array([n << (shift - (d.bit_length()-1)) for n, d in ratios],
                        dtype=object).reshape(values.shape)
    return integers, -shift


def _binary_fraction(value, exponent):
    return Fraction(value << max(exponent, 0), 1 << max(-exponent, 0))


def _wide_residual_geometry(whitened, residual, complement, factor):
    """Project exact binary inputs when a row's normalized products can underflow.

    The fitted QR and Cholesky factors are fixed at their supplied floating-point
    values. Integer dot products here preserve the small terms of those factors.
    This fallback is invoked only for rows selected by the exponent bound.
    """
    basis, basis_e = _integer_representation(complement)
    chol, chol_e = _integer_representation(factor)
    axis_scale = [Fraction.from_float(float(v)) for v in np.max(np.abs(factor), axis=1)]
    row_results = []
    max_absolute, max_relative = Fraction(0), Fraction(0)
    for row, delivered in zip(whitened, residual):
        vector, vector_e = _integer_representation(row)
        coord = vector @ basis
        coord_e = vector_e + basis_e
        energy_int = sum(v*v for v in coord)
        if energy_int:
            bits = energy_int.bit_length()
            mantissa = float(Fraction(energy_int, 1 << bits))
            log_energy = math.log(mantissa) + (bits + 2*coord_e)*math.log(2.)
            try:
                energy = float(_binary_fraction(energy_int, 2*coord_e))
            except OverflowError:
                energy = None
            status = ('overflow_log_available' if energy is None else
                      'underflow_log_available' if energy == 0 else 'finite')
        else:
            energy, log_energy, status = 0., None, 'zero'
        row_results.append((energy, log_energy, status))
        predicted = (coord @ basis.T) @ chol.T
        predicted_e = coord_e + basis_e + chol_e
        row_scale = Fraction.from_float(float(np.max(np.abs(row))))
        for computed, saved, axis in zip(predicted, delivered, axis_scale):
            expected = _binary_fraction(computed, predicted_e)
            observed = Fraction.from_float(float(saved))
            error = abs(expected - observed)
            if error:
                max_absolute = max(max_absolute, error)
                max_relative = max(max_relative, error/max(abs(expected), abs(observed), row_scale*axis))
    try:
        absolute = float(max_absolute)
    except OverflowError:
        absolute = None
    return row_results, absolute, float(max_relative)


def _residual_geometry(d, whitened, residual):
    """Additional geometry; never refit or replace original effect components.

    Full orthogonal coordinates avoid subtracting nearly cancelling fitted
    profiles. Scaling each observed row before the projection also preserves a
    finite log energy when its squared norm exceeds floating-point range.
    """
    p, q = len(d['template']), d['nuisance'].shape[1]
    df = p-q-1
    direction = d['residual_template']/d['residual_template_norm']
    full_basis, _ = qr(np.column_stack((d['basis'], direction)), mode='full', check_finite=False)
    orthogonal = full_basis[:, q+1:]
    scale = np.max(np.abs(whitened), axis=1)
    scaled = np.divide(whitened, scale[:, None], out=np.zeros_like(whitened), where=scale[:, None] != 0)
    coordinates = scaled@orthogonal
    # A binary64 product below 2**-1022 loses normal precision. Allow 62
    # exponent bits of headroom for normalization and the two projections.
    # Structural zeros do not widen a row. Ordinary data stay on the BLAS path.
    basis_span = int(_binary_span(orthogonal.reshape(1, -1))[0]) if df else 0
    factor_span = int(np.max(_binary_span(d['factor'])))
    wide = (_binary_span(whitened) + 2*basis_span + factor_span > 960) if df else np.zeros(len(scale), dtype=bool)
    with np.errstate(under='ignore'):
        squares = np.einsum('ij,ij->i', coordinates, coordinates)
    norms = np.sqrt(squares)
    # A sum of squared subnormals can round to zero. hypot rescales each pair.
    tiny_norm = (squares < np.finfo(float).tiny) & np.any(coordinates != 0, axis=1)
    if np.any(tiny_norm):
        norms[tiny_norm] = np.hypot.reduce(coordinates[tiny_norm], axis=1, initial=0.)
    am, ae = np.frexp(scale)
    cm, ce = np.frexp(norms)
    mantissas, exponents = (am*cm)**2, 2*(ae+ce)
    with np.errstate(divide='ignore', under='ignore', over='ignore'):
        log_energy = np.log(mantissas) + exponents*math.log(2.)
        energy = np.ldexp(mantissas, exponents)
    zero = mantissas == 0
    overflow = ~np.isfinite(energy)
    logs = log_energy.astype(object)
    logs[zero] = None
    energies = energy.astype(object)
    energies[overflow] = None
    energy_status = np.full(len(energy), 'finite', dtype=object)
    energy_status[overflow] = 'overflow_log_available'
    energy_status[(energy == 0) & ~zero] = 'underflow_log_available'
    energy_status[zero] = 'zero'
    logs, energies, energy_status = logs.tolist(), energies.tolist(), energy_status.tolist()
    fast = ~wide if np.any(wide) else slice(None)
    closure = _component_closure(residual[fast], coordinates[fast], orthogonal, scale[fast], d['factor'])
    if np.any(wide):
        results, absolute, relative = _wide_residual_geometry(whitened[wide], residual[wide], orthogonal, d['factor'])
        for index, item in zip(np.flatnonzero(wide), results):
            energies[index], logs[index], energy_status[index] = item
        previous = closure['maximum_reconstruction_error']
        closure['maximum_reconstruction_error'] = None if previous is None or absolute is None else max(previous, absolute)
        closure['maximum_scaled_reconstruction_error'] = max(closure['maximum_scaled_reconstruction_error'], relative)
    information = min(1.0, float((d['residual_template_norm']/d['template_norm'])**2))
    status = ('undefined_zero_residual_df' if df == 0 else
              'descriptive_same_data_template' if d['template_origin'] == 'same_data_exploratory' else
              'descriptive_response_based_selection' if d['provenance'].get('selection_scope') in ('same_data', 'same_data_exploratory') else
              'conditional_unadjusted_model_check' if d['gaussian_residual_reference_confirmed'] else
              'descriptive_unconfirmed_gaussian_reference')
    probabilities = [None]*len(energies)
    if status == 'conditional_unadjusted_model_check':
        probabilities = [float(chi2.sf(np.inf if value is None else value, df)) for value in energies]
    return {'closure': closure,
            'q': energies, 'log_q': logs, 'energy_status': energy_status, 'df': df,
            'information': information, 'status': status, 'probabilities': probabilities}


def analyze_matched(payload, config=None):
    d = validate_input(payload, config)
    if 'genetic_forward' in d:
        from ld_template_projection import project_forward
        return project_forward(d['genetic_forward'], d['credible_mass'])
    profiles, template = d['profiles'], d['template']
    whitened = solve_triangular(d['factor'], profiles.T, lower=True, check_finite=False).T
    if not np.all(np.isfinite(whitened)):
        raise ValueError('Whitened profiles are numerically nonfinite; rescale the declared units or covariance')
    basis, nrm = d['basis'], d['residual_template_norm']
    # Normalizing before the dot product avoids squaring tiny/large templates.
    direction = d['residual_template']/nrm
    signed_snr = whitened@direction
    amplitude = signed_snr/nrm
    se = 1.0/nrm
    critical = float(normal.isf((1-d['credible_mass'])/2))
    lower, upper = amplitude-critical*se, amplitude+critical*se
    template_component = amplitude[:, None]*template[None, :]
    if basis.shape[1]:
        rhs = (whitened-amplitude[:, None]*d['whitened_template'][None, :])@basis
        coefficients = solve_triangular(d['triangular'], rhs.T, lower=False, check_finite=False).T
        coefficients = coefficients/d['nuisance_norm']/d['nuisance_scale']
        nuisance_component = coefficients@d['nuisance'].T
    else:
        coefficients = np.empty((len(profiles), 0))
        nuisance_component = np.zeros_like(profiles)
    residual = profiles-template_component-nuisance_component
    if not all(np.all(np.isfinite(v)) for v in (amplitude, signed_snr, lower, upper, coefficients, template_component, nuisance_component, residual)) or not np.isfinite(se):
        raise ValueError('Conditional estimates are numerically nonfinite; rescale the declared units or covariance')
    exploratory = d['template_origin'] == 'same_data_exploratory'
    geometry = _residual_geometry(d, whitened, residual)
    rows = []
    for i, ident in enumerate(d['row_ids']):
        rows.append({'row_id': ident, 'amplitude': float(amplitude[i]), 'conditional_se': float(se),
                     'signed_snr': float(signed_snr[i]), 'lower': float(lower[i]), 'upper': float(upper[i]),
                     'credible_mass': d['credible_mass'],
                     'interval_scope': 'conditional_on_supplied_covariance_and_template',
                     'template_component': template_component[i].tolist(),
                     'nuisance_component': nuisance_component[i].tolist(),
                     'nuisance_coefficients': coefficients[i].tolist(),
                     'off_template_residual': residual[i].tolist(),
                     'residual_energy_q': geometry['q'][i], 'residual_energy_log_q': geometry['log_q'][i],
                     'residual_energy_status': geometry['energy_status'][i], 'residual_df': geometry['df'],
                     'residual_reference_p': geometry['probabilities'][i],
                     'residual_reference_status': geometry['status']})
    warnings = [
        'Normal intervals condition on the supplied template, nuisance design and exact noise covariance; uncertainty from estimating any of them is not integrated.',
        'One noise covariance is shared across rows. Profiles with different effect-standard-error patterns require a justified common noise scale or a separately declared model; no automatic SE standardization is performed.',
        'Rows may be correlated. Their signed SNR values are not independent tests; no discovery P values, q values or discovery threshold are supplied.',
        'Off-template residuals may contain real weak or sparse effects and template mismatch. No row or residual is labelled as noise or deleted.',
        'Template amplitude and signed SNR describe the supplied profiles; they do not identify causal effects, genes or interventions.',
        'Residual reference probabilities, when explicitly enabled, are unadjusted conditional model checks across every supplied profile. They are not gene-discovery P values, selection-adjusted evidence, or probabilities that a residual is noise. A displayed zero tail value can be floating-point underflow.',
    ]
    if exploratory:
        warnings.insert(0, 'The template was obtained from the same data. All scores and intervals are exploratory; they are not selection-adjusted.')
    return {'schema': 'oryvia.matched_filter.v1', 'status': 'complete', 'rows': rows,
            'condition_ids': list(d['condition_ids']), 'nuisance_names': list(d['nuisance_names']),
            'parameters': {'credible_mass': d['credible_mass'], 'template_origin': d['template_origin'],
                           'template_description': d['template_description'], 'covariance_origin': d['covariance_origin'],
                           'covariance_treatment': 'supplied_fixed_conditional',
                           'covariance_shared_across_rows': True,
                           'gaussian_residual_reference_confirmed': d['gaussian_residual_reference_confirmed'],
                           'interval_scope': 'conditional_on_supplied_covariance_and_template',
                           'implicit_intercept': False},
            'summary': {'row_n': len(rows), 'condition_n': len(template), 'nuisance_rank': d['nuisance'].shape[1],
                        'exploratory': exploratory, 'conditional_se': float(se),
                        'residual_df': geometry['df'], 'template_information_retained': geometry['information'],
                        'residual_reference_status': geometry['status']},
            'diagnostics': {'noise_covariance_strictly_positive_definite': True,
                            'noise_covariance_jitter_added': False,
                            'symmetry_tolerance': d['symmetry_tolerance'],
                            'symmetry_tolerance_correlation': d['symmetry_tolerance_correlation'],
                            'max_asymmetry_correlation': d['max_asymmetry_correlation'],
                            'residual_template_norm': float(nrm),
                            'template_information_retained': geometry['information'],
                            'residual_reference': {'status': geometry['status'], 'degrees_of_freedom': geometry['df'],
                                'gaussian_confirmation': d['gaussian_residual_reference_confirmed'],
                                'family': 'all_supplied_profiles', 'family_n': len(rows), 'multiplicity_adjusted': False,
                                'assumptions': ['Gaussian errors for each supplied profile',
                                    'Supplied covariance is the correct known sampling covariance, not an uncertain estimate',
                                    'Template, nuisance columns, condition axes and supplied row family fixed independently of these responses',
                                    'Conditional mean lies in the declared template and nuisance span'],
                                'meaning': 'unadjusted conditional residual model check; not gene discovery or causal evidence'},
                            'nuisance_rank_geometry': 'unit_column_norm_after_whitening',
                            **geometry['closure'],
                            'warnings': warnings},
            'provenance': deepcopy(d['provenance']), 'scope': SCOPE_EN,
            'formulas': deepcopy(FORMULAS), 'references': deepcopy(REFERENCES)}


def example(method_id='matched_filter'):
    if method_id != 'matched_filter':
        raise ValueError('Unknown matched-filter example method')
    return {'method_id': method_id, 'payload': {
        'profiles': [[.8, 1., 1.1, .9], [.25, -.1, .3, 0.], [-.6, -.4, -.5, -.7]],
        'row_ids': ['synthetic_profile_A', 'synthetic_profile_B', 'synthetic_profile_C'],
        'condition_ids': ['condition_1', 'condition_2', 'condition_3', 'condition_4'],
        'template': [1., 1., 1., 1.],
        'noise_covariance': [[.09, .018, .018, .018], [.018, .09, .018, .018],
                             [.018, .018, .09, .018], [.018, .018, .018, .09]],
        'nuisance': [[-1.], [-.5], [.5], [1.]], 'nuisance_names': ['declared_gradient'],
        'template_origin': 'predefined', 'template_description': 'Synthetic constant profile declared before any data fitting',
        'covariance_origin': 'Known covariance used only for this synthetic illustration',
        'provenance': {'kind': 'synthetic_example', 'description': 'Artificial condition profiles; no private study observations'}},
        'config': {'credible_mass': .95}, 'synthetic': True}


def example_forward():
    """Explicit genetic-coordinate template; the legacy example is unchanged."""
    from ld_template_projection import example_forward as forward_example
    return forward_example()

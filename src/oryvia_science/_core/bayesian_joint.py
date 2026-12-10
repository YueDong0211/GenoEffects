"""Joint Gaussian ridge effects with an optional relationship covariance.

The coefficient posterior integrates the nuisance coefficients and noise scale.
The main result conditions on REML/training-only/manual hyperparameters.
An optional separately declared finite prior integrates their uncertainty in a
distinct Student-mixture result without replacing the conditional calculation.
No p-by-p covariance is allocated: the Woodbury diagonal retains null directions.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import numbers

import numpy as np
from scipy import linalg, optimize, stats
import joint_bias_aware
import joint_hyperprior
import estimable_gls

SCHEMA = "oryvia.bayesian_joint.v1"
MAX_SAMPLES = 800
MAX_MARKERS = 10_000
MAX_MATRIX_CELLS = 2_000_000
MAX_WORK = 400_000_000
PAYLOAD_KEYS = {"sample_ids", "genotype", "marker_ids", "phenotype", "covariates",
                "covariate_names", "kinship", "trait", "provenance"}
CONFIG_KEYS = {"mode", "ridge_lambda", "kinship_h2", "credible_mass", "folds", "seed", "bias_aware_ci", "hyperparameter_prior", "estimable_contrast_reference"}
REFERENCES = [
    {"id": "MacKay1992", "title": "Bayesian interpolation", "doi": "10.1162/neco.1992.4.3.415",
     "url": "https://authors.library.caltech.edu/records/r7qgh-q6g10",
     "supports": "Evidence-based selection of regularization and noise parameters."},
    {"id": "Perez2014", "title": "Genome-wide regression and prediction with the BGLR statistical package",
     "doi": "10.1534/genetics.114.164442", "url": "https://doi.org/10.1534/genetics.114.164442",
     "supports": "Gaussian marker priors and relationship kernels for genome-wide regression. This module uses analytic Gaussian calculations, not BGLR MCMC."},
    {"id": "BDA3", "title": "Bayesian Data Analysis, third edition, Chapter 14",
     "url": "https://sites.stat.columbia.edu/gelman/book/",
     "supports": "Gaussian regression, integration of a reference noise-scale prior and Student posterior distributions."},
    {"id": "Buhlmann2013", "title": "Statistical significance in high-dimensional linear models",
     "doi": "10.3150/12-BEJSP11", "url": "https://doi.org/10.3150/12-BEJSP11",
     "supports": "Ridge projection bias requires additional treatment for frequentist inference in high dimensions. This module does not implement that paper's bias correction or import its error-control theorem."},
]
FORMULAS = [{'id': 'joint.model',
  'latex': 'y=C\\gamma+Zb+u+\\varepsilon,\\quad b\\mid\\sigma^2\\sim N(0,\\sigma^2\\lambda^{-1}I),\\quad '
           'u\\mid\\sigma^2\\sim N(0,\\sigma^2hK),\\quad\\varepsilon\\mid\\sigma^2\\sim N(0,\\sigma^2(1-h)I)',
  'meaning': 'Z contains training-standardized unique genotype columns; C includes an intercept and '
             'independent adjustment columns.',
  'symbols': ['n: admitted training observations; p: varying, unique genotype alias groups; q=rank(C); y∈Rⁿ: '
              'phenotype vector.',
              'C∈Rⁿˣᵠ: retained independent nuisance columns including an intercept; γ∈Rᵠ: unpenalized '
              'nuisance coefficients.',
              'Z∈Rⁿˣᵖ: genotype columns mean-imputed, centered and divided by their training sample SD d_j; '
              'exact duplicate columns share one group.',
              'β_group,j: sum of the indistinguishable original-column coefficients in group j; b_j=d_j '
              'β_group,j is its standardized coefficient.',
              'K∈Rⁿˣⁿ: supplied positive-semidefinite relationship matrix normalized to training mean diagonal '
              'one; u,ε∈Rⁿ are conditionally independent of each other and b.',
              'σ²>0: residual/background variance scale; λ>0: ridge prior precision relative to σ²; 0≤h≤0.99: '
              'background relationship fraction. I denotes the identity of the corresponding dimension.'],
  'units': 'y, b, u and ε carry phenotype units; σ² carries squared phenotype units. Z, K, h and λ are '
           'dimensionless after the declared genotype scaling. β_group,j is phenotype per original genotype '
           'unit; γ uses the units implied by each nuisance column.',
  'assumptions': ['Gaussian linear model conditional on the supplied candidate design, covariates, '
                  'relationship matrix and preprocessing; group coefficients concern the submitted candidate '
                  'universe.',
                  'Independent Gaussian marker prior and background errors conditional on σ², with reference '
                  'prior p(γ,σ²)∝1/σ²; the improper nuisance/scale prior must give a proper conditional '
                  'posterior.',
                  'h is the fraction within the background covariance (1−h)I+hK; the separate marker prior '
                  'adds covariance and h is not total phenotypic heritability.',
                  'The posterior does not distinguish effects of identical columns, account for '
                  'phenotype-driven candidate selection, or identify a causal intervention.'],
  'reference_urls': ['https://doi.org/10.1534/genetics.114.164442',
                     'https://sites.stat.columbia.edu/gelman/book/']},
 {'id': 'joint.posterior',
  'latex': 'A=(1-h)I+hK+\\lambda^{-1}ZZ^\\top,\\quad P=A^{-1}-A^{-1}C(C^\\top A^{-1}C)^{-1}C^\\top '
           'A^{-1},\\quad\\mu_b=\\lambda^{-1}Z^\\top Py',
  'meaning': 'Joint effects retain the relationship covariance and nuisance adjustment.',
  'symbols': ['A∈Rⁿˣⁿ: dimensionless marginal covariance shape after integrating b; C∈Rⁿˣᵠ has full retained '
              'column rank and Z∈Rⁿˣᵖ is the training-standardized group design.',
              'P∈Rⁿˣⁿ: symmetric nuisance-adjusted precision operator, with PC=0; λ>0 and h are fixed within '
              'this conditional calculation.',
              'μ_b∈Rᵖ: posterior location and mean of the standardized group coefficients when the first '
              'moment exists; original-unit location is D⁻¹μ_b, D=diag(d₁,…,d_p).',
              'y∈Rⁿ: admitted phenotype vector; K∈Rⁿˣⁿ has training mean diagonal one. The implementation uses '
              'factorizations and residual contrasts rather than explicit matrix inverses.'],
  'units': 'A and P are dimensionless covariance-shape and precision operators; μ_b has phenotype units. '
           'Division by d_j converts each location to phenotype per original genotype unit.',
  'assumptions': ['A is positive definite, CᵀA⁻¹C has full rank, and residual variation is resolved; the '
                  'stated Gaussian prior/model is used.',
                  'λ,h and preprocessing are conditioned on. Learning them from outcomes does not propagate '
                  'their uncertainty in this conditional result.',
                  'Full marginalization over a declared finite hyperprior is a separate mixture output; this '
                  'analytic mean is not a generic Bayesian causal effect.'],
  'reference_urls': ['https://sites.stat.columbia.edu/gelman/book/',
                     'https://doi.org/10.1534/genetics.114.164442']},
 {'id': 'joint.uncertainty',
  'latex': 'b\\mid y,\\lambda,h\\sim t_{n-q}\\left(\\mu_b,s^2[\\lambda^{-1}I-\\lambda^{-2}Z^\\top '
           'PZ]\\right),\\quad s^2=y^\\top Py/(n-q)',
  'meaning': 'This is the conditional Student posterior at fixed lambda and h; q=rank(C), and the matrix is '
             'its scale, not its covariance. Default/manual/data-driven modes retain the selected '
             'hyperparameters. The optional finite-prior route mixes these conditional distributions and '
             'inverts the mixture CDF. The leading identity retains prior uncertainty in unobserved '
             'coefficient directions.',
  'symbols': ['ν=n−q, q=rank(C): residual-contrast degrees of freedom after integrating the proper '
              'p-dimensional marker prior; p is not subtracted again as in an unpenalized full-design fit.',
              'M=λ⁻¹I_p−λ⁻²ZᵀPZ∈Rᵖˣᵖ: conditional coefficient scale shape; μ_b∈Rᵖ: posterior location.',
              's²=yᵀPy/ν>0: integrated noise-scale estimate in squared phenotype units; t_ν(μ_b,s²M) denotes a '
              'multivariate Student distribution parameterized by its scale matrix.',
              'For coordinate j, a_j=√(s²M_jj) is Student scale, while SD_j=a_j√(ν/(ν−2)) when ν>2; the '
              'covariance is νs²M/(ν−2).',
              'Equal-tailed mass c uses μ_b,j±t_ν,1−(1−c)/2 a_j; dividing location, scale, SD and endpoints by '
              'training genotype SD d_j gives the group effect in original units.'],
  'units': 's²M is a Student scale matrix in squared phenotype units, not a covariance matrix; a_j and b_j '
           'have phenotype units. Original-unit coefficient variances divide by d_j².',
  'assumptions': ['The conditional posterior integrates γ and σ² under p(γ,σ²)∝1/σ², with fixed λ,h and the '
                  'Gaussian prior/model; positive residual energy and ν>0 are required for propriety.',
                  'Finite posterior SD requires ν>2; the supported input path retains enough residual '
                  'observations for the reported moments.',
                  'These are marginal credible intervals conditional on the model, not simultaneous or '
                  'selection-adjusted confidence intervals; no uniform coverage at every fixed sparse '
                  'coefficient vector follows.',
                  'The leading λ⁻¹I_p term retains prior uncertainty in unobserved coefficient directions. '
                  'Hyperparameter uncertainty enters only when the optional finite-prior mixture is '
                  'requested.'],
  'reference_urls': ['https://sites.stat.columbia.edu/gelman/book/', 'https://doi.org/10.3150/12-BEJSP11']},
 {'id': 'joint.reml',
  'latex': '\\ell_R(\\lambda,h)=-\\tfrac12\\{\\log|A|+\\log|C^\\top A^{-1}C|+(n-q)\\log(y^\\top '
           'Py/(n-q))\\}+\\mathrm{constant}',
  'meaning': 'Default regularization is selected by restricted marginal likelihood; data-driven mode instead '
             'selects the held-out predictive log score.',
  'symbols': ['ℓ_R: restricted, scale-profiled marginal Gaussian log likelihood up to terms shared by all '
              'admissible λ,h; A=(1−h)I+hK+λ⁻¹ZZᵀ.',
              'C∈Rⁿˣᵠ: the same full-rank nuisance design for every parameter candidate; P: its A-adjusted '
              'precision; ν=n−q>0.',
              'λ: ridge precision; h: background relationship fraction; yᵀPy/ν: profiled residual scale. |·| '
              'denotes determinant.',
              'Default mode optimizes this objective over the remaining free hyperparameters after '
              'covariance-shape identifiability checks; data_driven mode instead chooses by training-fold '
              'held-out predictive log score.'],
  'units': 'Log-likelihood differences are dimensionless on a common cohort, phenotype unit and nuisance '
           'basis. Absolute values include omitted normalization constants and change additively under '
           'phenotype-unit changes.',
  'assumptions': ['Every comparison uses the same observed cohort, nuisance span, unique-group design, '
                  'imputation and covariance normalization.',
                  'Residual covariance components must be distinguishable up to the unknown overall scale; '
                  'unsupported covariance allocation is rejected rather than assigned an inferred meaning.',
                  'The optimized value is a plug-in hyperparameter estimate. The conditional Student result '
                  'does not integrate the uncertainty of this optimization.',
                  'Inner held-out scores for data-driven tuning use training-only preprocessing; final '
                  'performance requires outer or independent observations.'],
  'reference_urls': ['https://authors.library.caltech.edu/records/r7qgh-q6g10',
                     'https://sites.stat.columbia.edu/gelman/book/']},
 {'id': 'joint.resolution',
  'latex': 'H=\\lambda^{-1}Z^\\top PZ,\\quad E(\\widehat b\\mid b,\\lambda,h)=Hb,\\quad '
           '\\mathrm{bias}_j=(H_{jj}-1)b_j+\\sum_{k\\ne j}H_{jk}b_k',
  'meaning': 'Fixed-hyperparameter response in training-standardized group-coefficient coordinates; self '
             'response alone does not determine bias or coverage. Hyperparameters learned from y make H itself '
             'data dependent.',
  'symbols': ['H=λ⁻¹ZᵀPZ∈Rᵖˣᵖ: fixed-design response operator of the posterior-mean/ridge estimator '
              'b̂=λ⁻¹ZᵀPy.',
              'b∈Rᵖ: a fixed true standardized alias-group coefficient vector for this repeated-noise '
              'expectation; E averages zero-mean u+ε while design, λ and h remain fixed.',
              'H_jj: self response; H_jk: response of estimate j to true coefficient k; '
              'bias_j=E(b̂_j|b,λ,h)−b_j.',
              'D=diag(d_j): training genotype SDs; the response in original group-coefficient coordinates is '
              'D⁻¹HD. The cross-response norm √Σ_{k≠j}H_jk² is a sensitivity norm, not a standard error.'],
  'units': 'H and its response norms are dimensionless in standardized coordinates; bias_j has phenotype '
           'units. Original-unit effects and bias use D⁻¹, and the original response operator uses D⁻¹HD.',
  'assumptions': ['The full Gaussian linear mean is Cγ+Zb, the nuisance span is removed by PC=0, and errors '
                  'have conditional mean zero.',
                  'λ,h and the design are fixed independently of the repeated outcomes. Outcome-selected '
                  'tuning makes H random and this expression is not the expectation of the entire adaptive '
                  'procedure.',
                  'The unknown b is required to obtain realized bias; self response and cross norm alone '
                  'neither estimate that bias nor certify credible-interval coverage.',
                  'Rank-deficient directions remain prior-dependent; aliases identify their aggregate only.'],
  'reference_urls': ['https://doi.org/10.3150/12-BEJSP11', 'https://sites.stat.columbia.edu/gelman/book/']}]


FORMULAS += joint_bias_aware.FORMULAS + joint_hyperprior.FORMULAS
FORMULAS += estimable_gls.FORMULAS
REFERENCES += estimable_gls.REFERENCES


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(name + " must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(name + " must be a finite number") from None
    if not math.isfinite(result):
        raise ValueError(name + " must be a finite number")
    return result


def _integer(value, name, lo, hi):
    result = _number(value, name)
    if int(result) != result or not lo <= result <= hi:
        raise ValueError(f"{name} must be an integer in [{lo},{hi}]")
    return int(result)


def _matrix(value, name, rows=None, cols=None, missing=True):
    if not isinstance(value, list) or not value or any(not isinstance(r, list) for r in value):
        raise ValueError(name + " must be a nonempty rectangular matrix")
    q = len(value[0])
    if any(len(r) != q for r in value) or (rows is not None and len(value) != rows) or (cols is not None and q != cols):
        raise ValueError(name + " dimensions do not align")
    if len(value) * max(1, q) > MAX_MATRIX_CELLS:
        raise ValueError(name + " exceeds the matrix budget")
    out = np.empty((len(value), q), dtype=float)
    for i, row in enumerate(value):
        for j, x in enumerate(row):
            out[i, j] = np.nan if x is None and missing else _number(x, name)
    return out


def _ids(value, n, name):
    if not isinstance(value, list) or len(value) != n or any(not isinstance(v, str) or not v.strip() or len(v) > 2000 for v in value) or len(set(value)) != n:
        raise ValueError(name + " must contain unique nonempty identifiers aligned with the matrix")
    return list(value)


def parameters(config=None, has_kinship=False):
    if config is not None and not isinstance(config, dict):
        raise ValueError("Joint Bayesian config must be an object")
    cfg = dict(config or {})
    if set(cfg) - CONFIG_KEYS:
        raise ValueError("Unknown joint Bayesian settings: " + ", ".join(sorted(set(cfg) - CONFIG_KEYS)))
    mode = cfg.get("mode", "default")
    if mode not in ("default", "manual", "data_driven"):
        raise ValueError("mode must be default, manual or data_driven")
    lam = cfg.get("ridge_lambda")
    if mode == "manual" and lam is None:
        raise ValueError("Manual mode requires a positive ridge_lambda")
    if lam is not None:
        lam = _number(lam, "ridge_lambda")
        if not 1e-10 <= lam <= 1e14:
            raise ValueError("ridge_lambda must be in [1e-10,1e14]")
        if mode != "manual":
            raise ValueError("ridge_lambda is used only in manual mode")
    h = cfg.get("kinship_h2")
    if h is not None:
        h = _number(h, "kinship_h2")
        if not 0 <= h <= .99:
            raise ValueError("kinship_h2 must be in [0,0.99]")
        if h > 0 and not has_kinship:
            raise ValueError("Positive kinship_h2 requires a relationship matrix")
    if not has_kinship:
        h = 0.
    elif mode == "manual" and h is None:
        raise ValueError("Manual mode with kinship requires an explicit kinship_h2")
    mass = _number(cfg.get("credible_mass", .95), "credible_mass")
    if not 0 < mass < 1:
        raise ValueError("credible_mass must be between zero and one")
    result = {"mode": mode, "ridge_lambda": lam, "kinship_h2": h, "credible_mass": mass,
              "folds": _integer(cfg.get("folds", 3), "folds", 2, 8),
              "seed": _integer(cfg.get("seed", 7), "seed", 0, 2**32 - 1)}
    bias_ci = joint_bias_aware.parse_config(cfg.get("bias_aware_ci"))
    if bias_ci is not None:
        if cfg.get("hyperparameter_prior") is not None:
            raise ValueError("bias_aware_ci requires one externally fixed lambda/h and cannot use a hyperparameter-prior mixture")
        if mode != "manual":
            raise ValueError("bias_aware_ci requires externally fixed manual lambda/h; same-outcome REML or CV tuning is not supported")
        result["bias_aware_ci"] = bias_ci
    hyperprior = joint_hyperprior.parse_config(cfg.get('hyperparameter_prior'), has_kinship)
    if hyperprior is not None:
        result['hyperparameter_prior'] = hyperprior
    estimable_reference = cfg.get('estimable_contrast_reference', False)
    if not isinstance(estimable_reference, bool):
        raise ValueError('estimable_contrast_reference must be Boolean')
    if estimable_reference:
        if mode != 'manual' or h is None or hyperprior is not None:
            raise ValueError('estimable_contrast_reference requires manual fixed covariance shape and no hyperparameter-prior mixture')
        result['estimable_contrast_reference'] = True
    return result


def validate_input(payload, config=None):
    """Validate and return arrays; input dictionaries are never modified."""
    if not isinstance(payload, dict) or set(payload) - PAYLOAD_KEYS:
        raise ValueError("Unknown or invalid joint Bayesian input fields")
    X = _matrix(payload.get("genotype"), "genotype")
    n, p = X.shape
    if not 8 <= n <= MAX_SAMPLES or not 1 <= p <= MAX_MARKERS or n*n*p > MAX_WORK:
        raise ValueError("Joint Bayesian input exceeds sample, marker or computation limits")
    ids = _ids(payload.get("sample_ids"), n, "sample_ids")
    markers = _ids(payload.get("marker_ids"), p, "marker_ids")
    raw_y = payload.get("phenotype")
    if not isinstance(raw_y, list) or len(raw_y) != n:
        raise ValueError("phenotype must align with sample_ids")
    y = np.array([np.nan if v is None else _number(v, "phenotype") for v in raw_y])
    C = _matrix(payload.get("covariates", [[] for _ in ids]), "covariates", rows=n)
    if C.shape[1] > 64:
        raise ValueError("At most 64 adjustment covariates are supported")
    names = payload.get("covariate_names", [f"covariate_{i+1}" for i in range(C.shape[1])])
    if C.shape[1]:
        names = _ids(names, C.shape[1], "covariate_names")
    elif names != []:
        raise ValueError("covariate_names must align with covariates")
    K = None
    if payload.get("kinship") is not None:
        K = _matrix(payload["kinship"], "kinship", rows=n, cols=n, missing=False)
        scale = float(np.max(np.abs(K)))
        if scale == 0:
            raise ValueError("kinship must have positive mean diagonal")
        if not np.allclose(K, K.T, rtol=1e-9, atol=1e-10*scale):
            raise ValueError("kinship must be symmetric")
        K = (K + K.T)*.5
        if np.linalg.eigvalsh(K/scale)[0] < -1e-8:
            raise ValueError("kinship must be positive semidefinite")
        if float(np.mean(np.diag(K)/scale)) <= 0:
            raise ValueError("kinship must have positive mean diagonal")
    trait = payload.get("trait", "phenotype")
    if not isinstance(trait, str) or not trait.strip() or len(trait) > 2000:
        raise ValueError("trait must be nonempty text")
    provenance = payload.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be an object")
    try:
        json.dumps(provenance, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise ValueError("provenance must contain finite JSON-serializable values") from None
    cfg = parameters(config, K is not None)
    if cfg.get("bias_aware_ci") is not None:
        joint_bias_aware.check_budget(n, p)
    if cfg.get('hyperparameter_prior') is not None:
        joint_hyperprior.check_budget(n, p, len(cfg['hyperparameter_prior']['nodes']))
    return {"X": X, "y": y, "C": C, "K": K, "sample_ids": ids,
            "marker_ids": markers, "covariate_names": names, "trait": trait,
            "provenance": copy.deepcopy(provenance), "config": cfg}


def _column_standardization(values):
    """Anchored, scale-free column moments; missing entries have centered zero."""
    a = np.asarray(values, float); n, p = a.shape
    observed = np.isfinite(a); count = observed.sum(axis=0)
    anchors = np.zeros(p)
    if p:
        first = np.argmax(observed, axis=0)
        anchors[count > 0] = a[first[count > 0], np.flatnonzero(count > 0)]
    with np.errstate(over='ignore', invalid='ignore'):delta = a-anchors
    bad = np.any(np.isinf(delta), axis=0)
    if np.any(bad):
        anchors[bad] = 0.; delta[:, bad] = a[:, bad]
    unit = np.max(np.where(observed, np.abs(delta), 0.), axis=0, initial=0.)
    unit = np.where(unit > 0, unit, 1.)
    work = np.where(observed, delta/unit, 0.)
    offset = np.divide(work.sum(axis=0), count, out=np.zeros(p), where=count > 0)
    centered = np.where(observed, work-offset, 0.)
    sd_work = linalg.norm(centered, axis=0)/math.sqrt(n-1)
    scales = unit*sd_work
    means = anchors+unit*offset
    standardized = centered/np.where(sd_work > 0, sd_work, 1.)
    if not np.isfinite(means).all() or not np.isfinite(scales).all():
        raise ValueError('Training column moments exceed numeric range; rescale input units')
    return {'means': means, 'scales': scales, 'standardized': standardized,
            'anchors': anchors, 'unit': unit, 'offset': offset,
            'sd_work': sd_work, 'observed': count}


def _standardize_new(values, moments):
    a = np.asarray(values, float); observed = np.isfinite(a)
    with np.errstate(over='ignore', invalid='ignore'):
        work = (a-moments['anchors'])/moments['unit']-moments['offset']
    result = np.where(observed, work, 0.)/np.where(moments['sd_work'] > 0, moments['sd_work'], 1.)
    if not np.isfinite(result).all():
        raise ValueError('New design values exceed the training coordinate range')
    return result


def _response_coordinates(y):
    anchor = float(y[0])
    with np.errstate(over='ignore'):centered = y-anchor
    if not np.isfinite(centered).all():
        anchor = 0.; centered = y.copy()
    scale = float(np.max(np.abs(centered)))
    if scale == 0:
        raise ValueError('The training phenotype is constant')
    return anchor, scale, centered/scale


def _adjustment_basis(raw_C, names=None):
    """Outcome-independent nuisance coordinates shared by fit and applicability audit."""
    cm=_column_standardization(raw_C)
    all_C=np.column_stack([np.ones(len(raw_C)),cm['standardized']])
    selected=[0];dropped=[];rank=1
    for j in range(1,all_C.shape[1]):
        new_rank=np.linalg.matrix_rank(all_C[:,selected+[j]])
        if new_rank>rank:
            selected.append(j);rank=int(new_rank)
        else:dropped.append(names[j-1] if names is not None else j-1)
    return cm,all_C,all_C[:,selected],selected,dropped,rank


def _prepare(data, indices=None, allow_empty=False):
    """All imputation, aliases and scales are learned on these training rows."""
    ids = np.arange(len(data["y"])) if indices is None else np.asarray(indices, dtype=int)
    eligible = np.isfinite(data["y"][ids]) & np.all(np.isfinite(data["C"][ids]), axis=1)
    ids = ids[eligible]
    if len(ids) < 8:
        raise ValueError("At least eight phenotype/covariate-complete training samples are required")
    X = data["X"][ids].copy()
    xm = _column_standardization(X)
    observed, means, sds = xm['observed'], xm['means'], xm['scales']
    X = np.where(np.isfinite(X), X, means)
    usable = (observed > 1) & (sds > 0)
    groups = []
    lookup = {}
    for j in np.flatnonzero(usable):
        # IEEE signed zero has one numeric dosage value. Canonicalize only
        # the comparison key; preserve submitted data and provenance hashes.
        key = np.ascontiguousarray(np.where(X[:, j] == 0., 0., X[:, j])).tobytes()
        if key in lookup:
            groups[lookup[key]].append(int(j))
        else:
            lookup[key] = len(groups)
            groups.append([int(j)])
    if not groups and not allow_empty:
        raise ValueError("No variable genotype columns remain in the training samples")
    reps = np.array([g[0] for g in groups], dtype=int)
    Z = xm['standardized'][:, reps]
    raw_C = data["C"][ids]
    cm, all_C, C, selected, dropped, rank = _adjustment_basis(raw_C,data['covariate_names'])
    cmeans = cm['means']; csds = np.where(cm['scales'] > 0, cm['scales'], 1.)
    # Retain the relations used to remove nuisance aliases. New observations
    # must obey them: otherwise the flat nuisance prior leaves the prediction
    # contrast unidentified, and choosing the first submitted column is not a
    # statistical solution.
    covariate_map = linalg.lstsq(C, all_C, check_finite=False)[0]
    if len(ids)-rank < 4:
        raise ValueError("At least four residual design dimensions are required")
    # The relationship scale is defined by the training block only.
    K = None
    kscale = 1.
    if data["K"] is not None:
        K = data["K"][np.ix_(ids, ids)]
        diagonal_scale = float(np.max(np.abs(np.diag(K))))
        kscale = diagonal_scale*float(np.mean(np.diag(K)/diagonal_scale)) if diagonal_scale else 0.
        if kscale <= 0:
            raise ValueError("The training relationship block has no positive diagonal scale")
        K = K/kscale
    y = data["y"][ids]
    response_anchor, response_scale, y_work = _response_coordinates(y)
    qc = linalg.qr(C, mode='economic', check_finite=False)[0]
    adjustment_residual = y_work-qc@(qc.T@y_work)
    if linalg.norm(adjustment_residual) <= 64*np.finfo(float).eps*max(C.shape)*linalg.norm(y_work):
        raise ValueError("The phenotype has no residual variation after adjustment")
    prepared = {"ids": ids, "X": X, "Z": Z, "y": y, "C": C, "K": K,
            "kscale": kscale, "means": means, "sds": sds, "observed": observed,
            "usable": usable, "groups": groups, "reps": reps, "cmeans": cmeans,
            "csds": csds, "selected_covariates": selected, "dropped_covariates": dropped,
            "covariate_coordinate_map": covariate_map,
            "genotype_moments": xm, "covariate_moments": cm,
            "response_anchor": response_anchor, "response_scale": response_scale, "y_work": y_work,
            "data": data, "n": len(ids), "p": len(groups), "q": rank,
            "G": Z@Z.T}
    prepared["kernel_geometry"] = _kernel_geometry(prepared)
    return prepared


def _kernel_geometry(prep):
    C = prep["C"]
    Q = linalg.qr(C, mode='economic', check_finite=False)[0]
    R = np.eye(prep["n"])-Q@Q.T
    # Project the design before forming its kernel: R@(ZZ')@R subtracts
    # nearly equal dense matrices when Z lies in the nuisance span. Its
    # round-off must not be normalized into a spurious covariance direction.
    projection_rtol = 64*np.finfo(float).eps*max(prep['n'], prep['q'])
    residual_Z = prep['Z']-Q@(Q.T@prep['Z'])
    marker_projection_tolerance = projection_rtol*linalg.norm(prep['Z'])
    marker_projection_norm = linalg.norm(residual_Z)
    marker_numerically_null = marker_projection_norm <= marker_projection_tolerance
    G = np.zeros_like(R) if marker_numerically_null else residual_Z@residual_Z.T
    K = R@prep["K"]@R if prep['K'] is not None else None
    relationship_projection_tolerance = None
    relationship_projection_norm = None
    relationship_numerically_null = None
    if K is not None:
        K = .5*(K+K.T)
        relationship_projection_tolerance = projection_rtol*linalg.norm(prep['K'])
        relationship_projection_norm = linalg.norm(K)
        relationship_numerically_null = relationship_projection_norm <= relationship_projection_tolerance
        if relationship_numerically_null:K = np.zeros_like(R)
    prep['_residual_covariance_kernels'] = (R, G, K)
    marker_family = _covariance_family_rank(prep, [R, G], ['residual', 'markers'])
    family = _covariance_family_rank(prep, [R, G, K], ['residual', 'markers', 'relationship']) if K is not None else marker_family
    result = {'relationship_present': K is not None,
              'separate_components_identifiable': family['identifiable'] if K is not None else None,
              'marker_residual_components_identifiable': marker_family['identifiable'],
              'covariance_family': family,
              'marker_residual_family': marker_family,
              'projection_diagnostics': {
                  'relative_tolerance': float(projection_rtol),
                  'marker_design_residual_norm': float(marker_projection_norm),
                  'marker_design_zero_tolerance': float(marker_projection_tolerance),
                  'marker_design_numerically_null': bool(marker_numerically_null),
                  'relationship_residual_norm': float(relationship_projection_norm) if K is not None else None,
                  'relationship_zero_tolerance': float(relationship_projection_tolerance) if K is not None else None,
                  'relationship_numerically_null': bool(relationship_numerically_null) if K is not None else None}}
    if K is None:
        return result
    # Remove the isotropic residual component as well as nuisance directions.
    # K=a*I+b*G carries no separate variance-component information.
    d = prep["n"]-prep["q"]
    G = G-np.trace(G)/d*R
    K = K-np.trace(K)/d*R
    ng, nk = float(np.linalg.norm(G)), float(np.linalg.norm(K))
    tol = np.finfo(float).eps*max(1., float(np.linalg.norm(prep["K"])))*prep["n"]*64
    if nk <= tol:
        return {**result, "status": "relationship_is_isotropic_after_adjustment", "kernel_cosine": None}
    cosine = float(np.clip(np.sum(G*K)/(ng*nk), -1., 1.)) if ng > tol else None
    status = ('marker_kernel_is_isotropic_after_adjustment' if not marker_family['identifiable'] else
              'relationship_and_marker_kernels_are_linearly_dependent' if not family['identifiable'] else
              'distinct_covariance_directions')
    return {**result, "status": status,
            "kernel_cosine": cosine}


def _covariance_family_rank(prep, kernels, names):
    """Scale-free structural identification after removing fixed effects.

    Rank is taken on vectorized covariance shapes, not their Gram matrix: the
    latter squares the condition number and can hide near-but-distinct shapes.
    The tolerance bounds floating-point projection noise, not biological
    similarity. A small nonzero singular value is reported, never clipped into
    exact confounding using an arbitrary correlation cutoff.
    """
    norms = np.array([linalg.norm(k) for k in kernels])
    columns = np.column_stack([k.ravel()/norm if norm else np.zeros(k.size)
                               for k, norm in zip(kernels, norms)])
    singular = linalg.svdvals(columns, check_finite=False)
    tolerance = 64*np.finfo(float).eps*max(prep['n'], len(kernels))*float(singular[0])
    rank = int(np.sum(singular > tolerance))
    identified = rank == len(kernels)
    return {'components': names, 'rank': rank, 'component_n': len(kernels),
            'identifiable': identified, 'normalized_singular_values': singular.tolist(),
            'rank_tolerance': float(tolerance),
            'condition_number': float(singular[0]/singular[-1]) if identified else None,
            'scope': 'Linear independence of fixed-effect-residualized covariance shapes, including the unknown overall noise scale; numerical rank is not statistical precision.'}


def _fixed_h_identifiability(prep, h):
    R, G, K = prep['_residual_covariance_kernels']
    V = (1-h)*R+(h*K if K is not None else 0.)
    return _covariance_family_rank(prep, [V, G], ['fixed_background', 'markers'])


class CovarianceIdentificationError(ValueError):
    """The requested REML family cannot identify its free covariance scales."""


def _evaluate(prep, lam, h, details=False, *, work_objective=False):
    n, q = prep["n"], prep["q"]
    try:
        basis = _coefficient_svd(prep, h)
        squared = basis['singular']**2
        deficit = lam/(squared+lam)
        # Restricted determinant identity and positive SSE terms avoid the
        # conditioning of V+ZZ'/lambda, including the declared lambda endpoint.
        sse_work = float(basis['unexplained']@basis['unexplained']+
                         np.sum(deficit*basis['ycoords']**2))
        if not math.isfinite(sse_work) or sse_work <= 0:
            return (math.inf, None) if details else math.inf
        s2_work = sse_work/(n-q); response_scale = prep['response_scale']
        log_s2 = math.log(s2_work)+2*math.log(response_scale)
        noise_scale = math.sqrt(s2_work)*response_scale
        if not math.isfinite(noise_scale) or noise_scale <= 0:
            return (math.inf, None) if details else math.inf
        with np.errstate(over='ignore', under='ignore'):
            variance = float(np.float64(noise_scale)*noise_scale)
        s2 = variance if math.isfinite(variance) and variance > 0 else None
        objective_work = .5*(basis['restricted_logdet_V']+
                             np.log1p(squared/lam).sum()+(n-q)*math.log(s2_work))
        objective = objective_work+(n-q)*math.log(response_scale)
    except (linalg.LinAlgError, FloatingPointError):
        return (math.inf, None) if details else math.inf
    if details:
        mean_work = basis['vt'].T@(basis['singular']/(squared+lam)*basis['ycoords'])
        gamma_work = basis['gamma_ols_work']-basis['nuisance_feature_map']@mean_work
        contrast_score = basis['unexplained']+basis['U']@(deficit*basis['ycoords'])
        Py_work = linalg.solve_triangular(basis['L'].T, basis['contrasts']@contrast_score,
                                         lower=False, check_finite=False)
        with np.errstate(over='ignore'):
            gamma = gamma_work*response_scale; gamma[0] += prep['response_anchor']
            Py = Py_work*response_scale
        if not np.isfinite(Py).all():Py = None
        if not np.isfinite(gamma).all():gamma = None
        return float(objective_work if work_objective else objective), {"lambda": float(lam), "h": float(h), "gamma": gamma,
                                  "Py": Py, "s2": s2, "df": n-q, "prep": prep,
                                  "gamma_work": gamma_work, "Py_work": Py_work,
                                  "s2_work": s2_work, "noise_scale": noise_scale,
                                  "log_s2": log_s2, "response_scale": response_scale,
                                  "response_anchor": prep['response_anchor'],
                                  "s2_numeric_status": 'physical_variance' if s2 is not None else 'physical_variance_outside_float64_range',
                                  "objective_work": objective_work}
    return float(objective_work if work_objective else objective)


def _coefficient_svd(prep, h):
    """Cache the fixed-V error-contrast SVD across lambda nodes at one h."""
    cache = prep.setdefault('_coefficient_svd_cache', {})
    if h in cache:
        result = cache.pop(h); cache[h] = result
        return result
    V = (1-h)*np.eye(prep['n'])
    if prep['K'] is not None:V += h*prep['K']
    L = linalg.cholesky(V, lower=True, check_finite=False)
    WC = linalg.solve_triangular(L, prep['C'], lower=True, check_finite=False)
    fullQ, fullR = linalg.qr(WC, mode='full', check_finite=False)
    q = prep['q']; QC, Q = fullQ[:, :q], fullQ[:, q:]; R = fullR[:q]
    if np.any(np.abs(np.diag(R)) <= 32*np.finfo(float).eps*max(WC.shape)*np.max(np.abs(R))):
        raise linalg.LinAlgError('The fixed covariance nuisance span is numerically unresolved')
    WZ = linalg.solve_triangular(L, prep['Z'], lower=True, check_finite=False)
    Wy = linalg.solve_triangular(L, prep['y_work'], lower=True, check_finite=False)
    Xstar = Q.T@WZ; ystar = Q.T@Wy
    U, singular, vt = linalg.svd(Xstar, full_matrices=False, check_finite=False)
    if vt.shape[0] == prep['p']:
        missing = np.zeros(prep['p'])
    else:
        missing = np.maximum(0., 1-np.sum(vt*vt, axis=0))
        near = np.flatnonzero(missing <= 128*np.finfo(float).eps*max(Xstar.shape))
        for start in range(0, len(near), 8):
            indices = near[start:start+8]
            residual = -(vt.T@vt[:, indices]); residual[indices, np.arange(len(indices))] += 1.
            missing[indices] = np.sum(residual*residual, axis=0)
    ycoords = U.T@ystar
    unexplained = np.zeros_like(ystar) if U.shape[1] == len(ystar) else ystar-U@ycoords
    result = {'singular': singular, 'vt': vt, 'ycoords': ycoords, 'missing': missing,
              'U': U, 'contrasts': Q, 'L': L, 'nuisance_R': R,
              'gamma_ols_work': linalg.solve_triangular(R, QC.T@Wy, check_finite=False),
              'nuisance_feature_map': linalg.solve_triangular(R, QC.T@WZ, check_finite=False),
              'VinvC': linalg.solve_triangular(L.T, WC, lower=False, check_finite=False),
              'VinvZ': linalg.solve_triangular(L.T, WZ, lower=False, check_finite=False),
              'VinvY_work': linalg.solve_triangular(L.T, Wy, lower=False, check_finite=False),
              'unexplained': unexplained,
              'restricted_logdet_V': float(2*np.log(np.diag(L)).sum()+2*np.log(np.abs(np.diag(R))).sum())}
    # A bounded LRU avoids accumulating one dense basis per optimizer h.
    if len(cache) >= 4:cache.pop(next(iter(cache)))
    cache[h] = result
    return result


def coefficient_posterior(prep, fit):
    """Physical-phenotype-unit marginals for standardized-genotype group b.

    Stable shared callback for a fixed node or an explicit hyperprior mixture.
    No physical variance is squared merely to take its square root again.
    """
    lam = fit['lambda']; basis = _coefficient_svd(prep, fit['h'])
    singular, vt, ycoords, missing = (basis[k] for k in ('singular', 'vt', 'ycoords', 'missing'))
    denominator = singular*singular+lam
    PZ = linalg.solve_triangular(basis['L'].T,
        basis['contrasts']@((basis['U']*(singular*(lam/denominator)))@vt), lower=False, check_finite=False)
    # Positive terms retain null-space variance without subtracting 1/lam.
    scale_diag = missing/lam+np.sum(vt*vt/denominator[:, None], axis=0)
    mean_work = vt.T@(singular/denominator*ycoords)
    mean = mean_work*fit['response_scale']
    student_scale = np.sqrt(np.maximum(scale_diag, 0.))*fit['noise_scale']
    if not np.isfinite(mean).all() or not np.isfinite(student_scale).all() or np.any(student_scale <= 0):
        raise ValueError('Physical coefficient marginals exceed numeric range; rescale declared units')
    return {'mean': mean, 'student_scale': student_scale,
            'scale_diag': scale_diag, 'PZ': PZ,
            't_statistic': mean_work/(np.sqrt(np.maximum(scale_diag, 0.))*math.sqrt(fit['s2_work']))}


def _reml(prep, fixed_h):
    p = prep["p"]
    h_origin = "explicit" if fixed_h is not None else "estimated"
    if fixed_h is None and not prep["kernel_geometry"]["separate_components_identifiable"]:
        fixed_h = 0.
        h_origin = "zero: relationship kernel has no separate estimable covariance direction"
    identification = (_fixed_h_identifiability(prep, fixed_h) if fixed_h is not None else
                      prep['kernel_geometry']['covariance_family'])
    if not identification['identifiable']:
        raise CovarianceIdentificationError(
            'REML cannot identify ridge_lambda separately from the unknown noise scale '
            'in this adjusted marker/covariance design. Supply externally fixed manual '
            'parameters or an explicit finite hyperparameter prior; adding more optimizer '
            'iterations cannot identify a flat covariance family.')
    bounds = (math.log(p*1e-8), math.log(p*1e8))
    objective = lambda lam, h: _evaluate(prep, lam, h, work_objective=True)
    h_values = [fixed_h] if fixed_h is not None else [0., .5, .95]
    starts = [(lr, h, objective(math.exp(lr), h))
              for h in h_values for lr in [math.log(p)-4.6, math.log(p), math.log(p)+4.6]]
    best = min(starts, key=lambda v: v[2])
    if fixed_h is not None:
        opt = optimize.minimize_scalar(lambda log_lam: objective(math.exp(log_lam), fixed_h),
                                       bounds=bounds, method="bounded", options={"xatol": 1e-5, "maxiter": 80})
        candidates = starts+[(float(opt.x), fixed_h, float(opt.fun))]
    else:
        opt = optimize.minimize(lambda v: objective(math.exp(v[0]), v[1]),
                                [best[0], best[1]], method="L-BFGS-B", bounds=[bounds, (0., .99)],
                                options={"ftol": 1e-10, "maxiter": 80, "maxls": 30})
        candidates = starts+[(float(opt.x[0]), float(opt.x[1]), float(opt.fun))]
    # Always evaluate finite endpoints; null/very weak genetic signal can sit here.
    for h in h_values:
        candidates += [(v, h, objective(math.exp(v), h)) for v in bounds]
    selected = min(candidates, key=lambda v: v[2])
    if not math.isfinite(selected[2]):
        raise ValueError("No finite joint marginal likelihood could be fitted")
    lam, h = math.exp(selected[0]), selected[1]
    physical_objective, fit = _evaluate(prep, lam, h, True)
    record = {"method": "restricted_marginal_likelihood", "optimizer_success": bool(opt.success),
              "optimizer_message": str(opt.message), "objective": physical_objective,
              "optimization_objective_scope": "Original-unit REML with the common response-unit constant removed only during optimization.",
              "ridge_lambda": lam, "ridge_ratio_lambda_per_unique_column": lam/p,
              "kinship_h2": h, "lambda_search_bounds": [math.exp(v) for v in bounds],
              "lambda_at_search_boundary": min(abs(selected[0]-v) for v in bounds) < 1e-3,
              "kinship_fixed": fixed_h is not None,
              "kinship_parameter_origin": h_origin,
              "covariance_identifiability": identification,
              "kinship_at_search_boundary": fixed_h is None and (h < 1e-5 or h > .98999)}
    return fit, record


def _test_arrays(prep, X, C=None):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != len(prep["means"]) or np.any(np.isinf(X)):
        raise ValueError("Prediction genotype dimensions or values do not align")
    # A group tied in training has one coefficient. Averaging tied members avoids
    # choosing an arbitrary representative when test genotypes break that tie.
    features = _standardize_new(X, prep['genotype_moments'])
    Z = np.column_stack([features[:, group].mean(axis=1) for group in prep['groups']]) if prep['groups'] else np.empty((len(X), 0))
    q = len(prep["cmeans"])
    raw_C = np.empty((len(X), 0)) if C is None and q == 0 else np.asarray(C, dtype=float)
    if raw_C.shape != (len(X), q) or not np.all(np.isfinite(raw_C)):
        raise ValueError("Prediction covariates must be complete and align with training columns")
    all_C = np.column_stack([np.ones(len(X)), _standardize_new(raw_C, prep['covariate_moments'])])
    selected_C = all_C[:, prep["selected_covariates"]]
    if prep['dropped_covariates']:
        constant = prep['covariate_moments']['scales'] == 0
        constant_violation = np.any(raw_C[:, constant] != prep['covariate_moments']['anchors'][constant])
        relation = prep['covariate_coordinate_map']
        residual = all_C-selected_C@relation
        magnitude = np.maximum(1., np.abs(all_C)+np.abs(selected_C)@np.abs(relation))
        tolerance = 64*np.finfo(float).eps*max(prep['n'], all_C.shape[1])*magnitude
        if constant_violation or np.any(np.abs(residual) > tolerance):
            raise ValueError('Prediction covariates violate the linear/constant relations '
                             'learned in training. This new nuisance contrast is not identified; '
                             'provide a training-supported covariate design rather than dropping '
                             'a column according to its input order.')
    return Z, selected_C


def _predict(fit, X, C=None, Kcross=None, Ktest=None, mass=.95, *, return_work=False):
    prep = fit["prep"]
    Z, C = _test_arrays(prep, X, C)
    m = len(Z)
    h = fit["h"]
    basis = _coefficient_svd(prep, h)
    cross = np.zeros((m, prep['n']))
    diagonal = np.full(m, 1-h)
    if h:
        if Kcross is None or Ktest is None:
            raise ValueError("Relationship prediction needs cross and test blocks of the same kernel")
        kc = np.asarray(Kcross, dtype=float)
        kt = np.asarray(Ktest, dtype=float)
        if kc.shape != (m, prep["n"]) or kt.shape != (m, m) or not np.all(np.isfinite(kc)) or not np.all(np.isfinite(kt)):
            raise ValueError("Prediction relationship blocks do not align")
        cross = h*kc/prep["kscale"]
        diagonal += h*np.diag(kt)/prep["kscale"]
    # Condition the background errors using V alone. Ridge uncertainty then
    # enters as positive posterior terms, never as G/lambda minus itself.
    adjusted_C = C-cross@basis['VinvC']
    adjusted_Z = Z-cross@basis['VinvZ']
    features = adjusted_Z-adjusted_C@basis['nuisance_feature_map']
    coordinates = features@basis['vt'].T
    squared = basis['singular']**2; denominator = squared+fit['lambda']
    mu_work = cross@basis['VinvY_work']+adjusted_C@basis['gamma_ols_work']
    mu_work += (coordinates*(basis['singular']/denominator))@basis['ycoords']
    mu = mu_work*fit['response_scale']+fit['response_anchor']
    white_cross = linalg.solve_triangular(basis['L'], cross.T, lower=True, check_finite=False)
    conditional_noise = diagonal-np.sum(white_cross*white_cross, axis=0)
    if np.min(conditional_noise, initial=0.) < -1e-7*max(1., float(np.max(np.abs(diagonal)))):
        raise ValueError("Prediction kernel blocks do not define a valid conditional covariance")
    nuisance_map = linalg.solve_triangular(basis['nuisance_R'].T, adjusted_C.T,
                                          lower=True, check_finite=False).T
    if basis['vt'].shape[0] == prep['p']:
        missing_norm = np.zeros(m)
    else:
        missing_features = features-coordinates@basis['vt']
        missing_norm = np.sum(missing_features*missing_features, axis=1)
    variance_factor = (np.maximum(conditional_noise, 0.)+np.sum(nuisance_map*nuisance_map, axis=1)+
                       np.sum(coordinates*coordinates/denominator, axis=1)+missing_norm/fit['lambda'])
    scales_work = np.sqrt(fit['s2_work']*np.maximum(variance_factor, 0.))
    scales = scales_work*fit['response_scale']
    qt = stats.t.isf((1-mass)/2, fit["df"])
    result = {"mean": mu, "scale": scales, "lower": mu-qt*scales, "upper": mu+qt*scales,
              "df": fit["df"], "credible_mass": mass}
    if return_work:
        result.update(mean_work=mu_work, scale_work=scales_work,
                      response_scale=fit['response_scale'], response_anchor=fit['response_anchor'])
    return result


def _select(data, prep):
    cfg = data["config"]
    if cfg["mode"] == "manual":
        _, fit = _evaluate(prep, cfg["ridge_lambda"], cfg["kinship_h2"], True)
        if fit is None:
            raise ValueError("The manual covariance could not be fitted")
        return fit, {"method": "manual", "ridge_lambda": fit["lambda"], "kinship_h2": fit["h"],
                     "covariance_identifiability": _fixed_h_identifiability(prep, fit['h']),
                     "parameter_scope": "Externally supplied prior/covariance parameters; likelihood identification is not required to condition on them."}
    if cfg["mode"] == "default":
        try:
            return _reml(prep, cfg["kinship_h2"])
        except CovarianceIdentificationError:
            if cfg.get('hyperparameter_prior') is None:
                raise
            # A proper finite prior remains a defined model even where its
            # likelihood cannot distinguish covariance allocations. Keep an
            # explicitly labelled node for the established conditional output;
            # only hyperparameter_mixture is the integrated posterior.
            fits, weights, nodes = joint_hyperprior.fit_nodes(prep, cfg['hyperparameter_prior'], _evaluate)
            index = int(np.argmax(weights)); fit = fits[index]
            fit['_conditional_reference_only'] = True
            return fit, {'method': 'finite_prior_reference_node',
                         'ridge_lambda': fit['lambda'], 'kinship_h2': fit['h'],
                         'reference_node_index': index, 'reference_node': nodes[index],
                         'conditional_reference_only': True,
                         'covariance_identifiability': prep['kernel_geometry']['covariance_family'],
                         'reason': 'The free REML covariance family is not identified. The highest posterior-weight declared finite node is a conditional reference, not a data-identified point estimate.',
                         'reference_selection': 'Maximum posterior node weight; an exact tie retains declared node order.',
                         'integrated_result': 'hyperparameter_mixture',
                         'parameter_scope': 'The complete finite-prior mixture remains the integrated result; reference rows and fitted values condition on this one node.'}
    k = cfg["folds"]
    if prep["n"]//k < 2 or prep["n"]-math.ceil(prep["n"]/k) < max(8, prep["q"]+4):
        raise ValueError("Too few training samples for the selected fold count and adjustment design")
    shuffled = np.random.default_rng(cfg["seed"]).permutation(prep["ids"])
    folds = np.array_split(shuffled, k)
    ratios = [1e-3, .1, 1., 10., 1e3]
    hs = [cfg["kinship_h2"]] if cfg["kinship_h2"] is not None else [0., .5, .9]
    if cfg["kinship_h2"] is None and not prep["kernel_geometry"]["separate_components_identifiable"]:
        hs = [0.]
    choices = [(ratio, h) for h in hs for ratio in ratios]
    totals = np.zeros(len(choices))
    counts = np.zeros(len(choices), dtype=int)
    common_log_scale = 0.
    records = []
    for fi, test in enumerate(folds):
        train = np.setdiff1d(prep["ids"], test)
        fold_prep = _prepare(data, train, allow_empty=True)
        Kcross = data["K"][np.ix_(test, fold_prep["ids"])] if data["K"] is not None else None
        Ktest = data["K"][np.ix_(test, test)] if data["K"] is not None else None
        for ci, (ratio, h) in enumerate(choices):
            lam = ratio*max(1, fold_prep["p"])
            _, fit = _evaluate(fold_prep, lam, h, True)
            if fit is None:
                raise ValueError("An inner-fold model has no finite posterior")
            pred = _predict(fit, data["X"][test], data["C"][test], Kcross, Ktest, return_work=True)
            if np.any(pred["scale_work"] <= 0):
                raise ValueError("An inner-fold predictive scale is not positive")
            test_y = (data['y'][test]-pred['response_anchor'])/pred['response_scale']
            logscore = stats.t.logpdf((test_y-pred['mean_work'])/pred['scale_work'], fit['df'])-np.log(pred['scale_work'])
            totals[ci] += float(logscore.sum())
            counts[ci] += len(test)
        common_log_scale += len(test)*math.log(fold_prep['response_scale'])
        records.append({"fold": fi+1, "training_n": len(train), "test_n": len(test),
                        "training_unique_columns": fold_prep["p"],
                        "training_sample_ids_sha256": _digest([data["sample_ids"][i] for i in train]),
                        "test_sample_ids_sha256": _digest([data["sample_ids"][i] for i in test]),
                        "training_imputation_means_sha256": _digest(fold_prep["means"].tolist())})
    work_means = totals/counts
    means = work_means-common_log_scale/counts
    # An exact tie selects stronger shrinkage, then less relationship dependence.
    selected = max(range(len(choices)), key=lambda j: (work_means[j], choices[j][0], -choices[j][1]))
    ratio, h = choices[selected]
    _, fit = _evaluate(prep, ratio*prep["p"], h, True)
    tuning = {"method": "training_only_inner_cv_predictive_log_score", "folds": k,
              "seed": cfg["seed"], "ridge_lambda": fit["lambda"], "kinship_h2": h,
              "selected_ridge_ratio": ratio, "selection_score": float(means[selected]),
              "kinship_parameter_origin": "zero: relationship kernel has no separate estimable covariance direction" if hs == [0.] and cfg["kinship_h2"] is None else "explicit" if cfg["kinship_h2"] is not None else "inner_fold_prediction",
              "grid_origin": "A logarithmic regularization path spanning weak to strong shrinkage; lambda is scaled by the number of unique training columns. This grid is computational, not a biological threshold.",
              "score_rows": [{"ridge_ratio": r, "kinship_h2": hh, "mean_predictive_log_density": float(means[i])}
                             for i, (r, hh) in enumerate(choices)], "fold_rows": records,
              "preprocessing": "Aliases, mean imputation, scales and adjustment rank are learned separately in every training fold.",
              "covariance_identifiability": prep['kernel_geometry']['covariance_family'],
              "fixed_selected_h_identifiability": _fixed_h_identifiability(prep, h),
              "evaluation_scope": "Inner-fold scores select hyperparameters; use an independent outer split to estimate predictive performance."}
    return fit, tuning


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def _effect_interval_reference(prep, fit, mass):
    """Full-design unpenalized GLS comparison; never replaces ridge intervals.

    Its classical t interpretation needs a fixed full-rank candidate design and
    a fixed, correctly specified covariance shape. Learning h from y does not
    meet that condition. No marginal or selected-submodel fallback is used.
    """
    n, q, p = prep["n"], prep["q"], prep["p"]
    automatic_h = prep["K"] is not None and (prep["data"]["config"]["kinship_h2"] is None or
                                           fit.get('_conditional_reference_only', False))
    result = {"schema": "oryvia.joint_effect_interval_reference.v1", "status": "not_available",
              "reason": None, "rows": [], "interval_type": "pointwise_frequentist_GLS_t",
              "estimand": "Same original-unit full-design alias-group joint coefficients as the ridge rows; no per-member attribution.",
              "covariance_shape_scope": "automatic_or_estimated" if automatic_h else "fixed_declared",
              "calibration_scope": "conditional_plugin_covariance_not_exact_fixed_truth_guarantee" if automatic_h else
                  "pointwise_t_under_fixed_candidate_design_Gaussian_fixed_correct_covariance_shape",
              "candidate_selection_scope": "Not independently verified; no same-outcome candidate selection or simultaneous/selective coverage correction.",
              "confidence_level": float(mass), "residual_df": n-q-p, "design_rank": None,
              "coefficient_target": "joint_full_design_not_marginal", "ridge_intervals_replaced": False,
              "kinship_h2": fit["h"],
              "not_established": ["study-specific covariance correctness", "upstream candidate selection correction",
                  "familywise/simultaneous coverage", "causal identification"]}
    if automatic_h:
        result["not_established"].append("frequentist calibration after learning covariance shape from the same outcomes")
    if q+p >= n:
        result["reason"] = "full_joint_design_has_no_positive_residual_df"
        return result
    V = (1-fit["h"])*np.eye(n)
    if prep["K"] is not None:
        V += fit["h"]*prep["K"]
    try:
        chol = linalg.cholesky(V, lower=True, check_finite=False)
        design = np.column_stack([prep["C"], prep["Z"]])
        W = linalg.solve_triangular(chol, design, lower=True, check_finite=False)
        # Same physical regression in normalized response coordinates; this
        # avoids squaring tiny units or an arbitrary outcome intercept.
        y = linalg.solve_triangular(chol, prep['y_work'], lower=True, check_finite=False)
        if not np.isfinite(W).all() or not np.isfinite(y).all():
            result["reason"] = "reference_numerically_unresolved"
            return result
        U, singular, vt = linalg.svd(W, full_matrices=False, check_finite=False)
        tolerance = 32*np.finfo(float).eps*max(W.shape)*singular[0]
        rank = int(np.sum(singular > tolerance))
        condition = float(singular[0]/singular[-1]) if singular[-1] else math.inf
        result.update(design_rank=rank, rank_tolerance=float(tolerance),
                      design_condition_number=condition if math.isfinite(condition) else None)
        if rank != q+p:
            result["reason"] = "full_joint_design_rank_deficient_or_numerically_unresolved"
            return result
        coefficients = vt.T@((U.T@y)/singular)
        residual = y-W@coefficients
        residual_norm = float(linalg.norm(residual))
        y_norm = float(linalg.norm(y))
        if not np.isfinite([residual_norm,y_norm]).all() or residual_norm <= 64*np.finfo(float).eps*max(W.shape)*y_norm:
            result["reason"] = "no_numerically_resolved_full_model_residual_variation"
            return result
        df = n-rank
        residual_scale = residual_norm/math.sqrt(df)
        diagonal = np.sum((vt.T/singular)**2, axis=1)
        critical = float(stats.t.isf((1-mass)/2, df))
        reference_rows = []
        for k, group in enumerate(prep["groups"]):
            j = group[0]; marker_scale = prep["sds"][j]
            mean = float(coefficients[q+k]*prep['response_scale']/marker_scale)
            se = float(residual_scale*math.sqrt(diagonal[q+k])*prep['response_scale']/marker_scale)
            lower, upper = mean-critical*se, mean+critical*se
            if not np.isfinite([mean,se,lower,upper]).all() or se <= 0:
                result["reason"] = "reference_numerically_unresolved"
                return result
            members = [prep["data"]["marker_ids"][v] for v in group]
            reference_rows.append({"marker_id": members[0], "members": members,
                "mean": mean, "standard_error": se, "lower": lower, "upper": upper,
                "confidence_level": float(mass), "df": df,
                "estimate_unit": "phenotype units per original genotype unit"})
        physical_noise = residual_scale*prep['response_scale']
        with np.errstate(over='ignore', under='ignore'):
            variance = float(np.float64(physical_noise)*physical_noise)
        result.update(status="available", reason="full_joint_GLS_reference_computed",
                      residual_df=df, residual_variance=variance if math.isfinite(variance) and variance > 0 else None,
                      residual_standard_deviation=float(physical_noise),
                      log_residual_variance=2*(math.log(residual_scale)+math.log(prep['response_scale'])), rows=reference_rows)
        return result
    except (linalg.LinAlgError, FloatingPointError, OverflowError):
        result["reason"] = "reference_numerically_unresolved"
        return result


def _estimable_effect_interval_reference(prep, mass):
    """Opt-in fixed-shape reference, with target-specific estimability gates."""
    cfg=prep['data']['config'];h=cfg['kinship_h2'];n=prep['n']
    V=(1-h)*np.eye(n)+(h*prep['K'] if prep['K'] is not None else 0.)
    design=np.column_stack([prep['C'],prep['Z']])
    specs=[{'coordinate':prep['q']+k,'divisor':float(prep['sds'][group[0]])}
           for k,group in enumerate(prep['groups'])]
    result=estimable_gls.intervals(design,prep['y_work'],V,specs,mass,prep['response_scale'])
    identities=[{'marker_id':prep['data']['marker_ids'][group[0]],
                 'members':[prep['data']['marker_ids'][j] for j in group],
                 'estimate_unit':'phenotype units per original genotype unit',
                 'target':'original_dosage_alias_group_total' if len(group)>1 else 'original_dosage_joint_coefficient'}
                for group in prep['groups']]
    for field in ('rows','target_diagnostics'):
        for row in result[field]:
            row.update(identities[row['contrast_index']])
    result.update(covariance_shape_scope='fixed_declared',kinship_h2=h,
        coefficient_target='estimable_full_design_contrast_not_minimum_norm_attribution',
        estimand='Original-unit exact-alias group total conditional on all supplied retained columns; unavailable directions are not assigned minimum-norm coefficients.',
        calibration_scope='pointwise_Gaussian_t_for_estimable_prespecified_contrasts_with_fixed_correct_covariance_shape_and_positive_residual_df',
        candidate_selection_scope='Not independently verified; design and contrasts must not be selected with the evaluated outcomes.',
        family_scope='All requested targets are retained in target_diagnostics; available rows can be a subset. No simultaneous or selected-subset coverage guarantee.',
        ridge_intervals_replaced=False,regularization_used_by_reference=False,
        not_established=['study-specific covariance correctness','outcome-driven candidate selection correction','simultaneous coverage','causal identification'])
    return result


def _resolution_diagnostics(prep, fit, PZ, scale_diag):
    """Self and aggregate cross response without allocating p-by-p H."""
    lam = fit["lambda"]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        Q = PZ/lam
        self_response = np.sum(prep["Z"]*Q, axis=0)
        squared_row_norm = np.sum(Q*(prep["G"]@Q), axis=0)
        cross_squared = squared_row_norm-self_response*self_response
        scale_ratio = lam*scale_diag
    tolerance = 512*np.finfo(float).eps*max(prep["n"],prep["p"],1)
    valid = (np.isfinite(self_response)&np.isfinite(cross_squared)&np.isfinite(scale_ratio)&
             (cross_squared>=-tolerance)&(self_response>=-tolerance)&(self_response<=1+tolerance)&
             (scale_ratio>=-tolerance)&(scale_ratio<=1+tolerance))
    rows = []
    for k in range(prep["p"]):
        rows.append({"linear_resolution_diagonal": float(self_response[k]) if valid[k] else None,
                     "cross_effect_response_l2": float(math.sqrt(max(0.,cross_squared[k]))) if valid[k] else None,
                     "posterior_to_prior_scale_ratio": float(scale_ratio[k]) if valid[k] else None,
                     "resolution_status": "computed_conditional_geometry" if valid[k] else "numerically_unresolved"})
    return rows, {"schema": "oryvia.joint_effect_interval_diagnostics.v1",
        "posterior_interval_type": "pointwise_Student_marginal_credible_interval",
        "fixed_truth_coverage": "not_established_for_this_dataset",
        "hyperparameters_conditioned_on": ["ridge_lambda", "kinship_h2"],
        "geometry_parameterization": "b_j = training_genotype_sd_j * original_unit_alias_group_coefficient_j; isotropic ridge prior on b",
        "linear_response_definition": "For fixed lambda,h and design, E(b_hat | fixed b)=H b, H=Z-transpose P Z/lambda. Learned hyperparameters make this response data dependent.",
        "self_and_cross_effects": "bias_j=(H_jj-1)*b_j + sum_{k!=j}H_jk*b_k. H_jj is self response; cross_effect_response_l2 is sqrt(sum_{k!=j}H_jk^2), not the realized cross contribution.",
        "cross_effect_bound": "For fixed unknown b, abs(sum_{k!=j} H_jk*b_k) <= cross_effect_response_l2_j * norm(b_-j,2); the coefficient norm is unknown and no bias bound is inferred from data.",
        "original_unit_response": "D^-1 H D for D=diag(training genotype SDs); standardized cross L2 is not an original-unit bias or sampling error.",
        "prior_scale_ratio_definition": "lambda * posterior coefficient scale-matrix diagonal before multiplying by s_squared; not a PIP, probability of correctness, or frequentist variance ratio.",
        "geometry_numeric_tolerance": float(tolerance),
        "no_interval_rescaling": True,
        "coverage_boundary": "Sparse strong fixed effects can have poor credible-interval coverage under global shrinkage. Posterior algebra and prediction scores do not establish fixed-truth coverage; no interval is widened or recalibrated here."}


def analyze_joint(payload, config=None):
    data = validate_input(payload, config)
    prep = _prepare(data)
    fit, tuning = _select(data, prep)
    marginals = coefficient_posterior(prep, fit)
    mu, scales = marginals['mean'], marginals['student_scale']
    scale_diag, PZ = marginals['scale_diag'], marginals['PZ']
    sd = scales*math.sqrt(fit["df"]/(fit["df"]-2))
    qt = stats.t.isf((1-data["config"]["credible_mass"])/2, fit["df"])
    resolution_rows, interval_diagnostics = _resolution_diagnostics(prep, fit, PZ, scale_diag)
    rows = []
    for k, group in enumerate(prep["groups"]):
        j = group[0]
        original_mean = float(mu[k]/prep["sds"][j])
        original_scale = float(scales[k]/prep["sds"][j])
        original_sd = float(sd[k]/prep["sds"][j])
        if not np.isfinite([original_mean, original_scale, original_sd]).all() or original_scale <= 0:
            raise ValueError('Original-unit joint effects exceed numeric range; rescale declared units')
        positive = float(stats.t.sf(-marginals['t_statistic'][k], fit["df"]))
        negative = float(stats.t.sf(marginals['t_statistic'][k], fit["df"]))
        values = prep["X"][:, j]
        binary = bool(np.all(np.isin(values, [0., 1.]))) and bool(np.all(np.isfinite(data["X"][prep["ids"], j])))
        member_ids = [data["marker_ids"][v] for v in group]
        rows.append({**resolution_rows[k], "marker_id": member_ids[0], "members": member_ids, "member_n": len(group),
                     "estimate_unit": "phenotype units per original genotype unit",
                     "mean": original_mean, "sd": original_sd, "student_scale": original_scale,
                     "lower": original_mean-qt*original_scale, "upper": original_mean+qt*original_scale,
                     "credible_mass": data["config"]["credible_mass"], "df": fit["df"],
                     "prob_positive": positive, "prob_negative": negative,
                     "training_observed_genotype_n": int(prep["observed"][j]),
                     "training_carrier_n": int(np.sum(values == 1)) if binary else None,
                     "training_reference_n": int(np.sum(values == 0)) if binary else None,
                     "small_group_n": int(min(np.sum(values == 0), np.sum(values == 1))) if binary else None,
                     "rare_carrier_lt3": bool(min(np.sum(values == 0), np.sum(values == 1)) < 3) if binary else None,
                     "status": "alias_group_joint_coefficient" if len(group) > 1 else "joint_coefficient"})
    excluded = [{"marker_id": data["marker_ids"][j], "status": "no_training_variation" if prep["observed"][j] > 1 else "fewer_than_two_observed_genotypes",
                 "training_observed_genotype_n": int(prep["observed"][j])}
                for j in np.flatnonzero(~prep["usable"])]
    Ktrain = data["K"][np.ix_(prep["ids"], prep["ids"])] if data["K"] is not None else None
    pred = _predict(fit, data["X"][prep["ids"]], data["C"][prep["ids"]], Ktrain, Ktrain, data["config"]["credible_mass"])
    fitted = [{"sample_id": data["sample_ids"][i], "observed": float(data["y"][i]),
               "fitted_mean": float(pred["mean"][j]), "residual": float(data["y"][i]-pred["mean"][j])}
              for j, i in enumerate(prep["ids"])]
    result = {"schema": SCHEMA, "status": "complete", "trait": data["trait"],
            "method": "Gaussian joint ridge with optional relationship covariance",
            "rows": rows, "excluded_rows": excluded, "fitted_rows": fitted,
            "effect_interval_diagnostics": interval_diagnostics,
            "effect_interval_reference": _effect_interval_reference(prep, fit, data["config"]["credible_mass"]),
            "tuning": tuning, "parameters": data["config"], "formulas": FORMULAS, "references": REFERENCES,
            "diagnostics": {"input_n": len(data["y"]), "fitted_n": prep["n"], "input_marker_n": len(data["marker_ids"]),
                            "unique_training_columns": prep["p"], "alias_column_n": int(sum(len(g)-1 for g in prep["groups"])),
                            "excluded_marker_n": len(excluded), "adjustment_rank_including_intercept": prep["q"],
                            "dropped_redundant_covariates": prep["dropped_covariates"], "posterior_df": fit["df"],
                            "noise_scale_squared": fit["s2"], "kinship_used": fit["h"] > 0,
                            "noise_scale_standard_deviation": fit['noise_scale'],
                            "log_noise_scale_squared": fit['log_s2'],
                            "noise_scale_numeric_status": fit['s2_numeric_status'],
                            "relationship_marker_kernel_geometry": prep["kernel_geometry"],
                            "kinship_training_mean_diagonal": prep["kscale"] if data["K"] is not None else None,
                            "genotype_imputation": "Observed-training-column mean; constant/all-missing columns are excluded.",
                            "missing_phenotype_or_covariate_ids": [data["sample_ids"][i] for i in range(len(data["y"])) if i not in set(prep["ids"])],
                            "fit_evaluation": "Fitted residuals are in-sample descriptions, not predictive validation."},
            "provenance": copy.deepcopy(data["provenance"]),
            "scope": "Joint conditional Gaussian association effects in the original phenotype unit. A tied group has one shared coefficient, not separate effects for its members. Selected hyperparameters are held fixed in the posterior. Relationship covariance is not a dated phylogeny or a test of evolutionary selection.",
            "uncertainty": "Student coefficient intervals integrate the Gaussian noise scale and nuisance coefficients. Ridge and relationship hyperparameter uncertainty is not integrated. kinship_h2 is the relationship fraction of the background covariance, not total phenotypic heritability after adding marker effects.",
            "causal_interpretation": "Joint adjustment alone does not identify a causal effect."}
    if tuning.get('conditional_reference_only'):
        result['conditional_rows_scope'] = 'finite_prior_reference_node; use hyperparameter_mixture for integrated means, probabilities and credible intervals'
        result['effect_interval_diagnostics']['parameter_selection_scope'] = 'finite_prior_reference_node_not_REML_identified'
    if data['config'].get('estimable_contrast_reference'):
        result['effect_interval_estimable_reference'] = _estimable_effect_interval_reference(prep,data['config']['credible_mass'])
    if data["config"].get("bias_aware_ci") is not None:
        V = (1-fit["h"])*np.eye(prep["n"])
        if prep["K"] is not None:
            V += fit["h"]*prep["K"]
        ci = joint_bias_aware.intervals(prep["Z"], prep["y"], prep["C"], V, fit["lambda"],
            prep["sds"][prep["reps"]], prep["groups"], data["marker_ids"], data["config"]["bias_aware_ci"])
        ci.update(kinship_h2=float(fit["h"]),
                  kinship_training_mean_diagonal=float(prep["kscale"]) if prep["K"] is not None else None,
                  fitted_sample_ids=[data["sample_ids"][i] for i in prep["ids"]],
                  excluded_marker_ids=[r["marker_id"] for r in excluded],
                  nuisance_rank=prep["q"], candidate_selection_not_independently_verified=True)
        result["effect_interval_bias_aware"] = ci
    if data['config'].get('hyperparameter_prior') is not None:
        result['hyperparameter_mixture'] = joint_hyperprior.analyze(prep,
            data['config']['hyperparameter_prior'], data['config']['credible_mass'],
            _evaluate, coefficient_posterior)
        result['uncertainty'] += ' The separate hyperparameter_mixture output integrates the explicitly declared finite prior; the original rows remain conditional.'
    return result


def fit_predict(train_payload, test_genotype, test_covariates=None, kinship_cross=None,
                kinship_test=None, config=None):
    """Fit using training phenotypes only; predict new original-scale genotypes.

    If K is used, kinship_cross is test × original-training-input rows and
    kinship_test is test × test. Both must be blocks of the same PSD kernel.
    No test phenotype is accepted. Returned intervals predict a new observation.
    """
    data = validate_input(train_payload, config)
    if data['config'].get('estimable_contrast_reference'):
        raise ValueError('estimable_contrast_reference reports coefficient contrasts, not future-observation prediction intervals')
    if data["config"].get("bias_aware_ci") is not None:
        raise ValueError("bias_aware_ci reports joint effects in analyze_joint; prediction has a different interval target")
    prep = _prepare(data)
    fit, tuning = _select(data, prep)
    X = _matrix(test_genotype, "test_genotype", cols=len(data["marker_ids"]))
    C = _matrix(test_covariates if test_covariates is not None else [[] for _ in range(len(X))],
                "test_covariates", rows=len(X), cols=data["C"].shape[1], missing=False)
    cross = None
    test = None
    if fit["h"] or any(node['kinship_h2'] for node in data['config'].get('hyperparameter_prior', {}).get('nodes', [])):
        cross = _matrix(kinship_cross, "kinship_cross", rows=len(X), cols=len(data["y"]), missing=False)[:, prep["ids"]]
        test = _matrix(kinship_test, "kinship_test", rows=len(X), cols=len(X), missing=False)
        # Require the combined kernel, not just its blocks, to be a valid covariance.
        train = data["K"][np.ix_(prep["ids"], prep["ids"])]
        combined = np.block([[train, cross.T], [cross, test]])
        scale = float(np.max(np.abs(combined)))
        if scale == 0 or not np.allclose(combined, combined.T, rtol=1e-9, atol=1e-10*scale) or np.linalg.eigvalsh(combined/scale)[0] < -1e-8:
            raise ValueError("Prediction relationship blocks must form one symmetric PSD kernel")
    pred = _predict(fit, X, C, cross, test, data["config"]["credible_mass"])
    result = {**{k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in pred.items()},
            "tuning": tuning, "training_n": prep["n"], "training_unique_columns": prep["p"],
            "training_imputation_means": prep["means"].tolist(),
            "training_scales": prep["sds"].tolist(),
            "training_excluded_marker_ids": [data["marker_ids"][j] for j in np.flatnonzero(~prep["usable"])],
            "prediction_scope": "Student predictive intervals for new observations, conditional on selected hyperparameters and supplied genotype/relationship information."}
    if data['config'].get('hyperparameter_prior') is not None:
        result['hyperparameter_mixture'] = joint_hyperprior.predict(prep,
            data['config']['hyperparameter_prior'], data['config']['credible_mass'],
            _evaluate, _predict, X, C, cross, test)
    return result


def example(method_id="bayesian_joint"):
    rng = np.random.default_rng(23)
    x = rng.binomial(1, .35, (48, 6)).astype(float)
    x[:, 1] = x[:, 0]
    c = rng.normal(size=(48, 1))
    y = .8*x[:, 0]-.5*x[:, 3]+.2*c[:, 0]+rng.normal(0, .6, 48)
    return {"method_id": method_id,
            "payload": {"sample_ids": [f"SIM_{i+1:03}" for i in range(48)], "genotype": x.tolist(),
                        "marker_ids": [f"SIM_G{i+1}" for i in range(6)], "phenotype": y.tolist(),
                        "covariates": c.tolist(), "covariate_names": ["SIM_background"],
                        "trait": "synthetic_continuous_trait",
                        "provenance": {"source": "ORYVIA synthetic example", "seed": 23}},
            "config": {"mode": "default", "credible_mass": .95}, "synthetic": True}

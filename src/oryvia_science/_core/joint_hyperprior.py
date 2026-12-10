"""Exact marginalization over an explicitly declared finite ridge/kernel prior.

Every node has the same cohort, nuisance design and coefficient definition.
This is a discrete model, not a quadrature claim about a continuous hyperprior.
"""
from __future__ import annotations

import math
import numbers
import numpy as np
from scipy import special, stats

SCHEMA = 'oryvia.joint_hyperparameter_mixture.v1'
MAX_NODES = 32
MAX_WORK = 2_000_000_000
KEYS = {'nodes', 'source', 'trait_unit', 'outcome_independent_prior_confirmed'}
FORMULAS = [{'id': 'joint.hyperprior.weights',
  'latex': 'w_l=\\pi_l m_l(y)/\\sum_k\\pi_k m_k(y),\\quad m_l(y)\\propto '
           '|A_l|^{-1/2}|C^TA_l^{-1}C|^{-1/2}(s_l^2)^{-(n-q)/2}',
  'meaning': 'Optional explicit finite prior; all nodes share the cohort, nuisance design and reference scale '
             'prior.',
  'symbols': ['l=1,…,L: explicitly supplied distinct hyperparameter nodes (λ_l,h_l); π_l>0: their prior '
              'probabilities after normalizing the supplied positive relative weights.',
              'A_l=(1−h_l)I+h_lK+λ_l⁻¹ZZᵀ∈Rⁿˣⁿ; C∈Rⁿˣᵠ: one shared full-rank nuisance design; q=rank(C), '
              'ν=n−q.',
              'P_l=A_l⁻¹−A_l⁻¹C(CᵀA_l⁻¹C)⁻¹CᵀA_l⁻¹ and s_l²=yᵀP_ly/ν>0; m_l(y): integrated likelihood up to '
              'the same constant at every node.',
              'w_l: posterior node probability. All nodes integrate the same reference prior p(γ,σ²)∝1/σ² and '
              'the node-specific proper Gaussian marker prior; log-sum-exp normalizes log π_l+log m_l(y).'],
  'units': 'λ_l, h_l, π_l and w_l are dimensionless; s_l² has squared phenotype units. Relative integrated '
           'likelihoods are meaningful only within the common cohort, nuisance basis, phenotype unit and '
           'reference-prior convention.',
  'assumptions': ['The finite node support, weights and their scientific source are declared independently of '
                  'the analyzed outcomes; no grid or uniform prior is inserted automatically.',
                  'Every node shares the cohort, group coordinates, nuisance design, imputation and Gaussian '
                  'covariance family; all node posteriors must be proper with resolved positive residual '
                  'energy.',
                  'Constants of the improper shared reference prior cancel within this fixed family; they do '
                  'not license evidence comparisons with different cohorts, nuisance dimensions or unrelated '
                  'priors.',
                  'All declared nodes are evaluated; failure at one node stops the operation rather than '
                  'renormalizing a changed prior. Indistinguishable likelihoods can retain prior-dependent '
                  'node allocations.'],
  'reference_urls': ['https://sites.stat.columbia.edu/gelman/book/',
                     'https://authors.library.caltech.edu/records/r7qgh-q6g10']},
 {'id': 'joint.hyperprior.mixture',
  'latex': 'F_j(x)=\\sum_lw_l T_{n-q}((x-\\mu_{lj})/a_{lj}),\\quad a_{lj}^2=(T_l)_{jj}',
  'meaning': 'Marginal intervals invert the mixture CDF; component endpoints are not averaged.',
  'symbols': ['ν=n−q: shared Student degrees of freedom. T_ν(·) is the standard univariate Student CDF, while '
              'T_l is the node-l coefficient Student scale matrix.',
              'μ_l=λ_l⁻¹ZᵀP_ly and T_l=s_l²(λ_l⁻¹I_p−λ_l⁻²ZᵀP_lZ) in training-standardized coefficient '
              'coordinates; a_lj=√(T_l)_{jj}>0 is Student scale, not posterior SD.',
              'For actual original-genotype-unit output, μ_lj and a_lj are both divided by the same training '
              'group SD d_j before mixture evaluation; the symbol b_j then denotes that transformed common '
              'group effect.',
              'F_j(x): weighted marginal CDF of the same coefficient at every node; w_l: posterior node '
              'weights; equal-tailed mass c uses F_j⁻¹((1−c)/2) and F_j⁻¹(1−(1−c)/2).',
              'The implementation inverts the mixture CDF in centered/scaled coordinates and evaluates '
              'opposite tails directly; signed log-tail balancing avoids rounded CDF plateaus at component-weight prefixes. It does not average component endpoints.'],
  'units': 'μ_lj, a_lj and x must use the same coefficient unit; T_l diagonal entries use its squared unit. '
           'The Student argument is dimensionless. Exported effect intervals use phenotype per original '
           'genotype unit.',
  'assumptions': ['This is an exact finite sum over the declared discrete hyperprior, not an asserted '
                  'quadrature approximation to an unspecified continuous hyperprior.',
                  'All components describe the identical group-coefficient estimand and have positive resolved '
                  'scales; alias members do not become individually distinguishable through mixing.',
                  'The output is a marginal posterior credible interval conditional on the declared model '
                  'family and prior; it carries no simultaneous, selective, fixed-truth coverage or causal '
                  'guarantee.',
                  'Predictive use applies the same mixture operation to node-wise new-observation Student '
                  'distributions and does not accept test phenotypes for model fitting.'],
  'reference_urls': ['https://sites.stat.columbia.edu/gelman/book/', 'https://dlmf.nist.gov/8.17.E7', 'https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html']},
 {'id': 'joint.hyperprior.variance',
  'latex': '\\mathrm{Var}(b_j\\mid y)=\\sum_lw_l\\frac{n-q}{n-q-2}a_{lj}^2+\\sum_lw_l(\\mu_{lj}-\\bar\\mu_j)^2',
  'meaning': 'Within-node and between-node uncertainty are retained separately and in the combined SD.',
  'symbols': ['ν=n−q>2: shared degrees of freedom required for finite component variance; a_lj: node-l '
              'marginal Student scale, whose variance is νa_lj²/(ν−2).',
              'w_l≥0, Σ_lw_l=1: posterior node weights; μ̄_j=Σ_lw_l μ_lj: mixture mean in the shared '
              'coefficient coordinate.',
              'The first sum is expected within-node variance; the second is variance of node means. Their '
              'square roots are reported separately, and total SD is their Euclidean combination.',
              'When exported in original genotype units, each μ_lj and a_lj is first divided by training SD '
              'd_j; the complete variance therefore divides by d_j².'],
  'units': 'Both sums have squared coefficient units; their square roots and total SD have coefficient units. '
           'Student scale and posterior SD differ by √(ν/(ν−2)); neither is the standard error of a fixed '
           'unknown coefficient by definition.',
  'assumptions': ['The law of total variance applies to the common finite posterior mixture with ν>2 and '
                  'finite means/scales.',
                  'Both within-node and between-node terms are retained; replacing the mixture by only its '
                  'most probable node would discard the latter and change the inference.',
                  'A finite variance under a declared prior does not establish likelihood identifiability or '
                  'resolve biological effects for observationally identical genotype columns.'],
  'reference_urls': ['https://sites.stat.columbia.edu/gelman/book/']}]


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(name + ' must be a finite number')
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(name + ' must be a finite number')
    return value


def parse_config(value, has_kinship=False):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) != KEYS:
        raise ValueError('hyperparameter_prior needs nodes, source, trait_unit and outcome_independent_prior_confirmed')
    for key in ('source', 'trait_unit'):
        if not isinstance(value[key], str) or not value[key].strip() or len(value[key]) > 4000:
            raise ValueError('hyperparameter_prior.' + key + ' must be nonempty text')
    if value['outcome_independent_prior_confirmed'] is not True:
        raise ValueError('The discrete prior must be declared independently of these outcomes')
    nodes = value['nodes']
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= MAX_NODES:
        raise ValueError('hyperparameter_prior requires 1 to 32 explicit nodes')
    result = []
    seen = set()
    for node in nodes:
        if not isinstance(node, dict) or set(node) != {'ridge_lambda', 'kinship_h2', 'weight'}:
            raise ValueError('Each prior node needs ridge_lambda, kinship_h2 and weight')
        lam = _real(node['ridge_lambda'], 'ridge_lambda')
        h = _real(node['kinship_h2'], 'kinship_h2')
        w = _real(node['weight'], 'prior weight')
        if not 1e-10 <= lam <= 1e14 or not 0 <= h <= .99 or w <= 0:
            raise ValueError('Prior nodes require lambda in [1e-10,1e14], h in [0,.99] and positive weight')
        if h and not has_kinship:
            raise ValueError('A positive prior kinship fraction requires a relationship matrix')
        if (lam, h) in seen:
            raise ValueError('Duplicate hyperparameter nodes must be combined explicitly')
        seen.add((lam, h))
        result.append({'ridge_lambda': lam, 'kinship_h2': h, 'weight': w})
    return {**value, 'nodes': result}


def check_budget(n, p, count):
    if count * n * n * (n + p) > MAX_WORK:
        raise ValueError('The declared hyperprior exceeds the computation budget; reduce nodes or use a predeclared candidate region')


def _student_log_small_tail(distance, scale, df):
    """log P(T_df > |distance|/scale), retaining tails below float minimum.

    The incomplete-beta identity is evaluated in logs only where SciPy's
    probability-valued Student tail underflows. DLMF 8.17.7 gives
    B_x(a,b)=x^a/a * 2F1(a,1-b;a+1;x), with a=df/2, b=1/2.
    """
    distance, scale = np.broadcast_arrays(np.asarray(distance, float), np.asarray(scale, float))
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        magnitude = np.abs(distance)/scale
        log_magnitude = np.log(np.abs(distance))-np.log(scale)
        result = stats.t.logsf(magnitude, df)
    recover = np.isneginf(result) & np.isfinite(log_magnitude)
    if np.any(recover):
        log_x = -np.logaddexp(0., 2*log_magnitude[recover]-math.log(df))
        x = np.exp(log_x)
        a = df/2
        correction = special.hyp2f1(a, .5, a+1, x)
        result = np.array(result, copy=True)
        result[recover] = -math.log(2)+a*log_x-math.log(a)-special.betaln(a,.5)+np.log(correction)
    if np.isnan(result).any():
        raise ValueError('Student mixture tail is outside numerical support')
    return result


def _student_mixture_tail_balance(x, weights, means, scales, df, tail, upper=False):
    """Signed log comparison of a mixture tail and its target, columnwise.

    Expand near-one component tails as 1-small_tail before summing. Thus a
    target exactly equal to a component-weight prefix does not become an
    artificial CDF plateau between well-separated components.
    """
    difference = x[None, :]-means
    if upper:
        difference = -difference
    near_one = difference > 0
    small = np.log(weights[:, None])+_student_log_small_tail(difference, scales, df)
    constant = np.array([math.fsum([*map(float,weights[near_one[:,j]]),-tail]) for j in range(len(x))])
    with np.errstate(divide='ignore'):
        log_constant = np.log(np.abs(constant))
    positive = np.logaddexp(special.logsumexp(np.where(near_one,-np.inf,small),axis=0),
                           np.where(constant>0,log_constant,-np.inf))
    negative = np.logaddexp(special.logsumexp(np.where(near_one,small,-np.inf),axis=0),
                           np.where(constant<0,log_constant,-np.inf))
    if np.any(np.isneginf(positive)&np.isneginf(negative)):
        raise ValueError('Student mixture tail balance is outside numerical support')
    return positive-negative


def mixture_summary(means, scales, df, weights, mass):
    """Marginal Student mixture using direct lower/upper tails and quantiles.

    Component quantiles bracket the mixture quantile. Bisection works in
    centered/scaled coordinates, so phenotype units do not set its tolerance.
    """
    means = np.asarray(means, float)
    scales = np.asarray(scales, float)
    weights = np.asarray(weights, float)
    if means.ndim != 2 or scales.shape != means.shape or weights.shape != (len(means),):
        raise ValueError('Mixture component dimensions do not align')
    if not np.isfinite(means).all() or not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError('Mixture components need finite means and positive Student scales')
    if isinstance(df,(bool,np.bool_)) or not np.isfinite(df) or df <= 2 or not 0 < mass < 1 or np.any(weights < 0) or not np.isfinite(weights).all() or not math.isclose(float(weights.sum()), 1., rel_tol=1e-12):
        raise ValueError('Invalid mixture degrees of freedom, mass or weights')
    # log-sum-exp can leave a small summation error. Interpret accepted inputs
    # as probabilities on the simplex, not a measure with total mass != 1.
    weights = weights / math.fsum(map(float, weights))
    positive_weight = weights > 0
    means, scales, weights = means[positive_weight], scales[positive_weight], weights[positive_weight]
    anchor = means[int(np.argmax(weights))]
    # Center before summation, preserving small differences on a large baseline.
    offsets = means - anchor
    offset_mean = weights @ offsets
    deviations = offsets - offset_mean
    center = anchor + offset_mean
    # Quantiles stay anchored at a component, independently of the mixture mean.
    # A rare remote component can move the mean far away from central quantiles.
    width = np.maximum(np.max(scales, axis=0), np.max(np.abs(offsets), axis=0))
    loc = offsets / width
    scl = scales / width
    if not np.isfinite(offsets).all() or not np.isfinite(loc).all() or np.any(scl <= 0):
        raise ValueError('Mixture component span exceeds numeric resolution; revise the declared unit or prior support')
    def column_norm(values):
        largest = np.max(np.abs(values), axis=0)
        normalized = np.divide(values, largest, out=np.zeros_like(values), where=largest > 0)
        return largest*np.sqrt(np.sum(normalized*normalized, axis=0))
    within_sd = column_norm(np.sqrt(weights[:, None])*scales)*math.sqrt(df/(df-2))
    between_sd = column_norm(np.sqrt(weights[:, None])*deviations)
    sd = np.hypot(within_sd, between_sd)
    if not np.isfinite(center).all() or not np.isfinite(sd).all():
        raise ValueError('Mixture mean or standard deviation exceeds numeric range')

    def quantile(tail, upper=False):
        component = loc + (stats.t.isf(tail, df) if upper else stats.t.ppf(tail, df))*scl
        lo, hi = component.min(axis=0), component.max(axis=0)
        # A remote, tiny-weight node can make the bracket span hundreds of
        # binary exponents. Stop at represented endpoint adjacency, not after
        # a fixed 64 halvings or an absolute phenotype-unit tolerance.
        for _ in range(2200):
            mid = lo + (hi-lo)*.5
            if np.all((mid == lo) | (mid == hi)):
                break
            balance = _student_mixture_tail_balance(mid, weights, loc, scl, df, tail, upper)
            go_right = balance > 0 if upper else balance < 0
            lo = np.where(go_right, mid, lo)
            hi = np.where(go_right, hi, mid)
        else:
            raise ValueError('Mixture quantile did not resolve its numerical bracket')
        return anchor + (lo + (hi-lo)*.5)*width

    z0 = means/scales
    # Never compute one tail by subtracting the other from one.
    positive = weights @ stats.t.cdf(z0, df)
    negative = weights @ stats.t.sf(z0, df)
    tail = (1-mass)/2
    return {'mean': center, 'sd': sd, 'lower': quantile(tail), 'upper': quantile(tail, True),
            'prob_positive': positive, 'prob_negative': negative,
            'within_component_sd': within_sd,
            'between_component_sd': between_sd}


def fit_nodes(prep, config, evaluate):
    check_budget(prep['n'], prep['p'], len(config['nodes']))
    fits, log_weights, rows = [], [], []
    for node in config['nodes']:
        objective, fit = evaluate(prep, node['ridge_lambda'], node['kinship_h2'], True)
        if fit is None or not math.isfinite(objective):
            # Dropping a failed node would change the user's prior.
            raise ValueError('A declared hyperprior node has no finite likelihood; no nodes were silently dropped')
        log_weights.append(math.log(node['weight']) - objective)
        rows.append({**node, 'log_marginal_likelihood_up_to_shared_constant': -objective})
        fits.append(fit)
    log_weights = np.asarray(log_weights)
    weights = np.exp(log_weights-special.logsumexp(log_weights))
    prior_log = np.log([node['weight'] for node in config['nodes']])
    prior = np.exp(prior_log-special.logsumexp(prior_log))
    for row, a, b in zip(rows, prior, weights):
        row.update(prior_probability=float(a), posterior_probability=float(b))
    return fits, weights, rows


def analyze(prep, config, mass, evaluate, coefficient_posterior):
    fits, weights, node_rows = fit_nodes(prep, config, evaluate)
    summaries = [coefficient_posterior(prep, fit) for fit in fits]
    sds = prep['sds'][prep['reps']]
    means = np.array([summary['mean']/sds for summary in summaries])
    scales = np.array([summary['student_scale']/sds for summary in summaries])
    summary = mixture_summary(means, scales, fits[0]['df'], weights, mass)
    rows = []
    for k, group in enumerate(prep['groups']):
        members = [prep['data']['marker_ids'][j] for j in group]
        rows.append({'marker_id': members[0], 'members': members,
                     **{key: float(values[k]) for key, values in summary.items()},
                     'credible_mass': mass,
                     'estimate_unit': config['trait_unit'] + ' per original genotype unit'})
    return {'schema': SCHEMA, 'status': 'complete', 'rows': rows, 'node_rows': node_rows,
            'effective_posterior_node_count': float(1/np.sum(weights*weights)),
            'credible_mass': mass, 'component_df': fits[0]['df'], 'prior': config,
            'source_verification': 'user_declared_not_independently_verified',
            'coefficient_target': 'same original-unit joint alias-group coefficients at every node',
            'integration': 'Exact finite sum over the declared discrete prior; nuisance coefficients and reference noise scale are integrated within every node.',
            'shared_reference_prior': 'p(gamma,sigma_squared) proportional to 1/sigma_squared, identical cohort and nuisance design at every node; common arbitrary constants cancel only within this node family.',
            'variance_decomposition': 'sd_squared = within_component_sd_squared + between_component_sd_squared',
            'interval_type': 'marginal_equal_tailed_Student_mixture_credible_interval',
            'formulas': FORMULAS,
            'references': [{'title': 'Bayesian Data Analysis, third edition, Chapters 5 and 14',
                            'url': 'https://sites.stat.columbia.edu/gelman/book/'}],
            'scope': 'Conditional on the supplied finite prior, design, covariance family and Gaussian model; not a continuous hyperprior approximation, frequentist coverage guarantee or causal identification.',
            'plugin_rows_replaced': False}


def predict(prep, config, mass, evaluate, predict_node, X, C, Kcross, Ktest):
    fits, weights, node_rows = fit_nodes(prep, config, evaluate)
    components = [predict_node(fit, X, C, Kcross, Ktest, mass) for fit in fits]
    result = mixture_summary(np.array([v['mean'] for v in components]),
                             np.array([v['scale'] for v in components]), fits[0]['df'], weights, mass)
    return {'schema': SCHEMA, **{k: v.tolist() for k, v in result.items()},
            'node_rows': node_rows, 'component_df': fits[0]['df'], 'credible_mass': mass,
            'prediction_scope': 'New-observation Student mixture, integrating the declared finite hyperprior; trained without test phenotypes.'}
